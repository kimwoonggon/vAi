"""Mutation testing for the Evo-1 port (independent verifier).

    python models/experimental/evo1/tests/mutate.py --golden DIR --blocks DIR
        [--build build-release] [--config Release] [--logs DIR] [only ...]

Each mutation is a plausible porting bug written as exact source replacements. For each:
apply -> rebuild demo-evo1 and test-evo1-blocks -> run the block tests and
demo-evo1 --verify DIR (FP16) -> restore the sources. A mutation is KILLED when either
run exits non-zero. The sources are restored even when a step fails.

--build is a configured CMake build folder (relative to the repository root, or absolute);
--config is passed to cmake --build and names the bin/ subfolder of a multi-config
generator (Visual Studio, Ninja Multi-Config). The Vulkan driver is the environment's:
set VK_ICD_FILENAMES before running to pick one.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
EVO = ROOT / "models" / "experimental" / "evo1"
TARGETS = ["demo-evo1", "test-evo1-blocks"]

MUTATIONS = {
    # 1. pixel shuffle: the 2x2 tile's patches concatenated column-major ((0,0),(1,0),(0,1),(1,1))
    #    instead of InternVL's raster order - mlp1's 4D input blocks 1 and 2 swapped.
    "pixel-shuffle-order": [
        (
            "mint-weights.h",
            """        loadLayerNorm(vision.projNorm, "embedder.model.mlp1.0");
        loadLin(vision.projector.fc1, "embedder.model.mlp1.1");""",
            """        {
            auto swap12 = [&](std::vector<float> v, uint32_t rows) {   // per row of 4D: blocks 1 <-> 2
                const uint32_t W = 4 * D;
                for (uint32_t r = 0; r < rows; ++r)
                    std::swap_ranges(v.begin() + size_t(r) * W + D, v.begin() + size_t(r) * W + 2 * D,
                                     v.begin() + size_t(r) * W + 2 * D);
                return v;
            };
            vision.projNorm["scale"] = vai::Tensor({ 4 * D }, fp32).setFloats(swap12(floats("embedder.model.mlp1.0.weight"), 1));
            vision.projNorm["shift"] = vai::Tensor({ 4 * D }, fp32).setFloats(swap12(floats("embedder.model.mlp1.0.bias"), 1));
            const uint32_t out = cfg.language.embedDim;
            vision.projector.fc1["weight"] = vai::Tensor({ out, 4 * D }, wDt).setFloats(swap12(floats("embedder.model.mlp1.1.weight"), out));
            vision.projector.fc1["bias"] = vai::Tensor(ckpt["embedder.model.mlp1.1.bias"], wDt);
        }""",
        )
    ],
    # 2. the absent view's image tokens not masked (image_mask ignored): they are attended.
    "absent-view-unmasked": [
        ("net.h", "keep = imageRows.size() / perImage < modelCfg.cameras;", "keep = true;")
    ],
    # 3. the time embedding left out of the head (norm2's shift only).
    "time-emb-omitted": [
        (
            "mint-weights.h",
            "out[D + d] = shift[d] + pe[size_t(row) * D + d];",
            "out[D + d] = shift[d];",
        )
    ],
    # 4. the time row taken as the step index i instead of int(i / N * 999).
    "time-row-is-step": [
        (
            "mint-weights.h",
            "uint32_t(std::clamp(int(timeRow(s, S, cfg.timeRows)) + faults.timeRowShift, 0,",
            "uint32_t(std::clamp(int(s) + faults.timeRowShift, 0,",
        )
    ],
    # 5. seq_pool_proj fed the [H, D] tokens flattened D-major (x.T.reshape) instead of H-major.
    "seq-pool-flatten-order": [
        (
            "mint-weights.h",
            """        loadLin(head.seqPool, root + "seq_pool_proj");""",
            """        {
            const std::vector<float> w = floats(root + "seq_pool_proj.weight");
            const uint32_t H = cfg.horizon;
            std::vector<float> p(w.size());
            for (uint32_t o = 0; o < D; ++o)
                for (uint32_t h = 0; h < H; ++h)
                    for (uint32_t d = 0; d < D; ++d)
                        p[(size_t(o) * H * D) + size_t(d) * H + h] = w[(size_t(o) * H * D) + size_t(h) * D + d];
            head.seqPool["weight"] = vai::Tensor({ D, H * D }, wDt).setFloats(std::move(p));
            head.seqPool["bias"] = vai::Tensor(ckpt[root + "seq_pool_proj.bias"], wDt);
        }""",
        )
    ],
    # 6. the state token omitted from the head's context (cross-attention reads the decoder only).
    "state-token-omitted": [
        ("net.h", "            catContext - crossKv[j];", "            decoder - crossKv[j];")
    ],
    # 7. the head's feed-forward GELU as the tanh approximation (nn.GELU() is exact erf).
    "head-gelu-tanh": [
        (
            "net.h",
            """        .ffnHiddenDim = 4 * 896,
        .ffnActType = vai::ActType::Gelu,""",
            """        .ffnHiddenDim = 4 * 896,
        .ffnActType = vai::ActType::GeluTanh,""",
        )
    ],
    # 8. Qwen2's rope_theta left at the common default 10000 instead of 1e6.
    "rope-base-1e4": [("net.h", ".base = 1000000.0f", ".base = 10000.0f")],
    # 9. the head's MultiheadAttention in_proj split K <-> V swapped.
    "head-kv-swapped": [
        (
            "mint-weights.h",
            """            part(net.crossKv[j].projK, 1);
            part(net.crossKv[j].projV, 2);""",
            """            part(net.crossKv[j].projK, 2);
            part(net.crossKv[j].projV, 1);""",
        )
    ],
    # 10b. the final RMSNorm's gain not loaded (unit gain).
    "final-norm-unit-gain": [
        (
            "mint-weights.h",
            'loadRmsNorm(net.decoder.finalNorm, root + "norm.weight");',
            'net.decoder.finalNorm["scale"] = vai::Tensor({ cfg.language.embedDim }, fp32).setFloats(std::vector<float>(cfg.language.embedDim, 1.0f));',
        )
    ],
    # 10. the decoder's final RMSNorm skipped (context = layer 13's raw output).
    "final-norm-skipped": [
        (
            "net.h",
            '        imageCopy - decoder -                                       "in0"/catContext;',
            '        imageCopy - decoder.blocks.back() -                         "in0"/catContext;',
        )
    ],
    # 11. Qwen2 RMSNorm eps 1e-5 instead of 1e-6 (expected to be numerically invisible: a probe
    #     of what the suite cannot see).
    "rmsnorm-eps-1e-5": [
        (
            "net.h",
            """        .ffnActType = vai::ActType::Silu,
        .normEps = 1e-6f,""",
            """        .ffnActType = vai::ActType::Silu,
        .normEps = 1e-5f,""",
        )
    ],
}


def run(cmd, log):
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(map(str, cmd))}\n")
        f.flush()
        return subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode


def executable(build: Path, config: str, name: str) -> Path:
    """bin/<name>, or bin/<config>/<name> under a multi-config generator; .exe on Windows."""
    name += ".exe" if sys.platform == "win32" else ""
    single = build / "bin" / name
    return single if single.exists() else build / "bin" / config / name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument(
        "--blocks", type=Path, required=True, help="tests/blocks.py's output folder"
    )
    parser.add_argument("--build", type=Path, default=Path("build-release"))
    parser.add_argument("--config", default="Release")
    parser.add_argument("--logs", type=Path, help="default: <build>/evo1-mutations")
    parser.add_argument("only", nargs="*")
    args = parser.parse_args()
    build = args.build if args.build.is_absolute() else ROOT / args.build
    logs = args.logs or build / "evo1-mutations"
    rebuild = ["cmake", "--build", str(build), "--config", args.config, "--target", *TARGETS]
    logs.mkdir(parents=True, exist_ok=True)
    results = []
    for name, edits in MUTATIONS.items():
        if args.only and name not in args.only:
            continue
        log = logs / f"{name}.log"
        log.write_text("")
        saved = {}
        try:
            for file, old, new in edits:
                path = EVO / file
                text = saved.setdefault(path, path.read_text(encoding="utf-8"))
                cur = path.read_text(encoding="utf-8")
                assert cur.count(old) == 1, f"{name}: {file}: pattern found {cur.count(old)} times"
                path.write_text(cur.replace(old, new), encoding="utf-8")
            if run(rebuild, log) != 0:
                results.append((name, "BUILD FAILED (counts as killed)", "", ""))
                continue
            blocks = run(
                [str(executable(build, args.config, "test-evo1-blocks")), str(args.blocks)], log
            )
            demo_exe = str(executable(build, args.config, "demo-evo1"))
            demo = run([demo_exe, "--verify", str(args.golden), "--repeats", "1"], log)
            killed = blocks != 0 or demo != 0
            fails = [
                line.strip()
                for line in log.read_text(encoding="utf-8").splitlines()
                if "[FAIL]" in line
            ]
            results.append(
                (
                    name,
                    "KILLED" if killed else "SURVIVED",
                    f"blocks={blocks} demo={demo}",
                    fails[0] if fails else "",
                )
            )
        finally:
            for path, text in saved.items():
                path.write_text(text, encoding="utf-8")
        print(
            f"{results[-1][0]:24} {results[-1][1]:9} {results[-1][2]}  {results[-1][3]}", flush=True
        )
    run(rebuild, logs / "restore.log")
    print("\nsummary:")
    for r in results:
        print(f"  {r[0]:24} {r[1]:9} {r[2]}  first FAIL: {r[3]}")


if __name__ == "__main__":
    main()
