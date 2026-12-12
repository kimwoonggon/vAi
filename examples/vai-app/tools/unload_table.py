#!/usr/bin/env python3
"""The unload proof (vai-app-load-cycles output) as a table, and its verdict.

    unload_table.py CYCLES.jsonl [--tol 50]

Each row: RSS, PSS / footprint, VK_EXT_memory_budget heap usage (desktop), the kernel
GPU driver's line for the process (/sys/kernel/gpu/mem_info, phones), and the
descriptor-set blocks. Passes when after every unload the GPU numbers that are
readable are back within TOL MiB of the start, and RSS after each unload stays
within TOL of the first unload's (the driver and the shaders stay once loaded).
On Android it FAILS when no GPU number was readable at all (the kernel line and
the Vulkan budget both "—"): RSS alone proves nothing there, the weights live in
GPU memory. --allow-no-gpu for the emulator (gfxstream keeps them in the host).
"""
import json
import sys


def main():
    path = sys.argv[1]
    tol = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 50.0
    rows = [json.loads(l) for l in open(path) if l.startswith("{")]
    bad, first_rss = [], None
    start = next((r for r in rows if r.get("stage") == "start"), {})
    android = start.get("android", False)
    gpu_seen = False
    print(f"{'#':>2} {'stage':8} {'model':14} {'rss':>7} {'pss':>7} {'vk':>7} {'kgpu':>7} {'dVk':>6} {'dKgpu':>6} blocks")
    for r in rows:
        m = r["memory"]
        if r["stage"] == "error":
            bad.append(f"cycle {r['cycle']}: {r.get('error')}")
            continue
        f = lambda v: "—" if v is None or v < 0 else f"{v:.0f}"
        d = lambda dv, v: "—" if v is None or v < 0 else f"{dv:+.0f}"
        print(f"{r['cycle']:>2} {r['stage']:8} {r.get('model', ''):14} {f(m['rssMiB']):>7} {f(m['footprintMiB']):>7} "
              f"{f(m['vkUsageMiB']):>7} {f(m['kernelGpuMiB']):>7} {d(m['dVkMiB'], m['vkUsageMiB']):>6} {d(m['dKernelGpuMiB'], m['kernelGpuMiB']):>6} "
              f"{m['pools']['descriptorBlocks']}")
        gpu_seen |= (m.get("kernelGpuMiB", -1) >= 0 or m.get("vkUsageMiB", -1) > 0) and r["stage"] == "loaded"
        if r["stage"] != "unloaded":
            continue
        for key, name in (("dVkMiB", "VK heap usage"), ("dKernelGpuMiB", "kernel GPU line")):
            if abs(m[key]) > tol:
                bad.append(f"cycle {r['cycle']} {r['model']}: {name} {m[key]:+.0f} MiB from the start")
        if first_rss is None:
            first_rss = m["rssMiB"]
        elif abs(m["rssMiB"] - first_rss) > tol:
            bad.append(f"cycle {r['cycle']} {r['model']}: RSS {m['rssMiB'] - first_rss:+.0f} MiB from the first unload")
    if android and not gpu_seen and "--allow-no-gpu" not in sys.argv:
        why = next((r["memory"].get("kernelGpuWhy") for r in rows if r["memory"].get("kernelGpuWhy")), "?")
        bad.append(f"no GPU number readable (kernel mem_info: {why}; Vulkan budget: none): "
                   f"the unload is not proven on the GPU (pid {start.get('pid')})")
    print("\n".join(bad) if bad else f"PASS: every unload back within {tol:.0f} MiB")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
