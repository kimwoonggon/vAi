"""CAM++ speaker embeddings, the reference: 3D-Speaker's own network and front-end in PyTorch.

    python campplus-reference.py --model zh_en-advanced CLIP --out DIR        a golden
    python campplus-reference.py --model zh-cn --compare WAV_DIR [--json F]   a score matrix

The network is 3D-Speaker's CAMPPlus (speakerlab/models/campplus/DTDNN.py and layers.py,
Apache-2.0, https://github.com/modelscope/3D-Speaker), restated below for inference only:
the same modules, names and order, so the official state dicts load with strict=True. The
front-end is the one 3D-Speaker's FBank applies: torchaudio.compliance.kaldi.fbank with 80
mel bins at 16 kHz, dither 0, then the mean over time subtracted (mean_nor=True); the
samples are floats in [-1, 1], as torchaudio.load gives them. FP32 on the CPU, eval mode.

Checkpoints (official, ModelScope, Apache-2.0), under data/ckpts/campplus/<model>/:
    zh_en-advanced  iic/speech_campplus_sv_zh_en_16k-common_advanced  campplus_cn_en_common.pt
    zh-cn           iic/speech_campplus_sv_zh-cn_16k-common            campplus_cn_common.bin

A golden (--out DIR) holds:
    audio.wav               the clip, mono 16 kHz PCM16 (the samples both sides read)
    reference.safetensors   FP32
        fbank      [T, 80]      the mean-normalized log-mel filterbank
        head       [320, T]     FCM's output (32 channels x 10 frequency rows, flattened)
        tdnn       [128, T2]    the first TDNN layer's output (stride 2)
        block1..3  [C, T2]      each dense block's transit layer output
        frames     [512, T2]    out_nonlinear's output, before the statistics pooling
        stats      [1024]       mean and unbiased std over time
        embedding  [192]        the speaker embedding (the network's output)
        own_error  [2, 9]       the reference's own error on the clip, relative L2 of
                                fbank, head, tdnn, block1..3, frames, stats, embedding:
                                row 0 the network in FP64 against the golden, row 1 in FP16

--compare embeds every .wav in WAV_DIR, named <speaker>_<anything>.wav, and prints the
cosine scores of the same-speaker and different-speaker pairs.

--floor GOLDEN --dtype float16|float64 measures the reference's own error, which sets
verify.h's limits: the same network in that dtype (on --device) fed GOLDEN's clip, against
GOLDEN's FP32 stages, in the measures demo-campplus --verify applies (relative L2 of each
stage, the embedding's cosine). float64 computes the filterbank in float64 as well;
float16 is fed the FP32 filterbank. Prints one JSON line.

Environment (a git-ignored venv): torch 2.15.0, torchaudio 2.11.1 (BSD-2), numpy, safetensors.
"""

import argparse
import itertools
import json
import subprocess
import tempfile
import wave
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi
from safetensors.torch import save_file
from torch import nn

REPO = Path(__file__).resolve().parents[3]
CKPTS = {
    "zh_en-advanced": "campplus_cn_en_common.pt",
    "zh-cn": "campplus_cn_common.bin",
}


# --- 3D-Speaker's CAMPPlus (Apache-2.0), inference only -------------------------------------


def get_nonlinear(config_str, channels):
    nonlinear = nn.Sequential()
    for name in config_str.split("-"):
        if name == "relu":
            nonlinear.add_module("relu", nn.ReLU(inplace=True))
        elif name == "batchnorm":
            nonlinear.add_module("batchnorm", nn.BatchNorm1d(channels))
        elif name == "batchnorm_":
            nonlinear.add_module("batchnorm", nn.BatchNorm1d(channels, affine=False))
        else:
            raise ValueError(name)
    return nonlinear


class StatsPool(nn.Module):
    def forward(self, x):
        return torch.cat([x.mean(dim=-1), x.std(dim=-1, unbiased=True)], dim=-1)


class TDNNLayer(nn.Module):
    def __init__(self, cin, cout, k, stride=1, padding=0, dilation=1, bias=False,
                 config_str="batchnorm-relu"):
        super().__init__()
        if padding < 0:
            padding = (k - 1) // 2 * dilation
        self.linear = nn.Conv1d(cin, cout, k, stride=stride, padding=padding, dilation=dilation,
                                bias=bias)
        self.nonlinear = get_nonlinear(config_str, cout)

    def forward(self, x):
        return self.nonlinear(self.linear(x))


class CAMLayer(nn.Module):
    def __init__(self, bn_channels, cout, k, stride, padding, dilation, bias, reduction=2):
        super().__init__()
        self.linear_local = nn.Conv1d(bn_channels, cout, k, stride=stride, padding=padding,
                                      dilation=dilation, bias=bias)
        self.linear1 = nn.Conv1d(bn_channels, bn_channels // reduction, 1)
        self.relu = nn.ReLU(inplace=True)
        self.linear2 = nn.Conv1d(bn_channels // reduction, cout, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.linear_local(x)
        context = x.mean(-1, keepdim=True) + self.seg_pooling(x)
        context = self.relu(self.linear1(context))
        m = self.sigmoid(self.linear2(context))
        return y * m

    def seg_pooling(self, x, seg_len=100):
        seg = F.avg_pool1d(x, kernel_size=seg_len, stride=seg_len, ceil_mode=True)
        shape = seg.shape
        seg = seg.unsqueeze(-1).expand(*shape, seg_len).reshape(*shape[:-1], -1)
        return seg[..., : x.shape[-1]]


class CAMDenseTDNNLayer(nn.Module):
    def __init__(self, cin, cout, bn_channels, k, stride=1, dilation=1, bias=False,
                 config_str="batchnorm-relu"):
        super().__init__()
        padding = (k - 1) // 2 * dilation
        self.nonlinear1 = get_nonlinear(config_str, cin)
        self.linear1 = nn.Conv1d(cin, bn_channels, 1, bias=False)
        self.nonlinear2 = get_nonlinear(config_str, bn_channels)
        self.cam_layer = CAMLayer(bn_channels, cout, k, stride=stride, padding=padding,
                                  dilation=dilation, bias=bias)

    def forward(self, x):
        return self.cam_layer(self.nonlinear2(self.linear1(self.nonlinear1(x))))


class CAMDenseTDNNBlock(nn.ModuleList):
    def __init__(self, num_layers, cin, cout, bn_channels, k, dilation, config_str):
        super().__init__()
        for i in range(num_layers):
            self.add_module("tdnnd%d" % (i + 1),
                            CAMDenseTDNNLayer(cin + i * cout, cout, bn_channels, k,
                                              dilation=dilation, config_str=config_str))

    def forward(self, x):
        for layer in self:
            x = torch.cat([x, layer(x)], dim=1)
        return x


class TransitLayer(nn.Module):
    def __init__(self, cin, cout, bias=True, config_str="batchnorm-relu"):
        super().__init__()
        self.nonlinear = get_nonlinear(config_str, cin)
        self.linear = nn.Conv1d(cin, cout, 1, bias=bias)

    def forward(self, x):
        return self.linear(self.nonlinear(x))


class DenseLayer(nn.Module):
    def __init__(self, cin, cout, bias=False, config_str="batchnorm-relu"):
        super().__init__()
        self.linear = nn.Conv1d(cin, cout, 1, bias=bias)
        self.nonlinear = get_nonlinear(config_str, cout)

    def forward(self, x):
        if x.dim() == 2:
            x = self.linear(x.unsqueeze(-1)).squeeze(-1)
        else:
            x = self.linear(x)
        return self.nonlinear(x)


class BasicResBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=(stride, 1), padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=(stride, 1), bias=False),
                nn.BatchNorm2d(planes))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class FCM(nn.Module):
    def __init__(self, num_blocks=(2, 2), m_channels=32, feat_dim=80):
        super().__init__()
        self.in_planes = m_channels
        self.conv1 = nn.Conv2d(1, m_channels, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = self._make_layer(m_channels, num_blocks[0], 2)
        self.layer2 = self._make_layer(m_channels, num_blocks[1], 2)
        self.conv2 = nn.Conv2d(m_channels, m_channels, 3, stride=(2, 1), padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(m_channels)
        self.out_channels = m_channels * (feat_dim // 8)

    def _make_layer(self, planes, num_blocks, stride):
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(BasicResBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x.unsqueeze(1))))
        out = self.layer2(self.layer1(out))
        out = F.relu(self.bn2(self.conv2(out)))
        return out.reshape(out.shape[0], out.shape[1] * out.shape[2], out.shape[3])


class CAMPPlus(nn.Module):
    def __init__(self, feat_dim=80, embedding_size=192, growth_rate=32, bn_size=4,
                 init_channels=128, config_str="batchnorm-relu"):
        super().__init__()
        self.head = FCM(feat_dim=feat_dim)
        channels = self.head.out_channels
        self.xvector = nn.Sequential(OrderedDict([
            ("tdnn", TDNNLayer(channels, init_channels, 5, stride=2, dilation=1, padding=-1,
                               config_str=config_str)),
        ]))
        channels = init_channels
        for i, (n, k, d) in enumerate(zip((12, 24, 16), (3, 3, 3), (1, 2, 2))):
            self.xvector.add_module("block%d" % (i + 1), CAMDenseTDNNBlock(
                n, channels, growth_rate, bn_size * growth_rate, k, d, config_str))
            channels += n * growth_rate
            self.xvector.add_module("transit%d" % (i + 1), TransitLayer(
                channels, channels // 2, bias=False, config_str=config_str))
            channels //= 2
        self.xvector.add_module("out_nonlinear", get_nonlinear(config_str, channels))
        self.xvector.add_module("stats", StatsPool())
        self.xvector.add_module("dense", DenseLayer(channels * 2, embedding_size,
                                                    config_str="batchnorm_"))

    def forward(self, x):   # x [B, T, 80]
        return self.xvector(self.head(x.permute(0, 2, 1)))


# --- front-end, model, clips -----------------------------------------------------------------


def load_model(name: str) -> CAMPPlus:
    path = REPO / "data" / "ckpts" / "campplus" / name / CKPTS[name]
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = CAMPPlus()
    model.load_state_dict(state, strict=True)
    return model.eval()


def fbank(wav: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(wav.astype(np.float32))[None]
    feat = kaldi.fbank(x, num_mel_bins=80, sample_frequency=16000, dither=0.0)
    return feat - feat.mean(0, keepdim=True)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def write_wav(path: Path, wav: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.clip(np.round(wav * 32768), -32768, 32767).astype(np.int16).tobytes())


def tts(voice: str, text: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        aiff, out = Path(d) / "a.aiff", Path(d) / "a.wav"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff),
                        str(out)], check=True)
        return read_wav(out)


@torch.no_grad()
def embed(model: CAMPPlus, wav: np.ndarray, stages: dict | None = None) -> torch.Tensor:
    feat = fbank(wav)
    if stages is None:
        return model(feat[None])[0]
    stages["fbank"] = feat
    x = model.head(feat[None].permute(0, 2, 1))
    stages["head"] = x[0]
    for name, module in model.xvector.named_children():
        x = module(x)
        if name in ("tdnn", "transit1", "transit2", "transit3", "out_nonlinear", "stats"):
            key = {"transit1": "block1", "transit2": "block2", "transit3": "block3",
                   "out_nonlinear": "frames"}.get(name, name)
            stages[key] = x[0]
    stages["embedding"] = x[0]
    return x[0]


def compare(model: CAMPPlus, folder: Path) -> dict:
    embs = {}
    for p in sorted(folder.glob("*.wav")):
        e = embed(model, read_wav(p))
        embs[p.stem] = e / e.norm()
    same, diff = [], []
    for a, b in itertools.combinations(embs, 2):
        s = float(embs[a] @ embs[b])
        (same if a.split("_")[0] == b.split("_")[0] else diff).append(s)
    same, diff = np.array(same), np.array(diff)
    # the threshold that best separates the two sets, and the error at it (equal-error style)
    best = min(((np.mean(same < t) + np.mean(diff >= t)) / 2, t) for t in np.linspace(-0.2, 1, 241))
    return {"same_mean": same.mean(), "same_min": same.min(), "diff_mean": diff.mean(),
            "diff_max": diff.max(), "gap": same.min() - diff.max(), "best_threshold": best[1],
            "error_at_best": best[0], "pairs_same": len(same), "pairs_diff": len(diff)}


OWN_ERROR_KEYS = ("fbank", "head", "tdnn", "block1", "block2", "block3", "frames", "stats",
                  "embedding")


def own_error(model_name: str, wav: np.ndarray, gold: dict, dtype: str, device: str = "cpu") -> dict:
    """The reference's own error on a clip: the same network in dtype against gold (its FP32
    stages), relative L2 per stage and 1 - cosine of the embedding. float64 computes the
    filterbank in float64 as well; float16 is fed the FP32 filterbank."""
    m = load_model(model_name).to(device=device, dtype=getattr(torch, dtype))
    if dtype == "float64":
        x = torch.from_numpy(wav.astype(np.float64))[None]
        feat = kaldi.fbank(x, num_mel_bins=80, sample_frequency=16000, dither=0.0)
        feat = feat - feat.mean(0, keepdim=True)
    else:
        feat = gold["fbank"]
    stages = {"fbank": feat.float()}
    with torch.no_grad():
        x = m.head(feat.to(device=device, dtype=getattr(torch, dtype))[None].permute(0, 2, 1))
        stages["head"] = x[0]
        for name, module in m.xvector.named_children():
            x = module(x)
            key = {"transit1": "block1", "transit2": "block2", "transit3": "block3",
                   "out_nonlinear": "frames"}.get(name, name)
            stages[key] = x[0]
    stages["embedding"] = x[0]

    def rel(a, b):
        a, b = a.double().cpu(), b.double()
        return float((a - b).norm() / b.norm())

    out = {k: rel(stages[k], gold[k]) for k in OWN_ERROR_KEYS}
    e, g = stages["embedding"].double().cpu(), gold["embedding"].double()
    out["cosine_gap"] = 1.0 - float(e @ g / (e.norm() * g.norm()))
    return out


def floor(args) -> None:
    from safetensors.torch import load_file

    gold = load_file(str(args.floor / "reference.safetensors"))
    out = own_error(args.model, read_wav(args.floor / "audio.wav"), gold, args.dtype, args.device)
    print(json.dumps({"golden": args.floor.name, "dtype": args.dtype, "device": args.device, **out}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio", nargs="?", help="a 16 kHz mono PCM16 .wav")
    parser.add_argument("--model", choices=sorted(CKPTS), default="zh_en-advanced")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tts", help="macOS voice reading --text, in place of a file")
    parser.add_argument("--text", default="")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=0.0)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--floor", type=Path, help="a golden to measure --dtype against")
    parser.add_argument("--dtype", choices=["float16", "float64"], default="float16")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = load_model(args.model)

    if args.floor:
        floor(args)
        return

    if args.compare:
        r = compare(model, args.compare)
        print(json.dumps({"model": args.model, **{k: round(float(v), 4) for k, v in r.items()}}))
        if args.json:
            args.json.write_text(json.dumps(r, default=float))
        return

    wav = tts(args.tts, args.text) if args.tts else read_wav(Path(args.audio))
    a, b = int(args.start * 16000), int(args.end * 16000) if args.end else len(wav)
    wav = wav[a:b]
    args.out.mkdir(parents=True, exist_ok=True)
    write_wav(args.out / "audio.wav", wav)
    wav = read_wav(args.out / "audio.wav")   # the PCM16 samples, exactly as vAi reads them
    stages = {}
    embed(model, wav, stages)
    stages = {k: v.contiguous().float() for k, v in stages.items()}
    # own_error [2, 9]: row 0 FP64 against this golden (bounds FP32), row 1 FP16 against it;
    # columns OWN_ERROR_KEYS. verify.h raises a limit to 2x the clip's own error.
    rows = [own_error(args.model, wav, stages, d) for d in ("float64", "float16")]
    stages["own_error"] = torch.tensor([[r[k] for k in OWN_ERROR_KEYS] for r in rows])
    save_file(stages, str(args.out / "reference.safetensors"))
    print(json.dumps({k: list(v.shape) for k, v in stages.items()}))


if __name__ == "__main__":
    main()
