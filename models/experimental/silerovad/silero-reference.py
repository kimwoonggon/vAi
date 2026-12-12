"""Silero VAD goldens: the official silero_vad.onnx run by onnxruntime, FP32, on the CPU.

    python silero-reference.py --clip <name> --model <silero_vad.onnx> --out <dir> [--floor]

Environment (a git-ignored venv): onnxruntime 1.32.0 (MIT), onnx 1.23.2 (Apache-2.0), numpy.
The model is snakers4/silero-vad (MIT) src/silero_vad/data/silero_vad.onnx at revision
1e261b036686cd0017d500ee96acd1c4ba572a9d, SHA-256 1a153a22...8788e3; any other file is refused.

The clip is made first (CLIPS below): the repo's jfk.wav, macOS `say` speech (English and
Korean voices, converted to 16 kHz mono PCM16 by afconvert), or seeded numpy noise / music /
silence, alone or mixed. Then, as the official OnnxWrapper feeds the model: 512-sample frames,
each behind the previous window's last 64 samples (zeros before the first), the recurrent
state [2, 1, 128] carried from frame to frame, sr = 16000; a last partial frame is padded with
zeros. Saved in <dir>:

    clip.wav                 the input, 16 kHz mono PCM16
    reference.safetensors    audio [L]         the samples as floats (PCM16 / 32768)
                             prob [n]          the model's output per frame
                             state [n, 2, 128] h, c after each frame
                             magnitude [n, 129, 4], encoder [n, 128]  the STFT magnitude and
                                               the encoder's output: the same ONNX graph cut
                                               after those nodes, run by onnxruntime
                             segments [k, 4]   start sample, end sample, reason (0 silence,
                                               1 max length, 2 end of input), voiced samples
                             segment_count [1]
                             own_error [4]     this clip's onnxruntime FP32 against the network
                                               in numpy FP64: magnitude, encoder, state (relative
                                               L2), probability (max |diff|); verify.h's per-clip
                                               floor
    floor.json (--floor)     the reference's own error, which sets verify.h's limits:
                             FP32: onnxruntime against the same network in numpy FP64;
                             FP16: the network in FP16 (weights and every op's output rounded
                             to float16, sums in FP32) against onnxruntime FP32.

The segmenter (Segmenter below) is the C++ one's twin in streaming.h: start at p >= 0.5 with up
to 7 frames (224 ms) of pre-roll; inside a segment p >= 0.5 clears the quiet count, p < 0.35
adds the frame to it, anything between leaves it; the segment ends after 800 ms of quiet or
at 12 s; the end of input closes an open one.
"""

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
RATE, FRAME, CONTEXT = 16000, 512, 64
REPO = Path(__file__).resolve().parents[3]

# Segmenter settings (streaming.h's SegmenterConfig defaults)
START, END = 0.5, 0.35
PREROLL_FRAMES = 7
SILENCE_SAMPLES = 800 * RATE // 1000
MAX_SAMPLES = 12 * RATE

KO1 = "안녕하세요. 오늘 날씨가 정말 좋네요. 회의는 오후 세 시에 시작합니다."
KO2 = "음성 인식 모델이 휴대폰에서 바로 동작하도록 만드는 것이 이번 프로젝트의 목표입니다."
KO3 = "지하철 이호선을 타고 강남역에서 내리시면 됩니다. 출구는 열한 번입니다."
KO4 = "내일 아침 일곱 시에 알람을 맞춰 주세요."
KO_LONG = (
    "옛날 옛적 어느 작은 마을에 부지런한 농부가 살았습니다 그는 매일 아침 해가 뜨기 전에 일어나 밭에 나가 "
    "곡식을 돌보았고 저녁이 되면 가족과 함께 따뜻한 밥을 먹으며 하루 동안 있었던 일을 이야기했습니다"
)
EN1 = "The quick brown fox jumps over the lazy dog. Please call Stella and ask her to bring these things."
EN2 = "Voice activity detection decides which parts of a recording contain speech."

# name: list of (kind, args). Calibration clips set verify.h's limits; no conformance case reads
# them. The others are held out.
CLIPS = {
    "cal-en": [("file", "data/audio/jfk.wav")],
    "cal-ko": [("say", "Yuna", KO1), ("silence", 1.5), ("say", "Yuna", KO2)],
    "heldout-en": [
        ("silence", 0.7),
        ("say", "Samantha", EN1),
        ("silence", 2.0),
        ("say", "Daniel", EN2),
    ],
    "heldout-ko": [
        ("say", "Grandpa (한국어(대한민국))", KO3),
        ("silence", 2.0),
        ("say", "Flo (한국어(대한민국))", KO4),
        ("silence", 1.0),
    ],
    "heldout-long": [("say", "Yuna", KO_LONG)],
    "heldout-noise": [("noise", 10.0, 1)],
    "heldout-music": [("music", 10.0, 2)],
    "heldout-silence": [("silence", 4.0), ("dither", 4.0, 3)],
    "heldout-mix": [
        ("mix", "Kathy", EN2, 5.0, 4),
        ("silence", 1.0),
        ("mix", "Shelley (한국어(대한민국))", KO4, 10.0, 5),
    ],
}


# ----------------------------------------------------------------------------- clips


def _read_wav(path):
    with wave.open(str(path)) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != RATE:
            raise RuntimeError(f"{path}: not 16 kHz mono PCM16")
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.int32)


def _say(voice, text):
    with tempfile.TemporaryDirectory() as tmp:
        aiff, wav = Path(tmp) / "a.aiff", Path(tmp) / "a.wav"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)],
            check=True,
        )
        return _read_wav(wav)


def _pink(n, rng):
    """Voss-style pink noise: white noise shaped by 1/sqrt(f) in the frequency domain."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    x = np.fft.irfft(spec / np.sqrt(f), n)
    return x / np.abs(x).max()


def _music(seconds, rng):
    """Chords, a melody with harmonics and decaying notes, and a noise hi-hat: speech-free."""
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    out = np.zeros(n)
    beat = int(0.25 * RATE)
    scale = [261.63, 293.66, 329.63, 392.0, 440.0, 523.25]
    for start in range(0, n, beat):
        f0 = scale[rng.integers(len(scale))]
        seg = np.arange(min(beat * 2, n - start)) / RATE
        env = np.exp(-seg * 6.0)
        note = sum(np.sin(2 * np.pi * f0 * k * seg) / k for k in (1, 2, 3, 4))
        out[start : start + len(seg)] += 0.3 * env * note
        hat = rng.standard_normal(min(400, n - start)) * np.exp(
            -np.arange(min(400, n - start)) / 60.0
        )
        out[start : start + len(hat)] += 0.15 * hat
    for root in (130.81, 174.61, 196.0):
        out += 0.08 * sum(np.sin(2 * np.pi * root * r * t) for r in (1.0, 1.26, 1.5))
    return out / np.abs(out).max() * 0.6


def make_clip(name):
    parts = []
    for kind, *args in CLIPS[name]:
        if kind == "file":
            parts.append(_read_wav(REPO / args[0]))
        elif kind == "say":
            parts.append(_say(*args))
        elif kind == "silence":
            parts.append(np.zeros(int(args[0] * RATE), np.int32))
        elif kind == "dither":
            rng = np.random.default_rng(args[1])
            parts.append(np.round(rng.standard_normal(int(args[0] * RATE)) * 3.0).astype(np.int32))
        elif kind == "noise":
            rng = np.random.default_rng(args[1])
            n = int(args[0] * RATE)
            level = np.repeat([0.02, 0.1, 0.3, 0.05], -(-n // 4))[:n]
            x = (
                np.where(np.arange(n) < n // 2, rng.standard_normal(n) * 0.3, _pink(n, rng))
                * level
                / 0.3
            )
            parts.append(np.round(np.clip(x, -1, 1) * 32767).astype(np.int32))
        elif kind == "music":
            rng = np.random.default_rng(args[1])
            parts.append(np.round(_music(args[0], rng) * 32767).astype(np.int32))
        elif kind == "mix":  # speech with pink noise at an SNR (dB)
            voice, text, snr, seed = args
            speech = _say(voice, text).astype(np.float64)
            noise = _pink(len(speech), np.random.default_rng(seed))
            gain = np.sqrt(np.mean(speech**2) / np.mean(noise**2) / 10 ** (snr / 10))
            parts.append(np.round(np.clip(speech + gain * noise, -32768, 32767)).astype(np.int32))
        else:
            raise ValueError(kind)
    return np.clip(np.concatenate(parts), -32768, 32767).astype("<i2")


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


# ----------------------------------------------------------------------------- the model


def windows(audio):
    """[n, 576]: each frame behind the previous window's last 64 samples, as OnnxWrapper feeds it."""
    n = -(-len(audio) // FRAME)
    padded = np.zeros(n * FRAME, np.float32)
    padded[: len(audio)] = audio
    out = np.zeros((n, FRAME + CONTEXT), np.float32)
    ctx = np.zeros(CONTEXT, np.float32)
    for i in range(n):
        out[i] = np.concatenate([ctx, padded[i * FRAME : (i + 1) * FRAME]])
        ctx = out[i, -CONTEXT:]
    return out


def session(model):
    opts = ort.SessionOptions()
    opts.log_severity_level = 3  # the cut model's unused constants are not news
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        model if isinstance(model, bytes) else str(model), opts, providers=["CPUExecutionProvider"]
    )


def branch_16k(model):
    head = model.graph.node
    assert head[2].op_type == "If" and int(numpy_helper.to_array(head[0].attribute[0].t)) == 16000
    return {a.name: a.g for a in head[2].attribute}["then_branch"]


def front_end(model):
    """The official 16 kHz branch from its input to the encoder's last ReLU, unchanged nodes, as
    a model of its own whose outputs are the STFT magnitude and the encoder output."""
    branch = branch_16k(model)
    nodes, mag, enc = [], None, None
    for node in branch.node:
        nodes.append(node)
        if node.output[0].endswith("/stft/Sqrt_output_0"):
            mag = node.output[0]
        if node.output[0].endswith("/encoder/3/activation/Relu_output_0"):
            enc = node.output[0]
            break
    assert mag and enc
    graph = helper.make_graph(
        nodes,
        "silero_front_end",
        [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, FRAME + CONTEXT])],
        [
            helper.make_tensor_value_info(mag, onnx.TensorProto.FLOAT, None),
            helper.make_tensor_value_info(enc, onnx.TensorProto.FLOAT, None),
        ],
    )
    cut = helper.make_model(graph, opset_imports=model.opset_import)
    cut.ir_version = model.ir_version
    return cut.SerializeToString()


def run_reference(model_path, win):
    full = session(model_path)
    state = np.zeros((2, 1, 128), np.float32)
    probs, states = [], []
    for w in win:
        out, state = full.run(
            None, {"input": w[None], "state": state, "sr": np.array(RATE, np.int64)}
        )
        probs.append(out[0, 0])
        states.append(state[:, 0].copy())
    front = session(front_end(onnx.load(str(model_path))))
    mags, encs = [], []
    for w in win:
        m, e = front.run(None, {"input": w[None]})
        mags.append(m[0])
        encs.append(e[0, :, 0])
    return (
        np.array(probs, np.float32),
        np.array(states, np.float32),
        np.array(mags, np.float32),
        np.array(encs, np.float32),
    )


# ----------------------------------------------------------------------------- numpy twin (floors)


def load_weights(model_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "conv", Path(__file__).resolve().parent / "silero-weights-convertor.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.extract(model_path)


def numpy_forward(W, win, half=False):
    """The network in numpy, FP64, or (half) with weights and every op's output rounded to float16
    and the sums in FP32, as a framework's float16 model runs. Returns probs, states, mags, encs."""
    dt = np.float32 if half else np.float64
    rnd = (lambda x: x.astype(np.float16).astype(np.float32)) if half else (lambda x: x)
    w = {k: rnd(v.astype(dt)) for k, v in W.items()}

    def conv(x, wt, b, s, p):
        xp = np.pad(x, ((0, 0), (p, p)))
        co, ci, k = wt.shape
        to = (xp.shape[1] - k) // s + 1
        cols = np.stack([xp[:, j * s : j * s + k].reshape(-1) for j in range(to)], 1)
        out = wt.reshape(co, -1) @ cols
        return out if b is None else out + b[:, None]

    def sig(z):
        return 1 / (1 + np.exp(-z))

    h = np.zeros(128, dt)
    c = np.zeros(128, dt)
    probs, states, mags, encs = [], [], [], []
    for x in win:
        x = rnd(x.astype(dt))
        x = np.concatenate([x, x[-2:-66:-1]])
        spec = rnd(conv(x[None], w["stft.forward_basis_buffer"], None, 128, 0))
        mag = rnd(np.sqrt(spec[:129] ** 2 + spec[129:] ** 2))
        e = mag
        for i, s in enumerate([1, 2, 2, 1]):
            e = rnd(
                np.maximum(
                    conv(
                        e,
                        w[f"encoder.{i}.reparam_conv.weight"],
                        w[f"encoder.{i}.reparam_conv.bias"],
                        s,
                        1,
                    ),
                    0,
                )
            )
        e = e[:, 0]
        g = (
            w["decoder.rnn.weight_ih"] @ e
            + w["decoder.rnn.bias_ih"]
            + w["decoder.rnn.weight_hh"] @ h
            + w["decoder.rnn.bias_hh"]
        )
        i, f, gg, o = np.split(g, 4)
        c = rnd(sig(f) * c + sig(i) * np.tanh(gg))
        h = rnd(sig(o) * np.tanh(c))
        p = rnd(
            sig(
                w["decoder.decoder.2.weight"][0, :, 0] @ np.maximum(h, 0)
                + w["decoder.decoder.2.bias"][0]
            )
        )
        probs.append(p)
        states.append(np.stack([h, c]))
        mags.append(mag)
        encs.append(e)
    return np.array(probs), np.array(states), np.array(mags), np.array(encs)


def rel_l2(a, b):
    return float(
        np.sqrt(np.sum((a.astype(np.float64) - b) ** 2) / np.sum(b.astype(np.float64) ** 2))
    )


def errors(ours, ref):
    p, s, m, e = ours
    rp, rs, rm, re = ref
    return {
        "prob_max_abs": float(np.abs(p - rp).max()),
        "state_rel_l2": rel_l2(s, rs),
        "magnitude_rel_l2": rel_l2(m, rm),
        "encoder_rel_l2": rel_l2(e, re),
    }


# ----------------------------------------------------------------------------- segmenter


class Segmenter:
    """The twin of streaming.h's Segmenter (same settings, same order of checks)."""

    def __init__(self):
        self.ring, self.active, self.total = [], False, 0
        self.segments = []

    def push(self, p, n):
        frame_start = self.total
        self.total += n
        if not self.active:
            if p >= START:
                pre = sum(self.ring)
                self.ring = []
                self.active, self.start = True, frame_start - pre
                self.length, self.voiced, self.quiet = pre + n, n, 0
            else:
                self.ring = (self.ring + [n])[-PREROLL_FRAMES:]
            return
        self.length += n
        if p >= START:
            self.voiced += n
            self.quiet = 0
        elif p < END:
            self.quiet += n
        if self.quiet >= SILENCE_SAMPLES:
            self.close(0)
        elif self.length >= MAX_SAMPLES:
            self.close(1)

    def close(self, reason):
        self.segments.append([self.start, self.total, reason, self.voiced])
        self.active = False

    def flush(self):
        if self.active:
            self.close(2)


def segments(probs, length):
    seg = Segmenter()
    for i, p in enumerate(probs):
        seg.push(float(p), min(FRAME, length - i * FRAME))
    seg.flush()
    return np.array(seg.segments, np.float32).reshape(-1, 4)


# ----------------------------------------------------------------------------- output


def save_safetensors(path, tensors):
    header, offset, blobs = {}, 0, []
    for name, a in tensors.items():
        raw = np.ascontiguousarray(a, dtype="<f4").tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(a.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        blobs.append(raw)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clip", required=True, choices=sorted(CLIPS))
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--floor", action="store_true", help="also measure the reference's own error")
    a = ap.parse_args()

    digest = hashlib.sha256(a.model.read_bytes()).hexdigest()
    if digest != SHA256:
        sys.exit(f"{a.model}: SHA-256 {digest}, not the official model")

    a.out.mkdir(parents=True, exist_ok=True)
    pcm = make_clip(a.clip)
    write_wav(a.out / "clip.wav", pcm)
    audio = pcm.astype(np.float32) / 32768.0
    win = windows(audio)
    ref = run_reference(a.model, win)
    prob = ref[0]
    seg = segments(prob, len(audio))

    # The reference's own error on this clip: onnxruntime FP32 against the network in numpy FP64.
    W = load_weights(a.model)
    fp64 = numpy_forward(W, win)
    own = errors(ref, fp64)

    tensors = {
        "audio": audio,
        "prob": prob,
        "state": ref[1],
        "magnitude": ref[2],
        "encoder": ref[3],
        "segments": seg if len(seg) else np.full((1, 4), -1, np.float32),
        "segment_count": np.array([len(seg)], np.float32),
        "own_error": np.array(
            [
                own["magnitude_rel_l2"],
                own["encoder_rel_l2"],
                own["state_rel_l2"],
                own["prob_max_abs"],
            ],
            np.float32,
        ),
    }
    save_safetensors(a.out / "reference.safetensors", tensors)

    margin = float(min(np.abs(prob - START).min(), np.abs(prob - END).min()))
    print(
        f"{a.clip}: {len(audio) / RATE:.2f} s, {len(prob)} frames, {int((prob >= START).sum())} at p >= {START}, "
        f"closest to a threshold {margin:.2e}"
    )
    for s in seg:
        print(
            f"  segment {s[0] / RATE:7.3f} - {s[1] / RATE:7.3f} s  reason {int(s[2])}  voiced {s[3] / RATE:.3f} s"
        )
    print(
        "own error (onnxruntime FP32 vs numpy FP64): "
        + ", ".join(f"{k} {v:.2e}" for k, v in own.items())
    )
    print(f"onnxruntime {ort.__version__}, onnx {onnx.__version__}, numpy {np.__version__}")

    if a.floor:
        fp16 = numpy_forward(W, win, half=True)
        floor = {
            "clip": a.clip,
            "frames": len(prob),
            "fp32_vs_fp64": own,
            "fp16_vs_fp32": errors(fp16, ref),
            "fp16_segments_equal": bool(np.array_equal(segments(fp16[0], len(audio)), seg)),
            "threshold_margin": margin,
        }
        (a.out / "floor.json").write_text(json.dumps(floor, indent=1))
        print(json.dumps(floor, indent=1))


if __name__ == "__main__":
    main()
