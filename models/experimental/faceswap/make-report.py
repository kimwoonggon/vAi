"""Face swap test report: one self-contained HTML page (pictures embedded).

  1. test-faceswap-processing   every check of processing.h (C++)
  2. processing-check.py        processing.h against the reference Python stack
  3. weights                    SHA-256 and sizes of the files the reference loads
  4. pipeline                   faceswap-reference.py on the sample photos: the input, the result,
                                the faces found (turn, eye distance) and per face the cosine of
                                the swapped face to the source identity and to the face it
                                replaced, by netArc (the model the swap was driven by) and by an
                                independent judge, insightface glintr100 (arcface_dst 112
                                alignment, (x - 127.5) / 127.5), and the time per stage on the CPU
                                (rotated copies of the target are made here: 35 / 90 / 180 degrees)

The page goes to docs/internals/ (git-ignored): results and photos are never committed.

Usage: python make-report.py --binary build-release/bin/test-faceswap-processing
       [--weights data/ckpts/faceswap/downloads] [--samples data/ckpts/faceswap/samples]
       [--out docs/internals/faceswap-report.html]
"""

import argparse
import base64
import hashlib
import html
import importlib.util
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


def load_reference():
    spec = importlib.util.spec_from_file_location("faceswap_reference", HERE / "faceswap-reference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(cmd):
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr, time.time() - t


def checks_table(text):
    rows, section = [], ""
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("[ok]") or s.startswith("[FAIL]"):
            ok = s.startswith("[ok]")
            rows.append((section, ok, s.split("]", 1)[1].strip()))
        elif s and not s.startswith("wrote") and not s.startswith("all passed") and not s.startswith("FAILED"):
            section = s
    return rows


def img_tag(img, width=None, q=85):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    style = f' style="width:{width}px"' if width else ""
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(buf).decode()}"{style}>'


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def draw_faces(img, kpss, sel, turns):
    out = img.copy()
    s = max(1, img.shape[1] // 600)
    for i, k in enumerate(kpss):
        col = (60, 200, 60) if i in sel else (150, 150, 150)
        for p in k:
            cv2.circle(out, (int(p[0]), int(p[1])), 2 * s, col, -1)
        x0, y0 = k.min(0)
        cv2.putText(out, f"{i}" + (f" ({turns[i]})" if turns[i] else ""), (int(x0), int(y0) - 6 * s),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, col, s)
    return out


ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655],
                        [70.7299, 92.2041]])


class Judge:
    """insightface glintr100 as insightface uses it: norm_crop 112, RGB, (x - 127.5) / 127.5, L2."""

    def __init__(self, ref, weights):
        import onnxruntime as ort
        self.ref = ref
        self.sess = ort.InferenceSession(str(Path(weights) / "insightface/antelopev2/glintr100.onnx"),
                                         providers=["CPUExecutionProvider"])

    def __call__(self, img, kps):
        M = self.ref.umeyama(kps, ARCFACE_DST)
        a = cv2.warpAffine(img, M, (112, 112), borderValue=0.0)
        x = ((a[:, :, ::-1].astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
        e = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0][0]
        return e / np.linalg.norm(e)


def pipeline_case(ref, fs, judge, src, tgt, name, align="simswap"):
    t = {}
    t0 = time.time()
    _, skps, _, _ = ref.detect_robust(fs.det, src)
    sk = max(skps, key=lambda k: np.linalg.norm(k[1] - k[0]))
    scrop, _ = fs.crop(src, sk, align)
    t["source"] = time.time() - t0

    t0 = time.time()
    latent = fs.identity([scrop])
    t["identity"] = time.time() - t0

    t0 = time.time()
    boxes, kpss, scores, turns = ref.detect_robust(fs.det, tgt)
    t["detect (4 turns)"] = time.time() - t0
    eyes = [float(np.linalg.norm(k[1] - k[0])) for k in kpss]
    sel = [i for i in range(len(kpss)) if eyes[i] >= 20]

    t0 = time.time()
    crops, Ms = (zip(*[fs.crop(tgt, kpss[i], align) for i in sel]) if sel else ((), ()))
    crops, Ms = list(crops), list(Ms)
    t["align"] = time.time() - t0

    t0 = time.time()
    swapped = fs.swap(crops, latent)
    t["swap (G)"] = time.time() - t0

    t0 = time.time()
    out, order, overlapping = ref.composite(tgt, swapped, Ms, [eyes[i] ** 2 for i in sel])
    t["paste"] = time.time() - t0

    # Per face: netArc identity of the swapped crop against the source and the original face.
    faces = []
    js = judge(src, sk)
    for n, i in enumerate(sel):
        after = fs.crop(out, kpss[i], align)[0]
        la, lo = fs.identity([after]), fs.identity([crops[n]])
        ja, jo = judge(out, kpss[i]), judge(tgt, kpss[i])
        faces.append(dict(i=i, turn=turns[i], eye=eyes[i], score=float(scores[i]),
                          to_src=float(la @ latent.T), to_orig=float(la @ lo.T),
                          orig_to_src=float(lo @ latent.T),
                          j_to_src=float(ja @ js), j_to_orig=float(ja @ jo), j_orig_to_src=float(jo @ js)))
    skipped = [i for i in range(len(kpss)) if i not in sel]
    return dict(name=name, src=src, tgt=tgt, out=out, marked=draw_faces(tgt, kpss, sel, turns), faces=faces,
                times=t, order=[sel[i] for i in order], overlapping=overlapping, skipped=skipped,
                crops=crops, swapped=swapped)


CSS = """
body{font:14px/1.55 -apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif;margin:0;background:#fbfaf7;color:#1d1d1b}
main{max-width:1180px;margin:0 auto;padding:32px 24px 80px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:19px;margin:40px 0 10px;padding-top:10px;border-top:1px solid #e3e0d8}
h3{font-size:15px;margin:22px 0 6px}
.sub{color:#6b6a65} table{border-collapse:collapse;width:100%;margin:8px 0 14px;font-size:13px}
th,td{border-bottom:1px solid #e3e0d8;padding:5px 8px;text-align:left;vertical-align:top}
th{color:#6b6a65;font-size:12px;text-transform:uppercase} td.n{text-align:right;font-variant-numeric:tabular-nums}
.ok{color:#2e7d4f;font-weight:600}.bad{color:#a83232;font-weight:600}
.sum{display:flex;gap:14px;flex-wrap:wrap;margin:16px 0}
.card{background:#fff;border:1px solid #e3e0d8;border-radius:8px;padding:12px 16px;min-width:180px}
.card b{font-size:22px;display:block}
.pics{display:flex;gap:8px;flex-wrap:wrap;align-items:flex-start} .pics figure{margin:0}
figcaption{font-size:12px;color:#6b6a65} img{max-width:100%;border-radius:4px}
code{background:#f1efe9;padding:1px 4px;border-radius:3px;font-size:12px}
pre{background:#f1efe9;padding:10px;overflow:auto;font-size:12px}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--weights", default="data/ckpts/faceswap/downloads")
    ap.add_argument("--samples", default="data/ckpts/faceswap/samples")
    ap.add_argument("--out", default="docs/internals/faceswap-report.html")
    a = ap.parse_args()

    sections, totals = [], {"ok": 0, "fail": 0}

    # 1 + 2: the C++ checks and the comparison with the reference stack
    rc1, out1, t1 = run([a.binary])
    rc2, out2, t2 = run([sys.executable, str(HERE / "processing-check.py"), a.binary])
    for title, rc, text, secs in (("1. processing.h 검사 (C++, test-faceswap-processing)", rc1, out1, t1),
                                  ("2. 참조 구현과 수치 비교 (processing-check.py)", rc2, out2, t2)):
        rows = checks_table(text)
        totals["ok"] += sum(r[1] for r in rows)
        totals["fail"] += sum(not r[1] for r in rows)
        body = "".join(f"<tr><td>{html.escape(s)}</td><td class='{'ok' if ok else 'bad'}'>{'통과' if ok else '실패'}</td>"
                       f"<td>{html.escape(d)}</td></tr>" for s, ok, d in rows)
        sections.append(f"<h2>{title}</h2><p class='sub'>종료 코드 {rc} · {secs:.1f} s · {len(rows)}개</p>"
                        f"<table><tr><th>구분</th><th>결과</th><th>내용</th></tr>{body}</table>")

    # 3: weights
    w = Path(a.weights)
    files = [("SimSwap G (people/latest_net_G.pth)", w / "simswap/people/latest_net_G.pth"),
             ("SimSwap netArc (arcface_checkpoint.tar)", w / "simswap/arcface_checkpoint.tar"),
             ("SCRFD-10G (scrfd_10g_bnkps.onnx)", w / "insightface/antelopev2/scrfd_10g_bnkps.onnx")]
    rows = "".join(f"<tr><td>{n}</td><td class='n'>{p.stat().st_size / 1e6:.1f} MB</td><td><code>{sha(p)}</code></td></tr>"
                   for n, p in files)
    sections.append("<h2>3. 가중치</h2><table><tr><th>파일</th><th>크기</th><th>SHA-256</th></tr>" + rows + "</table>"
                    "<p class='sub'>출처: SimSwap GitHub release 1.0, insightface release v0.7 (antelopev2). 비상업 연구용.</p>")

    # 4: the pipeline on the samples
    ref = load_reference()
    t0 = time.time()
    fs = ref.FaceSwapper(a.weights)
    load_s = time.time() - t0
    smp = Path(a.samples)
    src, tgt, team = cv2.imread(str(smp / "src.png")), cv2.imread(str(smp / "tgt.png")), cv2.imread(str(smp / "team.jpg"))
    h, wd = tgt.shape[:2]
    rot35 = cv2.warpAffine(tgt, cv2.getRotationMatrix2D((wd / 2, h / 2), 35, 1.0), (wd, h), borderMode=cv2.BORDER_REFLECT)
    cases = [("정면 1인", tgt), ("35° 기울어짐", rot35), ("90° 누움", cv2.rotate(tgt, cv2.ROTATE_90_COUNTERCLOCKWISE)),
             ("180° 뒤집힘", cv2.rotate(tgt, cv2.ROTATE_180)), ("9인 단체 사진", team)]
    judge = Judge(ref, a.weights)
    results = [pipeline_case(ref, fs, judge, src, t, n) for n, t in cases]

    pipe = [f"<h2>4. 전체 파이프라인 (faceswap-reference.py, CPU FP32)</h2>"
            f"<p class='sub'>모델 로드 {load_s:.1f} s · 신원: 아래 src 사진 · 정렬: SimSwap src_map · "
            f"신원 유사도: netArc 코사인(합성에 쓴 모델이라 유리하게 나옴)과 독립 판정자 glintr100 코사인"
            f"(같은 사람 ≳ 0.3–0.5, 다른 사람 ≈ 0). 판정은 독립 판정자 기준: 결과~src가 원본~src보다 0.2 이상 높을 것</p>"
            f"<div class='pics'><figure>{img_tag(src, 160)}<figcaption>src (신원)</figcaption></figure></div>"]
    summary_rows = ""
    for r in results:
        f = r["faces"]
        mean = lambda key: np.mean([x[key] for x in f]) if f else float("nan")
        total = sum(r["times"].values())
        good = bool(f) and mean("j_to_src") - mean("j_orig_to_src") > 0.2
        summary_rows += (f"<tr><td>{r['name']}</td><td class='n'>{len(f)}</td><td class='n'>{mean('orig_to_src'):.3f}</td>"
                         f"<td class='n'>{mean('to_src'):.3f}</td><td class='n'>{mean('j_orig_to_src'):.3f}</td>"
                         f"<td class='n'>{mean('j_to_src'):.3f}</td><td class='n'>{total:.2f} s</td>"
                         f"<td class='{'ok' if good else 'bad'}'>{'신원 이동' if good else '확인 필요'}</td></tr>")
        totals["ok" if good else "fail"] += 1
        w_main = 520 if r["tgt"].shape[1] > r["tgt"].shape[0] * 1.2 else 300
        crops = "".join(f"<figure>{img_tag(c, 96)}{img_tag(s, 96)}<figcaption>얼굴 {i}: 원본 crop / 합성</figcaption></figure>"
                        for i, (c, s) in enumerate(zip(r["crops"][:9], r["swapped"][:9])))
        face_rows = "".join(
            f"<tr><td class='n'>{x['i']}</td><td class='n'>{x['turn']}°</td><td class='n'>{x['eye']:.0f}</td>"
            f"<td class='n'>{x['score']:.2f}</td><td class='n'>{x['orig_to_src']:.3f}</td><td class='n'>{x['to_src']:.3f}</td>"
            f"<td class='n'>{x['to_orig']:.3f}</td><td class='n'>{x['j_orig_to_src']:.3f}</td>"
            f"<td class='n'>{x['j_to_src']:.3f}</td><td class='n'>{x['j_to_orig']:.3f}</td></tr>" for x in f)
        times = " · ".join(f"{k} {v * 1000:.0f} ms" for k, v in r["times"].items())
        pipe.append(
            f"<h3>{r['name']}</h3><div class='pics'>"
            f"<figure>{img_tag(r['marked'], w_main)}<figcaption>입력 + 검출(번호, 회전 방향)</figcaption></figure>"
            f"<figure>{img_tag(r['out'], w_main)}<figcaption>결과</figcaption></figure></div>"
            f"<div class='pics'>{crops}</div>"
            f"<table><tr><th>얼굴</th><th>방향</th><th>눈 사이 px</th><th>검출 점수</th><th>원본~src</th>"
            f"<th>결과~src</th><th>결과~원본</th><th>판정자 원본~src</th><th>판정자 결과~src</th>"
            f"<th>판정자 결과~원본</th></tr>{face_rows}</table>"
            f"<p class='sub'>{times} · 붙인 순서 {r['order']} · 겹침 {r['overlapping']} · 제외(작음) {r['skipped']}</p>")
    pipe.insert(1, "<table><tr><th>경우</th><th>얼굴</th><th>netArc 원본~src</th><th>netArc 결과~src</th>"
                   "<th>판정자 원본~src</th><th>판정자 결과~src</th><th>CPU 시간</th>"
                   f"<th>판정</th></tr>{summary_rows}</table>")
    sections.append("".join(pipe))

    status = "ok" if totals["fail"] == 0 else "bad"
    page = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>Face swap 테스트 리포트</title>
<style>{CSS}</style></head><body><main>
<h1>Face swap 테스트 리포트</h1>
<p class="sub">{datetime.now():%Y-%m-%d %H:%M} · {html.escape(platform.platform())} · torch {torch.__version__} ·
git {html.escape(subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip())} ·
make-report.py가 생성 (docs/internals, 커밋 안 됨)</p>
<div class="sum"><div class="card"><b class="{status}">{totals['ok']} / {totals['ok'] + totals['fail']}</b>통과</div>
<div class="card"><b>{len(results)}</b>파이프라인 경우</div>
<div class="card"><b>{sum(len(r['faces']) for r in results)}</b>합성한 얼굴</div></div>
{''.join(sections)}
</main></body></html>"""
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(page, encoding="utf-8")
    print(f"wrote {a.out}: {totals['ok']} passed, {totals['fail']} failed")
    return 0 if totals["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
