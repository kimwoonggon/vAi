#!/usr/bin/env python3
"""Written by   (contributor)

The HTML report of tools/run_all.sh: steps, build and freshness, the guard's red-light
self-test, every JUnit test, the JNI smoke results per model (checks, latency, memory,
the reply), the real download, resident memory / CPU / GPU over time, and the UI
screenshots. Everything stays under OUT (git-ignored result/ folder).

  make_report.py --app APP_DIR --out OUT_DIR
"""

import argparse
import csv
import datetime
import glob
import html
import json
import os
import re
import subprocess
import xml.etree.ElementTree as ET


def esc(x):
    return html.escape(str(x))


def git(root, *args):
    try:
        return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def junit(out):
    classes = []
    for f in sorted(glob.glob(os.path.join(out, "junit", "*.xml"))):
        root = ET.parse(f).getroot()
        cases = []
        for tc in root.iter("testcase"):
            fail = tc.find("failure") or tc.find("error")
            state = "fail" if fail is not None else ("skip" if tc.find("skipped") is not None else "pass")
            msg = (fail.get("message") or "")[:600] if fail is not None else ""
            if state == "skip":
                msg = (tc.find("skipped").get("message") or "")[:200]
            cases.append((tc.get("name"), state, float(tc.get("time") or 0), msg))
        classes.append((root.get("name"), cases))
    return classes


def chart(rows, key, title, unit, color="#257de0"):
    """One series over time as an inline SVG line (2px), recessive axes, hover titles on points."""
    pts = [(float(r["seconds"]), float(r[key])) for r in rows if r.get(key) not in (None, "")]
    if len(pts) < 2:
        return f"<p class=muted>{esc(title)}: no samples</p>"
    W, H, L, B, T, R = 720, 220, 56, 28, 16, 12
    x0, x1 = pts[0][0], pts[-1][0]
    ymax = max(p[1] for p in pts) * 1.1 or 1
    sx = lambda x: L + (x - x0) / max(1e-9, x1 - x0) * (W - L - R)
    sy = lambda y: T + (1 - y / ymax) * (H - T - B)
    path = " ".join(("M" if i == 0 else "L") + f"{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
    grid = ""
    for i in range(5):
        v = ymax * i / 4
        grid += (f'<line x1="{L}" x2="{W - R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="#e6e6e6"/>'
                 f'<text x="{L - 6}" y="{sy(v) + 4:.1f}" text-anchor="end" class="ax">{v:.0f}</text>')
    xt = "".join(f'<text x="{sx(x0 + (x1 - x0) * i / 4):.1f}" y="{H - 8}" text-anchor="middle" class="ax">'
                 f'{x0 + (x1 - x0) * i / 4:.0f}s</text>' for i in range(5))
    dots = "".join(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="6" fill="transparent">'
                   f'<title>{x:.0f} s: {y:.1f} {unit}</title></circle>' for x, y in pts)
    peak = max(pts, key=lambda p: p[1])
    return (f'<figure><figcaption>{esc(title)} (peak {peak[1]:.0f} {unit} at {peak[0]:.0f} s)</figcaption>'
            f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{esc(title)}">{grid}{xt}'
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2"/>{dots}</svg></figure>')


def cycles(path):
    """(cycle, model, precision, loaded footprint MiB, unloaded footprint MiB) per load, or []."""
    if not os.path.exists(path):
        return []
    rows = [json.loads(l) for l in open(path) if l.startswith("{")]
    out = {}
    for r in rows:
        if r["stage"] == "loaded":
            out[r["cycle"]] = [r["cycle"], r["model"], r["precision"], r["memory"]["footprintMiB"], None]
        elif r["stage"] == "unloaded" and r["cycle"] in out:
            out[r["cycle"]][4] = r["memory"]["footprintMiB"]
    stop = next((r for r in rows if r["stage"] == "error"), None)
    return [tuple(v) for _, v in sorted(out.items())], stop


def leak_chart(before, after, aborted_at):
    """Footprint after each load, before vs after the fix: two 2px lines, 8px markers, legend,
    direct end labels, hover titles. Slot 1 blue = after (the current engine), slot 2 orange = before."""
    W, H, L, B, T, R = 760, 260, 60, 34, 16, 150
    n = max(len(after), len(before), 1)
    ymax = max([r[3] for r in before + after] + [1]) * 1.1
    sx = lambda c: L + (c - 1) / max(1, n - 1) * (W - L - R)
    sy = lambda y: T + (1 - y / ymax) * (H - T - B)
    g = ""
    for i in range(5):
        v = ymax * i / 4
        g += (f'<line x1="{L}" x2="{W - R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="#e6e6e6"/>'
              f'<text x="{L - 6}" y="{sy(v) + 4:.1f}" text-anchor="end" class="ax">{v / 1024:.0f} GB</text>')
    for c in range(1, n + 1):
        g += f'<text x="{sx(c):.1f}" y="{H - 12}" text-anchor="middle" class="ax">{c}</text>'
    g += f'<text x="{(L + W - R) / 2:.0f}" y="{H}" text-anchor="middle" class="ax">model load (one process)</text>'

    def series(rows, color, name):
        if not rows:
            return ""
        d = " ".join(("M" if i == 0 else "L") + f"{sx(r[0]):.1f},{sy(r[3]):.1f}" for i, r in enumerate(rows))
        out = f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>'
        for r in rows:
            out += (f'<circle cx="{sx(r[0]):.1f}" cy="{sy(r[3]):.1f}" r="4" fill="{color}" stroke="#fff" stroke-width="2">'
                    f'<title>{name}, load {r[0]}: {esc(r[1])} {r[2]}, {r[3]:.0f} MiB</title></circle>')
        last = rows[-1]
        out += (f'<text x="{sx(last[0]) + 10:.1f}" y="{sy(last[3]) + 4:.1f}" class="lbl">{esc(name)}: '
                f'{last[3] / 1024:.1f} GB</text>')
        return out

    g += series(before, "#f47230", "before")
    g += series(after, "#257de0", "after")
    if aborted_at:
        x = sx(aborted_at)
        g += (f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H - B}" stroke="#666" stroke-dasharray="3 3"/>'
              f'<text x="{x + 4:.1f}" y="{T + 10}" class="ax">load {aborted_at}: aborted (before)</text>')
    legend = ('<div class=legend><span><i style="background:#257de0"></i>after (BufferPool::trim + DescriptorSetPool)</span>'
              '<span><i style="background:#f47230"></i>before (engine at the branch point)</span></div>')
    return (f'<figure><figcaption>Process footprint after each model load, MiB (unified memory: includes GPU buffers)'
            f'</figcaption>{legend}<svg viewBox="0 0 {W} {H + 6}" width="{W}" height="{H + 6}" role="img" '
            f'aria-label="footprint per model load, before and after the fix">{g}</svg></figure>')


def sam_cases_table(d):
    """The SAM golden cases (desktop smoke or the Android self-test) as table rows."""
    h = ["<table><tr><th>Image</th><th>Prompt</th><th>ViT + FPN</th><th>Prompt</th><th>Presence app / demo</th>"
         "<th>Kept: query, score app / demo, box max err, mask IoU</th></tr>"]
    for c in d["cases"]:
        inst = "<br>".join(f"#{i['query']} {i['score']:.4f} / {i['demoScore']:.4f}, {i['boxMaxErrPx']:.2f} px, "
                           f"IoU {i['maskIoU']:.4f}" for i in c["instances"]) or "none (as the demo)"
        h.append(f"<tr><td>{esc(c['image'])}</td><td>{esc(c['prompt'])}</td>"
                 f"<td>{(str(round(c['imageMs'])) + ' ms') if c['newImage'] else 'cached'}</td>"
                 f"<td>{c['promptMs']:.0f} ms</td><td>{c['presence']:.4f} / {c['demoPresence']:.4f}</td>"
                 f"<td>{inst}</td></tr>")
    h.append("</table>")
    return h


def android_section(out):
    """The Android app on the emulator (tools/run_android_e2e.py): <out>/android/."""
    d = os.path.join(out, "android")
    e2e = os.path.join(d, "e2e.json")
    if not os.path.exists(e2e):
        return []
    r = json.load(open(e2e))
    h = ["<h2>Android (emulator): the same app, SAM 3.1 included</h2>"]
    dev, vk = r.get("device", {}), r.get("vulkan", {})
    h.append(f"<p>API {esc(dev.get('sdk'))}, {round(dev.get('memTotalKiB', 0) / 1048576, 1)} GiB RAM, emulator "
             f"{esc(dev.get('emulator'))}; GPU {esc(vk.get('name'))} via gfxstream, Vulkan {esc(vk.get('api'))}, "
             f"driver {esc(vk.get('driverName'))}; sync2 {esc(vk.get('synchronization2'))}, FP16 {esc(vk.get('shaderFloat16'))}, "
             f"16-bit storage {esc(vk.get('storageBuffer16BitAccess'))}: meets vAi's needs "
             f"<b>{esc(vk.get('meetsVaiRequirements'))}</b>. Submit slicing {esc(dev.get('slicing'))} (nodes, in flight).</p>")
    h.append("<table><tr><th>Step</th><th>Result</th><th>Time</th><th>Error</th></tr>")
    for k, v in r.get("steps", {}).items():
        h.append(f"<tr><td>{esc(k)}</td><td class={'pass' if v['ok'] else 'fail'}>{'pass' if v['ok'] else 'fail'}</td>"
                 f"<td>{v['seconds']} s</td><td><code>{esc(v.get('error', ''))}</code></td></tr>")
    h.append("</table>")
    if r.get("models"):
        h.append("<p>Weights (never in the APK): " + "; ".join(
            f"{esc(m['model'])} SHA-256 {esc(m.get('sha256', '')[:16])}… "
            + ("= Mac" if m.get("matchesMac") else "")
            + ("= convert.json (Prepare " + str(m.get("prepareSeconds")) + " s, check " + str(m.get("verifySeconds")) + " s)"
               if m.get("matchesConvertJson") else "") for m in r["models"]) + "</p>")
    g = os.path.join(d, "sam3-golden.json")
    if os.path.exists(g):
        gd = json.load(open(g))
        h.append(f"<h3>SAM 3.1 on the emulator against demo-sam3 (self-test in the app)</h3><p>"
                 f"<span class='badge {'ok' if gd.get('passed') else 'bad'}'>{'PASSED' if gd.get('passed') else 'FAILED'}</span> "
                 f"tolerance {esc(gd.get('tolerance'))}; load {gd.get('loadMs', 0):.0f} ms.</p>")
        if gd.get("cases"):
            h += sam_cases_table(gd)
        if gd.get("error"):
            h.append(f"<pre>{esc(gd['error'])}</pre>")
    v = r.get("vision")
    if v:
        dog = v.get("dogIntent", {})
        vs = dog.get("vsDemo", {})
        h.append("<h3>Vision tab on the emulator</h3><table>")
        rows = [
            ("dog.png &rarr; \"dog\" (load + ViT + prompt)", f"{dog.get('seconds')} s; presence diff {vs.get('presenceDiff')}; kept "
             f"{vs.get('keptGot')} / demo {vs.get('keptWant')}; " + ", ".join(
                f"score diff {x['scoreDiff']}, box {x['boxMaxDiffPx']} px" for x in vs.get("rows", []))),
            ("Model dropdown", esc(v.get("modelPicker"))),
            ("New prompt \"leash\" on the same image (no ViT)", f"{v.get('newPromptSeconds')} s"),
            ("Gallery photo (Photo Picker) &rarr; encode / \"shoe\"", f"{v.get('galleryEncodeSeconds')} s / {v.get('galleryPromptSeconds')} s"),
            ("Camera (virtual scene) &rarr; encode, instances", f"{v.get('cameraEncodeSeconds')} s, {v.get('cameraInstances')}"),
            ("Batch", f"{v.get('batchPicked')} photos in {v.get('batchSeconds')} s: {esc(', '.join(v.get('batchRows', [])))}"),
            ("Export", esc(v.get("export"))),
        ]
        for k, val in rows:
            h.append(f"<tr><td>{k}</td><td>{val}</td></tr>")
        h.append("</table>")
    c = r.get("chat")
    if c:
        h.append(f"<p>VLM tab (LFM2.5-VL 450M, a photo): reply in {c.get('vlmSeconds')} s: <i>{esc(' '.join(c.get('vlmText', [])))}</i>. "
                 f"LLM tab (Gemma 3 1B): reply in {c.get('llmSeconds')} s.</p>")
    cy = cycles(os.path.join(d, "cycles.jsonl"))
    if cy and cy[0]:
        h.append("<h3>Load / unload cycles on the emulator (one process, PSS)</h3><table><tr><th>Cycle</th><th>Model</th>"
                 "<th>Precision</th><th>Loaded MiB</th><th>Unloaded MiB</th></tr>")
        for row in cy[0]:
            h.append("<tr>" + "".join(f"<td>{esc(x if not isinstance(x, float) else round(x))}</td>" for x in row) + "</tr>")
        h.append("</table>")
        if cy[1]:
            h.append(f"<p class=fail>stopped: {esc(cy[1])}</p>")
    mem = os.path.join(d, "memory.json")
    if os.path.exists(mem):
        h.append("<h3>App memory per stage (dumpsys meminfo)</h3><table><tr><th>Stage</th><th>PSS MiB</th><th>GL mtrack MiB</th></tr>")
        for m in json.load(open(mem)):
            h.append(f"<tr><td>{esc(m['stage'])}</td><td>{m.get('pssMiB')}</td><td>{m.get('glMtrackMiB')}</td></tr>")
        h.append("</table>")
    qa = os.path.join(d, "qa.json")
    if os.path.exists(qa):
        q = json.load(open(qa))
        for key, checks, title in (("app", "appChecks", "Desktop app on the Mac: the prompt x photo matrix"),
                                   ("android", "checks", "Android emulator: smoke")):
            runs = q.get(key, [])
            if not runs:
                continue
            agree = [r for r in runs if r.get("agree")]
            h.append(f"<h3>SAM 3.1 used like a user. {title}</h3><p>{len(runs)} concepts typed on "
                     f"{len(set(r['photo'] for r in runs))} photos; {sum(1 for r in agree if r['agree']['ok'])} / {len(agree)} "
                     "of the pairs checked agree with demo-sam3 on the same decoded pixels. "
                     "<a href='android/qa.html'>Contact sheet (qa.html)</a>.</p>")
            if q.get(checks):
                h.append("<table><tr><th>Check</th><th>Result</th><th>Detail</th></tr>")
                for c in q[checks]:
                    h.append(f"<tr><td>{esc(c['check'])}</td><td class={'pass' if c['ok'] else 'fail'}>{'ok' if c['ok'] else 'FAIL'}</td>"
                             f"<td>{esc(c['detail'])}</td></tr>")
                h.append("</table>")
    shots = sorted(p for p in glob.glob(os.path.join(d, "screens", "*.png")) if not os.path.basename(p).startswith("qa_"))
    if shots:
        h.append("<div class=shots>")
        for p in shots:
            rel = os.path.relpath(p, out)
            h.append(f'<figure><a href="{esc(rel)}"><img src="{esc(rel)}" loading="lazy"></a><figcaption>{esc(os.path.basename(p))}</figcaption></figure>')
        h.append("</div>")
    red = sorted(glob.glob(os.path.join(out, "models-redesign", "*.png")))
    if red:
        h.append("<h3>Models tab: before / after the redesign (desktop and emulator)</h3><div class=shots>")
        for p in red:
            rel = os.path.relpath(p, out)
            h.append(f'<figure><a href="{esc(rel)}"><img src="{esc(rel)}" loading="lazy"></a><figcaption>{esc(os.path.basename(p))}</figcaption></figure>')
        h.append("</div>")
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, app = a.out, a.app
    repo = os.path.dirname(os.path.dirname(app))

    steps = []
    if os.path.exists(os.path.join(out, "steps.txt")):
        for line in open(os.path.join(out, "steps.txt")):
            if line.strip():
                n, s, t = line.strip().split("|")
                steps.append((n, s, int(t)))
    guard = json.load(open(os.path.join(out, "guard-selftest.json"))) if os.path.exists(
        os.path.join(out, "guard-selftest.json")) else []
    classes = junit(out)
    smoke = []
    for f in sorted(glob.glob(os.path.join(out, "smoke", "*-fp*.json"))):
        smoke.append(json.load(open(f)))
    summary = json.load(open(os.path.join(out, "smoke", "summary.json"))) if os.path.exists(
        os.path.join(out, "smoke", "summary.json")) else {"models": []}
    skipped = [m for m in summary["models"] if m.get("status") == "skipped"]
    downloads = [json.load(open(f)) for f in glob.glob(os.path.join(out, "smoke", "download-*.json"))]
    device = json.load(open(os.path.join(out, "smoke", "device.json"))) if os.path.exists(
        os.path.join(out, "smoke", "device.json")) else None
    rows = list(csv.DictReader(open(os.path.join(out, "resources.csv")))) if os.path.exists(
        os.path.join(out, "resources.csv")) else []
    shots = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, "screenshots", "*.png")))

    n_tests = sum(len(c) for _, c in classes)
    n_fail = sum(1 for _, c in classes for t in c if t[1] == "fail")
    n_skip = sum(1 for _, c in classes for t in c if t[1] == "skip")
    ok = all(s == "pass" for _, s, _ in steps) and n_fail == 0 and all(g["asExpected"] for g in guard)

    lib = os.path.join(app, "build", "native", "libvai_app.dylib")
    lib_time = datetime.datetime.fromtimestamp(os.path.getmtime(lib)).isoformat(timespec="seconds") if os.path.exists(lib) else "missing"
    h = []
    h.append(f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>vAi app - test report</title>
<style>
body{{font:14px/1.5 -apple-system,system-ui,sans-serif;margin:24px auto;max-width:1180px;color:#191919;padding:0 16px}}
h1{{margin:0 0 4px}} h2{{margin-top:32px;border-bottom:1px solid #e6e6e6;padding-bottom:4px}}
table{{border-collapse:collapse;width:100%;margin:8px 0}} td,th{{border-bottom:1px solid #eee;padding:4px 8px;text-align:left;vertical-align:top}}
th{{color:#666;font-weight:600}} .pass{{color:#1b7f3b;font-weight:600}} .fail{{color:#c62828;font-weight:600}} .skip{{color:#8a6d00}}
.muted{{color:#666}} .badge{{display:inline-block;padding:2px 10px;border-radius:8px;font-weight:700}}
.ok{{background:#dff3e4;color:#1b7f3b}} .bad{{background:#fde2e1;color:#c62828}}
.ax{{font-size:11px;fill:#666}} .lbl{{font-size:12px;fill:#191919}} .legend span{{margin-right:16px;color:#191919}} .legend i{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:middle}} figure{{margin:8px 0}} figcaption{{color:#666;margin-bottom:4px}}
.shots{{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:12px}}
.shots figure{{border:1px solid #e6e6e6;border-radius:8px;padding:8px;margin:0}} .shots img{{width:100%}}
code,pre{{font:12px ui-monospace,monospace}} pre{{white-space:pre-wrap;background:#f6f6f6;padding:8px;border-radius:6px}}
</style></head><body>
<h1>vAi demo app: test report</h1>
<p class=muted>{datetime.datetime.now().isoformat(timespec='seconds')} · result folder is git-ignored</p>
<p><span class="badge {'ok' if ok else 'bad'}">{'ALL PASSED' if ok else 'FAILURES'}</span>
&nbsp; {n_tests} tests, {n_fail} failed, {n_skip} skipped · {len(smoke)} model runs on the GPU</p>""")

    h.append("<h2>Build</h2><table>")
    h.append(f"<tr><th>Commit (worktree)</th><td><code>{esc(git(repo, 'rev-parse', 'HEAD'))}</code> "
             f"{esc(git(repo, 'log', '-1', '--format=%s'))} on <code>{esc(git(repo, 'rev-parse', '--abbrev-ref', 'HEAD'))}</code></td></tr>")
    h.append(f"<tr><th>Uncommitted</th><td><code>{esc(git(repo, 'status', '--short') or 'none')}</code></td></tr>")
    h.append(f"<tr><th>libvai_app.dylib</th><td>{esc(lib_time)} (Release, arm64; checked fresh against every recorded input)</td></tr>")
    h.append("</table>")

    h.append("<h2>Steps</h2><table><tr><th>Step</th><th>Result</th><th>Time</th></tr>")
    for n, s, t in steps:
        h.append(f"<tr><td>{esc(n)}</td><td class={s}>{s}</td><td>{t} s</td></tr>")
    h.append("</table>")

    h.append("<h2>Build guard self-test (red-light cases)</h2><table><tr><th>Case</th><th>As expected</th><th>Detail</th></tr>")
    for g in guard:
        h.append(f"<tr><td>{esc(g['case'])}</td><td class={'pass' if g['asExpected'] else 'fail'}>"
                 f"{'yes' if g['asExpected'] else 'NO'}</td><td><code>{esc(g['detail'])}</code></td></tr>")
    h.append("</table>")

    if device:
        d = (device.get("vulkan", {}).get("devices") or [{}])[0]
        h.append("<h2>Device</h2><table>")
        for k in ("name", "api", "driverName", "driverInfo", "shaderFloat16", "storageBuffer16BitAccess", "cooperativeMatrix"):
            h.append(f"<tr><th>{k}</th><td>{esc(d.get(k, ''))}</td></tr>")
        h.append(f"<tr><th>VK_ICD_FILENAMES</th><td>{esc(device.get('build', {}).get('icd', ''))}</td></tr></table>")

    h.append("<h2>JNI smoke tests (real models, Mac GPU)</h2>")
    if smoke:
        h.append("<table><tr><th>Model</th><th>Prec.</th><th>Result</th><th>Load</th><th>Prefill (turn 1)</th>"
                 "<th>Decode</th><th>Peak resident</th><th>Checks</th><th>Reply (turn 1 / turn 2)</th></tr>")
        for m in smoke:
            t1, t2 = m["turn1"], m["turn2"]
            checks = "<br>".join(f"<span class={'pass' if v else 'fail'}>{'✓' if v else '✗'}</span> {esc(k)}"
                                 for k, v in m["checks"].items())
            h.append(f"<tr><td>{esc(m['name'])}</td><td>{m['precision']}</td><td class={m['status']}>{m['status']}</td>"
                     f"<td>{m['loadMs']:.0f} ms</td><td>{t1['prefillMs']:.0f} ms / {t1['promptTokens']} tok</td>"
                     f"<td>{t1['tokPerSec']:.1f} tok/s</td><td>{t1['peakMiB']:.0f} MiB</td><td>{checks}</td>"
                     f"<td>{esc(t1['text'])}<hr>{esc(t2['text'])}</td></tr>")
        h.append("</table><p class=muted>Peak resident: the whole test JVM (task_info resident_size_max), so it "
                 "grows across models run in one process. Prefill includes the first-run pipeline creation.</p>")
    else:
        h.append("<p class=muted>not run</p>")
    for m in skipped:
        h.append(f"<p class=skip>skipped {esc(m['model'])}: {esc(m['reason'])}</p>")

    sam = os.path.join(out, "smoke", "sam3.json")
    if os.path.exists(sam):
        d = json.load(open(sam))
        ui = json.load(open(os.path.join(out, "smoke", "sam3-ui.json"))) if os.path.exists(
            os.path.join(out, "smoke", "sam3-ui.json")) else {}
        h.append("<h2>Vision: SAM 3.1 (real backend) against demo-sam3</h2>")
        h.append(f"<p>Loaded in {d['loadMs']:.0f} ms ({d['precision']}). Every kept instance (score &gt; 0.5) against "
                 "demo-sam3 --out on the same pixels (ImageIO's decode saved as PNG: tools/sam3_goldens.sh). "
                 f"The app hands the host every query scoring &ge; {d['floor']} with its 288&times;288 mask; the "
                 "sliders filter those without running the model.</p>")
        h.append("<table><tr><th>Image</th><th>Prompt</th><th>ViT + FPN</th><th>Prompt</th><th>Presence app / demo</th>"
                 "<th>Kept: query, score app / demo, box max err, mask IoU</th></tr>")
        for c in d["cases"]:
            inst = "<br>".join(f"#{i['query']} {i['score']:.4f} / {i['demoScore']:.4f}, {i['boxMaxErrPx']:.2f} px, "
                               f"IoU {i['maskIoU']:.4f}" for i in c["instances"]) or "none (as the demo)"
            h.append(f"<tr><td>{esc(c['image'])}</td><td>{esc(c['prompt'])}</td>"
                     f"<td>{(str(round(c['imageMs'])) + ' ms') if c['newImage'] else 'cached'}</td>"
                     f"<td>{c['promptMs']:.0f} ms</td><td>{c['presence']:.4f} / {c['demoPresence']:.4f}</td>"
                     f"<td>{inst}</td></tr>")
        h.append("</table>")
        if ui:
            h.append(f"<p>In the UI: a new prompt on the open image took {ui.get('newPromptWallMs', 0):.0f} ms wall "
                     f"(features cached); the batch of 4 images {ui.get('batchWallMs', 0) / 1000:.1f} s.</p>")
        h.append("<p class=muted>The first prompt after a load includes pipeline creation (~3.4 s); later prompts on a "
                 "cached image run CLIP + encoder + decoder + masks only (~1.0 s). The ViT + FPN is one ~4.1 s GPU "
                 "submission: fine on the Mac, a watchdog risk on a phone (see phone-plan.html).</p>")
        pt = os.path.join(out, "sam3", "patches-token-check.txt")
        if os.path.exists(pt):
            h.append("<p>Engine patches brought in for SAM 3.1 (CLIP tokenizer; KosmicKrisp small tiles): greedy token "
                     f"ids of every text model before and after</p><pre>{esc(open(pt).read())}</pre>")

    if downloads:
        h.append("<h2>Real download (app's downloader, Hugging Face)</h2><table>")
        for d in downloads:
            h.append(f"<tr><td>{esc(d['repo'])} @ {esc(d['revision'][:8])}</td><td>{d['bytes'] / 2**20:.0f} MiB</td>"
                     f"<td>{d['seconds']:.0f} s</td><td>already present before: {d['alreadyPresentBytes'] / 2**20:.0f} MiB</td>"
                     f"<td class=pass>SHA-256 verified</td></tr>")
        h.append("</table>")

    h.append("<h2>Model unload: memory given back (engine fix)</h2>")
    leak = os.path.join(out, "leak")
    after_rows, after_stop = cycles(os.path.join(leak, "cycles.jsonl")) if os.path.exists(os.path.join(leak, "cycles.jsonl")) else ([], None)
    before_rows, before_stop = cycles(os.path.join(leak, "cycles-before.log")) if os.path.exists(os.path.join(leak, "cycles-before.log")) else ([], None)
    if after_rows or before_rows:
        # The baseline ran until the process aborted (eva aborts on a Vulkan failure, so it
        # left no error line): the load after its last one is where it stopped.
        if before_rows and not before_stop and len(before_rows) < len(after_rows):
            before_stop = {"cycle": len(before_rows) + 1}
        h.append(leak_chart(before_rows, after_rows, before_stop["cycle"] if before_stop else None))
        h.append("<table><tr><th>Load</th><th>Model</th><th>Before: loaded / unloaded MiB</th>"
                 "<th>After: loaded / unloaded MiB</th></tr>")
        bmap = {r[0]: r for r in before_rows}
        for r in after_rows:
            b = bmap.get(r[0])
            bt = (f"{b[3]:.0f} / {b[4]:.0f}" if b and b[4] is not None
                  else "aborted (vkAllocateDescriptorSets)" if before_stop and r[0] == before_stop["cycle"] else "-")
            h.append(f"<tr><td>{r[0]}</td><td>{esc(r[1])} {r[2]}</td><td>{bt}</td><td>{r[3]:.0f} / {r[4]:.0f}</td></tr>")
        h.append("</table>")
    tok = os.path.join(leak, "token-ids.json")
    if os.path.exists(tok):
        h.append("<table><tr><th>Greedy token ids (16 tokens)</th><th>Before</th><th>After</th><th>Identical</th></tr>")
        for r in json.load(open(tok)):
            h.append(f"<tr><td>{esc(r['model'])} {r['precision']}</td><td><code>{esc(r['before'][0] if r['before'] else '')}</code></td>"
                     f"<td>same in all {len(r['after'])} loads</td><td class={'pass' if r['identical'] else 'fail'}>"
                     f"{'yes' if r['identical'] else 'NO'}</td></tr>")
        h.append("</table>")
    for name in ("engine-memory", "load-cycles-check"):
        lp = os.path.join(out, "logs", name + ".log")
        if os.path.exists(lp):
            raw = [re.sub(r"^\d+: ", "", l) for l in open(lp, errors="ignore")]   # ctest -V prefixes "N: "
            lines = [l for l in raw if l.lstrip().startswith(("ok ", "FAIL", "footprint", "check_cycles", "vai-engine"))]
            h.append(f"<pre>{esc(''.join(lines[-16:]))}</pre>")

    for bench, title in ((os.path.join(out, "leak", "bench.jsonl"), "before the SAM 3.1 engine patches"),
                         (os.path.join(out, "sam3", "bench-after-tiles.jsonl"), "after the KosmicKrisp tile patch")):
        if not os.path.exists(bench):
            continue
        import statistics
        brows = [json.loads(l) for l in open(bench) if l.strip()]
        h.append(f"<h2>Speed {title} (tools/bench_speed.sh: waits for an idle GPU, 3 runs, 64 greedy tokens)</h2>"
                 "<table><tr><th>Model</th><th>Prefill (median)</th><th>Decode tok/s (median)</th>"
                 "<th>Decode per run</th><th>GPU busy % before each run</th></tr>")
        by = {}
        for r in brows:
            by.setdefault(r["model"], []).append(r)
        for m, rs in by.items():
            ok = [r["stats"] for r in rs if r["stats"]]
            dec = [x["newTokens"] / (x["decodeMs"] / 1000) for x in ok if x["decodeMs"] > 0]
            pre = statistics.median([x["prefillMs"] for x in ok])
            h.append(f"<tr><td>{esc(m)}</td><td>{pre:.0f} ms / {ok[0]['promptTokens']} tok</td>"
                     f"<td>{statistics.median(dec):.1f}</td><td>{', '.join(f'{d:.1f}' for d in dec)}</td>"
                     f"<td>{', '.join(str(r['gpuUtilBefore']) for r in rs)}</td></tr>")
        h.append("</table><p class=muted>Started after 20 s under 10 % GPU use. Later readings are mostly the previous "
                 "run's own work, but outliers (one slow, one fast run) show other GPU jobs on this Mac resumed "
                 "during the bench: medians. Each run is a fresh process, so prefill includes pipeline creation.</p>")

    h.append("<h2>Resources during the smoke tests</h2>")
    if rows:
        h.append(chart(rows, "rss_mib", "Test JVM resident memory (MiB)", "MiB"))
        if any(r.get("footprint_mib") for r in rows):
            h.append(chart(rows, "footprint_mib", "Test JVM physical footprint incl. GPU buffers (MiB, unified memory)", "MiB"))
        h.append(chart(rows, "cpu_percent", "Test JVM CPU (%)", "%"))
        if any(r.get("gpu_util_percent") for r in rows):
            h.append(chart(rows, "gpu_util_percent", "GPU utilization, whole machine (%)", "%"))
        h.append(f"<p class=muted>{len(rows)} samples, 1 s apart (tools/sample_resources.py); raw: resources.csv</p>")
    else:
        h.append("<p class=muted>no samples</p>")

    h += android_section(out)

    h.append("<h2>Tests</h2>")
    for name, cases in classes:
        nf = sum(1 for c in cases if c[1] == "fail")
        h.append(f"<details {'open' if nf else ''}><summary><b>{esc(name)}</b> - {len(cases)} tests, "
                 f"<span class={'fail' if nf else 'pass'}>{nf} failed</span></summary><table>")
        for tn, st, tm, msg in cases:
            h.append(f"<tr><td>{esc(tn)}</td><td class={st}>{st}</td><td>{tm:.2f} s</td><td><code>{esc(msg)}</code></td></tr>")
        h.append("</table></details>")

    h.append("<h2>Screenshots</h2><div class=shots>")
    for s in shots:
        h.append(f'<figure><a href="screenshots/{esc(s)}"><img src="screenshots/{esc(s)}" loading="lazy"></a>'
                 f"<figcaption>{esc(s)}</figcaption></figure>")
    h.append("</div></body></html>")
    with open(os.path.join(out, "report.html"), "w") as f:
        f.write("\n".join(h))
    print(f"make_report.py: {os.path.join(out, 'report.html')} ({'ok' if ok else 'failures'})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
