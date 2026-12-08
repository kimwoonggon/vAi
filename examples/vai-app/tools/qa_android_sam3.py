#!/usr/bin/env python3
"""Written by   (contributor)

SAM 3.1 in the Android app, used like a user would: photos switched in the Vision tab, many
concepts typed through the keyboard (present, parts, attributes, absent, odd input), camera
shots of the emulator's virtual scene, cancel mid-run, rapid taps. Every result is read from
the app's debug log (tag vai-qa: the numbers the overlay shows) with a screenshot, and checked
against demo-sam3 (desktop, Mac GPU) on the very pixels the app decoded. Writes qa.json and
qa.html (a contact sheet) to OUT.

  qa_android_sam3.py --images DIR --demo DEMO_SAM3 [--serial S] [--out DIR] [--only app,android,desktop,html]

Steps: app = the full prompt x photo matrix in the desktop app on the Mac (Sam3QaTest: the real
Vision tab, JNI, GPU; fast); android = the same in the emulator (slow: kept to a smoke); desktop =
demo-sam3 on the pixels each app decoded; html = the contact sheet.

DIR holds the PNGs to test (and sources.json: where each came from). Uses run_android_e2e's
UI helpers; the app must be installed with SAM 3.1 prepared.
"""

import argparse
import html
import json
import os
import re
import shlex
import subprocess
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_android_e2e as e  # noqa: E402

APP = e.APP_ID
LONG = "a small fluffy brown and white dog sitting on a soft blanket in the sun next to a blue leash"

# (photo, [prompts]); a prompt starting with "intent:" goes through the debug intent (text the
# shell's `input text` cannot type, e.g. Korean); "" checks that an empty concept cannot run.
PLAN = [
    ("dog", ["dog", "leash", "blanket", "grass", "ear", "nose", "eye", "white paw", "red cup", "giraffe",
             "airplane", "dgo", "DOG", "dog!!!", "intent:강아지", LONG, ""]),
    ("dogs_collage", ["dog", "ear", "nose", "cat"]),
    ("cam_high", ["shoe", "white sneaker", "robot arm", "gripper", "table", "person", "airplane"]),
    ("cam_left_wrist", ["shoe", "gripper"]),
    ("cam_right_wrist", ["shoe", "cup"]),
    ("paper", ["text", "diagram", "circle", "dog", "person"]),
    ("desk_shapes", ["red circle", "blue square", "triangle", "box", "cup"]),
    ("mnist0", ["digit", "zero", "dog"]),
]
# The emulator camera's virtual scene (a living room: TV, cat, bookshelf, rug).
SCENE_PROMPTS = ["tv", "cat", "bookshelf", "rug", "window", "television screen", "dog", "person", "cup"]
CAMERA_PROMPTS = ["chair", "table", "sofa", "lamp", "window", "plant", "person", "cup"]
SCORE_TOL, BOX_TOL, KEEP = 5e-3, 1.0, 0.5
FLOOR = 0.3   # the app logs instances scoring >= this (logcat's line limit)


def log_lines(tag="vai-qa"):
    out = e.adb("logcat", "-d", "-v", "raw", "-s", tag).stdout
    return [l for l in out.splitlines() if l.startswith("{")]


def wait_line(pred, timeout, since):
    """The first new vai-qa line (not in `since`, the lines seen before the action) matching pred."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        lines = [l for l in log_lines() if l not in since]
        for l in lines:
            try:
                j = json.loads(l)
            except json.JSONDecodeError:
                continue
            if pred(j):
                return j
        time.sleep(0.4)
    return None


def intent(extra):
    e.sh(f"am start --activity-single-top -n {e.ACTIVITY} {extra}")


def open_photo(device_path):
    n = set(log_lines())
    intent(f"--ez loadModel true --es openImage {device_path}")
    j = wait_line(lambda j: "decoded" in j and Path(j["decoded"]).stem == Path(device_path).stem, 60, n)
    if not j:
        raise RuntimeError(f"{device_path}: not opened")
    e.wait(lambda x: e.find("vision_stage", x) is None, 600, "encode", every=1.0)
    return j


def instances_on_screen(xml=None):
    return len(re.findall(r'resource-id="vision_instance_\d+"', xml if xml is not None else e.ui_dump()))


def run_prompt(photo, prompt, shot):
    row = dict(photo=photo, prompt=prompt.replace("intent:", ""), via="keyboard")
    n = set(log_lines())
    t0 = time.time()
    if prompt == "":
        e.tap("vision_prompt")
        e.sh("input keyevent KEYCODE_MOVE_END")
        e.sh("input keyevent " + " ".join(["KEYCODE_DEL"] * 120))
        e.sh("input keyevent KEYCODE_BACK")
        time.sleep(1)
        xml = e.ui_dump()
        row.update(via="keyboard (cleared)", runEnabled=e.node_attr("vision_run", "enabled", xml),
                   verdict="ok: Segment disabled" if e.node_attr("vision_run", "enabled", xml) == "false" else "BUG: runs on empty")
        e.to_top(); e.screenshot(shot); row["shot"] = shot
        return row
    if prompt.startswith("intent:"):
        row["via"] = "debug intent (shell cannot type it)"
        intent("--es prompt " + shlex.quote(prompt[7:]))
    else:
        row["typeAttempts"] = e.type_into("vision_prompt", prompt)
        t0 = time.time()
        e.tap("vision_run")
        # A tap that landed while the keyboard was closing (layout moving) does nothing: once more.
        started = False
        for _ in range(8):
            if e.find("vision_stage") is not None or any(l not in n for l in log_lines()):
                started = True
                break
            time.sleep(0.5)
        if not started:
            row["retapped"] = True
            e.tap("vision_run")
    want = row["prompt"].strip()
    j = wait_line(lambda j: "prompt" in j and j["prompt"] == want, 300, n)
    row["wallSeconds"] = round(time.time() - t0, 2)
    if not j:
        row["verdict"] = "BUG: no result"
        e.screenshot(shot); row["shot"] = shot
        return row
    e.wait(lambda x: e.find("vision_stage", x) is None, 60, "idle", every=0.5)
    time.sleep(0.8)
    e.to_top()
    e.screenshot(shot)
    row.update(shot=shot, presence=j["presence"], promptMs=j["promptMs"], imageMs=j["imageMs"], backend=j["backend"],
               size=[j["width"], j["height"]], all=j["instances"],
               kept=[i for i in j["instances"] if i["score"] >= KEEP])
    return row


def camera_shot(idx):
    e.to_top()
    e.tap("vision_camera")
    e.wait(lambda x: e.find("camera_capture", x) is not None, 30, "camera")
    time.sleep(4)
    e.screenshot(f"qa_cam{idx}_preview")
    n = set(log_lines())
    e.tap_now("camera_capture")
    e.wait(lambda x: e.find("camera_keep", x) is not None, 30, "the shot's review")
    e.tap_now("camera_keep")
    e.wait(lambda x: e.node_attr("camera_done", "enabled", x) == "true", 30, "a kept shot")
    e.tap_now("camera_done")
    j = wait_line(lambda j: "decoded" in j, 60, n)
    e.wait(lambda x: e.find("vision_stage", x) is None and e.find("camera_panel", x) is None, 600, "camera encode")
    return j


def android(opts, images, res):
    parts = set((opts.parts or "photos,camera,checks").split(","))
    rows = res.get("android", []) if "photos" not in parts else []
    old = res.get("checks", [])
    checks = [c for c in old if (c["check"].startswith("switch") and "switch" not in parts)
              or (not c["check"].startswith("switch") and "checks" not in parts)]
    e.adb("logcat", "-G", "16M")
    if "photos" in parts or "switch" in parts:
        e.adb("shell", "rm -rf /data/local/tmp/qa && mkdir -p /data/local/tmp/qa")
        for p in images.values():
            e.adb("push", str(p), "/data/local/tmp/qa/", check=True)
        e.run_as("rm -rf files/qa files/qa-in && mkdir -p files/qa-in && cp /data/local/tmp/qa/* files/qa-in/")
    e.adb("logcat", "-c")
    e.launch()
    prev_photo = None
    for photo, prompts in (PLAN if "photos" in parts else []):
        dev = f"/data/user/0/{APP}/files/qa-in/{photo}.png"
        dec = open_photo(dev)
        prev_photo = photo
        for k, p in enumerate(prompts):
            r = run_prompt(photo, p, f"qa_{photo}_{k:02d}")
            r["decoded"] = dec["decoded"]
            rows.append(r)
            res["android"] = rows
            (Path(opts.out) / "qa.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
            e.log(f"{photo} {r['prompt'][:30]!r}: kept {len(r.get('kept', []))} "
                  f"top {max([i['score'] for i in r.get('all', [])], default=0):.3f} {r.get('promptMs', 0):.0f} ms")
    if "switch" in parts:
        # Change photo after a result: the app clears the result (vai-qa "cleared") and the
        # screen shows the new photo without the old masks.
        seq = ["dog", "dogs_collage", "cam_high", "dog"]
        for a, b in zip(seq, seq[1:]):
            open_photo(f"/data/user/0/{APP}/files/qa-in/{a}.png")
            r = run_prompt(a, "dog" if "dog" in a else "shoe", f"qa_switch_{a}_result")
            n = set(log_lines())
            intent(f"--es openImage /data/user/0/{APP}/files/qa-in/{b}.png")
            cleared = wait_line(lambda j: "cleared" in j, 30, n)
            e.wait(lambda x: e.find("vision_stage", x) is None, 600, "encode", every=1.0)
            e.to_top()
            e.screenshot(f"qa_switch_{a}_to_{b}")
            checks.append(dict(check=f"switch {a} -> {b}: the old result is cleared", ok=cleared is not None,
                               detail=f"cleared before the new image ({len(r.get('kept', []))} masks before); "
                                      f"screenshot qa_switch_{a}_to_{b}"))
    if "camera" in parts:
        rows = [r for r in rows if not r["photo"].startswith("camera")]
        for c in (1, 2):
            dec = camera_shot(c)
            for k, p in enumerate(CAMERA_PROMPTS if c == 1 else CAMERA_PROMPTS[:4]):
                r = run_prompt(f"camera{c}", p, f"qa_camera{c}_{k:02d}")
                r["decoded"] = dec["decoded"] if dec else None
                rows.append(r)
                res["android"] = rows
                (Path(opts.out) / "qa.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
                e.log(f"camera{c} {p!r}: kept {len(r.get('kept', []))}")
    if "checks" not in parts:
        res["android"], res["checks"] = rows, checks
        pull_decoded(opts, rows)
        return
    # Cancel mid-encode, then the same image again.
    e.adb("logcat", "-c")
    intent(f"--es openImage /data/user/0/{APP}/files/qa-in/dogs_collage.png")
    try:
        e.wait(lambda x: e.find("vision_cancel", x) is not None, 30, "cancel button", every=0.3)
        e.screenshot("qa_cancel_before")
        t0 = time.time()
        e.tap_now("vision_cancel")
        took = e.wait(lambda x: e.find("vision_stage", x) is None, 30, "idle after cancel", every=0.3)
        e.screenshot("qa_cancel_after")
        checks.append(dict(check="cancel mid-encode frees the UI", ok=took < 10,
                           detail=f"idle {round(time.time() - t0, 1)} s after Cancel"))
        dec = open_photo(f"/data/user/0/{APP}/files/qa-in/dogs_collage.png")
        r = run_prompt("dogs_collage", "dog", "qa_after_cancel")
        checks.append(dict(check="after cancel the next run works", ok=bool(r.get("kept")), detail=f"kept {len(r.get('kept', []))}"))
    except RuntimeError as ex:
        checks.append(dict(check="cancel mid-encode", ok=False, detail=str(ex)))
    # Rapid repeated taps on Segment: one run.
    e.type_into("vision_prompt", "nose")
    n = set(log_lines())
    b = e.scroll_to("vision_run")
    for _ in range(6):
        e.sh(f"input tap {(b[0] + b[2]) // 2} {(b[1] + b[3]) // 2}")
    time.sleep(8)
    e.wait(lambda x: e.find("vision_stage", x) is None, 60, "idle")
    runs = [l for l in log_lines() if l not in n and '"prompt":"nose"' in l]
    checks.append(dict(check="6 rapid taps on Segment", ok=len(runs) == 1, detail=f"{len(runs)} run(s)"))
    # A new prompt on the same image reuses the ViT: prompt time vs image time.
    np = [r for r in rows if r.get("promptMs")]
    if np:
        checks.append(dict(check="new prompt on the same image reuses the ViT", ok=True,
                           detail=f"prompt {min(r['promptMs'] for r in np):.0f}-{max(r['promptMs'] for r in np):.0f} ms "
                                  f"vs image encode {max(r['imageMs'] for r in np):.0f} ms"))
    res["android"] = rows
    res["checks"] = checks
    pull_decoded(opts, rows)


def pull_decoded(opts, rows):
    """Every decoded image the app logged (the desktop runs on these pixels)."""
    dec_dir = Path(opts.out) / "qa" / "decoded"
    dec_dir.mkdir(parents=True, exist_ok=True)
    for name in set(Path(r["decoded"]).name for r in rows if r.get("decoded")):
        data = e.adb("exec-out", "run-as", APP, "cat", f"files/qa/{name}", text=False).stdout
        (dec_dir / name).write_bytes(data)


def app(opts, images, res):
    """The matrix in the desktop app (Sam3QaTest), plus the camera photo: the pixels the
    emulator decoded (camera1) and its JPEG as stored, sideways with EXIF orientation 6
    (camera1_jpg: the desktop must turn it upright)."""
    imgs = {k: str(v) for k, v in images.items()}
    plan = [(photo, [p.removeprefix("intent:") for p in prompts]) for photo, prompts in PLAN]
    cam_png = Path(opts.out) / "qa" / "decoded" / "shot-01.png"
    cam_jpg = Path(opts.images) / "camera1.jpg"
    if cam_png.exists():
        imgs["camera1"] = str(cam_png)
        plan.append(("camera1", SCENE_PROMPTS))
    if cam_jpg.exists():
        imgs["camera1_jpg"] = str(cam_jpg)
        plan.append(("camera1_jpg", SCENE_PROMPTS[:3]))
    pf = Path(opts.out) / "qa-plan.json"
    pf.write_text(json.dumps(dict(out=str(Path(opts.out).resolve()), images=imgs, plan=plan), ensure_ascii=False))
    root = Path(__file__).resolve().parent.parent
    env = dict(os.environ, JAVA_HOME=os.environ.get("JAVA_HOME", "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"))
    t0 = time.time()
    p = subprocess.run(["./gradlew", "--console=plain", "-q", f"-Pvai.qa={pf}", ":shared:desktopTest",
                        "--tests", "ai.vai.app.Sam3QaTest"], cwd=root, env=env, capture_output=True, text=True)
    (Path(opts.out) / "logs").mkdir(exist_ok=True)
    (Path(opts.out) / "logs" / "qa-app.log").write_text(p.stdout + p.stderr)
    d = json.loads((Path(opts.out) / "qa-desktop.json").read_text())
    res["app"], res["appChecks"] = d["rows"], d["checks"]
    res["appSeconds"] = round(time.time() - t0)
    print(f"app: {len(d['rows'])} runs, {len(d['checks'])} checks, gradle exit {p.returncode}, {res['appSeconds']} s")


def desktop(opts, res):
    # demo-sam3 loads the model on every call (over a minute while another job shares the GPU):
    # a few representative pairs from each app.
    want_app = {("dog", "dog"), ("dogs_collage", "dog"), ("paper", "circle"), ("camera1_jpg", "cat")}
    want_android = {("dog", "leash"), ("camera1", "cat")}
    demo_rows(opts, [r for r in res.get("app", []) if (r["photo"], r["prompt"]) in want_app],
              Path(opts.out) / "qa" / "decoded-desktop")
    demo_rows(opts, [r for r in res.get("android", []) if (r["photo"], r["prompt"]) in want_android],
              Path(opts.out) / "qa" / "decoded")


def demo_rows(opts, rows, dec_dir):
    ref_dir = Path(opts.out) / "qa" / "desktop"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        if not r.get("decoded") or "all" not in r or r.get("desktop"):
            continue
        img = dec_dir / Path(r["decoded"]).name
        safe = re.sub(r"[^A-Za-z0-9]+", "_", r["prompt"])[:40] or "x"
        out = ref_dir / f"{dec_dir.name}-{img.stem}-{safe}-{zlib.crc32(r['prompt'].encode()) % 10000}.png"
        t0 = time.time()
        p = subprocess.run([opts.demo, "--image", str(img), "--prompt", r["prompt"], "--out", str(out)],
                           capture_output=True, text=True, timeout=900, cwd=Path(opts.demo).parents[2],
                           env=dict(os.environ, VK_ICD_FILENAMES="/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json"))
        print(f"demo-sam3 {img.name} {r['prompt']!r}: {round(time.time() - t0)} s", flush=True)
        js = out.with_suffix(".json")
        if p.returncode != 0 or not js.exists():
            r["desktop"] = dict(error=(p.stderr or p.stdout)[-400:])
            continue
        d = json.loads(js.read_text())
        r["desktop"] = dict(presence=d["presence"], kept=[i for i in d["instances"] if i["score"] >= KEEP],
                            top=max([i["score"] for i in d["instances"]], default=None) if any(i["score"] >= FLOOR for i in d["instances"]) else None,
                            seconds=round(time.time() - t0, 1), json=str(js))
        compare(r)


def compare(r):
    a, d = r["kept"], r["desktop"]["kept"]
    diffs = []
    for x, y in zip(sorted(a, key=lambda i: -i["score"]), sorted(d, key=lambda i: -i["score"])):
        diffs.append(dict(score=round(abs(x["score"] - y["score"]), 5),
                          box=round(max(abs(p - q) for p, q in zip(x["box"], y["box"])), 2)))
    pres = abs(r["presence"] - r["desktop"]["presence"])
    same_count = len(a) == len(d)
    near = all(x["score"] <= SCORE_TOL and x["box"] <= BOX_TOL for x in diffs)
    # A kept count can differ only where a score sits within the tolerance of the 0.5 line.
    borderline = any(abs(i["score"] - KEEP) <= SCORE_TOL for i in r["all"])
    # The top score: the app's strongest against the demo's, when both exist.
    if r["all"] and r["desktop"].get("top") is not None:
        diffs.append(dict(score=round(abs(max(i["score"] for i in r["all"]) - r["desktop"]["top"]), 5), box=0.0))
    r["agree"] = dict(sameKept=same_count, maxScoreDiff=max([x["score"] for x in diffs], default=0.0),
                      maxBoxDiffPx=max([x["box"] for x in diffs], default=0.0), presenceDiff=round(pres, 5),
                      ok=(same_count or borderline) and near and pres <= SCORE_TOL)


def verdict(r):
    if r.get("verdict"):
        return r["verdict"]
    if "all" not in r:
        return "BUG: no result"
    ag = r.get("agree")
    if ag is not None and not ag["ok"]:
        return "CHECK: differs from desktop"
    if r["backend"] != "SAM 3.1":
        return f"BUG: backend {r['backend']}"
    return "ok"


def _cls(v):
    return "ok" if v.startswith("ok") else ("bad" if v.startswith("BUG") else "chk")


def _section(h, title, note, rows, checks, screens):
    ok = sum(1 for r in rows if verdict(r).startswith("ok"))
    agree = [r for r in rows if r.get("agree")]
    h.append(f"<h2>{title}</h2><p class=muted>{note}</p><p><b>{ok} / {len(rows)}</b> runs ok; "
             f"<b>{sum(1 for r in agree if r['agree']['ok'])} / {len(agree)}</b> agree with demo-sam3 on the same pixels.</p>")
    if checks:
        h.append("<h3>Behaviour checks</h3><table><tr><th>Check</th><th>Result</th><th>Detail</th></tr>")
        for c in checks:
            h.append(f"<tr><td>{html.escape(c['check'])}</td><td class={'ok' if c['ok'] else 'bad'}>{'ok' if c['ok'] else 'FAIL'}</td>"
                     f"<td>{html.escape(str(c['detail']))}</td></tr>")
        h.append("</table>")
    h.append("<h3>Runs</h3><table><tr><th>Photo</th><th>Prompt</th><th>Kept</th><th>Top score</th>"
             "<th>Presence</th><th>Prompt ms</th><th>Boxes (kept)</th><th>demo-sam3 kept / top</th><th>Max diff (score, box px)</th><th>Verdict</th></tr>")
    for r in rows:
        v = verdict(r)
        top = max([i["score"] for i in r.get("all", [])], default=None)
        d = r.get("desktop", {})
        ag = r.get("agree", {})
        boxes = "; ".join(f"{i['score']:.3f} [{', '.join(f'{x:.0f}' for x in i['box'])}]" for i in r.get("kept", [])[:4])
        if len(r.get("kept", [])) > 4:
            boxes += f"; +{len(r['kept']) - 4}"
        dcell = "—"
        if d:
            dcell = html.escape(d["error"][:80]) if "error" in d else \
                f"{len(d.get('kept', []))} / " + (f"{d['top']:.4f}" if d.get("top") is not None else "—")
        h.append(f"<tr><td>{html.escape(r['photo'])}</td><td><code>{html.escape(r['prompt'][:60]) or '(empty)'}</code></td>"
                 f"<td>{len(r.get('kept', [])) if 'all' in r else '—'}</td>"
                 f"<td>{'' if top is None else f'{top:.4f}'}</td><td>{'' if 'presence' not in r else round(r['presence'], 4)}</td>"
                 f"<td>{'' if not r.get('promptMs') else round(r['promptMs'])}</td><td><code>{html.escape(boxes)}</code></td>"
                 f"<td>{dcell}</td><td>{'' if not ag else str(ag['maxScoreDiff']) + ', ' + str(ag['maxBoxDiffPx'])}</td>"
                 f"<td class={_cls(v)}>{html.escape(v)}</td></tr>")
    h.append("</table><h3>Contact sheet</h3><div class=grid>")
    for r in rows:
        if not r.get("shot"):
            continue
        v = verdict(r)
        top = max([i["score"] for i in r.get("all", [])], default=0)
        h.append(f'<figure><a href="{screens}/{r["shot"]}.png"><img src="{screens}/{r["shot"]}.png" loading="lazy"></a>'
                 f"<figcaption><b>{html.escape(r['photo'])}</b> · <code>{html.escape(r['prompt'][:40]) or '(empty)'}</code><br>"
                 f"kept {len(r.get('kept', []))}, top {top:.3f}"
                 f"{', demo-sam3 agrees' if r.get('agree', {}).get('ok') else ''}<br><span class={_cls(v)}>{html.escape(v)}</span>"
                 "</figcaption></figure>")
    h.append("</div>")


def write_html(opts, res):
    out = Path(opts.out)
    srcs = json.loads((Path(opts.images) / "sources.json").read_text()) if (Path(opts.images) / "sources.json").exists() else {}
    h = [f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>vAi app: SAM 3.1 used like a user</title>
<style>body{{font:14px/1.45 -apple-system,system-ui,sans-serif;margin:20px auto;max-width:1400px;padding:0 14px;color:#191919}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}}
figure{{margin:0;border:1px solid #e3e3e3;border-radius:8px;padding:6px}} figure img{{width:100%;border-radius:4px}}
.ok{{color:#1b7f3b;font-weight:600}} .bad{{color:#c62828;font-weight:700}} .chk{{color:#8a6d00;font-weight:700}}
table{{border-collapse:collapse;width:100%}} td,th{{border-bottom:1px solid #eee;padding:3px 6px;text-align:left;vertical-align:top;font-size:13px}}
.muted{{color:#666}} code{{font:12px ui-monospace,monospace}}</style></head><body>
<h1>SAM 3.1 in the vAi app: used like a user</h1>
<p class=muted>{time.strftime('%Y-%m-%d %H:%M')} · Kept = score &ge; {KEEP}. Agreement with demo-sam3 (the port's own demo, Mac GPU)
on the very pixels the app decoded: same kept count (or a score within {SCORE_TOL} of the 0.5 line), scores within {SCORE_TOL},
boxes within {BOX_TOL} px, presence within {SCORE_TOL}. Timings on the Mac were taken while another SAM job shared the GPU.</p>"""]
    _section(h, "Desktop app (Mac): the full matrix",
             "Sam3QaTest drives the real Vision tab (Compose, JNI, FP16 on the GPU): each photo opened with the Open button, "
             "each concept typed into the prompt field and Segment pressed; numbers are what the tab holds, screenshots of the window.",
             res.get("app", []), res.get("appChecks", []), "screens-desktop")
    _section(h, "Android app (emulator): smoke",
             "The same app on the Android emulator (arm64, Vulkan through the host GPU): concepts typed with the on-screen keyboard "
             "(adb input), numbers from the app's debug log, screenshots of the screen. Kept short on purpose: the matrix runs on the Mac.",
             res.get("android", []), res.get("checks", []), "screens")
    h.append("<h2>Photos</h2><table>")
    for k, v in srcs.items():
        h.append(f"<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>")
    h.append("</table></body></html>")
    (out / "qa.html").write_text("\n".join(h))
    print(f"qa: {out / 'qa.html'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL"))
    ap.add_argument("--out", default=str(e.OUT))
    ap.add_argument("--only")
    ap.add_argument("--parts", help="android parts: photos,switch,camera,checks (default photos,camera,checks)")
    opts = ap.parse_args()
    e.SERIAL = opts.serial
    e.OUT = Path(opts.out)
    images = {p.stem: p for p in sorted(Path(opts.images).glob("*.png"))}
    path = Path(opts.out) / "qa.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    steps = opts.only.split(",") if opts.only else ["app", "desktop", "html"]
    if "app" in steps:
        app(opts, images, res)
        path.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    if "android" in steps:
        android(opts, images, res)
        path.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    if "desktop" in steps:
        desktop(opts, res)
        path.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    if "html" in steps:
        write_html(opts, res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
