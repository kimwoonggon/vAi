#!/usr/bin/env python3
"""Written by   (contributor)

The Android app end to end on one device (the emulator or a phone), from the APK to the
UI, with a screenshot per step. Adapted from examples/android-vla/tools/run_android_e2e.py
(uiautomator taps by test tag, the Photo Picker, the camera permission, the keyboard's
language switch). Results go to OUT (git-ignored; device details stay there).

  run_android_e2e.py [--serial S] [--out DIR] [--only step,...] [--no-install]

Steps (in order):
  setup     device settings (screen on, keyboard shown with a hardware keyboard, no stylus
            tutorial, Korean app locale), install the APK, camera permission
  vulkan    vai-app-vkinfo: the emulator's Vulkan against vAi's needs
  models    text models (pushed to /data/local/tmp/vai-models) into the app's files,
            SHA-256 against the Mac's; SAM 3.1 through the Models tab's Prepare (import
            from external files/import/sam3, SHA-256 against convert.json, in the app)
  golden    the app's self-test: Sam3GoldenCheck on the demo-sam3 PNG goldens
  vision    gallery photo -> "dog"; new prompt "leash" on it (no ViT); sliders; export;
            camera shot (virtual scene) -> segment; batch of 4 photos -> "shoe"
  chat      VLM (LFM2.5-VL 450M) with a photo, LLM (Gemma 3 1B)
  cycles    load / unload cycles in one process: LFM2.5-VL, Gemma 3 1B, SAM 3.1, twice
  memory    PSS per stage (dumpsys meminfo) collected along the way -> memory.json
  faceswap  the Face swap tab (not in the default run; --only faceswap): convert-checkpoint.py's
            folder (--faceswap-dir) pushed to external files/import/faceswap, installed by the
            Models tab (import + SHA-256, then the SHA-256 check), the consent dialog ticked,
            then src.png's face into team.jpg's nine faces through the tab (debug intent: the
            reference added and the photo opened as their buttons do, --faceswap-runs swaps).
            The result is pulled and compared with faceswap-reference.py's (the conformance
            golden e2e-team): PSNR >= 40 dB over the pixels the reference changed, < 1 % of the
            rest changed by > 8 (verify.h, END TO END). Timings -> e2e.json "faceswap".
            Then the buttons on that result: Undo (back to the photo), Redo, the photo's X
            and the snackbar's Undo, and a camera shot as the photo (the emulator's virtual
            scene has nobody in it: the tab must say so).
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent.parent
APP_ID = "ai.vai.app"
ACTIVITY = f"{APP_ID}/ai.vai.app.android.MainActivity"
ADB = os.path.expanduser("~/Library/Android/sdk/platform-tools/adb")
OUT = Path(os.environ.get("VAI_APP_RESULT_DIR", HERE / "build" / "e2e")) / "android"
GOLDEN = None   # <OUT>/../sam3/golden/png, made by tools/sam3_goldens.sh
SERIAL = None
LOG = []
MEM = []


def adb(*args, check=False, timeout=600, text=True):
    cmd = [ADB] + (["-s", SERIAL] if SERIAL else []) + list(args)
    r = subprocess.run(cmd, capture_output=True, text=text, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"adb {' '.join(args)}: {r.stderr or r.stdout}")
    return r


def sh(cmd, timeout=600):
    return adb("shell", cmd, timeout=timeout)


def log(msg):
    print(f"[e2e] {msg}", flush=True)
    LOG.append(msg)


def screenshot(name):
    (OUT / "screens").mkdir(parents=True, exist_ok=True)
    p = OUT / "screens" / f"{name}.png"
    p.write_bytes(adb("exec-out", "screencap", "-p", text=False).stdout)
    return p


def pss(stage):
    """The app's PSS and the system's view (dumpsys meminfo), in MiB."""
    out = sh(f"dumpsys meminfo {APP_ID}").stdout
    m = re.search(r"TOTAL PSS:\s+(\d+)", out) or re.search(r"TOTAL\s+(\d+)", out)
    gl = re.search(r"GL mtrack\s+(\d+)", out)
    gfx = re.search(r"Gfx dev\s+(\d+)", out)
    row = dict(stage=stage, pssMiB=round(int(m.group(1)) / 1024, 1) if m else None,
               glMtrackMiB=round(int(gl.group(1)) / 1024, 1) if gl else None,
               gfxDevMiB=round(int(gfx.group(1)) / 1024, 1) if gfx else None, t=time.time())
    MEM.append(row)
    return row


# --------------------------------------------------------------------------- UI
def ui_dump():
    for _ in range(3):
        sh("uiautomator dump /sdcard/ui.xml >/dev/null 2>&1")
        xml = sh("cat /sdcard/ui.xml").stdout
        if xml.startswith("<?xml"):
            return xml
        time.sleep(1)
    return ""


def find(tag, xml=None):
    xml = xml if xml is not None else ui_dump()
    for node in re.finditer(r"<node [^>]*>", xml):
        n = node[0]
        if f'resource-id="{tag}"' in n:
            b = re.search(r'bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', n)
            return tuple(map(int, b.groups()))
    return None


def find_node(pattern, xml):
    for node in re.finditer(r"<node [^>]*>", xml):
        n = node[0]
        if re.search(pattern, n):
            b = re.search(r'bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', n)
            if b:
                return tuple(map(int, b.groups()))
    return None


def node_attr(tag, attr, xml):
    for node in re.finditer(r"<node [^>]*>", xml):
        n = node[0]
        if f'resource-id="{tag}"' in n:
            m = re.search(attr + r'="([^"]*)"', n)
            return m.group(1) if m else None
    return None


def texts(xml):
    return re.findall(r' text="([^"]+)"', xml)


def tap_bounds(b):
    sh(f"input tap {(b[0] + b[2]) // 2} {(b[1] + b[3]) // 2}")


def screen_size():
    sizes = re.findall(r"(\d+)x(\d+)", sh("wm size").stdout)
    return (int(sizes[-1][0]), int(sizes[-1][1])) if sizes else (1080, 2400)


def swipe(up=True):
    w, h = screen_size()
    a, b = int(h * 0.75), int(h * 0.35)
    if not up:
        a, b = b, a
    sh(f"input swipe {w // 2} {a} {w // 2} {b} 300")
    time.sleep(0.8)


def scroll_to(tag, tries=8, up=True):
    for _ in range(tries):
        b = find(tag)
        if b:
            return b
        swipe(up)
    raise RuntimeError(f"UI element '{tag}' not found")


def tap(tag, tries=8, up=True):
    b = scroll_to(tag, tries, up)
    w, h = screen_size()
    # Under the bottom navigation bar: bring it up first.
    if (b[1] + b[3]) // 2 > h * 0.86:
        swipe(True)
        b = scroll_to(tag, tries, up)
    tap_bounds(b)
    time.sleep(0.6)


def tap_now(tag, timeout=5):
    """Taps an element that must already be on screen (a menu entry): no scrolling, which
    would close the menu."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        b = find(tag)
        if b:
            tap_bounds(b)
            time.sleep(0.6)
            return
        time.sleep(0.5)
    raise RuntimeError(f"UI element '{tag}' not on screen")


def to_top():
    for _ in range(4):
        swipe(False)


def wait(cond, timeout, what, every=1.5):
    t0 = time.time()
    while time.time() - t0 < timeout:
        xml = ui_dump()
        if cond(xml):
            return time.time() - t0
        time.sleep(every)
    raise RuntimeError(f"timeout ({timeout} s) waiting for {what}")


def type_into(tag, value):
    """Types into a text field; the emulator's Gboard follows the app's Korean locale and may
    compose the letters as Hangul, so on a mismatch the keyboard's language is switched."""
    for attempt in range(4):
        tap(tag)
        time.sleep(1.5)
        xml = ui_dump()
        if "Try out your stylus" in xml or "스타일러스" in xml:
            sh("input keyevent KEYCODE_BACK")
            time.sleep(1)
            continue
        sh("input keyevent KEYCODE_MOVE_END")
        sh("input keyevent " + " ".join(["KEYCODE_DEL"] * 60))
        sh("input text " + shlex.quote(value.replace(" ", "%s")))
        time.sleep(1.2)
        xml = ui_dump()
        if node_attr(tag, "text", xml) == value or f'text="{value}"' in xml:
            sh("input keyevent KEYCODE_BACK")   # the keyboard away
            time.sleep(1)
            return attempt + 1
        sh("input keyevent KEYCODE_LANGUAGE_SWITCH")
        time.sleep(1)
    raise RuntimeError(f"could not type '{value}' into {tag}")


def in_app(xml=None):
    xml = xml if xml is not None else ui_dump()
    return f'package="{APP_ID}"' in xml and "tab_Vision" in xml


def back_to_app(tries=4):
    for _ in range(tries):
        if in_app():
            return True
        sh("input keyevent KEYCODE_BACK")
        time.sleep(1.5)
    return in_app()


def picker_select(names=None, count=1):
    """In the system Photo Picker: the photos whose content-desc holds one of names (or the
    first count thumbnails), then Add / Done."""
    wait(lambda x: "providers.media" in x or "photopicker" in x.lower(), 25, "the photo picker")
    time.sleep(2)
    xml = ui_dump()
    picked = 0
    nodes = [n[0] for n in re.finditer(r"<node [^>]*>", xml)]
    thumbs = [n for n in nodes if re.search(r'content-desc="[^"]*(Photo|사진)[^"]*"', n)]
    for n in thumbs:
        if picked >= count:
            break
        b = re.search(r'bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', n)
        tap_bounds(tuple(map(int, b.groups())))
        picked += 1
        time.sleep(1.0)
        if count == 1:
            break
    if not picked:
        raise RuntimeError("no photo in the picker grid")
    time.sleep(1.2)
    xml = ui_dump()
    done = find_node(r'(text="(Add|Done|추가|완료)( \(\d+\))?"|resource-id="[^"]*:id/button_add")', xml)
    if done:
        tap_bounds(done)
        time.sleep(2)
    if not back_to_app(2):
        raise RuntimeError("still in the picker after choosing")
    return picked


def pick_model(category, model_id):
    """The Models tab's two dropdowns: category, then the model (one card for it)."""
    to_top()
    tap("models_category"); time.sleep(0.8); tap_now(f"models_category_{category}"); time.sleep(0.8)
    tap("models_pick_picker"); time.sleep(0.8); tap_now(f"models_pick_{model_id}"); time.sleep(1)


def chat_model(model_id):
    """A chat tab's model dropdown (in the settings panel on a phone)."""
    xml = ui_dump()
    if find("chat_model_picker", xml) is None and find("chat_settings_toggle", xml):
        tap("chat_settings_toggle")
    tap("chat_model_picker"); time.sleep(0.8); tap_now(f"chat_model_{model_id}"); time.sleep(0.8)
    if find("chat_settings_toggle"):
        tap("chat_settings_toggle")


def launch(selftest=None):
    sh(f"am force-stop {APP_ID}")
    extra = f" --es selftest {selftest}" if selftest else ""
    sh(f"am start -W -n {ACTIVITY}{extra}")
    wait(lambda x: "tab_Vision" in x, 60, "the app")
    time.sleep(1.5)


def run_as(cmd, timeout=1800):
    return sh(f"run-as {APP_ID} sh -c {shlex.quote(cmd)}", timeout=timeout)


def lib_dir():
    d = re.search(r"legacyNativeLibraryDir=(\S+)", sh(f"pm dump {APP_ID}").stdout).group(1)
    return d + "/arm64"


# --------------------------------------------------------------------------- steps
def step_setup(opts, res):
    if not opts.no_install:
        apk = HERE / "androidApp/build/outputs/apk/debug/androidApp-debug.apk"
        adb("install", "-r", str(apk), check=True, timeout=600)
    sh("settings put system screen_off_timeout 1800000; svc power stayon true; input keyevent KEYCODE_WAKEUP; "
       "wm dismiss-keyguard; settings put secure stylus_handwriting_enabled 0; "
       "settings put secure show_ime_with_hard_keyboard 1; "
       f"cmd locale set-app-locales {APP_ID} --locales ko-KR; cmd uimode night no; settings put system font_scale 1.0")
    sh(f"pm grant {APP_ID} android.permission.CAMERA")
    res["device"] = dict(
        sdk=sh("getprop ro.build.version.sdk").stdout.strip(),
        emulator=sh("getprop ro.kernel.qemu").stdout.strip() == "1" or "ranchu" in sh("getprop ro.hardware").stdout,
        memTotalKiB=int(re.search(r"MemTotal:\s+(\d+)", sh("cat /proc/meminfo").stdout).group(1)),
        slicing=sh("getprop debug.vai.slice").stdout.strip() or "default 16,1",
    )
    launch()
    screenshot("00_start")


def step_vulkan(opts, res):
    out = run_as(f"{lib_dir()}/libvai_app_vkinfo.so").stdout
    first = json.loads(out.splitlines()[0])
    (OUT / "vkinfo.json").write_text(out)
    d = first["devices"][0]
    res["vulkan"] = {k: d.get(k) for k in ("name", "api", "driverName", "driverInfo", "driverId", "synchronization2",
                                           "shaderFloat16", "storageBuffer16BitAccess", "subgroupSizeControl",
                                           "cooperativeMatrix", "maxMemoryAllocationSize", "maxMemoryAllocationCount",
                                           "meetsVaiRequirements", "missing")}
    log(f"vulkan: {d['name']} {d['api']} {d['driverName']} meets={d['meetsVaiRequirements']} missing={d['missing']!r}")


def step_models(opts, res):
    import hashlib
    rows = []
    models = Path.home() / "Library/Application Support/vai-app/models"
    for m in ("lfm2vl-450m", "gemma3-1b"):
        run_as(f"mkdir -p files/models/{m} && cp /data/local/tmp/vai-models/{m}/* files/models/{m}/")
        got = run_as(f"sha256sum files/models/{m}/model.safetensors").stdout.split()[0]
        h = hashlib.sha256()
        with open(models / m / "model.safetensors", "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        rows.append(dict(model=m, sha256=got, matchesMac=got == h.hexdigest()))
    run_as("rm -rf files/models/sam3")   # Prepare (import + SHA-256) from scratch, as a user would
    launch()
    tap("tab_Models")
    time.sleep(1.5)
    pick_model("VISION", "sam3")
    screenshot("01_models")
    xml = ui_dump()
    t0 = time.time()
    if True:
        tap("models_download_sam3")
        time.sleep(3)
        screenshot("02_models_sam3_preparing")
        wait(lambda x: find("models_download_sam3", x) is None and find("models_cancel_sam3", x) is None, 1200,
             "SAM 3.1 prepared", every=3)
    took = time.time() - t0
    time.sleep(1)
    if not in_app():
        raise RuntimeError("left the app during Prepare")
    tap("models_verify_sam3")
    t1 = time.time()
    time.sleep(2)
    wait(lambda x: node_attr("models_verify_sam3", "enabled", x) == "true" or find("models_verify_sam3", x) is None,
         600, "SHA-256 check", every=2)
    verify_s = round(time.time() - t1, 1)
    screenshot("03_models_sam3_verified")
    state = run_as("ls -l files/models/sam3/ && sha256sum files/models/sam3/model.safetensors").stdout
    want = json.loads(sh(f"cat /sdcard/Android/data/{APP_ID}/files/import/sam3/convert.json").stdout)["model.safetensors_sha256"]
    got = re.search(r"([0-9a-f]{64})\s+files/models/sam3/model.safetensors", state)
    rows.append(dict(model="sam3", prepareSeconds=round(took, 1), verifySeconds=verify_s,
                     verifyText=[t for t in texts(ui_dump()) if "SHA" in t or "확인" in t], sha256=got.group(1) if got else None,
                     matchesConvertJson=bool(got) and got.group(1) == want))
    res["models"] = rows
    log(f"models: {rows}")


def step_golden(opts, res):
    adb("shell", "mkdir -p /data/local/tmp/vai-golden")
    files = [p for p in GOLDEN.iterdir() if p.suffix in (".png", ".json") and not p.name.startswith("demo-") or
             (p.name.startswith("demo-") and p.suffix == ".json")]
    for p in files:
        adb("push", str(p), "/data/local/tmp/vai-golden/", check=True)
    run_as("rm -rf files/golden files/results/sam3-golden.json && mkdir -p files/golden && cp /data/local/tmp/vai-golden/* files/golden/")
    launch(selftest="sam3-golden")
    t0 = time.time()
    samples = []
    while time.time() - t0 < 1200:
        out = run_as("cat files/results/sam3-golden.json 2>/dev/null").stdout
        if out.startswith("{"):
            break
        samples.append(pss(f"golden +{int(time.time() - t0)} s"))
        time.sleep(3)
    else:
        raise RuntimeError("self-test did not finish")
    j = json.loads(out)
    (OUT / "sam3-golden.json").write_text(json.dumps(j, indent=1))
    screenshot("04_selftest_done")
    res["golden"] = dict(passed=j.get("passed"), failures=j.get("failures"), loadMs=j.get("loadMs"),
                         wallSeconds=round(time.time() - t0, 1), peakPssMiB=max((s["pssMiB"] or 0) for s in samples) if samples else None)
    log(f"golden: passed={j.get('passed')} failures={j.get('failures')}")


def wait_vision_idle(timeout):
    return wait(lambda x: find("vision_stage", x) is None and find("vision_run", x) is not None
                and node_attr("vision_run", "enabled", x) in ("true", None), timeout, "vision idle", every=1.0)


def open_by_intent(local_png, concept):
    """dog.png (a demo-sam3 golden input) into the Vision tab through the debug intent, as the
    Open button would, then the concept; returns the app's logged numbers."""
    adb("push", str(local_png), "/data/local/tmp/e2e-open.png", check=True)
    run_as("mkdir -p files/e2e && cp /data/local/tmp/e2e-open.png files/e2e/" + local_png.name)
    adb("logcat", "-c")
    sh(f"am force-stop {APP_ID}")
    t0 = time.time()
    sh(f"am start -n {ACTIVITY} --ez loadModel true --es openImage /data/user/0/{APP_ID}/files/e2e/{local_png.name} --es prompt {concept}")
    line = None
    while time.time() - t0 < 600:
        out = adb("logcat", "-d", "-s", "vai-app").stdout
        m = re.search(r"opened .*", out)
        if m:
            line = m.group(0)
            break
        time.sleep(1)
    if not line:
        raise RuntimeError("the app did not open the image")
    secs = round(time.time() - t0, 1)
    inst = re.search(r"instances=(.*)$", line).group(1)
    found = [dict(score=float(a), box=[float(v) for v in b.split(",")])
             for a, b in (x.split("@") for x in inst.split(";") if "@" in x)]
    return dict(seconds=secs, presence=float(re.search(r"presence=([0-9.]+)", line).group(1)),
                error=re.search(r"error=([^,]*)", line).group(1), instances=found)


def compare_to_golden(found, golden_json, keep=0.5):
    g = json.loads(Path(golden_json).read_text())
    want = [i for i in g["instances"] if i["score"] >= keep]
    got = [i for i in found if i["score"] >= keep]
    rows = []
    for w, f in zip(want, got):
        rows.append(dict(scoreDiff=round(abs(w["score"] - f["score"]), 6),
                         boxMaxDiffPx=round(max(abs(a - b) for a, b in zip(w["box"], f["box"])), 3)))
    return dict(keptWant=len(want), keptGot=len(got), rows=rows, presenceWant=g["presence"],
                ok=len(want) == len(got) and all(r["scoreDiff"] <= 5e-3 and r["boxMaxDiffPx"] <= 1 for r in rows))


def step_vision(opts, res):
    rows = {}
    # dog.png -> "dog": the same numbers as demo-sam3 (load + encode + prompt in one go)
    pss("vision start")
    r = open_by_intent(GOLDEN / "dog.png", "dog")
    r["vsDemo"] = compare_to_golden(r["instances"], GOLDEN / "demo-dog-dog.json")
    r["vsDemo"]["presenceDiff"] = round(abs(r["presence"] - r["vsDemo"]["presenceWant"]), 6)
    rows["dogIntent"] = r
    pss("dog segmented")
    time.sleep(1)
    to_top()
    screenshot("12_dog_real_sam3")
    xml = ui_dump()
    rows["modelPicker"] = node_attr("vision_model_picker", "text", xml)
    # (4) a new prompt on the same image: no ViT
    type_into("vision_prompt", "leash")
    t0 = time.time()
    tap("vision_run")
    wait(lambda x: find("vision_stage", x) is None and re.search(r'resource-id="vision_instance_\d+"', x),
         120, "leash result", every=0.5)
    rows["newPromptSeconds"] = round(time.time() - t0, 1)
    to_top()
    screenshot("14_new_prompt_leash")
    # (3) a gallery photo through the Photo Picker (the first in the grid) -> "shoe"
    tap("vision_open")
    picker_select(count=1)
    t0 = time.time()
    try:
        wait(lambda x: find("vision_stage", x) is not None, 20, "the stage text")
        to_top()
        screenshot("11_vision_encoding_progress")
    except RuntimeError:
        pass
    wait(lambda x: find("vision_stage", x) is None, 300, "image encode", every=1.0)
    rows["galleryEncodeSeconds"] = round(time.time() - t0, 1)
    pss("gallery image encoded")
    type_into("vision_prompt", "shoe")
    t0 = time.time()
    tap("vision_run")
    wait(lambda x: find("vision_stage", x) is None and re.search(r'resource-id="vision_instance_\d+"', x), 120, "shoe result")
    rows["galleryPromptSeconds"] = round(time.time() - t0, 1)
    to_top()
    screenshot("13_gallery_photo_shoe")
    # export
    try:
        tap("vision_export")
        time.sleep(3)
        rows["export"] = sh(f"ls /sdcard/Android/data/{APP_ID}/files/exports").stdout.split()
    except RuntimeError as e:
        rows["export"] = str(e)
    # (2) the camera (virtual scene) -> segment
    to_top()
    tap("vision_camera")
    wait(lambda x: find("camera_capture", x) is not None, 30, "camera")
    time.sleep(4)
    screenshot("15_camera_preview")
    tap("camera_capture")
    wait(lambda x: find("camera_keep", x) is not None, 30, "the shot's review")
    screenshot("15b_camera_review")
    tap("camera_keep")
    wait(lambda x: node_attr("camera_done", "enabled", x) == "true", 30, "a kept shot")
    tap("camera_done")
    t0 = time.time()
    wait(lambda x: find("vision_stage", x) is None and find("camera_panel", x) is None, 300, "camera image encoded")
    rows["cameraEncodeSeconds"] = round(time.time() - t0, 1)
    type_into("vision_prompt", opts.camera_prompt)
    tap("vision_run")
    wait(lambda x: find("vision_stage", x) is None and opts.camera_prompt in x, 120, "camera result", every=0.5)
    time.sleep(1)
    to_top()
    screenshot("16_camera_segment")
    xml = ui_dump()
    rows["cameraInstances"] = len(re.findall(r'resource-id="vision_instance_\d+"', xml))
    # (5) a batch of 4 photos -> "shoe"
    to_top()
    tap("vision_open_folder")
    n = picker_select(count=4)
    rows["batchPicked"] = n
    time.sleep(2)
    type_into("vision_prompt", "shoe")
    t0 = time.time()
    tap("vision_batch_run")
    wait(lambda x: find("vision_batch_run", x) is not None and node_attr("vision_batch_run", "enabled", x) == "true"
         and "running" not in texts(x) and "pending" not in texts(x), 900, "batch done", every=2)
    rows["batchSeconds"] = round(time.time() - t0, 1)
    pss("batch done")
    to_top()
    screenshot("17_batch_shoe")
    rows["batchRows"] = [t for t in texts(ui_dump()) if re.search(r"\.(jpg|png)$", t)]
    res["vision"] = rows
    log(f"vision: {rows}")


def load_chat_model():
    """Nothing loads by itself: the empty chat's one-tap Load, then wait until it is ready."""
    tap("chat_load_now")
    wait(lambda x: find("chat_load_first", x) is None, 600, "chat model loaded", every=2)


def step_chat(opts, res):
    rows = {}
    launch()
    tap("tab_Vlm")
    time.sleep(1.5)
    chat_model("lfm2vl-450m")
    load_chat_model()
    tap("chat_attach")
    picker_select(count=1)
    type_into("chat_input", "Describe this image in one sentence.")
    t0 = time.time()
    tap("chat_send")
    wait(lambda x: find("chat_send", x) is not None and node_attr("chat_send", "enabled", x) == "true"
         and re.search(r"(?i)dog|corgi|puppy|shoe|robot|person|image", " ".join(texts(x))), 600, "VLM reply", every=2)
    rows["vlmSeconds"] = round(time.time() - t0, 1)
    pss("vlm reply")
    screenshot("20_vlm_lfm2vl")
    rows["vlmText"] = [t for t in texts(ui_dump()) if len(t) > 30][-1:]
    tap("tab_Llm")
    time.sleep(1.5)
    chat_model("gemma3-1b")
    load_chat_model()
    type_into("chat_input", "What is the capital of France? Answer in one short sentence.")
    t0 = time.time()
    tap("chat_send")
    wait(lambda x: "Paris" in x and node_attr("chat_send", "enabled", x) == "true", 600, "LLM reply", every=2)
    rows["llmSeconds"] = round(time.time() - t0, 1)
    pss("llm reply")
    screenshot("21_llm_gemma3")
    res["chat"] = rows
    log(f"chat: {rows}")


def step_cycles(opts, res):
    sh(f"am force-stop {APP_ID}")
    adb("push", str(ROOT / "data/images/dog.jpg"), "/data/local/tmp/dog.jpg", check=True)
    specs = []
    for _ in range(2):
        specs += ["lfm2vl-450m=files/models/lfm2vl-450m", "gemma3-1b=files/models/gemma3-1b", "sam3=files/models/sam3"]
    slicing = res.get("device", {}).get("slicing", "16,1").replace("default ", "")
    out = run_as(f"VAI_SUBMIT_SLICING={slicing} {lib_dir()}/libvai_app_load_cycles.so /data/local/tmp/dog.jpg "
                 + " ".join(specs) + " 2>/dev/null", timeout=3600).stdout
    lines = [l for l in out.splitlines() if l.startswith("{")]
    (OUT / "cycles.jsonl").write_text("\n".join(lines) + "\n")
    r = subprocess.run([sys.executable, str(HERE / "tools/check_cycles.py"), str(OUT / "cycles.jsonl")],
                       capture_output=True, text=True)
    res["cycles"] = dict(ok=r.returncode == 0, check=r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr)
    log(f"cycles: {res['cycles']}")


STEPS = ["setup", "vulkan", "models", "golden", "vision", "chat", "cycles"]


FACESWAP_FILES = ("insightface/scrfd/model.safetensors", "simswap/netarc/model.safetensors",
                  "simswap/generator/model.safetensors")


def faceswap_compare(result_png, golden_png, target_png):
    """verify.h END TO END: over the pixels the reference changed (> 3 levels in any channel),
    PSNR against the reference; elsewhere the share of pixels changed by more than 8."""
    import numpy as np
    from PIL import Image
    out, ref, tgt = (np.asarray(Image.open(p).convert("RGB"), dtype=np.int32) for p in (result_png, golden_png, target_png))
    if out.shape != ref.shape:
        return dict(ok=False, error=f"result {out.shape} vs reference {ref.shape}")
    moved = (np.abs(ref - tgt) > 3).any(axis=2)
    mse = float(((out[moved] - ref[moved]) ** 2).mean()) if moved.any() else 0.0
    psnr = 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
    stray = float((np.abs(out[~moved] - tgt[~moved]) > 8).any(axis=1).mean())
    return dict(changedPx=int(moved.sum()), psnr=round(float(psnr), 2), strayFrac=round(stray, 5),
                ok=bool(moved.sum() > 40000 and psnr >= 40.0 and stray < 0.01))


def step_faceswap(opts, res):
    src_dir = Path(opts.faceswap_dir)
    golden = Path(os.path.normpath(src_dir / "../../verify/conformance/faceswap/e2e-team/swapped.png"))
    for f in FACESWAP_FILES:
        if not (src_dir / f).is_file():
            raise RuntimeError(f"no {src_dir / f} (convert-checkpoint.py)")
    if not golden.is_file():
        raise RuntimeError(f"no golden {golden} (conformance.py reference)")
    # The weights where the Models tab imports them from; a file already there whole is kept.
    imp = f"/sdcard/Android/data/{APP_ID}/files/import/faceswap"
    for f in FACESWAP_FILES:
        want = (src_dir / f).stat().st_size
        have = sh(f"stat -c %s {imp}/{f} 2>/dev/null").stdout.strip()
        if have != str(want):
            sh(f"mkdir -p {imp}/{os.path.dirname(f)}")
            for attempt in range(2):   # a long push over USB can drop once
                if adb("push", str(src_dir / f), f"{imp}/{f}", timeout=1200).returncode == 0:
                    break
            else:
                raise RuntimeError(f"adb push {f} failed")
    # Install from scratch, as a user would: Prepare (import + SHA-256), then the check.
    run_as("rm -rf files/models/faceswap files/faceswap/refs files/qa/faceswap-result.png")
    launch()
    tap("tab_Models")
    time.sleep(1.5)
    pick_model("FACE", "faceswap")
    t0 = time.time()
    tap("models_download_faceswap")
    time.sleep(2)
    wait(lambda x: find("models_download_faceswap", x) is None and find("models_cancel_faceswap", x) is None, 900,
         "face swap installed", every=3)
    install_s = round(time.time() - t0, 1)
    tap("models_verify_faceswap")
    t1 = time.time()
    time.sleep(2)
    wait(lambda x: node_attr("models_verify_faceswap", "enabled", x) == "true" or find("models_verify_faceswap", x) is None,
         600, "face swap SHA-256 check", every=2)
    verify_s = round(time.time() - t1, 1)
    screenshot("40_models_faceswap")

    # The tab: the consent dialog (shown until it is accepted once).
    tap("tab_FaceSwap")
    time.sleep(1.5)
    xml = ui_dump()
    consent_shown = find("faceswap_consent", xml) is not None
    if consent_shown:
        screenshot("41_faceswap_consent")
        if node_attr("faceswap_consent_ok", "enabled", xml) == "true":
            raise RuntimeError("consent's Start is on before the box is ticked")
        tap_now("faceswap_consent_check")
        tap_now("faceswap_consent_ok")
        time.sleep(1)
    if find("faceswap_consent"):
        raise RuntimeError("the consent dialog stayed")

    # The photos: the reference decoded the JPEG with OpenCV, so the phone gets those pixels as
    # PNG (no second JPEG decoder in the comparison).
    import cv2
    work = OUT / "faceswap"
    work.mkdir(parents=True, exist_ok=True)
    src_png, team_png = work / "src.png", work / "team.png"
    cv2.imwrite(str(src_png), cv2.imread(str(src_dir / "samples/src.png")))
    cv2.imwrite(str(team_png), cv2.imread(str(src_dir / "samples/team.jpg")))
    for p in (src_png, team_png):
        adb("push", str(p), f"/data/local/tmp/e2e-{p.name}", check=True)
    run_as("mkdir -p files/e2e && cp /data/local/tmp/e2e-src.png files/e2e/src.png && cp /data/local/tmp/e2e-team.png files/e2e/team.png")
    adb("logcat", "-c")
    pss("faceswap start")
    files = f"/data/user/0/{APP_ID}/files"
    t2 = time.time()
    sh(f"am start -n {ACTIVITY} --es faceswapRef {files}/e2e/src.png --es faceswapPhoto {files}/e2e/team.png "
       f"--ei faceswapRuns {opts.faceswap_runs}")
    lines = []
    while time.time() - t2 < 900:
        out = adb("logcat", "-d", "-s", "vai-qa").stdout
        lines = [json.loads(m) for m in re.findall(r'(\{"faceswap":true.*\})\s*$', out, re.M)]
        if any(l.get("step") == "done" or l.get("error") == "no consent" for l in lines):
            break
        time.sleep(2)
    else:
        raise RuntimeError("the face swap run did not finish")
    wall_s = round(time.time() - t2, 1)
    pss("faceswap done")
    screenshot("42_faceswap_result")
    errors = [l["error"] for l in lines if l.get("error")]
    if errors:
        raise RuntimeError(f"face swap: {errors}")
    ref = next(l for l in lines if l.get("step") == "reference")
    photo = next(l for l in lines if l.get("step") == "photo")
    swaps = [l for l in lines if l.get("step") == "swap"]
    result = work / "result.png"
    result.write_bytes(adb("exec-out", "run-as", APP_ID, "cat", "files/qa/faceswap-result.png", text=False).stdout)
    cmp = faceswap_compare(result, golden, team_png)
    res["faceswap"] = dict(
        installSeconds=install_s, verifySeconds=verify_s, consentShown=consent_shown, wallSeconds=wall_s,
        loadMs=ref["loadMs"], identityMs=ref["identityMs"], faces=photo["faces"], enabled=photo["enabled"],
        detectMs=photo["detectMs"], swaps=[{k: l[k] for k in ("swapped", "alignMs", "generatorMs", "pasteMs", "totalMs")} for l in swaps],
        vsReference=cmp)
    log(f"faceswap: {photo['faces']} faces, detect {photo['detectMs']:.0f} ms, swap "
        f"{', '.join(f'{l['totalMs']:.0f}' for l in swaps)} ms, PSNR {cmp.get('psnr')} dB, stray {cmp.get('strayFrac')}")
    if photo["faces"] != 9 or any(l["swapped"] != 9 for l in swaps):
        raise RuntimeError(f"expected 9 faces swapped: {photo['faces']} found, {[l['swapped'] for l in swaps]} swapped")
    if not cmp["ok"]:
        raise RuntimeError(f"result against faceswap-reference.py: {cmp}")

    # The buttons on that result, as a person taps them.
    ui = {}
    to_top()
    tap("faceswap_undo")
    wait(lambda x: find("faceswap_ai_badge", x) is None, 10, "Undo back to the photo")
    tap("faceswap_redo")
    wait(lambda x: find("faceswap_ai_badge", x) is not None, 10, "Redo back to the result")
    ui["undoRedo"] = True
    screenshot("43_faceswap_redo")
    to_top()
    tap("faceswap_photo_close")
    xml = ui_dump()
    if find("faceswap_photo_album", xml) is None:
        raise RuntimeError("the photo did not close")
    undo = find_node(r'text="실행 취소"', xml)
    if not undo:
        raise RuntimeError("no Undo on the snackbar after closing the photo")
    screenshot("44_faceswap_closed")
    tap_bounds(undo)
    wait(lambda x: find("faceswap_ai_badge", x) is not None, 10, "the photo and its result back")
    ui["closeUndo"] = True
    if opts.faceswap_camera:
        tap("faceswap_retake")
        wait(lambda x: find("camera_capture", x) is not None, 30, "camera")
        tap("camera_capture")
        wait(lambda x: find("camera_keep", x) is not None, 30, "the shot's review")
        tap("camera_keep")
        wait(lambda x: node_attr("camera_done", "enabled", x) == "true", 30, "a kept shot")
        tap("camera_done")
        wait(lambda x: find("camera_panel", x) is None and find("faceswap_stage_text", x) is None, 120, "the shot opened")
        time.sleep(1)
        xml = ui_dump()
        screenshot("45_faceswap_camera")
        line = node_attr("faceswap_line", "text", xml) or ""
        ui["camera"] = dict(line=line, noFaces="얼굴" in line and find("faceswap_ai_badge", xml) is None)
        if not ui["camera"]["noFaces"]:
            raise RuntimeError(f"camera shot: expected the no-face line, got {line!r}")
    res["faceswap"]["ui"] = ui
    log(f"faceswap ui: {ui}")


def main():
    global SERIAL, OUT, GOLDEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial")
    ap.add_argument("--out")
    ap.add_argument("--only")
    ap.add_argument("--no-install", action="store_true")
    ap.add_argument("--camera-prompt", default="chair")
    ap.add_argument("--faceswap-dir", default=os.environ.get("VAI_FACESWAP_DIR", str(ROOT / "data/ckpts/faceswap")),
                    help="convert-checkpoint.py's folder (with samples/; the golden sits under ../../verify)")
    ap.add_argument("--faceswap-runs", type=int, default=3)
    ap.add_argument("--faceswap-camera", action=argparse.BooleanOptionalAction, default=True,
                    help="also a camera shot as the photo (a scene without people: the no-face line)")
    opts = ap.parse_args()
    SERIAL = opts.serial or os.environ.get("ANDROID_SERIAL")
    if opts.out:
        OUT = Path(opts.out)
    OUT.mkdir(parents=True, exist_ok=True)
    GOLDEN = OUT.parent / "sam3" / "golden" / "png"
    res_path = OUT / "e2e.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    steps = opts.only.split(",") if opts.only else STEPS
    status = 0
    for s in steps:
        t0 = time.time()
        try:
            globals()[f"step_{s}"](opts, res)
            res.setdefault("steps", {})[s] = dict(ok=True, seconds=round(time.time() - t0, 1))
        except Exception as e:   # every step reports; the run goes on
            status = 1
            res.setdefault("steps", {})[s] = dict(ok=False, seconds=round(time.time() - t0, 1), error=str(e))
            log(f"{s}: FAILED {e}")
            try:
                screenshot(f"fail_{s}")
            except Exception:
                pass
        res_path.write_text(json.dumps(res, indent=1))
    if MEM:
        old = json.loads((OUT / "memory.json").read_text()) if (OUT / "memory.json").exists() else []
        keep = [m for m in old if not any(m["stage"] == n["stage"] for n in MEM)]
        (OUT / "memory.json").write_text(json.dumps(keep + MEM, indent=1))
    print(json.dumps(res.get("steps", {}), indent=1))
    return status


if __name__ == "__main__":
    sys.exit(main())
