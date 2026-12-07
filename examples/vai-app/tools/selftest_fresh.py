#!/usr/bin/env python3
"""Written by   (contributor)

Red-light tests of the build guard itself (basic rules: the checker must be tested too).
Each case must FAIL the check; a case that passes means the guard is broken.

  1. stale source   a native source's mtime set into the future -> check_fresh.py fails
                    (the mtime is restored to the nanosecond afterwards, so nothing rebuilds)
  2. stale shader   a vAi .comp newer than its .spv -> check_fresh.py fails
  3. missing output check_fresh.py asked for an output that does not exist -> fails
  4. wrong target   configuring a Debug build -> CMake refuses (Release only)
  5. wrong arch     libvai_app must be an arm64 Mach-O (macOS) -> checked with `file`

  selftest_fresh.py BUILD_DIR [--json OUT]
Exits 1 when any red-light case did not go red.
"""

import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(APP))


def check_fresh(build, *outputs):
    r = subprocess.run([sys.executable, os.path.join(HERE, "check_fresh.py"), build, *outputs],
                       capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()[:3]


def with_future_mtime(path, fn):
    st = os.stat(path)
    try:
        future = time.time() + 3600
        os.utime(path, (future, future))
        return fn()
    finally:
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


def main():
    build = sys.argv[1]
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    cases = []

    def case(name, as_expected, detail):
        cases.append({"case": name, "asExpected": bool(as_expected), "detail": detail})
        print(f"selftest: {'ok' if as_expected else 'BROKEN GUARD'}  {name}: {detail}")

    code, msg = check_fresh(build, "libvai_app.dylib")
    case("baseline: the fresh build passes", code == 0, msg)

    src = os.path.join(APP, "native", "src", "text_engines.cpp")
    code, msg = with_future_mtime(src, lambda: check_fresh(build, "libvai_app.dylib"))
    case("red: stale C++ source", code != 0, msg)

    comp = os.path.join(ROOT, "vai", "shaders", "topk-sampling.comp")
    code, msg = with_future_mtime(comp, lambda: check_fresh(build, "libvai_app.dylib"))
    case("red: stale GLSL shader", code != 0, msg)

    code, msg = check_fresh(build, "libvai_app.dylib", "no-such-output.dylib")
    case("red: missing output", code != 0, msg)

    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run(["cmake", "-S", os.path.join(APP, "native"), "-B", tmp, "-G", "Ninja",
                            "-DCMAKE_BUILD_TYPE=Debug"], capture_output=True, text=True)
        case("red: Debug build refused", r.returncode != 0 and "Release only" in (r.stdout + r.stderr),
             "cmake exit %d" % r.returncode)

    lib = os.path.join(build, "libvai_app.dylib")
    desc = subprocess.run(["file", lib], capture_output=True, text=True).stdout.strip()
    ok_arch = "Mach-O 64-bit dynamically linked shared library arm64" in desc
    case("libvai_app is an arm64 Mach-O library", ok_arch, desc.split(": ", 1)[-1])

    # The baseline after the restores must still be fresh (nothing was left touched).
    code, msg = check_fresh(build, "libvai_app.dylib")
    case("fresh again after the restores", code == 0, msg)

    if out_json:
        with open(out_json, "w") as f:
            json.dump(cases, f, indent=2)
    bad = [c for c in cases if not c["asExpected"]]
    print(f"selftest: {len(cases) - len(bad)}/{len(cases)} as expected")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
