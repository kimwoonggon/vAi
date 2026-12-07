#!/usr/bin/env python3
"""Written by   (contributor)

Freshness check of a native build (tools/build_native.sh runs it after building; from examples/android-vla): every output
ninja recorded dependencies for - each object (its source and every header the
compiler saw), each SPIR-V file (its .comp and every GLSL include) and each linked
program / library (its objects and archives) - must be newer than all of them, and
the outputs named on the command line must exist. Exits 1 with the stale ones.

  check_fresh.py BUILD_DIR OUTPUT...
"""

import os
import subprocess
import sys


def records(build_dir):
    text = subprocess.run(
        ["ninja", "-C", build_dir, "-t", "deps"], capture_output=True, text=True, check=True
    ).stdout
    out, deps = None, []
    for line in text.splitlines():
        if line.startswith("ninja:"):
            continue
        if line and not line[0].isspace():
            if out:
                yield out, deps
            out, deps = line.split(": #deps", 1)[0], []
        elif line.strip():
            deps.append(line.strip())
    if out:
        yield out, deps


def main():
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    build_dir, wanted = sys.argv[1], sys.argv[2:]

    def path(p):
        return p if os.path.isabs(p) else os.path.join(build_dir, p)

    mtimes = {}

    def mtime(p):
        if p not in mtimes:
            try:
                mtimes[p] = os.stat(p).st_mtime_ns
            except FileNotFoundError:
                mtimes[p] = None
        return mtimes[p]

    stale, count = [], 0
    for out, deps in records(build_dir):
        o = mtime(path(out))
        if o is None:
            continue  # an output not built in this tree (another target's)
        count += 1
        for d in deps:
            m = mtime(path(d))
            if m is None or m > o:
                stale.append(f"{out} older than {d}" if m else f"{out}: input {d} is gone")
                break
    missing = [w for w in wanted if mtime(path(w)) is None]
    for w in missing:
        print(f"missing output: {w}")
    for s in stale[:20]:
        print(f"stale: {s}")
    if missing or stale:
        return 1
    print(f"fresh: {count} outputs checked against their recorded inputs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
