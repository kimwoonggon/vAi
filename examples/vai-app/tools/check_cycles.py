#!/usr/bin/env python3
"""Written by   (contributor)

Checks vai-app-load-cycles output (JSON lines): every cycle loaded and unloaded, a model
loaded again gives the same greedy token ids, its footprint stays within 1 GiB of its first
load (before the fix it grew by the whole previous model each time), and the shared pool
is empty after every unload.

  check_cycles.py CYCLES.jsonl
"""

import json
import sys


def main():
    rows = [json.loads(line) for line in open(sys.argv[1]) if line.startswith("{")]
    errors = [r for r in rows if r["stage"] == "error"]
    loaded = [r for r in rows if r["stage"] == "loaded"]
    unloaded = [r for r in rows if r["stage"] == "unloaded"]
    bad = []
    if errors:
        bad.append(f"errors: {errors}")
    if len(loaded) < 8 or len(unloaded) != len(loaded):
        bad.append(f"{len(loaded)} loads / {len(unloaded)} unloads (want >= 8, equal)")
    first = {}
    for r in loaded:
        key = (r["model"], r["precision"])
        f = r["memory"]["footprintMiB"]
        if key not in first:
            first[key] = (f, r["tokenIds"])
            continue
        if r["tokenIds"] != first[key][1]:
            bad.append(f"cycle {r['cycle']} {key}: token ids differ from its first load")
        if f > first[key][0] + 1024:
            bad.append(f"cycle {r['cycle']} {key}: footprint {f:.0f} MiB vs first load {first[key][0]:.0f} MiB")
    for r in unloaded:
        if r["memory"].get("pools", r.get("gpu", {})).get("sharedPoolPooledMiB", 0) != 0:
            bad.append(f"cycle {r['cycle']}: shared pool not empty after unload")
    for r in loaded:
        print(f"check_cycles: {r['cycle']:2d} {r['model']:12s} {r['precision']}  "
              f"{r['memory']['footprintMiB']:7.0f} MiB loaded")
    print("check_cycles: " + ("; ".join(bad) if bad else f"ok ({len(loaded)} cycles in one process)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
