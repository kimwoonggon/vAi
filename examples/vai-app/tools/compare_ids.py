#!/usr/bin/env python3
"""Written by   (contributor)

Greedy token ids per model between two vai-app-load-cycles logs (JSON lines): the
numerics check for an engine change. Prints one line per model/precision; exit 1
when any differs (a model missing from either side is reported, not failed).

  compare_ids.py BEFORE.jsonl AFTER.jsonl
"""

import json
import sys


def ids(path):
    out = {}
    for line in open(path):
        if line.startswith("{"):
            d = json.loads(line)
            if d["stage"] == "loaded":
                out.setdefault((d["model"], d["precision"]), d["tokenIds"])
    return out


def main():
    a, b = ids(sys.argv[1]), ids(sys.argv[2])
    bad = 0
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            print(f"compare_ids: {k[0]} {k[1]}: only in {'after' if k in b else 'before'}")
            continue
        same = a[k] == b[k]
        bad += not same
        first = next((i for i, (x, y) in enumerate(zip(a[k], b[k])) if x != y), None)
        print(f"compare_ids: {k[0]:12s} {k[1]}  {'identical' if same else f'DIFFERENT from token {first}'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
