#!/usr/bin/env python3
"""Summarize bench CSVs: median over repetitions for each configuration.

    python3 analysis/summarize.py results/raw/*.csv
    python3 analysis/summarize.py results/raw/*.csv --out results/summary.csv

Standard library only. Groups rows by strategy, direction, nodes, ranks,
threads, N and S, then reports the median of each timing column and the
bandwidth computed from the median total time.
"""

import argparse
import csv
import statistics
import sys

KEYS = ["strategy", "direction", "nodes", "ranks", "threads", "N", "S"]
TIMES = ["total_s", "setup_s", "pack_s", "comm_s", "unpack_s"]


def load(paths):
    groups = {}
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                key = tuple(row[k] for k in KEYS)
                g = groups.setdefault(key, {"bytes": float(row["bytes"]), "rows": []})
                g["rows"].append({t: float(row[t]) for t in TIMES})
    return groups


def summarize(groups):
    out = []
    for key, g in groups.items():
        rec = dict(zip(KEYS, key))
        rec["reps"] = len(g["rows"])
        for t in TIMES:
            rec[t] = statistics.median(r[t] for r in g["rows"])
        rec["gbps"] = g["bytes"] / rec["total_s"] / 1e9 if rec["total_s"] > 0 else 0.0
        out.append(rec)
    num = lambda r: (r["strategy"], r["direction"], int(r["nodes"]), int(r["ranks"]),
                     int(r["threads"]), int(r["N"]), int(r["S"]))
    return sorted(out, key=num)


def print_table(records):
    cols = KEYS + ["reps", "total_ms", "setup_ms", "pack_ms", "comm_ms", "unpack_ms", "gbps"]
    rows = []
    for r in records:
        rows.append([r[k] for k in KEYS] + [str(r["reps"])] +
                    [f"{r[t] * 1e3:.3f}" for t in TIMES] + [f"{r['gbps']:.2f}"])
    widths = [max(len(c), *(len(row[i]) for row in rows)) for i, c in enumerate(cols)]
    print("  ".join(c.rjust(w) for c, w in zip(cols, widths)))
    for row in rows:
        print("  ".join(v.rjust(w) for v, w in zip(row, widths)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", nargs="+", help="bench output files")
    ap.add_argument("--out", help="also write the summary as CSV")
    args = ap.parse_args()

    records = summarize(load(args.csv))
    if not records:
        sys.exit("no rows found")
    print_table(records)

    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=KEYS + ["reps"] + TIMES + ["gbps"])
            w.writeheader()
            w.writerows(records)


if __name__ == "__main__":
    main()
