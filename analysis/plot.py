#!/usr/bin/env python3
"""Plot bench CSVs (medians per config, via summarize.py). Needs matplotlib.

    python3 analysis/plot.py scaling results/raw/*.csv --N 40 --S 1e6 --threads 1
    python3 analysis/plot.py size    results/raw/*.csv --N 40 --ranks 4 --threads 1
    python3 analysis/plot.py hybrid  results/raw/*.csv --N 40 --S 1e6
    python3 analysis/plot.py phases  results/raw/*.csv --N 40 --S 1e6 --ranks 4 --threads 1

scaling  median time vs ranks, one line per strategy, one panel per direction
size     median time vs state size S (log-log)
hybrid   median time per ranks x threads split at a fixed core count (--cores)
phases   setup / pack / comm / unpack breakdown for one config

Any filter you leave out must have a single value in the data; otherwise the
script lists the values present and asks you to pick one. Output defaults to
results/<kind>.png (override with --out).
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from summarize import load, summarize  # noqa: E402

# Fixed categorical slots: a strategy keeps its color in every figure.
STRATEGY_COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}
EXTRA_COLORS = ["#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
STRATEGY_NAMES = {"A": "A  Alltoallv", "B": "B  Isend/Irecv", "C": "C  datatypes"}
PHASES = [("setup_s", "setup", "#898781"), ("pack_s", "pack", "#eda100"),
          ("comm_s", "comm", "#e87ba4"), ("unpack_s", "unpack", "#008300")]
DIRECTIONS = [("to_state", "member-major → state-major"),
              ("to_member", "state-major → member-major")]

SURFACE = "#fcfcfb"
TEXT = "#1a1a19"
MUTED = "#898781"
GRID = "#e6e5e0"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
})


def color(strategy):
    if strategy in STRATEGY_COLORS:
        return STRATEGY_COLORS[strategy]
    extra = sorted(set(STRATEGY_COLORS) | {strategy})
    return EXTRA_COLORS[(extra.index(strategy) - len(STRATEGY_COLORS)) % len(EXTRA_COLORS)]


def name(strategy):
    return STRATEGY_NAMES.get(strategy, strategy)


def as_key(value):
    """CLI value -> the string form used in the CSV ('1e6' -> '1000000')."""
    return str(int(float(value)))


def select(records, fixed, free=()):
    """Filter by `fixed`. Unset keys (not in `free`) must have exactly one value."""
    for key, value in fixed.items():
        if value is not None:
            records = [r for r in records if r[key] == as_key(value)]
            continue
        if key in free:
            continue
        values = sorted({r[key] for r in records}, key=int)
        if len(values) > 1:
            sys.exit(f"pick --{key}: data has {', '.join(values)}")
    if not records:
        sys.exit("no rows match the filters")
    return records


def label_line_ends(ax, ends):
    """Name each line at its last point; nudge labels apart vertically."""
    ends = sorted(ends, key=lambda e: e[1])
    placed = []
    for x, y, text in ends:
        disp = ax.transData.transform((x, y))
        if placed and disp[1] - placed[-1] < 13:
            disp[1] = placed[-1] + 13
        placed.append(disp[1])
        xd, yd = ax.transData.inverted().transform(disp)
        ax.annotate(text, (xd, yd), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT, annotation_clip=False)


def by_direction(records):
    return [(d, title, [r for r in records if r["direction"] == d]) for d, title in DIRECTIONS]


def line_panels(records, x_key, x_label, title, logx=True, logy=False):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
    for ax, (_, panel_title, rows) in zip(axes, by_direction(records)):
        ends = []
        for strat in sorted({r["strategy"] for r in rows}):
            pts = sorted(((int(r[x_key]), r["total_s"] * 1e3) for r in rows
                          if r["strategy"] == strat))
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker="o", color=color(strat), label=name(strat))
            ends.append((xs[-1], ys[-1], strat))
        if logx:
            ax.set_xscale("log", base=2 if x_key == "ranks" else 10)
        if logy:
            ax.set_yscale("log")
        if x_key == "ranks":
            ticks = sorted({int(r["ranks"]) for r in rows})
            ax.set_xticks(ticks, [str(t) for t in ticks])
            ax.minorticks_off()
        ax.set_title(panel_title, fontsize=10, loc="left")
        ax.set_xlabel(x_label)
        label_line_ends(ax, ends)
    if not logy:
        axes[0].set_ylim(bottom=0)  # after both panels plot, so the shared axis fits both
    axes[0].set_ylabel("median time (ms, max across ranks)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.08, 1.0))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    return fig


def plot_scaling(records, a):
    rows = select(records, {"N": a.N, "S": a.S, "threads": a.threads}, free=("ranks", "nodes"))
    return line_panels(rows, "ranks", "MPI ranks", f"Strong scaling (N={a.N}, S={a.S}, "
                       f"{rows[0]['threads']} thread(s)/rank)")


def plot_size(records, a):
    rows = select(records, {"N": a.N, "ranks": a.ranks, "threads": a.threads}, free=("S",))
    return line_panels(rows, "S", "state size S (doubles per member)",
                       f"Message size sweep (N={rows[0]['N']}, {rows[0]['ranks']} ranks, "
                       f"{rows[0]['threads']} thread(s)/rank)", logy=True)


def plot_hybrid(records, a):
    rows = select(records, {"N": a.N, "S": a.S}, free=("ranks", "threads", "nodes"))
    cores = int(a.cores) if a.cores else max(int(r["ranks"]) * int(r["threads"]) for r in rows)
    rows = [r for r in rows if int(r["ranks"]) * int(r["threads"]) == cores]
    if not rows:
        sys.exit(f"no runs with ranks x threads = {cores}")
    splits = sorted({(int(r["ranks"]), int(r["threads"])) for r in rows}, key=lambda t: t[1])
    labels = [f"{p}×{t}" for p, t in splits]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
    for ax, (_, panel_title, prow) in zip(axes, by_direction(rows)):
        strats = sorted({r["strategy"] for r in prow})
        ends = []
        for strat in strats:
            ys = []
            for p, t in splits:
                hit = [r["total_s"] * 1e3 for r in prow if r["strategy"] == strat
                       and int(r["ranks"]) == p and int(r["threads"]) == t]
                ys.append(hit[0] if hit else float("nan"))
            ax.plot(range(len(splits)), ys, marker="o", color=color(strat), label=name(strat))
            ends.append((len(splits) - 1, ys[-1], strat))
        ax.set_xticks(range(len(splits)), labels)
        ax.set_title(panel_title, fontsize=10, loc="left")
        ax.set_xlabel("ranks × threads per rank")
        label_line_ends(ax, ends)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("median time (ms, max across ranks)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.08, 1.0))
    fig.suptitle(f"Ranks vs threads at {cores} cores (N={a.N}, S={a.S})", x=0.01, ha="left", fontsize=11)
    return fig


def plot_phases(records, a):
    rows = select(records, {"N": a.N, "S": a.S, "ranks": a.ranks, "threads": a.threads})
    bars = []
    for d, _ in DIRECTIONS:
        for strat in sorted({r["strategy"] for r in rows}):
            hit = [r for r in rows if r["strategy"] == strat and r["direction"] == d]
            if hit:
                bars.append((f"{name(strat)}  {d}", hit[0]))
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(bars) + 1.6), constrained_layout=True)
    for i, (_, r) in enumerate(bars):
        left = 0.0
        for key, label, c in PHASES:
            w = r[key] * 1e3
            ax.barh(i, w, left=left, height=0.6, color=c, edgecolor=SURFACE, linewidth=2,
                    label=label if i == 0 else None)
            left += w
        ax.annotate(f"{r['total_s'] * 1e3:.2f} ms total", (left, i), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.set_axisbelow(True)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.12)  # room for the total labels
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("median time per phase (ms, each phase max across ranks)")
    ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.suptitle(f"Where the time goes (N={a.N}, S={a.S}, {rows[0]['ranks']} ranks, "
                 f"{rows[0]['threads']} thread(s)/rank)", x=0.01, ha="left", fontsize=11)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kind", choices=["scaling", "size", "hybrid", "phases"])
    ap.add_argument("csv", nargs="+")
    for flag in ("N", "S", "ranks", "threads"):
        ap.add_argument(f"--{flag}")
    ap.add_argument("--cores", help="hybrid: ranks x threads to compare (default: largest)")
    ap.add_argument("--strategy", help="comma-separated subset, e.g. A,C")
    ap.add_argument("--out")
    a = ap.parse_args()

    records = summarize(load(a.csv))
    if a.strategy:
        keep = set(a.strategy.split(","))
        records = [r for r in records if r["strategy"] in keep]
    # Normalize user-supplied sizes for titles ('1e6' -> 1000000).
    for flag in ("N", "S"):
        if getattr(a, flag) is not None:
            setattr(a, flag, as_key(getattr(a, flag)))
        else:
            values = {r[flag] for r in records}
            setattr(a, flag, values.pop() if len(values) == 1 else None)

    fig = {"scaling": plot_scaling, "size": plot_size,
           "hybrid": plot_hybrid, "phases": plot_phases}[a.kind](records, a)
    out = Path(a.out or f"results/{a.kind}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
