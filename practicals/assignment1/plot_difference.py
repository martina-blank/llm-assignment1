"""Plot the validation bits-per-byte difference (variant - baseline) over training.

Usage (from practicals/):
  python assignment1/plot_difference.py --pair "GSC (RTX 2080 Ti)" runs/a1-baseline runs/a1-variant \
      --pair "MacBook (M5 Pro (MPS))" runs/a1-baseline-laptop runs/a1-variant-laptop \
      --out assignment1/report/comparison-difference.pdf
Below zero means the variant predicts the validation text better.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = [("#257de0", "-", "o"), ("#f47230", "--", "s")]   # colour, line style, marker per pair
TEXT, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"


def val_bpb(run):
    rows = [json.loads(line) for line in (Path(run) / "metrics.jsonl").read_text().splitlines() if line.strip()]
    return {row["step"]: (row["tokens"], row["val_bpb"]) for row in rows if "val_bpb" in row}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pair", nargs=3, action="append", required=True, metavar=("LABEL", "BASELINE", "VARIANT"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.pair) > len(SERIES):
        raise SystemExit(f"At most {len(SERIES)} pairs")

    fig, ax = plt.subplots(figsize=(6.5, 2.8), dpi=200)
    ax.axhline(0, color=MUTED, linewidth=1)
    for (label, base_run, variant_run), (colour, style, marker) in zip(args.pair, SERIES):
        base, variant = val_bpb(base_run), val_bpb(variant_run)
        steps = sorted(base.keys() & variant.keys())
        tokens = [base[s][0] / 1e6 for s in steps]
        diff = [variant[s][1] - base[s][1] for s in steps]
        ax.plot(tokens, diff, color=colour, linestyle=style, linewidth=2, marker=marker,
                markersize=4, markeredgecolor="white", markeredgewidth=0.8, label=label)
        ax.annotate(f"{diff[-1]:+.4f}", (tokens[-1], diff[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)
    ax.set_xlabel("Training tokens (millions)", color=TEXT, fontsize=9)
    ax.set_ylabel("Δ val bits per byte\n(ablation − baseline)", color=TEXT, fontsize=9)
    ax.set_title("Ablation vs baseline: below 0 = ablation better", color=TEXT, fontsize=10, loc="left")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.08)          # room for the end labels
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
