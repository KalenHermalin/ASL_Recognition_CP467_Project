"""Report figures for the classifier stage, drawn from the tables that run_ablations.py and
train_eval.py write to results/tables/.

  ablation_<stage>.png          accuracy (detected frames) and end-to-end accuracy per setting, normal light
  ablation_<stage>_lighting.png end-to-end accuracy of each setting across the lighting levels
  preprocessing_e2e_heatmap.png end-to-end accuracy, preprocessing variant x lighting
  per_letter_f1_<tag>.png       per-letter F1 for every perclass_<tag>.csv given with --perclass

Usage: python scripts/plot_results.py [--perclass results/tables/perclass_<tag>.csv ...] [--out DIR]
Author: Mustafa Qasim
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from asl.config import LIGHTING_LEVELS, RESULTS_DIR
from asl.metrics import CONFUSABLE

TABLES = RESULTS_DIR / "tables"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#519ced", "#0e3d7e"])
STAGE_KEY = {"preprocessing": "variant", "normalization": "features", "features": "features",
             "classifier": "classifier"}
LIGHT_ORDER = list(LIGHTING_LEVELS) + ["webcam", "webcam_flipx"]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left"})


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def _pct_axis(ax, lo: float) -> None:
    ax.set_ylim(lo, 1.0)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_stage_bars(df: pd.DataFrame, stage: str, out: Path) -> None:
    """Two bars per setting: accuracy on detected frames, and end-to-end accuracy."""
    key = STAGE_KEY[stage]
    d = df[df["test_lighting"] == "normal"]
    if d.empty:
        return
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(d) + 2), 3.8))
    for i, (col, name) in enumerate([("accuracy", "Accuracy (detected frames)"),
                                     ("e2e_accuracy", "End-to-end accuracy (miss = wrong)")]):
        bars = ax.bar(x + (i - 0.5) * 0.38, d[col], 0.36, color=SERIES[i], label=name)
        if len(d) <= 6:
            ax.bar_label(bars, labels=[f"{v:.1%}" for v in d[col]], fontsize=8, color=INK, padding=2)
    ax.set_xticks(x, d[key], rotation=0 if len(d) <= 5 else 30,
                  ha="center" if len(d) <= 5 else "right")
    _pct_axis(ax, 0.0)
    ax.set_title(f"{stage.capitalize()} ablation, normal lighting")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    _save(fig, out / f"ablation_{stage}.png")


def plot_stage_lighting(df: pd.DataFrame, stage: str, out: Path) -> None:
    """End-to-end accuracy across lighting, one line per setting (8 settings at most)."""
    key = STAGE_KEY[stage]
    lights = [l for l in LIGHT_ORDER if l in set(df["test_lighting"])]
    names = list(dict.fromkeys(df[key]))
    if len(lights) < 2 or len(names) > len(SERIES):
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, name in enumerate(names):
        row = df[df[key] == name].set_index("test_lighting")["e2e_accuracy"].reindex(lights)
        ax.plot(lights, row, color=SERIES[i], linewidth=2, marker="o", markersize=5, label=name)
    _pct_axis(ax, 0.0)
    ax.set_ylabel("End-to-end accuracy")
    ax.set_title(f"{stage.capitalize()}: end-to-end accuracy by test lighting (trained on normal)")
    ax.legend(frameon=False, fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _save(fig, out / f"ablation_{stage}_lighting.png")


def plot_preprocessing_heatmap(df: pd.DataFrame, out: Path) -> None:
    lights = [l for l in LIGHT_ORDER if l in set(df["test_lighting"])]
    grid = df.pivot_table(index="variant", columns="test_lighting", values="e2e_accuracy",
                          sort=False).reindex(columns=lights)
    fig, ax = plt.subplots(figsize=(1.5 * len(lights) + 2.2, 0.45 * len(grid) + 1.6))
    im = ax.imshow(grid.to_numpy(dtype=float), cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(lights)), lights, rotation=20, ha="right")
    ax.set_yticks(range(len(grid)), grid.index)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.55 else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("End-to-end accuracy: preprocessing variant x test lighting (blank = not run)")
    fig.colorbar(im, ax=ax, fraction=0.04, format=lambda v, _: f"{v:.0%}")
    _save(fig, out / "preprocessing_e2e_heatmap.png")


def plot_per_letter(path: Path, out: Path) -> None:
    d = pd.read_csv(path, index_col=0)
    d = d[d["support"] > 0]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    colors = [SERIES[1] if l in CONFUSABLE else SERIES[0] for l in d.index]
    ax.bar(d.index, d["f1"], 0.7, color=colors)
    _pct_axis(ax, 0.0)
    ax.set_ylabel("F1")
    ax.bar(0, 0, color=SERIES[0], label="other letters")
    ax.bar(0, 0, color=SERIES[1], label="fist-shaped group (A E M N S T)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    tag = path.stem.removeprefix("perclass_")
    ax.set_title(f"Per-letter F1 on detected test frames\n{tag}", fontsize=9)
    _save(fig, out / f"per_letter_f1_{tag}.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--perclass", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "figures")
    args = ap.parse_args()

    found = False
    for stage in STAGE_KEY:
        path = TABLES / f"ablation_{stage}.csv"
        if not path.exists():
            print(f"[skip] {path.name} not found - run scripts/run_ablations.py")
            continue
        found = True
        df = pd.read_csv(path)
        plot_stage_bars(df, stage, args.out)
        if stage == "preprocessing":
            plot_preprocessing_heatmap(df, args.out)
        else:
            plot_stage_lighting(df, stage, args.out)
    for path in args.perclass:
        found = True
        plot_per_letter(path, args.out)
    if not found:
        raise SystemExit("nothing to plot")


if __name__ == "__main__":
    main()
