"""绘制英文论文图。输入为分析表，背景类别图还需完整的逐图预测。"""

import argparse
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import MODELS, SPLITS, read_split


LABELS = ["ConvNeXt   1K", "ConvNeXt   22K → 1K", "Swin   1K", "Swin   22K → 1K"]
ROWS = [f"{key}    {label}" for key, label in zip(MODELS, LABELS * 2)]
EFFECTS = {
    "arch_1k": "Swin − ConvNeXt   /   1K",
    "arch_22k": "Swin − ConvNeXt   /   22K → 1K",
    "pre_convnext": "Pretraining   /   ConvNeXt",
    "pre_swin": "Pretraining   /   Swin",
    "architecture": "Mean architecture difference",
    "pretraining": "Mean pretraining difference",
    "interaction": "Architecture × pretraining",
}
BLUE, RUST, INK = "#146391", "#B64821", "#152D43"


def save(fig, folder, name):
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.08)


def forest(table, effects=False):
    fig = Figure(figsize=(8.8, 3.65), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    labels = list(EFFECTS.values()) if effects else ROWS
    title = "Paired contrasts" if effects else "Performance under background replacement"
    fig.suptitle(f"{title}   ·   95% block bootstrap intervals")
    for ax, metric, heading in zip(axes, ("D", "E"), ("Accuracy", "Excess harm")):
        rows = table[table.metric == metric]
        ax.set_title(f"{heading} difference, Δ{metric} (pp)" if effects else
                     ("Accuracy, D (%) ↑" if metric == "D" else "Excess harm, E (pp) ↓"))
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - .45, -.55)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x", color="#DFE7EE", linewidth=.7)
        if effects:
            ax.axvline(0, color=INK, linewidth=.9, zorder=1)
            ax.axhspan(5.5, 6.5, color="#EDF3F7", zorder=0)
            for y in (1.5, 3.5):
                ax.axhline(y, color="#D1DCE3", lw=.65)
        else:
            ax.axhline(3.5, color="#B7C7D1", lw=.8)
        for i, scale in enumerate(("Base", "Tiny")):
            group = rows[rows.scale == scale]
            if effects:
                group = group.set_index("contrast").loc[list(EFFECTS)]
                y = np.arange(len(labels)) + (i - .5) * .32
            else:
                group = group.set_index("model").loc[MODELS[4*i:4*i+4]]
                y = np.arange(4) + 4*i
            color = (BLUE, RUST)[i]
            ax.hlines(y, 100 * group.ci_low, 100 * group.ci_high, color=color, lw=1.6)
            ax.plot(100 * group.estimate, y, ("o", "s")[i], ms=5, color=color, label=scale)
        ax.margins(x=.1)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1, -.11), ncols=2, frameon=False)
    if effects:
        fig.supxlabel("Pretraining = (22K → 1K) − 1K.   Interaction = Swin pretraining effect − ConvNeXt pretraining effect.",
                      fontsize=8.5)
    return fig


def matrix(values, columns, title, *, official=False):
    fig = Figure(figsize=(9.5, 3.7), layout="constrained")
    ax = fig.subplots()
    fig.suptitle(title)
    ax.set_xticks(range(len(columns)), columns)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ROWS)), ROWS)
    ax.set_xlim(-.5, len(columns) - .5)
    ax.set_ylim(7.5, -.5)
    pp = values[:, -1] if official else values
    bound = max(.01, np.abs(pp).max())
    for (i, j), value in np.ndenumerate(values):
        if official and j < len(SPLITS):
            color = mpl.colormaps["Blues"](value / 110)
        else:
            color = mpl.colormaps["RdBu_r"](.5 + .42 * value / bound)
        ax.add_patch(mpl.patches.Rectangle((j-.5, i-.5), 1, 1, fc=color, ec="white"))
        light = np.dot(color[:3], [.299, .587, .114])
        ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                color="white" if light < .52 else INK)
    ax.axhline(3.5, color="white", lw=3.5)
    if official:
        ax.axvline(5.5, color="white", lw=5)
        ax.set_xlabel("BG gap = Mixed-Same − Mixed-Rand.   Darker blue in the first six columns indicates higher accuracy.")
    else:
        ax.set_xlabel("Each column averages over foregrounds from the other eight classes.")
    return fig


def rankings(points, pairs):
    fig = Figure(figsize=(8.6, 3.55), layout="constrained")
    fig.suptitle("Accuracy and excess harm across training paths")
    for ax, scale in zip(fig.subplots(1, 2), ("Base", "Tiny")):
        group = pairs[(pairs.metric == "E") & (pairs.scale == scale)]
        reversed_pairs = group[group.reversal]
        ax.set_title(f"{scale}   ·   {len(reversed_pairs)} of {len(group)} pairs reversed")
        ax.grid(color="#DFE7EE", lw=.6)
        for row in reversed_pairs.itertuples():
            segment = points.loc[[row.model_a, row.model_b]]
            ax.plot(segment.D, segment.E, "--", color="#8E5976", lw=1.4)
        subset = points.loc[[m for m in MODELS if m.startswith(scale[0])]]
        for (d, e), rows in subset.groupby(["D", "E"]):
            k = int(rows.index[0][1]) - 1
            ax.plot(d, e, ("o", "D")[k % 2], ms=7, color=(BLUE, RUST)[k // 2], zorder=3)
            near = (subset.D - d).abs() <= .11 * np.ptp(subset.D)
            below = (near & (subset.E > e) & (subset.E - e < .2 * np.ptp(subset.E))).any()
            ax.annotate("/".join(rows.index), (d, e), xytext=(0, -14 if below else 7),
                        textcoords="offset points", ha="center", fontsize=9, weight="bold")
        ax.margins(.16, .21)
        ax.set_xlabel("Accuracy, D (%) ↑")
        ax.set_ylabel("Excess harm, E (pp) ↓")
    fig.supxlabel("Blue = ConvNeXt     Rust = Swin     ●  1K     ◆  22K → 1K\n"
                  "Dashed lines join pairs where higher accuracy coincides with higher excess harm.", fontsize=8.5)
    return fig


def transitions(points):
    fig = Figure(figsize=(8, 3.7), layout="constrained")
    ax = fig.subplots()
    fig.suptitle("Changes in correctness after a different-class background swap")
    y = np.arange(8)
    ax.set_yticks(y, ROWS)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=.8)
    ax.axhline(3.5, color="#B7C7D1", lw=.8)
    ax.barh(y, -points.R, .58, color="#65ACB1", label="Wrong → correct (−R)")
    ax.barh(y, points.H, .58, color="#E19B6B", label="Correct → wrong (H)")
    ax.plot(points.gap, y, "D", color=INK, ms=5, label="Net drop (H − R)")
    ax.set_xlabel("Signed contribution to the accuracy drop (pp)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncols=3, frameon=False)
    return fig


def background_classes(source, points):
    frame = read_split(source, "paired")
    correct = frame[MODELS].eq(frame.fg_class, axis=0).astype(int)
    s1 = correct[frame.slot == "S1"].set_index(frame.loc[frame.slot == "S1", "fg_id"])
    s2 = correct[frame.slot == "S2"].set_index(frame.loc[frame.slot == "S2", "fg_id"])
    other = frame[frame.slot.str.startswith("D")]
    # 对每个异类背景计算 S1 正确 × (S2 正确 − 异类背景正确)，然后按供体类别平均。
    e = s1.loc[other.fg_id].to_numpy() * (s2.loc[other.fg_id].to_numpy() - correct.loc[other.index].to_numpy())
    values = pd.DataFrame(e).groupby(other.bg_class.to_numpy()).mean().T.to_numpy() * 100
    np.testing.assert_allclose(values.mean(axis=1), points.E, atol=1e-8)
    labels = other.groupby("bg_class").bg_id.first().str.split("/").str[0]
    labels = labels.str.replace(r"^\d+[_-]?", "", regex=True).str.title()
    return matrix(values, labels, "Excess harm by background source class (pp)")


def plot_results(results):
    tables = results / "tables"
    official = pd.read_csv(tables / "official.csv").set_index("model").loc[MODELS, SPLITS + ["bg_gap"]]
    paired, contrasts, pairs = [pd.read_csv(tables / f"{name}.csv").query("subset == 'all'")
                                for name in ("paired", "contrasts", "reversals")]
    points = paired.pivot(index="model", columns="metric", values="estimate").loc[MODELS] * 100
    out = results / "figures"
    out.mkdir(exist_ok=True)
    with mpl.rc_context({"font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                         "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlepad": 9,
                         "figure.titlesize": 12, "figure.titleweight": "bold", "pdf.fonttype": 42,
                         "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
                         **{f"axes.spines.{side}": False for side in ("top", "right", "bottom", "left")}}):
        columns = ["Original", "Only-FG", "Only-BG-T", "Mixed-Same", "Mixed-Rand", "Mixed-Next", "BG gap (pp)"]
        save(matrix(official.to_numpy() * 100, columns, "ImageNet-9   ·   Top-1 accuracy (%) and background gap",
                    official=True), out, "official")
        save(forest(paired), out, "paired")
        save(forest(contrasts, effects=True), out, "contrasts")
        save(rankings(points, pairs), out, "reversals")
        save(transitions(points), out, "transitions")
        source = results / "predictions"
        if all((source / f"{m}_paired.csv").is_file() for m in MODELS):
            save(background_classes(source, points), out, "background_classes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    plot_results(parser.parse_args().results)
