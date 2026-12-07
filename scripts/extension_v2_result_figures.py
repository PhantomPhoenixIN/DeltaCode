"""Render manuscript figures from the archived DeltaCode result tables."""

import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "extension_v2"
FIGURES = ROOT / "manuscript_v2" / "figures"
INK = "#172e46"
TEAL = "#086d6b"
SLATE = "#64758a"
GRID = "#dfe6ee"
RUST = "#a34830"
ENCODERS = (
    ("codebert", "CodeBERT"),
    ("graphcodebert", "GraphCodeBERT"),
    ("unixcoder", "UniXcoder"),
    ("codet5", "CodeT5"),
)


def read_rows(name):
    with (RESULTS / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def style_axis(ax, title=None):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.65)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(SLATE)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=3, color=SLATE)
    if title:
        ax.set_title(title, loc="left", pad=8, fontweight="bold", color=INK)


def collision_refinement():
    rows = {(row["language"], row["representation"]): row
            for row in read_rows("collision_analysis.csv")}
    left_method, right_method = "legacy_full", "legacy_relational"
    fig, (affected, ceiling) = plt.subplots(1, 2, figsize=(7.15, 2.52),
                                           layout="constrained",
                                           gridspec_kw={"width_ratios": [1.03, 1]})
    counts = [int(rows["all", method]["rows_in_mixed_groups"])
              for method in (left_method, right_method)]
    affected.barh([0, 1], counts, color=[INK, TEAL], height=.43, zorder=3)
    for y, count in enumerate(counts):
        affected.text(count + 1100, y, f"{count:,}", va="center",
                      color=INK, fontweight="bold")
    affected.set(yticks=[0, 1], yticklabels=["Original", "+ Roles"], xlim=(0, 62500),
                 ylim=(1.65, -.65), xlabel="Rows with conflicting labels in their vector group")
    affected.xaxis.set_major_locator(MultipleLocator(15000))
    affected.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value/1000:g}k"))
    style_axis(affected, "A   Fewer rows in mixed groups")

    languages = (("all", "All"), ("c", "C"), ("cpp", "C++"), ("java", "Java"), ("python", "Python"))
    for y, (language, _) in enumerate(languages):
        original, enriched = (float(rows[language, method]["empirical_accuracy_ceiling"])
                              for method in (left_method, right_method))
        ceiling.plot([original, enriched], [y, y], color=SLATE, linewidth=1.4)
        ceiling.scatter(original, y, s=31, color=INK, marker="o",
                        label="Original" if y == 0 else None, zorder=3)
        ceiling.scatter(enriched, y, s=34, color=TEAL, marker="D",
                        label="+ Roles" if y == 0 else None, zorder=3)
        ceiling.text(enriched + .0035, y, f"+{100*(enriched-original):.1f}", va="center",
                     fontsize=8, color=TEAL, fontweight="bold")
    ceiling.set(yticks=range(len(languages)), yticklabels=[label for _, label in languages],
                xlim=(.80, .985), ylim=(4.55, -.55),
                xlabel="Empirical ceiling (percentage-point gains labeled)")
    ceiling.xaxis.set_major_locator(MultipleLocator(.05))
    ceiling.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    style_axis(ceiling, "B   Higher ceiling in each language")
    fig.savefig(FIGURES / "collision_refinement.pdf")
    plt.close(fig)


def encoder_fusion():
    scores = read_rows("fusion_results.csv")
    contrasts = read_rows("fusion_contrasts.csv")
    fig, (means, gains) = plt.subplots(1, 2, figsize=(7.15, 2.8), layout="constrained")
    methods = (
        ("neural", "Signed", INK, "o", 0),
        ("length_hybrid", "+ Length", SLATE, "^", -.19),
        ("noise_hybrid", "+ Noise", RUST, "x", .19),
        ("l5_hybrid", "+ L5", TEAL, "D", 0),
    )
    for y, (encoder, _) in enumerate(ENCODERS):
        values = {}
        for method, _, _, _, _ in methods:
            rows = [row for row in scores if row["encoder"] == encoder and row["method"] == method]
            assert len({row["seed"] for row in rows}) == len(rows) == 5
            values[method] = mean(float(row["macro_f1"]) for row in rows)
        means.plot([values["neural"], values["l5_hybrid"]], [y, y], color=GRID, linewidth=2)
        for method, label, color, marker, offset in methods:
            means.scatter(values[method], y + offset, s=31, color=color, marker=marker,
                          label=label if y == 0 else None, zorder=3)

        rows = [row for row in contrasts
                if row["encoder"] == encoder and row["a"] == "l5_hybrid" and row["b"] == "neural"]
        assert len({row["seed"] for row in rows}) == len(rows) == 5
        split_gains = []
        for offset, row in zip((-.29, -.19, -.09, .01, .11), rows, strict=True):
            point = float(row["delta_macro_f1"])
            low, high = float(row["lower_95"]), float(row["upper_95"])
            gains.hlines(y + offset, low, high, color=TEAL, linewidth=.85)
            gains.scatter(point, y + offset, s=9, color=TEAL, zorder=3)
            split_gains.append(point)
        gains.scatter(mean(split_gains), y + .27, s=31, marker="D", color=INK, zorder=4)

    labels = [label for _, label in ENCODERS]
    means.set(xlabel="Mean macro-F1", xlim=(.08, .175), ylim=(4.45, -.55),
              yticks=range(4), yticklabels=labels)
    means.xaxis.set_major_locator(MultipleLocator(.02))
    style_axis(means, "A   L5 outperforms both controls")
    means.legend(loc="lower right", ncols=2, frameon=False, fontsize=8,
                 handletextpad=.25, columnspacing=.85)
    gains.set(xlabel="Macro-F1 gain over signed embedding", xlim=(-.004, .082),
              ylim=(4.45, -.55), yticks=range(4), yticklabels=labels)
    gains.xaxis.set_major_locator(MultipleLocator(.02))
    gains.axvline(0, color=SLATE, linestyle=(0, (3, 2)), linewidth=1)
    style_axis(gains, "B   Gains across all five splits")
    fig.savefig(FIGURES / "frozen_encoder_fusion.pdf")
    plt.close(fig)


def authored_effects():
    source = ROOT / "results" / "extension_v1" / "authored_statistics.json"
    effects = json.loads(source.read_text())["results"]["relational_minus_legacy"]
    fig, ax = plt.subplots(figsize=(3.46, 1.58), layout="constrained")
    ax.axvline(0, color=SLATE, linestyle=(0, (3, 2)), linewidth=1)
    for y, (key, color, marker) in enumerate((("mrr", TEAL, "D"), ("auc", RUST, "o"))):
        point = effects[f"{key}_difference"]
        low, high = effects[f"{key}_interval_95"]
        ax.errorbar(point, y, xerr=[[point - low], [high - point]], fmt=marker,
                    color=color, capsize=3.2, linewidth=1.6, markersize=5)
        ax.text(high + .013, y, f"{point:+.3f}", va="center", color=color, fontsize=8.3,
                fontweight="bold")
    ax.set(xlim=(-.21, .485), ylim=(1.53, -.53), xlabel="Gain over original representation",
           yticks=[0, 1], yticklabels=["Retrieval\nMRR", "Behavior\nROC-AUC"])
    ax.set_xticks([-.2, 0, .2, .4])
    style_axis(ax)
    fig.savefig(FIGURES / "authored_effects.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 8.5,
                         "axes.titlesize": 10, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
    collision_refinement()
    encoder_fusion()
    authored_effects()
