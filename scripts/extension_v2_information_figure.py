"""Plot archived exact entropy and split-wise predictive gain."""
import csv

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from deltacode.pbs import ROOT

OUT = ROOT / "results/extension_v2"


def main():
    with (OUT / "collision_analysis.csv").open() as stream:
        entropies = {row["representation"]: float(row["empirical_entropy_bits"])
                     for row in csv.DictReader(stream) if row["language"] == "all"}
    with (OUT / "information_analysis.csv").open() as stream:
        effects = [row for row in csv.DictReader(stream) if row["enriched"] == "legacy_relational"]
    fig, (entropy, gain) = plt.subplots(1, 2, figsize=(8.2, 3.0), layout="constrained")
    for names, label, marker in (([f"l{i}" for i in range(6)], "Cumulative hierarchy", "o"),
                                 (["legacy_full", "legacy_relational", "legacy_dependency"],
                                  "Legacy enrichments", "s")):
        entropy.plot(range(len(names)), [entropies[name] for name in names], marker=marker, label=label)
    entropy.set(xlabel="Refinement step", ylabel="Empirical conditional entropy (bits)",
                xlim=(-.2, 5.2), xticks=range(6))
    entropy.set_ylim(bottom=0)
    entropy.legend(frameon=False, fontsize=8)

    learners = {"logistic": "Logistic regression", "histogram": "Histogram boosting",
                "extra_trees": "Extra Trees", "mlp": "MLP"}
    seeds = list(dict.fromkeys(row["split_seed"] for row in effects))
    shifts = dict(zip(seeds, np.linspace(-.28, .28, len(seeds))))
    colors = dict(zip(seeds, plt.get_cmap("cividis")(np.linspace(.06, .84, len(seeds)))))
    gain.axvline(0, color="0.35", linewidth=.8)
    for position, learner in enumerate(learners):
        for row in (row for row in effects if row["learner"] == learner):
            seed = row["split_seed"]
            height = position + shifts[seed]
            gain.hlines(height, float(row["lower_95"]), float(row["upper_95"]), color=colors[seed])
            gain.plot(float(row["gain_nats_per_example"]), height, "o", color=colors[seed],
                      markersize=3, label=seed if position == 0 else None)
    gain.set(xlabel="Log-loss gain from relational features (nats/example)",
             yticks=range(len(learners)), yticklabels=list(learners.values()))
    gain.invert_yaxis()
    gain.legend(title="Split", loc="lower right", fontsize=7, title_fontsize=7, frameon=False)
    for ax in (gain, entropy):
        ax.grid(axis="x", alpha=.18)
        ax.tick_params(labelsize=8)
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "collision_entropy_and_predictive_gain.pdf")
    fig.savefig(folder / "collision_entropy_and_predictive_gain.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    main()
