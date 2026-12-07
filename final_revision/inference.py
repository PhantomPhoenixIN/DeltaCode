"""Conditional group bootstrap and aligned metric verification for held-out predictions."""

import json
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

from common import CONFIG, OUT, PLAN, f1_from_confusion, scores, write_table
from deltacode.pbs import file_digest


def read_arm(folder, setting, name):
    path = folder / f"{setting}-{name}.parquet"
    receipt = json.loads(path.with_suffix(".json").read_text())
    if receipt["prediction_sha256"] != file_digest(path) or receipt["protocol_sha256"] != file_digest(CONFIG):
        raise ValueError(f"Prediction receipt mismatch: {path}")
    records = pq.read_table(path).to_pydict()
    predicted = np.asarray(records["predicted"])
    actual = np.asarray(records["actual"])
    probability = np.asarray(records["probability"]) if "probability" in records else None
    calculated = scores(actual, predicted, probability, len(receipt["test"]["confusion"]))
    for key in ("macro_f1", "accuracy", "log_loss", "brier"):
        if key in calculated and abs(calculated[key] - receipt["test"][key]) > 1e-9:
            raise ValueError(f"Recorded score mismatch: {path} {key}")
    return records, actual, predicted, probability


def paired_bootstrap(groups, actual, first, second, pa, pb, size, replicates, seed):
    _, inverse = np.unique(groups, return_inverse=True)
    n_groups = int(inverse.max()) + 1
    def contingency(guess):
        values = inverse * size * size + actual * size + guess
        return np.bincount(values, minlength=n_groups * size * size).reshape(n_groups, size * size)
    a, b = contingency(first), contingency(second)
    counts = np.bincount(inverse)
    truth = np.arange(len(actual)), actual
    row_change = np.log(np.maximum(pa[truth], np.finfo(float).eps)) - np.log(
        np.maximum(pb[truth], np.finfo(float).eps))
    loss = np.bincount(inverse, weights=row_change)
    rng = np.random.default_rng(seed)
    boot_f1, boot_loss = [], []
    for offset in range(0, replicates, 250):
        weights = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups),
                                  size=min(250, replicates - offset)).astype(float)
        pred_a = (weights @ a).reshape(-1, size, size)
        pred_b = (weights @ b).reshape(-1, size, size)
        boot_f1.extend(f1_from_confusion(pred_a) - f1_from_confusion(pred_b))
        boot_loss.extend((weights @ loss) / (weights @ counts))
    return {
        "groups": n_groups, "replicates": replicates,
        "delta_macro_f1": float(f1_from_confusion(a.sum(axis=0).reshape(size, size))
                                - f1_from_confusion(b.sum(axis=0).reshape(size, size))),
        "macro_f1_lower": float(np.quantile(boot_f1, .025)),
        "macro_f1_upper": float(np.quantile(boot_f1, .975)),
        "log_loss_gain_nats": float(row_change.mean()),
        "log_loss_gain_lower": float(np.quantile(boot_loss, .025)),
        "log_loss_gain_upper": float(np.quantile(boot_loss, .975)),
    }


def main():
    summary, differences = [], []
    primary = {tuple(a) for a in PLAN["primary_contrasts"]}
    extra = {
        ("known", "prior_language_probability", "prior_probability"),
        ("known", "length", "prior_probability"), ("known", "l5", "prior_probability"),
        ("known", "original", "prior_probability"), ("known", "lexical_selected", "prior_probability"),
        ("known", "encoder_l5", "encoder"), ("code", "control", "relational"),
        ("code", "lexical_l5", "lexical_selected"), ("code", "lexical_noise", "lexical_selected"),
        ("known", "lexical_l5", "lexical_selected"), ("code", "lexical_relational", "lexical_selected"),
        ("known", "context_relational", "context_matched"), ("known", "context_l5", "context_matched"),
        ("code", "lexical_encoder", "lexical_selected"), ("code", "lexical_encoder_l5", "lexical_encoder"),
    }
    for seed in PLAN["seeds"]:
        folder = OUT / "prediction" / str(seed)
        fractions = {}
        for receipt in sorted(folder.glob("*.json")):
            record = json.loads(receipt.read_text())
            if "test" not in record:
                continue
            fields = {key: value for key, value in record["test"].items() if key not in ("confusion", "per_class")}
            if "log_loss" not in fields:
                fields.update(log_loss=None, brier=None)
            ordered = {key: fields[key] for key in ("macro_f1", "micro_f1", "weighted_f1", "accuracy",
                       "balanced_accuracy", "macro_f1_supported", "log_loss", "brier")}
            chosen = record.get("selected", {})
            summary.append({"seed": seed, "setting": record["setting"], "arm": record["arm"],
                            **ordered, "reconstructed_macro_f1": record.get("reconstructed_nine", {}).get("macro_f1"),
                            "selected_C": chosen.get("C"), "optimizer_iterations": chosen.get("iterations"),
                            "converged": chosen.get("converged"), "objective": chosen.get("objective"),
                            "wall_seconds": record.get("seconds"), "peak_rss_mib": record["process_peak_rss_mib"],
                            "receipt": str(receipt.relative_to(OUT))})
        for setting, arm, baseline in sorted(primary | extra):
            if not all((folder / f"{setting}-{value}.json").is_file() for value in (arm, baseline)):
                continue
            r_a, actual, pred_a, pa = read_arm(folder, setting, arm)
            r_b, _, pred_b, pb = read_arm(folder, setting, baseline)
            if any(r_a[key] != r_b[key] for key in ("row", "sample_id", "group", "actual", "previous")):
                raise ValueError("Comparison misaligns held-out examples or labels")
            effect = paired_bootstrap(r_a["group"], actual, pred_a, pred_b, pa, pb,
                                      9 if setting == "code" else 3, PLAN["bootstrap"]["replicates"],
                                      PLAN["bootstrap"]["seed"] + seed)
            differences.append({"seed": seed, "setting": setting, "arm": arm, "baseline": baseline,
                                "prespecified": (setting, arm, baseline) in primary, **effect})
    if summary:
        write_table(OUT / "prediction_summary.csv", summary)
    if differences:
        write_table(OUT / "conditional_bootstrap.csv", differences)


if __name__ == "__main__":
    main()
