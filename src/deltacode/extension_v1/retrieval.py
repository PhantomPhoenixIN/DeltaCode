"""Fixed-index retrieval across all four authored renderings."""
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from deltacode.pbs import ROOT, atomic_json, file_digest
from .cohort import OUT
from .features import extract


def run():
    dataset = OUT / "behavioral.json"
    config = ROOT / "configs/extension_v1/authored_retrieval.json"
    rows = json.loads(dataset.read_text())["rows"]
    for row in rows:
        row["lexical_counts"] = extract(row["before"], row["after"], row["language"])["l0"]
    metrics = []
    summaries = []
    for a, b in permutations(sorted({row["language"] for row in rows}), 2):
        query = [row for row in rows if row["language"] == a]
        index = [row for row in rows if row["language"] == b]
        for method in json.loads(config.read_text())["methods"]:
            X, Y = (np.array([row[method] for row in subset]) for subset in (query, index))
            denominator = np.outer(np.linalg.norm(X, axis=1), np.linalg.norm(Y, axis=1))
            similarity = np.divide(X @ Y.T, denominator, out=np.zeros(denominator.shape), where=denominator > 0)
            comparison = []
            for i, row in enumerate(query):
                target, = (j for j, candidate in enumerate(index) if candidate["template"] == row["template"])
                scores = similarity[i]
                relative = scores - scores[target]
                lo = 1 + np.count_nonzero(relative > 1e-12)
                hi = np.count_nonzero(relative >= -1e-12)
                ranks = np.arange(lo, hi+1)
                result = {"mrr": float(np.mean(1/ranks)), "map": float(np.mean(1/ranks)),
                          "ndcg": float(np.mean(1/np.log2(ranks+1))), "tie_size": int(hi-lo+1)}
                for k in (1, 5, 10):
                    result[f"recall_at_{k}"] = float(np.mean(ranks <= k))
                    result[f"precision_at_{k}"] = result[f"recall_at_{k}"] / k
                comparison.append(result)
                metrics.append({"query_language": a, "target_language": b,
                                "method": method, "template": row["template"], **result})
            summaries.append({"query_language": a, "target_language": b, "method": method,
                              "queries": len(query), **{key: float(np.mean([r[key] for r in comparison]))
                                                          for key in comparison[0]}})
    atomic_json(OUT / "authored_retrieval.json", {"results": summaries, "per_query": metrics,
                "dataset_sha256": file_digest(dataset), "config_sha256": file_digest(config),
                "program_sha256": file_digest(Path(__file__)), "cohort_type": "authored template alignment"})


if __name__ == "__main__":
    run()
