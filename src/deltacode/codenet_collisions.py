"""Empirical collision groups on the frozen CodeNet evidence coordinates."""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .codenet_cohort import OUT
from .pbs import atomic_json
from .quixbugs import write_csv


def run():
    path = OUT / "collisions"
    path.mkdir(exist_ok=True)
    table = pq.read_table(OUT / "cohort.parquet",
                          columns=["sample_id", "language_before", "label_value", "vector"])
    labels = table["label_value"].to_pylist()
    languages = table["language_before"].to_pylist()
    values = table["vector"].combine_chunks().values.to_numpy().reshape(-1, 180)
    forms = {"signed": values[:, :45], "absolute": np.abs(values[:, :45]),
             "local": values[:, 90:], "full": values}
    numbers, examples = [], []
    for form, data in forms.items():
        for language in ("all", *sorted(set(languages))):
            groups = defaultdict(Counter)
            for index, row in enumerate(data):
                if language != "all" and languages[index] != language:
                    continue
                # Signed zero encodings compare equal even if the sign bit differs.
                sample = np.where(row == 0, 0, row)
                checksum = hashlib.sha256(sample.astype("<f4", copy=False).tobytes()).hexdigest()
                groups[checksum][labels[index]] += 1
            repeated = [counter for counter in groups.values() if counter.total() > 1]
            mixed = [counter for counter in repeated if len(counter) > 1]
            total = sum(counter.total() for counter in groups.values())
            numbers.append(dict(form=form, language=language, rows=total, exact_groups=len(groups),
                                repeated_groups=len(repeated), mixed_groups=len(mixed),
                                rows_in_mixed_groups=sum(counter.total() for counter in mixed),
                                empirical_accuracy_bound=sum(max(counter.values()) for counter in groups.values()) / total))
            for key, counter in sorted(groups.items(), key=lambda item: (-item[1].total(), item[0])):
                if len(counter) < 2:
                    continue
                examples.append(dict(form=form, language=language, sha256=key, rows=counter.total(),
                                     labels="|".join(f"{key}:{value}" for key, value in sorted(counter.items()))))
                if sum(row["form"] == form and row["language"] == language for row in examples) >= 10:
                    break
    write_csv(path / "representation_collisions.csv", numbers)
    if examples:
        write_csv(path / "mixed_groups.csv", examples)
    atomic_json(path / "complete.json", {"forms": list(forms), "cohort": OUT.name})


if __name__ == "__main__":
    run()
