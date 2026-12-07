"""Check the frozen extractor against the archived cohort across languages."""
from pathlib import Path
import runpy

import numpy as np
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "baselines/DeltaCode_Original/representation.py"
COHORT = ROOT / "results/codenet_confirmatory_v2/cohort.parquet"


@pytest.mark.skipif(not COHORT.is_file(), reason="Requires the archived CodeNet cohort")
def test_historical_vectors_match_frozen_extractor():
    frozen = runpy.run_path(str(BASELINE))
    remaining = dict.fromkeys(frozen["LANGUAGES"], 4)
    columns = ["program_before", "program_after", "language_before", "vector"]
    for batch in pq.ParquetFile(COHORT).iter_batches(columns=columns, batch_size=256):
        for row in batch.to_pylist():
            language = row["language_before"]
            if not remaining[language]:
                continue
            result = frozen["represent"](row["program_before"], row["program_after"], language)
            assert result["available"]
            local = frozen["local_vector"](result["events"])
            values = [*result["signed"].values(), *result["relative"].values(), *local.values()]
            np.testing.assert_array_equal(np.asarray(values, dtype=np.float32), row["vector"])
            remaining[language] -= 1
        if not any(remaining.values()):
            break
    assert not any(remaining.values()), remaining
