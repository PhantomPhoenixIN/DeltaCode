"""Re-evaluate fixed verified authored inputs without recompiling runtimes."""

import json
from behavior import evaluate
from common import OUT, write_table

if __name__ == "__main__":
    rows = json.loads((OUT / "behavior_fixtures.json").read_text())["rows"]
    metrics, predictions = evaluate(rows)
    write_table(OUT / "behavior_metrics.csv", metrics)
    write_table(OUT / "behavior_predictions.csv", predictions)
