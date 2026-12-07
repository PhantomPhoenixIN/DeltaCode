"""Render completed CodeNet sensitivity analyses from saved evaluations."""
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1]
base = root / 'results/codenet_confirmatory_v2'
tables = root / 'tables'
methods = json.loads((base / 'equal_dimension/evaluation.json').read_text())['methods']
rows = []
for name, runs in sorted(methods.items()):
    label = name.replace('_', '\\_')
    rows.append(f"{label} & {mean(float(run['macro_f1']) for run in runs):.3f} \\\\")
(tables / 'codenet_equal_dimension.tex').write_text('\n'.join(rows) + '\n')
windows = json.loads((base / 'temporal/evaluation.json').read_text())['windows']
rows = [f"{row['year']} & {row['test']:,} & {row['metrics']['length']:.3f} & {row['metrics']['full']:.3f} & {row['directional_contrast']['delta_macro_f1']:+.3f} \\\\" for row in windows]
(tables / 'codenet_temporal.tex').write_text('\n'.join(rows) + '\n')
