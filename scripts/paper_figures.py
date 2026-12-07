"""Figures generated from frozen experiment outputs for the manuscript."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})

with (RESULTS / 'codenet_confirmatory_v2/directional_bootstrap.csv').open() as handle:
    directional = list(csv.DictReader(handle))
family = json.loads((RESULTS / 'codenet_confirmatory_v2/family_ablation/evaluation.json').read_text())['contrasts']
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.3), sharey=True)
for ax, rows, label in [(axes[0], directional, 'Signed minus absolute'), (axes[1], family, 'Full minus best family')]:
    for i, row in enumerate(rows):
        estimate = float(row['delta_macro_f1'])
        lo, hi = float(row['lower_95']), float(row['upper_95'])
        ax.errorbar(estimate, i, xerr=[[estimate-lo], [hi-estimate]], fmt='o', color='#176b8a', capsize=2)
    ax.axvline(0, color='#777777', linewidth=.8)
    ax.set_yticks(range(5), [str(row['seed']) for row in rows])
    ax.set_xlabel('Difference in macro-F1')
    ax.set_title(label)
    ax.grid(axis='x', alpha=.18)
axes[0].set_ylabel('Split seed')
fig.tight_layout()
fig.savefig(OUT / 'codenet_contrasts.pdf')
plt.close(fig)

summary = json.loads((RESULTS / 'codenet_confirmatory_v2/efficiency/evaluation.json').read_text())['summaries']
summary = [row for row in summary if row['language'] == 'all']
names = [row['method'].replace('_', ' ') for row in summary]
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8))
colors = ['#176b8a'] + ['#a66928'] * (len(summary)-1)
axes[0].barh(names, [row['median_ms'] for row in summary], color=colors)
axes[0].set_xlabel('Median warm latency (ms per pair)')
axes[1].barh(names, [row['float32_bytes_per_pair'] / 1024 for row in summary], color=colors)
axes[1].set_xlabel('Float32 storage (KiB per pair)')
for ax in axes:
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.18)
fig.tight_layout()
fig.savefig(OUT / 'codenet_efficiency.pdf')
plt.close(fig)

metrics = []
with (RESULTS / 'quixbugs/metrics.csv').open() as handle:
    metrics = list(csv.DictReader(handle))
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for i, method in enumerate(['local', 'signed', 'absolute', 'edited_tokens']):
    vals = [float(next(r['mrr'] for r in metrics if r['direction'] == language and r['method'] == method)) for language in ['python', 'java']]
    ax.plot([0, 1], vals, marker='o', label=method.replace('_', ' '))
ax.set_xticks([0, 1], ['Python queries', 'Java queries'])
ax.set_ylabel('Mean reciprocal rank')
ax.set_ylim(0, .6)
ax.grid(axis='y', alpha=.18)
ax.legend(fontsize=7, frameon=False, ncol=2)
fig.tight_layout()
fig.savefig(OUT / 'quixbugs_direction.pdf')
plt.close(fig)
