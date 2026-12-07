"""Rerun authored diagnostic while preserving the historical evidence bytes."""
import os,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parents[1]
historical=here/'results/next_revision/unchanged_context_diagnostic.json'
original=historical.read_bytes()
try:
 subprocess.run([sys.executable,str(here/'next_revision/context_diagnostic.py')],check=True,
                env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
 (here/'artifacts/qualitative/execution_witnesses.json').write_bytes(historical.read_bytes())
finally:
 historical.write_bytes(original)
