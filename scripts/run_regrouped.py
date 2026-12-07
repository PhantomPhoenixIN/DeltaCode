"""Run the registered instrument against the revised cohort directory."""
from pathlib import Path
import runpy
import sys

from deltacode import codenet_cohort

ROOT = codenet_cohort.ROOT
codenet_cohort.OUT = ROOT / "results/codenet_confirmatory_v2"
runpy.run_module("deltacode." + sys.argv[1], run_name="__main__", alter_sys=True)
