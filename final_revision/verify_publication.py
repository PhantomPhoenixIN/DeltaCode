"""Verify the current qualitative manuscript; historical verifier is in Git c249751."""
from pathlib import Path
import runpy
import sys
folder=Path(__file__).resolve().parent/'qualitative_revision'
sys.path.insert(0,str(folder))
runpy.run_path(str(folder/'verify.py'),run_name='__main__')
