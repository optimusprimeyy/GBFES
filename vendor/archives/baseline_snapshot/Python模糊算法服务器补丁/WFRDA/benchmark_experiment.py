"""Python WFRDA experiment entry; no MATLAB needed."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_python_fuzzy import main

if __name__=='__main__':main(['--methods','WFRDA',*sys.argv[1:]])
