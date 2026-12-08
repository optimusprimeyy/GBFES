"""Python MFGAD, ported from MFGAD.m and its fuzzy-relation helpers."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark_fuzzy import MFGAD

if __name__=='__main__':
    from run_python_fuzzy import main
    main(['--methods','MFGAD',*sys.argv[1:]])
