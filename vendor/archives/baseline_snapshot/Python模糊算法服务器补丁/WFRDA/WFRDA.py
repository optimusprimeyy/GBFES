"""Python WFRDA, ported from WFRDA.m and wfrda_kersim.m."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark_fuzzy import WFRDA

if __name__=='__main__':
    from run_python_fuzzy import main
    main(['--methods','WFRDA',*sys.argv[1:]])
