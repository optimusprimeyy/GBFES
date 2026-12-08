"""Python FGAS, ported from the supplied MATLAB implementation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark_fuzzy import FGAS

if __name__=='__main__':
    from run_python_fuzzy import main
    main(['--methods','FGAS',*sys.argv[1:]])
