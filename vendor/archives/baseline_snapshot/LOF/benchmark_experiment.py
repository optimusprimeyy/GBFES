"""PyOD LOF with training-only k selection and held-out batch scoring."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_benchmark import main

if __name__=='__main__':
    main(['--methods','LOF',*sys.argv[1:]])
