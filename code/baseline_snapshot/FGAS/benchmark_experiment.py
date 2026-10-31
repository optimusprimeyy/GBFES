"""FGAS MATLAB implementation with shared stratified splits and train-only tuning."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_benchmark import main

if __name__=='__main__':
    main(['--methods','FGAS',*sys.argv[1:]])
