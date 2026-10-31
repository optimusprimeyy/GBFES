"""Train-selected main parameters, fixed-alpha fusion and single-module ablations."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_benchmark import main

if __name__=='__main__':
    main(['--methods','GBFES','--gbfes-ablation',*sys.argv[1:]])
