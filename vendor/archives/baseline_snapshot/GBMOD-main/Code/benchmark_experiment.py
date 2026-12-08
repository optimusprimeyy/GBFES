"""Three shared stratified splits. Original entry backed up in _protocol_backup_20261012."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from run_benchmark import main

if __name__ == '__main__':
    main(['--methods', 'GBMOD', *sys.argv[1:]])
