"""Unified inspection and analysis entry for the GBFES paper package."""
import argparse
import json
from pathlib import Path
from utils.records import read_csv

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['inspect', 'analyze'], default='inspect')
    parser.add_argument('--experiment', type=Path, default=ROOT / 'results/paper28')
    args = parser.parse_args()
    if args.mode == 'analyze':
        from analyze_results import analyze
        print(json.dumps(analyze(args.experiment), indent=2))
        return
    config = json.loads((ROOT / 'gbfes_fixed_params.json').read_text(encoding='utf-8-sig'))
    manifest = read_csv(ROOT / 'data/schemas/dataset_manifest.csv')
    print(json.dumps(dict(experiment=config['name'], datasets=len(config['datasets']),
                          methods=config['methods'], split_seeds=config['split_seeds'],
                          raw_MAT_available=sum((ROOT/'data'/(r['dataset']+'.mat')).exists() for r in manifest),
                          raw_MAT_missing=[r['dataset'] for r in manifest
                                           if not (ROOT/'data'/(r['dataset']+'.mat')).exists()],
                          scoring_source='model/frozen',
                          full_training_runner_available=False,
                          next_step='Use --mode analyze to verify saved results. See scripts/README.md for server limitations.'), indent=2))

if __name__ == '__main__':
    main()
