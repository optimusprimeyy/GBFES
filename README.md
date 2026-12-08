# GBFES

Granular-Ball Fuzzy Entropy Based Multi-Granularity Fusion Model for Anomaly Detection.

## Repository layout

```text
GBFES/
├── run_unified_benchmark.py  # Inspection and archived-result analysis
├── analyze_results.py       # AUC means, sample SDs, paired differences and runtime summaries
├── gbfes_fixed_params.json  # Fixed settings, seeds and the archived search grids
├── requirements.txt
├── AGENTS.md
├── data/                   # Available unsplit MAT inputs; coverage is recorded in schemas/
│   ├── source_csv/
│   └── schemas/
├── model/                  # Frozen GBFES scoring implementation
├── baselines/              # Available baseline implementations and interface notes
├── utils/                  # Data/index checks, environment capture and record utilities
├── vendor/archives/        # Original source snapshots, including historical implementations
├── scripts/                # Local and Slurm analysis launchers
├── tests/
├── results/paper28/
│   ├── config.json
│   ├── environment.json
│   ├── comparison/         # Published-cohort mean/SD tables and archived run records
│   ├── ablation/
│   ├── runtime/
│   ├── sensitivity/
│   └── <dataset>/seed42/   # Actual split, preprocessing and method-level score records
├── paper/                  # Existing manuscript and figures; tables/ and tools/ added
├── response/               # Existing response letter
└── notes/                  # Organization, provenance and historical records
```

## Start here

Use Python 3.11. First inspect the package, then validate the archived results:

```bash
python run_unified_benchmark.py --mode inspect
python run_unified_benchmark.py --mode analyze
python -m unittest discover -s tests
```

The analysis uses the saved records; it does not train models. It writes derived summaries under `results/paper28/summary/` without replacing source scores or tables.

## Experimental scope

The paper cohort contains 28 datasets and 11 methods, with split seeds 42/43/44 and DRL/DIF neural seeds 10042/10043/10044. GBFES uses L=8, a neighborhood upper limit of eight, alpha=0.1:0.1:0.9 and beta=0.05:0.05:1.00. Alpha and beta are searched; the configuration filename does not imply that these two values were fixed across datasets.

The archived shallow results select parameters using AUC on the same evaluation batch used for reporting. This is label-assisted evaluation, not an independent validation/test protocol. The 28 datasets form an exploratory cohort selected after the larger benchmark was inspected. Preserve these distinctions when citing or reproducing the results.

## Reproduction limits

`model/frozen/` and `vendor/archives/` preserve the original scoring and server code. Some imports, caches and paths depend on the original Linux server. Full training orchestration for all 11 methods is not portable in this package, and the separate DIF training entry is not included. Do not run a historical entry as if it were the current paper protocol.

Raw MAT files for all 28 paper datasets are included; schemas and source checksums are listed in `data/schemas/dataset_manifest.csv`. Archived scores, labels, original indices and selected settings are included for all 924 method/dataset/seed runs. Model weights are not included. `results/paper28/runtime/environment.json` records the timing environment separately from the main experiment environment.

Existing manuscript and response files are preserved. This reorganization does not update the accepted text or rerun experiments. Source code is retained with its original attribution; this repository does not grant additional rights over third-party code or datasets.
