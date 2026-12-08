# GBFES
Sihan Wang, Binbin Sang, Hongmei Chen, Wei Huang, Yeshalem Gezahegn, and Zhong Yuan*, Granular-ball fuzzy entropy based multi-granularity fusion model for anomaly detection, Information Fusion, 105039. (Code)

##Abstract
 Anomaly detection is a key technique in data analysis. Traditional anomaly detection methods make it challenging to capture the characteristic information of data at different granularities. Although existing granular-ball computing methods are good at handling multi-granularity information, {they mainly focus on granular-ball-level anomalies while overlooking intra-GB anomaly difference across samples.}  To address this limitation, our study proposes a novel granular-ball fuzzy entropy-based multi-granularity fusion anomaly detection method. It defines granular-ball based fuzzy information entropy and related metrics, quantifying the uncertainty of data across multi-granularity levels. Then, the anomaly degree of granular balls is assessed using their relative fuzzy entropies. {Next, similar granular balls are merged, and LOF scores are computed using each merged group and its nearest neighboring group to distinguish sample-level anomalies.} Finally, it derives anomaly scores of samples through a multi-granularity fusion strategy combining global anomaly degrees and local anomaly information.  {Experimental results show that the proposed method achieves competitive performance on multiple datasets.}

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

