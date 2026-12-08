# Input data

All 28 paper-cohort MAT files are unsplit inputs copied from the existing local datasets directory. Each contains a `trandata` matrix: samples are rows, features are all columns except the last, and the last column is the label (normal=0, anomaly=1). Dimensions, anomaly counts and all 84 saved evaluation-label arrays were checked against the result records. Source and copied-file checksums are in schemas/dataset_manifest.csv. Original historical partitions are under results/paper28/<dataset>/seed<seed>/split.json. No data were resampled or relabeled during reorganization.

source_csv/ is reserved for original CSV inputs; none are included. No raw CSV conversion was invented.
