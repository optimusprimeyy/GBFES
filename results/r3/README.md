# Reproducibility files for the red-marked R3 draft

These files were derived from the supplied 82-dataset archives without training, prediction or parameter-search reruns.

- all82_mean_sd.csv: final D (named GBFES) and eleven baselines, 82 datasets, three-split means and sample SDs.
- selected24_mean_sd.csv and selected24_dataset_metadata.csv: the disclosed exploratory subset.
- all82_run_details.csv: archived run-level AUCs and provenance; method A is a control and D is the final method.
- all82_D_ablations.csv: actual test-phase D component/module controls, with common-parameter variants explicitly named.
- cohort_mean_AUC.csv: selected24, original28, complete82 and source-family summaries.
- D_selected_training_parameters.csv: training-selected beta, alpha, exact training scale and bandwidth.
- ranking_statistics.json: reference rank statistics, using uniform 12-decimal tie handling.
- recompute_statistics.py: run with Python, NumPy, pandas and SciPy; --solve additionally reproduces the exploratory objective.
- subset_selection_record.json and subset_selection.py: original selection provenance and selector snapshot. The standalone recompute_statistics.py avoids those snapshots' machine-specific archive paths.
- algorithm_source/: verbatim archived final-method source, protocol, environment and version snapshot. This is a source snapshot, not a claim of a self-contained cold-start runner; the server project provides its remaining inputs and dependencies.

The selected24 optimization maximizes the minimum mean test-AUC advantage over eleven baselines. It is outcome-based selection and not independent confirmatory evidence. Full82 and original28 results are retained. Ordinary significance tests on the selected subset cannot undo selection bias.

Original features, model weights and the complete prediction-array archive are not duplicated here. No actual MATLAB-runtime parity or new equal-information-regime comparison was performed.
