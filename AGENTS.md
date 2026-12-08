# Repository instructions

- Keep documentation and public interface names in English. Preserve dataset identifiers and third-party source attribution.
- Do not overwrite raw data, archived scores, split indices or selected parameters.
- Use new experiment directories for new runs; record config, environment, exact indices, preprocessing scope, seeds, timing scope and failures.
- Report the actual parameter-selection and evaluation protocol. Do not relabel same-batch selection as independent held-out testing.
- Do not select datasets, seeds or methods after viewing scores and present the selection as pre-specified.
- Preserve stable scoring, certified ordering and true ties. Algorithm changes require separate validation.
- Inspect `data/schemas/dataset_manifest.csv` before launching an experiment. Fail explicitly on missing inputs.
- Historical code is under vendor/archives; do not silently treat it as the current runner.
- Before submitting changes, run archived-result analysis and the index/summary checks in tests.
- Do not push, rewrite Git history or contact collaborators without user authorization.
