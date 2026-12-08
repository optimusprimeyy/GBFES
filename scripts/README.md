# Server scripts

`analyze.sh` and `analyze.slurm` analyze existing archived records; they do not submit new model training.

Full archived server experiments require original input registries, preflight partitions, caches and server paths. The previous code tree is retained under vendor/archives. Inspect the specific historical protocol before executing an entry. A portable, all-method training runner has not been implemented by this organizational change. The root entry exposes only supported inspection and analysis modes; it does not silently dispatch a different historical protocol.
