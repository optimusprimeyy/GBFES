# GBFES model

`frozen/` contains the November paper scoring implementation, copied byte-for-byte from the current main snapshot. It implements GB construction, merging, nearest-MGB local scoring, bandwidth scaling, entropy and certified ordering. The implementation uses sibling imports and original server context; it is not advertised as a standalone cross-platform training package. The original snapshot is also retained under `vendor/archives/current28/` for provenance.
