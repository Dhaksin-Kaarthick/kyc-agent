# Evaluation

## Matching benchmark v1

Source: OpenSanctions pairs, `pairs-20251209.json.gz` (CC BY-NC 4.0), company pairs only (D-019).
Clusters are rebuilt from ids, referents and positive judgements (largest holds 0.09% of ids).
Each cluster goes to one split; pairs crossing splits are dropped; each split samples matches and
non-matches separately (D-020). The split is frozen in `eval/splits/pairs_v1.csv`.

| Split | Pairs | Matches | Pairs dropped for crossing splits |
|---|---|---|---|
| train | 10,000 | 50.0% | 21,642 |
| validation | 3,000 | 50.0% | 10,581 |
| calibration | 3,000 | 50.0% | 10,841 |
| test | 4,000 | 50.0% | 13,513 |

"Dropped" counts all cross-split company pairs before sampling, by the split of the left side.

Reproduce with `make reproduce`.
