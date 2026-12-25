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

## Fuzzy baselines

Method: score every name-alias combination with `rapidfuzz.fuzz.token_sort_ratio` and keep the
best. `fuzzy_translit` first romanises names with `anyascii`. Matchers see names only. The threshold
is the F1-best one on validation; the test split is scored once per run. The interval is a bootstrap
over clusters (1,000 resamples).

Results: see [matching_baselines.md](../eval/results/tables/matching_baselines.md).

Transliteration made little difference: test F1 0.902 against 0.898 with overlapping intervals,
with slightly higher recall and a slightly higher false-positive rate. No significance test was run
on the paired difference.

For reference, at 50% matches a matcher that always answers "match" would score F1 0.667.

## Limits

- The flat file has no official cluster labels, so ours are rebuilt from ids and referents. Ids in
  OpenSanctions data are not guaranteed stable, so some leakage between splits may remain.
- These are analyst judgements on pairs that were already candidates, so results do not describe
  screening against a full sanctions list.
- Precision is measured at 50% matches. Real screening has far fewer matches, so precision in use
  would be lower. Recall and false-positive rate do not depend on the mix.
- The fuzzy baselines are deterministic, so standard deviation over seeds does not apply. The 3+
  seeds rule starts with the first seeded model.
- Latency is recorded in each run file but varies with machine load; it is not in the tables.
