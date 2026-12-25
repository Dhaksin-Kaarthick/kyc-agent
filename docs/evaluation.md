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

- **Some records have no name** (mostly empty fragments on one side of a match). Name-only matchers
  cannot find these, and an empty record hints at the label. Whether to exclude them is undecided.
- The flat file has no official cluster labels, so ours are rebuilt from ids and referents. Ids in
  OpenSanctions data are not guaranteed stable, and leakage between splits does remain: some test
  pairs share a name or registration number with another split. Check this overlap before reporting
  results for any trained model.
- The bootstrap resamples the left side's cluster only. A non-match also belongs to its right side's
  cluster, so the intervals are probably too narrow.
- These are analyst judgements on pairs that were already candidates, so results do not describe
  screening against a full sanctions list.
- Precision is measured at 50% matches. Real screening has far fewer matches, so precision in use
  would be lower. Recall and false-positive rate do not depend on the mix.
- The fuzzy baselines are deterministic, so standard deviation over seeds does not apply. The 3+
  seeds rule starts with the first seeded model.
- Latency is recorded in each run file but varies with machine load; it is not in the tables.
