# Evaluation

## Matching benchmark v2

Source: OpenSanctions pairs, `pairs-20251209.json.gz` (CC BY-NC 4.0), company pairs only (D-019).
Clusters are rebuilt from ids, referents and positive judgements (largest holds 0.09% of ids).
Pairs where a side has no name are left out (D-021). Each cluster goes to one split; pairs crossing
splits are dropped; each split samples matches and non-matches separately (D-020). The split is
frozen in `eval/splits/pairs_v2.csv`.

| Split | Pairs | Matches | Dropped for crossing splits | Nameless matches left out | Nameless non-matches left out |
|---|---|---|---|---|---|
| train | 10,000 | 50.0% | 21,641 | 2,045 | 2 |
| validation | 3,000 | 50.0% | 10,581 | 646 | 0 |
| calibration | 3,000 | 50.0% | 10,841 | 654 | 0 |
| test | 4,000 | 50.0% | 13,512 | 843 | 2 |

The last three columns count company pairs before sampling, by the split of the left side. In
total 4,192 nameless pairs are left out (4,188 matches, 4 non-matches).

`pairs_v1` (`eval/splits/pairs_v1.csv`) is retired: 523 of its 524 nameless pairs were matches.
Its results are in the git history and must not be compared with v2 results.

Reproduce with `make reproduce`.

## Fuzzy baselines

Method: score every name-alias combination with `rapidfuzz.fuzz.token_sort_ratio` and keep the
best. `fuzzy_translit` first romanises names with `anyascii`. Matchers see names only. The threshold
is the F1-best one on validation; the test split is scored once per run. The interval is a bootstrap
over clusters (1,000 resamples).

Results: see [matching_baselines.md](../eval/results/tables/matching_baselines.md).

Transliteration made little difference: test F1 0.928 against 0.924 with overlapping intervals,
with slightly higher recall and a slightly higher false-positive rate. No significance test was run
on the paired difference.

For reference, at 50% matches a matcher that always answers "match" would score F1 0.667.

## Limits

- Nameless records are excluded, so results say nothing about them.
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
