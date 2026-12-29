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
over the clusters of both sides (1,000 resamples).

Results: see [matching_baselines.md](../eval/results/tables/matching_baselines.md).

Transliteration made little difference on the main test split: +0.0036 F1, with a paired 95% interval
of -0.0007 to +0.0076 that includes zero. It does matter for names in different scripts, below.

For reference, at 50% matches a matcher that always answers "match" would score F1 0.667.

## Extra checks

- **Cross-script set:** 243 human-labelled matches from the test partition that `pairs_v2` does not
  use, where one side is written only in Latin letters and the other has none (D-024). It holds
  matches only, so it gives recall and says nothing about false positives.
- **Overlap with train:** 317 of the 4,000 test pairs share a normalised name or a registration
  number (five or more characters) with a train pair. Test F1 is also reported without them.

## Embedding matcher

Method (D-023): encode every name with a multilingual model and keep the highest cosine similarity
over all name combinations. Three ready-made models were compared on validation only
([embedding_selection.md](../eval/results/tables/embedding_selection.md)). LaBSE won and was
fine-tuned on the train split with three seeds, keeping each seed's best epoch on validation.

Results: see [matching_embeddings.md](../eval/results/tables/matching_embeddings.md).

| Matcher | Test F1 | Test recall | Test FPR | Cross-script recall |
|---|---|---|---|---|
| fuzzy_translit | 0.928 | 0.901 | 0.041 | 0.259 |
| LaBSE, ready-made | 0.880 | 0.890 | 0.134 | 0.169 |
| LaBSE, fine-tuned (mean ± SD, 3 seeds) | 0.949 ± 0.005 | 0.959 ± 0.010 | 0.062 ± 0.007 | 0.781 ± 0.045 |

- **Ready-made embeddings lose to fuzzy matching**, by 0.048 F1 (paired 95% interval 0.033 to 0.064).
- **Fine-tuned embeddings beat it** by 0.017 to 0.027 F1. The paired interval excludes zero for every
  seed. Leaving out test pairs that overlap with train does not remove the gain.
- **The gain is in recall. False positives go up**, from 4.1% to 6.2% on average.
  Each matcher uses its own F1-best threshold, so this alone does not show which is better.
- **Near a 4% false-positive rate there is no demonstrated gain.** With each threshold set on validation
  to allow no more false positives than `fuzzy_translit` does there (3.5%), fine-tuned recall on test is
  0.861, 0.844 and 0.897 for the three seeds, against 0.901. The achieved test rates differ, though
  (0.030 to 0.038 against 0.041), and those paired intervals treat the thresholds as fixed. Read at
  equal test rates, the curves cross near 4%: fuzzy matching has higher recall below, the fine-tuned
  model above ([matching_recall_by_fpr.md](../eval/results/tables/matching_recall_by_fpr.md)). With the
  threshold refitted in every resample, intervals include zero for all seeds from 2% to 5%, and exclude
  it for two of three seeds at 6%. The F1 gain must be reported together with this.
- **The two make different mistakes.** Depending on the seed, 108 to 145 test pairs are right only with
  fuzzy matching and 197 to 204 only with the fine-tuned model. This is the case for combining them
  (D-004); see the next section.
- Fine-tuned scoring took about 5 ms per pair on the laptop GPU, against about 0.3 ms for fuzzy on the
  CPU.

Reproduce with `make setup-ml`, then `make reproduce-ml` (needs an NVIDIA GPU with 6 GB).

**How closely it repeats:** GPU training is not bit-identical. All three seeds were trained twice on
the same laptop, and the figures above come from the second run. For any one seed, the largest change
between the runs was 0.001 in test F1, 0.003 in recall, 0.002 in false-positive rate and 0.012 in
cross-script recall (3 of 243 pairs). The mean test F1 stayed at 0.949. Both runs used the same test
split, and no setting was changed between them. The first run's table is in commit `71249e7`.

## Stronger matchers (preliminary, validation only)

The test split of `pairs_v2` was used in Weeks 1 to 3, so new methods are not scored on it. They are
compared on validation, where thresholds and methods were also chosen, so the values are somewhat too
good. The fresh set `final_v1` (3,344 pairs, `eval/splits/final_v1.csv`) will be opened once, after the
language-model stage exists; `compare_matchers.py` refuses to open it before then (D-032).

- **Cleaned names** (D-033): "Ltd", "GmbH", "ООО" and similar words are dropped before matching. The
  embedding model was trained again on cleaned names, with the same training settings and three seeds
  (twice: the list of legal forms was extended on 2026-12-29, before and after in
  [matching_cleaning.md](../eval/results/tables/matching_cleaning.md)). For
  it, cleaning also means lower case, no punctuation and joined initials, so its before/after change has
  several causes.
- **Combined matcher** (D-034): a logistic model over four name scores, registration number and country,
  fitted on the calibration split. `rules_*` use no AI; `ai_*` add the embedding score.
- **Rule fixed beforehand:** a gain from AI counts only if its paired interval against the best method
  without AI (`rules_all`) excludes zero.

Results: [matching_v3_validation.md](../eval/results/tables/matching_v3_validation.md), with calibration
error (ECE), recall at fixed false-positive rates, expected precision when matches are rare, and results
for pairs without a registration number. Mistakes by cause:
[matching_errors_validation.md](../eval/results/tables/matching_errors_validation.md).

The F1 gain from AI is +0.0018 to +0.0024 and no interval excludes zero. Recall at a 3.5% false-positive
rate is 0.5 points higher (about 8 of 1,500 matches); those intervals just exclude zero for two seeds and
start at zero for one. It is the only one of four measures that does, with no correction for testing four,
and the seeds share the same pairs. We treat it as weak evidence until the fresh test.

**Names in different scripts:** every method is scored on the 243 expert-labelled matches. False alarms are
measured on 462 constructed non-matches (D-035), because the dataset has only 11 labelled ones; there, only
methods that see names alone are compared. The constructed pairs are less alike than ordinary non-matches,
so false-alarm rates are probably too low. AI adds 4 to 5 points of recall to the rules, and all three
intervals exclude zero, but its false-positive rate on ordinary pairs is also slightly higher; at an equal
2% there it adds 2 to 3 points. It ranks these pairs better than name scores do:
[matching_cross_script.md](../eval/results/tables/matching_cross_script.md).

**What the fresh test set shares with earlier data:**
[final_v1_composition.md](../eval/results/tables/final_v1_composition.md). Its pairs are new, but 72% involve
a company from the old test split. Results without pairs that share a name or number with train will be
reported beside the full result.

Reproduce with `make strengthen` (NVIDIA GPU with 6 GB).

## Go/no-go check on news volume

Method (D-030): 40 invented companies, each with one real adverse article and two harmless ones whose
company names were replaced. 10 development cases set the scorer, prompt and copy threshold; 30 check
cases were scored once with everything fixed. Each file is read in three orders. The interval is a
bootstrap over cases (2,000 resamples). The verdict rule and its control are in tested code
(`src/kyc/evaluation/go_no_go.py`).

Verdict: **no-go** by the fixed rule, but the check cannot rule the effects out: exact copies, which
should change nothing, moved the deciding score by -5.6 points because files are shuffled before copy
removal. Results: [go_no_go.md](../eval/results/tables/go_no_go.md); second model:
[go_no_go_granite.md](../eval/results/tables/go_no_go_granite.md); discussion and weaknesses:
[RESULTS_LOG.md](RESULTS_LOG.md), section 3.2. The measurement was repeated on the same cases with copies
removed before shuffling and 10 orders ([news_corrected.md](../eval/results/tables/news_corrected.md)). It
corrects the numbers and does not replace the verdict. Hidden instructions were tried on both models in
[injection_check.md](../eval/results/tables/injection_check.md).

Scores are nearly always 0, 25, 50, 75 or 100, because the prompt gives a five-step scale. The
background articles come from a shared pool of 42, so cases are not fully independent and the intervals
may be slightly too narrow.

Reproduce with `make go-no-go` (Windows, NVIDIA GPU with 6 GB, about 5.7 GB of downloads). The Webz.io
terms of use apply to the news files. The rewrites are pinned by checksum, and a model can word them
differently on other hardware; the script then stops instead of using different text.

## Limits

- LaBSE's token embeddings stay frozen during fine-tuning, because full training does not fit in 6 GB.
  A larger GPU might give a different result.
- Only LaBSE was fine-tuned, so nothing here says it is the best model *after* fine-tuning.

- Nameless records are excluded, so results say nothing about them.
- The flat file has no official cluster labels, so ours are rebuilt from ids and referents. Ids in
  OpenSanctions data are not guaranteed stable, and some leakage between splits remains; see the
  overlap check above.
- Intervals resample the clusters on both sides of each pair (D-022). They cover the choice of test
  pairs, not the choice of threshold or training seed; the spread over seeds is reported separately.
- These are analyst judgements on pairs that were already candidates, so results do not describe
  screening against a full sanctions list.
- Precision is measured at 50% matches. Real screening has far fewer matches, so precision in use
  would be lower. Recall and false-positive rate do not depend on the mix.
- The fuzzy baselines are deterministic, so standard deviation over seeds does not apply
  to them.
- Latency is recorded in each run file but varies with machine load; it is not in the tables.
