# Strengthen Weeks 1 to 3

**Status:** Approved by the project owner on 2026-12-29, with D-031 and D-032. Week 4 is not planned here.

**Goal:** Close the gaps that a reviewer would find in Weeks 1 to 3, and settle which result the paper rests on.

## What the audit found

Matching figures are from validation data only, from one-off scripts. They guide the plan and are not results: Tasks 1 and 2 must reproduce them before anyone quotes them.

| # | Gap | Evidence |
|---|---|---|
| 1 | The Week 1 name-matching baseline is too weak | Ignoring words such as "Ltd" and "LLC" lifts F1 from 0.937 to 0.951. The trained AI model scores 0.952 to 0.957 |
| 2 | Simple signals were never combined | Three name scores plus registration number and country, with no AI: 0.973. Adding the AI model: 0.977 |
| 3 | False alarms across alphabets were never measured | Validation and test hold 51 cross-alphabet pairs, all matches. The full dataset has only 11 such non-matches in 175,311 company pairs |
| 4 | The test set has been looked at several times | It was used in Weeks 1, 2 and 3. 62 of its 4,000 rows repeat another row |
| 5 | No comparison with the tool OpenSanctions itself uses | The dataset's own paper uses `nomenklatura` as its baseline |
| 6 | The dataset paper was revised after we read it | D-005 quotes 91.33% and 98.95% F1. The current abstract gives 85.8% and 98.1% on a new test split |
| 7 | Measures required by `CLAUDE.md` section 9 are missing for matching | Calibration (ECE), low false-alarm rates, expected precision when matches are rare, error analysis |
| 8 | The Week 3 check mixes in article order | See `docs/RESULTS_LOG.md`, section 3.2 |
| 9 | A hidden instruction in an article was never tried on a real model | Only the code around the model is tested |
| 10 | `docs/adr/`, `docs/architecture.md` and `docs/paper/` do not exist | Required by `CLAUDE.md` sections 2 and 5 |

## Which result should the paper rest on?

| | A. Stable risk scores from news | B. Low-cost company matching for sanctions checks |
|---|---|---|
| Earlier work | Crowded in 2026: order effects [1, 2], copies counted as evidence [3, 4], and separating reading from combining, which is close to our planned fix [5] | The dataset's authors say progress is still needed on "deployable-cost and cross-script matching" [6] |
| Data | About 16 usable news pairs; labels must be made by hand | 175,311 company pairs already labelled by experts |
| Our evidence | One flawed check, no-go | A clear pattern on validation, still to be confirmed |
| Main risk | A reviewer says it is already known | A reviewer says it is a careful comparison, not a new method |

**Recommendation: B for the paper (D-031).** Working question: *how much of the accuracy of large AI models can simple, cheap signals reach in company sanctions matching, and where do they fail?* The answer may be that most of the gain needs no AI, which would be a useful finding.

**A stays in the system.** Incident grouping, reliability weights, grounding and abstention are still built as planned. If B does not hold up on the fresh test, A is the fallback.

This was a search of about ten queries, not a systematic review. Task 7 does more before anything is claimed as new.

## Rules fixed now

- `pairs_v2`, its test split and all published results stay as they are.
- A fresh test set, `final_v1`, is frozen in Task 1 and opened **once**, after every method and setting is committed.
- Everything is chosen on train, validation and calibration data.
- Main measures: F1, and recall at false-alarm rates of 1%, 2% and 3.5%, with paired intervals.
- A gain from AI counts only if its paired interval against the best method without AI excludes zero.
- Nothing is downloaded to C:. Free tools and local models only.

## Tasks

1. **Fresh test set.** Freeze `final_v1`: 3,380 unused pairs from the test partition, half matches (all 1,690 unused non-matches, and as many matches picked by hash), with repeated rows removed. Update D-005 to the revised paper.
2. **Stronger name matching.** Add legal-word removal, from a versioned word list, and two more fuzzy scores. Choose on validation. Rerun the fine-tuned AI model on cleaned names too, so the comparison stays fair.
3. **Combined matcher without AI, then with it.** A small logistic model on name scores, registration number and country, fitted on train and calibrated on the calibration split. Report an ablation for each signal.
4. **The OpenSanctions tool as a baseline.** Run `nomenklatura` 4.18.2 (MIT licence) in its own environment on D:, because it needs another version of scikit-learn. If it cannot run on the same fields, say so and leave it out.
5. **Cross-alphabet false alarms.** Build non-matching pairs from different companies written in different alphabets, chosen to look alike after conversion. Label them clearly as constructed.
6. **Missing measures.** Calibration, expected precision at 10%, 1% and 0.1% matches, time per pair, and an error analysis of 100 mistakes sorted by cause.
7. **Research notes.** `docs/paper/related_work.md` with search terms, dates and what each paper does and does not cover. ADRs for the main decisions, and `docs/architecture.md`.
8. **Repair the Week 3 check.** Shuffle after copy removal, require exact copies to give zero change, use 10 orders, and rerun on the same cases. Report it as a corrected measurement, not a new verdict. Try 10 hidden instructions on both real models.
9. **Write up the results,** and get one independent review. *Changed on 2026-12-29 by the owner's decision:* `final_v1` is not opened in this plan. It waits until the language-model stage is built, because it can be used only once. Results stay preliminary until then.

Tests come first in every task, and `docs/RESULTS_LOG.md` gets a before/after section for each result.

## Not included

The language-model stage of the cascade, same-name cases from GLEIF, news labelling, scoring, API and Docker. They stay in later weeks.

## Risks

| Risk | What we do |
|---|---|
| The validation gains do not hold on `final_v1` | Report that; it is opened once |
| Registration numbers make the task too easy | Report results with and without them, and for pairs that lack them |
| Constructed cross-alphabet pairs are unrealistic | Keep them in a separate table, never mixed with expert labels |
| Someone publishes the same comparison first | Task 7 checks now, and again before submission |

## Sources (abstracts read on 2026-12-28; read each paper in full before citing)

1. Does Every Instance Count Equally?: https://arxiv.org/abs/2610.29057
2. Equal Ranking Quality, Different Decisions: https://arxiv.org/abs/2608.26762
3. LLM Aggregators Count Copies Where They Should Count Sources: https://arxiv.org/abs/2612.15557
4. Copies or Sources?: https://arxiv.org/abs/2610.06192
5. Split the Labor: https://arxiv.org/abs/2608.14509
6. OpenSanctions Pairs, revised December 2026: https://arxiv.org/abs/2603.11051
