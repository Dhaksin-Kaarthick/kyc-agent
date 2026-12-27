# Results log: before and after

A record of every reported test value, for mentor discussions and the paper. Old values are never
deleted: each new experiment adds a section with **before**, **after** and **why it changed**.

Every value comes from a saved run or a committed results table. The commit in each section shows the
exact version of the code.

**Latest update:** 2026-12-27, Week 3 in progress.

## Summary

The task: decide whether two company records describe the same company.

| Stage | Method | Test F1 | Matches found (recall) | False alarms (FPR) | Different-alphabet matches found |
|---|---|---|---|---|---|
| Before (Week 1) | Name matching | 0.924 | 89.1% | 3.7% | 0.0% |
| Before (Week 1) | Name matching, letters converted | 0.928 | 90.1% | 4.1% | 25.9% |
| Middle (Week 2) | AI model (LaBSE), not trained | 0.880 | 89.0% | 13.4% | 16.9% |
| **After (Week 2)** | **AI model (LaBSE), trained on our data, mean of 3 runs** | **0.949** | **95.9%** | **6.2%** | **78.1%** |

Change from the best Week 1 method to the trained AI model:

| Measure | Before | After | Change | Better? |
|---|---|---|---|---|
| Test F1 | 0.928 | 0.949 | +0.021 | Yes |
| Matches found | 90.1% | 95.9% | +5.8 points | Yes |
| Different-alphabet matches found | 25.9% | 78.1% | +52.1 points | Yes |
| False alarms | 4.1% | 6.2% | +2.1 points | **No, worse** |
| Matches found **at the same false-alarm limit** (added in Week 3, section 3.1) | 90.1% | 86.7% | -3.4 points | **No, worse** |
| Time per pair | about 0.3 ms (CPU) | about 5 ms (GPU) | about 17 times slower | **No, worse** |

The different-alphabet test was added in Week 2 and then run on the Week 1 methods too.

## What the measures mean

| Term | Meaning |
|---|---|
| Precision | When the system says "same company", how often it is right |
| Recall | Of all true matches, how many it finds |
| F1 | One score that balances precision and recall; 1.0 is perfect |
| FPR (false alarms) | Of all different-company pairs, how many it wrongly calls the same |
| 95% CI | The range the true value plausibly lies in, given the limited number of test pairs |
| Threshold | Similarity needed to say "same"; always chosen on validation, never on test |
| Validation / test | Validation pairs are for making choices; test pairs are only for the final score |
| ± | Standard deviation over the three training runs |

---

## Week 1

### 1.1 Name matching on the first benchmark (`pairs_v1`) - retired

Commit `5560e80`. 4,000 test pairs.

| Method | Threshold | Validation F1 | Precision | Recall | Test F1 (95% CI) | FPR |
|---|---|---|---|---|---|---|
| Name matching | 0.913 | 0.907 | 0.958 | 0.846 | 0.898 (0.887-0.908) | 0.037 |
| Name matching, letters converted | 0.913 | 0.915 | 0.954 | 0.856 | 0.902 (0.890-0.912) | 0.041 |

### 1.2 Pairs without a name removed (`pairs_v2`) - current benchmark

Commit `3e08127`. **Why:** 524 of the 20,000 pairs had a record with no name, and 523 of those were
matches, so an empty name almost gave away the answer (D-021).

| Method | Test F1 before (`pairs_v1`) | Test F1 after (`pairs_v2`) | Recall before | Recall after |
|---|---|---|---|---|
| Name matching | 0.898 | 0.924 | 0.846 | 0.891 |
| Name matching, letters converted | 0.902 | 0.928 | 0.856 | 0.901 |

**This is not an improvement in the method.** Scores rose because pairs that could not be answered
were removed. Never present it as progress, and never compare v1 scores with v2 scores.

---

## Week 2

### 2.1 Fairer error ranges

Commit `0976956`. **Why:** each non-matching pair involves two companies, but Week 1 counted only one
(D-022). The scores did not change, only the ranges.

| Method | Test F1 | 95% CI before | 95% CI after |
|---|---|---|---|
| Name matching | 0.924 | 0.915-0.932 | 0.914-0.934 |
| Name matching, letters converted | 0.928 | 0.919-0.936 | 0.917-0.938 |

Converting letters changes F1 by +0.0036 (95% CI -0.0007 to +0.0076). The range includes zero, so
**this gain could be chance**.

### 2.2 Harder checks

Commit `5f90e49`. 243 matches written in different alphabets, and the test score without the 317 test
pairs that share a name or registration number with the training data.

| Method | Different-alphabet recall (95% CI) | Test F1, all pairs | Test F1, without shared pairs |
|---|---|---|---|
| Name matching | 0.000 (see note) | 0.924 | 0.925 |
| Name matching, letters converted | 0.259 (0.207-0.318) | 0.928 | 0.928 |

Note: 0 of 243 were found. The true rate need not be exactly zero; it could be about 1%.

### 2.3 Choosing an AI model (validation only)

Commit `eee4a85`. Three ready-made models, not trained on our data.

| Model | Threshold | Precision | Recall | Validation F1 | FPR |
|---|---|---|---|---|---|
| MiniLM | 0.923 | 0.773 | 0.735 | 0.754 | 0.215 |
| E5-small | 0.936 | 0.830 | 0.927 | 0.876 | 0.189 |
| **LaBSE (chosen)** | 0.794 | 0.865 | 0.897 | **0.881** | 0.140 |
| For comparison: name matching, letters converted | 0.913 | - | - | 0.937 | - |

### 2.4 Training LaBSE: validation F1 after each round

9,953 training pairs, three rounds, three runs with different random seeds. The best round of each run
is kept (bold). Before training, LaBSE scored 0.881.

| Run | First training: round 1 / 2 / 3 | Repeat training: round 1 / 2 / 3 |
|---|---|---|
| Seed 1 | 0.9510 / 0.9516 / **0.9523** | 0.9510 / 0.9512 / **0.9527** |
| Seed 2 | 0.9501 / **0.9523** / 0.9513 | 0.9498 / **0.9522** / 0.9519 |
| Seed 3 | **0.9566** / 0.9557 / 0.9542 | **0.9566** / 0.9560 / 0.9541 |

### 2.5 Final test: before and after training

Commit `05141ec` (run from commit `1008d8f`). These are the values to quote.

| Method | Threshold | Precision | Recall | Test F1 (95% CI) | FPR | Different-alphabet recall (95% CI) |
|---|---|---|---|---|---|---|
| Name matching, letters converted | 0.913 | 0.956 | 0.901 | 0.928 (0.917-0.938) | 0.041 | 0.259 (0.207-0.318) |
| LaBSE before training | 0.794 | 0.870 | 0.890 | 0.880 (0.864-0.895) | 0.134 | 0.169 (0.119-0.215) |
| LaBSE after training, seed 1 | 0.899 | 0.943 | 0.950 | 0.946 (0.936-0.957) | 0.057 | 0.745 (0.689-0.794) |
| LaBSE after training, seed 2 | 0.893 | 0.932 | 0.958 | 0.945 (0.933-0.955) | 0.070 | 0.765 (0.710-0.814) |
| LaBSE after training, seed 3 | 0.875 | 0.941 | 0.969 | 0.955 (0.945-0.965) | 0.060 | 0.831 (0.782-0.876) |
| **LaBSE after training, mean ± SD** | | | **0.959 ± 0.010** | **0.949 ± 0.005** | **0.062 ± 0.007** | **0.781 ± 0.045** |

Difference from name matching with letters converted:

| Method | F1 difference (95% CI) | Only the AI model is right | Only name matching is right |
|---|---|---|---|
| LaBSE before training | -0.0480 (-0.0643 to -0.0333) | 108 pairs | 314 pairs |
| After training, seed 1 | +0.0185 (+0.0073 to +0.0309) | 197 pairs | 132 pairs |
| After training, seed 2 | +0.0166 (+0.0038 to +0.0300) | 200 pairs | 145 pairs |
| After training, seed 3 | +0.0267 (+0.0159 to +0.0388) | 204 pairs | 108 pairs |

No range includes zero, so these differences are unlikely to be chance. Without the 317 shared pairs,
the trained model scores 0.952 ± 0.005, against 0.928 for name matching.

### 2.6 Repeating the whole experiment

First run: commit `71249e7`. Repeat: commit `05141ec`. Same settings and same test pairs. **Why:** to
check that the result holds, and to record exactly which model made each number.

| Measure (mean of 3 runs) | First run | Repeat |
|---|---|---|
| Test F1 | 0.949 ± 0.005 | 0.949 ± 0.005 |
| Recall | 0.960 ± 0.009 | 0.959 ± 0.010 |
| FPR | 0.063 ± 0.008 | 0.062 ± 0.007 |
| F1 without shared pairs | 0.953 ± 0.005 | 0.952 ± 0.005 |
| Different-alphabet recall | 0.789 ± 0.038 | 0.781 ± 0.045 |

| Test F1 | First run | Repeat |
|---|---|---|
| Seed 1 | 0.9472 | 0.9464 |
| Seed 2 | 0.9454 | 0.9445 |
| Seed 3 | 0.9547 | 0.9547 |

Small changes are normal when training on a graphics card.

---

## Week 3

### 3.1 The same matchers at the same false-alarm limit

Commit `d267c25`. Same models and same test pairs as section 2.5; no F1 value changed.
**Why:** in Week 2 the trained AI model found more matches but also raised more false alarms, so the
comparison was not equal. Here every threshold is set on validation to allow at most the false-alarm
rate that name matching has there (3.5%).

| Method | Recall before (own best threshold) | Recall after (same limit) | FPR before | FPR after | Recall minus name matching (95% CI) |
|---|---|---|---|---|---|
| Name matching, letters converted | 0.901 | 0.901 | 0.041 | 0.041 | |
| LaBSE before training | 0.890 | 0.735 | 0.134 | 0.036 | -0.167 (-0.185 to -0.149) |
| LaBSE after training, seed 1 | 0.950 | 0.861 | 0.057 | 0.033 | -0.041 (-0.057 to -0.023) |
| LaBSE after training, seed 2 | 0.958 | 0.844 | 0.070 | 0.030 | -0.057 (-0.074 to -0.039) |
| LaBSE after training, seed 3 | 0.969 | 0.897 | 0.060 | 0.038 | -0.004 (-0.019 to +0.013) |

**What it means:** when both must be equally careful, the AI model is worse in two runs and about equal
in one. Last week's gain came from accepting more false alarms. The AI model still finds many
different-alphabet matches at its own threshold, and the two methods make different mistakes, so
combining them (Week 4) is still worth testing.

---

## Limits to mention when presenting

- Half of the test pairs are matches. In real screening matches are rare, so precision would be lower.
- The main tables let each method use its own best threshold. At the same false-alarm limit the trained
  AI model is not better than name matching (section 3.1).
- Part of LaBSE (its word table) was not trained, because the model does not fit fully in 6 GB of
  graphics memory.
- Only LaBSE was trained, so we cannot say it is the best model after training.
- Combining name matching with the AI model has not been tested yet.

Full method: [evaluation.md](evaluation.md). Reasons for each choice: [DECISIONS.md](../DECISIONS.md).
