# Week 2: Embedding Matcher Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** Approved by the project owner on 2026-12-25, with D-022 to D-025. Execution: one session, on Sonnet, one review at the end.

**Goal:** Find out whether a multilingual embedding matcher, ready-made or fine-tuned, beats fuzzy matching on `pairs_v2`, with trustworthy intervals.

**Architecture:** Matchers score batches of record pairs and never see labels. Ready-made models are compared on validation and only the winner reaches the test split; the winner is then fine-tuned with three seeds. All matchers share one resampling scheme, so differences between them are tested pair by pair.

**Tech Stack:** Week 1 stack plus PyTorch 2.16.0 (cu132 build) and sentence-transformers 6.x in an optional `ml` dependency group.

**Spec:** `CLAUDE.md` (sections 7-9) and `DECISIONS.md` (D-004, D-005, D-015, D-020 to D-025).

## In plain words

Fuzzy matching compares letters. An embedding model turns each name into numbers that capture more than spelling, so it may link names that look different, such as Russian and English versions. This week tests whether that really helps, and by how much.

## Scope

**In:** fairer confidence intervals, batch scoring, ready-made and fine-tuned embedding matchers, a cross-script test, a leakage check, the news annotation guide.

**Out:** the LLM stage, the combined cascade, same-name collisions, collecting news articles, scoring, API.

## Global Constraints

- Python 3.12; type hints everywhere; mypy strict on `src/` and, from Task 1, `eval/scripts/`.
- Build with a lightweight model (Haiku or Sonnet); the owner switches with `/model`.
- `pairs_v2` rows and split-file checksums do not change. Only new files are added beside them.
- Thresholds, model choice and training settings are decided on validation. The calibration split is not used this week.
- Matchers see names only, so this stays a comparison of method and not of information.
- Model names and revisions are pinned in config. Model weights and checkpoints stay in `data/` and are never committed.
- CI must pass without the `ml` group, a GPU, the dataset or any model download.
- 80%+ coverage. Conventional commits on `feat/week-2-embedding-matcher`, branched from `main`.
- After each task, give the owner a short explanation in plain words.

## Verified facts (checked 2026-12-25)

| Fact | Value |
|---|---|
| GPU | RTX 4050 Laptop, 6,141 MiB, driver 610.91 |
| PyTorch build for Windows, Python 3.12 | `2.16.0+cu132` at `https://download.pytorch.org/whl/cu132` |
| Unique names in `pairs_v2` | 88,451 |
| Name combinations per pair | 151 on average, 94,249 at most |
| Cross-script matches in the test partition but outside `pairs_v2` | 243 |
| Same-name non-matches in the whole test partition | 44 |
| Test pairs sharing a normalised name with train | 287 of 4,000 |
| Test pairs sharing a registration number (over 4 characters) with train | 74 of 4,000 |

The last five rows come from a one-off script. Task 1 or Task 4 must reproduce the ones that go into `docs/evaluation.md`.

## File Structure

| File | Responsibility |
|---|---|
| `src/kyc/evaluation/splits.py` | Add the two-sided cluster file and cross-script selection |
| `src/kyc/evaluation/metrics.py` | Two-way and paired bootstrap; reject non-finite scores |
| `src/kyc/evaluation/harness.py` | Batch scoring, overlap-excluded scores, paired differences, tables |
| `src/kyc/matching/{base,fuzzy}.py` | Batch interface |
| `src/kyc/matching/embedding.py` | Embedding matcher and model loading |
| `src/kyc/matching/training.py` | Training examples and fine-tuning |
| `eval/configs/embedding.yaml` | Models, revisions, training settings |
| `eval/scripts/{select_embedding,train_embedding}.py` | Command-line entry points |
| `eval/splits/pairs_v2.clusters.csv`, `cross_script_v1.csv` (each with a lock) | New frozen files |
| `eval/annotation/news_incidents.md`, `news_incidents_template.csv` | Annotation guide and sheet |

## Review Focus

1. **A pair with tens of thousands of name combinations:** scores without running out of memory (Task 2).
2. **A record with no usable name:** scores 0.0, the same as the fuzzy matcher (Task 2).
3. **No GPU, or the `ml` group is not installed:** falls back to CPU, or stops with a message naming `make setup-ml` (Task 2).
4. **A model that returns NaN:** rejected with an error, never counted as a non-match (Task 1).
5. **A results table made from a run with other settings:** refused (Task 1).

---

### Task 1: Trustworthy comparisons

Fixes the Week 1 review findings that affect this week's numbers.

**Files:** Modify `splits.py`, `metrics.py`, `harness.py`, `matching/base.py`, `matching/fuzzy.py`, all scripts, `Makefile`, their tests. Create `eval/splits/pairs_v2.clusters.csv` and its lock.

**Interfaces:** Produces:

```python
RecordPair = tuple[CompanyRecord, CompanyRecord]

class Matcher(Protocol):
    name: str
    def score_pairs(self, pairs: Sequence[RecordPair]) -> list[float]: ...

class ClusterPair(NamedTuple): left: str; right: str     # hashed cluster keys

def bootstrap_weights(clusters: Sequence[ClusterPair], seed: int, n_resamples: int) -> FloatArray
    # shape (n_resamples, n_pairs)
def bootstrap_f1(labels, scores, threshold: float, weights: FloatArray) -> Interval
def paired_f1_difference(labels, scores_a, threshold_a: float, scores_b, threshold_b: float,
                         weights: FloatArray) -> Interval     # F1(b) - F1(a)
```

`score_pairs` replaces `score` and receives no labels. Each resample draws clusters with replacement; a pair's weight is `w[left] * w[right]`, or `w[left]` when both sides are the same cluster (D-022). All matchers in a run use the same weights.

- [ ] **Step 1: Write failing tests:**
  - `test_pair_weight_is_product_of_cluster_counts` and `test_match_weight_is_single_cluster_count`
  - `test_shared_right_cluster_widens_interval`: on 200 generated pairs, linking all non-matches to one right cluster gives a wider interval than giving each its own.
  - `test_paired_difference_of_identical_scores_is_zero`: low = high = 0.0.
  - `test_non_finite_scores_raise`: NaN and infinity raise `ValueError` matching `"finite"`.
  - `test_table_refuses_run_with_other_config`
  - `test_cluster_file_covers_every_frozen_pair`, which runs in CI
- [ ] **Step 2:** Run them (expected: FAIL), implement, run again (expected: PASS). `build_dataset.py` writes the cluster file on first build and verifies it afterwards.
- [ ] **Step 3:** Extend `make lint` to `uv run mypy src eval/scripts` and fix what it reports.
- [ ] **Step 4:** Run `make reproduce`. Expected: thresholds, precision, recall, F1 and FPR for both fuzzy baselines are **unchanged** from Week 1; only intervals may move. If any score moves, stop and find out why.
- [ ] **Step 5:** Add the raw-against-transliterated difference to the table and update `docs/evaluation.md`. Commit `fix: account for both clusters in intervals and compare matchers pairwise`.

### Task 2: Embedding matcher

**Files:** Create `src/kyc/matching/embedding.py`, `tests/unit/test_embedding.py`. Modify `pyproject.toml`, `Makefile`.

**Interfaces:** Consumes `Matcher`, `RecordPair`. Produces:

```python
class Encoder(Protocol):
    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]: ...   # unit-length rows

class EmbeddingMatcher:
    def __init__(self, name: str, encoder: Encoder) -> None
    def score_pairs(self, pairs: Sequence[RecordPair]) -> list[float]

def load_encoder(model: str, revision: str | None, prefix: str, batch_size: int) -> Encoder
```

Text: NFKC and collapsed spaces only, because the models expect natural text. Usable names follow the same rule as D-021. Score: the highest cosine similarity over all name combinations, clipped to [0, 1]. Each distinct name is encoded once per call.

- [ ] **Step 1: Owner approves the download** of PyTorch and its CUDA libraries (several GB). Add group `ml` with `torch==2.16.0` from an `explicit = true` index at the URL above, and sentence-transformers. Add `make setup-ml` (`uv sync --locked --group ml`). Expected: `torch.cuda.is_available()` prints `True`, and a plain `make setup` still installs without torch.
- [ ] **Step 2: Write failing tests** with a small fake encoder (character counts, unit length):
  - `test_identical_names_score_one`, `test_best_alias_wins`, `test_nameless_record_scores_zero`, `test_score_is_symmetric`
  - `test_scores_stay_between_zero_and_one`
  - `test_each_name_is_encoded_once`
  - `test_many_aliases_are_scored`: 300 names against 300 names.
  - `test_missing_ml_group_names_the_fix`: the error contains `make setup-ml`.
- [ ] **Step 3:** Run them (expected: FAIL), implement, run again (expected: PASS). `sentence_transformers` is imported inside `load_encoder` only.
- [ ] **Step 4:** Commit `feat: add embedding matcher`.

### Task 3: Choose a ready-made model on validation

**Files:** Create `eval/configs/embedding.yaml`, `eval/scripts/select_embedding.py`, `eval/results/tables/embedding_selection.md` (generated).

| Model | Revision | Prefix | Licence |
|---|---|---|---|
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` | none | Apache-2.0 |
| `intfloat/multilingual-e5-small` | `614241f622f53c4eeff9890bdc4f31cfecc418b3` | `"query: "` | MIT |
| `sentence-transformers/LaBSE` | `836121a0533e5664b21c7aacc5d22951f2b8b25b` | none | Apache-2.0 |

- [ ] **Step 1: Owner approves the model downloads.** State the exact sizes shown on each model page when asking.
- [ ] **Step 2:** Write `test_selection_never_loads_the_test_split`: selection runs in a folder that has no `test.jsonl`. Expected: FAIL, then PASS once implemented.
- [ ] **Step 3:** Run the selection. The highest validation F1 wins; a tie at three decimals goes to the smaller model. Commit the table with all three results.
- [ ] **Step 4:** Write the winner into `embedding.yaml` and D-023, then score it on test through the normal harness as `embedding_ready`. Commit `exp: select ready-made embedding model on validation`.

Do not revisit the choice after seeing test results.

### Task 4: Harder checks

**Files:** Modify `splits.py`, `harness.py`, `build_dataset.py`, tests. Create `eval/splits/cross_script_v1.csv` and its lock.

**Interfaces:** Produces `is_cross_script(pair: LabelledPair) -> bool` and `overlaps_train(test: Sequence[LabelledPair], train: Sequence[LabelledPair]) -> list[bool]`.

- **Cross-script set:** matches in the test partition, outside `pairs_v2`, where the two sides have no script in common (one side has only Latin letters, the other has none). Report **recall only**, at each matcher's existing threshold.
- **Overlap-excluded test score:** test F1 without pairs that share a normalised name, or a registration number longer than four characters, with any train pair.

- [ ] **Step 1: Write failing tests:**
  - `test_cyrillic_against_latin_is_cross_script`, `test_a_shared_latin_alias_is_not_cross_script`
  - `test_overlap_detects_shared_name_and_registration_number`, `test_short_registration_numbers_are_ignored`
  - `test_cross_script_set_is_disjoint_from_pairs_v2`, which runs in CI
- [ ] **Step 2:** Run them (expected: FAIL), implement, run again (expected: PASS). Expected on real data: about 243 cross-script pairs. Explain any large difference before freezing.
- [ ] **Step 3:** Add both results to the table for every matcher. Commit `feat: add cross-script and leakage checks`.

### Task 5: Fine-tune with three seeds

**Files:** Create `src/kyc/matching/training.py`, `eval/scripts/train_embedding.py`, `tests/unit/test_training.py`. Modify `eval/configs/embedding.yaml`, `Makefile`, `harness.py`, `docs/evaluation.md`.

**Interfaces:** Consumes the winning model from Task 3. Produces:

```python
class TrainingExample(NamedTuple): left: str; right: str; is_match: bool

def build_examples(pairs: Sequence[LabelledPair], seed: int) -> list[TrainingExample]
def fine_tune(examples: Sequence[TrainingExample], config: TrainingConfig, seed: int, out: Path) -> Path
```

One example per train pair. A match uses one random name from each side. A non-match uses its most similar pair of names by fuzzy score, which is the hardest version. Non-matches whose chosen names are identical after normalising are skipped, because no name-only model can learn them.

Fixed settings: `OnlineContrastiveLoss`, margin 0.5, 3 epochs, batch size 64, learning rate 2e-5, maximum length 64 tokens, mixed precision, seeds 1, 2 and 3. After each epoch, score validation and keep the best. If memory runs out, halve the batch size and record it.

- [ ] **Step 1: Write failing tests:**
  - `test_one_example_per_pair`, `test_examples_repeat_with_the_same_seed`
  - `test_non_match_uses_most_similar_names`
  - `test_identical_name_non_matches_are_skipped`
- [ ] **Step 2:** Run them (expected: FAIL), implement `build_examples`, run again (expected: PASS). Then implement `fine_tune`; check it with a run on 200 train pairs before the full one. Report the time that run took and the estimate for the full run.
- [ ] **Step 3:** Train the three seeds into `data/models/`, in the background. Each seed chooses its own threshold on validation.
- [ ] **Step 4:** Report `embedding_tuned` as mean and standard deviation over the seeds, plus each seed's paired difference from `fuzzy_translit`. Commit the code before the run and the results after it.
- [ ] **Step 5:** Add `make reproduce-ml`, covering selection, training and tables; `make reproduce` stays CPU-only. Run it twice. Expected: tables agree to three decimals. If GPU rounding prevents that, document the largest difference seen; do not hide it.
- [ ] **Step 6:** Commit `exp: add embedding matcher results`.

### Task 6: News annotation guide

**Files:** Create `eval/annotation/news_incidents.md`, `eval/annotation/news_incidents_template.csv`.

The guide lets two people label the same articles the same way. It must contain:
- The incident rule from D-025, and how to record the stage (allegation, investigation, charge, penalty, resolution).
- Relevance: is this company the subject, only mentioned, or a different company with the same name?
- Source tier, from D-007.
- Whether an article is a copy, a rewrite or an independent report of an earlier one. The stress test in D-026 needs this.
- At least ten worked examples, clearly marked as invented: a rewritten story, a follow-up, two fines by different regulators for the same conduct, a satirical piece, an outdated story and a same-name company among them.
- The process: both people label the same 50 article pairs alone, compute Cohen's kappa, discuss, and revise the guide if kappa is below 0.7.
- Copyright: store the URL, title, date and labels, never the article text.

Template columns: `article_id,url,title,published_date,company,relevance,source_tier,incident_id,stage,relation,related_article_id,annotator,notes`.

- [ ] **Step 1:** Write both files.
- [ ] **Step 2:** The owner labels the ten examples without seeing the answers, then compares. Fix any rule that caused a disagreement. Commit `docs: add news incident annotation guide`.

---

## Definition of done for Week 2

- [ ] `make lint` and `make test` pass locally and in CI, without the `ml` group.
- [ ] Results table holds `fuzzy_raw`, `fuzzy_translit`, `embedding_ready` and `embedding_tuned` with two-way intervals, paired differences, overlap-excluded F1, cross-script recall and latency.
- [ ] The conclusion follows the numbers, including if embeddings do not win.
- [ ] `DECISIONS.md` and `docs/evaluation.md` are current, and one whole-branch review is done.

## Risks

| Risk | Response |
|---|---|
| Embeddings do not beat fuzzy matching overall | Report it. The cascade needs them to be good where fuzzy matching is unsure, so also list the pairs only one method gets right |
| Embeddings rate different companies with similar names too highly | Watch FPR, not only F1 |
| 243 cross-script pairs give wide intervals | Show the interval; draw no fine conclusions |
| Fine-tuned models benefit from leakage | The overlap-excluded score shows this |
| PyTorch does not see the GPU | Selection still runs on CPU; training waits until this is fixed |

## Needed from the owner

1. ~~Approval of this plan and D-022 to D-025.~~ Given on 2026-12-25.
2. A yes for the PyTorch and model downloads when Tasks 2 and 3 reach them.
3. ~~A second person to label 50 article pairs in Week 3.~~ Agreed on 2026-12-25.
4. ~~A decision on D-017.~~ Decided on 2026-12-25: free local models.

## Next plan (Week 3)

First the go or no-go check for D-026 on a small news sample. Then the matching cascade with the LLM stage and same-name collisions built from GLEIF.
