# Week 1: Matching Benchmark Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** Approved by the project owner on 2026-12-25. Execution: in one session with superpowers:executing-plans, on Sonnet, with one review at the end.

**Goal:** A frozen, leakage-safe company-matching benchmark and an evaluation harness that scores two fuzzy baselines and reproduces its results table with one command.

**Architecture:** A pinned OpenSanctions file is filtered to company pairs, clustered, split and sampled into local JSONL. A committed manifest of hashed pair ids freezes the splits. Matchers share one interface; the harness picks a threshold on validation, then scores the test split and writes a run folder.

**Tech Stack:** Python 3.12, uv, Pydantic v2, rapidfuzz, anyascii, orjson, numpy, PyYAML, httpx, pytest, pytest-cov, ruff, mypy, GNU make, GitHub Actions.

**Spec:** `CLAUDE.md` (sections 5-9, 13) and `DECISIONS.md` (D-002, D-004, D-005, D-015, D-016, D-019, D-020).

## Scope

**In:** repository setup, pair contracts, dataset build, frozen splits, metrics, fuzzy baselines, harness, CI.

**Out, for later weeks:** embedding and LLM matchers, news and incident data, scoring, API, database, agents.

**Departure from `CLAUDE.md` section 6:** `docker compose up` is not delivered this week. There is no service to run yet, and Docker is not installed. WSL, which Docker Desktop normally uses, also returned `Class not registered` on this machine and will need repair first.

## Global Constraints

- Python 3.12. Type hints everywhere; mypy strict on `src/`.
- Build with a lightweight model (Haiku or Sonnet). The owner switches with `/model` before Task 1.
- Thresholds, sizes, seeds and paths live in config files, not code.
- Dataset files are CC BY-NC and never committed. Only hashed ids and labels-free manifests go into git.
- Never tune on the test split.
- `id`, `referents` and `datasets` never reach a matcher.
- 80%+ coverage on `src/kyc/matching` and `src/kyc/evaluation`.
- Work on branch `feat/week-1-benchmark`; conventional commits.
- Each task ends with `make lint` and `make test` passing, and `DECISIONS.md` updated if a choice changed.

## Verified facts about the data

Measured on 2026-12-25 from `pairs-20251209.json.gz`. Task 2 must reproduce these counts.

| Fact | Value |
|---|---|
| URL | `https://data.opensanctions.org/contrib/training/pairs-20251209.json.gz` |
| Size | 409,088,814 bytes compressed, about 2.15 GB raw |
| SHA-256 | `4044cf5f6edb0d2cdccf11326063f905408224c3b2fe261baa0d779d80a0edd1` |
| Rows | 755,539 (581,149 positive, 174,390 negative) |
| Company pairs (both sides `Company`, `Organization` or `LegalEntity`) | 175,311 (90,142 positive, 85,169 negative) |
| Company pairs whose sides share an id or referent | 17,041 positive (19%), 9 negative |
| Row order | Not random: the first 20,000 rows are 96% positive |

The last two rows matter. `referents` gives away the label, and reading the first N rows would give a badly skewed sample.

## File Structure

| File | Responsibility |
|---|---|
| `pyproject.toml`, `uv.lock`, `Makefile`, `.gitignore`, `.env.example` | Tooling |
| `.github/workflows/ci.yml` | Lint, tests, frozen-split check |
| `src/kyc/common/models.py` | `CompanyRecord`, `LabelledPair`, `Split` |
| `src/kyc/ingestion/opensanctions_pairs.py` | Download, verify, parse, filter |
| `src/kyc/evaluation/splits.py` | Clustering, split assignment, sampling, manifest |
| `src/kyc/evaluation/metrics.py` | Metrics, threshold choice, bootstrap |
| `src/kyc/evaluation/harness.py` | Runs matchers, writes results |
| `src/kyc/matching/{base,normalise,fuzzy}.py` | Matcher interface and baselines |
| `eval/configs/{dataset,matching_baselines}.yaml` | All tunable values |
| `eval/scripts/{build_dataset,run_matching,make_tables}.py` | Thin command-line entry points |
| `eval/splits/pairs_v1.csv`, `pairs_v1.lock.json` | Frozen split and its checksum |
| `docs/evaluation.md` | Method, limits, how to reproduce |

`src/kyc/evaluation` is an addition to the layout in `CLAUDE.md` section 5: the harness needs typed, tested code, while `eval/` holds configs, scripts and outputs.

## Review Focus

1. **A record with no name:** the matcher returns score 0.0 and does not crash (Task 5).
2. **Names in different scripts** (`СМП БАНК` / `SMP BANK`): the transliterating baseline scores them high; the raw one does not (Task 5).
3. **An interrupted or altered download:** the checksum fails with a clear message and no partial file is used (Task 2).
4. **A split with only one class, or no predicted positives:** metrics return `None` or 0.0 as defined, never NaN (Task 4).
5. **Someone edits the frozen split:** CI fails (Task 3).

---

### Task 1: Repository and tooling

**Files:** Create `pyproject.toml`, `Makefile`, `.gitignore`, `.env.example`, `src/kyc/__init__.py`, `tests/unit/test_package.py`, `.github/workflows/ci.yml`.

**Interfaces:** Produces the importable package `kyc` and targets `make setup`, `lint`, `test`, `eval`, `reproduce`.

- [ ] **Step 1: Owner installs the tools.** These change the machine, so the owner runs or approves them:
  `winget install --id astral-sh.uv -e` and `winget install --id ezwinports.make -e`.
  In a new terminal, `uv --version` and `make --version` must both print a version.
- [ ] **Step 2:** Run `git init -b main`, commit the existing documents as `docs: add project guide, decisions and week 1 plan`, then `git switch -c feat/week-1-benchmark`.
- [ ] **Step 3:** Run `uv init --package --name kyc --python 3.12`, then add the runtime and dev packages from the Tech Stack line with `uv add` and `uv add --dev`. Set `requires-python = "==3.12.*"`, ruff line length 100, mypy `strict = true` for `src/`, and register the pytest marker `data` (needs the downloaded file).
- [ ] **Step 4:** Write `test_package_imports`, asserting `importlib.metadata.version("kyc") == "0.1.0"`.
- [ ] **Step 5:** Write the Makefile. Recipes call only `uv run ...` so they work in both PowerShell and Linux.

| Target | Command |
|---|---|
| `setup` | `uv sync --locked` |
| `lint` | `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src` |
| `test` | `uv run pytest -m "not data" --cov=kyc` |
| `eval` | `uv run python eval/scripts/run_matching.py` |
| `reproduce` | `build_dataset.py`, then `run_matching.py`, then `make_tables.py` |

- [ ] **Step 6:** `.gitignore` covers `data/`, `.env`, `.venv/`, caches and `eval/results/runs/`.
- [ ] **Step 7:** CI on push and pull request: Ubuntu, `astral-sh/setup-uv`, then `make setup`, `make lint`, `make test`.
- [ ] **Step 8:** Run `make setup`, `make lint`, `make test`. Expected: all exit 0, 1 test passed. Commit `feat: add project tooling and CI`.

CI only runs once the owner creates a GitHub repository. Creating it and pushing need a separate go-ahead.

### Task 2: Contracts and dataset ingestion

**Files:** Create `src/kyc/common/models.py`, `src/kyc/ingestion/opensanctions_pairs.py`, `eval/configs/dataset.yaml`, `tests/unit/test_models.py`, `tests/unit/test_opensanctions_pairs.py`, `tests/integration/test_real_snapshot.py`.

**Interfaces:** Produces:

```python
class CompanyRecord(BaseModel):   # frozen, extra="forbid"
    names: tuple[str, ...]        # name + alias + previousName, de-duplicated, order kept
    countries: tuple[str, ...]    # country + jurisdiction
    registration_numbers: tuple[str, ...]  # registrationNumber + innCode + taxNumber

class LabelledPair(BaseModel):    # frozen, extra="forbid"
    pair_id: str                  # sha256 hex of the raw JSON line, without its newline
    left: CompanyRecord
    right: CompanyRecord
    is_match: bool

class RawPair(NamedTuple):
    pair: LabelledPair
    left_ids: frozenset[str]      # id + referents; for clustering only
    right_ids: frozenset[str]

def download_snapshot(url: str, sha256: str, dest: Path) -> Path
def iter_company_pairs(path: Path) -> Iterator[RawPair]
```

- [ ] **Step 1: Write failing tests** with small hand-made JSON lines (no real rows, because of the licence):
  - `test_record_has_no_identifier_fields`: `set(CompanyRecord.model_fields) == {"names", "countries", "registration_numbers"}`
  - `test_person_pairs_are_skipped`: one `Person` row and one `Company` row yield one pair.
  - `test_mixed_company_schemas_are_kept`: `Organization` against `LegalEntity` yields one pair.
  - `test_aliases_and_previous_names_are_collected`
  - `test_missing_properties_give_empty_tuples`
  - `test_unknown_judgement_raises`: `"judgement": "unsure"` raises `ValueError`.
  - `test_bad_checksum_leaves_no_file`: raises `ValueError` matching `"checksum"`, and neither `dest` nor `dest.part` exists.
  - `test_valid_existing_file_is_not_downloaded_again`
- [ ] **Step 2:** Run `uv run pytest tests/unit -v`. Expected: the new tests fail on import.
- [ ] **Step 3:** Implement. Download with httpx streaming to `dest.part`, verify the checksum, then rename. Read gzip line by line; never load the whole file.
- [ ] **Step 4:** Run the unit tests again. Expected: PASS.
- [ ] **Step 5:** Add `test_snapshot_counts`, marked `data`, asserting 175,311 company pairs, 90,142 positive and 85,169 negative. Run `uv run pytest -m data -v`. Expected: PASS. If the counts differ, stop and find out why; do not edit the expected numbers.
- [ ] **Step 6:** Commit `feat: add pair contracts and OpenSanctions pairs ingestion`.

The download is 409 MB from OpenSanctions into `data/raw/`; get the owner's yes before starting it.

### Task 3: Leakage-safe frozen splits

**Files:** Create `src/kyc/evaluation/splits.py`, `eval/scripts/build_dataset.py`, `eval/splits/pairs_v1.csv`, `eval/splits/pairs_v1.lock.json`, `tests/unit/test_splits.py`, `tests/unit/test_frozen_split.py`. Modify `src/kyc/common/models.py`, `eval/configs/dataset.yaml`.

**Interfaces:** Consumes `RawPair`, `iter_company_pairs`. Produces:

```python
class Split(StrEnum): TRAIN = "train"; VALIDATION = "validation"; CALIBRATION = "calibration"; TEST = "test"

class SplitRow(NamedTuple):
    pair_id: str
    split: Split
    cluster: str    # sha256 of the left side's cluster label

def build_clusters(pairs: Iterable[RawPair]) -> dict[str, str]   # entity id -> cluster label
def assign_split(cluster: str, seed: int, fractions: Mapping[Split, float]) -> Split
def select_rows(pairs: Iterable[RawPair], clusters: Mapping[str, str], seed: int,
                fractions: Mapping[Split, float], caps: Mapping[Split, int]) -> list[SplitRow]
def write_manifest(rows: Sequence[SplitRow], csv_path: Path, lock_path: Path) -> None
def verify_manifest(csv_path: Path, lock_path: Path) -> None     # raises ValueError
```

**Rules**
- Clusters: union-find joining all ids on each side, plus left with right on positive rows only. The label is the smallest id in the cluster.
- Assignment: the first 8 bytes of `sha256(f"{seed}:{cluster}")` mapped to [0, 1), compared with cumulative fractions.
- A pair whose sides fall in different splits is dropped.
- Identical raw lines share a `pair_id`; keep one.
- Sampling: within each split and label, keep the pairs with the smallest `sha256(f"{seed}:{pair_id}")`, half the cap for matches and half for non-matches (changed 2026-12-25, see D-020).
- Config: seed `20261225`; fractions 0.50 / 0.15 / 0.15 / 0.20; caps 10,000 / 3,000 / 3,000 / 4,000.

- [ ] **Step 1: Write failing tests:**
  - `test_positive_pairs_share_a_cluster`: a-b and b-c positive gives a, b and c one label.
  - `test_negative_pairs_do_not_merge_clusters`
  - `test_shared_referent_merges_clusters`
  - `test_no_cluster_appears_in_two_splits`, checking **both** sides of each kept pair on 500 generated pairs
  - `test_selection_ignores_input_order`: shuffled input gives identical rows.
  - `test_caps_are_respected`
  - `test_duplicate_pairs_are_kept_once`
  - `test_edited_manifest_is_rejected`: changing one character raises `ValueError` matching `"frozen"`.
- [ ] **Step 2:** Run them. Expected: FAIL on import.
- [ ] **Step 3:** Implement until they pass.
- [ ] **Step 4:** Write `build_dataset.py`. It downloads, builds, and writes `data/processed/pairs_v1/<split>.jsonl`, one `LabelledPair` per line. If a manifest exists, it must regenerate identical rows or exit with an error; there is no overwrite flag. It prints rows, share of matches and dropped cross-split pairs per split.
- [ ] **Step 5:** Run it twice. Expected: the second run reports `manifest verified`. If any split misses its cap or is outside 20-80% matches, stop and bring the numbers to the owner before freezing.
- [ ] **Step 6:** Add `test_committed_manifest_matches_lock`, which runs in CI without the dataset.
- [ ] **Step 7:** Record the printed table in `docs/evaluation.md`. Commit `feat: freeze matching benchmark splits v1`.

After this commit, a changed benchmark means a new `pairs_v2`, never an edit to v1.

### Task 4: Metrics

**Files:** Create `src/kyc/evaluation/metrics.py`, `tests/unit/test_metrics.py`.

**Interfaces:** Produces:

```python
class MatchMetrics(BaseModel):
    precision: float; recall: float; f1: float
    false_positive_rate: float | None      # None when there are no negatives
    tp: int; fp: int; tn: int; fn: int

class Interval(BaseModel): low: float; high: float

def compute_metrics(labels: BoolArray, scores: FloatArray, threshold: float) -> MatchMetrics
def best_f1_threshold(labels: BoolArray, scores: FloatArray) -> float
def bootstrap_f1(labels: BoolArray, scores: FloatArray, clusters: Sequence[str],
                 threshold: float, seed: int, n_resamples: int) -> Interval
```

A score equal to the threshold counts as a match. Undefined precision, recall or F1 is 0.0. `best_f1_threshold` tries each distinct score and returns the highest one among ties. The bootstrap resamples **clusters**, because pairs about one company are not independent, and returns the 2.5th and 97.5th percentiles.

- [ ] **Step 1: Write failing tests:**
  - `test_known_confusion_matrix`: labels `[1,1,0,0]`, scores `[0.9,0.4,0.6,0.1]`, threshold 0.5 gives tp=fp=tn=fn=1, and precision, recall, F1 and FPR all 0.5.
  - `test_score_equal_to_threshold_is_a_match`
  - `test_no_predicted_positives_gives_zero_f1`
  - `test_no_negatives_gives_none_fpr`
  - `test_threshold_ties_prefer_higher`: labels `[1,0]`, scores `[0.8,0.2]` returns 0.8.
  - `test_bootstrap_is_repeatable`: the same seed gives the same interval, and it contains the point estimate on a 200-pair example.
  - `test_empty_or_mismatched_input_raises`
- [ ] **Step 2:** Run them (expected: FAIL), implement, run again (expected: PASS).
- [ ] **Step 3:** Commit `feat: add matching metrics and clustered bootstrap`.

### Task 5: Fuzzy baselines

**Files:** Create `src/kyc/matching/base.py`, `normalise.py`, `fuzzy.py`, `tests/unit/test_fuzzy.py`, `tests/adversarial/test_name_matching.py`.

**Interfaces:** Consumes `CompanyRecord`. Produces:

```python
class Matcher(Protocol):
    name: str
    def score(self, left: CompanyRecord, right: CompanyRecord) -> float: ...   # 0.0 to 1.0

def normalise_name(name: str, *, transliterate: bool) -> str
class FuzzyMatcher:  # name is "fuzzy_raw" or "fuzzy_translit"
    def __init__(self, *, transliterate: bool) -> None
```

Normalising: NFKC, optional anyascii, casefold, punctuation to spaces, collapse spaces. Score: the highest `rapidfuzz.fuzz.token_sort_ratio / 100` over all name combinations. Names only; registration numbers stay out so this remains a plain fuzzy baseline.

- [ ] **Step 1: Write failing tests:**
  - `test_identical_names_score_one`
  - `test_word_order_and_punctuation_are_ignored`: `"Bank, SMP"` against `"SMP BANK"` gives 1.0.
  - `test_best_alias_wins`
  - `test_missing_or_punctuation_only_name_scores_zero`: empty names, and `"---"` on both sides, give 0.0.
  - `test_score_is_symmetric`
  - `test_cyrillic_name_needs_transliteration`: `"СМП БАНК"` against `"SMP BANK"` is at least 0.9 with `fuzzy_translit` and below 0.5 with `fuzzy_raw`.
  - Adversarial `test_same_name_in_different_countries_still_scores_one`: documents a known weakness of the baseline that later matchers must beat.
- [ ] **Step 2:** Run them (expected: FAIL), implement, run again (expected: PASS).
- [ ] **Step 3:** Commit `feat: add fuzzy matching baselines`.

### Task 6: Harness and reproducible results

**Files:** Create `src/kyc/evaluation/harness.py`, `eval/configs/matching_baselines.yaml`, `eval/scripts/run_matching.py`, `eval/scripts/make_tables.py`, `eval/results/tables/matching_baselines.md` (generated), `tests/integration/test_harness.py`. Modify `docs/evaluation.md`.

**Interfaces:** Consumes everything above. Produces:

```python
class MatcherResult(BaseModel):
    matcher: str; threshold: float
    validation: MatchMetrics; test: MatchMetrics
    test_f1_ci: Interval
    latency_ms_per_pair: float

class RunRecord(BaseModel):
    run_id: str; git_commit: str; git_dirty: bool
    config: dict[str, JsonValue]; dataset_sha256: str; split_sha256: str
    results: list[MatcherResult]

def evaluate_matcher(matcher: Matcher, validation: Sequence[LabelledPair],
                     test: Sequence[LabelledPair], test_clusters: Sequence[str],
                     *, seed: int, n_resamples: int) -> MatcherResult
```

- [ ] **Step 1: Write failing tests** on about 40 generated pairs:
  - `test_threshold_comes_from_validation_only`: flipping every test label leaves the threshold unchanged.
  - `test_run_is_repeatable`: two runs match on everything except `run_id` and latency.
  - `test_run_record_has_provenance`: commit, config and both checksums are present.
  - `test_table_omits_latency_and_run_id`, so regenerating it gives an identical file.
- [ ] **Step 2:** Run them (expected: FAIL), implement, run again (expected: PASS). Runs go to `eval/results/runs/<run_id>/run.json`, and each script verifies the frozen manifest before scoring. Config: matchers `fuzzy_raw` and `fuzzy_translit`, seed 20261225, 1,000 resamples.
- [ ] **Step 3:** Commit the code first, so the recorded commit is clean: `feat: add matching evaluation harness`.
- [ ] **Step 4:** Run `make reproduce` twice, with `git diff --exit-code eval/results/tables` after the second. Expected: exit 0.
- [ ] **Step 5:** Complete `docs/evaluation.md`: method, results table and the limits below. Report results as they are, even if transliteration does not help. Commit `exp: add fuzzy baseline results`.

**Limits to state in `docs/evaluation.md`**
- The flat file has no official cluster labels, so ours are rebuilt from ids and referents. OpenSanctions warns that ids in its newer replayed dataset are unstable, so some leakage may remain.
- These are analyst judgements on pairs that were already candidates, so results do not describe screening against a full sanctions list.
- The fuzzy baselines are deterministic, so standard deviation over seeds does not apply. The interval comes from the bootstrap. The 3+ seeds rule starts with the first seeded model.

---

## Definition of done for Week 1

- [ ] `make setup`, `make lint` and `make test` pass locally, and in CI if a repository exists.
- [ ] Coverage is at least 80% on `matching` and `evaluation`.
- [ ] Two `make reproduce` runs give an identical results table.
- [ ] The split is frozen and CI rejects edits to it.
- [ ] `DECISIONS.md` and `docs/evaluation.md` are current.

## Risks

| Risk | Response |
|---|---|
| Dropping cross-split pairs removes only negatives and shifts the class balance | Report the balance per split; stop at the 20-80% check in Task 3 |
| Published figures cover all entity types, ours only companies | Never put them in one table as if comparable |
| Clusters join too widely through shared referents | Print the largest cluster's size; investigate if it holds over 5% of company ids |
| Tool installation is blocked | Tasks 2-6 need only uv; run the underlying `uv run` commands until make works |

## Next plan (Week 2)

Embedding matcher on the same splits, the hand-labelled set of hard same-name cases, and the annotation guide for news incidents. The LLM stage waits for D-017.
