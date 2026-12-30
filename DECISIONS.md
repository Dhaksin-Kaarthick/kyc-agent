# DECISIONS.md: design decision log

One entry per design choice: what was chosen, why, and what was rejected.
`CLAUDE.md` says how we work; this file says what we chose.

## How to use this file

- Add or update an entry **in the same commit** as the change it describes.
- Never delete an entry. If a choice changes, mark it `Superseded by D-NNN` and add a new one.
- A decision that needs more than a short entry gets a full ADR in `docs/adr/`, linked from here.
- Do not write a metric here unless it comes from a reproducible run or a cited source.

| Status | Meaning |
|---|---|
| Fixed | Already set by `CLAUDE.md` |
| Proposed | Chosen by Claude, waiting for the project owner's approval |
| Accepted | Approved by the project owner |
| Open | Not decided; says what is needed to decide |
| Superseded | Replaced by a later entry |

D-001 to D-017 and D-019 to D-026 were approved by the project owner on 2026-12-25.
D-027 to D-030 were approved with the Week 3 plan on 2026-12-27.
D-031 and D-032 were approved with the strengthening plan on 2026-12-29.

## Index

| ID | Topic | Choice | Status |
|---|---|---|---|
| D-001 | Orchestration | LangGraph with a fixed, mostly deterministic graph | Fixed / Accepted |
| D-002 | Agent contracts | Pydantic v2 models, evidence referenced by id | Fixed / Accepted |
| D-003 | Data sources | OpenSanctions + GLEIF + GDELT; not NewsAPI | Accepted |
| D-004 | Matching | Three-stage cascade with an uncertainty band | Fixed / Accepted |
| D-005 | Matching benchmark | OpenSanctions Pairs plus a small hand-labelled set | Accepted |
| D-006 | Incident deduplication | Embeddings + time window + agglomerative clustering | Accepted |
| D-007 | Source reliability | Four ordered tiers with weights in config | Fixed / Accepted |
| D-008 | Risk score | Transparent formula; the LLM never produces the score | Accepted |
| D-009 | Grounding check | Separate NLI model, one claim at a time | Accepted |
| D-010 | Abstention | Evidence rules plus a calibrated threshold | Fixed / Accepted |
| D-011 | Prompt injection | Retrieved text is data; the extraction LLM has no tools | Fixed / Accepted |
| D-012 | Storage | PostgreSQL, append-only audit log and snapshots | Fixed / Accepted |
| D-013 | Event queue | Redis Streams, added after the evaluation works | Fixed / Accepted |
| D-014 | Human review | High-risk cases pause until an analyst decides | Fixed / Accepted |
| D-015 | Splits and leakage | Split by entity and by incident, not by row | Accepted |
| D-016 | Development environment | uv with Python 3.12; local models sized for 6 GB VRAM | Accepted |
| D-017 | LLM provider and model | Free open-weight model run locally; exact model picked on validation | Accepted |
| D-018 | Tracing tool | Not chosen | Open |
| D-019 | Pairs snapshot and hidden fields | Public December 2025 file; ids and referents hidden from matchers | Accepted |
| D-020 | Split sizes and sampling | 50/15/15/20 by cluster; 20,000 pairs, half matches | Accepted |
| D-021 | Nameless records | Excluded from the benchmark (`pairs_v2`) | Accepted |
| D-022 | Confidence intervals | Two-way cluster bootstrap and paired differences | Accepted |
| D-023 | Embedding matcher | Names only; model chosen on validation; fine-tuned with 3 seeds | Accepted |
| D-024 | Hard cases | Cross-script pairs from existing labels; same-name cases from GLEIF later | Accepted |
| D-025 | What counts as one incident | Same company and same underlying conduct | Accepted |
| D-026 | What is new in the paper | Stress-testing company risk scores against news coverage | Superseded by D-031 |
| D-027 | Order of work | Go/no-go check in Week 3, matching cascade in Week 4 | Accepted |
| D-028 | News articles for the benchmark | Webz.io free news files; GDELT kept for later | Accepted |
| D-029 | Running the local LLM | llama.cpp server; Qwen3.5-4B and Granite 4.2 3B as candidates | Accepted |
| D-030 | Go/no-go rule | Fixed before scoring; decided by the strongest simple scorer | Accepted |
| D-031 | Result the paper rests on | Low-cost company matching; news stability stays in the system | Accepted |
| D-032 | Fresh test set | `final_v1`, opened once after all choices are made | Accepted |
| D-033 | Legal-form words | Removed before matching, from a versioned word list | Accepted |
| D-034 | Combined matcher | Small logistic model over cheap signals, fitted on calibration | Accepted |
| D-035 | Cross-script false alarms | Measured on constructed pairs, reported apart | Accepted |
| D-036 | Labelling rules and sheet | Clearer rules after a first practice; the sheet points out contradictions | Accepted |

## Architecture

### D-001 Orchestration
- **Choice:** LangGraph. The path is a fixed graph: ingest, match, news, score, verify, then review or finish. Conditional edges are decided by code, not by an LLM.
- **Why:** A compliance decision must be replayable, and ablations need stages that can be switched off by config.
- **Rejected:** Free-roaming agents that pick their own next step (hard to audit and to compare across seeds). A plain Python pipeline (simpler, but `CLAUDE.md` requires LangGraph, and it supports pausing for human review).
- **Trade-off:** "Agentic" here means specialised stages with contracts, not autonomy. The paper should say so plainly.

### D-002 Agent contracts
- **Choice:** Every stage takes and returns a Pydantic v2 model. Evidence is stored once and referenced by `evidence_id`.
- **Why:** Schema validation blocks free-form output, and ids let the verifier trace each claim to a passage.
- **Rejected:** Passing dicts or raw text between stages.

## Data

### D-003 Data sources
- **Choice:** OpenSanctions for sanctions, GLEIF for registry data, GDELT for news discovery.
- **Why GDELT over NewsAPI:** NewsAPI's free plan delays articles by 24 hours and may not be used in staging or production [1]. GDELT needs no key.
- **Known limits:**
  - GDELT returns article metadata and URLs, not article text [2]. Text must be fetched from publishers, so the public repository should store URLs, hashes and labels, not full articles.
  - OpenSanctions bulk data is CC BY-NC 4.0. A student project counts as non-commercial, but use inside a for-profit business needs a licence, and OpenSanctions treats compliance screening as commercial use [3]. **Risk:** if Tech Mahindra runs or adopts this system, check the licence first.
  - GLEIF publishes its data under CC0 [4].
- **To verify:** GDELT's own terms page and how far back its search API reaches; secondary sources disagree on the latter.

## Matching

### D-004 Hybrid matching cascade
- **Choice:** rapidfuzz creates candidates, an embedding model scores them, and only pairs inside an uncertainty band go to the LLM. The band's limits are set on the validation split.
- **Why:** Cheap stages clear the easy pairs, which keeps LLM cost and latency low. Those are reported metrics.
- **Rejected:** LLM on every pair (expensive; still run as an upper-bound comparison). Fuzzy only and embedding only (kept as baselines).
- **Risk:** Fuzzy blocking can lose true matches written in another script, and later stages cannot recover them. Measure blocking recall separately, and transliterate names before blocking.

### D-005 Matching benchmark
- **Choice:** Use a fixed sample of the public OpenSanctions Pairs dataset, plus a small hand-labelled set of hard cases such as same-name companies.
- **Why:** It has 755,540 labelled pairs [5], far more than we could label, and gives results others can compare against.
- **Effect on the research claim:** That paper already reports 98.95% F1 for its best LLM against 91.33% for a rule-based matcher [5]. "An LLM beats fuzzy matching" is therefore not new. Our matching contribution should be **similar quality at lower cost**. The main novelty should rest on incident-level scoring, grounding and abstention.
- **Updated on 2026-12-28:** the paper was revised after we first read it. Its abstract now gives 85.8% F1 for the rule-based matcher and 98.1% for the best model, on a new 3,000-pair split of all entity types. Quote the revision, not the older 91.33% and 98.95%.
- **Checked on 2026-12-25:** The dataset is for non-commercial use [6]. 175,311 of its 755,539 pairs are company pairs (90,142 matches, 85,169 non-matches).

## News and scoring

### D-006 Incident deduplication
- **Choice:** Embed the title and lead paragraph, only compare articles that share an entity and fall within a time window, then apply agglomerative clustering with a distance threshold tuned on validation data.
- **Why:** The number of incidents is unknown in advance, and results are deterministic and easy to inspect.
- **Rejected:** k-means (needs the number of clusters). HDBSCAN (can label single-article incidents as noise; worth testing as an alternative). Text-hash deduplication (catches reposts but not rewrites; kept as a baseline).
- **Risk:** Long-running cases may split into several incidents, and similar events may merge. Report both error types.

### D-007 Source reliability
- **Choice:** Four tiers: official sanctions record > regulator filing > major news > unverified. Tier weights live in config, and the domain-to-tier mapping is a versioned file.
- **Why:** The order is easy to defend; exact weights are not, so they must be visible and easy to change.
- **Rejected:** Asking an LLM to rate a source's reliability (not reproducible).
- **Required:** A sensitivity analysis showing whether conclusions hold when the weights change.

### D-008 Risk score
- **Choice:** Code computes the score. Each incident contributes `severity x reliability x recency`, and contributions are combined with a saturating function so many weak incidents cannot outrank one official record by volume alone. A confirmed sanctions match always goes to human review, whatever the score.
- **Why:** Every point can be traced to an incident. The LLM only extracts structured signals, such as the risk type.
- **Rejected:** LLM-assigned scores (not reproducible or explainable). A trained classifier (there is no public ground truth for KYC risk, so it would learn our own labels).
- **Duplicate handling:** An incident takes the reliability of its best source. Extra articles add no risk, which directly tests the risk-inflation claim.
- **Limitation:** The score is a ranking aid, not a probability of wrongdoing.

## Hallucination controls

### D-009 Grounding check
- **Choice:** Split each explanation into single claims with cited evidence ids. A separate natural language inference (NLI) model checks each claim against the cited passage, and unsupported claims are dropped and logged.
- **Why:** A different model is less likely to repeat the generator's mistakes, and it runs locally at no cost per call.
- **Rejected:** The same LLM checking itself (shared errors). Checking only that a citation exists (does not show that it supports the claim).
- **Required:** Hand-label a sample of claims to measure the verifier's own errors. Without that, the unsupported-claim rate would be graded by the tool that lowers it.

### D-010 Abstention
- **Choice:** Two steps. Fixed rules return "insufficient data" when there is no usable evidence or a source failed to load. Otherwise, abstain when calibrated confidence is below a threshold set on the calibration split.
- **Why:** A failed lookup must never look like a clean result.
- **Rejected:** Asking the LLM how confident it is and using that value directly (uncalibrated).
- **Report:** Precision at each coverage level, so the system cannot look good just by abstaining often.

### D-011 Prompt injection
- **Choice:** Article text is passed as clearly delimited data. The LLM that reads it has no tools and can only return a fixed schema. It cannot change the score, the tier or the review route.
- **Why:** Limiting what a successful injection can do is more reliable than trying to detect every attack.
- **Rejected:** Keyword filtering as the only defence.
- **Remaining risk:** Injected text can still distort the extracted signals. Adversarial tests must measure this.

## Platform

### D-012 Storage
- **Choice:** PostgreSQL. The audit log and score snapshots are append-only. Each snapshot stores the evidence ids, config hash, data version and git commit.
- **Why:** An old score can be explained later, even after weights change.
- **Rejected:** A separate vector database (unnecessary at this scale; revisit if search becomes slow).
- **Note:** SQLite is allowed for local tests only.

### D-013 Event queue
- **Choice:** Redis Streams with idempotent consumers, built after the evaluation harness works.
- **Why:** It is enough for re-scoring on new articles, and the paper's results do not depend on it.
- **Rejected:** Kafka for now (last in `CLAUDE.md` section 13).

### D-014 Human review
- **Choice:** High-risk cases pause until an analyst approves or rejects them with a written reason. The analyst's decision is stored beside the system's score and never overwrites it.
- **Why:** Keeps accountability with a person and preserves disagreements for analysis.
- **Rejected:** Automatic rejection of clients.

## Evaluation and environment

### D-015 Splits and leakage
- **Choice:** Split by entity for matching and by incident for news into train, validation, calibration and test. Store a checksum of the test split and have CI fail if it changes. The lock file also holds a checksum of each split file, so changed names or labels are caught without committing data.
- **Why:** Random row splits would put the same company or event in both training and test data and inflate results.
- **Rejected:** Random row-level splitting.

### D-016 Development environment
- **Choice:** uv manages Python 3.12 and a lock file. Local models must fit in 6 GB of VRAM (RTX 4050 Laptop).
- **Why:** One tool pins both the interpreter and the packages.
- **Found on 2026-12-25:** Git is installed. Python, uv, make and Docker were not found on this machine. `CLAUDE.md` section 6 depends on make and Docker, so they need installing, or those targets need to run inside WSL.
- **Rejected:** conda (heavier than needed).

### D-019 Pairs snapshot and hidden fields
- **Choice:** Pin the public `pairs-20251209.json.gz` file by checksum. Hide `id`, `referents` and `datasets` from every matcher.
- **Why:** The newer grouped dataset needs an access token [6], which makes our results harder for others to reproduce. The hidden fields leak the answer: 19% of matching company pairs share an id or referent, against 0.01% of non-matches.
- **Rejected:** The grouped dataset, for now. It has official cluster labels, so it is the better choice if OpenSanctions grants us a token.
- **Trade-off:** We rebuild the clusters ourselves, so some leakage between splits may remain.

### D-020 Split sizes and sampling
- **Choice:** 50/15/15/20 train, validation, calibration and test, split by cluster. Pairs that cross splits are dropped. Sizes are 10,000 / 3,000 / 3,000 / 4,000 pairs, picked by hash, half matches and half non-matches in every split.
- **Why:** 20,000 pairs keeps later LLM runs affordable. Hash selection avoids the file order, whose first 20,000 rows are 96% matches.
- **Changed on 2026-12-25, approved by the project owner:** sampling without regard to the label gave 64% matches in train and 86% in validation, because dropping cross-split pairs removes mostly non-matches. On that test split, always answering "match" would have scored about 0.89 F1. Sampling each label separately fixes this.
- **Consequence:** precision here is measured at 50% matches. Real screening has far fewer matches, so precision in use would be lower; recall and false-positive rate do not depend on the mix.
- **Rejected:** Taking the first N rows (skewed). Using all pairs (slow and costly for the LLM stage). Keeping the natural mix of the splits. The 51% mix of the raw company pairs (no practical difference from 50%).

### D-021 Nameless records
- **Choice:** Leave out pairs where either side has no name containing a letter or number, and freeze the result as `pairs_v2`. Excluded pairs still shape the clusters.
- **Why:** In `pairs_v1`, 524 of 20,000 pairs had a nameless side and 523 of them were matches, so an empty record nearly gave away the label, and nothing a matcher can see supported it.
- **How many:** 4,192 company pairs are excluded before sampling (4,188 matches, 4 non-matches).
- **Effect:** Scores go up because unanswerable rows are gone, not because a matcher improved. Never compare a v1 score with a v2 score.
- **Rejected:** Keeping v1 and reporting two scores. Editing v1 in place (a frozen split is never edited; v1 stays in the repository).
- **For later:** The live system must still handle a nameless record, by abstaining (D-010).

### D-022 Confidence intervals
- **Choice:** Resample clusters on both sides of each pair, and compare two matchers on the same resamples.
- **Why:** A non-match belongs to two companies. Week 1 resampled only one side, so its intervals are probably too narrow. Comparing on the same resamples shows whether a small difference is real, which overlapping intervals cannot.
- **Rejected:** Resampling single pairs (treats related pairs as independent). Resampling connected groups (in `pairs_v1` the reviewer found one group holding over half of the test rows).

### D-023 Embedding matcher
- **Choice:** Compare three multilingual models on validation, send only the winner to the test split, then fine-tune it with three seeds. Score the best similarity over all name combinations.
- **Why:** Names only keeps the comparison with fuzzy matching fair. Choosing on validation keeps the test result honest. All three are small enough that they should fit in 6 GB; Tasks 3 and 5 of the Week 2 plan check this.
- **Outcome on 2026-12-25:** LaBSE won on validation. Its token embeddings are frozen in fine-tuning, because training all of it needs more than 6 GB. Fine-tuned, it beats fuzzy matching on F1 and recall but has more false positives (`docs/evaluation.md`).
- **Corrected on 2026-12-28:** near a 4% false-positive rate it has no demonstrated advantage over fuzzy matching. The two curves cross there: fuzzy matching finds more below, the fine-tuned model more above (`docs/RESULTS_LOG.md`, section 3.1). At an equal limit its cross-script recall is 0.21 to 0.49, against 0.26. The case for the cascade rests mainly on the two methods making different mistakes, which is untested.
- **Also decided:** Automatic downloads of extra compiled code by the `transformers` library are switched off, because they are not pinned.
- **Rejected:** Larger models such as BGE-M3 for now (slower, and the cascade needs a cheap middle stage). Adding country and registration number (belongs in the cascade, where every method can use them). Training that treats other pairs in a batch as non-matches (we have real, human-labelled non-matches).

### D-024 Hard cases
- **Choice:** Use 243 unused, human-labelled matches written in different scripts as an extra test. Build same-name, different-company cases from GLEIF in Week 3. This replaces the hand-labelled set in D-005.
- **Why:** Only 44 same-name non-matches exist in our test partition, which is too few. In GLEIF, different identifiers mean different legal entities, so labels need no manual work, and the data is CC0.
- **Why not this week:** With identical names, every name-only matcher fails by definition. The cases become useful once the cascade can use country and registration number.
- **To verify:** How GLEIF marks duplicate identifiers, so they can be left out.

### D-025 What counts as one incident
- **Choice:** Articles describe the same incident when they concern the same company and the same underlying conduct. Allegation, charge and fine for that conduct are stages of one incident, not separate ones.
- **Why:** The research claim is that repeated coverage inflates risk. Counting each stage as new would bring that inflation back.
- **Rejected:** One incident per event date (splits a single case into many). One incident per company (merges unrelated problems).
- **Trade-off:** A fine is more serious than an allegation, so the stage is labelled and can affect severity in the score.
- **Labelling rules:** clarified in D-036.

### D-017 LLM provider and model
- **Choice:** Free, open-weight models run on the project laptop, with no paid API. The project owner chose free models on 2026-12-25. The exact model is picked on validation in Week 3 from small ones (about 4 billion parameters, 4-bit) that fit 6 GB of VRAM.
- **Why:** The results are for a paper. The weights can be pinned, so others can rerun the same model. One preprint reports that 71.6% of papers using major closed models rely on at least one deprecated model [7]. Local models also cost nothing per call and keep all data on the machine.
- **Rejected:** A paid API as the main model (cost, and versions are withdrawn). A free API tier as the main model (limits and versions can change during the project).
- **Trade-off:** A small model may be less accurate than a large hosted one. The paper must say so and must not claim results for LLMs in general.
- **To verify in Week 3:** Each model's licence, its real memory use, and whether it returns valid structured output.
- **How to run it:** Behind one small provider-neutral interface, with the model revision and quantisation pinned and responses cached.

### D-026 What is new in the paper
- **Working question:** Does a company's risk score change when only the *amount* of news changes and the facts do not?
- **Choice:** Make the main contribution a public stress test for news-based company risk scores, plus our system as a method that aims to pass it. Each test changes one thing about a company's news and states what the score should do:

| Test | Change | Correct behaviour |
|---|---|---|
| Echo | Add copies or rewrites of one bad story | Score stays the same |
| Burying | Add many harmless or positive stories | Real risk stays visible |
| Life cycle | Add the charge or fine for a known allegation | Same incident is updated, not counted again |
| New incident | Add a truly separate problem | Score goes up |
| Wrong company | Add bad news about a company with the same name | Score stays the same, or the system abstains |

- **Main measures:** size of the score change, and how often the decision to send a case for review flips.
- **Why this protects against a trivial win:** a system that never reacts passes Echo but fails New incident. Both must be reported together.
- **Already published, so not claimed as new:**
  - An LLM agent that searches news and scores a person's risk [8]. It averages scores over documents and was tested on people, not companies.
  - LLMs mistaking copied news for confirmation [9]. It studies whether single claims are believed, not company risk scores.
  - Matching cascades that send only unsure pairs to an LLM [10], and LLMs for clearing sanctions alerts [11]. This replaces the cost claim in D-005: our matcher is a supporting part.
  - Grouping articles by event, which commercial products already do [12].
- **Gap as found on 2026-12-25:** eight searches found no paper that tests company risk scores for these behaviours. That is not proof that none exists.
- **Go or no-go check (Week 3):** run Echo and Burying on simple article-level scores and an averaging LLM scorer, using a small sample. If their scores barely move, there is no problem to solve and the direction must change before more is built.
- **Outcome on 2026-12-28: no-go** by the rule in D-030 (`docs/RESULTS_LOG.md`, section 3.2). Neither Echo (+4.4 points) nor Burying (-2.8 points) passed the line with the deciding scorer. An independent review then found the check too imprecise to rule either effect out: exact copies, which should change nothing, moved the score by -5.6 points. Nothing more is built on this direction until the project owner decides, with the mentor, whether to run a better check or change direction.
- **Fair baselines:** exact and near-duplicate removal, as well as naive scoring. Beating only a naive sum would not convince a reviewer.
- **Risks:** Our own incident grouping will make mistakes, especially on rewritten stories, and those must be reported. Tests need real articles as well as constructed ones.
- **Next:** a systematic literature search before writing, repeated just before submission.

### D-027 Order of work
- **Choice:** Week 3 runs the go/no-go check from D-026. The matching cascade (D-004) and the GLEIF same-name cases (D-024) move to Week 4.
- **Why:** The check can change the direction of the paper, so it should come before more building. The cascade also needs the local LLM that Week 3 sets up.
- **Trade-off:** `CLAUDE.md` section 13 ranks hybrid matching above news work. This delays it by a week and does not drop it.
- **Rejected:** Doing both in one week (the check would be rushed). Cascade first (weeks of work could rest on an untested idea).

### D-028 News articles for the benchmark
- **Choice:** Use pinned files from the Webz.io free news datasets for the check and the labelling pairs. Keep the text local and publish only links, titles, dates, hashes and labels. This amends D-003 for the benchmark only.
- **Why:** On 2026-12-27 GDELT's search refused five of five requests from this laptop (HTTP 429), and it returns no article text. Fixed files can be pinned by checksum, so the work can be repeated.
- **Trade-off:** We do not choose the companies, each file covers a short period, so follow-up stories may be rare, and the terms of use must be accepted. The licence is not transferable, so others must download the files themselves.
- **Rejected:** NewsAPI (D-003). Generated articles only (a reviewer would doubt them). Scraping publishers (terms and copyright).
- **Terms:** the project owner accepted the Webz.io terms of use on 2026-12-27. Files are pinned to repository commit `1c52aa72`.
- **To verify:** What fields the files hold, and GDELT access again before live monitoring is built.

### D-029 Running the local LLM
- **Choice:** Run 4-bit model files with a pinned llama.cpp server on this machine only. Candidates are Qwen3.5-4B and Granite 4.2 3B, both Apache-2.0. One scores and the other writes the Echo rewrites.
- **Why:** It can force output to fit a schema, uses little GPU memory and adds no Python package. Separate models stop a scorer from judging its own writing.
- **Rejected:** Ollama (another layer that hides exact settings). Transformers with bitsandbytes (output is harder to constrain). Gemma 4 E4B (its 4-bit file is 4.98 GB, which leaves little room for long prompts in 6 GB).
- **Files:** the project owner approved the model downloads on 2026-12-27, to the project's `data/models/llm/` on D: only. Never download to C:. The llama.cpp files are release `b13733`, in `data/tools/llama.cpp/`.

| Model file | Repository revision | SHA-256 |
|---|---|---|
| `Qwen3.5-4B-Q4_K_M.gguf` | `unsloth/Qwen3.5-4B-GGUF` at `e87f1764` | `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4` |
| `granite-4.2-3b-Q4_K_M.gguf` | `ibm-granite/granite-4.2-3b-GGUF` at `c40945d7` | `e0406663965846ae22a403456eb826ccce5f450840491f71952f18a7cb78e7d5` |

- **Checked on 2026-12-27:** both models fit (about 3.4 GB of graphics memory with a 19-article file), take about 2.3 seconds per 19-article file, and gave valid output in 30 of 30 development calls. They tied on separating adverse from harmless articles, so the larger one, Qwen, scores.
- **Found on 2026-12-28:** the server kept up to 8 GB of old prompts in main memory by default and slowed the laptop. This is switched off (`--cache-ram 0`).

### D-030 Go/no-go rule
- **Choice:** The verdict comes from one scorer: remove near-copies, then let the LLM read all remaining articles. A test shows a problem if the score moves at least 5 points out of 100 in the wrong direction and the 95% interval excludes zero. Both tests: go. One: narrow the paper. None: stop.
- **Why:** Sums rise with copies and averages fall with harmless articles by arithmetic, so they prove nothing. Fixing the rule first prevents choosing it to suit the result.
- **Control:** A separate new problem must raise the score, or the check is invalid.
- **Trade-off:** Five points is a judgement, not a standard, and 30 cases can miss a small effect. The LLM gives a score here only because it is the baseline under test; our own system still never lets it (D-008).
- **Lesson, 2026-12-28:** the rule lacked a null control. Exact copies should give a change of about zero, and they did not, because files were shuffled before copy removal. Any new check must shuffle after copy removal, require that null result, use more reading orders and state in advance how small an effect it can detect.
- **Repeated on 2026-12-29** with copies removed first and 10 orders, on the same cases: exact copies now give 0.0. Reworded copies show no clear effect, 16 harmless stories lower the Granite score by 19.3 points, and order still changes many decisions (`docs/RESULTS_LOG.md`, section 4.5). It corrects the measurement and does not replace the verdict.
- **Rejected:** Deciding on how often review decisions flip (cases already above the threshold cannot flip upwards).

### D-031 Result the paper rests on
- **Choice:** Rest the paper on company matching: how much of the accuracy of large AI models simple, cheap signals can reach, and where they fail. This would replace D-026 as the paper's main contribution. The news part of the system is still built as planned.
- **Why:** Papers from 2026 already cover order effects, copied evidence and separating reading from combining. The matching question has expert labels, and the dataset's authors name low-cost and cross-script matching as open.
- **Rejected:** News stability as the main result, for now (crowded, needs hand labels, and our one check was flawed). It is the fallback.
- **Trade-off:** Reviewers may see a comparison and not a new method. The research claim in `CLAUDE.md` would need the owner's edit.
- **So far (validation, preliminary):** on ordinary pairs AI adds almost nothing to cheap rules; on names in different scripts it helps somewhat (`docs/RESULTS_LOG.md`, sections 4.1 to 4.7). This fits the question, but only `final_v1` can confirm it.
- **Details:** `docs/plans/2026-12-28-strengthen-weeks-1-3.md`.

### D-032 Fresh test set
- **Choice:** Freeze 3,344 unused pairs from the test partition as `final_v1` and open it once. (3,380 were planned; pairs already scored in Week 1 and repeats were left out.)
- **Why:** The `pairs_v2` test split has been used in three weeks. Each look makes its results a little less trustworthy.
- **Rejected:** Reusing the old test split for the final claim. Drawing new pairs from the train or validation partitions (methods have seen those companies).
- **Limit:** It uses every remaining labelled non-match in the test partition, so there is no second fresh test from this dataset. The pairs are fresh, but most companies are not: 2,416 pairs (72%) involve a company from the old test split, and 300 share a name or number with train. Results without the shared ones are reported beside the full result.
- **Guard:** after the first opening, any change to code, settings, locked packages or model weights is refused (`kyc.evaluation.seal`).
- **Kept closed, decided by the project owner on 2026-12-29:** it stays unopened until the language-model stage exists, so that every method meets it together. Until then, results on validation are preliminary and must be labelled so.

### D-033 Legal-form words
- **Choice:** Remove words such as "Ltd", "ООО" and "有限公司" before comparing names. The list is `src/kyc/matching/legal_words.txt`, built from frequent words in the train split and common legal forms.
- **Why:** They make unrelated companies look alike ("Publichne aktsionerne tovarystvo X" and "... Y") and one company look different ("X LLC" and "ООО X").
- **Also:** the embedding model was trained again on cleaned names, so the comparison stays fair. A name made only of such words is kept as it is. Cleaning also lower-cases names, drops punctuation and joins initials, so the before/after change of the AI model cannot be credited to legal words alone.
- **Extended on 2026-12-29** after a review found gaps: forms of several words ("S.A. de C.V.", "Sp. z o.o."), more languages, unitary and treasury enterprises, accents and Turkish capitals. Single letters are no longer legal words, and initials join a form only when they spell one. Chosen from the train split only. Scores on ordinary pairs did not change by more than chance (`docs/RESULTS_LOG.md`, section 4.7); it is kept because it is correct.
- **What counts:** the legal type of an organisation. Trade words such as "trading" and "holding" stay, because they are part of the name. Forms that can also be names ("SAL", "SE") are kept at the start of a name.
- **Guard:** the cleaning version is part of a trained model's settings, so a model trained on other names is refused.
- **Known gaps:** misspelled forms, and a person's initials that look like a form ("named after A.S. Popov").
- **Rejected:** A ready-made library (`fingerprints` needs `pyicu`, which has no Windows build). Weighting words by how rare they are (possible later improvement).

### D-034 Combined matcher
- **Choice:** A logistic model over four fuzzy scores, plus whether registration numbers and countries agree or conflict, and optionally the embedding score. It is our own 25-line fit, with no new dependency.
- **Why fitted on the calibration split:** the embedding model has seen the train split, so its scores there are too good and it would get too much weight.
- **Odd weight, found in review:** agreeing countries lower the score slightly (-0.53, and -0.50 with the extended cleaning) compared with a missing country; only a conflict (-2.12) works as expected. On the calibration split 70% of non-matches agree on country, against 72% of matches, so agreement says almost nothing. It must not appear in an explanation as evidence against a match.
- **Missing values:** a record without a number neither helps nor hurts. Placeholders such as "0000" count as missing.
- **Rejected:** Hand-set rules (harder to defend). Gradient-boosted trees (more to explain for a small gain; not tried).
- **Consequence:** the calibration split is used for fitting, so calibration is judged on validation and the fresh test.

### D-035 Cross-script false alarms
- **Choice:** Build non-matches between non-Latin and Latin names of different companies, picking look-alikes by spelling in one set and by an untrained embedding model in the other. Require evidence that the companies differ: no country in common, or registration numbers of the same length that conflict.
- **Why:** The full dataset has only 11 labelled non-matches across scripts.
- **Limit:** They are constructed, not judged by an analyst. *Corrected on 2026-12-29 after review:* they are less alike than ordinary non-matches, not harder, so false-alarm rates on them are probably too low. Because the evidence uses country and number, only methods that see names alone can be compared on them. This does not apply to the 243 expert-labelled matches, where every method is reported.
- **How sure the evidence is:** the same rule would call 5.3% of expert-labelled matches "different" (1.0% across scripts), so a few constructed pairs may really be the same company.
- **Frozen exactly:** a small file stores which version of each record was used, because one source id can have several. The pairs are rebuilt from it and never picked again, so a change in name cleaning cannot alter them.
- **Left out:** the OpenSanctions tool `nomenklatura` as a baseline. It cannot be imported on Windows without `pyicu`, and a patched copy would not be a fair baseline. It could be run on Linux later.

### D-036 Labelling rules and sheet
- **Choice:** Clarify the news labelling guide after the first practice, and let the sheet point out answers in a row that contradict each other. A second practice of 10 new invented pairs comes before the real 50.
- **Why:** In the first practice both people had only 6 of 12 right on "same incident?", mostly with the same mistakes, so the guide was at fault too (`docs/RESULTS_LOG.md`, section 4.8).
- **Rule changes:** The stage `resolved` is now `cleared`, because both people used it for a conviction. An arrest counts as `investigation` only if it is over the company's conduct. `different` needs proof, as `same` does. Article A is always the older one, so Q4 asks what B adds. If B reports a later stage, Q4 is `follow_up`.
- **What the check does:** six rules, the same in Excel and in `kyc.evaluation.labels`. It never says whether a judgement is right, and the sheet says so.
- **Rejected:** Filling in `skip` automatically (it would hide a wrong earlier answer). Dropping `skip` (blank answers could then mean "forgotten").
- **Trade-off:** Some Q2 answers now follow from Q1 and Q3, which raises agreement. The agreement on Q2 must also be reported for the rows where the rules leave a choice.
- **Ready for the real task when** (fixed before the second practice): all rows complete, each person at least 8 of 10 right on Q2, and the same Q2 answer on at least 8 of 10.
- **New development tool:** `openpyxl`, only to build the sheets.
- **Limit:** We wrote the answer keys ourselves; they are not an expert's.

## Open decisions

### D-018 Tracing tool
- **Options:** LangSmith (less setup with LangGraph, hosted service) or OpenTelemetry (vendor-neutral, more setup).
- **Needed to decide:** Whether traces may leave the machine. Structured logging comes first either way.

## Sources

Read as search summaries on 2026-12-25. Read each original before citing it in the paper.

1. NewsAPI pricing: https://newsapi.org/pricing
2. GDELT DOC 2.0 API: https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/
3. OpenSanctions licensing: https://www.opensanctions.org/licensing/ and https://www.opensanctions.org/docs/commercial/exemption/
4. GLEIF open data: https://gleif.org/en/about/open-data
5. OpenSanctions Pairs paper: https://arxiv.org/abs/2603.11051
6. OpenSanctions pairs documentation: https://www.opensanctions.org/docs/opensource/pairs/ (read in full)
7. Critical Model Lifecycle Dependency for Scientific Progress (preprint): https://arxiv.org/pdf/2611.37612
8. An Agentic LLM Framework for Adverse Media Screening in AML Compliance: https://arxiv.org/abs/2602.23373 (abstract and scoring sections read)
9. Copies Are Not Confirmations: https://arxiv.org/abs/2611.09203 (abstract and limitations read)
10. Entity Matching using Decision Models: https://arxiv.org/abs/2610.34626 (abstract read)
11. Can Open LLMs Clear Sanctions-Screening Alerts?: https://arxiv.org/abs/2611.28914 (abstract read)
12. SESAMm, Forty Articles, One Controversy: https://www.sesamm.com/blog/forty-articles-one-controversy-the-data-behind-better-esg-monitoring (search summary)
13. Webz.io free news datasets and terms of use: https://github.com/Webhose/free-news-datasets (summary of the terms read, not the full legal text)
14. llama.cpp releases: https://github.com/ggml-org/llama.cpp/releases (file list read)
