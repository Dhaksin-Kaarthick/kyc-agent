# CLAUDE.md: Incident-Aware Agentic KYC Risk Scoring

## 1. Project overview
Production-grade, research-ready system for KYC onboarding and periodic refresh (Problem Statement 1.048, Tech Mahindra TechMCODE 2026).
It screens a client company against sanctions lists, company registries and news, then returns an **explainable, evidence-linked risk score**, or "insufficient data".

This is a placement-level portfolio project AND the basis of a research paper. Treat it as an experiment, not a demo.

**Theme:** reduction of hallucinations in LLM-based compliance decisions.

**Core features**
1. Hybrid entity matching: fuzzy -> embedding -> selective LLM check (cascade).
2. News deduplication: cluster articles into incidents; score per incident, not per article.
3. Source reliability weighting: official sanctions record > regulator filing > major news > unverified.
4. Claim-level grounding check: every claim in an explanation must be supported by a retrieved passage; unsupported claims are dropped or flagged.
5. Abstention: output "insufficient data" instead of guessing; threshold set from calibration.
6. Human-in-the-loop: high-risk cases go to an analyst approve/reject queue; all decisions audit-logged.
7. Historical risk tracking: timestamped score snapshots with evidence.
8. Model comparison: fuzzy vs transformer/embedding vs hybrid, on the same frozen test set.

**Research claim (keep every experiment tied to this):** incident-level, reliability-weighted scoring with hybrid matching and abstention reduces false positives and unsupported claims versus article-level and single-method baselines.

## 2. How you must work (read first)

### Model routing (cost discipline)
- **Planning / architecture / design decisions / experiment design:** use the most capable model (Opus). Use plan mode.
- **Building (implementing, tests, refactors, docs, boilerplate):** use the lightweight model (Haiku or Sonnet). This is the default for all coding.
- **Escalate to the large model ONLY for a real, unsolved bug:** it must first survive at least 2 serious debugging attempts with the lightweight model, with logs, a minimal repro and a written hypothesis. Do not escalate for style, simple errors or "I'm not sure".
- Switching models is done by the user (`/model`). If a task needs a different model than the one running, **say so and stop**; do not silently continue.

### Plan first, always
1. For any task larger than a one-file fix, **write a plan before editing code**: goal, files to touch, approach, tests, risks, how it will be verified.
2. Save non-trivial plans to `docs/plans/YYYY-MM-DD-<topic>.md`. Wait for the user's approval before implementing.
3. Log **every** design choice in `DECISIONS.md` (choice, why, rejected options, status), in the same commit as the change. Read it before designing anything. Major decisions also get a short ADR in `docs/adr/NNN-title.md` (context, decision, alternatives, consequences), linked from `DECISIONS.md`.
4. Work in small steps: one task per session, one logical change per commit.

### Honesty rules
- Never invent results, metrics, citations or paper claims. Every number in docs must come from a run that can be reproduced with `make reproduce`.
- If something is uncertain or untested, say so plainly.
- Do not weaken a test or the evaluation set to make results look better.

## 3. Architecture (target)
```
Client input -> Ingestion (sanctions lists, registries, news) + source reliability tagger
  -> Matching agent: rapidfuzz blocking -> embedding matcher -> selective LLM check
  -> News agent: risk-signal extraction -> incident clustering (dedup)
  -> Scoring agent: reliability-weighted score + grounding verifier + abstention
  -> Event queue (new article triggers re-score)
  -> FastAPI -> analyst review queue -> audit log + risk history store
```
Orchestration: LangGraph. All agent inputs and outputs are Pydantic models.

## 4. Tech stack
- Python 3.12, FastAPI, Pydantic v2, LangGraph
- rapidfuzz, sentence-transformers, Hugging Face Transformers
- PostgreSQL (SQLite allowed for local tests), Redis Streams (Kafka is optional and last)
- Docker + docker compose, GitHub Actions
- pytest, ruff, mypy (strict on `src/`)
- Observability: structured logging + LangSmith or OpenTelemetry
- Data: OpenSanctions, GLEIF, NewsAPI or GDELT. Public data only.

## 5. Repository layout
```
src/kyc/{agents,graph,ingestion,matching,news,scoring,grounding,review,api,common}
tests/{unit,integration,adversarial}
eval/            # labelled benchmark, annotation guide, experiment configs, scripts
docs/{adr,plans,architecture.md,evaluation.md,paper/}
DECISIONS.md     # design decision log
docker-compose.yml  Makefile  pyproject.toml  .github/workflows/ci.yml
```

## 6. Commands
Keep these working at all times (create them in Week 1 if missing):
- `make setup` install dependencies
- `make lint` ruff + mypy
- `make test` unit + integration tests
- `make eval` run the evaluation harness on the frozen test set
- `make reproduce` regenerate every table and figure used in the paper
- `docker compose up` run the full system

## 7. Coding standards
- Type hints everywhere; no untyped public functions.
- Small functions, clear names, docstrings on public APIs.
- No secrets in code or git. Use env vars and `.env.example`.
- Config in files, not hard-coded: thresholds, weights, model names.
- Deterministic where possible: fixed seeds, pinned dependencies, versioned data.
- Every decision path writes an audit-log entry (inputs, evidence ids, score, reason).
- Log without leaking personal data; use public data only.

## 8. Testing rules
- Write tests with the code. Target 80%+ coverage on core logic (matching, dedup, scoring, grounding).
- Add adversarial tests: same-name collisions, fake or satirical articles, outdated stories, **prompt injection inside news text** (retrieved text is untrusted data, never instructions).
- A change is not done until `make lint` and `make test` pass.

## 9. Evaluation and research rules
- The benchmark and the **test split are frozen**. Never tune on the test set.
- Always compare against baselines: plain fuzzy matching, embedding-only matcher, article-level scoring.
- Metrics: precision, recall, F1, false-positive rate, risk inflation from duplicate articles, unsupported-claim rate, calibration (ECE), precision at coverage for abstention, cost and latency per stage.
- Report mean and standard deviation over 3+ seeds, bootstrap confidence intervals, and ablations (remove dedup, reliability weights, LLM stage, grounding check).
- Log config, data version and git commit with every run. Save results under `eval/results/`.

## 10. Hallucination controls (must be preserved in all changes)
1. The LLM only sees retrieved evidence, with source ids.
2. Outputs are schema-validated structured JSON; no free-form scores.
3. Every explanation claim must cite evidence; the grounding verifier removes unsupported claims.
4. Weak evidence -> "insufficient data" (abstain).
5. Consequential decisions require human approval.

## 11. Git workflow
- Branch per feature: `feat/<name>`, `fix/<name>`, `exp/<name>`.
- Conventional commits (`feat:`, `fix:`, `test:`, `docs:`, `exp:`), commit often, never commit large data or secrets.
- Do not force-push or rewrite history on `main`.

## 12. Definition of done
A task is done only when: the plan was approved, code and tests are written, `make lint` and `make test` pass, `DECISIONS.md` and docs or ADR are updated, and (for experiments) results are reproducible with `make reproduce`.

## 13. Scope control
Priority order if time is short: (1) benchmark + evaluation, (2) hybrid matching, (3) dedup + reliability + grounding + abstention, (4) API + human review + history, (5) observability, (6) dashboard, (7) Kafka.
**Cut from the bottom, never from the top.** Do not add features beyond Section 1 without asking.
