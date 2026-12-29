# 002: Code computes the risk score, not a language model

**Status:** Accepted on 2026-12-25 (D-008).

**Context.** A compliance score must be explainable and repeatable.

**Decision.** A language model only extracts structured signals from text. Fixed code turns incidents into a score.

**Alternatives.** Letting a model give the score. In our tests, review decisions changed in up to 20 of 30 cases when the same articles were read in 10 different orders, and one hidden sentence made both models drop almost every score (`docs/RESULTS_LOG.md`, sections 4.5 and 4.6).

**Consequences.** Every point can be traced to an incident. Mistakes in extraction and grouping still reach the score and must be measured.
