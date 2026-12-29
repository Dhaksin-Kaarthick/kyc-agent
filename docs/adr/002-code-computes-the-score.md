# 002: Code computes the risk score, not a language model

**Status:** Accepted on 2026-12-25 (D-008).

**Context.** A compliance score must be explainable and repeatable.

**Decision.** A language model only extracts structured signals from text. Fixed code turns incidents into a score.

**Alternatives.** Letting a model give the score. Our Week 3 check (exploratory) saw review decisions change in 5 to 15 of 30 cases when the same articles were reordered.

**Consequences.** Every point can be traced to an incident. Mistakes in extraction and grouping still reach the score and must be measured.
