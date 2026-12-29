# 003: Frozen splits and one fresh test

**Status:** Accepted (D-015, D-020, D-021, D-032).

**Context.** Results are only trustworthy if the test data did not shape the method. The `pairs_v2` test split was used in three weeks.

**Decision.** Splits are made by company cluster and locked by checksum. `final_v1` holds 3,344 unused pairs. `compare_matchers.py` opens it once, from committed code, and records the state of the code, settings, locked packages and model weights (`kyc.evaluation.seal`). Afterwards it only repeats the result for exactly that state.

**Alternatives.** Reusing the old test split. Cross-validation (would mix companies the models have seen).

**Consequences.** `final_v1` has fresh pairs but mostly known companies: 2,416 of its 3,344 pairs involve a company from the old test split. No method was trained on them, but the old test results are known. There is no second fresh test from this dataset: every unused labelled non-match of the test partition is in it.
