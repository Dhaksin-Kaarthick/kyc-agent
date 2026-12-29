# 001: The paper rests on company matching

**Status:** Accepted on 2026-12-29 (D-031). Replaces D-026 as the paper's main contribution.

**Context.** The first plan was a stress test of news-based risk scores. An early check gave no-go, a review found the check imprecise, and a wider search found several 2026 papers on the same effects. Meanwhile an audit showed that our own name-matching baseline was too weak.

**Decision.** The paper asks how much of the accuracy of AI matchers simple, cheap signals can reach on expert-labelled company pairs, and where they fail. The news part of the system is still built.

**Alternatives.** News stability (crowded; needs hand labels). Matching with large hosted models (cost; versions disappear). A new matching model (cannot be trained well on 6 GB).

**Consequences.** Fair, strong baselines matter more than a new method. The result may be that most of the gain needs no AI. Reviewers may ask for more novelty.
