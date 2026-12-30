"""The answers a news label sheet allows, and the rules that tie them together.

The rules are explained to the labellers in eval/annotation/news_incidents.md. They only find
answers that contradict each other: a row without a slip can still be wrong.
"""

from collections.abc import Sequence

ABOUT = ("yes", "mentioned", "other_company")
INCIDENT = ("same", "different", "not_sure", "skip")
# From the earliest stage to the latest, then "none".
STAGES = ("allegation", "investigation", "charge", "penalty", "cleared", "none")
RELATION = ("copy", "rewrite", "independent", "follow_up", "not_sure", "skip")

QUESTIONS = {
    "Q1 A": ABOUT,
    "Q1 B": ABOUT,
    "Q2": INCIDENT,
    "Q3 A": STAGES,
    "Q3 B": STAGES,
    "Q4": RELATION,
}

Q2_MUST_SKIP = "A Q1 answer is not yes, so Q2 must be skip"
Q2_CANNOT_SKIP = "Both Q1 answers are yes, so Q2 cannot be skip"
Q2_NOT_SURE = "A Q3 stage is none, so Q2 must be not_sure"
Q4_MUST_SKIP = "Q2 is not same, so Q4 must be skip"
Q4_CANNOT_SKIP = "Q2 is same, so Q4 cannot be skip"
Q4_FOLLOW_UP = "B reports a later stage, so Q4 must be follow_up"
MISSING = "Answers missing: "
COMPLETE = "Complete"


def rule_slip(answers: Sequence[str]) -> str:
    """The first broken rule in one row, "Complete" if there is none, or "" for an empty row.

    `answers` follow the order of `QUESTIONS`; an unanswered question is an empty string.
    """
    if len(answers) != len(QUESTIONS):
        raise ValueError(f"a row has {len(QUESTIONS)} answers, not {len(answers)}")
    if not any(answers):
        return ""
    for answer, allowed in zip(answers, QUESTIONS.values(), strict=True):
        if answer and answer not in allowed:
            return f"Not in the list: {answer}"
    about, incident, stages, relation = answers[:2], answers[2], answers[3:5], answers[5]
    if any(answer not in ("", "yes") for answer in about) and incident not in ("", "skip"):
        return Q2_MUST_SKIP
    if all(answer == "yes" for answer in about) and incident == "skip":
        return Q2_CANNOT_SKIP
    if "none" in stages and incident in ("same", "different"):
        return Q2_NOT_SURE
    if incident not in ("", "same") and relation not in ("", "skip"):
        return Q4_MUST_SKIP
    if incident == "same" and relation == "skip":
        return Q4_CANNOT_SKIP
    later = "" not in stages and STAGES.index(stages[1]) > STAGES.index(stages[0])
    if incident == "same" and relation not in ("", "follow_up") and later:
        return Q4_FOLLOW_UP
    missing = sum(not answer for answer in answers)
    return f"{MISSING}{missing}" if missing else COMPLETE
