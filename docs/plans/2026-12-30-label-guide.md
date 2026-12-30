# Fix the labelling guide and catch slips in the sheet

**Status:** Approved by the project owner on 2026-12-30 ("clear up the rules, make the sheet catch slips, and add a short second practice"). Done the same day; the second practice itself is still to be filled in.

**Goal:** Two people with no experience can label news pairs by the same rules. The first practice showed that they cannot yet.

## What went wrong in the first practice

| Problem | Seen in | Fix |
|---|---|---|
| `skip` was forgotten, so answers contradicted each other | The new checks would have flagged 7 of 12 rows in one sheet and 8 in the other | The sheet checks each row while it is filled in |
| A conviction was called `resolved` by both people | Pair 2 | `resolved` becomes `cleared`; "convicted" is listed under `penalty` |
| The guide did not say what an arrest counts as | Pair 5 | Rule: arrested over the company's conduct is `investigation`; no reason given is `none` |
| `mentioned` was used for main subjects | Pairs 5, 6, 7, 8, 10 | A test: take the name out; does the story still make sense? |
| `different` was used where nothing could be compared | Pairs 5, 8 | Both `same` and `different` need words that prove it; a stage of `none` means `not_sure` |
| `independent` and `follow_up` were mixed up | Pairs 2, 3 | Article A is always the older one; a later stage or second fine in B is `follow_up` |

## Approach

1. `src/kyc/evaluation/labels.py`: the allowed answers and one function that names the first broken rule in a row.
2. `eval/scripts/make_label_sheet.py`: builds a sheet from a CSV of pairs. The Check column holds the same rules as an Excel formula. The real 50-pair sheet can use the same script.
3. Rewrite the guide, rebuild the first practice with the new wording, and add a second practice of 10 new pairs.

**The check must not teach the answers.** It only points out answers that contradict each other. "Complete" does not mean "right".

**Ready for the real task when** (fixed before the second practice): every row is complete, each person has at least 8 of 10 right on Q2, and both give the same Q2 answer on at least 8 of 10.

## Checks

- Unit tests for each rule, and for both answer keys: no key breaks a rule.
- Every possible row, blanks included, is put through Excel once; the formula must give the same message as the Python function.
- Look at the finished sheet in Excel.

## Risks

| Risk | What we do |
|---|---|
| The check raises agreement without better judgement | The rules only settle `skip`, `not_sure` for `none`, and `follow_up` for a later stage. Report how many rows each rule decides |
| 10 pairs are few | The practice decides only whether to start. The real agreement score comes from the 50 pairs |
| The answer key is ours, not an expert's | The guide says so, and asks for objections |
