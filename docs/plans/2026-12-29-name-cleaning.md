# Fix the name cleaning

**Status:** Approved by the project owner on 2026-12-29 ("fix the missed company endings, retrain the AI and rerun the tables"). Done the same day; results in `docs/RESULTS_LOG.md`, section 4.7.

**Goal:** Remove legal forms that the first version misses, without eating into real names, and measure the effect fairly.

## What is wrong (train split only, 44,032 different names)

| Problem | Example | Now becomes | Should become |
|---|---|---|---|
| Missing legal forms | "Yacht Management FZE", "Холдинг Лтд", "ФГУП ЖДН" | kept | removed |
| Forms made of several words | "X S.A. de C.V.", "Beloil Sp. z o.o.", "Société par actions X" | "x de cv", "beloil sp", "par x" | "x", "beloil", "x" |
| Accents and Turkish capitals | "PayPal S.à r.l.", "X ANONİM ŞİRKETİ" | "paypal sàrl", kept | "paypal", "x" |
| A single letter before initials | "Company A B.V.", "Vitamin C S.A." | "abv", "vitamin csa" | "a", "vitamin c" |
| Single letters treated as legal words | "Z Energy LLC" | "energy" | "z energy" |

## Approach

1. Legal forms may have several words. They match on the letters alone, so "S. A.", "S.A." and "SA" are one form.
2. Connecting words ("de", "with", "par") go only when they stand between two legal words.
3. Short forms that can also be names ("SAL", "SE") are kept at the start of a name.
4. Words of four letters or more match with or without accents.
5. **What counts as a legal form:** the legal type of an organisation, in a language that occurs in the train split. Trade words such as "trading", "holding" and "ticaret" stay, because they are part of the name.

## Rules for a fair comparison

- Forms are chosen from the train split and general knowledge. No list or rule is changed after looking at validation scores.
- The AI model is trained again on the new cleaning, with the same settings and seeds. The old models are kept.
- Results are reported whether they go up or down, as "before" (first cleaning) and "after" (this one).
- `final_v1` stays closed (D-032). The constructed cross-script pairs stay the same frozen pairs.

## Files

`src/kyc/matching/{normalise.py,legal_words.txt,training.py}`, `src/kyc/evaluation/cross_negatives.py` and `eval/scripts/build_cross_negatives.py` (rebuild the frozen pairs from their ids, because picking them again would use the new cleaning), `eval/configs/embedding_core.yaml`, tests, D-033, results log.

## Risks

| Risk | What we do |
|---|---|
| Removing more words makes different companies look the same | Reported as false alarms and in the error table |
| A model trained on the old cleaning is used with the new one | The cleaning version is part of the saved training settings, and a mismatch is refused |
