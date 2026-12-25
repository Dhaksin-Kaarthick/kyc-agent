# How to label news article pairs

You read two short articles about a company and answer four questions. No experience is needed.
Everything in the examples below is invented.

## Four rules

1. Use only what the articles say. Do not use what you already know, and do not look anything up.
2. Work alone. Do not talk about your answers until both people have finished.
3. "Not sure" is a real answer. Use it when the articles do not say enough. Do not guess.
4. If something was hard, write a few words in `notes`.

## The four questions

### Q1. Is each article really about our company?

Answer once for article A and once for article B.

| Answer | When |
|---|---|
| `yes` | The company is a main subject of the story |
| `mentioned` | The name appears, but the story is about something else |
| `other_company` | A different business with the same or a similar name |

If either answer is not `yes`, write `skip` for Q2 and Q4. Always answer Q3.

### Q2. Is it the same incident?

**An incident is one company and one underlying wrongdoing.** An accusation, a court case and a fine
for the same wrongdoing are one incident, even years apart.

| Answer | When |
|---|---|
| `same` | You can point to words showing it is the same wrongdoing |
| `different` | The words show it is a separate problem |
| `not_sure` | The words do not tell you |

Before you write `same`, ask: *which words prove it?* If you cannot point to them, write `not_sure`.

If one article reports no wrongdoing at all, write `not_sure`: there is nothing to compare.

### Q3. What stage is each article at?

Answer once for A and once for B. Choose the latest stage the article reports.

| Answer | Meaning |
|---|---|
| `allegation` | Someone accuses the company |
| `investigation` | The authorities are looking into it |
| `charge` | A formal charge or lawsuit |
| `penalty` | A fine, conviction, settlement or ban |
| `resolved` | Cleared, dropped, or the case is closed |
| `none` | No wrongdoing is reported |

### Q4. Did article B get its story from article A, or the other way round?

Answer only when Q2 is `same`. Otherwise write `skip`.

| Answer | When |
|---|---|
| `copy` | The text is the same or nearly the same |
| `rewrite` | Different words, but the same facts, numbers and quotes, and nothing new |
| `independent` | The same news, but it adds its own facts, such as a new witness, number or quote |
| `follow_up` | It reports something that happened later, such as a new stage, a second fine or a ruling |
| `not_sure` | You cannot tell |

If `follow_up` and `independent` both seem right, choose `follow_up`.

## Special cases

- **Satire or jokes:** answer as usual and write `satire` in `notes`.
- **Old story published again:** compare the wrongdoing, not the publishing date.
- **Two regulators, one wrongdoing:** `same`. Two fines for the same conduct are one incident.
- **Same type of problem at another time or place:** `different`, if the article makes that clear.
- **Several wrongdoings in one article:** `same` if any of them matches the other article. List them
  in `notes`.

## Practice

Open `practice.xlsx` and answer the 12 questions **before** you open `practice_answers.md`.
If your answer differs, read the reason. If you still disagree, tell us: the rule may need fixing.

## The real task

1. Each person gets their own copy of the sheet with the same 50 pairs.
2. Both fill it in alone.
3. We calculate how often you agree, using a score called Cohen's kappa, which allows for agreement
   by luck. The main score is on Q2, and `skip` counts as one of its answers. Below 0.7, we improve
   this guide and label again.
4. You then discuss the pairs where you differed and settle on one answer.

We store links, titles, dates and labels. We never store the article text, because of copyright.
