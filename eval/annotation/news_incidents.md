# How to label news article pairs

You read two short articles about a company and answer four questions. No experience is needed.
Everything in the examples below is invented.

## Four rules

1. Use only what the articles say. Do not use what you already know, and do not look anything up.
2. Work alone. Do not talk about your answers until both people have finished.
3. "Not sure" is a real answer. Use it when the articles do not say enough. Do not guess.
4. If something was hard, write a few words in `notes`.

## The `skip` rule

Some questions make no sense after an earlier answer. Then write `skip`:

- **Q1 is not `yes` for both articles:** Q2 is `skip` and Q4 is `skip`.
- **Q2 is not `same`:** Q4 is `skip`.

Always answer Q1 and Q3.

## The four questions

### Q1. Is each article really about our company?

Our company is the name in the Company column. Answer once for article A and once for article B.

| Answer | When |
|---|---|
| `yes` | The company, its boss or its staff are a main subject of the story |
| `mentioned` | The name appears, but the story is about something else |
| `other_company` | A different business with the same or a similar name |

**Test for `mentioned`:** take the company out of the story. If the story still makes sense, write
`mentioned`. "Rain stopped the match. Halden Motors had paid for the goalposts" still makes sense
without Halden Motors.

### Q2. Is it the same incident?

**An incident is one company and one underlying wrongdoing.** An accusation, a court case and a fine
for the same wrongdoing are one incident, even years apart.

| Answer | When |
|---|---|
| `same` | You can point to words showing it is the same wrongdoing |
| `different` | You can point to words showing a separate act: another kind of wrongdoing, another place or another time |
| `not_sure` | The words do not tell you |
| `skip` | A Q1 answer is not `yes` |

Both `same` and `different` need proof. Ask: *which words prove it?* If you cannot point to them, write
`not_sure`.

If either article reports no wrongdoing (its Q3 stage is `none`), write `not_sure`: there is nothing
to compare.

### Q3. What stage is each article at?

Answer once for A and once for B. Choose the latest stage the article reports.

| Answer | Meaning |
|---|---|
| `allegation` | Someone accuses the company. No authority has acted yet |
| `investigation` | The authorities are looking into it. A raid or an arrest over the company's conduct counts |
| `charge` | A formal charge or a lawsuit |
| `penalty` | A fine, a conviction (found guilty), a settlement or a ban |
| `cleared` | Found not guilty, or the case was dropped |
| `none` | The article reports no wrongdoing by the company |

- **Convicted means `penalty`.** `cleared` is only for good news for the company.
- **A person is arrested and the article gives no reason:** `none`. Nothing links it to the company's
  conduct.
- **Q1 is `other_company`:** give the stage for the business the article is about.

### Q4. What does article B add to article A?

Article A is always the older one. Answer only when Q2 is `same`.

| Answer | When |
|---|---|
| `copy` | The text is the same or nearly the same |
| `rewrite` | Different words, but B has no new fact. Leaving facts out is still a rewrite |
| `independent` | The same news, but B has its own fact, such as a new witness, number or quote |
| `follow_up` | B reports something that happened later, such as a later stage, a second fine or a ruling |
| `not_sure` | You cannot tell |
| `skip` | Q2 is not `same` |

If B reports a later stage than A in Q3, the answer is `follow_up`. If `follow_up` and `independent`
both seem right, choose `follow_up`.

## Special cases

| Case | What to do |
|---|---|
| A joke or satire about our company | Q1 is `yes`, because the joke is about it. Q3 is `none`, because nothing real is reported. So Q2 is `not_sure`. Write `satire` in `notes` |
| An old story published again | Compare the wrongdoing, not the publishing date |
| Two regulators, one wrongdoing | `same`. Two fines for the same conduct are one incident |
| The same type of problem at another time or place | `different`, if the article makes that clear |
| Several wrongdoings in one article | `same` if any of them matches the other article. List them in `notes` |

## The Check column

The sheet compares your answers in each row and tells you when two of them contradict each other, for
example "Q2 is not same, so Q4 must be skip". Read both articles again before you change anything: the
earlier answer may be the wrong one.

**"Complete" does not mean "right".** The sheet does not know the answers.

## Practice

1. Fill in `practice_2.xlsx` alone. Do not open `practice_2_answers.md` first.
2. Compare with the answers and read the reasons. We wrote the answers ourselves, so they can be
   wrong too. If you still disagree, tell us: the rule may need fixing.

You are ready for the real task when every row says "Complete", each of you has at least 8 of 10 right
on Q2, and you both gave the same Q2 answer on at least 8 of 10.

`practice.xlsx` is the first practice, with 12 easier pairs.

## The real task

1. Each person gets their own copy of the sheet with the same 50 pairs.
2. Both fill it in alone.
3. We calculate how often you agree, using a score called Cohen's kappa, which allows for agreement
   by luck. The main score is on Q2, and `skip` counts as one of its answers. Below 0.7, we improve
   this guide and label again.
4. You then discuss the pairs where you differed and settle on one answer.

We publish links, titles, dates and labels. The article text stays on the project laptop and is never
published, because of copyright.
