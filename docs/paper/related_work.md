# Related work notes

Working notes for the paper, not finished text. **Only abstracts were read unless a note says otherwise. Read each paper in full before citing it.** Searches: 2026-12-25, 2026-12-28.

## Company and entity matching (main topic, D-031)

| Paper | What it does | What it leaves open for us |
|---|---|---|
| [OpenSanctions Pairs](https://arxiv.org/abs/2603.11051) (version 1 read in part; abstract of the December 2026 revision) | 755,540 expert-labelled pairs. The revision reports 85.8% F1 for the production rule-based matcher and 98.1% for the best model, on a 3,000-pair split of all entity types | Its abstract says progress is needed on "deployable-cost and cross-script matching". Version 1 lists no fine-tuned small encoder and no combined cheap rules |
| [Entity Matching using Decision Models](https://arxiv.org/abs/2610.34626) | Cheap decision models and cascades to a large model on eight benchmarks | General benchmarks, not sanctions data |
| [Beyond Scale and Generation](https://arxiv.org/abs/2607.24688) | 1,215 fine-tuning runs across bi-encoders, cross-encoders and generative matchers | We use a bi-encoder; it reports that cross-encoders have a consistent advantage. State this as a limit |
| [AnyMatch](https://arxiv.org/abs/2409.04073) | A small model close to GPT-4 at far lower cost, without target labels | Same message on other data: "small is enough" is not new by itself |
| [Can Open LLMs Clear Sanctions-Screening Alerts?](https://arxiv.org/abs/2611.28914) | Pre-registered test on people and Turkish name variants | People, not companies. A good model for how to report an error found afterwards |
| [Corporate-Family Resolution Is Not a String-Matching Problem](https://arxiv.org/abs/2609.04269) | Shows that links with no shared name cannot be found by matching names | A different task, but its split by name visibility is worth copying |
| [Cross-Border Entity Identification](https://arxiv.org/abs/2507.11086) | Traditional methods against language models on 65 company cases | Very small test |

**What we could claim, if the fresh test confirms it:** on expert-labelled company pairs from sanctions data, removing legal-form words and combining a few cheap signals reaches the accuracy of a fine-tuned multilingual encoder, at a small part of the cost. **What we may not claim:** that rules beat large language models in general, or that nobody has compared cheap and expensive matchers before.

## Company risk from news (system, and fallback topic)

| Topic | Papers |
|---|---|
| The order of the inputs changes the answer | [Does Every Instance Count Equally?](https://arxiv.org/abs/2610.29057), [Equal Ranking Quality, Different Decisions](https://arxiv.org/abs/2608.26762), [Same Evidence, Different Answer](https://arxiv.org/abs/2606.26079), [Input Order in Summarization](https://arxiv.org/abs/2512.02665) |
| Copies counted as evidence | [LLM Aggregators Count Copies](https://arxiv.org/abs/2612.15557), [Copies or Sources?](https://arxiv.org/abs/2610.06192), [Same-Trial Evidence](https://arxiv.org/abs/2610.23721), [Copies Are Not Confirmations](https://arxiv.org/abs/2611.09203) |
| Reading and combining done separately | [Split the Labor](https://arxiv.org/abs/2608.14509), close to our design in D-008 |
| Adverse media scoring | [An Agentic LLM Framework](https://arxiv.org/abs/2602.23373): people, not companies |
| Stability checks in money-laundering triage | [Explainable AML Triage](https://arxiv.org/abs/2604.19755) (14 of 17 pages read): describes reordering transactions; no result for it was found in those pages |
| Company risk from news | [Company Risks from Bloomberg News](https://arxiv.org/abs/2508.10927): 744 labelled articles |

## Searches made

Paper index and web search, English, mostly 2024 to 2026: order sensitivity; adverse media scoring; duplicate evidence; invariance testing in finance; extracting signals and scoring in code; outdated or withdrawn allegations; same-name confusion; incident datasets; uncertainty from entity matching; company matching baselines; cross-script matching; papers citing OpenSanctions Pairs (two found).

**Still to do before writing:** a systematic search with a fixed protocol, repeated just before submission.
