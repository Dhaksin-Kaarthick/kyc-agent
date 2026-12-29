# Architecture

What exists today, and what is planned. The target design is in `CLAUDE.md`, section 3.

```
OpenSanctions pairs ─► ingestion ─► frozen splits ─► matchers ─► evaluation ─► tables
                                                      │ fuzzy (with or without legal words)
                                                      │ embedding (fine-tuned LaBSE)
                                                      └ combined (name scores + number + country)
Webz.io news ─► ingestion ─► test cases ─► baseline scorers ─► go/no-go check
```

| Package | Built | Role |
|---|---|---|
| `kyc.common` | yes | Shared records; client for a local language model |
| `kyc.ingestion` | partly | OpenSanctions pairs and Webz.io news. GLEIF and live news are not built |
| `kyc.matching` | partly | Fuzzy, embedding and combined matchers. The language-model stage is not built |
| `kyc.news` | partly | Copy removal only. Incident grouping is not built |
| `kyc.scoring` | baselines only | Simple scorers used in the Week 3 check. Our own score is not built |
| `kyc.evaluation` | yes | Splits, metrics, comparisons, checks |
| `kyc.grounding`, `kyc.review`, `kyc.api`, `kyc.graph`, `kyc.agents` | no | Later weeks |

**Rules that hold everywhere:** matchers never receive labels or source ids; article text is untrusted data; a language model has no tools and can only return a fixed schema; missing evidence is never scored as zero risk; every result records its settings and commit.

There is no `docker-compose.yml` yet, because no service exists to run.
