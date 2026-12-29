# Incident-Aware Agentic KYC Risk Scoring

See `CLAUDE.md` for the project brief, `DECISIONS.md` for design choices and `docs/RESULTS_LOG.md` for
results before and after each change.

```
make setup      # install dependencies
make lint       # ruff + mypy
make test       # tests
make reproduce  # rebuild the dataset and the fuzzy result tables

make setup-ml      # also install PyTorch (about 2 GB; needs an NVIDIA GPU)
make reproduce-ml  # select, fine-tune and test the embedding models, then make go-no-go
make go-no-go      # the news checks with local language models (5.7 GB of downloads)
make strengthen    # stronger matchers, compared on validation (preliminary; GPU)
```

Data comes from OpenSanctions (CC BY-NC 4.0, non-commercial use) and the Webz.io free news datasets
(their terms of use apply). Neither is committed.
