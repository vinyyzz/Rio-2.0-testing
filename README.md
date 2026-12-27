# Benchmarking Retrieval for Scientific-Paper QA

How much supporting evidence reaches a question-answering model, and how often does its answer match a human reference? This project compares search methods on the same questions, records which passage spans fit in the prompt, and checks the resulting answers.

## Recorded coverage

| Study | Papers | Questions | Settings |
| --- | ---: | ---: | ---: |
| Development | 50 | 166 | — |
| Held-out retrieval | 125 | 438 | 8 |
| Answer pilot, a subset of the held-out papers | 25 | 72 | 17 |

The [method table](results/methods.csv) and [paired comparisons](results/comparisons.csv) contain aggregate results. The answer pilot covers 1,224 trials. The other 100 held-out papers await answer generation.

## Quick start

Use Python 3.12. The teaching example needs only the standard library.

```sh
python3 trace_question.py
```

For the full environment, install the pinned requirements in a virtual environment. See [the implementation guide](IMPLEMENTATION.md) for dataset setup and execution order. The QASPER source archives, human-review records, raw experiment checkpoints, model weights and local environments are excluded. Tests that exercise saved runs and dashboard views require the corresponding local fixtures.

## Source map

| Area | Entry points |
| --- | --- |
| Corpus and scoring | [benchmark.py](benchmark.py), [evaluate.py](evaluate.py) |
| Controlled retrieval | [retrieval.py](retrieval.py), [embeddings.py](embeddings.py), [experiment.py](experiment.py) |
| Answer generation and checks | [benchmark_run.py](benchmark_run.py), [verify_claims.py](verify_claims.py) |
| Extended study | [colab_search.py](colab_search.py), [colab_run.py](colab_run.py), [notebook](output/colab/Rio-Step-7-Qwen-7B.ipynb) |
| Review | [dashboard.py](dashboard.py), [pilot_ui.py](pilot_ui.py), [tests](tests/) |

The Streamlit dashboard reads saved checkpoints. It requires the frozen benchmark and local run files. The notebook uses a GPU and stores checkpoints in the user's own Google Drive. Review it before running.

The benchmark uses [QASPER](https://aclanthology.org/2021.naacl-main.365/) by Dasigi et al. (2021).
