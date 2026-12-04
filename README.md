# LLM Research Lab

LLM Research Lab is a local research codebase for building and evaluating small language models from randomly initialized weights. It makes corpus provenance, tokenizer behavior, checkpoint recovery, and held-out evaluation inspectable at each stage.

## What is here

- **Data processing** with revision-pinned inputs, provenance and license records, filtering, deduplication, and reproducible split manifests.
- **Tokenization and modeling** with byte-level BPE and a compact PyTorch decoder with rotary position embeddings and tied input and output weights.
- **Training and evaluation tooling** for reproducible configuration, checkpointing, inference, and explicit separation of held-out data.

The first experimental model, **GEN-00**, has approximately 6.9 million parameters. A documented local run completed 6,000 pretraining steps. Held-out evaluation measured 3.450 nats per target, and qualitative outputs included repetition and factual errors. The measurements describe a research prototype. [Training report](docs/reports/phase-06.md) · [Evaluation report](docs/reports/phase-07.md)

## Quick start

Install the published v0.1.0 wheel in an isolated Python 3.12 environment on Linux or WSL.

```bash
python3.12 -m venv .venv-llm
. .venv-llm/bin/activate
python -m pip install 'https://github.com/AlejandroSilvaMendez/llm-research-lab/releases/download/v0.1.0/llm_research_lab-0.1.0-py3-none-any.whl'
python -m llm_lab.tokenizer --help
```

The base package provides the data and tokenizer tools. The [installation guide](docs/installation.md) covers the optional PyTorch CPU setup and the source-checkout contributor workflow. The [offline examples](docs/examples.md) use hand-written tokenizer fixtures and a synthetic decoder input. [Release downloads and checksums](https://github.com/AlejandroSilvaMendez/llm-research-lab/releases/tag/v0.1.0)

The repository contains source code, configurations, and selected research reports. Corpus downloads, held-out examples, local caches, and model checkpoints are stored separately. See [Data governance](docs/07_data_governance.md) for asset-specific terms and [the project status](PROJECT_STATUS.md) for current experiments.

## Project guides

| Guide | Scope |
| --- | --- |
| [Installation](docs/installation.md) | Isolated CPU setup and local checks |
| [Examples](docs/examples.md) | Offline tokenizer round-trip and decoder inference |
| [Data engine](docs/data-engine.md) | Corpus workflow and local acquisition controls |
| [Model and training](docs/model.md) | Architecture, model contract, and research workflow |
| [Roadmap](ROADMAP.md) | Phase history and research gates |

## Contributing and licensing

Read [Contributing](CONTRIBUTING.md), the [Code of Conduct](CODE_OF_CONDUCT.md), and the [Security Policy](SECURITY.md). Project-owned source code and documentation are licensed under [Apache 2.0](LICENSE). The [NOTICE](NOTICE) describes the scope and third-party attributions.
