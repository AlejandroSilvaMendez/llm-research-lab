# Installation

## Install the package

Use Python 3.12 and install the verified wheel from the GitHub release.

```bash
python3.12 -m venv .venv-llm
. .venv-llm/bin/activate
python -m pip install 'https://github.com/AlejandroSilvaMendez/llm-research-lab/releases/download/v0.1.0/llm_research_lab-0.1.0-py3-none-any.whl'
python -m llm_lab.data --help
python -m llm_lab.tokenizer --help
```

The base install provides the data and tokenizer components. For decoder, inference, training, and evaluation modules on CPU, install the CPU PyTorch wheel and the package's `model` extra:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu'
python -m pip install 'llm-research-lab[model] @ https://github.com/AlejandroSilvaMendez/llm-research-lab/releases/download/v0.1.0/llm_research_lab-0.1.0-py3-none-any.whl'
python -m llm_lab.inference --help
```

The wheel includes the local inference interface. An inference session still requires an authorized local checkpoint and tokenizer supplied by the operator. The published package contains no weights, corpora, research checkpoints, or reserved evaluation inputs. Repository-centered workflows that use fixed configuration paths and Git provenance run from a source checkout.

## CPU contributor environment

Use Python 3.12.x, Git, and a shell on Linux or Ubuntu under WSL. Install in a separate checkout or virtual environment when a laboratory run is active. Run the following commands from the repository root.

```bash
python3.12 -m venv .venv-ci
. .venv-ci/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu'
python -m pip install -r configs/environment/ci-cpu.txt
export PYTHONPATH="$PWD/src"
python -m pip check
```

The installation step downloads Python wheels. The checks and [examples](examples.md) run with synthetic fixtures and require no network, model weights, or corpus. To run the checks used by CI:

```bash
python -m ruff check .
python -m pytest -q
python -m unittest discover -s scripts/data
```

Keep the CPU environment separate from the laboratory's existing WSL and ROCm environments. See the [environment strategy](06_environment_strategy.md) and [data engine guide](data-engine.md) for host-specific provenance, storage, and acquisition requirements.
