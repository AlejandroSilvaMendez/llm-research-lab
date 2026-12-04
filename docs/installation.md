# Installation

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
