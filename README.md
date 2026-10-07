# attention-is-all-you-face

Biometric identity embeddings with transformers, compared with a convolutional
baseline. See [the assignment](assingment.md) for the project requirements.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) to manage Python, dependencies,
and the virtual environment. On Linux/macOS (or WSL), run:

```bash
bash setup.sh
source .venv/bin/activate
```

The script installs uv locally in `.tools/bin/` if needed, obtains Python 3.12
if it is not installed, creates `.venv`, installs the exact versions from
`uv.lock`, and creates `datasets/`. It does not change your shell profiles.
Downloads require internet access and `curl` when bootstrapping uv. The default
setup uses the CPU-only PyTorch wheels, so it does not download the large CUDA
runtime packages. HTTP downloads use a 120-second timeout and five retries;
override `UV_HTTP_TIMEOUT` or `UV_HTTP_RETRIES` if your connection needs more.

`pyproject.toml` defines dependencies; `uv.lock` locks the resolved versions.
`requirements.txt` is a generated compatibility export. To change dependencies
or run code, use uv (replace `uv` with `.tools/bin/uv` if installed locally):

```bash
uv add PACKAGE
uv run python path/to/script.py
uv export --locked --format requirements-txt --no-hashes --output-file requirements.txt
```

## Repository layout

```text
src/              Python source code
datasets/         Private local data (empty in the shared repository)
pyproject.toml    Project metadata and dependencies
uv.lock           Reproducible dependency versions
.python-version   Python 3.12
requirements.txt  Generated compatibility export
setup.sh          uv bootstrap and environment setup
assingment.md     Assignment and the additional email note
```

Git does not track empty directories, so `setup.sh` recreates `datasets/` on a
fresh clone. There are no placeholder files inside it.

PyTorch uses its default PyPI builds. GPU availability also depends on your
hardware and driver; check it after setup with:

```bash
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

For a specific CUDA/ROCm build, replace the PyTorch source in `pyproject.toml`
following [uv's PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/),
then regenerate the lockfile and requirements export.

## Obtaining data

Contact the project supervisor to obtain the datasets and access instructions.
Store any supplied data locally in `datasets/`. Do not publish, redistribute,
or include datasets in a submission archive. Both `datasets/` and the legacy
`dataset/` path are ignored by Git. Keep the shared repository's dataset
directory empty; `.gitignore` does not exclude data from manually created archives.

## Experiments

Keep implementation code in `src/` and generated results in `outputs/`,
`checkpoints/`, or `runs/` (ignored by Git). Split data by identity into disjoint
training, validation, and test sets; use the test set only for final evaluation.
