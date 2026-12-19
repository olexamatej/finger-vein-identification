# Finger-vein identification

A FIT BUT research project by Matej Olexa and Dominik Sajko comparing DeiT-Tiny,
SHViT-S1, and ConvNeXt-Femto for finger-vein identification. The pipeline covers
region-of-interest extraction, embedding training, closed- and open-set
evaluation, and attribution analysis. The included
[held-out summary](runs/final-roi-study-2026-11-27/report/summary.csv),
[methodology](docs/metodika.md), and the
[project writeup](https://olexamatej.github.io/blogs/finger-vein-recognition.html)
describe the study.

## Run locally

Use Python 3.12 from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python scripts/infer.py --help
python scripts/reproduce_results.py --help
```

Inference requires authorized local scans, a matching checkpoint and its
calibration. Full reproduction requires access to the four study datasets and a
CUDA-capable GPU. The repository includes code, configurations and aggregate
results. Obtain the data and weights through the project collaborators and
respect the dataset providers' access terms.
