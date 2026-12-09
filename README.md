# Finger-vein identification

The program extracts an identity embedding from a finger-vein scan, finds the closest enrolled finger, and returns its identity and similarity score or reports `unknown`. It can also generate an attention or attribution map. The study compares DeiT-Tiny, SHViT-S1, and ConvNeXt-Femto. See `doc.pdf` for the methodology and results.

## Installation

Use Python 3.12 on Linux or WSL. Run these commands from the extracted `xolexa03/` directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
cd src
```

Run the remaining commands from the extracted `xolexa03/src/` directory unless specified otherwise. The command-line tools also run on CPU. The full training study and A40 benchmark require a CUDA-capable GPU and a compatible CUDA build of PyTorch and torchvision installed in place of their CPU builds.

## Data and trained checkpoints

The complete final study archive contains all 81 trained model checkpoints and all experiment results, including the validation and held-out test reports. [Download the models and results from Google Drive](/path/to/local-study-archive).

Request the SDUMLA-HMT, MMCBNU-6000, FV-USM and THU-FVFDT archives from the BIO project supervisor. Keep the supplied archive names and their internal directory structure. The preparation tool creates the manifest and splits the data by person into training, validation and test sets.

```bash
python scripts/prepare_dataset.py --input /path/to/private/archives --output datasets/prepared
```

If an archive is encrypted, install 7-Zip (`7z` or `7zz`) and set `DATASET_ARCHIVE_PASSWORD` locally before running preparation.

For the identification example, use `best.pt` and `calibration.json` from the same run in the archive. The reproduction workflow below produces both files in `runs/reproduction/runs/<run-id>/` after training and validation evaluation.

## Run identification

The example uses a DeiT checkpoint, two local images, and a validation calibration for the same checkpoint and database. Replace the paths with your own. Use `--database fv_usm` for FV-USM. To enroll more fingers, repeat the `--image` and `--identity` options in matching order.

```bash
python scripts/infer.py enroll --checkpoint /path/to/best.pt \
  --image /path/to/reference.png --identity finger-01 \
  --database fv_usm --gallery runs/demo-gallery.pt

python scripts/infer.py predict --checkpoint /path/to/best.pt \
  --image /path/to/probe.png --gallery runs/demo-gallery.pt \
  --calibration /path/to/calibration.json --output runs/demo-prediction \
  --explanation-dir runs/demo-explanations
```

The prediction directory contains `embeddings.pt` and `predictions.json`. The explanation directory contains PNG overlays and numerical maps. For ConvNeXt, add `--explanation-method score` to generate attribution to the match score.

## Run with Docker or Podman

From the extracted `xolexa03/` directory, build the CPU image. The Python dependencies are installed from `requirements.txt` during the build.

```bash
docker build -t finger-vein .
docker run --rm finger-vein --help
```

Place your local checkpoint and matching calibration (`best.pt`, `calibration.json`) and two separate FV-USM scans (`reference.png`, `probe.png`) in `demo-input/`. The reference must have a known finger identity. Mount this directory read-only, and use a separate directory for the results. The two commands below use the same gallery and checkpoint. Choose new output paths for subsequent runs.

```bash
mkdir -p demo-output
run_inference() {
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v "$PWD/demo-input:/input:ro" -v "$PWD/demo-output:/output:rw" \
    finger-vein "$@"
}

run_inference enroll --checkpoint /input/best.pt \
  --image /input/reference.png --identity finger-01 \
  --database fv_usm --gallery /output/gallery.pt

run_inference predict --checkpoint /input/best.pt \
  --image /input/probe.png --gallery /output/gallery.pt \
  --calibration /input/calibration.json --output /output/prediction \
  --explanation-dir /output/explanations
```

For rootless Podman, replace `docker` with `podman` and add `--userns=keep-id` to the `run` command so the container user can write to `demo-output/`. The inference image uses the CPU. Checkpoints and scans are supplied at runtime and stay in the mounted host directories.

To regenerate the appendix figures in the container from the supplied aggregate report, run the following from the extracted submission directory.

```bash
mkdir -p demo-output/figures
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/src/runs/final-roi-study-2026-11-27/report:/report:ro" \
  -v "$PWD/demo-output/figures:/figures:rw" \
  --entrypoint python finger-vein docs/generate_doc_appendix_figures.py \
  --appendix --report /report --output /figures
```

## Reproduce the results

**Regenerate the quantitative figures from the submitted aggregate results.** The report CSVs under `runs/final-roi-study-2026-11-27/report/` include the held-out metrics used for the tables and figures. This step needs neither the private images nor checkpoints.

```bash
python docs/generate_doc_figures.py --pretraining-only
python docs/generate_doc_appendix_figures.py --appendix
python docs/generate_doc_appendix_figures.py
```

**Regenerate the validation attention example (Figure 4).** Prepare the private data as above and extract the two `best.pt` files from the final study runs `deit_tiny-24dd908a005fe293` and `shvit_s1-1d220c95120c1fa3` (seed 42, fine-tuned, 224 px, 256-dimensional embeddings). The CPU command uses the saved weights and the same MMCBNU-6000 validation probe as the paper. It writes `docs/obrazky/attention-validation.pdf`.

```bash
python docs/generate_doc_figures.py --attention-checkpoints \
  /path/to/deit_tiny-24dd908a005fe293/best.pt \
  /path/to/shvit_s1-1d220c95120c1fa3/best.pt
```

**Repeat training and evaluation.** Prepare the data as above. Use the supplied study manifest and a fresh output directory. The original training used CUDA with two CPU threads and two data loader workers.

```bash
mkdir -p runs
python - <<'PY'
from pathlib import Path
import yaml

spec = yaml.safe_load(Path("configs/studies/finger_vein.yaml").read_text())
spec["overrides"]["runtime"] = {
    "device": "cuda:0",
    "num_threads": 2,
    "num_workers": 2,
    "persistent_workers": True,
    "pin_memory": True,
}
Path("runs/submission-study.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
PY

STUDY=runs/reproduction
python scripts/reproduce_results.py --mode plan --manifest runs/submission-study.yaml --output "$STUDY"
python scripts/reproduce_results.py --mode train --output "$STUDY"
python scripts/reproduce_results.py --mode evaluate --split val --output "$STUDY"
python scripts/reproduce_results.py --mode select --output "$STUDY"
python scripts/reproduce_results.py --mode train --output "$STUDY"
python scripts/reproduce_results.py --mode evaluate --split val --output "$STUDY"
python scripts/reproduce_results.py --mode evaluate --split test --final-test --output "$STUDY"
python scripts/reproduce_results.py --mode benchmark --output "$STUDY" \
  --image /path/to/private/validation-scan.png --device cuda:0 --precision fp32 \
  --warmup 30 --iterations 200 --full-data-only
python scripts/reproduce_results.py --mode report --output "$STUDY"
```

The study uses ImageNet weights for fine-tuning, which are downloaded on first use. The final test reuses the frozen validation calibration. The last command generates CSV tables and evaluation plots in `runs/reproduction/report/`. To plot that report with the documentation scripts, pass `--report runs/reproduction/report`. Latency depends on the hardware and software environment.
