# MetaCentrum Execution Plan — Full 81-Run Finger-Vein Study (2 Models / GPU Job)

This runbook is for executing the complete, locked 81-run study on MetaCentrum from `origin/master` (commit `a2efe85` or later, which enforces full node-local `$SCRATCHDIR` compute + stage-out in all PBS scripts).

> **Mandatory `$SCRATCHDIR` Policy:** Read [`jobs/README.md`](README.md#mandatory-scratchdir-compute-policy-do-not-compute-on-storagebrno2) and [`AGENTS.md`](../AGENTS.md) before submitting any job. Never compute, write per-epoch checkpoints, or stream logs directly on `/path/to/storage`. All bundled PBS scripts (`jobs/experiments-pair.pbs`, `jobs/experiments.pbs`, `jobs/train.pbs`, `jobs/evaluate.pbs`) stage inputs and checkpoints into `$SCRATCHDIR`, `cd "$SCRATCHDIR"`, sync finished artifacts back to `/storage` once on exit via trap, and call `clean_scratch`. Always request `scratch_local=10gb` for training/paired GPU jobs (`6gb` for single-run evaluation).
>
> **Study history note:** The pre-ROI MetaCentrum wave in `runs/studies/finger-vein-2026-final` (54/75 runs trained, 17/75 validated; see `runs/final-2026-control/`) was cancelled before completion to adopt the full `$SCRATCHDIR` PBS policy and ROI standardization on raw `finger_vein_database` captures. Preserve `runs/studies/finger-vein-2026-final` as a pre-ROI baseline and launch the next full wave in a fresh study directory (e.g., `runs/studies/finger-vein-2026-roi`).

## Locked Scientific & Training Configuration (Already on `master`)

- **Preprocessing (`configs/base.yaml` + ROI presets):** `orientation: horizontal` (all 4 DBs horizontal), `intensity: none` (`local_norm` off, validated by A/B), mild augmentation (`rotation_degrees: 5.0`, `translation_fraction: 0.05`, `brightness: 0.05`, `contrast: 0.0`). Default `roi` is `null`; for an ROI-standardized study on raw `finger_vein_database` captures (`only_views: [raw]`), add **Fix 1** (`configs/preprocessing/lee_mask_deskewed.yaml` — deskewed inscribed Lee ROI, winner of `runs/rtx6000-scratch-roi` wave 1) or **Fix 2** (`configs/preprocessing/roi_table.yaml` — SHA-256-verified offline SAM/morph ROI table) under `overrides.preprocessing` in the study YAML before `--mode plan`.
- **Protocols (`configs/base.yaml`):** Person-disjoint splits (`datasets/prepared/manifest.csv` unchanged), `fv_usm` (`1st_session -> 2nd_session`), `thu` (`Train -> Test`), primary `target_fmr: 0.01` + secondary `extra_target_fmrs: [0.001]` (see [`docs/fmr.md`](../docs/fmr.md)), disjoint validation selection/calibration (`validation_calibration_fraction: 0.5`).
- **Training (`configs/base.yaml` + `configs/experiments/shvit_s1.yaml`):**
  - `max_epochs: 300`, `warmup_epochs: 10`, `triplet_warmup_epochs: 15`, `lr_scheduler: cosine`, `min_lr_ratio: 0.01`
  - `no_weight_decay_1d: true`, `batch_mixing: mixed_databases`, `scratch_drop_path_rate: 0.1`
  - `backbone_lr: 0.0001` (`0.00025` for `shvit_s1`), `head_lr: 0.0005`, `scratch_lr: 0.0008`
  - Per-epoch validation logs `fnmr`, `fmr`, `eer`, and `rank1`.
- **Study Matrix (`configs/studies/finger_vein.yaml`):**
  - **75 ready runs:** 54 core + 9 resolution (`288 px`) + 9 `convnext_matched` (scratch) + 3 `deit_patch8` (`224 px`, 784 tokens).
  - **6 pending width runs (`d=128, 512`):** added by `--mode select` after validation finishes on the initial 75 runs (**81 runs total**).
  - **18 occlusion analyses** + **9 explanation-deletion analyses** (both `closed` and `open`).

---

## Step 0: Sync Checkout & Verify Environment on MetaCentrum

```bash
ssh xsajko01@skirit.metacentrum.cz
cd /path/to/storage   # or create a fresh checkout on /storage
git fetch origin && git checkout master && git pull --ff-only origin master
git log -n 3 --oneline   # verify >= 701d366 and jobs/experiments-pair.pbs exists
klist                    # refresh Kerberos ticket with kinit if needed
```

Verify `.venv-cuda` (PyTorch CUDA + `timm` + `scipy` + `matplotlib` + `yaml`), cached Hugging Face weights (`.cache/huggingface`), and `datasets/prepared/manifest.csv` are present. Do **not** overwrite the archived old study directory; use a brand-new study directory:

```bash
STUDY=runs/studies/finger-vein-2026-final
JOB_PYTHON=$PWD/.venv-cuda/bin/python
```

### Step 0b: Pre-Cache & Offline-Verify All 3 ImageNet Checkpoints (MANDATORY!)

To prevent Hugging Face HTTP 429 rate limits, missing compute-node internet, or parallel cache-write races when 2 models start on 1 GPU, **pre-download and verify all 3 pinned ImageNet models on the login node BEFORE submitting any PBS job**:

```bash
export HF_HOME="$PWD/.cache/huggingface"
mkdir -p "$HF_HOME"

# 1. Download all 3 pinned ImageNet models + patch-8 adaptation inputs into shared HF_HOME
"$JOB_PYTHON" - <<'PY'
from src.config import load_config
from src.models import build_model

for path in (
    "configs/experiments/deit_tiny.yaml",
    "configs/experiments/shvit_s1.yaml",
    "configs/experiments/convnext_femto.yaml",
):
    cfg = load_config(path)
    m = build_model(cfg["model"], preprocessing=cfg["preprocessing"])
    print("CACHED:", cfg["model"]["name"], "rev=", m.checkpoint_revision)
PY

# 2. Verify 100% offline loading (including deit_patch8 bilinear transfer)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$JOB_PYTHON" - <<'PY'
from src.config import load_config
from src.models import build_model

for path, overlays in (
    ("configs/experiments/deit_tiny.yaml", []),
    ("configs/experiments/deit_tiny.yaml", ["configs/ablations/deit_patch8.yaml"]),
    ("configs/experiments/shvit_s1.yaml", []),
    ("configs/experiments/convnext_femto.yaml", []),
):
    cfg = load_config(path, {"model": {"initialization": "imagenet"}}, overlays=overlays)
    m = build_model(cfg["model"], preprocessing=cfg["preprocessing"])
    print("OFFLINE OK:", cfg["model"]["name"], "patch=", cfg["model"]["kwargs"].get("patch_size"), "rev=", m.checkpoint_revision)
PY
```

`jobs/experiments-pair.pbs` defaults to `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` so compute nodes never touch the network for weights. Also pass `HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,HF_HOME=$PWD/.cache/huggingface` to `jobs/experiments.pbs` submissions!

---

## Step 1: Create CUDA Study Manifest & Run `plan` (CPU)

Generate `runs/meta-study-final.yaml` from `configs/studies/finger_vein.yaml` adding CUDA runtime settings sized for **2 concurrent runs per 8-CPU / 1-GPU job** (`num_threads: 2`, `num_workers: 2`, `persistent_workers: true`, `pin_memory: true`):

```bash
python3 - <<'PY'
import yaml
from pathlib import Path

spec = yaml.safe_load(Path("configs/studies/finger_vein.yaml").read_text())
spec.setdefault("overrides", {}).setdefault("runtime", {}).update({
    "device": "cuda:0",
    "num_threads": 2,
    "num_workers": 2,
    "persistent_workers": True,
    "pin_memory": True,
})
Path("runs/meta-study-final.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
print("Wrote runs/meta-study-final.yaml")
PY

qsub -l select=1:ncpus=4:mem=8gb:scratch_local=2gb \
     -l walltime="$(bash jobs/walltime.sh 00:20:00)" \
     -N vein-plan \
     -v "JOB_MODE=plan,JOB_MANIFEST=runs/meta-study-final.yaml,JOB_OUTPUT=$STUDY,JOB_PYTHON=$JOB_PYTHON" \
     jobs/experiments.pbs
```

Verify `$STUDY/study.json` exists and reports **75 ready runs + 6 pending embedding runs**.

---

## Step 2: Train Initial 75 Runs (2 Models per GPU Job via `jobs/experiments-pair.pbs`)

Observed pilot speeds at `100% / 224 px` are `6–12 s/epoch` (~30–60 min for 300 epochs single-run; ~45–95 min when 2 models share 1 GPU).

### Smart Pairing & Resource Buckets
Group the 75 runs from `$STUDY/study.json` by cost so paired workers finish together without OOM:

| Bucket | Runs | Packing | PBS select | Walltime (`JOB_MAX_WALL_HOURS`) |
| --- | ---: | --- | --- | --- |
| `25% / 224 px` (all models) | 21 | **2 / GPU** (11 jobs) | `ncpus=8:mem=24gb:ngpus=1:gpu_mem=16gb:gpu_cap=compute_75:scratch_local=10gb` | `03:30:00` (`2.8`) |
| `50% / 224 px` (all models) | 21 | **2 / GPU** (11 jobs) | `ncpus=8:mem=24gb:ngpus=1:gpu_mem=16gb:gpu_cap=compute_75:scratch_local=10gb` | `05:00:00` (`4.0`) |
| `100% / 224 px` (core + matched) | 21 | **2 / GPU** (11 jobs) | `ncpus=8:mem=24gb:ngpus=1:gpu_mem=16gb:gpu_cap=compute_75:scratch_local=10gb` | `07:30:00` (`6.0`) |
| `100% / 288 px` (resolution) | 9 | **2 / GPU** (5 jobs) | `ncpus=8:mem=24gb:ngpus=1:gpu_mem=24gb:gpu_cap=compute_75:scratch_local=10gb` | `12:00:00` (`9.6`) |
| `deit_patch8` (`100% / 224 px`, 784 tokens) | 3 | **1 / GPU** (3 jobs) | `ncpus=4:mem=24gb:ngpus=1:gpu_mem=24gb:gpu_cap=compute_75:scratch_local=10gb` | `09:00:00` (`7.2`) |

> **Why `deit_patch8` is 1 per GPU:** 784-token self-attention uses roughly 4× the attention activation memory of 196-token models; running each seed solo on a `>=24 GB` GPU avoids OOM completely. All other 72 runs safely run **2 per GPU** with `gpu_mem=16gb` (224 px) or `24gb` (288 px).

### Chaining Subsequent Phases Automatically (`-W depend=afterok:...`)

To avoid idle gaps between phases, chain dependent PBS jobs automatically with `-W depend=afterok:<id1>:<id2>:...`:
1. Chain **Step 3 (val evaluation pairs)** directly onto each corresponding **Step 2 (training pair)** job ID (`-W depend=afterok:$train_job_id`) so validation starts immediately after each pair finishes!
2. Chain **Step 4 (`--mode select`)** onto all 75 validation job IDs (`-W depend=afterok:${val_ids[*]}`).
3. After `select` produces `$STUDY/embedding-selection.json`, submit the **6 embedding-width runs** (3 train pairs) with their **3 validation pairs** chained via `afterok`, plus **Step 6 (matched single-GPU benchmark)** and **Step 7 (pre-test report)**.
4. Once `warnings.json == []` is confirmed, submit **Step 8 (`--mode evaluate --split test --final-test`)** with **Step 9 (final `--mode report`)** chained directly via `-W depend=afterok:$final_test_job_id`!
5. If any training job stops at walltime (`stopping.json` reason `wall_deadline`) or fails, resubmit only those incomplete run IDs (completed runs with `trained.json` are skipped automatically) and complete the remaining chain until **all 81 runs have train + val + test + benchmark + final report with `warnings.json == []`**.

### Submission Pattern (per pair)
```bash
qsub -l select=1:ncpus=8:mem=24gb:ngpus=1:gpu_mem=16gb:gpu_cap=compute_75:scratch_local=10gb \
     -l walltime=07:30:00 -N tr-pair-01 \
     -v "JOB_MODE=train,JOB_MAX_WALL_HOURS=6.0,JOB_OUTPUT=$STUDY,JOB_PYTHON=$JOB_PYTHON,JOB_RUN_ID_1=$ID1,JOB_RUN_ID_2=$ID2" \
     jobs/experiments-pair.pbs
```

> **Resume safety:** If any run hits `JOB_MAX_WALL_HOURS`, it writes `latest.pt` cleanly; simply resubmit the unfinished run IDs and completed runs (`trained.json`) are skipped automatically.
> **Early health check:** After the first `100% / 224 px` pair completes, inspect `history.json` to confirm `SHViT-S1 ImageNet` > `93%` Rank-1, `DeiT-Tiny ImageNet` > `97%`, and `DeiT-Tiny Scratch` converged cleanly (`loss < 0.1` by ep 300).

---

## Step 3: Validation Evaluation on Initial 75 Runs (2 Models / GPU Job)

Once all 75 runs have `trained.json`, run `JOB_MODE=evaluate,JOB_SPLIT=val` in pairs using `jobs/experiments-pair.pbs`:
- **Clean-only runs (57 runs):** pair 2 per GPU (`walltime=01:30:00`).
- **Analysis runs (18 occlusion + 9 explanation runs):** pair 2 per GPU (`walltime=04:00:00`, `gpu_mem=16gb`).
- Exports `calibration.json` (both `FMR = 1%` and `0.1%`), `val-closed.json`, `val-open.json` (with open-set FPIR–DIR curves), `scores/*.pt`, and `occlusion-val-*.json` / `explanations-val-*.json`.

---

## Step 4: Embedding-Width Selection (CPU)

```bash
qsub -l select=1:ncpus=4:mem=8gb:scratch_local=2gb \
     -l walltime="$(bash jobs/walltime.sh 00:20:00)" \
     -N vein-select \
     -v "JOB_MODE=select,JOB_OUTPUT=$STUDY,JOB_PYTHON=$JOB_PYTHON" \
     jobs/experiments.pbs
```

Check `$STUDY/embedding-selection.json` to see which `(model, initialization)` won and list the **6 newly added width run IDs** (`d=128`, `d=512`, 3 seeds each).

---

## Step 5: Train & Validate the 6 Embedding-Width Runs (3 Paired GPU Jobs)

1. Submit **3 paired GPU jobs** (`jobs/experiments-pair.pbs`, `JOB_MODE=train`, `walltime=07:30:00`, `JOB_MAX_WALL_HOURS=6.0`) for the 6 new run IDs.
2. Once all 6 have `trained.json`, submit **3 paired GPU jobs** (`JOB_MODE=evaluate,JOB_SPLIT=val`, `walltime=01:30:00`) for those 6 run IDs.

---

## Step 6: Matched Inference Benchmark (1 Single GPU Job — Includes Fused SHViT BN)

Benchmark all full-data retained checkpoints (`data_fraction == 1.0`, `224 px` + `288 px` + `deit_patch8` + width variants) on **one single GPU allocation** so every timing shares identical hardware/driver/clock cohort. Pick one fixed validation image path (never a test image!):

```bash
PROBE_IMG=$(python3 -c 'import csv; print("datasets/prepared/" + next(r["path"] for r in csv.DictReader(open("datasets/prepared/manifest.csv")) if r["split"]=="val" and r["database"]=="fv_usm"))')
```

Run `scripts/reproduce_results.py --mode benchmark --output "$STUDY" --image "$PROBE_IMG" --device cuda:0 --precision fp32 --warmup 30 --iterations 200` (passing all retained `--run-id` flags in a single PBS GPU job, `walltime=02:00:00`, `gpu_mem=16gb`). Verify `SHViT-S1` latency JSONs include `"fused_bn"` (`fused_layers: 73`).

---

## Step 7: Pre-Test Validation Report & Sanity Gate (CPU)

```bash
qsub -l select=1:ncpus=4:mem=12gb:scratch_local=2gb \
     -l walltime="$(bash jobs/walltime.sh 00:45:00)" \
     -N vein-val-report \
     -v "JOB_MODE=report,JOB_OUTPUT=$STUDY,JOB_PYTHON=$JOB_PYTHON" \
     jobs/experiments.pbs
```

**Mandatory gate before touching test:**
- `$STUDY/report/warnings.json` MUST be `[]` (all 81 runs trained, all 81 validated closed+open, all 18 occlusion + 9 explanation val analyses complete).
- Spot-check `$STUDY/report/summary.csv` and `operating-points-summary.csv` (`Rank-1`, `FNMR`, `FMR`, `EER`, `DIR`, `FPIR`).

---

## Step 8: Single Final Held-Out Test (GPU — Run ONCE)

```bash
qsub -l select=1:ncpus=4:mem=24gb:ngpus=1:gpu_mem=24gb:gpu_cap=compute_75:scratch_local=10gb \
     -l walltime=08:00:00 -N vein-final-test \
     -v "JOB_MODE=evaluate,JOB_SPLIT=test,JOB_FINAL_TEST=1,JOB_OUTPUT=$STUDY,JOB_PYTHON=$JOB_PYTHON" \
     jobs/experiments.pbs
```

*(Never pass `JOB_RUN_ID` for test; `reproduce_results.py` freezes `final-test.json` and scores all 81 checkpoints + occlusion/explanations on `test-closed` and `test-open` using the locked validation calibrations.)*

---

## Step 9: Final Report & Sync Back to Local Workspace

```bash
qsub -l select=1:ncpus=4:mem=12gb:scratch_local=2gb \
     -l walltime="$(bash jobs/walltime.sh 00:45:00)" \
     -N vein-final-report \
     -v "JOB_MODE=report,JOB_OUTPUT=$STUDY,JOB_PYTHON=$JOB_PYTHON" \
     jobs/experiments.pbs
```

Verify `$STUDY/report/` contains:
- `runs.csv`, `metrics.csv`, `summary.csv`, `operating-points.csv`, `operating-points-summary.csv`, `paired-deltas.csv`, `occlusion.csv`, `explanations.csv`, `latency.csv`, `latency-summary.csv`, `provenance.csv`, `warnings.json` (`[]`)
- Cleaned figures: `core/matched/resolution/embedding-{val,test}-{closed,open}-{rank1,fnmr,fmr,eer,dir,fpir}.png`, `roc/det/cmc/fpir-dir-*.png`, `occlusion-*.png`, `explanation-*.png`, `latency-*.png`.

Copy `$STUDY/report/` (plus `study.json`, `embedding-selection.json`, `final-test.json`) back locally for final documentation & thesis figures.
