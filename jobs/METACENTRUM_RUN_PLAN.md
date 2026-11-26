# MetaCentrum Execution Plan — Full 81-Run ROI-Standardized Finger-Vein Study

This runbook executes the complete, locked **81-run study** on MetaCentrum from `origin/master` with **Fix 1 (`Deskewed LeeMask`) enabled by default** in `configs/base.yaml` and **strict node-local `$SCRATCHDIR` compute + stage-out** enforced across all PBS scripts.

> **Mandatory `$SCRATCHDIR` Policy:** Read [`jobs/README.md`](README.md#mandatory-scratchdir-compute-policy-do-not-compute-on-storagebrno2) and [`AGENTS.md`](../AGENTS.md) before submitting any job. Never compute, write per-epoch checkpoints, or stream logs directly on `/path/to/storage`. All bundled PBS scripts (`jobs/experiments-pair.pbs`, `jobs/experiments.pbs`, `jobs/train.pbs`, `jobs/evaluate.pbs`) stage inputs and checkpoints into `$SCRATCHDIR`, `cd "$SCRATCHDIR"`, sync finished artifacts back to `/storage` once on exit via trap, and call `clean_scratch`. Always request `scratch_local=10gb` for training/paired GPU jobs (`6gb` for single-run evaluation).
>
> **Preserved baselines (DO NOT overwrite):**
> - `runs/finalne-vysledky/` — original 78-run archived study.
> - `runs/studies/finger-vein-2026-final/` — pre-ROI MetaCentrum wave (54/75 trained, 17/75 validated).
> - Launch the new ROI-standardized study in **`STUDY=runs/studies/finger-vein-2026-roi`**.

---

## Locked Scientific & Training Configuration (Already Default on `master`)

- **Preprocessing (`configs/base.yaml`):**
  - `orientation: horizontal` (rotates portrait `fv_usm` and `thu` 90° CCW to match landscape DBs).
  - **`roi` (Fix 1 — Deskewed LeeMask, active by default):** `mode: auto`, `deskew: true`, `edge_percentile: 70.0`, `vertical_inset: 0.01`, `horizontal_trim: 0.08`, `max_deskew_degrees: 25.0`, `only_views: [raw]` (standardizes raw `finger_vein_database` captures; skips already-cropped `mmcbnu`, `fv_usm`, `thu`).
  - `intensity: none`, mild training-only augmentation (`rotation_degrees: 5.0`, `translation_fraction: 0.05`, `brightness: 0.05`, `contrast: 0.0`).
- **Protocols (`configs/base.yaml`):** Person-disjoint splits (`datasets/prepared/manifest.csv`), `fv_usm` (`1st_session -> 2nd_session`), `thu` (`Train -> Test`), primary `target_fmr: 0.01` + secondary `extra_target_fmrs: [0.001]` (see [`docs/fmr.md`](../docs/fmr.md)), disjoint validation selection/calibration (`validation_calibration_fraction: 0.5`).
- **Training (`configs/base.yaml` + model YAMLs):**
  - `max_epochs: 300`, `warmup_epochs: 10`, `triplet_warmup_epochs: 15`, `lr_scheduler: cosine`, `min_lr_ratio: 0.01`
  - `no_weight_decay_1d: true`, `batch_mixing: mixed_databases`, `scratch_drop_path_rate: 0.1`
  - `backbone_lr: 0.0001` (`0.00025` for `shvit_s1`), `head_lr: 0.0005`, `scratch_lr: 0.0008`
  - **Precision guardrail:** `deit_tiny` and `shvit_s1` use `amp_dtype: float16`; **`convnext_femto` and `convnext_matched` use `amp_dtype: bfloat16`** (NEVER override ConvNeXt to `float16` — it overflows on epoch 1!).
- **Study Matrix (`configs/studies/finger_vein.yaml`):**
  - **75 ready runs:** 54 core (`3 models × 2 inits × 3 fractions × 3 seeds`) + 9 resolution (`288 px`, ImageNet, 100%) + 9 `convnext_matched` (scratch, 25/50/100%) + 3 `deit_patch8` (`224 px`, ImageNet, 100%).
  - **6 pending width runs (`d=128, 512`):** added by `--mode select` after validation finishes on the initial 75 runs (**81 runs total**).
  - **18 occlusion analyses** + **9 explanation-deletion analyses** (both `closed` and `open`).

---

## Step 0: Sync Checkout & Offline-Verify HF Cache on Login Node

```bash
ssh xsajko01@skirit.metacentrum.cz
cd /path/to/storage
git fetch origin && git checkout master && git pull --ff-only origin master
git log -n 3 --oneline   # verify Deskewed LeeMask default + $SCRATCHDIR PBS commits
klist                    # refresh Kerberos ticket with kinit if needed

STUDY=runs/studies/finger-vein-2026-roi
JOB_PYTHON=$PWD/.venv-cuda/bin/python
export HF_HOME="$PWD/.cache/huggingface"
mkdir -p "$HF_HOME" runs
```

### Step 0b: Pre-Cache & Offline-Verify All 3 ImageNet Checkpoints (MANDATORY!)

```bash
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
    print("CACHED:", cfg["model"]["name"], "roi_deskew=", cfg["preprocessing"]["lee_mask"]["deskew"], "rev=", m.checkpoint_revision)
PY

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
    print("OFFLINE OK:", cfg["model"]["name"], "patch=", cfg["model"]["kwargs"].get("patch_size"), "amp=", cfg["training"]["amp_dtype"])
PY
```

---

## Step 1: Generate CUDA Study Manifest & Run `plan`

Create `runs/meta-study-roi.yaml` from `configs/studies/finger_vein.yaml` (it inherits Fix 1 `Deskewed LeeMask` automatically from `configs/base.yaml`):

```bash
"$JOB_PYTHON" - <<'PY'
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
Path("runs/meta-study-roi.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
print("Wrote runs/meta-study-roi.yaml")
PY

# Give plan 01:00:00 walltime (hashing 16,924 manifest files on NFS can exceed 20 min)
qsub -l select=1:ncpus=4:mem=8gb:scratch_local=4gb \
     -l walltime=01:00:00 \
     -N vein-roi-plan \
     -v "JOB_MODE=plan,JOB_MANIFEST=runs/meta-study-roi.yaml,JOB_OUTPUT=$STUDY,JOB_PYTHON=$JOB_PYTHON" \
     jobs/experiments.pbs
```

Wait for `vein-roi-plan` (`Exit_status = 0`) and verify `$STUDY/study.json` reports **75 ready runs + 6 pending embedding runs** and `preprocessing.lee_mask.deskew == true`.

---

## Step 2 & Step 3: Train Initial 75 Runs (2 Models / GPU) + Auto-Chained Validation

### Resource & Walltime Buckets (Sized from Observed MetaCentrum Speeds to Finish in 1 Shot!)

> **Lesson from previous MetaCentrum wave:** Earlier `03:30 / 05:00 / 07:30` walltimes cut off slow Turing nodes mid-training (especially `ConvNeXt`, which falls back to FP32 on `compute_75` Turing GPUs). Use the generous walltimes below (all strictly `< 24:00:00`) and request **`gpu_cap=compute_80`** for **ConvNeXt** buckets so ConvNeXt runs in native **BF16** (2.5–3× faster on A4000/A40/A100/L40/H100).

| Bucket | Runs | Packing | PBS `select` | Train Walltime (`JOB_MAX_WALL_HOURS`) | Chained Val Walltime |
| --- | ---: | --- | --- | --- | --- |
| `25% / 224 px` (DeiT + SHViT) | 12 | **2 / GPU** (6 jobs) | `ncpus=8:mem=24gb:ngpus=1:gpu_mem=16gb:gpu_cap=compute_75:scratch_local=10gb` | `06:00:00` (`4.8`) | `02:30:00` |
| `25% / 224 px` (ConvNeXt Femto + Matched) | 9 | **2 / GPU** (5 jobs) | `ncpus=8:mem=24gb:ngpus=1:gpu_mem=16gb:gpu_cap=compute_80:scratch_local=10gb` | `06:00:00` (`4.8`) | `02:30:00` |
| `50% / 224 px` (DeiT + SHViT) | 12 | **2 / GPU** (6 jobs) | `ncpus=8:mem=24gb:ngpus=1:gpu_mem=16gb:gpu_cap=compute_75:scratch_local=10gb` | `10:00:00` (`8.0`) | `02:30:00` |
| `50% / 224 px` (ConvNeXt Femto + Matched) | 9 | **2 / GPU** (5 jobs) | `ncpus=8:mem=24gb:ngpus=1:gpu_mem=16gb:gpu_cap=compute_80:scratch_local=10gb` | `10:00:00` (`8.0`) | `02:30:00` |
| `100% / 224 px` (DeiT + SHViT) | 12 | **2 / GPU** (6 jobs) | `ncpus=8:mem=24gb:ngpus=1:gpu_mem=16gb:gpu_cap=compute_75:scratch_local=10gb` | `15:00:00` (`12.0`) | `06:00:00` *(incl. occlusion/explain)* |
| `100% / 224 px` (ConvNeXt Femto + Matched) | 9 | **2 / GPU** (5 jobs) | `ncpus=8:mem=24gb:ngpus=1:gpu_mem=16gb:gpu_cap=compute_80:scratch_local=10gb` | `15:00:00` (`12.0`) | `06:00:00` *(incl. occlusion/explain)* |
| `100% / 288 px` (DeiT + SHViT) | 6 | **2 / GPU** (3 jobs) | `ncpus=8:mem=24gb:ngpus=1:gpu_mem=24gb:gpu_cap=compute_75:scratch_local=10gb` | `18:00:00` (`14.4`) | `03:00:00` |
| `100% / 288 px` (ConvNeXt Femto) | 3 | **2 / GPU** (2 jobs) | `ncpus=8:mem=24gb:ngpus=1:gpu_mem=24gb:gpu_cap=compute_80:scratch_local=10gb` | `18:00:00` (`14.4`) | `03:00:00` |
| `deit_patch8` (`100% / 224 px`, 784 tokens) | 3 | **1 / GPU** (3 jobs) | `ncpus=4:mem=24gb:ngpus=1:gpu_mem=24gb:gpu_cap=compute_75:scratch_local=10gb` | `12:00:00` (`9.6`) | `03:00:00` |

**Total Wave 1 submission:** **41 GPU train jobs + 41 `afterok`-chained GPU validation jobs** (75 runs total).

### Submission Pattern (Every Pair Auto-Chains Its Validation)

```bash
# 1. Submit training pair (runs 100% in $SCRATCHDIR, stages back once on exit)
TR_ID=$(qsub -l select=1:ncpus=8:mem=24gb:ngpus=1:gpu_mem=16gb:gpu_cap=compute_75:scratch_local=10gb \
     -l walltime=15:00:00 -N tr-roi-01 \
     -v "JOB_MODE=train,JOB_MAX_WALL_HOURS=12.0,JOB_OUTPUT=$STUDY,JOB_PYTHON=$JOB_PYTHON,JOB_RUN_ID_1=$ID1,JOB_RUN_ID_2=$ID2,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,HF_HOME=$PWD/.cache/huggingface" \
     jobs/experiments-pair.pbs)

# 2. Chain validation pair immediately onto TR_ID
VA_ID=$(qsub -W "depend=afterok:$TR_ID" \
     -l select=1:ncpus=8:mem=24gb:ngpus=1:gpu_mem=16gb:gpu_cap=compute_75:scratch_local=10gb \
     -l walltime=06:00:00 -N va-roi-01 \
     -v "JOB_MODE=evaluate,JOB_SPLIT=val,JOB_OUTPUT=$STUDY,JOB_PYTHON=$JOB_PYTHON,JOB_RUN_ID_1=$ID1,JOB_RUN_ID_2=$ID2,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,HF_HOME=$PWD/.cache/huggingface" \
     jobs/experiments-pair.pbs)
```

> **Note for solo `deit_patch8` jobs:** pass `JOB_THREADS=4` and omit `JOB_RUN_ID_2` (with `ncpus=4:gpu_mem=24gb`).
> **Early health check:** After the first `100% / 224 px` pair finishes, verify `SHViT-S1 Scratch` > `94%` Rank-1 / `< 5%` FNMR, `DeiT-Tiny ImageNet` > `96%` Rank-1, and `ConvNeXt` logs `precision: bfloat16` (NOT `float16`!).
> **Resume safety:** If any run hits `JOB_MAX_WALL_HOURS`, `jobs/experiments-pair.pbs` stages `latest.pt` back to `/storage` automatically on exit; resubmit only unfinished run IDs (`trained.json` runs are skipped automatically).

---

## Step 4: Embedding-Width Selection (CPU — Chain onto All 41 Val Jobs)

```bash
qsub -l select=1:ncpus=4:mem=8gb:scratch_local=4gb \
     -l walltime=00:45:00 \
     -N vein-roi-select \
     -v "JOB_MODE=select,JOB_OUTPUT=$STUDY,JOB_PYTHON=$JOB_PYTHON,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,HF_HOME=$PWD/.cache/huggingface" \
     jobs/experiments.pbs
```

Verify `$STUDY/embedding-selection.json` adds **6 new width runs** (`d=128` and `d=512`, 3 seeds each → **81 runs total**).

---

## Step 5: Train & Validate the 6 Embedding-Width Runs (3 Paired GPU Jobs + 3 Chained Val Pairs)

Submit **3 paired GPU jobs** (`jobs/experiments-pair.pbs`, `JOB_MODE=train`, `walltime=15:00:00`, `JOB_MAX_WALL_HOURS=12.0`, `gpu_cap=compute_75`, `scratch_local=10gb`) for the 6 new run IDs, each chained via `-W depend=afterok:$TR_ID` to its validation pair (`JOB_MODE=evaluate,JOB_SPLIT=val`, `walltime=02:30:00`).

---

## Step 6: Matched Inference Benchmark (1 Single GPU Job — Includes Fused SHViT BN)

Run all full-data retained checkpoints (`data_fraction == 1.0`: `224 px`, `288 px`, `deit_patch8`, and width variants) on **one single GPU allocation** so all latencies share identical hardware/driver/clock cohort:

```bash
PROBE_IMG=$("$JOB_PYTHON" -c 'import csv; print("datasets/prepared/" + next(r["path"] for r in csv.DictReader(open("datasets/prepared/manifest.csv")) if r["split"]=="val" and r["database"]=="fv_usm"))')

qsub -l select=1:ncpus=4:mem=24gb:ngpus=1:gpu_mem=24gb:gpu_cap=compute_80:scratch_local=10gb \
     -l walltime=02:30:00 \
     -N vein-roi-bench \
     -v "JOB_MODE=benchmark,JOB_OUTPUT=$STUDY,JOB_IMAGE=$PROBE_IMG,JOB_WARMUP=30,JOB_ITERATIONS=200,JOB_PYTHON=$JOB_PYTHON,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,HF_HOME=$PWD/.cache/huggingface" \
     jobs/experiments.pbs
```

Verify `SHViT-S1` latency JSONs include `"fused_bn"` (`fused_layers: 73`).

---

## Step 7: Pre-Test Validation Report & Sanity Gate (CPU)

```bash
qsub -l select=1:ncpus=4:mem=12gb:scratch_local=4gb \
     -l walltime=01:00:00 \
     -N vein-roi-valrep \
     -v "JOB_MODE=report,JOB_OUTPUT=$STUDY,JOB_PYTHON=$JOB_PYTHON" \
     jobs/experiments.pbs
```

**Mandatory gate before touching `test`:**
- `$STUDY/report/warnings.json` **MUST be `[]`** (all 81 runs trained, all 81 validated closed+open, all 18 occlusion + 9 explanation val analyses complete).
- Spot-check `$STUDY/report/summary.csv` and `operating-points-summary.csv` (`Rank-1`, `FNMR @ 1% & 0.1% FMR`, `FMR`, `EER`, `DIR`, `FPIR`).

---

## Step 8: Single Final Held-Out Test (GPU — Run ONCE)

```bash
TEST_ID=$(qsub -l select=1:ncpus=4:mem=24gb:ngpus=1:gpu_mem=24gb:gpu_cap=compute_80:scratch_local=10gb \
     -l walltime=10:00:00 \
     -N vein-roi-test \
     -v "JOB_MODE=evaluate,JOB_SPLIT=test,JOB_FINAL_TEST=1,JOB_OUTPUT=$STUDY,JOB_PYTHON=$JOB_PYTHON,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,HF_HOME=$PWD/.cache/huggingface" \
     jobs/experiments.pbs)
```

*(Never pass `JOB_RUN_ID` for test; `reproduce_results.py` freezes `final-test.json` and scores all 81 checkpoints + occlusion/explanations on `test-closed` and `test-open` using locked validation thresholds.)*

---

## Step 9: Final Report (Auto-Chained onto Step 8) & Sync Back Locally

```bash
qsub -W "depend=afterok:$TEST_ID" \
     -l select=1:ncpus=4:mem=12gb:scratch_local=4gb \
     -l walltime=01:00:00 \
     -N vein-roi-report \
     -v "JOB_MODE=report,JOB_OUTPUT=$STUDY,JOB_PYTHON=$JOB_PYTHON" \
     jobs/experiments.pbs
```

Verify `$STUDY/report/warnings.json == []` and sync `$STUDY/report/`, `study.json`, `embedding-selection.json`, and `final-test.json` back locally for final thesis tables & figures.
