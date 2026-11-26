# Running on MetaCentrum

## Mandatory `$SCRATCHDIR` Compute Policy (DO NOT compute on `/path/to/storage`)

**NEVER run training, evaluation, per-epoch checkpointing (`latest.pt`, `best.pt`, `history.json`), or continuous log streaming directly on `/path/to/storage` (or any shared `/storage/*` NFS array).**

Staging only the input dataset into `$SCRATCHDIR` while leaving `--output` or worker log redirections on `/path/to/storage` still hammers the shared NFS storage every epoch and violates MetaCentrum storage rules.

Every compute PBS script **MUST** follow this exact lifecycle:

```bash
# 1. Stage inputs (dataset + any resume checkpoint / study metadata) to node-local scratch
cp -a "$PROJECT_DIR/datasets/prepared/." "$SCRATCHDIR/prepared/"
# 2. Switch working directory into $SCRATCHDIR so ALL compute & intermediate writes stay local
cd "$SCRATCHDIR"
# 3. Run training/evaluation writing ALL checkpoints, history, and logs strictly inside $SCRATCHDIR
"$job_python" -u "$PROJECT_DIR/scripts/..." --output "$SCRATCHDIR/work-output" ... > "$SCRATCHDIR/worker.log" 2>&1
# 4. Copy final artifacts and logs back to /path/to/storage ONCE at job exit (inside an EXIT/TERM trap)
rsync -a "$SCRATCHDIR/work-output/" "/path/to/storage"
# 5. Clean node-local scratch on exit
clean_scratch
```

- All bundled compute scripts (`jobs/experiments-pair.pbs`, `jobs/experiments.pbs`, `jobs/train.pbs`, `jobs/evaluate.pbs`, backed by `jobs/common.sh`) enforce this automatically: they hold only lightweight lock files on `/storage`, stage inputs and existing run directories into `$SCRATCHDIR`, `cd "$SCRATCHDIR"`, write every intermediate checkpoint and log inside `$SCRATCHDIR`, sync final outputs back to `/storage` once via `EXIT`/`TERM` trap, and call `clean_scratch`.
- Request enough `scratch_local` (`scratch_local=10gb` for training / paired jobs, `6gb` for evaluation) to hold `datasets/prepared` (~1.2 GB) plus intermediate checkpoints and logs.
- **Do NOT write ad-hoc `qsub` scripts or one-liners that pass `--output /path/to/storage` directly to `scripts/train.py` or `scripts/reproduce_results.py` without `$SCRATCHDIR` staging + `cd "$SCRATCHDIR"` + stage-out + `clean_scratch`.**

## Connect and choose the checkout

```bash
ssh xsajko01@skirit.metacentrum.cz
cd /path/to/storage
mkdir -p runs
klist
```

Use the actual checkout path if it differs. Verify the host key against the
official list on first connection. Use `kinit` in your terminal if the
MetaCentrum Kerberos ticket is missing or expired.
[SSH key verification](https://docs.metacentrum.cz/en/docs/access/security/connect-auth) ·
[PBS authentication](https://docs.metacentrum.cz/en/docs/computing/resources/pbs-commands)

### Share the authenticated SSH session from WSL

In your **WSL terminal**, open a reusable connection and complete
authentication in that terminal.

```bash
ssh -M -S ~/.ssh/metacentrum-skirit.sock -o ControlPersist=30m -fnN \
  xsajko01@skirit.metacentrum.cz
ssh -S ~/.ssh/metacentrum-skirit.sock -O check xsajko01@skirit.metacentrum.cz
```

Commands run from the same WSL user can reuse the socket. To open a shell
and check the PBS Kerberos ticket, run the following and use `kinit`
inside that shell if needed.

```bash
ssh -S ~/.ssh/metacentrum-skirit.sock xsajko01@skirit.metacentrum.cz
klist
```

To close the shared connection when finished, use
`ssh -S ~/.ssh/metacentrum-skirit.sock -O exit xsajko01@skirit.metacentrum.cz`.
Submitted PBS jobs continue to run after SSH disconnects.

Run `qsub` from the repository checkout on shared `/storage`. Keep your
prepared private dataset, checkpoints and reports on shared storage so
compute nodes and later jobs can access the same paths. The jobs use
`PBS_O_WORKDIR` as their default checkout directory. If you submit from
elsewhere, set `PROJECT_DIR` to the absolute shared checkout path. Node scratch
holds temporary job files and the Matplotlib cache. Each job cleans up its own
temporary directory.

The supplied requests reserve one GPU (compute capability 7.5 or newer), four
CPU cores and 24 GB of host memory.
Use `qsub -l select=...` and `-l walltime=...` to adjust these requests. The
16 GB GPU memory request is a starting point. Model size, resolution and the
training and extraction batch sizes determine the actual allocation needed.
The default device is `cuda:0`, the first GPU visible inside the job.
[MetaCentrum GPU jobs](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/gpu-job) ·
[Scratch storage](https://docs.metacentrum.cz/en/docs/computing/infrastructure/scratch-storages)

## GPU eligibility: choose resources before submitting

**Do not hard-code a GPU model or a cluster unless the workload requires it.**
The default job requests `ngpus=1:gpu_cap=compute_75:gpu_mem=16gb`;
CPU and scratch resources are specified in the PBS job script. A smaller smoke
job may use `gpu_mem=8gb` (as in `vein-smoke-setup`); check the **actual** request
rather than assuming all jobs use the defaults.

PBS interprets these filters as **minimum requirements**, not exact matches:

| PBS resource | Meaning | Scheduling implication |
|---|---|---|
| `ngpus=1` | Reserve one GPU. | Required for CUDA jobs. |
| `gpu_cap=compute_75` | CUDA compute capability **7.5 or newer**. | Includes Ampere, Ada and Hopper; it is **not** restricted to the 7.5 generation. |
| `gpu_mem=8gb` / `gpu_mem=16gb` | At least 8 / 16 GB VRAM **on one GPU**. | A 16 GB request excludes 8–12 GB cards, even if the model would fit on them. |
| `ncpus`, `mem`, `scratch_local` | CPU cores, **host** RAM and node-local disk. | All must fit alongside the GPU request on the same node. |
| `walltime` | Maximum runtime. | Must fit the queue's limits and current scheduling opportunities. |

### Candidate GPU resources

The table below describes **hardware-compatible candidates**, based on the
[official MetaCentrum GPU inventory](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/clusters)
(checked 2026-11-23). It is **not** a snapshot of free GPUs or a guarantee that
the account has access to every node. Hardware, policies and occupancy change.

| GPU / example cluster(s) | Compute capability | VRAM per GPU | Eligible at `compute_75`, 8 GB min | Eligible at `compute_75`, 16 GB min |
|---|---:|---:|:---:|:---:|
| RTX 2080 (`glados`) | 7.5 | 8 GB | Yes | No |
| RTX 2080 Ti (`cha`) | 7.5 | 12 GB | Yes | No |
| Quadro RTX 5000 (`fau`) | 7.5 | 16 GB | Yes | Yes |
| RTX A4000 (`fer`) | 8.6 | 16 GB | Yes | Yes |
| NVIDIA A100 (`elbi1`, `zia`) | 8.0 | 40 GB | Yes | Yes |
| NVIDIA A40 (`galdor`, `luna2022`) | 8.6 | 46 GB (listed) | Yes | Yes |
| NVIDIA L40/L40S (`alfrid`, `alfridII`, `fobos`) | 8.9 | 46–48 GB (listed) | Yes | Yes |
| NVIDIA H100 (`bee`, `capy`) | 9.0 | 82–96 GB (listed) | Yes | Yes |

Older P100 (compute 6.0) and GTX 1080 Ti (6.1) do **not** match
`compute_75`, regardless of their VRAM. Use the current inventory and scheduler
state rather than relying exclusively on this table.

### Check eligible and currently available nodes

**Before submitting a new GPU resource profile:**

1. Open [myMetaCentrum → Qsub assembler](https://my.metacentrum.cz/).
2. Enter the **entire request**, not just GPU VRAM: `ngpus=1`,
   `gpu_cap=compute_75`, `gpu_mem=8gb` (or `16gb`), CPUs, host RAM,
   `scratch_local`, walltime and the chosen queue/server.
3. Select **Show Results** and inspect **matching machines and their current
   occupancy**. If there are zero matching machines, change an unnecessarily
   restrictive resource. If matching machines exist but are busy, the job is
   eligible in principle but may wait.
4. Use the generated `qsub` command or copy its resource values into the PBS
   script. Recheck after changing requirements or re-submitting.

You can inspect raw node properties from the CLI, but this **does not compute
full per-job eligibility** (particularly free GPUs, queue and access rules):

```bash
pbsnodes -av | less                  # inspect node state and PBS resources
pbsnodes <node-name> | grep -Ei 'state|gpu|cuda|mem|scratch'
```

### Diagnose a queued GPU job

```bash
job_id=25885756                    # replace with your current PBS job ID
qstat -f "$job_id"                  # actual submitted resources and job state
qstat -fw "$job_id" | grep -Ei 'comment|estimated|eligible|job_state|Resource_List'
qstat -u "$USER"                    # other jobs competing for your allocation
```

`Q` with `Hold_Types = n` means the job is queued without a hold;
`eligible_time` measures time spent eligible for scheduling, **not** time until
start. An absent `comment` does **not** identify the exact reason for a delay.
`checkjob` is not a standard PBS command and may not be installed on MetaCentrum.
Use Qsub assembler to check whether the request matches hardware, and the
[myMetaCentrum Machines / Queues views](https://my.metacentrum.cz/) to inspect
occupancy and queue conditions.

**If a request matches very few or no machines:** reduce `gpu_mem` *only* after
checking measured peak VRAM, avoid a specific `cluster`/`vnode` pin unless
necessary, and keep `compute_75` unless the installed PyTorch/CUDA stack and
model have been verified on older GPU architectures. Request only the CPU,
RAM, scratch and walltime you actually need. Changing these resources may
increase eligibility; it cannot guarantee an immediate start. Do not cancel
and re-submit a healthy queued job merely because it has waited 15 minutes.

[MetaCentrum GPU resource semantics](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/gpu-job) ·
[myMetaCentrum / Qsub assembler documentation](https://docs.metacentrum.cz/en/docs/computing/my-metacentrum) ·
[PBS commands](https://docs.metacentrum.cz/en/docs/computing/resources/pbs-commands)

## Private environment file

Keep `.env` in the private shared checkout, with file permissions `600`.
To copy it from the local WSL checkout through the existing SSH connection,
run this once. Adjust the remote directory to the checkout used by PBS.
The command refuses to overwrite an existing `.env`.

```bash
ssh -S ~/.ssh/metacentrum-skirit.sock xsajko01@skirit.metacentrum.cz \
  'cd "$HOME/attention-is-all-you-face-smoke-20261123" && umask 077 && set -C && cat > .env' < .env
```

Dataset preparation reads `DATASET_ARCHIVE_PASSWORD` from the file directly.
The PBS wrappers do not automatically load it. For a command inside a GPU
allocation, load the file with `uv` and explicitly use the CUDA interpreter.
Use `uv` in place of `.tools/bin/uv` if it is installed on your path.

```bash
.tools/bin/uv run --no-project --env-file .env -- .venv-cuda/bin/python scripts/train.py --help
```

For batch jobs that need Hugging Face or W&B credentials, create a private
launcher in the checkout and pass its path through `JOB_PYTHON`.

```bash
mkdir -p runs
(
  umask 077
  cat > runs/python-cuda-with-env <<'SH'
#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
exec .tools/bin/uv run --no-project --env-file .env -- .venv-cuda/bin/python "$@"
SH
  chmod 700 runs/python-cuda-with-env
)
```

Add `JOB_PYTHON=runs/python-cuda-with-env` to the job's existing `qsub -v`
list. Pass only the launcher path to PBS and keep credentials out of job
arguments and logs. For opt-in online W&B tracking, enable tracking in the
run config and explicitly pass `WANDB_MODE=online` in the same list. The
default synthetic smoke job needs no credentials.

## Walltime for every submission

Set PBS walltime to **expected elapsed time × 1.25**, rounded up to a whole
second. Include setup, validation and checkpoint writes in the estimate.
Use the measured time for the specific phase once it is available.
Every MetaCentrum job must request **strictly less than 24 hours**, including
headroom. Use `jobs/walltime.sh` for overrides. It rejects requests that would
reach the limit. Split longer training into resumable allocations.

| Job | Initial estimate | PBS walltime |
|---|---:|---:|
| Training | 18 h | 22 h 30 min |
| Standalone evaluation | 4 h | 5 h |
| GPU smoke | 10 min | 12 min 30 s |
| Study plan or selection | 30 min | 37 min 30 s |
| Study report | 1 h | 1 h 15 min |

Both training wrappers default to the cooperative limit
`JOB_MAX_WALL_HOURS=18`. If you change that limit, set the matching PBS
walltime at submission. PBS reads its walltime before the script runs.
For example, a 2 h training pilot uses `JOB_MAX_WALL_HOURS=2` and
`-l walltime="$(bash jobs/walltime.sh 02:00:00)"`.

## Python environments

Use the frontend for preparing files, submitting PBS jobs and checking
results. Run dependency installation and compute checks in an allocation.
For a first setup, request an interactive CPU allocation from the checkout.
[MetaCentrum software installation](https://docs.metacentrum.cz/en/docs/software/install-software)

```bash
qsub -I -l select=1:ncpus=2:mem=8gb:scratch_local=10gb \
  -l walltime="$(bash jobs/walltime.sh 01:00:00)"
# On the allocated node
cd "$PBS_O_WORKDIR"
```

Use `bash setup.sh` inside the allocation for a CPU environment and to
bootstrap `uv` if needed. If it installed a local copy, use `.tools/bin/uv`
in the commands below. The project lock selects CPU PyTorch,
so for GPU jobs keep a separate environment. For a node whose NVIDIA driver
supports CUDA 13.0, this installs the corresponding CUDA wheels while keeping
the other exported dependency pins:

```bash
uv venv --python 3.12 .venv-cuda
gpu_requirements=$(mktemp)
awk '!/^torch(vision)?==/' requirements.txt > "$gpu_requirements"
uv pip install --python .venv-cuda/bin/python --torch-backend=cu130 \
  -r "$gpu_requirements" 'torch==2.14.1+cu130' 'torchvision==0.29.1+cu130'
rm -f "$gpu_requirements"
mkdir -p runs
uv pip freeze --python .venv-cuda/bin/python > runs/metacentrum-cuda-packages.txt
```

For another cluster CUDA version, choose a matching PyTorch and torchvision
wheel pair and keep it in a separate environment.
`JOB_PYTHON` can point to an already configured Python
3.12 interpreter. Jobs check CUDA at startup and fail if the requested device
is unavailable. GPU jobs run that interpreter directly, since `uv run` in the
main project uses the CPU lock. [uv PyTorch setup](https://docs.astral.sh/uv/guides/integration/pytorch/)

Jobs use a shared Hugging Face cache at `.cache/huggingface` by default. Set
`HF_HOME` to an existing shared cache if needed. Pretrained ImageNet runs need
cached weights or access to Hugging Face. W&B defaults to disabled. Provide
any needed credentials through your own cluster environment or login setup.

## Verify the installation with a smoke job

Return to the frontend to submit the smoke job after setup finishes.

```bash
smoke_dir="runs/smoke/$(date -u +%Y%m%dT%H%M%SZ)"
job_id=$(qsub -l walltime="$(bash jobs/walltime.sh 00:10:00)" \
  -v "JOB_OUTPUT=$smoke_dir" jobs/smoke.pbs)
qstat -f "$job_id"
# After completion
qstat -xf "$job_id"
test -s "$smoke_dir/latest.pt"
```

The smoke job checks CUDA in the allocation and runs synthetic DeiT
training with a saved checkpoint and at least one optimizer update. The
CUDA AMP smoke uses eight batches to allow the scale to recover from initial
overflows. The training history counts skipped AMP updates separately.
In the PBS log, check for the GPU
name and `Smoke passed` and confirm `Exit_status = 0`. It uses scratch
initialization and needs no biometric data or pretrained weights.

ConvNeXt-Femto and the matched-width ConvNeXt use BF16 for CUDA training.
In a scratch pilot with letterboxed images, FP16 overflowed during the ConvNeXt
backward pass and skipped the entire first epoch. The model configs request
BF16 for its wider exponent range. Training uses FP32 when the selected GPU
lacks native BF16 support. Check the effective `precision` in `history.json`.

## Train one model and evaluate its checkpoint

Create the frozen protocols with `scripts/prepare_protocols.py --split val`
using the same model YAML and data overrides as training. Run this preparatory
step on a CPU allocation. Replace `ID` below with the printed protocol directory.

```bash
mkdir -p runs
printf 'protocol:\n  validation_calibration_fraction: 0.5\n' > runs/meta-validation.yaml
.venv/bin/python scripts/prepare_protocols.py \
  --config configs/experiments/deit_tiny.yaml --override runs/meta-validation.yaml --split val
```

Back on the frontend, submit from the checkout.

```bash
protocols=runs/protocols/ID
output=checkpoints/deit-meta
mkdir -p runs/deit-meta

training_job=$(qsub -l walltime="$(bash jobs/walltime.sh 18:00:00)" \
  -v "JOB_MAX_WALL_HOURS=18,JOB_CONFIG=configs/experiments/deit_tiny.yaml,JOB_OVERRIDE=runs/meta-validation.yaml,JOB_VALIDATION=$protocols/val-selection-closed.json,JOB_CALIBRATION_PROTOCOL=$protocols/val-calibration-closed.json,JOB_OUTPUT=$output" \
  jobs/train.pbs)
qstat -f "$training_job"

# Run this after history.json and stopping.json confirm full training.
calibration_job=$(qsub -l walltime="$(bash jobs/walltime.sh 04:00:00)" \
  -v "JOB_MODE=calibrate,JOB_CHECKPOINT=$output/best.pt,JOB_INPUT=$protocols/val-calibration-closed.json,JOB_OUTPUT=runs/deit-meta/calibration.json" \
  jobs/evaluate.pbs)

qsub -W "depend=afterok:$calibration_job" \
  -l walltime="$(bash jobs/walltime.sh 04:00:00)" \
  -v "JOB_CHECKPOINT=$output/best.pt,JOB_INPUT=$protocols/val-selection-open.json,JOB_CALIBRATION=runs/deit-meta/calibration.json,JOB_OUTPUT=runs/deit-meta/val-open.json" \
  jobs/evaluate.pbs
```

Submitting the same training command resumes from its `latest.pt` if present.
Use the same repository revision, YAML and runtime settings on resume. For
disjoint validation pools, set `JOB_VALIDATION` to the selection closed
protocol and `JOB_CALIBRATION_PROTOCOL` to the calibration closed protocol.
Use the latter in the separate calibration job too. Eval JSON outputs require
a fresh path. For final test scoring, pass `JOB_SPLIT=test,JOB_FINAL_TEST=1`
and `JOB_FINAL_MANIFEST` with the frozen study's `final-test.json`, test protocol
and saved validation calibration. To pass the
rectangle or explanation options, set `JOB_OCCLUSION_PERCENT` and
`JOB_OCCLUSION_RECTANGLES`, or `JOB_VERIFY_EXPLANATIONS=attention` or `score`.

`JOB_OVERRIDE` is one YAML overlay per job. For training it can contain data,
model or schedule settings. The job applies its device and thread settings
last. For evaluation this override is restricted to extraction batch size as
in the normal CLI. `JOB_THREADS` defaults to 4 and controls the training
runtime and shell thread defaults. Evaluators also restore the checkpoint's
PyTorch thread count, so allocate enough CPU cores for that checkpoint.

The training deadline uses observed epoch costs after the first epoch.
Resubmit the same job to resume with a fresh deadline. For a staged dataset,
set `JOB_DATA_ROOT` and optionally
`JOB_DATA_MANIFEST` to the relocated copy of the original data.

## Run a study

Copy `configs/studies/finger_vein.yaml` to a private study YAML, for example
`runs/meta-study.yaml`, and set its existing `overrides` section to include:

```yaml
overrides:
  runtime:
    device: "cuda:0"
    num_threads: 4
  protocol:
    validation_calibration_fraction: 0.5
```

The study freezes the configured device and thread count. Use a CPU allocation
for `plan`, `select` and `report` by overriding the GPU resource request.
Use the GPU defaults for training and evaluation of the GPU plan.

```bash
study=runs/studies/finger-vein-meta
cpu='select=1:ncpus=4:mem=8gb:scratch_local=2gb'

qsub -l "$cpu" -l walltime="$(bash jobs/walltime.sh 00:30:00)" \
  -v "JOB_MODE=plan,JOB_MANIFEST=runs/meta-study.yaml,JOB_OUTPUT=$study" jobs/experiments.pbs

# Set run_id to the ID printed by plan for the current iteration.
qsub -l walltime="$(bash jobs/walltime.sh 18:00:00)" \
  -v "JOB_MODE=train,JOB_MAX_WALL_HOURS=18,JOB_OUTPUT=$study,JOB_RUN_ID=$run_id" jobs/experiments.pbs
# After trained.json and its matching best.pt exist, evaluate that run.
qsub -l walltime="$(bash jobs/walltime.sh 04:00:00)" \
  -v "JOB_MODE=evaluate,JOB_OUTPUT=$study,JOB_RUN_ID=$run_id" jobs/experiments.pbs
# After the 12 embedding-selection candidates pass closed validation.
qsub -l "$cpu" -l walltime="$(bash jobs/walltime.sh 00:30:00)" \
  -v "JOB_MODE=select,JOB_OUTPUT=$study" jobs/experiments.pbs
# Repeat train and evaluate for the newly planned embedding variants.

qsub -l "$cpu" -l walltime="$(bash jobs/walltime.sh 01:00:00)" \
  -v "JOB_MODE=report,JOB_OUTPUT=$study" jobs/experiments.pbs
```

Use `JOB_RUN_ID` to target one run in training, validation, or benchmarking.
Targeted phases share a study lock and exclusively lock their own run.
Planning, selection, reports and full-study phases take an exclusive study
lock. A conflicting job exits immediately, and the training deadline starts
after the study lock is acquired. Keep the initial GPU profiles sequential.
Before submitting parallel jobs, verify cross-node locks on the same storage
with `jobs/check-locks.pbs`. If a job reaches its
walltime, resubmit the same phase to skip completed work and resume from the
most recent saved checkpoint. An optional `JOB_MODE=benchmark` also needs
`JOB_IMAGE`; it accepts `JOB_WARMUP` and `JOB_ITERATIONS`. Final study test
scoring uses `JOB_MODE=evaluate,JOB_SPLIT=test,JOB_FINAL_TEST=1` for the full
frozen run list. Estimate benchmark and final-test duration from validation
measurements at the intended scope. Supply those estimates in `HH:MM:SS`.

```bash
benchmark_walltime=$(bash jobs/walltime.sh "$benchmark_expected") &&
qsub -l walltime="$benchmark_walltime" \
  -v "JOB_MODE=benchmark,JOB_OUTPUT=$study,JOB_IMAGE=$benchmark_image,JOB_RUN_ID=$run_id" \
  jobs/experiments.pbs

# After all validation and final-test decisions are frozen.
final_test_walltime=$(bash jobs/walltime.sh "$final_test_expected") &&
qsub -l walltime="$final_test_walltime" \
  -v "JOB_MODE=evaluate,JOB_SPLIT=test,JOB_FINAL_TEST=1,JOB_OUTPUT=$study" \
  jobs/experiments.pbs
```

The reports are in `$study/report`.

### First formal training batch

Once the [padding audit](../plan.md#p0-verify-letterbox-padding-before-scaling-up-training)
is recorded, work in `~/attention-is-all-you-face-lockfix-20261123`. Prepare
`runs/meta-study.yaml` using the overrides above. Keep the source,
preprocessing, data and training settings fixed across all study phases.

```bash
cd "$HOME/attention-is-all-you-face-lockfix-20261123"
study=runs/studies/finger-vein-a40
launcher="$PWD/runs/python-profile"
cpu='select=1:ncpus=4:mem=8gb:scratch_local=2gb'
gpu='select=1:ncpus=4:mem=12gb:ngpus=1:gpu_mem=8gb:gpu_cap=compute_80:scratch_local=4gb'

qsub -l "$cpu" -l walltime="$(bash jobs/walltime.sh 00:30:00)" \
  -v "JOB_MODE=plan,JOB_MANIFEST=runs/meta-study.yaml,JOB_OUTPUT=$study,JOB_PYTHON=$launcher" \
  jobs/experiments.pbs
```

After planning, list the first three run IDs from the frozen plan.

```bash
python3 - "$study/study.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as file:
    plan = json.load(file)
for run in plan["runs"]:
    config = run["config"]
    model = config["model"]
    if (
        "core" in run["groups"]
        and config["runtime"]["seed"] == 42
        and config["data"]["subset_fraction"] == 0.25
        and model["initialization"] == "imagenet"
        and model["input_size"] == 224
        and model["embedding_dim"] == 256
    ):
        print(run["model"], run["id"])
PY
```

Set `run_id` to one of the printed IDs. The first batch starts with an
expected training budget of two hours per run and a PBS walltime of two
hours and 30 minutes. Use the measured epoch times to revisit the budget
after these runs. The tactical budget does not change the frozen epoch
schedule. If the run pauses, resubmit that same command.

```bash
qsub -l "$gpu" -l walltime="$(bash jobs/walltime.sh 02:00:00)" \
  -v "JOB_MODE=train,JOB_OUTPUT=$study,JOB_RUN_ID=$run_id,JOB_MAX_WALL_HOURS=2,JOB_PYTHON=$launcher" \
  jobs/experiments.pbs

# After trained.json exists and is bound to best.pt.
qsub -l "$gpu" -l walltime="$(bash jobs/walltime.sh 00:30:00)" \
  -v "JOB_MODE=evaluate,JOB_SPLIT=val,JOB_OUTPUT=$study,JOB_RUN_ID=$run_id,JOB_PYTHON=$launcher" \
  jobs/experiments.pbs
```

Check for `calibration.json`, `val-closed.json` and `val-open.json` in
`$study/runs/$run_id` after evaluation. The validation time is a starting
estimate. Budget for the extra occlusion grid if enabled. Reuse this
train/evaluate pattern for the remaining IDs in [the iteration order](../experiments.md#training-counts).

## Profile GPU training before choosing resources

From a checkout with prepared data and a working CUDA environment, submit a
single profile job after the synthetic smoke passes. Use the credential
launcher described above if the pretrained weights need a Hugging Face token.

```bash
qsub -l walltime="$(bash jobs/walltime.sh 00:20:00)" \
  -v "JOB_OUTPUT=runs/profile-first" jobs/profile.pbs
```

This runs two validation-only epochs per architecture at
25% / ImageNet / seed 42 / 224, and one epoch per architecture at 100% / 288.
DeiT at 25% pauses explicitly after its first epoch and starts a fresh
process from `latest.pt`. The profile checks epoch-boundary recovery with
the same config and protocols. It records the GPU in `gpu.csv`, both pause
artifacts and the histories in `profile-summary.json`. For each epoch,
compare training time, validation time, checkpoint time, AMP update counts,
and CUDA allocated/reserved memory peaks. These are short profiles for
resource sizing. The repeat profile now requests 4 CPUs, 12 GB host RAM and
one GPU with at least 8 GB VRAM and compute capability 8.0 or newer. The
application budget is 20 minutes with 25 minutes reserved in PBS. Set
`JOB_PROFILE_MINUTES` and the corresponding PBS walltime when using another
budget. Stage or extract prepared data in a CPU allocation when practical.

### Audit padding on the profile checkpoints

Run `measure` in a CPU allocation and `probe` in a GPU allocation from a
checkout that includes `scripts/audit_padding.py`. Set `profile` to the profile
output directory and take the three protocol paths from its `protocols.json`.
Use the same three paths for every checkpoint.

```bash
# In a GPU allocation, after setting profile to the saved output directory
readarray -t protocol_paths < <(python3 - "$profile/protocols.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as file:
    protocols = json.load(file)
for name in ("val-selection-closed", "val-selection-open", "val-calibration-closed"):
    print(protocols[name])
PY
)
.venv-cuda/bin/python scripts/audit_padding.py probe --device cuda:0 \
  --checkpoint "$profile/quarter/deit_tiny/best.pt" \
  --closed-protocol "${protocol_paths[0]}" --open-protocol "${protocol_paths[1]}" \
  --calibration-protocol "${protocol_paths[2]}" \
  --output runs/padding-probe/quarter-deit_tiny
```

Repeat for DeiT, SHViT and ConvNeXt under `quarter/` and `full288/`, with a
fresh output directory per checkpoint. The command saves the checkpoint's
calibration using its configured target FMR before scoring any padding
variants. Compare the report's closed and open protocol IDs across all six
checkpoints. Record the preprocessing decision before planning the formal
study. If the checkpoint's recorded data path is unavailable, pass
`--data-root` for the relocated prepared data and optionally `--data-manifest`.
[Local audit usage](../README.md#letterbox-padding-audit)

### A40 resource baseline

PBS job `25887646.pbs-m1.metacentrum.cz` completed all six profiles in
11 min 36 s, including data extraction and model setup. PBS reported a peak
of 6.40 GiB host RAM. The largest PyTorch CUDA reservation was 3.02 GiB.
These observations apply to the measured ImageNet configurations and batch
settings. Keep broader study defaults for unprofiled configurations.

| Setting | Model | Training / validation / checkpoint per epoch | Peak reserved VRAM |
|---|---|---:|---:|
| 25% / 224 | DeiT-Tiny | 14.7 / 6.3 / 0.55 s | 1.51 GiB |
| 25% / 224 | SHViT-S1 | 5.5 / 5.2 / 0.44 s | 0.68 GiB |
| 25% / 224 | ConvNeXt-Femto | 6.1 / 5.6 / 0.52 s | 1.94 GiB |
| 100% / 288 | DeiT-Tiny | 104.2 / 7.3 / 0.56 s | 2.36 GiB |
| 100% / 288 | SHViT-S1 | 31.2 / 5.9 / 0.69 s | 1.13 GiB |
| 100% / 288 | ConvNeXt-Femto | 33.6 / 6.6 / 0.55 s | 3.02 GiB |

The 25% rows use the second epoch. At 200 epochs, extrapolating these
rates gives about 39 GPU-hours across the six settings and three seeds,
or about 49 reserved GPU-hours with 25% headroom before allowing for
per-job setup. This estimate covers 18 measured-setting runs. Update it
from longer runs before budgeting the full matrix.

## Verify cross-node locks before parallel jobs

```bash
qsub -l walltime="$(bash jobs/walltime.sh 00:08:00)" \
  -v "JOB_OUTPUT=runs/locks-first,JOB_PYTHON=$PWD/.venv/bin/python" jobs/check-locks.pbs
```

Pass an absolute path to a project interpreter visible on both nodes.
The CPU job requests two distinct nodes. It checks that a different run
can proceed, the same run and whole-study phases are blocked, and both
nodes see identical shared JSON. Check the log for both hostnames and
`Cross-node study locks and shared artifact passed.`.

For a CPU-only run, use the CPU resource request and pass `JOB_DEVICE=cpu`
for train, evaluate or benchmark. A CPU study must be planned with a CPU
runtime. Use `qstat -u "$USER"` to monitor submitted jobs and `qstat -xf JOB_ID`
to inspect their exit status. [MetaCentrum PBS commands](https://docs.metacentrum.cz/en/docs/computing/resources/pbs-commands)
