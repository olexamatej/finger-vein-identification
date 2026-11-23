# Running on MetaCentrum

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

## Walltime for every submission

Set PBS walltime to **expected elapsed time × 1.25**, rounded up to a whole
second. Include setup, validation and checkpoint writes in the estimate.
Use the measured time for the specific phase once it is available.

| Job | Initial estimate | PBS walltime |
|---|---:|---:|
| Training | 20 h | 25 h |
| Standalone evaluation | 4 h | 5 h |
| GPU smoke | 10 min | 12 min 30 s |
| Study plan or selection | 30 min | 37 min 30 s |
| Study report | 1 h | 1 h 15 min |

Both training wrappers default to the cooperative limit
`JOB_MAX_WALL_HOURS=20`. If you change that limit, set the matching PBS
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

The smoke job checks CUDA in the allocation and runs one synthetic DeiT
training step with a saved checkpoint. In the PBS log, check for the GPU
name and `Smoke passed` and confirm `Exit_status = 0`. It uses scratch
initialization and needs no biometric data or pretrained weights.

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

training_job=$(qsub -l walltime="$(bash jobs/walltime.sh 20:00:00)" \
  -v "JOB_MAX_WALL_HOURS=20,JOB_CONFIG=configs/experiments/deit_tiny.yaml,JOB_OVERRIDE=runs/meta-validation.yaml,JOB_VALIDATION=$protocols/val-selection-closed.json,JOB_CALIBRATION_PROTOCOL=$protocols/val-calibration-closed.json,JOB_OUTPUT=$output" \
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
qsub -l walltime="$(bash jobs/walltime.sh 20:00:00)" \
  -v "JOB_MODE=train,JOB_MAX_WALL_HOURS=20,JOB_OUTPUT=$study,JOB_RUN_ID=$run_id" jobs/experiments.pbs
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

The study serializes phases that use the same output directory. Avoid
submitting simultaneous jobs for that directory. Use `JOB_RUN_ID` to target
one run in training, validation, or benchmarking. If a job reaches its
walltime, resubmit the same phase to skip completed work and resume from the
most recent saved checkpoint. An optional `JOB_MODE=benchmark` also needs
`JOB_IMAGE`; it accepts `JOB_WARMUP` and `JOB_ITERATIONS`. Final study test
scoring uses `JOB_MODE=evaluate,JOB_SPLIT=test,JOB_FINAL_TEST=1` for the full
frozen run list. Estimate benchmark and final-test duration from validation
measurements at the intended scope. Supply those estimates in `HH:MM:SS`.

```bash
qsub -l walltime="$(bash jobs/walltime.sh "$benchmark_expected")" \
  -v "JOB_MODE=benchmark,JOB_OUTPUT=$study,JOB_IMAGE=$benchmark_image,JOB_RUN_ID=$run_id" \
  jobs/experiments.pbs

# After all validation and final-test decisions are frozen.
qsub -l walltime="$(bash jobs/walltime.sh "$final_test_expected")" \
  -v "JOB_MODE=evaluate,JOB_SPLIT=test,JOB_FINAL_TEST=1,JOB_OUTPUT=$study" \
  jobs/experiments.pbs
```

The reports are in `$study/report`.

For a CPU-only run, use the CPU resource request and pass `JOB_DEVICE=cpu`
for train, evaluate or benchmark. A CPU study must be planned with a CPU
runtime. Use `qstat -u "$USER"` to monitor submitted jobs and `qstat -xf JOB_ID`
to inspect their exit status. [MetaCentrum PBS commands](https://docs.metacentrum.cz/en/docs/computing/resources/pbs-commands)
