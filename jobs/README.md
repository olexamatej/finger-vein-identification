# Running on MetaCentrum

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

## Python environments

Create the environment once on MetaCentrum before submitting jobs. Use
`bash setup.sh` for a CPU environment. The project lock selects CPU PyTorch,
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

## Train one model and evaluate its checkpoint

Create the frozen protocols with `scripts/prepare_protocols.py --split val`
using the same model YAML and data overrides as training. Run this preparatory
step on a CPU allocation. Replace `ID` below with the printed protocol directory.

```bash
.venv/bin/python scripts/prepare_protocols.py \
  --config configs/experiments/deit_tiny.yaml --split val
protocols=runs/protocols/ID
output=checkpoints/deit-meta

training_job=$(qsub -v "JOB_CONFIG=configs/experiments/deit_tiny.yaml,JOB_VALIDATION=$protocols/val-closed.json,JOB_OUTPUT=$output" jobs/train.pbs)

calibration_job=$(qsub -W "depend=afterok:$training_job" \
  -v "JOB_MODE=calibrate,JOB_CHECKPOINT=$output/best.pt,JOB_INPUT=$protocols/val-closed.json,JOB_OUTPUT=runs/deit-meta/calibration.json" \
  jobs/evaluate.pbs)

qsub -W "depend=afterok:$calibration_job" \
  -v "JOB_CHECKPOINT=$output/best.pt,JOB_INPUT=$protocols/val-open.json,JOB_CALIBRATION=runs/deit-meta/calibration.json,JOB_OUTPUT=runs/deit-meta/val-open.json" \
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

Set `JOB_MAX_WALL_HOURS` for either training wrapper below the PBS walltime,
with margin for setup, the first epoch, validation and storage. This soft
budget uses observed epoch costs after the first epoch. Resubmit with a new
budget to resume. For a staged dataset, set `JOB_DATA_ROOT` and optionally
`JOB_DATA_MANIFEST` to the relocated copy of the original data.

## Run a study

Copy `configs/studies/finger_vein.yaml` to a private study YAML, for example
`runs/meta-study.yaml`, and set its existing `overrides` section to include:

```yaml
overrides:
  runtime:
    device: "cuda:0"
    num_threads: 4
```

The study freezes the configured device and thread count. Use a CPU allocation
for `plan`, `select` and `report` by overriding the GPU resource request.
Use the GPU defaults for training and evaluation of the GPU plan.

```bash
study=runs/studies/finger-vein-meta
cpu='select=1:ncpus=4:mem=8gb:scratch_local=2gb'

qsub -l "$cpu" -l walltime=00:30:00 \
  -v "JOB_MODE=plan,JOB_MANIFEST=runs/meta-study.yaml,JOB_OUTPUT=$study" jobs/experiments.pbs

# Submit each phase after the previous one has completed successfully.
qsub -v "JOB_MODE=train,JOB_OUTPUT=$study" jobs/experiments.pbs
qsub -v "JOB_MODE=evaluate,JOB_OUTPUT=$study" jobs/experiments.pbs
qsub -l "$cpu" -l walltime=00:30:00 \
  -v "JOB_MODE=select,JOB_OUTPUT=$study" jobs/experiments.pbs
# Repeat train and evaluate for the newly planned embedding variants.

qsub -l "$cpu" -l walltime=01:00:00 \
  -v "JOB_MODE=report,JOB_OUTPUT=$study" jobs/experiments.pbs
```

The study serializes phases that use the same output directory. Avoid
submitting simultaneous jobs for that directory. Use `JOB_RUN_ID` to target
one run in training, validation, or benchmarking. If a job reaches its
walltime, resubmit the same phase to skip completed work and resume from the
most recent saved checkpoint. An optional `JOB_MODE=benchmark` also needs
`JOB_IMAGE`; it accepts `JOB_WARMUP` and `JOB_ITERATIONS`. Final study test
scoring uses `JOB_MODE=evaluate,JOB_SPLIT=test,JOB_FINAL_TEST=1` for the full
frozen run list. The reports are in `$study/report`.

For a CPU-only run, use the CPU resource request and pass `JOB_DEVICE=cpu`
for train, evaluate or benchmark. A CPU study must be planned with a CPU
runtime. Use `qstat -u "$USER"` to monitor submitted jobs and `qstat -xf JOB_ID`
to inspect their exit status. [MetaCentrum PBS commands](https://docs.metacentrum.cz/en/docs/computing/resources/pbs-commands)
