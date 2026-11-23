#!/usr/bin/env bash
# Shared setup for the PBS entry points. Source from the repository root.
job_error() {
    printf '%s\n' "$*" >&2
    exit 2
}

job_training_hours() {
    local hours=${JOB_MAX_WALL_HOURS:-18}
    if ! awk -v hours="$hours" 'BEGIN {
        exit !(hours ~ /^([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$/ &&
               hours + 0 > 0 && hours * 4500 <= 86399)
    }'; then
        job_error "JOB_MAX_WALL_HOURS must be positive and leave 25% headroom within a PBS walltime below 24 hours"
    fi
    printf '%s\n' "$hours"
}

job_init() {
    case "$JOB_DEVICE" in
        cpu|cuda) ;;
        cuda:*) [[ ${JOB_DEVICE#cuda:} =~ ^[0-9]+$ ]] || job_error "Invalid JOB_DEVICE: $JOB_DEVICE" ;;
        *) job_error "JOB_DEVICE must be cpu, cuda or cuda:N" ;;
    esac
    job_threads=${JOB_THREADS:-4}
    [[ $job_threads =~ ^[1-9][0-9]*$ ]] || job_error "JOB_THREADS must be a positive integer"
    local default_python=.venv-cuda/bin/python
    if [[ $JOB_DEVICE == cpu ]]; then
        default_python=.venv/bin/python
    fi
    job_python=${JOB_PYTHON:-$default_python}
    [[ -x $job_python ]] || job_error "Python is not executable: $job_python. See jobs/README.md."

    job_tmp=$(mktemp -d "${SCRATCHDIR:-${TMPDIR:-/tmp}}/finger-vein.XXXXXXXX")
    trap 'rm -rf -- "$job_tmp"' EXIT
    trap 'exit 143' TERM
    trap 'exit 130' INT
    export MPLCONFIGDIR="$job_tmp/matplotlib"
    export OMP_NUM_THREADS="$job_threads" MKL_NUM_THREADS="$job_threads"
    export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
    export WANDB_MODE="${WANDB_MODE:-disabled}"

    "$job_python" - "$JOB_DEVICE" <<'PY'
import sys

if sys.version_info[:2] != (3, 12):
    raise SystemExit("This project requires Python 3.12")
if sys.argv[1] == "cpu":
    print(f"Python {sys.version.split()[0]}; cpu", flush=True)
    raise SystemExit(0)

import torch

device = torch.device(sys.argv[1])
index = device.index if device.index is not None else 0
if not torch.cuda.is_available() or index >= torch.cuda.device_count():
    raise SystemExit(f"{device} is unavailable. Check the GPU allocation and CUDA-enabled PyTorch environment.")
try:
    torch.ones(1, device=device).add_(1)
    torch.cuda.synchronize(device)
except RuntimeError as error:
    raise SystemExit(f"CUDA could not execute on {device}: {error}") from error
print(f"PyTorch {torch.__version__}; {device}: {torch.cuda.get_device_name(index)}", flush=True)
PY
}
