#!/usr/bin/env bash
# Shared setup for the PBS entry points. Source from the repository root.
PROJECT_DIR="$(cd "${PROJECT_DIR:-${PBS_O_WORKDIR:-$PWD}}" && pwd)"
export PROJECT_DIR
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"

job_error() {
    printf '%s\n' "$*" >&2
    exit 2
}

job_abs_path() {
    local target=$1
    if [[ $target == /* ]]; then
        printf '%s\n' "$target"
    else
        printf '%s/%s\n' "$PROJECT_DIR" "$target"
    fi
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

job_stage_out_hook=""
job_cleanup_done=0

job_cleanup() {
    if [[ $job_cleanup_done -eq 1 ]]; then
        return 0
    fi
    job_cleanup_done=1
    if [[ -n $job_stage_out_hook ]] && declare -F "$job_stage_out_hook" >/dev/null 2>&1; then
        "$job_stage_out_hook" || echo "[$(date -Is)] WARNING: stage-out hook failed" >&2
    fi
    if [[ -n ${job_tmp:-} && -d ${job_tmp:-} ]]; then
        rm -rf -- "$job_tmp"
    fi
    if [[ -n ${SCRATCHDIR:-} ]] && command -v clean_scratch >/dev/null 2>&1; then
        clean_scratch || true
    fi
}

job_sync_dir() {
    local src=$1
    local dst=$2
    mkdir -p "$dst"
    if command -v rsync >/dev/null 2>&1; then
        rsync -a --exclude='.lock' --exclude='.pbs-train.lock' "$src/" "$dst/"
    else
        cp -a "$src/." "$dst/"
        rm -f "$dst/.lock" "$dst/.pbs-train.lock"
    fi
}

job_stage_dataset() {
    local current=${JOB_DATA_ROOT:-}
    if [[ -n $current ]]; then
        job_data_root=$(job_abs_path "$current")
        return 0
    fi
    if [[ -n ${SCRATCHDIR:-} && -d "$PROJECT_DIR/datasets/prepared" ]]; then
        job_data_root="$SCRATCHDIR/prepared"
        if [[ ! -f "$job_data_root/manifest.csv" ]]; then
            mkdir -p "$job_data_root"
            echo "[$(date -Is)] Staging datasets/prepared -> $job_data_root"
            cp -a "$PROJECT_DIR/datasets/prepared/." "$job_data_root/"
        fi
        return 0
    fi
    job_data_root=""
}

job_stage_study_in() {
    local persist_study=$1
    local scratch_study=$2
    shift 2
    mkdir -p "$scratch_study/runs"
    local meta
    for meta in study.json embedding-selection.json final-test.json inputs.json; do
        if [[ -f "$persist_study/$meta" ]]; then
            cp -a "$persist_study/$meta" "$scratch_study/$meta"
        fi
    done
    if [[ -d "$persist_study/protocols" ]]; then
        cp -a "$persist_study/protocols" "$scratch_study/protocols"
    fi
    local rid
    for rid in "$@"; do
        [[ -n $rid ]] || continue
        if [[ -d "$persist_study/runs/$rid" ]]; then
            mkdir -p "$scratch_study/runs/$rid"
            job_sync_dir "$persist_study/runs/$rid" "$scratch_study/runs/$rid"
        fi
    done
}

job_stage_study_out() {
    local scratch_study=$1
    local persist_study=$2
    shift 2
    mkdir -p "$persist_study/runs"
    if [[ -d "$scratch_study/protocols" ]]; then
        mkdir -p "$persist_study/protocols"
        if command -v rsync >/dev/null 2>&1; then
            rsync -a --ignore-existing "$scratch_study/protocols/" "$persist_study/protocols/"
        else
            cp -an "$scratch_study/protocols/." "$persist_study/protocols/" 2>/dev/null || true
        fi
    fi
    local rid
    for rid in "$@"; do
        [[ -n $rid ]] || continue
        if [[ -d "$scratch_study/runs/$rid" ]]; then
            echo "[$(date -Is)] Staging run $rid -> $persist_study/runs/$rid"
            job_sync_dir "$scratch_study/runs/$rid" "$persist_study/runs/$rid"
        fi
    done
}

job_init() {
    case "$JOB_DEVICE" in
        cpu|cuda) ;;
        cuda:*) [[ ${JOB_DEVICE#cuda:} =~ ^[0-9]+$ ]] || job_error "Invalid JOB_DEVICE: $JOB_DEVICE" ;;
        *) job_error "JOB_DEVICE must be cpu, cuda or cuda:N" ;;
    esac
    job_threads=${JOB_THREADS:-4}
    [[ $job_threads =~ ^[1-9][0-9]*$ ]] || job_error "JOB_THREADS must be a positive integer"
    local default_python="$PROJECT_DIR/.venv-cuda/bin/python"
    if [[ $JOB_DEVICE == cpu ]]; then
        default_python="$PROJECT_DIR/.venv/bin/python"
    fi
    local py_spec=${JOB_PYTHON:-$default_python}
    if [[ $py_spec == */* ]]; then
        job_python=$(job_abs_path "$py_spec")
    else
        job_python=$(command -v "$py_spec" || true)
    fi
    [[ -n $job_python && -x $job_python ]] || job_error "Python is not executable: $py_spec. See jobs/README.md."

    job_tmp=$(mktemp -d "${SCRATCHDIR:-${TMPDIR:-/tmp}}/finger-vein.XXXXXXXX")
    trap 'job_cleanup' EXIT
    trap 'job_cleanup; exit 143' TERM
    trap 'job_cleanup; exit 130' INT
    export TMPDIR="$job_tmp"
    export MPLCONFIGDIR="$job_tmp/matplotlib"
    export OMP_NUM_THREADS="$job_threads" MKL_NUM_THREADS="$job_threads"
    export HF_HOME="${HF_HOME:-$PROJECT_DIR/.cache/huggingface}"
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
