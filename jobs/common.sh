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
    local status=0
    if [[ -n $job_stage_out_hook ]] && declare -F "$job_stage_out_hook" >/dev/null 2>&1; then
        if ! "$job_stage_out_hook"; then
            echo "[$(date -Is)] ERROR: stage-out hook failed" >&2
            status=1
        fi
    fi
    if [[ -n ${job_tmp:-} && -d ${job_tmp:-} ]]; then
        rm -rf -- "$job_tmp"
    fi
    if [[ -n ${SCRATCHDIR:-} ]] && command -v clean_scratch >/dev/null 2>&1; then
        clean_scratch || true
    fi
    return "$status"
}

job_sync_dir() {
    local src=$1
    local dst=$2
    mkdir -p "$dst" || return
    if command -v rsync >/dev/null 2>&1; then
        rsync -a --exclude='.lock' --exclude='.pbs-train.lock' "$src/" "$dst/"
    else
        tar -C "$src" --exclude='.lock' --exclude='.pbs-train.lock' -cf - . |
            tar -C "$dst" -xf -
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
    for meta in study.json embedding-selection.json final-test.json inputs.json val-protocols.json test-protocols.json; do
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
    mkdir -p "$persist_study/runs" || return
    if [[ -d "$scratch_study/protocols" ]]; then
        job_sync_dir "$scratch_study/protocols" "$persist_study/protocols" || return
    fi
    local meta
    for meta in inputs.json val-protocols.json; do
        if [[ -f "$scratch_study/$meta" ]]; then
            rsync -a --ignore-existing "$scratch_study/$meta" "$persist_study/" || return
        fi
    done
    local rid
    for rid in "$@"; do
        [[ -n $rid ]] || continue
        if [[ -d "$scratch_study/runs/$rid" ]]; then
            echo "[$(date -Is)] Staging run $rid -> $persist_study/runs/$rid"
            job_sync_dir "$scratch_study/runs/$rid" "$persist_study/runs/$rid" || return
        fi
    done
}

job_require_study_scratch() {
    [[ ${SCRATCHDIR:-} == /* && -d $SCRATCHDIR && -w $SCRATCHDIR ]] ||
        job_error "The study requires an allocated, writable SCRATCHDIR"
    [[ $SCRATCHDIR != /storage && $SCRATCHDIR != /storage/* ]] ||
        job_error "Study scratch must be node-local, got $SCRATCHDIR"
    SCRATCHDIR=$(realpath -e -- "$SCRATCHDIR")
    [[ $SCRATCHDIR != / && $(stat -f -c %T -- "$SCRATCHDIR") != nfs ]] ||
        job_error "Study scratch must be node-local, got $SCRATCHDIR"
    command -v rsync >/dev/null || job_error "Study staging requires rsync"
    export PYTHONDONTWRITEBYTECODE=1
}

job_stage_study_dataset() {
    local source
    job_data_root="$SCRATCHDIR/prepared"
    mkdir -p "$job_data_root"
    if [[ -n ${JOB_DATA_ARCHIVE:-} ]]; then
        [[ -z ${JOB_DATA_ROOT:-} ]] || job_error "Use either JOB_DATA_ARCHIVE or JOB_DATA_ROOT"
        source=$(job_abs_path "$JOB_DATA_ARCHIVE")
        [[ -f $source ]] || job_error "Prepared dataset archive is missing: $source"
        echo "[$(date -Is)] Extracting prepared dataset archive -> $job_data_root"
        tar --no-same-owner -xf "$source" -C "$job_data_root"
    else
        source=$(job_abs_path "${JOB_DATA_ROOT:-datasets/prepared}")
        [[ -d $source ]] || job_error "Prepared dataset directory is missing: $source"
        echo "[$(date -Is)] Staging prepared dataset -> $job_data_root"
        cp -aL "$source/." "$job_data_root/"
    fi
    if [[ -n ${JOB_DATA_MANIFEST:-} ]]; then
        cp -- "$(job_abs_path "$JOB_DATA_MANIFEST")" "$job_data_root/job-manifest.csv"
        job_data_manifest="$job_data_root/job-manifest.csv"
    fi
    [[ -f ${job_data_manifest:-$job_data_root/manifest.csv} ]] ||
        job_error "Prepared dataset manifest is missing in $job_data_root"
    echo "[$(date -Is)] Prepared dataset staged"
}

job_stage_study_hf_cache() {
    local source="$HF_HOME/hub"
    [[ -d $source ]] || job_error "Offline Hugging Face Hub cache is missing: $source"
    mkdir -p "$job_tmp/huggingface/hub"
    echo "[$(date -Is)] Staging offline Hugging Face cache -> $job_tmp/huggingface"
    cp -a "$source/." "$job_tmp/huggingface/hub/"
    export HF_HOME="$job_tmp/huggingface"
    export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
    unset TRANSFORMERS_CACHE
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
    trap 'job_cleanup || exit 1' EXIT
    trap 'exit 143' TERM
    trap 'exit 130' INT
    export TMPDIR="$job_tmp"
    export MPLCONFIGDIR="$job_tmp/matplotlib"
    export XDG_CACHE_HOME="$job_tmp/cache" CUDA_CACHE_PATH="$job_tmp/cuda-cache"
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
