#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

# Use an existing uv installation, or bootstrap it locally without changing shell profiles.
if command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
else
    UV_BIN="$PROJECT_ROOT/.tools/bin/uv"
    if [[ ! -x "$UV_BIN" ]]; then
        if ! command -v curl >/dev/null 2>&1; then
            echo "Install curl or uv, then rerun setup.sh." >&2
            exit 1
        fi
        curl -LsSf https://astral.sh/uv/install.sh |
            env UV_UNMANAGED_INSTALL="$PROJECT_ROOT/.tools/bin" sh
    fi
fi

# Keep downloaded Python installations and caches local to the project.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PROJECT_ROOT/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PROJECT_ROOT/.tools/python}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}"
export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-5}"

# Git cannot preserve empty directories; recreate the private data folder locally.
mkdir -p "$PROJECT_ROOT/datasets"

"$UV_BIN" sync --locked "$@"

printf '\nSetup complete. Activate the environment with:\n  source "%s/.venv/bin/activate"\n' "$PROJECT_ROOT"
printf 'uv executable: %s\n' "$UV_BIN"
