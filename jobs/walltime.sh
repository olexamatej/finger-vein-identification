#!/usr/bin/env bash
# Convert a positive expected duration to PBS walltime with configurable headroom.
set -euo pipefail

expected=${1:-}
headroom=${2:-25}
if [[ $# -lt 1 || $# -gt 2 || ! $headroom =~ ^[0-9]{1,2}$ ||
      ! $expected =~ ^([0-9]{1,6}):([0-5][0-9]):([0-5][0-9])$ ]]; then
    printf 'Usage: bash jobs/walltime.sh HH:MM:SS [headroom_percent]\n' >&2
    exit 2
fi

expected_seconds=$((10#${BASH_REMATCH[1]} * 3600 + 10#${BASH_REMATCH[2]} * 60 + 10#${BASH_REMATCH[3]}))
if (( expected_seconds == 0 )); then
    printf 'Expected duration must be positive.\n' >&2
    exit 2
fi

reserved_seconds=$(((expected_seconds * (100 + 10#$headroom) + 99) / 100))
if (( reserved_seconds >= 24 * 3600 )); then
    printf 'PBS walltime including headroom must be strictly below 24 hours. Split the work into shorter jobs.\n' >&2
    exit 2
fi
printf '%02d:%02d:%02d\n' "$((reserved_seconds / 3600))" "$((reserved_seconds / 60 % 60))" "$((reserved_seconds % 60))"
