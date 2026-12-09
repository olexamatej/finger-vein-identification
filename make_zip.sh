#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
login=xolexa03
max_bytes=20000000

if (( $# > 1 )) || [[ ${1:-} == --help ]]; then
    printf 'Usage: bash make_zip.sh [path/to/prezentace.pdf]\nDefault presentation: docs/prezentace/prezentace.pdf\n'
    exit "$(( $# > 1 ))"
fi

presentation=${1:-"$root/docs/prezentace/prezentace.pdf"}
doc="$root/docs/doku/doc.pdf"
leaflet="$root/docs/poster/letacek.pdf"

for tool in pdfinfo zip unzip; do
    command -v "$tool" >/dev/null || { printf 'Missing command: %s\n' "$tool" >&2; exit 1; }
done

for file in "$doc" "$leaflet" "$presentation"; do
    if [[ ! -s "$file" ]] || ! pdfinfo "$file" >/dev/null; then
        printf 'Missing or invalid PDF: %s\n' "$file" >&2
        exit 1
    fi
done
if ! LC_ALL=C pdfinfo "$leaflet" | awk '
    /^Pages:/ { single = $2 == 1 }
    /^Page size:/ { format = ($0 ~ /\(A[45]\)/) }
    END { exit !(single && format) }
'; then
    printf 'The leaflet must be one A4 or A5 page.\n' >&2
    exit 1
fi

stage=$(mktemp -d "$root/.submission.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
package="$stage/$login"
project="$package/src"
mkdir -p "$project"/{src,scripts,configs,docs}
cp -- "$root/README.md" "$root/requirements.txt" "$package/"
cp -- "$root/Dockerfile" "$root/.dockerignore" "$package/"
cp -- "$doc" "$package/doc.pdf"
cp -- "$leaflet" "$package/letacek.pdf"
cp -- "$presentation" "$package/prezentace.pdf"
cp -- "$root/pyproject.toml" "$root/uv.lock" "$root/setup.sh" "$root/.python-version" "$project/"
cp -- "$root"/src/*.py "$project/src/"
cp -- "$root"/scripts/*.py "$project/scripts/"
(
    cd "$root"
    find configs -type f -name '*.yaml' -exec cp --parents -- {} "$project/" \;
)
cp -- "$root/docs/doku/generate_doc_figures.py" \
    "$root/docs/doku/generate_doc_appendix_figures.py" "$project/docs/"

report=runs/final-roi-study-2026-11-27/report
mkdir -p "$project/$report"
for csv in metrics summary operating-points-summary occlusion explanations latency-summary; do
    cp -- "$root/$report/$csv.csv" "$project/$report/"
done

(
    cd "$stage"
    zip -q -9 -r "$login.zip" "$login"
    unzip -tq "$login.zip" >/dev/null
)
size=$(wc -c < "$stage/$login.zip")
if (( size > max_bytes )); then
    printf 'ZIP has %s bytes. The limit is %s bytes.\n' "$size" "$max_bytes" >&2
    exit 1
fi
mv -- "$stage/$login.zip" "$root/$login.zip"
printf '%s (%s bytes)\n' "$root/$login.zip" "$size"
