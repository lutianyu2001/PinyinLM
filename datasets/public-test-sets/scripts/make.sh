#!/bin/bash
# Builds the six test sets into ../built/<set>/: downloads their source datasets into ../sources/<source>/
# (fetch.py), then cuts the cases out of them and applies the patches (build.py).
# usage: bash make.sh [fineweb2,wildchat,lccc,lmsys]
#   the sources to download (default: all four); a set whose sources are missing is skipped. LMSYS-Chat-1M is gated:
#   accept its licence on Hugging Face and set `HF_TOKEN` first.
# It runs with the Python of the current environment (conda, pixi, venv) when that has the packages of
# requirements.txt. Otherwise it runs through uv, or, where uv is not installed, in a venv it makes in ../venv/.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
SOURCES=${1:-fineweb2,wildchat,lccc,lmsys}
export PYTHONDONTWRITEBYTECODE=1

# Whether the Python `$1` has the packages, in the versions build.py accepts.
has_packages() {
  PYTHONPATH=$HERE "$1" -c 'import extract; extract.check_versions()' < /dev/null > /dev/null 2>&1
}

if has_packages python; then
  python=(python)
elif has_packages python3; then
  python=(python3)
elif command -v uv > /dev/null; then
  python=(uv run --quiet --no-project --with-requirements "$HERE/requirements.txt" python)
elif command -v python3 > /dev/null; then
  python=("$ROOT/venv/bin/python")
  if ! has_packages "${python[0]}"; then
    echo "installing the packages into \"$ROOT/venv\""
    python3 -m venv --clear "$ROOT/venv"
    "${python[@]}" -m pip install --quiet --disable-pip-version-check -r "$HERE/requirements.txt"
  fi
else
  echo "Neither python3 nor uv is installed. Install one of them (uv: https://docs.astral.sh/uv/)." >&2
  exit 1
fi

"${python[@]}" "$HERE/fetch.py" "$ROOT/locators" "$ROOT/sources" --sources "$SOURCES"
opts=()
for s in ${SOURCES//,/ }; do
  case $s in
    fineweb2) opts+=(--fineweb2 "$ROOT/sources/fineweb2/test_00000.parquet") ;;
    *) opts+=("--$s" "$ROOT/sources/$s") ;;
  esac
done
"${python[@]}" "$HERE/build.py" "$ROOT/locators" "$ROOT/patches" "$ROOT/built" "${opts[@]}"
