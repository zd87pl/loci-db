#!/usr/bin/env bash
# Install each built wheel into a matching CPython and import loci_core.
set -euo pipefail

dist_dir="${1:-dist}"
shopt -s nullglob
wheels=("$dist_dir"/*.whl)

if [ "${#wheels[@]}" -eq 0 ]; then
  echo "no wheels found in ${dist_dir}" >&2
  exit 1
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for wheel in "${wheels[@]}"; do
  base="$(basename "$wheel")"
  case "$base" in
    *cp310*) py="python3.10" ;;
    *cp311*) py="python3.11" ;;
    *cp312*) py="python3.12" ;;
    *)
      echo "unexpected wheel tag: ${base}" >&2
      exit 1
      ;;
  esac

  if ! command -v "$py" >/dev/null 2>&1; then
    echo "interpreter ${py} is not on PATH for ${base}" >&2
    exit 1
  fi

  echo "smoke testing ${base} with ${py}"
  "$py" -m pip install --upgrade pip
  "$py" -m pip install --force-reinstall numpy "$wheel"
  "$py" "$script_dir/smoke_import.py"
done
