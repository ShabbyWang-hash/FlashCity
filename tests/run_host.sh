#!/usr/bin/env bash
# Compile the numerical checks with a C++ compiler. No GPU is used.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null; then
    CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
fi
cuda=${CUDA_HOME:-/usr/local/cuda}
jpeg=${TURBOJPEG_ROOT:-/usr}
dir=$(mktemp -d "${TMPDIR:-/tmp}/flashcity-tests.XXXXXXXX")
trap 'find "$dir" -type f -delete; rmdir "$dir"' EXIT
export dir cuda jpeg
run_check() {
    local path="$1" output="$dir/$(basename "$1" .cpp)"
    "${HOST_CXX:-g++}" -std=c++17 -O2 -fopenmp -fdata-sections -ffunction-sections -Wl,--gc-sections \
        -Isrc -I"$cuda/include" -I"$cuda/targets/x86_64-linux/include" -I"$jpeg/include" \
        "$path" -o "$output" && "$output" && echo "PASS $path"
}
export -f run_check
files=(tests/*.cpp)
printf '%s\0' "${files[@]}" | xargs -0 -P "${JOBS:-2}" -n 1 bash -c 'run_check "$1"' _
echo "Passed ${#files[@]} host tests."
