#!/usr/bin/env bash
# Linux, C++17, CUDA Toolkit 12.8+ for sm_120. Dependencies can be outside CUDA.
set -euo pipefail
cd "$(dirname "$0")"
work=${FLASHCITY_WORK:-"$PWD"}
if [[ -n "${CUDA_HOME:-}" ]]; then
    cuda=$CUDA_HOME
elif command -v nvcc >/dev/null 2>&1; then
    cuda=$(dirname "$(dirname "$(command -v nvcc)")")
else
    cuda=/usr/local/cuda
fi
if [[ ! -x "$cuda/bin/nvcc" ]]; then
    echo 'Set CUDA_HOME to the CUDA Toolkit containing bin/nvcc.' >&2
    exit 1
fi
jpeg=${TURBOJPEG_ROOT:-/usr}
png=${PNG_ROOT:-/usr}
host=${HOST_CXX:-/usr/bin/g++}
arch=${FLASHCITY_ARCH:-sm_120}
python=${PYTHON:-python3}

b="$work/build"
mkdir -p "$b"
exec 9>"$b/.compile.lock"
flock 9

flags=(-march=native -std=c++17 -O3 -fPIC -fopenmp -Isrc "-I$jpeg/include" "-I$png/include" "-I$cuda/include" "-I$cuda/targets/x86_64-linux/include")
link=()
for path in "$jpeg" "$png" "$cuda" "$cuda/targets/x86_64-linux"; do
    for d in "$path/lib" "$path/lib64"; do
        if [[ -d "$d" && "$path" != /usr ]]; then link+=("-L$d" "-Wl,-rpath,$d"); fi
    done
done
link+=(-lturbojpeg -lpng -ldl -lcudart)
if [[ ${FLASHCITY_NVJPEG:-auto} != 0 && ( -f "$cuda/targets/x86_64-linux/include/nvjpeg.h" || -f "$cuda/include/nvjpeg.h" ) ]]; then
    flags+=(-DTWIN_NVJPEG)
    link+=(-lnvjpeg)
elif [[ ${FLASHCITY_NVJPEG:-auto} == 1 ]]; then
    echo 'FLASHCITY_NVJPEG=1 requires the nvJPEG development headers and library.' >&2
    exit 1
fi
nvcc=("$cuda/bin/nvcc" -ccbin "$host" -std=c++17 "-arch=$arch" -O3 -lineinfo --expt-relaxed-constexpr -Isrc "-I$b" "-I$jpeg/include" -Xcompiler=-fopenmp,-fPIC)
if [[ -n "${NVCOMP_ROOT:-}" ]]; then
    # Optional nvCOMP 6 raw DEFLATE batch API. Dynamic loading keeps
    # non-PNG configurations usable on hosts without this extra library.
    if [[ ! -e "$NVCOMP_ROOT/include/nvcomp/deflate.h" || ! -e "$NVCOMP_ROOT/lib64/libnvcomp.so.6" ]]; then
        echo "NVCOMP_ROOT must contain include/nvcomp/deflate.h and lib64/libnvcomp.so.6" >&2
        exit 1
    fi
    nvcc+=(-DTWIN_NVCOMP "-I$NVCOMP_ROOT/include")
    link+=("-Wl,-rpath,$NVCOMP_ROOT/lib64")
fi
config=$(
    {
        printf '%s\n' "$PWD" "${flags[@]}" "${link[@]}" "${nvcc[@]}" "$python"
        "$host" --version
        "$cuda/bin/nvcc" --version
        sha256sum build.sh src/*.{hpp,cuh,inc} src/make_tables.py
    } | sha256sum | cut -d' ' -f1
)
if [[ ! -f "$b/mc.inc" || "$config" != "$(cat "$b/.build-config" 2>/dev/null || true)" ]]; then
    "$python" src/make_tables.py "$b/mc.inc.tmp"
    mv -f "$b/mc.inc.tmp" "$b/mc.inc"
    printf '%s\n' "$config" > "$b/.build-config"
fi
objects=()
pids=()
for file in src/scene.cpp src/unfilter.cu src/codec.cu src/png_batch.cu src/main.cu src/match.cu src/complete.cu src/fuse.cu src/mesh.cu; do
    obj="$b/$(basename "$file").o"
    objects+=("$obj")
    digest="$config:$(sha256sum "$file" | sha256sum | cut -d' ' -f1)"
    if [[ ! -e "$obj" || "$digest" != "$(cat "$obj.sha" 2>/dev/null || true)" ]]; then
        (
            if [[ $file == *.cpp ]]; then
                "$host" "${flags[@]}" -c "$file" -o "$obj.tmp"
            else
                "${nvcc[@]}" -c "$file" -o "$obj.tmp"
            fi
            mv -f "$obj.tmp" "$obj"
            printf '%s\n' "$digest" > "$obj.sha"
        ) &
        pids+=($!)
    fi
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then exit 1; fi
"$host" -fopenmp "${objects[@]}" "${link[@]}" -o "$b/flashcity.tmp"
mv -f "$b/flashcity.tmp" "$b/flashcity"
echo "$b/flashcity"
