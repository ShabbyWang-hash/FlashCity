# Run FlashCity

## Build

Use Linux x86-64, a C++17 compiler with OpenMP, an NVIDIA driver and the CUDA Toolkit. The tested build used GCC 11.4, CUDA 12.8 and an RTX 5090. Install the TurboJPEG and libpng development packages. On Ubuntu the package names are `libturbojpeg0-dev` and `libpng-dev`.

```bash
git clone https://github.com/ShabbyWang-hash/FlashCity.git
cd FlashCity
python3 -m pip install numpy scikit-image
bash build.sh
./build/flashcity --profiles
```

The build generates the marching cubes lookup table from scikit-image. It looks for `nvcc` on the path or under `CUDA_HOME`. The default GPU target is `sm_120`. Set `FLASHCITY_ARCH` to a target supported by your toolkit and hardware when building for another GPU. The build accepts `HOST_CXX`, `PYTHON`, `TURBOJPEG_ROOT` and `PNG_ROOT`. Set the latter two to installation prefixes for non-system libraries.

The recorded GauU-Scene settings use nvJPEG. Build with `FLASHCITY_NVJPEG=1` to check that support is present. The recorded MatrixCity settings need `libdeflate.so.0` on the library path and the nvCOMP 6 SDK. Set `NVCOMP_ROOT` to a directory containing `include/nvcomp/deflate.h` and `lib64/libnvcomp.so.6` **before building**. The standard `large` preset uses a different PNG reader and can run without nvCOMP.

## Inputs

FlashCity starts from known camera intrinsics and poses. Prepare undistorted images of consistent dimensions and a binary COLMAP model. Use `PINHOLE` or `SIMPLE_PINHOLE` cameras. Image names, including any subdirectories, must match those stored in `images.bin`.

```text
scene/
  sparse/0/
    cameras.bin
    images.bin
    points3D.bin      (optional)
  images/
    0000.png
    0001.png
    ...
```

Use a different output directory for each command. The first command checks calibration and writes `views.txt` and `graph.tsv` without using a GPU. The second also writes a colored `mesh.ply` and timing information in `run.json`.

```bash
./build/flashcity /path/to/scene out/graph --preset large --inspect
./build/flashcity /path/to/scene out/mesh --preset large
```

| Preset | Input | Default split |
|:---|:---|:---|
| `large` | MatrixCity PNGs under `images/`, 816 MP total photo budget | All images |
| `city` | Normalized GauU-Scene model and JPEGs under `images_3.4175/` | Every ninth image held out |
| `outdoor` | Tanks and Temples JPEGs | All images |
| `object` | DTU PNGs | All images |
| `survey` | ETH3D JPEGs | All images |

Use `--images FOLDER` to change the image directory. The positional form defaults to `city`. The `--input ... --out ...` form defaults to manual settings. Pass a preset explicitly when experimenting. `--hold 0` selects all views. The `city` and `large` presets need at least 25 selected views for their default neighbor checks. New captures need sufficient overlap and a depth range consistent with the camera layout. The engine interprets `--zmin`, `--zmax` and `--voxel` relative to scene scale.

## Run the current pipeline

Build once from the current source. The `--pipeline shared` option uses the `large` preset for both MatrixCity scenes and `city` for all three GauU-Scene captures. Within a dataset, only the input paths change. The runner reads the image folder from the [scene record](../benchmarks/results.json). Pass `--images` to override it.

```bash
python3 benchmarks/run.py aerial /data/aerial out/aerial-graph --pipeline shared --inspect --check
python3 benchmarks/run.py residence /data/residence out/residence-new --pipeline shared
```

In this mode, `--check` verifies the calibration files and selected view list. A full run prints the new mesh hash for independent evaluation. The default `--pipeline recorded` mode uses the settings below.

## Replay a recorded run

The [benchmark runner](../benchmarks/run.py) takes a scene key, a prepared input directory and a new output directory. The recipes preserve the recorded argument order, including repeated options where later values take precedence.

| Key | Config | Input folder | Source archive |
|:---|:---|:---|:---|
| `aerial` | [Aerial](../configs/aerial.json) | `images_1.2/` | [MatrixCity](../benchmarks/matrixcity-source.tar.gz) |
| `street` | [Street](../configs/street.json) | `images/` | [MatrixCity](../benchmarks/matrixcity-source.tar.gz) |
| `russian`, `modern`, `residence` | [Shared drone settings](../configs/gauu.json) | `images_3.4175/` | [GauU-Scene](../benchmarks/gauu-source.tar.gz) |

The commands below build the historical sources in separate directories. Run them from the repository root with the codec dependencies above set up. Replace the input paths with prepared local data from [MatrixCity](https://github.com/city-super/MatrixCity) and [GauU-Scene](https://saliteta.github.io/CUHKSZ_SMBU/).

```bash
for group in matrixcity gauu; do
    mkdir -p "build/$group"
    tar -xzf "benchmarks/$group-source.tar.gz" -C "build/$group"
    bash "build/$group/build.sh"
done

matrix=build/matrixcity/build/flashcity
gauu=build/gauu/build/flashcity
python3 benchmarks/run.py aerial /data/aerial out/check-aerial --binary "$matrix" --inspect --check
python3 benchmarks/run.py aerial /data/aerial out/aerial --binary "$matrix" --check
python3 benchmarks/run.py street /data/street out/street --binary "$matrix" --check
python3 benchmarks/run.py russian /data/russian out/russian --binary "$gauu" --check
python3 benchmarks/run.py modern /data/modern out/modern --binary "$gauu" --check
python3 benchmarks/run.py residence /data/residence out/residence --binary "$gauu" --check
```

The GauU-Scene benchmarks use sparse observations and the corresponding original `points3D.bin`. The prepared MatrixCity inputs contain the training camera poses with no sparse observations. The accelerated reader expects the original non-interlaced 8-bit RGBA PNG layout. Re-encoded images, different camera models or changed image ordering can affect the results.

Omit `--binary` to test the current source with a recorded recipe. The runner prints SHA-256 comparisons after timing. `--inspect` stops after building the graph and checking the view list. `--check` also verifies the archived camera-file hashes before launch and returns a failure on a mismatch. Photo bytes are outside these checks. A mesh mismatch requires fresh evaluation before assigning it a score. The datasets, reference geometry and external scoring tools are separate from this release.

After a run, [inspect the stage timings](engine.md) or [render a drone animation](../gallery/).

## Host tests

Run the numerical checks with the CUDA headers and TurboJPEG development headers installed. They use the host compiler and no GPU.

```bash
JOBS=4 bash tests/run_host.sh
```
