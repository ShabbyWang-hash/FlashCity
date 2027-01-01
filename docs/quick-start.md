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

## Reproduce the five meshes

Run these commands from the repository root after installing the [build dependencies](#build). Build the current source once with nvCOMP and nvJPEG. The [benchmark runner](../benchmarks/run.py) uses this executable for all five scenes by default. It loads the settings from [Aerial](../configs/aerial.json), [Street](../configs/street.json) or [GauU-Scene](../configs/gauu.json). Use a new output directory for each run.

```bash
export NVCOMP_ROOT=/path/to/nvcomp
FLASHCITY_NVJPEG=1 bash build.sh
```

### MatrixCity

Start with the calibrated [MatrixCity](https://github.com/city-super/MatrixCity) training splits. Aerial uses 5,621 views of Block All at 1600 × 900. Street uses 4,075 views of Block A at 1000 × 1000. Each input folder must contain the original PNGs and the corresponding binary COLMAP model under `sparse/0/`. Use the original image IDs and pose assignments. The fast reader expects non-interlaced 8-bit RGBA PNGs.

The [preparation script](../benchmarks/prepare_matrixcity.py) copies camera parameters, removes sparse observations, verifies the pose files against the benchmark and links the original photo folder. It leaves the training data untouched. If you already have matching pose-only inputs, skip preparation.

```bash
python3 benchmarks/prepare_matrixcity.py aerial /data/train/block_all prepared/aerial
python3 benchmarks/prepare_matrixcity.py street /data/train/block_A prepared/street
python3 benchmarks/run.py aerial prepared/aerial out/aerial --check-images
python3 benchmarks/run.py street prepared/street out/street --check-images
```

### GauU-Scene

Use the calibrated [GauU-Scene](https://saliteta.github.io/CUHKSZ_SMBU/) captures with the original JPEGs under `images_3.4175/` and all three binary COLMAP files under `sparse/0/`, including `points3D.bin`. Keep every view in the input. The runner holds out every ninth view in order of image ID, starting with the first. The build requires nvJPEG.

```bash
python3 benchmarks/run.py russian /data/russian out/russian --check-images
python3 benchmarks/run.py modern /data/modern out/modern --check-images
python3 benchmarks/run.py residence /data/residence out/residence --check-images
```

### Check the result

Open `mesh.ply` in the output folder. A successful replay with `--check-images` prints `MATCH` for `views.txt`, `mesh.ply` and the selected images. See [timings and verification](../benchmarks/README.md#verified-replay) for the three measured trials per scene.

- `--check` verifies calibration before launch and compares the ordered views and recorded mesh after the solver exits. A mismatch returns a nonzero exit code.
- `--check-images` includes those checks and rereads the selected photos after timing. The input fingerprint is SHA-256 over the concatenated 32-byte SHA-256 digests of the original files in `views.txt` order.
- `--inspect --check-images` verifies inputs and view selection without reconstructing a mesh. Building from source still needs the CUDA Toolkit.
- `--binary /path/to/flashcity` selects an existing executable. Use `--pipeline shared` for the current dataset presets.

For example, verify the Aerial inputs before a GPU run with `python3 benchmarks/run.py aerial prepared/aerial out/check-aerial --inspect --check-images`.

The [measurements](../benchmarks/results.json) include source, configuration, executable, input and mesh hashes. Different inputs or builds can change a mesh. Evaluate any changed mesh before reporting its score. The datasets, reference geometry and external scoring tools are separate from this release.

After a run, [inspect the stage timings](engine.md) or [render a drone animation](../gallery/).

## Run the current pipeline

Use `--pipeline current` (the default) for the results above. For experiments with one preset per dataset, `--pipeline shared` uses `large` on both MatrixCity scenes and `city` on all three GauU-Scene captures. It prints the new mesh hash and checks only the inputs and view list.

```bash
python3 benchmarks/run.py aerial prepared/aerial out/aerial-graph --pipeline shared --inspect --check
python3 benchmarks/run.py residence /data/residence out/residence-new --pipeline shared
```

## Replay a recorded run

For the [earlier results](../benchmarks/README.md#earlier-results), append `--pipeline recorded` to a reconstruction command above and choose a fresh output folder. This verifies and builds the source archive for the dataset under `build/replay/`. The runner checks the mesh against the [archived hashes](../benchmarks/archived-results.json).

### Original MatrixCity Aerial demo

The [original flyover](https://github.com/ShabbyWang-hash/FlashCity/blob/3a59ba83b16ddeb86999871c5d538ebdd63342c5/docs/flashcity.webp) shows the mesh from the [4.67 s run](../benchmarks/README.md#earlier-results) with 38,977,245 triangles and 81.64% mesh F1.

After [preparing the Aerial images and cameras](#matrixcity), run the following command from the repository root. The runner builds the archived MatrixCity source automatically.

```bash
export NVCOMP_ROOT=/path/to/nvcomp
python3 benchmarks/run.py aerial prepared/aerial out/aerial-archive --pipeline recorded --check-images
```

Open `out/aerial-archive/mesh.ply`. A `MATCH` on the `mesh.ply` line confirms that the file is byte-for-byte identical to the demo mesh.

## Host tests

The replay tests use only Python’s standard library. The numerical tests also require a C++ compiler, CUDA headers and TurboJPEG development headers. Both suites run without a GPU.

```bash
python3 tests/test_replay.py
JOBS=4 bash tests/run_host.sh
```
