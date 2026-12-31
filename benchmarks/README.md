# FlashCity benchmarks

We built [FlashCity](../src/) once and used the same executable on one RTX 5090 for all five scenes. The [homepage](../README.md#results) reports the median runtime and the native mesh F1. The four flyovers use the scored meshes.

[Reproduce all five scenes](../docs/quick-start.md#reproduce-the-five-meshes) · [Measurements and hashes](results.json) · [Stage timings](../docs/engine.md) · [Earlier results](#earlier-results)

## Pipeline settings

| Scene | Matching and geometric checks |
|:---|:---|
| [Aerial](../configs/aerial.json) | Six source views at the coarse level, 28 initial plane hypotheses and 18 check views. Local plane propagation recovers gaps. |
| [Street](../configs/street.json) | Eight source views at the coarse level, 36 initial plane hypotheses and 24 check views. Stereo observations constrain the ground plane. |
| [Russian Building, Modern Building and Residence](../configs/gauu.json) | All three use the same settings for sparse tracks, fine matching, peer voting and local plane propagation. |

The [MatrixCity](https://github.com/city-super/MatrixCity) inputs are calibrated PNGs with known camera poses and no sparse observations. Aerial uses 5,621 images at 1600 × 900. Street uses 4,075 at 1000 × 1000. On [GauU-Scene](https://saliteta.github.io/CUHKSZ_SMBU/), every ninth image in ascending camera image ID order is held out, starting at index zero. The counts below include only selected images. Matching uses an image pyramid. These five scenes were used during development.

## Verified replay

Each scene produced an identical mesh in all three measured processes and a separate verification run. We checked the camera files, ordered view lists and selected photos. The [run records](results.json) include SHA-256 hashes for the executable, settings, inputs and outputs.

| Scene | Photos | Trial 1 | Trial 2 | Trial 3 | Median | Triangles |
|:---|---:|---:|---:|---:|---:|---:|
| Aerial | 5,621 | 4.7704 s | 4.7921 s | 4.8684 s | **4.7921 s** | 38,967,274 |
| Street | 4,075 | 2.4053 s | 2.4331 s | 2.4038 s | **2.4053 s** | 7,880,456 |
| Russian Building | 500 | 1.5217 s | 1.5633 s | 1.5425 s | **1.5425 s** | 49,757,519 |
| Modern Building | 633 | 1.9696 s | 1.9574 s | 1.8977 s | **1.9574 s** | 62,141,008 |
| Residence | 958 | 2.5665 s | 2.6221 s | 2.5625 s | **2.5665 s** | 67,125,095 |

Each trial starts a new process after one untimed warm-up per scene. The timer covers camera and photo loading, decoding, CUDA initialization, matching, fusion, meshing, colored PLY export and process exit. Inputs may be cached. Output goes to a RAM filesystem. We exclude camera estimation, data preparation, checksum verification, scoring, rendering and explicit disk synchronization.

## Surface quality

Precision measures the fraction of reconstructed samples within the threshold of the reference. Recall measures the fraction of the reference covered by the reconstruction. F1 is their harmonic mean. The native sample budget equals the number of vertices plus the number of triangles. A second evaluation uses a fixed sample budget per scene to control for mesh density.

| Scene | Distance threshold | Precision | Recall | Native F1 | Fixed samples | Fixed F1 |
|:---|---:|---:|---:|---:|---:|---:|
| Aerial | 0.006454705 | 74.30% | 90.36% | **81.55%** | 30,185,854 | 81.37% |
| Street | 0.628671346 | 76.67% | 78.46% | **77.56%** | 9,834,414 | 77.63% |
| Russian Building | 0.003888244 | 74.49% | 74.18% | **74.33%** | 8,859,993 | 70.59% |
| Modern Building | 0.004096531 | 83.51% | 62.86% | **71.73%** | 14,722,454 | 67.61% |
| Residence | 0.003345280 | 80.74% | 70.38% | **75.21%** | 16,878,572 | 71.49% |

MatrixCity uses three-stage ICP alignment, the benchmark crop and voxel downsampling. GauU-Scene uses fixed registration and a scene-specific polygon crop. Its threshold is 1.5 times the reference mean nearest-neighbor distance, and the voxel size is half the threshold. Distances are in evaluation coordinates.

We sampled the full meshes in FP64 on CUDA with seed 20260830, preserving NumPy draw order and the Trimesh rejection rule. For each mesh we compared a 24,576-triangle subset against CPU Trimesh under both budgets. Sample coordinates and triangle IDs matched byte for byte on those checks. MatrixCity used Trimesh 4.12.2 and Open3D 0.19.0. GauU-Scene used Trimesh 4.4.3 and Open3D 0.18.0. The datasets and scoring environment are external to this repository.

## Flyovers

The [Aerial flight](../docs/flashcity.webp) and [three drone animations](../gallery/) show vertex colors and shaded geometry from the same camera at every frame. The renderer adjusts exposure and lighting, shades by depth and uses supersampling. It leaves the scored triangles and any holes unchanged.

## Earlier results

The previous homepage used one recorded run per scene and separate [MatrixCity](matrixcity-source.tar.gz) and [GauU-Scene](gauu-source.tar.gz) builds. These measurements remain available for comparison.

| Scene | Original process time | Native F1 | Fixed F1 |
|:---|---:|---:|---:|
| Aerial | 4.6667 s | 81.64% | 81.44% |
| Street | 3.0143 s | 77.56% | 77.61% |
| Russian Building | 1.4002 s | 74.35% | 70.59% |
| Modern Building | 1.6758 s | 71.73% | 67.62% |
| Residence | 2.2807 s | 75.21% | 71.48% |

All 15 historical replays matched their archived meshes byte for byte. The [replay log](replay.json) records the two manual builds and one automatic replay per scene, with archive and image hashes. The original score records use the same mesh hashes.

[Archived measurements](archived-results.json) · [Run the archived builds](../docs/quick-start.md#replay-a-recorded-run) · [Original report](https://github.com/ShabbyWang-hash/FlashCity/blob/3a59ba83b16ddeb86999871c5d538ebdd63342c5/benchmarks/README.md)
