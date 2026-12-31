# FlashCity

**5,621 calibrated images → 38.98 million triangles in 4.67 seconds** on one RTX 5090.

FlashCity builds a colored 3D mesh directly from photos and camera poses. It runs on CUDA without training, pretrained weights or input depth maps.

[Quick start](docs/quick-start.md) · [CUDA source](src/) · [Benchmark protocol](benchmarks/) · [Timing comparison with FlashMVS and WishMVS](benchmarks/timing.md) · [Citation](#citation) · [Contact](#contact)

[![A flight over MatrixCity Aerial showing vertex color and shaded geometry on the same mesh](docs/flashcity.webp)](docs/aerial.jpg)

*MatrixCity Aerial · The moving divider reveals the geometry beneath the vertex colors. [Open the full-resolution still](docs/aerial.jpg).*

## MatrixCity

| Scene | Input images | Time | Triangles | Mesh F1 |
|:---|---:|---:|---:|---:|
| Aerial | 5,621 × 1600 × 900 | **4.67 s** | 38,977,245 | **81.64%** |
| Street | 4,075 × 1000 × 1000 | **3.01 s** | 7,880,503 | **77.56%** |

## GauU-Scene

Three real drone captures, reconstructed with [one shared configuration](configs/gauu.json).

| Russian Building | Modern Building | Residence |
|:---:|:---:|:---:|
| [![A campus beside a lake](docs/russian.webp)](docs/russian.webp) | [![Courtyard and stepped rooftops](docs/modern.webp)](docs/modern.webp) | [![A cluster of residential towers](docs/residence.webp)](docs/residence.webp) |
| **500 views · 1.40 s** | **633 views · 1.68 s** | **958 views · 2.28 s** |

| Scene | Input images | Time | Triangles | Mesh F1 |
|:---|---:|---:|---:|---:|
| Russian Building | 500 × 1600 × 1064 | **1.40 s** | 49,733,101 | **74.35%** |
| Modern Building | 633 × 1600 × 1065 | **1.68 s** | 62,159,765 | **71.73%** |
| Residence | 958 × 1600 × 1065 | **2.28 s** | 67,120,401 | **75.21%** |

Times cover process launch through colored mesh export. Camera estimation, evaluation and rendering are separate. F1 uses each dataset’s own distance thresholds and native sampling budget. The [drone animations](gallery/) use the scored meshes with display lighting and antialiasing.

The tables report [archived benchmark builds](benchmarks/README.md#source-versions). The current CUDA source produces different mesh hashes on MatrixCity. Use the linked source snapshots to replay the scored versions.

## How it works

- [View selection](src/scene.cpp) uses camera geometry to choose a small set of overlapping source images for each view.
- [CUDA stereo](src/match.cu) propagates depth and plane hypotheses across an image pyramid. Cross-view checks filter inconsistent matches before [sparse surface fusion](src/fuse.cu).
- [The image pipeline](src/main.cu) overlaps decoding with camera processing. The benchmark builds use batched GPU decoding for [PNG](src/png_batch.cu) or [JPEG](src/jpeg.hpp) and parallel writes for the [colored mesh](src/output.cuh).

[How FlashCity overlaps work and where the time goes](docs/engine.md)

## Run FlashCity

For a prepared MatrixCity scene with PNGs under `images/` and a binary COLMAP model under `sparse/0/`, [install the dependencies](docs/quick-start.md#build) and run

```bash
bash build.sh
./build/flashcity /path/to/scene out/demo --preset large
```

Open `out/demo/mesh.ply` in a mesh viewer. See the [input guide](docs/quick-start.md#inputs) for other scenes and the [replay instructions](docs/quick-start.md#replay-a-recorded-run) for both MatrixCity scenes and three real GauU-Scene drone captures.

## Citation

```bibtex
@misc{wang2026flashcity,
  author  = {Wang, Tengkai},
  title   = {{FlashCity}: Training-Free City-Scale Mesh Reconstruction on {CUDA}},
  year    = {2026},
  version = {Git revision cd879f0},
  url     = {https://github.com/ShabbyWang-hash/FlashCity}
}
```

## Contact

For questions about FlashCity or research collaborations, email Tengkai Wang at [tengkai.wang@research.uwa.edu.au](mailto:tengkai.wang@research.uwa.edu.au).
