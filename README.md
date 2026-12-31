# FlashCity: Reconstructing City-Scale Surfaces in Seconds

**5,621 calibrated images → 38.98 million triangles in 4.67 seconds** on one RTX 5090.

FlashCity builds a colored city mesh from photos and camera poses on CUDA. No training, pretrained weights or input depth maps are required.

[Quick start](#quick-start) · [CUDA source](src/) · [Benchmarks](benchmarks/) · [Citation](#citation) · [Contact](#contact)

[![MatrixCity Aerial flyover switching between vertex colors and shaded geometry](docs/flashcity.webp)](docs/aerial.jpg)

*MatrixCity Aerial · One mesh, shown with vertex colors and with neutral shading. [Full-resolution view](docs/aerial.jpg)*

## Reconstruction time and mesh F1

Each result shows **time · F1**. FlashCity measures process launch through mesh export. The papers report training time on different hardware and use their own evaluation protocols. A dash marks an unreported time.

| Scene | Images | [FlashCity](benchmarks/results.json) | [MetroGS](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_MetroGS_Efficient_and_CVPR_2026_supplemental.pdf#page=1) | [CityGaussianV2](https://dekuliutesla.github.io/CityGaussianV2/static/paper/CityGaussianV2.pdf#page=16) |
|:---|---:|---:|---:|---:|
| Aerial | 5,621 | **4.67 s · 81.64%** | 415 min · 67.7% | 181 min · 49.2% |
| Street | 4,075 | **3.01 s · 77.56%** | — · [60.7%](https://arxiv.org/pdf/2511.19172#page=6) | 149 min · 49.9% |
| Russian Building | 500 | **1.40 s · 74.35%** | 106 min · 58.5% | 177 min · 53.7% |
| Modern Building | 633 | **1.68 s · 71.73%** | 149 min · 52.4% | 185 min · 48.9% |
| Residence | 958 | **2.28 s · 75.21%** | 156 min · 49.4% | 181 min · 46.5% |

<details>
<summary>Seven more methods, paper links and per-scene results</summary>

| Method | Aerial | Street | Russian Building | Modern Building | Residence |
|:---|---:|---:|---:|---:|---:|
| [FlashCity](benchmarks/results.json) | **4.67 s · 81.64%** | **3.01 s · 77.56%** | **1.40 s · 74.35%** | **1.68 s · 71.73%** | **2.28 s · 75.21%** |
| [CityGaussian](https://arxiv.org/abs/2404.01133) | 217 min · 45.9% | 163 min · 39.8% | 209 min · 45.5% | 215 min · 46.2% | 235 min · 45.3% |
| [CityGS-X](https://arxiv.org/abs/2503.23044) | 716 min · 58.2% | OOM | 54.2% | 48.7% | 45.6% |
| [UrbanGS](https://arxiv.org/abs/2602.02089) | — | — | 122 min · 54.6% | 50.3% | 49.3% |
| [TwinScape-GS](https://arxiv.org/abs/2611.39665) | 72.3% | 68.1% | 59.8% | 53.1% | 50.1% |
| [2DGS](https://arxiv.org/abs/2403.17888) | 27.0% | 44.3% | 53.1% | 48.5% | 45.8% |
| [GOF](https://arxiv.org/abs/2404.10772) | Failed | 30.0% | 33.0% | 38.2% | 41.1% |
| [SuGaR](https://arxiv.org/abs/2311.12775) | 16.9% | 7.1% | 41.7% | 32.9% | 38.4% |

Times appear only where the source pairs them with the score. A dash marks a missing value. OOM means the run exceeded GPU memory.

</details>

FlashCity scores refer to the [archived builds](benchmarks/README.md#source-versions). The current engine produces different MatrixCity meshes. [Timing sources](benchmarks/timing.md#city-scale-meshes) · [Replay the five runs](docs/quick-start.md#replay-a-recorded-run)

## GauU-Scene flyovers

| Russian Building | Modern Building | Residence |
|:---:|:---:|:---:|
| [![Campus towers beside a lake](docs/russian.webp)](docs/russian.webp) | [![Courtyard and stepped rooftops](docs/modern.webp)](docs/modern.webp) | [![Apartment towers, streets and low-rise blocks viewed from above](docs/residence.webp)](docs/residence.webp) |

All three GauU-Scene reconstructions use [one configuration](configs/gauu.json). The [camera paths and renderer](gallery/) show the scored meshes without changing their geometry.

## Quick start

[Install the dependencies](docs/quick-start.md#build) and prepare a MatrixCity scene with PNGs in `images/` and a binary COLMAP model in `sparse/0/`.

```bash
bash build.sh
./build/flashcity /path/to/scene out/demo --preset large
```

Open `out/demo/mesh.ply` in a mesh viewer. [Other input formats](docs/quick-start.md#inputs) · [How it works](docs/engine.md)

## Citation

```bibtex
@misc{wang2026flashcity,
  author  = {Wang, Tengkai},
  title   = {{FlashCity}: Reconstructing City-Scale Surfaces in Seconds},
  year    = {2026},
  version = {Git revision cd879f0},
  url     = {https://github.com/ShabbyWang-hash/FlashCity}
}
```

## Contact

Tengkai Wang · [tengkai.wang@research.uwa.edu.au](mailto:tengkai.wang@research.uwa.edu.au)
