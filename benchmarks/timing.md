# How long does reconstruction take?

[FlashCity](../README.md) takes **1.40–2.28 s** for the three real drone captures and **3.01–4.67 s** for the two MatrixCity scenes. Each run starts with calibrated photos and ends with a colored triangle mesh.

## MatrixCity Aerial

FlashCity reconstructed a colored mesh from **5,621 calibrated images in 4.67 s** on one GeForce RTX 5090. The [recorded run](results.json) achieved **81.64% mesh F1**. With a fixed sample count, [the same mesh scored 81.44%](README.md#surface-quality). The [timer](../docs/engine.md#matrixcity-aerial-in-467-seconds) covers process launch through PLY export and exit. Camera estimation and scoring are separate.

The comparisons below draw on papers, preprints and public implementations available as of 31 December 2026.

[Han et al., Tables 2 and 3](https://arxiv.org/html/2607.03771v1) report 80.3% F1 on MatrixCity and 6.5 hours of training on eight RTX 3090 GPUs. [MetroGS, supplementary Table 2](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_MetroGS_Efficient_and_CVPR_2026_supplemental.pdf#page=1) reports 67.7% F1 and 415 minutes of training on MatrixCity Aerial. [AnyCity](https://arxiv.org/html/2605.19949v2) evaluates novel views from sparse aerial inputs. Its output is a Gaussian scene.

## City-scale meshes

Each entry pairs **time · mesh F1** when the source reports both for the same run. FlashCity times cover the full reconstruction process, including mesh export. The other methods report training time. Image counts refer to FlashCity inputs.

| Scene | Images | [FlashCity](results.json) | [MetroGS](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_MetroGS_Efficient_and_CVPR_2026_supplemental.pdf#page=1) | [CityGaussianV2](https://dekuliutesla.github.io/CityGaussianV2/static/paper/CityGaussianV2.pdf#page=16) |
|:---|---:|---:|---:|---:|
| Aerial | 5,621 | 4.67 s · 81.64% | 415 min · 67.7% | 181 min · 49.2% |
| Street | 4,075 | 3.01 s · 77.56% | — · [60.7%](https://arxiv.org/pdf/2511.19172#page=6) | 149 min · 49.9% |
| Russian Building | 500 | 1.40 s · 74.35% | 106 min · 58.5% | 177 min · 53.7% |
| Modern Building | 633 | 1.68 s · 71.73% | 149 min · 52.4% | 185 min · 48.9% |
| Residence | 958 | 2.28 s · 75.21% | 156 min · 49.4% | 181 min · 46.5% |

### Additional methods

| Method | Aerial | Street | Russian Building | Modern Building | Residence |
|:---|---:|---:|---:|---:|---:|
| [FlashCity](results.json) | 4.67 s · 81.64% | 3.01 s · 77.56% | 1.40 s · 74.35% | 1.68 s · 71.73% | 2.28 s · 75.21% |
| [CityGaussian](https://arxiv.org/abs/2404.01133) | 217 min · 45.9% | 163 min · 39.8% | 209 min · 45.5% | 215 min · 46.2% | 235 min · 45.3% |
| [CityGS-X](https://arxiv.org/abs/2503.23044) | 716 min · 58.2% | OOM | 54.2% | 48.7% | 45.6% |
| [UrbanGS](https://arxiv.org/abs/2602.02089) | — | — | 122 min · 54.6% | 50.3% | 49.3% |
| [TwinScape-GS](https://arxiv.org/abs/2611.39665) | 72.3% | 68.1% | 59.8% | 53.1% | 50.1% |
| [2DGS](https://arxiv.org/abs/2403.17888) | 27.0% | 44.3% | 53.1% | 48.5% | 45.8% |
| [GOF](https://arxiv.org/abs/2404.10772) | Failed | 30.0% | 33.0% | 38.2% | 41.1% |
| [SuGaR](https://arxiv.org/abs/2311.12775) | 16.9% | 7.1% | 41.7% | 32.9% | 38.4% |

A standalone percentage gives mesh F1. A dash marks a missing measurement. OOM indicates that the run exceeded GPU memory.

### Hardware and timing

We took the other methods’ results from the linked publications. Each study used its own hardware, image sizes, data splits and training budget.

| Report | Hardware | Scope |
|:---|:---|:---|
| [FlashCity records](results.json) | 1 × RTX 5090 | Fresh process, including image decoding, reconstruction and colored PLY export |
| [MetroGS supplement, Tables 1–2](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_MetroGS_Efficient_and_CVPR_2026_supplemental.pdf#page=1) | 4 × RTX 3090 | Training on three GauU-Scene captures and MatrixCity Aerial, including the CityGS-X Aerial comparison |
| [CityGaussianV2, Table 4](https://dekuliutesla.github.io/CityGaussianV2/static/paper/CityGaussianV2.pdf#page=16) | 8 × A100 | Training for CityGaussianV2 and CityGaussian on all five scenes |
| [UrbanGS, Tables 2 and E](https://openreview.net/pdf?id=L3utaw6SD9#page=20) | 8 × RTX A5000 | Russian Building training, 8 blocks on 8 GPUs |

FlashCity starts from calibrated images. Its [evaluation](README.md#surface-quality) uses ICP alignment on MatrixCity and fixed registration on GauU-Scene. Sampling density, registration, crop and distance threshold affect F1. The published comparisons do not share a single evaluator or timing boundary with FlashCity, so we do not compute a speedup from these columns.

### Where the numbers differ

The [MetroGS efficiency study](https://arxiv.org/pdf/2511.19172#page=13) also ran CityGaussianV2 on the same four RTX 3090 GPUs. The table below gives those results alongside MetroGS. The [first table](#city-scale-meshes) uses the original CityGaussianV2 measurements on eight A100 GPUs. The study also reports shorter intermediate runs at 30,000 iterations. We use the completed runs.

| GauU-Scene | MetroGS training · F1 | CityGaussianV2 training · F1 |
|:---|---:|---:|
| Russian Building | 106 min · 58.5% | 363 min · 54.2% |
| Modern Building | 149 min · 52.4% | 332 min · 49.2% |
| Residence | 156 min · 49.4% | 311 min · 46.6% |

For Street, [MetroGS Table 2](https://arxiv.org/pdf/2511.19172#page=6) reports 60.7% F1. We found no paired Street time in its efficiency tables. [TwinScape-GS Tables 1–2](https://arxiv.org/pdf/2611.39665#page=6) report 66.2% for MetroGS on Street and 55.6% and 50.3% for CityGaussianV2 on Aerial and Street. These are separate evaluations. We keep each score with its source and mark missing times explicitly in the main table.

The [additional methods table](#additional-methods) uses [TwinScape-GS Tables 1–2](https://arxiv.org/pdf/2611.39665#page=6) for TwinScape-GS, SuGaR, GOF, 2DGS, the CityGS-X GauU-Scene scores and its Street memory failure. [UrbanGS Table 2](https://arxiv.org/abs/2602.02089) supplies the other two UrbanGS scores. Its two missing MatrixCity cells mean that those data are absent from the cited comparison.

## Point clouds on Mip-NeRF 360

| Project | Dataset | Views per scene | Resolution | GPU | Time per scene | Output |
|:---|:---|---:|:---|:---|---:|:---|
| [FlashMVS](https://github.com/mixcafer/FlashMVS/tree/1883a6ac019c8d736dee3cbe289f01d10b48b110#benchmarks) | Mip-NeRF 360 · 4 scenes | 240–311 | 780 × 520 | RTX 5090 | 1.064–1.204 s, fresh process | Point cloud and depth maps |
| [WishMVS](https://github.com/weiyixue999/WishMVS/tree/77ecd109cc488742a0f475182fc26c520a0d4a34#warm-mvs-time) | Mip-NeRF 360 · 9 scenes | 125–311 | 512 px long edge | RTX 4090 | 0.809 s, warm mean | Point cloud |
| [FlashCity](results.json) | GauU-Scene · 3 scenes | 500–958 | 1600 × 1064–1065 | RTX 5090 | 1.400–2.281 s, fresh process | Colored mesh |
| [FlashCity](results.json) | MatrixCity · 2 scenes | 4,075–5,621 | 1000 × 1000 or 1600 × 900 | RTX 5090 | 3.014–4.667 s, fresh process | Colored mesh |

The first two rows come from the authors’ linked reports. We did not rerun either project on the five FlashCity inputs. Workloads, output formats, hardware and timing boundaries differ, so these numbers do not establish a speed ranking. Input dimensions also differ from the internal matching resolution.

### Four scenes in both Mip-NeRF 360 reports

| Scene | Images | FlashMVS pipeline | FlashMVS fresh process | WishMVS warm |
|:---|---:|---:|---:|---:|
| Counter | 240 | 0.789 s | 1.064 s | 0.933 s |
| Room | 311 | 0.866 s | 1.101 s | 1.117 s |
| Bonsai | 292 | 0.919 s | 1.144 s | 1.467 s |
| Kitchen | 279 | 0.976 s | 1.204 s | 0.946 s |

[FlashMVS](https://github.com/mixcafer/FlashMVS/tree/1883a6ac019c8d736dee3cbe289f01d10b48b110#benchmarks) reports the median of three runs per scene using `--preset precision --save-depth`. Its process time includes Python and CUDA startup. [WishMVS](https://github.com/weiyixue999/WishMVS/tree/77ecd109cc488742a0f475182fc26c520a0d4a34#warm-mvs-time) reports the median of five warm runs per scene, including disk synchronization. Its 0.809 s headline averages all nine scene medians.

## Same inputs, two FlashCity revisions

The following comparison holds the selected images, GPU model and evaluation protocol fixed. Both revisions export a colored PLY. Times are individual archived process measurements and can vary with cache state and system load.

| GauU-Scene | Earlier engine | FlashCity | Earlier mesh F1 | FlashCity mesh F1 |
|:---|---:|---:|---:|---:|
| Russian Building | 1.588 s | **1.400 s** | 66.59% | **74.35%** |
| Modern Building | 1.982 s | **1.676 s** | 58.61% | **71.73%** |
| Residence | 2.936 s | **2.281 s** | 61.95% | **75.21%** |

The new meshes contain more triangles, which increases the native sampling budget. With the same sample count per scene, F1 moves from 64.65% to 70.59%, 57.86% to 67.62% and 61.49% to 71.48%, respectively. See the [evaluation details](README.md) and [mesh hashes](results.json).
