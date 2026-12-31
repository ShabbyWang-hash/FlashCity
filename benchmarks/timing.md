# How long does reconstruction take?

[FlashCity](../README.md) takes **1.40–2.28 s** for the three real drone captures and **3.01–4.67 s** for the two MatrixCity scenes. Each run starts with calibrated photos and ends with a colored triangle mesh.

## Published times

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
