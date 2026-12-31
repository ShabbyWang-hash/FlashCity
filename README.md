<h1 align="center">FlashCity</h1>

<p align="center">
  FlashCity can reconstruct <strong>city-scale meshes</strong> from thousands of calibrated photos<br>
  in a few seconds on a single consumer GPU.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="docs/engine.md">Method</a> &nbsp;·&nbsp;
  <a href="src/">CUDA source</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/aerial-pipeline-mobile.svg">
    <img src="docs/aerial-pipeline.svg" width="100%" alt="MatrixCity Aerial on one RTX 5090. From 5,621 photos to 38.98 million triangles in 4.67 s. Input 2.640 s, MVS depth 1.441 s, depth fusion 0.282 s, meshing 0.050 s, PLY export 0.178 s and other process time 0.076 s.">
  </picture>
</p>

<p align="center">
  <img src="docs/flashcity.webp" width="100%" alt="A flight over the reconstructed MatrixCity skyline, switching between vertex colors and shaded geometry"><br>
  <sub>MatrixCity Aerial &nbsp;·&nbsp; <a href="docs/aerial.jpg">Full resolution</a> &nbsp;·&nbsp; <a href="docs/engine.md#matrixcity-aerial-in-467-seconds">Stage timings</a></sub>
</p>

## Drone flyovers

FlashCity turns calibrated photos into colored 3D meshes in seconds. The moving divider reveals the geometry beneath the vertex colors.

| Russian Building | Modern Building | Residence |
|:---:|:---:|:---:|
| ![Lakeside campus and towers](docs/russian.webp) | ![Stepped rooftops around an open courtyard](docs/modern.webp) | ![Residential blocks and a street junction beside the sports court](docs/residence.webp) |

<p align="center"><sub>GauU-Scene &nbsp;·&nbsp; <a href="gallery/">Camera paths and renderer</a></sub></p>

## Results

**Time · mesh F1** on five scenes. FlashCity times include image loading through mesh export. The other methods report training time.

| Scene | Images | FlashCity | MetroGS | CityGaussianV2 |
|:---|---:|---:|---:|---:|
| Aerial | 5,621 | **4.67 s · 81.64%** | 415 min · 67.7% | 181 min · 49.2% |
| Street | 4,075 | **3.01 s · 77.56%** | — · 60.7% | 149 min · 49.9% |
| Russian Building | 500 | **1.40 s · 74.35%** | 106 min · 58.5% | 177 min · 53.7% |
| Modern Building | 633 | **1.68 s · 71.73%** | 149 min · 52.4% | 185 min · 48.9% |
| Residence | 958 | **2.28 s · 75.21%** | 156 min · 49.4% | 181 min · 46.5% |

<details>
<summary>More comparisons · CityGaussian, CityGS-X, UrbanGS, TwinScape-GS, 2DGS, GOF and SuGaR</summary>

| Method | Aerial | Street | Russian Building | Modern Building | Residence |
|:---|---:|---:|---:|---:|---:|
| FlashCity | **4.67 s · 81.64%** | **3.01 s · 77.56%** | **1.40 s · 74.35%** | **1.68 s · 71.73%** | **2.28 s · 75.21%** |
| CityGaussian | 217 min · 45.9% | 163 min · 39.8% | 209 min · 45.5% | 215 min · 46.2% | 235 min · 45.3% |
| CityGS-X | 716 min · 58.2% | OOM | 54.2% | 48.7% | 45.6% |
| UrbanGS | — | — | 122 min · 54.6% | 50.3% | 49.3% |
| TwinScape-GS | 72.3% | 68.1% | 59.8% | 53.1% | 50.1% |
| 2DGS | 27.0% | 44.3% | 53.1% | 48.5% | 45.8% |
| GOF | Failed | 30.0% | 33.0% | 38.2% | 41.1% |
| SuGaR | 16.9% | 7.1% | 41.7% | 32.9% | 38.4% |

Times appear only where the source pairs them with the score. A dash marks a missing value. OOM means the run exceeded GPU memory.

</details>

[Benchmark data](benchmarks/) · [Sources and timing](benchmarks/timing.md#city-scale-meshes) · [Reproduce the results](#reproduce-the-reported-meshes)

## Quick start

[Installation](docs/quick-start.md#build) · [Input formats](docs/quick-start.md#inputs)

For a COLMAP scene with undistorted PNG images, run these commands from the repository root.

```bash
bash build.sh
./build/flashcity /path/to/scene out/demo --preset large
```

Open `out/demo/mesh.ply` in a mesh viewer.

### Reproduce the reported meshes

[Reproduction guide](docs/quick-start.md#replay-a-recorded-run) · [MatrixCity source archive](benchmarks/matrixcity-source.tar.gz) · [GauU-Scene source archive](benchmarks/gauu-source.tar.gz)

## Citation

<details>
<summary>BibTeX</summary>

If you use FlashCity in your research, please cite the software with this BibTeX entry.

```bibtex
@misc{wang2026flashcity,
  author  = {Wang, Tengkai and {Astra 6.3}},
  title   = {{FlashCity}: Reconstructing City-Scale Surfaces in Seconds},
  year    = {2026},
  url     = {https://github.com/ShabbyWang-hash/FlashCity}
}
```

</details>

## Contact

For questions or collaboration, contact Tengkai Wang at [tengkai.wang@research.uwa.edu.au](mailto:tengkai.wang@research.uwa.edu.au).

no paper, just code<br>
all done by Astra 6.3 god
