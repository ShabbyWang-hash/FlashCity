<h1 align="center">FlashCity</h1>

<p align="center">
  FlashCity reconstructs a <strong>city-scale mesh from 5,621 calibrated photos in 4.79 seconds</strong><br>
  on one RTX 5090, with <strong>81.55% mesh F1</strong> on MatrixCity Aerial.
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
    <img src="docs/aerial-pipeline.svg" width="100%" alt="MatrixCity Aerial on one RTX 5090. From 5,621 photos to 38.97 million triangles in 4.79 s. Input 2.691 s, MVS depth 1.486 s, depth fusion 0.300 s, meshing 0.051 s, PLY export 0.187 s and other process time 0.077 s.">
  </picture>
</p>

<p align="center">
  <img src="docs/flashcity.webp" width="100%" alt="A flight over the reconstructed MatrixCity skyline, switching between vertex colors and shaded geometry"><br>
  <sub>MatrixCity Aerial &nbsp;·&nbsp; <a href="docs/aerial.jpg">Full resolution</a> &nbsp;·&nbsp; <a href="docs/engine.md#matrixcity-aerial">Stage timings</a></sub>
</p>

## Drone flyovers

The moving divider reveals the geometry beneath the vertex colors. Each flight uses the mesh scored below.

| Russian Building | Modern Building | Residence |
|:---:|:---:|:---:|
| ![Lakeside campus and towers](docs/russian.webp) | ![Stepped rooftops around an open courtyard](docs/modern.webp) | ![Residential blocks and a street junction beside the sports court](docs/residence.webp) |

<p align="center"><sub>GauU-Scene &nbsp;·&nbsp; <a href="gallery/">Camera paths and renderer</a></sub></p>

## Results

We used one FlashCity build on a single RTX 5090 for all five scenes. Each cell shows **time · mesh F1**. FlashCity times cover launch through mesh export and exit, using the median of three runs. The other methods report training time.

| Scene | Images | FlashCity | MetroGS | CityGaussianV2 |
|:---|---:|---:|---:|---:|
| Aerial | 5,621 | **4.79 s · 81.55%** | 415 min · 67.7% | 181 min · 49.2% |
| Street | 4,075 | **2.41 s · 77.56%** | — · 60.7% | 149 min · 49.9% |
| Russian Building | 500 | **1.54 s · 74.33%** | 106 min · 58.5% | 177 min · 53.7% |
| Modern Building | 633 | **1.96 s · 71.73%** | 149 min · 52.4% | 185 min · 48.9% |
| Residence | 958 | **2.57 s · 75.21%** | 156 min · 49.4% | 181 min · 46.5% |

<details>
<summary>More comparisons · CityGaussian, CityGS-X, UrbanGS, TwinScape-GS, 2DGS, GOF and SuGaR</summary>

| Method | Aerial | Street | Russian Building | Modern Building | Residence |
|:---|---:|---:|---:|---:|---:|
| FlashCity | **4.79 s · 81.55%** | **2.41 s · 77.56%** | **1.54 s · 74.33%** | **1.96 s · 71.73%** | **2.57 s · 75.21%** |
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

Build once with nvCOMP and nvJPEG. Aerial and Street each have their own settings. All three drone captures share one configuration.

[Reproduce all five scenes](docs/quick-start.md#reproduce-the-five-meshes) · [Timing and quality](benchmarks/README.md) · [Earlier results](benchmarks/README.md#earlier-results)

## Citation

If you use FlashCity in your research, please cite the software with this BibTeX entry.

```bibtex
@misc{wang2026flashcity,
  author  = {Wang, Tengkai and {Astra 6.3}},
  title   = {{FlashCity}: Reconstructing City-Scale Surfaces in Seconds},
  year    = {2026},
  url     = {https://github.com/ShabbyWang-hash/FlashCity}
}
```

## Contact

For questions or collaboration, contact Tengkai Wang at [tengkai.wang@research.uwa.edu.au](mailto:tengkai.wang@research.uwa.edu.au).

no paper, just code<br>
all done by Astra 6.3 god
