<h1 align="center">FlashCity</h1>

<p align="center">
  To our knowledge, FlashCity is the <a href="benchmarks/timing.md#matrixcity-aerial"><strong>first framework</strong></a> to turn thousands of calibrated photos<br>
  into <strong>accurate city-scale meshes in seconds</strong> on a single consumer GPU.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="docs/engine.md">Method</a> &nbsp;·&nbsp;
  <a href="src/">CUDA source</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="docs/engine.md#matrixcity-aerial-in-467-seconds">
    <picture>
      <source media="(max-width: 600px)" srcset="docs/aerial-pipeline-mobile.svg">
      <img src="docs/aerial-pipeline.svg" width="100%" alt="MatrixCity Aerial on one RTX 5090. From 5,621 photos to 38.98 million triangles in 4.67 s. Input 2.640 s, MVS depth 1.441 s, depth fusion 0.282 s, meshing 0.050 s, PLY export 0.178 s and other process time 0.076 s.">
    </picture>
  </a>
</p>

<p align="center">
  <a href="docs/aerial.jpg"><img src="docs/flashcity.webp" width="100%" alt="A flight over the reconstructed MatrixCity skyline, switching between vertex colors and shaded geometry"></a><br>
  <sub>MatrixCity Aerial &nbsp;·&nbsp; <a href="docs/aerial.jpg">Full resolution</a> &nbsp;·&nbsp; <a href="docs/engine.md#matrixcity-aerial-in-467-seconds">Stage timings</a></sub>
</p>

## Drone flyovers

FlashCity turns calibrated photos into colored 3D meshes in seconds. The moving divider reveals the geometry beneath the vertex colors.

| Russian Building | Modern Building | Residence |
|:---:|:---:|:---:|
| [![Lakeside campus and towers](docs/russian.webp)](docs/russian.webp) | [![Stepped rooftops around an open courtyard](docs/modern.webp)](docs/modern.webp) | [![Residential blocks and a street junction beside the sports court](docs/residence.webp)](docs/residence.webp) |

<p align="center"><sub>GauU-Scene &nbsp;·&nbsp; <a href="gallery/">Camera paths and renderer</a></sub></p>

## Results

**Time · mesh F1** on five scenes. FlashCity times include image loading through mesh export. The other methods report training time.

| Scene | Images | [FlashCity](benchmarks/results.json) | [MetroGS](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_MetroGS_Efficient_and_CVPR_2026_supplemental.pdf#page=1) | [CityGaussianV2](https://dekuliutesla.github.io/CityGaussianV2/static/paper/CityGaussianV2.pdf#page=16) |
|:---|---:|---:|---:|---:|
| Aerial | 5,621 | **4.67 s · 81.64%** | 415 min · 67.7% | 181 min · 49.2% |
| Street | 4,075 | **3.01 s · 77.56%** | — · [60.7%](https://arxiv.org/pdf/2511.19172#page=6) | 149 min · 49.9% |
| Russian Building | 500 | **1.40 s · 74.35%** | 106 min · 58.5% | 177 min · 53.7% |
| Modern Building | 633 | **1.68 s · 71.73%** | 149 min · 52.4% | 185 min · 48.9% |
| Residence | 958 | **2.28 s · 75.21%** | 156 min · 49.4% | 181 min · 46.5% |

<details>
<summary>More comparisons · CityGaussian, CityGS-X, UrbanGS, TwinScape-GS, 2DGS, GOF and SuGaR</summary>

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

[Benchmark data](benchmarks/) · [Hardware and timing](benchmarks/timing.md#city-scale-meshes) · [Replay the results](#reproduce-the-reported-meshes)

## Quick start

### Reproduce the reported meshes

We used **A33 for MatrixCity** and **A66 for GauU-Scene** to generate the five meshes in [Results](#results). The [current engine](src/) is A83 and can produce different meshes with the same settings.

[Install the dependencies](docs/quick-start.md#build), then run the block for your dataset from the repository root. Replace `/data/…` with your [prepared scene paths](docs/quick-start.md#replay-a-recorded-run) and use a new output directory for each run.

`--check` compares the calibration files, selected views and exported `mesh.ply` against the [recorded SHA-256 hashes](benchmarks/results.json). Add `--inspect` to check just the calibration and views without a GPU.

#### MatrixCity · [A33 source](benchmarks/matrixcity-source.tar.gz)

Export `NVCOMP_ROOT` with the path to the nvCOMP 6 SDK before building. Aerial reads PNGs from `images_1.2/` and Street from `images/`.

```bash
mkdir -p build/matrixcity
tar -xzf benchmarks/matrixcity-source.tar.gz -C build/matrixcity
bash build/matrixcity/build.sh
matrix=build/matrixcity/build/flashcity
python3 benchmarks/run.py aerial /data/aerial out/aerial --binary "$matrix" --check
python3 benchmarks/run.py street /data/street out/street --binary "$matrix" --check
```

#### GauU-Scene · [A66 source](benchmarks/gauu-source.tar.gz)

All three scenes use JPEGs in `images_3.4175/` and the original `sparse/0/points3D.bin`.

```bash
mkdir -p build/gauu
tar -xzf benchmarks/gauu-source.tar.gz -C build/gauu
FLASHCITY_NVJPEG=1 bash build/gauu/build.sh
gauu=build/gauu/build/flashcity
python3 benchmarks/run.py russian /data/russian out/russian --binary "$gauu" --check
python3 benchmarks/run.py modern /data/modern out/modern --binary "$gauu" --check
python3 benchmarks/run.py residence /data/residence out/residence --binary "$gauu" --check
```

### Run the current engine (A83)

For a new MatrixCity reconstruction, prepare PNGs in `images/` and a binary COLMAP model in `sparse/0/`.

```bash
bash build.sh
./build/flashcity /path/to/scene out/demo --preset large
```

Open `out/demo/mesh.ply` in a mesh viewer. [Input formats and presets](docs/quick-start.md#inputs)

## Citation

If you use FlashCity in your research, please cite the software with this BibTeX entry.

```bibtex
@misc{wang2026flashcity,
  author  = {Wang, Tengkai and {Astra 6.3}},
  title   = {{FlashCity}: Reconstructing City-Scale Surfaces in Seconds},
  year    = {2026},
  version = {Git revision cd879f0},
  url     = {https://github.com/ShabbyWang-hash/FlashCity}
}
```

## Contact

For questions or collaboration, contact Tengkai Wang at [tengkai.wang@research.uwa.edu.au](mailto:tengkai.wang@research.uwa.edu.au).

no paper, just code<br>
all done by Astra 6.3 god
