# FlashCity

> **5,621 images → 38.98 million triangles in 4.67 seconds** on a single RTX 5090.

FlashCity reconstructs a colored city mesh from calibrated images on CUDA. It requires no training, pretrained weights or input depth maps.

[![A flight over MatrixCity Aerial comparing vertex colors and shaded geometry on the same reconstructed mesh](docs/flashcity.webp)](docs/aerial.jpg)

*MatrixCity Aerial · The sweep switches between vertex color and shaded geometry on the same mesh. [Inspect the skyline at full resolution](docs/aerial.jpg).*

## City-scale reconstruction

| MatrixCity scene | Calibrated images | Reconstruction | Triangles | Mesh F1 |
|:---|---:|---:|---:|---:|
| Aerial | 5,621 × 1600 × 900 | **4.67 s** | 38,977,245 | **81.64%** |
| Street | 4,075 × 1000 × 1000 | **3.01 s** | 7,880,503 | **77.56%** |

Each time covers one process from image loading through mesh export. Camera estimation, evaluation and rendering are separate. F1 uses the native sampling budget for each mesh.

[Benchmark protocol](benchmarks/README.md) · [Measurements and mesh hashes](benchmarks/results.json) · [MatrixCity dataset](https://github.com/city-super/MatrixCity)

This preview includes the flyover and benchmark records. The reconstruction engine is not included.
