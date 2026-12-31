# MatrixCity benchmarks

[FlashCity](../README.md) uses camera frusta to select neighboring views, estimates depth with multiscale PatchMatch, checks agreement across views and extracts a triangle mesh from a sparse oriented surface field. Both runs used one GeForce RTX 5090 and the same engine binary with separate settings for aerial and street-level views.

## Input and timing

The [MatrixCity](https://github.com/city-super/MatrixCity) scenes are synthetic. The aerial run used all 5,621 supplied images at 1600 × 900. The street run used all 4,075 at 1000 × 1000. Both used known camera intrinsics and poses with zero sparse observations. The dimensions describe the input images. Matching operates on a lower-resolution image pyramid.

The process timer starts at launch and ends when the writer and process exit. It covers camera loading, image reads and decoding, CUDA initialization, matching, cross-view checks, fusion, mesh extraction and writing the colored PLY. Camera estimation, input preparation, evaluation, visualization and explicit disk synchronization are outside this interval. Files may be cached.

| Scene | Process time | Engine time | Vertices | Triangles |
|---|---:|---:|---:|---:|
| Aerial | 4.6667 s | 4.6189 s | 20,014,391 | 38,977,245 |
| Street | 3.0143 s | 2.9986 s | 4,321,279 | 7,880,503 |

These are individual recorded runs. The two scenes were used during development.

## Surface quality

The evaluator samples the mesh, aligns it with the scene reference using ICP and measures distances in both directions under the benchmark crop and threshold. Precision measures how much of the sampled reconstruction is close to the reference. Recall measures how much of the reference is close to the reconstruction. F1 is their harmonic mean.

| Scene | Distance threshold in evaluation coordinates | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Aerial | 0.00645471 | 74.37% | 90.47% | **81.64%** |
| Street | 0.62867135 | 76.69% | 78.46% | **77.56%** |

Native sampling requests one sample per vertex plus one per triangle. Sampling density can affect recall. We also evaluated the same files with a fixed sample count for each scene.

| Scene | Native samples | Fixed samples | F1 with fixed samples |
|---|---:|---:|---:|
| Aerial | 58,991,636 | 30,185,854 | 81.44% |
| Street | 12,201,782 | 9,834,414 | 77.61% |

## Flyover

The [ten-second animation](../docs/flashcity.webp) shows the exact Aerial mesh used for scoring. A virtual camera moves between a wide view of the waterfront and the towers. The two renderings share the same triangles, camera path and visibility. One displays the vertex colors with exposure adjustment. The other uses neutral material, directional lighting and shadows. Both use depth shading and supersampling. No holes were filled for display.

The [records](results.json) include the input counts, output hashes, evaluation seed, unrounded scores and separate depth checks on held-out views. The depth checks compare the first mesh hit along a camera ray to valid reference depth. Missing hits count as failures at the 1% relative error threshold.

## Credit

The source imagery and reference geometry come from [MatrixCity](https://github.com/city-super/MatrixCity) by Li et al. (ICCV 2023). The animation is rendered from the reconstructed mesh.
