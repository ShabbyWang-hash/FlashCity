# FlashCity benchmarks

[FlashCity](../README.md) uses camera frusta to select neighboring views, estimates depth with multiscale PatchMatch, checks agreement across views and extracts a triangle mesh from a sparse oriented surface field. Both MatrixCity runs used one GeForce RTX 5090 and the same engine binary with separate settings for aerial and street-level views.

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

## GauU-Scene

[Three real drone captures](https://saliteta.github.io/CUHKSZ_SMBU/) share one [configuration](../configs/gauu.json) and GPU model. Every ninth image in increasing camera image ID order is held out, starting at index zero. The columns count only the selected images.

| Scene | Selected | Held out | Process | Triangles | Native F1 | Equal-count F1 |
|---|---:|---:|---:|---:|---:|---:|
| Russian Building | 500 | 63 | 1.4831 s | 33,437,075 | 73.96% | 70.31% |
| Modern Building | 633 | 80 | 1.9334 s | 48,088,330 | 66.96% | 63.52% |
| Residence | 958 | 120 | 2.6884 s | 53,553,027 | 69.99% | 66.35% |

The evaluator uses fixed registration across methods and a scene-specific polygon crop. It sets the distance threshold to 1.5 times the mean nearest-neighbor distance in the reference and uses voxels half that size. The native budget is the sum of vertex and face counts. The equal-count check holds the requested sample count fixed across methods per scene. Both use the raw mesh and seed 20260830. See the [timing comparison](timing.md) for the earlier engine and published MVS times.

## Source versions

The [current source](../src/) is the latest T0-Revisited engine available for this release. The scored meshes came from earlier versions. Two source archives retain those versions with portable build scripts. Each archive contains the engine source and build script, without datasets or executables.

| Recorded builds | Source | Archive SHA-256 |
|---|---|---|
| MatrixCity | [Source archive](matrixcity-source.tar.gz) | `cd1520ba3d1f9ac846e7d3e7ffff278b5c47777f6a96298998c5f2f1db9ab78f` |
| GauU-Scene | [Source archive](gauu-source.tar.gz) | `70e7fcc7d9933aeeab02c6ea8f090f7cf49b8def220083e4d92bc348ec667638` |

We built the current engine and both archived versions. All five selected view lists matched the recorded SHA-256 values using the current engine and their respective archives. Those checks validate the input split only. We have not repeated full GPU reconstruction with the repackaged archives.

The current engine completed both MatrixCity reconstructions with the archived settings. It produced 38,967,274 triangles on Aerial and 7,880,456 on Street in single functional runs of 6.47 s and 3.71 s. The mesh hashes changed. These runs have no new F1 measurements. Follow the [replay guide](../docs/quick-start.md#replay-a-recorded-run) to compare local outputs against the [recorded hashes](results.json).

## Credit

The source imagery and reference geometry come from [MatrixCity](https://github.com/city-super/MatrixCity) by Li et al. (ICCV 2023). The animation is rendered from the reconstructed mesh.
