# FlashCity benchmarks

[FlashCity](../README.md) uses camera frusta to select neighboring views, estimates depth with multiscale PatchMatch, checks agreement across views and extracts a triangle mesh from a sparse oriented surface field. It computes depth from the calibrated images. All five runs used one GeForce RTX 5090.

## Pipeline settings

The five scored meshes share the reconstruction stages above. The [run records](results.json) identify two engine builds and three sets of options.

| Scene | Build | Matching and geometric checks |
|:---|:---|:---|
| [Aerial](../configs/aerial.json) | A33 | Six source views at the coarse level, 28 initial plane hypotheses and 18 check views. Local plane propagation recovers gaps. |
| [Street](../configs/street.json) | A33 | Eight source views at the coarse level, 36 initial plane hypotheses and 24 check views. Stereo observations constrain the ground plane. |
| [Russian Building, Modern Building and Residence](../configs/gauu.json) | A66 | All three use the same settings for sparse tracks, fine matching, peer voting and local plane propagation. |

Use [the current pipeline](../docs/quick-start.md#run-the-current-pipeline) to run one build with a preset per dataset. Use [the archived builds](#source-versions) to reproduce the table on the homepage.

## Input and timing

The [MatrixCity](https://github.com/city-super/MatrixCity) scenes are synthetic. The aerial run used all 5,621 supplied images at 1600 × 900. The street run used all 4,075 at 1000 × 1000. Both used known camera intrinsics and poses with zero sparse observations. The dimensions describe the input images. Matching operates on a lower-resolution image pyramid.

The process timer starts at launch and ends when the writer and process exit. It covers camera loading, image reads and decoding, CUDA initialization, matching, cross-view checks, fusion, mesh extraction and writing the colored PLY. Camera estimation, input preparation, evaluation, visualization and explicit disk synchronization are outside this interval. Files may be cached.

| Scene | Process time | Engine time | Vertices | Triangles |
|---|---:|---:|---:|---:|
| Aerial | 4.6667 s | 4.6189 s | 20,014,391 | 38,977,245 |
| Street | 3.0143 s | 2.9489 s | 4,321,279 | 7,880,503 |

These are individual recorded runs. The five scenes in this report were used during development.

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

[Three real drone captures](https://saliteta.github.io/CUHKSZ_SMBU/) share one [configuration](../configs/gauu.json) and GPU model. Every ninth image in increasing camera image ID order is held out, starting at index zero. The image totals on the homepage count only the selected images. The [drone animations](../gallery/) show the same raw meshes used for scoring.

| Scene | Selected | Held out | Process | Triangles | Native F1 | Equal-count F1 |
|---|---:|---:|---:|---:|---:|---:|
| Russian Building | 500 | 63 | 1.4002 s | 49,733,101 | 74.35% | 70.59% |
| Modern Building | 633 | 80 | 1.6758 s | 62,159,765 | 71.73% | 67.62% |
| Residence | 958 | 120 | 2.2807 s | 67,120,401 | 75.21% | 71.48% |

The evaluator uses fixed registration across methods and a scene-specific polygon crop. It sets the distance threshold to 1.5 times the mean nearest-neighbor distance in the reference and uses voxels half that size. The native budget is the sum of vertex and face counts. The equal-count check holds the requested sample count fixed across methods per scene. Both use the raw mesh and seed 20260830. See the [engine timings](../docs/engine.md) for individual stages and the [timing comparison](timing.md) for the earlier engine and published MVS times.

## Verified replay

**All 15 reconstructions matched the published mesh files byte for byte.** We rebuilt both source archives and ran each scene three times on one RTX 5090. Each run also matched the recorded camera files, ordered view list, vertex count and triangle count.

| Scene | Original | Replay 1 | Replay 2 | Automatic replay | Mesh matches |
|:---|---:|---:|---:|---:|---:|
| Aerial | 4.6667 s | 6.5105 s | 4.6891 s | 4.7270 s | 3/3 |
| Street | 3.0143 s | 3.8162 s | 2.3599 s | 2.3705 s | 3/3 |
| Russian Building | 1.4002 s | 1.7521 s | 1.5187 s | 1.5182 s | 3/3 |
| Modern Building | 1.6758 s | 2.0814 s | 1.8672 s | 1.8677 s | 3/3 |
| Residence | 2.2807 s | 2.8549 s | 2.6621 s | 2.5184 s | 3/3 |

The first two runs used explicit builds of the archives. The third used the [benchmark runner](run.py) to select and build the source for each dataset. It also checked the bytes of every selected photo. The [replay record](replay.json) includes the source, executable, input and output hashes.

Each time covers a fresh reconstruction process from launch through mesh export and exit. We used a RAM filesystem for output and left the input cache in place between runs. Compilation, input preparation and checksum verification are outside the timer. The homepage reports the original individual runs. The replay columns show how the times varied on the same GPU.

We matched each mesh hash to the original native and equal-count evaluation records and checked precision, recall, F1, distance threshold and sample count. The scores come from those evaluations. This replay did not repeat surface sampling or registration.

[Reproduce a mesh](../docs/quick-start.md#replay-a-recorded-run) · [Original measurements](results.json)

## Source versions

The [current source](../src/) corresponds to T0-Revisited revision A83. The only change inside the source directory is the program name in the help text. The scored meshes came from earlier versions. Two source archives retain those versions with portable build scripts. Each archive contains the engine source and build script, without datasets or executables.

| Recorded builds | Source | Archive SHA-256 |
|---|---|---|
| MatrixCity (A33) | [Source archive](matrixcity-source.tar.gz) | `cd1520ba3d1f9ac846e7d3e7ffff278b5c47777f6a96298998c5f2f1db9ab78f` |
| GauU-Scene (A66) | [Source archive](gauu-source.tar.gz) | `4fefae875ed9003fc877d882a184677b76dd7eb1c64e838a60091d5d7f955ffa` |

The current engine completed both MatrixCity reconstructions with the archived settings. It produced 38,967,274 triangles on Aerial and 7,880,456 on Street in single functional runs of 6.47 s and 3.71 s. The mesh hashes changed. These runs have no new F1 measurements. Follow the [replay guide](../docs/quick-start.md#replay-a-recorded-run) to compare local outputs against the [recorded hashes](results.json).

## Credit

The source imagery and reference geometry come from [MatrixCity](https://github.com/city-super/MatrixCity) and [GauU-Scene](https://saliteta.github.io/CUHKSZ_SMBU/).
