# Where reconstruction time goes

[FlashCity](../README.md) limits how many images each match needs, reduces the number of candidate depths it tests and overlaps camera work with image decoding. The final mesh writer finishes before the process timer stops.

## Select views and prepare the images

[Scene loading](../src/scene.cpp) reads calibrated cameras and builds a fixed-size neighborhood for each reference view. [Ray geometry](../src/ray_graph.hpp) estimates the scale of a capture from camera positions and viewing directions. Where the input contains sparse tracks, the GauU-Scene configuration also [refits the sparse points](../src/refit.hpp) using the corrected camera rays. This keeps proposed depths in the same coordinate system as the image measurements.

Once image names and intrinsics are available, [the engine](../src/main.cu) starts decoding while the CPU builds the neighbor graph. The recorded recipes use [batched PNG decompression](../src/png_batch.cu) on MatrixCity and [nvJPEG](../src/jpeg.hpp) on GauU-Scene.

## Estimate depth and extract a surface

[CUDA PatchMatch](../src/match.cu) searches a coarse image pyramid and propagates promising planes into finer levels. Each level uses a limited set of source views. Cross-view checks reject inconsistent depth estimates. The [fusion stage](../src/fuse.cu) accumulates oriented observations in spatial blocks and extracts triangles from the resulting field.

The [output path](../src/output.cuh) packs mesh data on the GPU. Separate workers can write independent file ranges while subsequent data is transferred. The benchmark recipes select mapped output and specify the number of writers. All writers finish before the final file rename.

## MatrixCity Aerial in 4.67 seconds

The [Aerial run](../benchmarks/results.json) used 5,621 calibrated PNGs. FlashCity estimated depth from the photographs, fused the depth maps and wrote a colored mesh with 38,977,245 triangles. The elapsed time was 4.6667 seconds from process launch to exit.

| Stage | Time | Included work |
|:---|---:|:---|
| Input | 2.640 s | Read the camera model, select views, wait for the images and initialize CUDA data. |
| Multi-view stereo | 1.441 s | Build the image pyramid, estimate depth with PatchMatch, check agreement across views and propagate local planes. |
| Depth fusion | 0.282 s | Allocate sparse blocks, estimate local surfaces, test visibility and build the surface field. |
| Meshing | 0.050 s | Extract triangles with marching cubes, filter connected components and refine the surface. |
| PLY export | 0.178 s | Pack vertex colors and geometry and write the file. |
| Other process time | 0.076 s | Time outside the named counters, including process startup and exit. |

Fusion and meshing together took **0.332 s**. The input row counts only the part of image loading left after camera processing. The full 2.627 s image task overlaps that work.

## Recorded timings

These counters come from the five [recorded builds](../benchmarks/README.md#source-versions). The photo task runs concurrently with camera processing. The wait column measures time still spent waiting for images once camera work is ready. Adding these two columns would double-count part of the same work.

| Scene | Photo task | Wait for images | Mesh write | Process time |
|:---|---:|---:|---:|---:|
| Aerial | 2.627 s | 2.588 s | 0.178 s | 4.667 s |
| Street | 1.703 s | 1.663 s | 0.067 s | 3.014 s |
| Russian Building | 0.254 s | 0.063 s | 0.104 s | 1.400 s |
| Modern Building | 0.241 s | 0.037 s | 0.113 s | 1.676 s |
| Residence | 0.260 s | 0.020 s | 0.116 s | 2.281 s |

On Modern Building, the photo task ran for 241 ms and only 37 ms remained exposed after camera processing. On Aerial, waiting for the 5,621 PNG images still took about 55% of total process time. The counters describe where time went in these runs. Isolating the speedup from each optimization would require a controlled ablation.

[All stage timings](../benchmarks/results.json) · [Run a recorded recipe](quick-start.md#replay-a-recorded-run) · [Compare measurement boundaries](../benchmarks/timing.md)
