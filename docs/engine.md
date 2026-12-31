# Where reconstruction time goes

[FlashCity](../README.md) limits how many images each match needs, reduces the number of candidate depths it tests and overlaps camera work with image decoding. The final mesh writer finishes before the process timer stops.

## Select views and prepare the images

[Scene loading](../src/scene.cpp) reads calibrated cameras and builds a fixed-size neighborhood for each reference view. [Ray geometry](../src/ray_graph.hpp) estimates the scale of a capture from camera positions and viewing directions. Where the input contains sparse tracks, the GauU-Scene configuration also [refits the sparse points](../src/refit.hpp) using the corrected camera rays. This keeps proposed depths in the same coordinate system as the image measurements.

Once image names and intrinsics are available, [the engine](../src/main.cu) starts decoding while the CPU builds the neighbor graph. The recorded recipes use [batched PNG decompression](../src/png_batch.cu) on MatrixCity and [nvJPEG](../src/jpeg.hpp) on GauU-Scene.

## Estimate depth and extract a surface

[CUDA PatchMatch](../src/match.cu) searches a coarse image pyramid and propagates promising planes into finer levels. Each level uses a limited set of source views. Cross-view checks reject inconsistent depth estimates. The [fusion stage](../src/fuse.cu) accumulates oriented observations in spatial blocks and extracts triangles from the resulting field.

The [output path](../src/output.cuh) packs mesh data on the GPU. Separate workers can write independent file ranges while subsequent data is transferred. The benchmark recipes select mapped output and specify the number of writers. All writers finish before the final file rename.

## MatrixCity Aerial

The [Aerial run](../benchmarks/results.json) used 5,621 calibrated PNGs. FlashCity estimated depth from the photographs, fused the depth maps and wrote a colored mesh with 38,967,274 triangles. The elapsed time was 4.7921 seconds from process launch to exit.

| Stage | Time | Included work |
|:---|---:|:---|
| Input | 2.691 s | Read the camera model, select views, wait for the images and initialize CUDA data. |
| Multi-view stereo | 1.486 s | Build the image pyramid, estimate depth with PatchMatch, check agreement across views and propagate local planes. |
| Depth fusion | 0.300 s | Allocate sparse blocks, estimate local surfaces, test visibility and build the surface field. |
| Meshing | 0.051 s | Extract triangles with marching cubes, filter connected components and refine the surface. |
| PLY export | 0.187 s | Pack vertex colors and geometry and write the file. |
| Other process time | 0.077 s | Time outside the named counters, including process startup and exit. |

Fusion and meshing together took **0.351 s**. The input row counts only the part of image loading left after camera processing. The full 2.681 s image task overlaps that work.

## Stage timings

These counters come from the median trial for each [scene](../benchmarks/results.json). The photo task overlaps camera processing. Only the remaining wait contributes to the input stage.

| Scene | Photo task | Wait for images | Mesh write | Process time |
|:---|---:|---:|---:|---:|
| Aerial | 2.681 s | 2.651 s | 0.187 s | 4.792 s |
| Street | 1.129 s | 1.126 s | 0.060 s | 2.405 s |
| Russian Building | 0.212 s | 0.003 s | 0.080 s | 1.543 s |
| Modern Building | 0.249 s | 0.028 s | 0.098 s | 1.957 s |
| Residence | 0.279 s | 0.008 s | 0.106 s | 2.567 s |

[All stage timings](../benchmarks/results.json) · [Reproduce the five meshes](quick-start.md#reproduce-the-five-meshes) · [Compare measurement boundaries](../benchmarks/timing.md)
