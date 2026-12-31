# Render the three GauU-Scene animations

Each animation uses the vertex colors and triangles from one scored PLY. The camera moves around a fixed target. A diagonal wipe switches between color and a neutral material with directional light and shadows.

The renderer averages the shading normals over adjacent vertices, adjusts exposure and saturation, adds depth shading and downsamples a 2× supersampled image. It leaves positions, connectivity and holes unchanged. Rendering time is separate from reconstruction.

The [Residence camera](residence.camera) looks across a junction beside a sports court. Across 96 frames, 0.40% of the camera rays missed every triangle, compared with 4.54% on the [previous path over the towers](https://github.com/ShabbyWang-hash/FlashCity/blob/4f837e5a4d524f8b77bad3ad4fccd4c600025cd1/gallery/residence.camera). The renderer counts these rays before downsampling. The percentage describes the camera view only. Both paths use the same scored mesh.

## Build and run

Install a C++17 compiler with OpenMP, Embree 3, OpenCV 4, libwebp and libwebpmux. Run these commands from the repository root after [reconstructing the three scenes](../docs/quick-start.md#replay-a-recorded-run).

```bash
mkdir -p build
g++ -std=c++17 -O3 -march=native -fopenmp gallery/render.cpp -o build/render \
    $(pkg-config --cflags opencv4) -lembree3 -lopencv_core -lopencv_imgproc -lwebpmux -lwebp

for scene in russian modern residence; do
    OMP_NUM_THREADS=9 ./build/render "out/$scene/mesh.ply" "gallery/$scene.camera" "out/$scene.webp"
done
```

The program reads the specific little-endian XYZRGB triangle layout that FlashCity writes. Use a 64-bit host with enough memory for the mesh and acceleration structure. Each camera file stores the position, target, three camera axes, orbit scale and focal length in units of image width. The output is a 576 × 384 WebP loop with 96 frames at 20 fps. Renderer and encoder versions can affect the compressed bytes.

[Russian Building](../docs/russian.webp) · [Modern Building](../docs/modern.webp) · [Residence](../docs/residence.webp)
