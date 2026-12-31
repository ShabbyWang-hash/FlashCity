// Render the GauU-Scene gallery from an unmodified, colored FlashCity PLY.
// The camera file stores eye, target, three camera axes, radius and focal length.
#include <webp/encode.h>
#include <webp/mux.h>
#include <memory>
#include <stdexcept>
#include <vector>
#include <opencv2/core.hpp>

#include <opencv2/imgproc.hpp>
#include <embree3/rtcore.h>

#include <iostream>
#include <fstream>
#include <cmath>
#include <algorithm>
using namespace std;
using namespace cv;
using V = Vec3f;
using I = Vec3i;
#pragma pack(push, 1)
struct Vert {
    float x, y, z;
    uchar r, g, b;
};
struct Face {
    uchar n;
    int a, b, c;
};
#pragma pack(pop)
float sat(float a) { return std::clamp(a, 0.f, 1.f); }
float smooth(float a) {
    a = sat(a);
    return a * a * (3 - 2 * a);
}
V norm3(V a) { return a * (1.f / sqrtf(a.dot(a) + 1e-20f)); }
inline V vec(float a, float b, float c) { return V(c, b, a); }
V mix3(V a, V b, float t) { return a + (b - a) * t; }
struct World {
    RTCDevice dev;
    RTCScene scene;
    V *P;
    I *F;
    vector<V> C, N;
    int n = 0, m = 0;
    size_t primaryRays = 0, missedRays = 0;
    World(const char *file) {
        ifstream f(file, ios::binary);
        string line;
        f.exceptions(ios::failbit | ios::badbit);
        bool little = false;
        if (!getline(f, line) || line != "ply")
            throw runtime_error("Invalid PLY");
        while (getline(f, line) && line != "end_header") {
            if (line == "format binary_little_endian 1.0")
                little = true;
            if (line.substr(0, 15) == "element vertex ")
                n = stoi(line.substr(15));
            if (line.substr(0, 13) == "element face ")
                m = stoi(line.substr(13));
        }
        cerr << n << " " << m << "\n";
        auto start = f.tellg();
        f.seekg(0, ios::end);
        if (!little || n <= 0 || m <= 0 || f.tellg() - start != 15LL * n + 13LL * m)
            throw runtime_error("Expected a binary XYZRGB FlashCity triangle mesh");
        f.seekg(start);
        static_assert(sizeof(V) == 12 && sizeof(I) == 12 && sizeof(Vert) == 15 && sizeof(Face) == 13);
        dev = rtcNewDevice("threads=10");
        if (!dev)
            throw runtime_error("Cannot create Embree device");
        scene = rtcNewScene(dev);
        RTCGeometry g = rtcNewGeometry(dev, RTC_GEOMETRY_TYPE_TRIANGLE);
        P = (V *)rtcSetNewGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, 12, n);
        F = (I *)rtcSetNewGeometryBuffer(g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 12, m);
        if (!P || !F)
            throw runtime_error("Cannot allocate mesh buffers");
        C.resize(n);
        N.resize(n);
        vector<Vert> vp(65536);
        vector<Face> fp(65536);
        for (int i = 0; i < n; i += 65536) {
            int s = min(65536, n - i);
            f.read((char *)vp.data(), s * 15);
            for (int j = 0; j < s; ++j) {
                auto &a = vp[j];
                P[i + j] = V(a.x, a.y, a.z);
                C[i + j] = vec(a.r, a.g, a.b);
            }
        }
        for (int i = 0; i < m; i += 65536) {
            int s = min(65536, m - i);
            f.read((char *)fp.data(), s * 13);
            for (int j = 0; j < s; ++j) {
                auto [d, a, b, c] = fp[j];
                if (d != 3 || min({a, b, c}) < 0 || max({a, b, c}) >= n)
                    throw runtime_error("Invalid face indices");
                F[i + j] = I(a, b, c);
                auto k = (P[b] - P[a]).cross(P[c] - P[a]);
                N[a] += k;
                N[b] += k;
                N[c] += k;
            }
        }
        // Smooth lighting normals over one ring, keeping face indices and positions fixed.
        for (auto &k : N)
            k = norm3(k);
        vector<V> total(n, V(0, 0, 0));
        for (int i = 0; i < m; i++) {
            auto t = F[i];
            for (int j = 0; j < 3; j++) {
                int x = t[j], y = t[(j + 1) % 3];
                float w = sat((N[x].dot(N[y]) - .28f) * 1.39f);
                total[x] += N[y] * w;
                total[y] += N[x] * w;
            }
        }
        for (int i = 0; i < n; i++)
            N[i] += total[i] * .30f;
        vector<V>().swap(total);
        for (auto &k : N)
            k = norm3(k);
        rtcCommitGeometry(g);
        rtcAttachGeometry(scene, g);
        rtcReleaseGeometry(g);
        rtcCommitScene(scene);
        cerr << "Mesh ready" << endl;
    }
    ~World() {
        rtcReleaseScene(scene);
        rtcReleaseDevice(dev);
    }
    Mat3b render(int w, int h, float dist, float focal, float mode, int aa, V right, V down, V view,
                 V eye) {
        V up = norm3(-.67f * down - .77f * view);
        int W = w * aa, H = h * aa;
        float ff = focal * W;
        Mat3b img(H, W);
        Mat1f depth(H, W, 0.f);
        V light = norm3(-.68f * right - .85f * down - .57f * view);
#pragma omp parallel for schedule(dynamic, 4)
        for (int j = 0; j < H; ++j) {
            RTCIntersectContext ctx;
            rtcInitIntersectContext(&ctx);
            auto p = img.ptr<Vec3b>(j);
            auto q = depth.ptr<float>(j);
            V base = view + down * ((j + .5f - H * .5f) / ff);
            for (int i = 0; i < W; i++) {
                V rd = base + right * ((i + .5f - W * .5f) / ff);
                RTCRayHit rh{};
                rh.ray = {eye[0], eye[1], eye[2], .025f, rd[0], rd[1], rd[2], 0, 10000, ~0u, 0, 0};
                rh.hit.geomID = RTC_INVALID_GEOMETRY_ID;
                rtcIntersect1(scene, &ctx, &rh);
                float u = (i + .5f) / W, v = (j + .5f) / H;
                if (rh.hit.geomID == RTC_INVALID_GEOMETRY_ID) {
                    p[i] = mix3(vec(41, 62, 84), vec(8, 15, 24), v);
                    continue;
                }
                float t = rh.ray.tfar;
                q[i] = t;
                auto f = F[rh.hit.primID];
                float a = rh.hit.u, b = rh.hit.v, c = 1 - a - b;
                V pt = eye + rd * t;
                V Nf = norm3(V(rh.hit.Ng_x, rh.hit.Ng_y, rh.hit.Ng_z));
                V ns = norm3(N[f[0]] * c + N[f[1]] * a + N[f[2]] * b);
                if (Nf.dot(ns) < 0)
                    ns = -ns;
                V normal = norm3(mix3(Nf, ns, .96f));
                if (normal.dot(rd) > 0)
                    normal = -normal;
                V rgb = C[f[0]] * c + C[f[1]] * a + C[f[2]] * b;
                float lit = max(0.f, normal.dot(light)), sun = 1;
                if (lit > 0.01f) {
                    V org = pt + normal * .001f;
                    RTCRay r = {org[0],   org[1], org[2], .002f, light[0], light[1],
                                light[2], 0,      10,     ~0u,   0,        0};
                    rtcOccluded1(scene, &ctx, &r);
                    if (r.tfar < 0)
                        sun = 0;
                }
                float ambient = sat(.48 + .52 * normal.dot(up));
                float k = lit * sun;
                V clay = vec(44, 60, 78) + vec(77, 84, 93) * ambient + vec(113, 96, 70) * k;
                float gray = rgb.dot(vec(.299f, .587f, .114f));
                V color = (rgb * 1.16f - vec(gray, gray, gray) * .16f) * 1.085f + vec(0, 1, 3);
                float fog = sat((t / dist - .94f) * .32f);
                V out = mix3(color, clay, smooth(((u + .105f * (v - .5f)) - mode) * 750 + .5f));
                p[i] = mix3(out, vec(132, 165, 197), fog);
                if (abs(u + .105f * (v - .5f) - mode) < .0018f)
                    p[i] = vec(210, 250, 110);
            }
        }
        // Measure coverage at the same subpixel positions used for rendering.
        primaryRays += depth.total();
        missedRays += depth.total() - countNonZero(depth);

        // Attenuate local depth discontinuities before the supersampling resolve.
#pragma omp parallel for schedule(dynamic, 8)
        for (int j = 0; j < H; ++j) {
            for (int i = 0; i < W; i++) {
                float t = depth(j, i);
                if (!t)
                    continue;
                float s = 0;
                for (int r : {2 * aa, 5 * aa, 12 * aa}) {
                    float scale = t * r / ff;
                    for (int l = 0; l < 4; l++) {
                        int dx = l == 0 ? 0 : r, dy = l == 1 ? 0 : l == 3 ? -r : r;
                        if (i < dx || i >= W - dx || j < abs(dy) || j >= H - abs(dy))
                            continue;
                        float a = (t - depth(j + dy, i + dx)) / scale,
                              b = (t - depth(j - dy, i - dx)) / scale;
                        if (abs(a) < 5 && abs(b) < 5)
                            s += sat((a + b) * .6f - .12f);
                    }
                }
                img(j, i) *= 1.f - .036f * s;
            }
        }
        Mat3b out;
        resize(img, out, {w, h}, 0, 0, INTER_AREA);
        return out;
    }
};
int main(int argc, char **argv) try {
    if (argc != 4) {
        cerr << "Usage: render mesh.ply scene.camera output.webp\n";
        return 1;
    }
    setNumThreads(1);
    ifstream camera(argv[2]);
    camera.exceptions(ios::failbit | ios::badbit);
    V origin, target, x, y, z;
    for (auto axis : {&origin, &target, &x, &y, &z})
        for (int j = 0; j < 3; j++)
            camera >> (*axis)[j];
    float radius, focal;
    camera >> radius >> focal;
    if (!(radius > 0 && focal > 0))
        throw runtime_error("Invalid camera");
    World world(argv[1]);
    constexpr int w = 576, h = 384, frames = 96, ms = 50;
    WebPAnimEncoderOptions opt;
    WebPAnimEncoderOptionsInit(&opt);
    opt.anim_params.loop_count = 0;
    unique_ptr<WebPAnimEncoder, decltype(&WebPAnimEncoderDelete)> enc(WebPAnimEncoderNew(w, h, &opt),
                                                                      WebPAnimEncoderDelete);
    WebPConfig cfg;
    WebPConfigInit(&cfg);
    cfg.method = 3;
    cfg.quality = 76;
    cfg.thread_level = 1;
    if (!enc)
        throw runtime_error("WebP encoder allocation failed");
    for (int i = 0; i < frames; i++) {
        float t = 2 * CV_PI * i / frames;
        V eye = origin + radius * (.126f * sinf(t) * x + .039f * cosf(t) * y - .052f * cosf(t) * z);
        V view = norm3(target - eye), right = norm3(y.cross(view)), down = view.cross(right);
        float cut = .5f + .685f * sinf(t + .18f);
        auto out = world.render(w, h, 1.32f * radius, focal, cut, 2, right, down, view, eye);

        WebPPicture pic;
        WebPPictureInit(&pic);
        pic.width = w;
        pic.height = h;
        pic.use_argb = 1;
        bool ok = WebPPictureImportBGR(&pic, out.data, (int)out.step) &&
                  WebPAnimEncoderAdd(enc.get(), &pic, i * ms, &cfg);
        WebPPictureFree(&pic);
        if (!ok)
            throw runtime_error("WebP frame encoding failed");
    }
    WebPData data;
    WebPDataInit(&data);
    if (!WebPAnimEncoderAdd(enc.get(), nullptr, frames * ms, nullptr) ||
        !WebPAnimEncoderAssemble(enc.get(), &data))
        throw runtime_error("WebP assembly failed");
    ofstream dest(argv[3], ios::binary);
    dest.exceptions(ios::badbit | ios::failbit);
    dest.write((const char *)data.bytes, data.size);
    dest.close();
    cerr << "Camera rays missing the mesh: " << world.missedRays << "/" << world.primaryRays
         << " (" << 100.0 * world.missedRays / world.primaryRays << "%)\n";
    cerr << frames << " frames " << data.size << " bytes\n";
    WebPDataClear(&data);
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
