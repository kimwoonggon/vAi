/*=============================================================================
  Written by   (contributor)
  Processing   Face swap's host-side geometry and compositing, as the original
               pipeline (kimwoonggon/vivefaceswap, tensorrtbased_vive_faceswap)
               and SimSwap's reverse2wholeimage / insightface's inswapper
               paste-back do it:
                 align   5 landmarks (left eye, right eye, nose, left / right
                         mouth corner) -> the FFHQ template (512 px, scaled by
                         size / 512) by a least-squares similarity (rotation,
                         uniform scale, translation; no reflection), the same
                         transform Umeyama's method gives
                 warp    dst(p) = src(M^-1 p), bilinear, pixel centres on integer
                         coordinates; border replicate (crops) or constant
                 paste   per face: the crop's white square warped back (bilinear,
                         border 0), > 20/255 -> 1, eroded (square kernel, anchor
                         k/2, the image edge never erodes), Gaussian-blurred
                         (sigma 0.3((k-1)/2 - 1) + 0.8, reflect-101 at the image
                         edge), then out = m * swap(M p) + (1 - m) * out.
                         Kernel sizes from the mask's extent as inswapper does:
                         erode max(size/10, 10), blur 2 max(size/20, 5) + 1,
                         times a feather factor; or fixed (SimSwap: 40 / 41).
                 faces   several faces, one identity: pasted smallest first;
                         a face's mask loses the face core (an ellipse on the
                         FFHQ template, feathered, mapped back by M) of every
                         face pasted before it, so its crop, cut from the
                         original photo, never paints an unswapped neighbour
                         back; cores that overlap a lot are left alone (the
                         larger, nearer face wins) and reported.
                 colour  optional Reinhard transfer of the swapped crop's Lab mean
                         and deviation to the target crop's, inside the crop's
                         central region.
               Everything works on the face's bounding box of the photo, never
               the whole frame.
=============================================================================*/

#ifndef EXPERIMENTAL_FACESWAP_PROCESSING_H
#define EXPERIMENTAL_FACESWAP_PROCESSING_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace model::experimental::faceswap {

// ---------------------------------------------------------------------------- types

struct Point
{
    float x = 0.0f, y = 0.0f;
};

using Landmarks = std::array<Point, 5>;   // left eye, right eye, nose, left mouth, right mouth

/** A 2 x 3 affine map: x' = a x + b y + tx, y' = c x + d y + ty. */
struct Affine
{
    double a = 1, b = 0, tx = 0;
    double c = 0, d = 1, ty = 0;

    Point apply(double x, double y) const
    {
        return { static_cast<float>(a * x + b * y + tx), static_cast<float>(c * x + d * y + ty) };
    }
    double scale() const { return std::sqrt(std::abs(a * d - b * c)); }
    /** Rotation in degrees of the map (a similarity's angle). */
    double angleDegrees() const { return std::atan2(c, a) * 180.0 / 3.14159265358979323846; }
};

inline Affine invert(const Affine& m)
{
    const double det = m.a * m.d - m.b * m.c;
    if (std::abs(det) < 1e-12)
        throw std::invalid_argument("faceswap: affine map is not invertible");
    Affine r;
    r.a = m.d / det;
    r.b = -m.b / det;
    r.c = -m.c / det;
    r.d = m.a / det;
    r.tx = -(r.a * m.tx + r.b * m.ty);
    r.ty = -(r.c * m.tx + r.d * m.ty);
    return r;
}

/** Interleaved 8-bit pixels, row-major; channels 1, 3 or 4. */
struct Image
{
    int width = 0, height = 0, channels = 0;
    std::vector<uint8_t> data;

    Image() = default;
    Image(int w, int h, int c, uint8_t fill = 0)
    : width(w)
    , height(h)
    , channels(c)
    , data(size_t(w) * h * c, fill)
    {
    }
    uint8_t* at(int x, int y) { return data.data() + (size_t(y) * width + x) * channels; }
    const uint8_t* at(int x, int y) const { return data.data() + (size_t(y) * width + x) * channels; }
};

/** A float mask over a rectangle [x0, x0 + w) x [y0, y0 + h) of a photo. */
struct RegionMask
{
    int x0 = 0, y0 = 0, w = 0, h = 0;
    std::vector<float> v;   // 0..1

    float get(int x, int y) const
    {
        x -= x0;
        y -= y0;
        return (x < 0 || y < 0 || x >= w || y >= h) ? 0.0f : v[size_t(y) * w + x];
    }
};

// ---------------------------------------------------------------------------- alignment

/** SimSwap's ffhq_src as the original pipeline uses it (face_align.py), in 512 px space. */
inline constexpr Landmarks FFHQ_TEMPLATE_512 = { {
    { 192.98138f, 239.94708f },
    { 318.90277f, 240.19360f },
    { 256.63416f, 314.01935f },
    { 201.26117f, 371.41043f },
    { 313.08905f, 371.15118f },
} };

inline Landmarks ffhqTemplate(int size)
{
    Landmarks t = FFHQ_TEMPLATE_512;
    const float s = float(size) / 512.0f;
    for (auto& p : t)
        p = { p.x * s, p.y * s };
    return t;
}

/**
 * The similarity (rotation, uniform scale, translation) mapping src onto dst in least squares.
 * For points that are not mirrored this is exactly Umeyama's estimate with scaling.
 */
inline Affine estimateSimilarity(std::span<const Point> src, std::span<const Point> dst)
{
    if (src.size() != dst.size() || src.size() < 2)
        throw std::invalid_argument("faceswap: similarity needs two or more point pairs");
    const double n = double(src.size());
    double sx = 0, sy = 0, dx = 0, dy = 0;
    for (size_t i = 0; i < src.size(); ++i)
    {
        sx += src[i].x;
        sy += src[i].y;
        dx += dst[i].x;
        dy += dst[i].y;
    }
    sx /= n;
    sy /= n;
    dx /= n;
    dy /= n;
    double numCos = 0, numSin = 0, den = 0;
    for (size_t i = 0; i < src.size(); ++i)
    {
        const double x = src[i].x - sx, y = src[i].y - sy;
        const double u = dst[i].x - dx, v = dst[i].y - dy;
        numCos += x * u + y * v;
        numSin += x * v - y * u;
        den += x * x + y * y;
    }
    if (den < 1e-12)
        throw std::invalid_argument("faceswap: landmarks are degenerate");
    const double a = numCos / den;   // s cos(theta)
    const double c = numSin / den;   // s sin(theta)
    Affine m;
    m.a = a;
    m.b = -c;
    m.c = c;
    m.d = a;
    m.tx = dx - (a * sx - c * sy);
    m.ty = dy - (c * sx + a * sy);
    return m;
}

/**
 * SimSwap's 224 model aligns to the legacy insightface pose templates (src_map, 112 px; SimSwap
 * insightface_func/utils/face_align_ffhqandnewarc.py, mode 'None'): left profile, left, frontal,
 * right, right profile. The one the landmarks fit with the least summed distance is used.
 */
inline constexpr std::array<Landmarks, 5> SIMSWAP_TEMPLATES_112 = { {
    { { { 51.642f, 50.115f },
        { 57.617f, 49.990f },
        { 35.740f, 69.007f },
        { 51.157f, 89.050f },
        { 57.025f, 89.702f } } },
    { { { 45.031f, 50.118f },
        { 65.568f, 50.872f },
        { 39.677f, 68.111f },
        { 45.177f, 86.190f },
        { 64.246f, 86.758f } } },
    { { { 39.730f, 51.138f },
        { 72.270f, 51.138f },
        { 56.000f, 68.493f },
        { 42.463f, 87.010f },
        { 69.537f, 87.010f } } },
    { { { 46.845f, 50.872f },
        { 67.382f, 50.118f },
        { 72.737f, 68.111f },
        { 48.167f, 86.758f },
        { 67.236f, 86.190f } } },
    { { { 54.796f, 49.990f },
        { 60.771f, 50.115f },
        { 76.673f, 69.007f },
        { 55.388f, 89.702f },
        { 61.257f, 89.050f } } },
} };

struct TemplateFit
{
    Affine m;
    int templateIndex = -1;
    double error = 0;   // summed landmark distance in crop pixels
};

/** The map to a size x size crop aligned as SimSwap's 224 model expects (best of src_map). */
inline TemplateFit alignToSimswap(const Landmarks& kps, int size)
{
    TemplateFit best;
    best.error = std::numeric_limits<double>::infinity();
    const float s = float(size) / 112.0f;
    for (int t = 0; t < int(SIMSWAP_TEMPLATES_112.size()); ++t)
    {
        Landmarks dst = SIMSWAP_TEMPLATES_112[t];
        for (auto& p : dst)
            p = { p.x * s, p.y * s };
        const Affine m = estimateSimilarity(kps, dst);
        double err = 0;
        for (int i = 0; i < 5; ++i)
        {
            const Point q = m.apply(kps[i].x, kps[i].y);
            err += std::sqrt(double(q.x - dst[i].x) * (q.x - dst[i].x) + double(q.y - dst[i].y) * (q.y - dst[i].y));
        }
        if (err < best.error)
            best = { m, t, err };
    }
    return best;
}

/** The map from photo pixels to a size x size crop aligned to the FFHQ template. */
inline Affine alignToFfhq(const Landmarks& kps, int size)
{
    const Landmarks t = ffhqTemplate(size);
    return estimateSimilarity(kps, t);
}

/** Rough per-face geometry for filters and hints (no model involved). */
struct FaceGeometry
{
    float eyeDistance = 0;   // px in the photo
    float rollDegrees = 0;   // + clockwise in image coordinates (y down)
    float yawRatio = 0;      // (nose to left eye - nose to right eye) / eye distance; ~0 frontal
    float area = 0;          // eye distance squared, a size key for ordering
};

inline FaceGeometry faceGeometry(const Landmarks& k)
{
    FaceGeometry g;
    const float ex = k[1].x - k[0].x, ey = k[1].y - k[0].y;
    g.eyeDistance = std::sqrt(ex * ex + ey * ey);
    g.rollDegrees = float(std::atan2(ey, ex) * 180.0 / 3.14159265358979323846);
    auto dist = [](Point p, Point q) { return std::sqrt((p.x - q.x) * (p.x - q.x) + (p.y - q.y) * (p.y - q.y)); };
    if (g.eyeDistance > 0)
        g.yawRatio = (dist(k[2], k[0]) - dist(k[2], k[1])) / g.eyeDistance;
    g.area = g.eyeDistance * g.eyeDistance;
    return g;
}

// ---------------------------------------------------------------------------- warping

enum class Border { Constant, Replicate };

namespace detail {

inline float tap(const Image& src, int x, int y, int ch, Border border, float value)
{
    if (x < 0 || y < 0 || x >= src.width || y >= src.height)
    {
        if (border == Border::Constant)
            return value;
        x = std::clamp(x, 0, src.width - 1);
        y = std::clamp(y, 0, src.height - 1);
    }
    return src.at(x, y)[ch];
}

/** Bilinear sample at (x, y); writes channels values into out. */
inline void sampleBilinear(const Image& src, double x, double y, Border border, float value, float* out)
{
    const double fx = std::floor(x), fy = std::floor(y);
    const int x0 = int(fx), y0 = int(fy);
    const float wx = float(x - fx), wy = float(y - fy);
    for (int ch = 0; ch < src.channels; ++ch)
    {
        const float p00 = tap(src, x0, y0, ch, border, value), p10 = tap(src, x0 + 1, y0, ch, border, value);
        const float p01 = tap(src, x0, y0 + 1, ch, border, value), p11 = tap(src, x0 + 1, y0 + 1, ch, border, value);
        out[ch] = (p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy;
    }
}

inline uint8_t toByte(float v)
{
    return uint8_t(std::clamp(std::lround(v), 0L, 255L));
}

}   // namespace detail

/** dst(p) = src(M^-1 p) for a width x height output: what a crop is cut with (M: photo -> crop). */
inline Image warpAffine(
    const Image& src, const Affine& m, int width, int height, Border border = Border::Replicate, uint8_t value = 0)
{
    const Affine inv = invert(m);
    Image dst(width, height, src.channels);
    float px[4];
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
        {
            const Point q = inv.apply(x, y);
            detail::sampleBilinear(src, q.x, q.y, border, value, px);
            uint8_t* o = dst.at(x, y);
            for (int ch = 0; ch < src.channels; ++ch)
                o[ch] = detail::toByte(px[ch]);
        }
    return dst;
}

/** The photo-pixel rectangle the crop's square lands on (clipped to the photo), with a margin. */
inline std::array<int, 4> cropFootprint(const Affine& m, int cropSize, int photoW, int photoH, int margin)
{
    const Affine inv = invert(m);
    const double s = cropSize - 1;
    const Point c[4] = { inv.apply(0, 0), inv.apply(s, 0), inv.apply(s, s), inv.apply(0, s) };
    float minx = c[0].x, maxx = c[0].x, miny = c[0].y, maxy = c[0].y;
    for (const auto& p : c)
    {
        minx = std::min(minx, p.x);
        maxx = std::max(maxx, p.x);
        miny = std::min(miny, p.y);
        maxy = std::max(maxy, p.y);
    }
    const int x0 = std::max(0, int(std::floor(minx)) - 1 - margin);
    const int y0 = std::max(0, int(std::floor(miny)) - 1 - margin);
    const int x1 = std::min(photoW, int(std::ceil(maxx)) + 2 + margin);
    const int y1 = std::min(photoH, int(std::ceil(maxy)) + 2 + margin);
    return { x0, y0, std::max(0, x1 - x0), std::max(0, y1 - y0) };
}

// ---------------------------------------------------------------------------- masks

struct MaskOptions
{
    bool fixedKernels = false;   // true: erodeSize / blurSize as given (SimSwap: 40 / 41)
    int erodeSize = 40;
    int blurSize = 41;      // odd
    float feather = 1.0f;   // scales the derived kernels (0.7 narrow, 1.0, 1.4 wide)
};

namespace detail {

/** Square min filter (erosion), kernel k, anchor k/2; outside the photo counts as 1 (never erodes). */
inline std::vector<float> erode(
    const std::vector<float>& in, int w, int h, int k, int x0, int y0, int photoW, int photoH)
{
    if (k <= 1)
        return in;
    const int a = k / 2;
    std::vector<float> tmp(in.size()), out(in.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
        {
            float m = 1.0f;
            for (int t = -a; t < k - a; ++t)
            {
                const int xx = x + t, gx = x0 + xx;
                float v;
                if (gx < 0 || gx >= photoW)
                    v = 1.0f;
                else if (xx < 0 || xx >= w)
                    v = 0.0f;
                else
                    v = in[size_t(y) * w + xx];
                m = std::min(m, v);
            }
            tmp[size_t(y) * w + x] = m;
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
        {
            float m = 1.0f;
            for (int t = -a; t < k - a; ++t)
            {
                const int yy = y + t, gy = y0 + yy;
                float v;
                if (gy < 0 || gy >= photoH)
                    v = 1.0f;
                else if (yy < 0 || yy >= h)
                    v = 0.0f;
                else
                    v = tmp[size_t(yy) * w + x];
                m = std::min(m, v);
            }
            out[size_t(y) * w + x] = m;
        }
    return out;
}

inline int reflect101(int i, int n)
{
    if (n == 1)
        return 0;
    while (i < 0 || i >= n)
        i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

inline std::vector<float> gaussianKernel(int k)
{
    const double sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8;
    std::vector<float> g(k);
    double sum = 0;
    for (int i = 0; i < k; ++i)
    {
        const double x = i - (k - 1) * 0.5;
        g[i] = float(std::exp(-x * x / (2 * sigma * sigma)));
        sum += g[i];
    }
    for (auto& v : g)
        v = float(v / sum);
    return g;
}

/** Separable Gaussian blur over a region of a photo-sized mask that is 0 outside the region. */
inline std::vector<float> blur(
    const std::vector<float>& in, int w, int h, int k, int x0, int y0, int photoW, int photoH)
{
    if (k <= 1)
        return in;
    const auto g = gaussianKernel(k);
    const int r = k / 2;
    auto fetch = [&](const std::vector<float>& buf, int gx, int gy) {
        gx = reflect101(gx, photoW);
        gy = reflect101(gy, photoH);
        const int x = gx - x0, y = gy - y0;
        return (x < 0 || y < 0 || x >= w || y >= h) ? 0.0f : buf[size_t(y) * w + x];
    };
    std::vector<float> tmp(in.size()), out(in.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
        {
            double s = 0;
            for (int t = -r; t <= r; ++t)
                s += g[t + r] * fetch(in, x0 + x + t, y0 + y);
            tmp[size_t(y) * w + x] = float(s);
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
        {
            double s = 0;
            for (int t = -r; t <= r; ++t)
                s += g[t + r] * fetch(tmp, x0 + x, y0 + y + t);
            out[size_t(y) * w + x] = float(s);
        }
    return out;
}

}   // namespace detail

/**
 * The face proper on the aligned crop: an ellipse in crop-normalised coordinates around the FFHQ
 * template's landmarks (eyes at y 0.47, mouth at 0.725), forehead to chin, feathered inwards.
 */
struct FaceEllipse
{
    float cx = 0.5f, cy = 0.58f, rx = 0.26f, ry = 0.33f;
    float feather = 0.15f;   // fraction of the radius over which the core falls from 1 to 0
};

/** The face's blend mask in photo pixels, and its core (the face ellipse mapped back by M). */
struct FaceMask
{
    RegionMask soft;   // the blend weight
    RegionMask core;   // ~1 on the face itself, 0 off it
    int erodeSize = 0, blurSize = 0;
};

inline RegionMask buildFaceCore(const Affine& m, int cropSize, int photoW, int photoH, const FaceEllipse& e = {})
{
    auto rect = cropFootprint(m, cropSize, photoW, photoH, 0);
    RegionMask r{ rect[0], rect[1], rect[2], rect[3], std::vector<float>(size_t(rect[2]) * rect[3], 0.0f) };
    for (int y = 0; y < r.h; ++y)
        for (int x = 0; x < r.w; ++x)
        {
            const Point q = m.apply(r.x0 + x, r.y0 + y);
            const float u = (q.x / cropSize - e.cx) / e.rx, v = (q.y / cropSize - e.cy) / e.ry;
            const float d = std::sqrt(u * u + v * v);
            float t = (1.0f - d) / std::max(e.feather, 1e-6f);   // 0 at the rim, 1 at feather inside
            t = std::clamp(t, 0.0f, 1.0f);
            r.v[size_t(y) * r.w + x] = t * t * (3.0f - 2.0f * t);
        }
    return r;
}

inline FaceMask buildFaceMask(const Affine& m, int cropSize, int photoW, int photoH, const MaskOptions& opt = {})
{
    // The white square warped back: dst(p) = white(M p), bilinear, border 0, then > 20/255 -> 1.
    auto rect = cropFootprint(m, cropSize, photoW, photoH, 0);
    const int x0 = rect[0], y0 = rect[1], w = rect[2], h = rect[3];
    std::vector<float> hard(size_t(w) * h, 0.0f);
    int minx = std::numeric_limits<int>::max(), maxx = -1, miny = std::numeric_limits<int>::max(), maxy = -1;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
        {
            const Point q = m.apply(x0 + x, y0 + y);
            const double fx = std::floor(q.x), fy = std::floor(q.y);
            const int ix = int(fx), iy = int(fy);
            const float wx = float(q.x - fx), wy = float(q.y - fy);
            auto in = [&](int u, int v) { return (u >= 0 && v >= 0 && u < cropSize && v < cropSize) ? 1.0f : 0.0f; };
            const float val =
                (in(ix, iy) * (1 - wx) + in(ix + 1, iy) * wx) * (1 - wy) +
                (in(ix, iy + 1) * (1 - wx) + in(ix + 1, iy + 1) * wx) * wy;
            if (val * 255.0f > 20.0f)
            {
                hard[size_t(y) * w + x] = 1.0f;
                minx = std::min(minx, x);
                maxx = std::max(maxx, x);
                miny = std::min(miny, y);
                maxy = std::max(maxy, y);
            }
        }
    FaceMask fm;
    if (maxx < 0)
    {
        fm.soft = fm.core = RegionMask{ x0, y0, 0, 0, {} };
        return fm;
    }
    int ek = opt.erodeSize, bk = opt.blurSize;
    if (!opt.fixedKernels)
    {
        const double size = std::sqrt(double(maxx - minx) * double(maxy - miny));
        ek = std::max(int(size / 10 * opt.feather), 10);
        const int bh = std::max(int(size / 20 * opt.feather), 5);
        bk = 2 * bh + 1;
    }
    if (bk % 2 == 0)
        ++bk;
    // Grow the region by the blur radius, so the blur's tail is kept.
    const int r = bk / 2;
    const int gx0 = std::max(0, x0 - r), gy0 = std::max(0, y0 - r);
    const int gx1 = std::min(photoW, x0 + w + r), gy1 = std::min(photoH, y0 + h + r);
    const int gw = gx1 - gx0, gh = gy1 - gy0;
    std::vector<float> grown(size_t(gw) * gh, 0.0f);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            grown[size_t(y + y0 - gy0) * gw + (x + x0 - gx0)] = hard[size_t(y) * w + x];
    auto eroded = detail::erode(grown, gw, gh, ek, gx0, gy0, photoW, photoH);
    auto soft = detail::blur(eroded, gw, gh, bk, gx0, gy0, photoW, photoH);
    fm.soft = RegionMask{ gx0, gy0, gw, gh, std::move(soft) };
    fm.core = buildFaceCore(m, cropSize, photoW, photoH);
    fm.erodeSize = ek;
    fm.blurSize = bk;
    return fm;
}

// ---------------------------------------------------------------------------- colour

namespace detail {

inline float srgbToLinear(float c)
{
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}
inline float linearToSrgb(float c)
{
    c = std::clamp(c, 0.0f, 1.0f);
    return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}
inline float labF(float t)
{
    return t > 0.008856f ? std::cbrt(t) : 7.787f * t + 16.0f / 116.0f;
}
inline float labFi(float t)
{
    return t > 0.206893f ? t * t * t : (t - 16.0f / 116.0f) / 7.787f;
}

inline std::array<float, 3> rgbToLab(const uint8_t* p)
{
    const float r = srgbToLinear(p[0] / 255.0f), g = srgbToLinear(p[1] / 255.0f), b = srgbToLinear(p[2] / 255.0f);
    const float X = (0.412453f * r + 0.357580f * g + 0.180423f * b) / 0.950456f;
    const float Y = 0.212671f * r + 0.715160f * g + 0.072169f * b;
    const float Z = (0.019334f * r + 0.119193f * g + 0.950227f * b) / 1.088754f;
    const float fx = labF(X), fy = labF(Y), fz = labF(Z);
    return { 116.0f * fy - 16.0f, 500.0f * (fx - fy), 200.0f * (fy - fz) };
}

inline void labToRgb(const std::array<float, 3>& lab, uint8_t* p)
{
    const float fy = (lab[0] + 16.0f) / 116.0f, fx = fy + lab[1] / 500.0f, fz = fy - lab[2] / 200.0f;
    const float X = labFi(fx) * 0.950456f, Y = labFi(fy), Z = labFi(fz) * 1.088754f;
    const float r = 3.240479f * X - 1.537150f * Y - 0.498535f * Z;
    const float g = -0.969256f * X + 1.875992f * Y + 0.041556f * Z;
    const float b = 0.055648f * X - 0.204043f * Y + 1.057311f * Z;
    p[0] = toByte(linearToSrgb(r) * 255.0f);
    p[1] = toByte(linearToSrgb(g) * 255.0f);
    p[2] = toByte(linearToSrgb(b) * 255.0f);
}

}   // namespace detail

/**
 * Reinhard colour transfer: the swapped crop's Lab mean / deviation moved to the target crop's,
 * both measured over the central region (the middle `inner` fraction of the crop). RGB crops.
 */
inline Image transferColour(const Image& swapped, const Image& target, float inner = 0.6f)
{
    if (swapped.width != target.width || swapped.height != target.height || swapped.channels < 3 || target.channels < 3)
        throw std::invalid_argument("faceswap: colour transfer needs two RGB crops of one size");
    const int w = swapped.width, h = swapped.height;
    const int mx = int(w * (1 - inner) / 2), my = int(h * (1 - inner) / 2);
    auto stats = [&](const Image& im) {
        double s[3] = { 0, 0, 0 }, q[3] = { 0, 0, 0 };
        int n = 0;
        for (int y = my; y < h - my; ++y)
            for (int x = mx; x < w - mx; ++x)
            {
                const auto l = detail::rgbToLab(im.at(x, y));
                for (int i = 0; i < 3; ++i)
                {
                    s[i] += l[i];
                    q[i] += double(l[i]) * l[i];
                }
                ++n;
            }
        std::array<double, 6> r{};
        for (int i = 0; i < 3; ++i)
        {
            r[i] = s[i] / n;
            r[3 + i] = std::sqrt(std::max(0.0, q[i] / n - r[i] * r[i]));
        }
        return r;
    };
    const auto a = stats(swapped), t = stats(target);
    Image out = swapped;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
        {
            auto l = detail::rgbToLab(swapped.at(x, y));
            for (int i = 0; i < 3; ++i)
            {
                const double k = a[3 + i] > 1e-6 ? t[3 + i] / a[3 + i] : 1.0;
                l[i] = float((l[i] - a[i]) * k + t[i]);
            }
            detail::labToRgb(l, out.at(x, y));
        }
    return out;
}

// ---------------------------------------------------------------------------- paste

/** out = m * crop(M p) + (1 - m) * out over the mask's region; photo and crop share channel order. */
inline void pasteFace(Image& photo, const Image& crop, const Affine& m, const RegionMask& mask)
{
    if (crop.channels < 3 || photo.channels < 3)
        throw std::invalid_argument("faceswap: paste needs RGB(A) images");
    float px[4];
    for (int y = 0; y < mask.h; ++y)
        for (int x = 0; x < mask.w; ++x)
        {
            const float wgt = mask.v[size_t(y) * mask.w + x];
            if (wgt <= 0.0f)
                continue;
            const int gx = mask.x0 + x, gy = mask.y0 + y;
            const Point q = m.apply(gx, gy);
            detail::sampleBilinear(crop, q.x, q.y, Border::Constant, 0.0f, px);
            uint8_t* o = photo.at(gx, gy);
            for (int ch = 0; ch < 3; ++ch)
                o[ch] = detail::toByte(wgt * px[ch] + (1.0f - wgt) * o[ch]);
        }
}

/** One face of a several-face swap: its alignment and its swapped crop. */
struct SwappedFace
{
    Affine m;         // photo -> crop
    Image crop;       // the generator's output, cropSize x cropSize
    float area = 0;   // ordering key (FaceGeometry::area)
};

struct CompositeReport
{
    std::vector<int> order;                         // indices into faces, as pasted
    std::vector<std::pair<int, int>> overlapping;   // pairs whose cores overlap too much to separate
};

/**
 * Pastes several swapped faces into the photo: smallest first; each face's mask is multiplied by
 * (1 - core) of every face pasted before it, unless the two cores overlap by more than
 * maxCoreOverlap of the smaller core (then the later, larger face simply wins; the pair is reported).
 */
inline CompositeReport compositeFaces(
    Image& photo, std::span<const SwappedFace> faces, int cropSize, const MaskOptions& opt = {},
    float maxCoreOverlap = 0.1f)
{
    CompositeReport rep;
    rep.order.resize(faces.size());
    std::iota(rep.order.begin(), rep.order.end(), 0);
    std::stable_sort(rep.order.begin(), rep.order.end(), [&](int i, int j) { return faces[i].area < faces[j].area; });
    std::vector<FaceMask> masks;
    masks.reserve(faces.size());
    for (const auto& f : faces)
        masks.push_back(buildFaceMask(f.m, cropSize, photo.width, photo.height, opt));

    auto coreSum = [](const RegionMask& r) { return std::accumulate(r.v.begin(), r.v.end(), 0.0); };
    for (size_t k = 0; k < rep.order.size(); ++k)
    {
        const int i = rep.order[k];
        RegionMask soft = masks[i].soft;
        for (size_t e = 0; e < k; ++e)
        {
            const int j = rep.order[e];
            const RegionMask& cj = masks[j].core;
            const RegionMask& ci = masks[i].core;
            double inter = 0;
            for (int y = 0; y < ci.h; ++y)
                for (int x = 0; x < ci.w; ++x)
                    if (ci.v[size_t(y) * ci.w + x] > 0.5f && cj.get(ci.x0 + x, ci.y0 + y) > 0.5f)
                        inter += 1;
            const double smaller = std::min(coreSum(ci), coreSum(cj));
            if (smaller > 0 && inter / smaller > maxCoreOverlap)
            {
                rep.overlapping.emplace_back(j, i);
                continue;
            }
            for (int y = 0; y < soft.h; ++y)
                for (int x = 0; x < soft.w; ++x)
                    soft.v[size_t(y) * soft.w + x] *= 1.0f - cj.get(soft.x0 + x, soft.y0 + y);
        }
        pasteFace(photo, faces[i].crop, faces[i].m, soft);
    }
    return rep;
}

// netArc's input from an aligned crop, as SimSwap feeds it: [3, size, size] RGB in [0, 1]
// (CHW) -> ImageNet mean / std -> F.interpolate to 112 (nearest: source index
// floor(o * size / 112)) -> [3, 112, 112]. Batches of crops are laid out one after another.
inline std::vector<float> arcInput(const std::vector<float>& crops, uint32_t size)
{
    constexpr uint32_t out = 112;
    constexpr float mean[3] = { 0.485f, 0.456f, 0.406f };
    constexpr float stdev[3] = { 0.229f, 0.224f, 0.225f };
    const size_t plane = size_t(size) * size;
    const size_t count = crops.size() / (3 * plane);
    std::vector<float> x(count * 3 * out * out);
    for (size_t n = 0; n < count; ++n)
        for (uint32_t c = 0; c < 3; ++c)
            for (uint32_t y = 0; y < out; ++y)
                for (uint32_t xo = 0; xo < out; ++xo)
                {
                    const uint32_t sy = uint32_t(uint64_t(y) * size / out), sx = uint32_t(uint64_t(xo) * size / out);
                    const float v = crops[(n * 3 + c) * plane + size_t(sy) * size + sx];
                    x[((n * 3 + c) * out + y) * out + xo] = (v - mean[c]) / stdev[c];
                }
    return x;
}

// The identity: v / ||v|| (F.normalize).
inline std::vector<float> l2Normalize(std::vector<float> v)
{
    double s = 0;
    for (float a : v)
        s += double(a) * a;
    const float inv = float(1.0 / std::max(std::sqrt(s), 1e-12));
    for (float& a : v)
        a *= inv;
    return v;
}

// ---------------------------------------------------------------------------- detection
// insightface SCRFD's host side, as faceswap-reference.py runs it (scrfd_detect, upright,
// detect_robust). Images are RGB here (the reference reads BGR and flips to RGB for the
// blob, so the blob is the same).

struct Detection
{
    std::array<float, 4> box{};   // x1, y1, x2, y2
    Landmarks kps{};
    float score = 0.0f;
    int turn = 0;   // degrees clockwise the photo was turned to find it
};

/** The photo turned `turns` times 90 degrees clockwise (np.rot90(img, -turns)). */
inline Image rotate90(const Image& src, int turns)
{
    turns = ((turns % 4) + 4) % 4;
    if (turns == 0)
        return src;
    const bool swap = turns % 2 == 1;
    Image dst(swap ? src.height : src.width, swap ? src.width : src.height, src.channels);
    for (int y = 0; y < src.height; ++y)
        for (int x = 0; x < src.width; ++x)
        {
            int dx = x, dy = y;
            if (turns == 1)
                dx = src.height - 1 - y, dy = x;
            else if (turns == 2)
                dx = src.width - 1 - x, dy = src.height - 1 - y;
            else
                dx = y, dy = src.width - 1 - x;
            std::copy_n(src.at(x, y), src.channels, dst.at(dx, dy));
        }
    return dst;
}

/** cv2.copyMakeBorder(img, h/2, h/2, w/2, w/2, BORDER_CONSTANT, 0): the photo centred on a
 *  black canvas about twice its size. */
inline Image padCentre(const Image& src)
{
    const int px = src.width / 2, py = src.height / 2;
    Image dst(src.width + 2 * px, src.height + 2 * py, src.channels, 0);
    for (int y = 0; y < src.height; ++y)
        std::copy_n(src.at(0, y), size_t(src.width) * src.channels, dst.at(px, py + y));
    return dst;
}

/** Bilinear resize with half-pixel centres and the edge repeated (cv2.resize INTER_LINEAR's
 *  geometry), rounded to bytes. cv2 computes it in 11-bit fixed point and takes an area
 *  path for an exact 2x shrink, so a pixel may differ from it by a level or two. */
inline Image resizeBilinear(const Image& src, int width, int height)
{
    Image dst(width, height, src.channels);
    const double sx = double(src.width) / width, sy = double(src.height) / height;
    std::vector<int> x0(width), x1(width);
    std::vector<float> ax(width);
    for (int x = 0; x < width; ++x)
    {
        double f = (x + 0.5) * sx - 0.5;
        f = std::max(f, 0.0);
        int i = int(f);
        if (i >= src.width - 1)
            i = src.width - 1, f = i;
        x0[x] = i, x1[x] = std::min(i + 1, src.width - 1), ax[x] = float(f - i);
    }
    for (int y = 0; y < height; ++y)
    {
        double f = std::max((y + 0.5) * sy - 0.5, 0.0);
        int j = int(f);
        if (j >= src.height - 1)
            j = src.height - 1, f = j;
        const int j1 = std::min(j + 1, src.height - 1);
        const float ay = float(f - j);
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < src.channels; ++c)
            {
                const float top = src.at(x0[x], j)[c] + ax[x] * (src.at(x1[x], j)[c] - src.at(x0[x], j)[c]);
                const float bot = src.at(x0[x], j1)[c] + ax[x] * (src.at(x1[x], j1)[c] - src.at(x0[x], j1)[c]);
                dst.at(x, y)[c] = detail::toByte(top + ay * (bot - top));
            }
    }
    return dst;
}

/** SCRFD's input: the photo resized aspect-kept into the top-left corner of a size x size
 *  canvas, RGB, (x - 127.5) / 128, [3, size, size]. scale = resized height / photo height. */
struct ScrfdBlob
{
    std::vector<float> data;
    float scale = 1.0f;
    int width = 0, height = 0;   // the resized photo inside the canvas
};

inline ScrfdBlob scrfdBlob(const Image& rgb, int size = 640)
{
    ScrfdBlob b;
    if (double(rgb.height) / rgb.width > 1.0)
        b.height = size, b.width = int(double(size) * rgb.width / rgb.height);
    else
        b.width = size, b.height = int(double(size) * rgb.height / rgb.width);
    b.scale = float(double(b.height) / rgb.height);
    const Image r = resizeBilinear(rgb, b.width, b.height);
    const size_t plane = size_t(size) * size;
    b.data.assign(3 * plane, (0.0f - 127.5f) / 128.0f);
    for (int y = 0; y < b.height; ++y)
        for (int x = 0; x < b.width; ++x)
            for (int c = 0; c < 3; ++c)
                b.data[c * plane + size_t(y) * size + x] = (float(r.at(x, y)[c]) - 127.5f) / 128.0f;
    return b;
}

/** The head's maps of one blob: per stride 8 / 16 / 32, cls [2, H, W], reg [8, H, W] (times
 *  the scale), kps [20, H, W]. */
struct ScrfdMaps
{
    std::array<std::vector<float>, 3> cls, reg, kps;
};

/** Greedy NMS by score, the kept indices in score order. plusOne: insightface scrfd's areas
 *  (x2 - x1 + 1) (y2 - y1 + 1); otherwise plain areas (detect_robust's final NMS). */
inline std::vector<size_t> nmsOrder(const std::vector<Detection>& d, float threshold, bool plusOne)
{
    std::vector<size_t> order(d.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return d[a].score > d[b].score; });
    const float one = plusOne ? 1.0f : 0.0f;
    auto area = [&](size_t i) { return (d[i].box[2] - d[i].box[0] + one) * (d[i].box[3] - d[i].box[1] + one); };
    std::vector<size_t> keep;
    std::vector<bool> gone(d.size(), false);
    for (size_t oi = 0; oi < order.size(); ++oi)
    {
        const size_t i = order[oi];
        if (gone[i])
            continue;
        keep.push_back(i);
        for (size_t oj = oi + 1; oj < order.size(); ++oj)
        {
            const size_t j = order[oj];
            if (gone[j])
                continue;
            const float w =
                std::max(0.0f, std::min(d[i].box[2], d[j].box[2]) - std::max(d[i].box[0], d[j].box[0]) + one);
            const float h =
                std::max(0.0f, std::min(d[i].box[3], d[j].box[3]) - std::max(d[i].box[1], d[j].box[1]) + one);
            const float inter = w * h;
            if (inter / (area(i) + area(j) - inter) > threshold)
                gone[j] = true;
        }
    }
    return keep;
}

/** insightface SCRFD.detect's decoding: anchor centres (x, y) * stride, two per cell; a
 *  candidate per anchor scoring at least `threshold`; box = centre -+ distances * stride,
 *  landmarks = centre + offsets * stride; all over `scale` (photo pixels); NMS 0.4 (+1 areas). */
inline std::vector<Detection> scrfdDecode(
    const ScrfdMaps& m, int size, float scale, float threshold = 0.5f, float nms = 0.4f)
{
    std::vector<Detection> c;
    constexpr int strides[3] = { 8, 16, 32 };
    for (int l = 0; l < 3; ++l)
    {
        const int s = strides[l], fh = size / s, fw = size / s;
        const size_t plane = size_t(fh) * fw;
        for (int y = 0; y < fh; ++y)
            for (int x = 0; x < fw; ++x)
                for (int a = 0; a < 2; ++a)
                {
                    const size_t at = size_t(y) * fw + x;
                    const float score = m.cls[l][a * plane + at];
                    if (score < threshold)
                        continue;
                    const float cx = float(x * s), cy = float(y * s);
                    Detection d;
                    d.score = score;
                    d.box = {
                        (cx - m.reg[l][(4 * a + 0) * plane + at] * s) / scale,
                        (cy - m.reg[l][(4 * a + 1) * plane + at] * s) / scale,
                        (cx + m.reg[l][(4 * a + 2) * plane + at] * s) / scale,
                        (cy + m.reg[l][(4 * a + 3) * plane + at] * s) / scale
                    };
                    for (int k = 0; k < 5; ++k)
                        d.kps[k] = {
                            (cx + m.kps[l][(10 * a + 2 * k) * plane + at] * s) / scale,
                            (cy + m.kps[l][(10 * a + 2 * k + 1) * plane + at] * s) / scale
                        };
                    c.push_back(d);
                }
    }
    std::vector<Detection> out;
    for (size_t i : nmsOrder(c, nms, true))
        out.push_back(c[i]);
    return out;
}

/** Landmarks laid out as an upright face in the frame they were found in (faceswap-reference.py's
 *  upright()): eyes above the nose above the mouth, left features on the left, eye distance
 *  25-65 % of the box width. */
inline bool upright(const Detection& d)
{
    const auto& k = d.kps;
    const float eyeY = (k[0].y + k[1].y) / 2, mouthY = (k[3].y + k[4].y) / 2;
    const float eye = std::hypot(k[1].x - k[0].x, k[1].y - k[0].y);
    const float ratio = eye / std::max(d.box[2] - d.box[0], 1e-6f);
    return eyeY < k[2].y && k[2].y < mouthY && k[0].x < k[1].x && k[3].x < k[4].x && ratio > 0.25f && ratio < 0.65f;
}

/** faceswap-reference.py's detect_robust: SCRFD on the photo turned 0 / 90 / 180 / 270
 *  degrees clockwise, each turn retried on padCentre() when it finds nothing; only upright
 *  detections kept, mapped back to the photo (landmarks and the box's corners), then one NMS
 *  0.4 by score. run(blob) returns the network's maps for a blob. */
template <class Run>
std::vector<Detection> detectRobust(const Image& rgb, Run&& run, int size = 640)
{
    std::vector<Detection> all;
    for (int t = 0; t < 4; ++t)
    {
        const Image r = rotate90(rgb, t);
        ScrfdBlob blob = scrfdBlob(r, size);
        std::vector<Detection> d = scrfdDecode(run(blob.data), size, blob.scale);
        if (d.empty())
        {
            const Image p = padCentre(r);
            blob = scrfdBlob(p, size);
            d = scrfdDecode(run(blob.data), size, blob.scale);
            const float ox = float(r.width / 2), oy = float(r.height / 2);
            for (auto& e : d)
            {
                for (auto& q : e.kps)
                    q.x -= ox, q.y -= oy;
                e.box = { e.box[0] - ox, e.box[1] - oy, e.box[2] - ox, e.box[3] - oy };
            }
        }
        for (auto& e : d)
        {
            if (!upright(e))
                continue;
            // back through the turns: one clockwise turn of an H-high image maps (x, y) to
            // (H - 1 - y, x); undo them last first, each with the height before it.
            std::array<Point, 9> pts;
            for (int k = 0; k < 5; ++k)
                pts[k] = e.kps[k];
            pts[5] = { e.box[0], e.box[1] }, pts[6] = { e.box[2], e.box[1] };
            pts[7] = { e.box[2], e.box[3] }, pts[8] = { e.box[0], e.box[3] };
            for (int i = t - 1; i >= 0; --i)
            {
                const float hgt = float(i % 2 == 0 ? rgb.height : rgb.width);
                for (auto& q : pts)
                    q = { q.y, hgt - 1 - q.x };
            }
            Detection o = e;
            o.turn = 90 * t;
            for (int k = 0; k < 5; ++k)
                o.kps[k] = pts[k];
            o.box = { pts[5].x, pts[5].y, pts[5].x, pts[5].y };
            for (int k = 6; k < 9; ++k)
                o.box = {
                    std::min(o.box[0], pts[k].x),
                    std::min(o.box[1], pts[k].y),
                    std::max(o.box[2], pts[k].x),
                    std::max(o.box[3], pts[k].y)
                };
            all.push_back(o);
        }
    }
    std::vector<Detection> out;
    for (size_t i : nmsOrder(all, 0.4f, false))
        out.push_back(all[i]);
    return out;
}

}   // namespace model::experimental::faceswap

#endif   // EXPERIMENTAL_FACESWAP_PROCESSING_H
