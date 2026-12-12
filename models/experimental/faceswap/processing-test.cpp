/*=============================================================================
  Written by   (contributor)
  Test         Face swap's host processing (processing.h), no GPU, no weights:
                 similarity  random rotations / scales / shifts of the FFHQ
                             template are recovered (2e-5: float landmarks);
                             invert(M) M = I
                 rotation    a photo turned 0..180 degrees gives the same aligned
                             crop (PSNR >= 35 dB against 0 degrees) and M's angle
                             follows the turn (0.5 degrees)
                 round trip  crop -> paste of the unchanged crop on a smooth photo
                             (a downscaled crop cannot keep detail finer than
                             its pixels): inside the mask PSNR >= 40 dB,
                             outside it the photo bit-identical; M off by 1.5 px
                             must lose >= 6 dB (the check sees misalignment)
                 faces       three faces, one of them small beside a large one,
                             each "swapped" to its own flat colour: every face's
                             eyes and nose show its own colour, every pixel off
                             all masks is untouched, the small face is not painted
                             back by its large neighbour's crop (and the same
                             composite without the core cut does paint it back:
                             the check can fail), the order the faces come in
                             does not change the result
                 colour      Lab transfer of a crop onto itself changes it by at most
                             2 levels; onto a darker, bluer crop it moves the central
                             mean to that crop's (Lab L within 1.5, a/b within 2)
               Usage: test-faceswap-processing [--dump <dir>]
                 --dump writes a photo, a crop, M and the face mask for
                 processing-check.py, which compares them with the reference
                 Python stack (warpAffine / erode / GaussianBlur, Umeyama).
  Exit         0 when every check passes, 1 otherwise.
=============================================================================*/

#include "processing.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

using namespace model::experimental::faceswap;

namespace {

int failures = 0;

void check(bool ok, const std::string& what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok)
        ++failures;
}

/** A smooth, structured RGB test photo: gradients, rings and a checker, so warps show errors. */
Image testPhoto(int w, int h, uint32_t seed = 1)
{
    Image im(w, h, 3);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(0, 1);
    const float f1 = 0.02f + 0.02f * U(rng), f2 = 0.015f + 0.02f * U(rng);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
        {
            const float r = std::sqrt(float((x - w / 2) * (x - w / 2) + (y - h / 2) * (y - h / 2)));
            uint8_t* p = im.at(x, y);
            p[0] = uint8_t(127 + 100 * std::sin(r * f1));
            p[1] = uint8_t(127 + 100 * std::cos(x * f2) * std::sin(y * f1));
            p[2] = uint8_t(((x / 24 + y / 24) % 2) ? 200 : 60);
        }
    return im;
}

double psnr(const Image& a, const Image& b, const RegionMask* only = nullptr, float minWeight = 0.99f)
{
    double se = 0;
    size_t n = 0;
    for (int y = 0; y < a.height; ++y)
        for (int x = 0; x < a.width; ++x)
        {
            if (only && only->get(x, y) < minWeight)
                continue;
            for (int c = 0; c < 3; ++c)
            {
                const double d = double(a.at(x, y)[c]) - b.at(x, y)[c];
                se += d * d;
            }
            n += 3;
        }
    if (n == 0)
        return 0;
    const double mse = se / n;
    return mse <= 1e-12 ? 99.0 : 10 * std::log10(255.0 * 255.0 / mse);
}

/** Low frequencies only (wavelengths >= ~80 px): what survives a crop's resampling. */
Image smoothPhoto(int w, int h)
{
    Image im(w, h, 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
        {
            uint8_t* p = im.at(x, y);
            p[0] = uint8_t(127 + 90 * std::sin(x * 0.07f + 0.5f) * std::cos(y * 0.05f));
            p[1] = uint8_t(127 + 90 * std::sin((x + y) * 0.045f));
            p[2] = uint8_t(127 + 90 * std::cos(x * 0.03f - y * 0.06f));
        }
    return im;
}

/** Landmarks of a frontal face whose eyes are `eye` px apart, centred at (cx, cy), turned by deg. */
Landmarks faceAt(float cx, float cy, float eye, float deg)
{
    const Landmarks t = FFHQ_TEMPLATE_512;   // centre the template on its own landmark mean
    float mx = 0, my = 0;
    for (auto p : t)
    {
        mx += p.x / 5;
        my += p.y / 5;
    }
    const float s = eye / (t[1].x - t[0].x);
    const float c = std::cos(deg * 3.14159265f / 180), sn = std::sin(deg * 3.14159265f / 180);
    Landmarks k;
    for (int i = 0; i < 5; ++i)
    {
        const float x = (t[i].x - mx) * s, y = (t[i].y - my) * s;
        k[i] = { cx + c * x - sn * y, cy + sn * x + c * y };
    }
    return k;
}

void writePpm(const std::filesystem::path& p, const Image& im)
{
    std::ofstream f(p, std::ios::binary);
    f << "P6\n" << im.width << " " << im.height << "\n255\n";
    f.write(reinterpret_cast<const char*>(im.data.data()), std::streamsize(im.data.size()));
}

// ---------------------------------------------------------------------------- checks

void similarityChecks()
{
    std::puts("similarity");
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> A(-180, 180), S(0.2, 4), T(-500, 500);
    double worst = 0, worstInv = 0;
    for (int it = 0; it < 200; ++it)
    {
        const double th = A(rng) * 3.14159265358979323846 / 180, s = S(rng);
        Affine g{ s * std::cos(th), -s * std::sin(th), T(rng), s * std::sin(th), s * std::cos(th), T(rng) };
        Landmarks src = ffhqTemplate(224), dst;
        for (int i = 0; i < 5; ++i)
            dst[i] = g.apply(src[i].x, src[i].y);
        const Affine e = estimateSimilarity(src, dst);
        worst = std::max(
            { worst,
              std::abs(e.a - g.a),
              std::abs(e.b - g.b),
              std::abs(e.c - g.c),
              std::abs(e.d - g.d),
              std::abs(e.tx - g.tx) / 100,
              std::abs(e.ty - g.ty) / 100 });
        const Affine iv = invert(e);
        const Point p = iv.apply(e.apply(123.4, -56.7).x, e.apply(123.4, -56.7).y);
        worstInv = std::max({ worstInv, std::abs(p.x - 123.4), std::abs(p.y + 56.7) });
    }
    check(worst < 2e-5, "200 random similarities recovered (max error " + std::to_string(worst) + ")");
    check(worstInv < 1e-3, "invert(M) M = identity (max error " + std::to_string(worstInv) + " px)");
}

void templateChecks()
{
    std::puts("SimSwap pose templates");
    const Affine place{
        2.3 * std::cos(0.35), -2.3 * std::sin(0.35), 310, 2.3 * std::sin(0.35), 2.3 * std::cos(0.35), 140
    };
    int right = 0;
    for (int t = 0; t < 5; ++t)
    {
        Landmarks q;
        for (int i = 0; i < 5; ++i)
            q[i] = place.apply(SIMSWAP_TEMPLATES_112[t][i].x, SIMSWAP_TEMPLATES_112[t][i].y);
        right += alignToSimswap(q, 224).templateIndex == t;
    }
    check(right == 5, "each pose template, placed in a photo, picks itself (" + std::to_string(right) + "/5)");
}

void rotationChecks()
{
    std::puts("rotation");
    const int W = 900, H = 900;
    const Image base = testPhoto(W, H);
    const Landmarks k0 = faceAt(450, 450, 150, 0);
    const Affine m0 = alignToFfhq(k0, 224);
    const Image c0 = warpAffine(base, m0, 224, 224);
    for (float deg : { 15.0f, 30.0f, 45.0f, 90.0f, 135.0f, 180.0f })
    {
        // The photo turned by deg about its centre, and the landmarks with it.
        const double r = deg * 3.14159265358979323846 / 180;
        Affine turn{ std::cos(r), -std::sin(r), 0, std::sin(r), std::cos(r), 0 };
        turn.tx = 450 - (turn.a * 450 + turn.b * 450);
        turn.ty = 450 - (turn.c * 450 + turn.d * 450);
        const Image photo = warpAffine(base, turn, W, H, Border::Replicate);
        Landmarks k;
        for (int i = 0; i < 5; ++i)
            k[i] = turn.apply(k0[i].x, k0[i].y);
        const Affine m = alignToFfhq(k, 224);
        const Image c = warpAffine(photo, m, 224, 224);
        double dAngle = m.angleDegrees() - m0.angleDegrees() + deg;
        dAngle = std::remainder(dAngle, 360.0);
        const double p = psnr(c, c0);
        char buf[160];
        std::snprintf(buf, sizeof buf, "%5.1f deg: crop PSNR %.1f dB vs 0 deg, angle error %.3f deg", deg, p, dAngle);
        check(p >= 35 && std::abs(dAngle) < 0.5, buf);
    }
}

void roundTripChecks()
{
    std::puts("round trip (crop -> paste the unchanged crop)");
    const Image photo = smoothPhoto(1000, 750);
    for (auto [eye, deg] :
         { std::pair{ 180.0f, 0.0f },
           std::pair{ 180.0f, 25.0f },
           std::pair{ 150.0f, -40.0f },
           std::pair{ 45.0f, 60.0f } })
    {
        const Landmarks k = faceAt(520, 380, eye, deg);
        const Affine m = alignToFfhq(k, 224);
        const Image crop = warpAffine(photo, m, 224, 224);
        const FaceMask fm = buildFaceMask(m, 224, photo.width, photo.height);
        Image out = photo;
        pasteFace(out, crop, m, fm.soft);
        bool outsideSame = true;
        for (int y = 0; y < photo.height && outsideSame; ++y)
            for (int x = 0; x < photo.width; ++x)
                if (fm.soft.get(x, y) <= 0.0f && std::memcmp(out.at(x, y), photo.at(x, y), 3))
                {
                    outsideSame = false;
                    break;
                }
        const double p = psnr(out, photo, &fm.soft, 0.01f);
        // The same paste with M off by 1.5 crop pixels: a misaligned paste must show.
        Affine off = m;
        off.tx += 1.5;
        Image bad = photo;
        pasteFace(bad, crop, off, fm.soft);
        const double pb = psnr(bad, photo, &fm.soft, 0.01f);
        char buf[200];
        std::snprintf(
            buf,
            sizeof buf,
            "eye %3.0f px, %5.1f deg: inside PSNR %.1f dB (1.5 px off: %.1f dB; erode %d, blur %d), "
            "outside identical %s",
            eye,
            deg,
            p,
            pb,
            fm.erodeSize,
            fm.blurSize,
            outsideSame ? "yes" : "NO");
        check(p >= 40 && p - pb >= 6 && outsideSame, buf);
    }
}

struct Scene
{
    Image photo;
    std::vector<Landmarks> kps;
    std::vector<SwappedFace> faces;
};

/** Three faces: a large one, a small one right beside it (their crops overlap), one apart and turned. */
Scene threeFaces()
{
    Scene s;
    s.photo = testPhoto(1400, 900, 5);
    s.kps = { faceAt(520, 450, 160, 8), faceAt(800, 430, 60, -12), faceAt(1150, 520, 110, 35) };
    for (const auto& k : s.kps)
    {
        SwappedFace f;
        f.m = alignToFfhq(k, 224);
        f.crop = Image(224, 224, 3);   // each face "swapped" to its own flat colour
        const uint8_t col[3][3] = { { 250, 40, 40 }, { 40, 250, 40 }, { 40, 40, 250 } };
        for (int y = 0; y < 224; ++y)
            for (int x = 0; x < 224; ++x)
                std::memcpy(f.crop.at(x, y), col[s.faces.size()], 3);
        f.area = faceGeometry(k).area;
        s.faces.push_back(std::move(f));
    }
    return s;
}

/** The paste without the core cut: each face's own soft mask, smallest first. */
void compositeNaive(Image& photo, const std::vector<SwappedFace>& faces)
{
    std::vector<int> order(faces.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return faces[i].area < faces[j].area; });
    for (int i : order)
        pasteFace(photo, faces[i].crop, faces[i].m, buildFaceMask(faces[i].m, 224, photo.width, photo.height).soft);
}

/** Does the photo show face's flat swap colour at p (within a few levels)? */
bool swappedAt(const Image& out, const SwappedFace& face, Point p)
{
    const uint8_t* a = out.at(int(std::lround(p.x)), int(std::lround(p.y)));
    const uint8_t* b = face.crop.at(112, 112);
    int d = 0;
    for (int c = 0; c < 3; ++c)
        d += std::abs(int(a[c]) - int(b[c]));
    return d <= 6;
}

void facesChecks()
{
    std::puts("several faces, one identity");
    Scene s = threeFaces();
    Image out = s.photo;
    const CompositeReport rep = compositeFaces(out, s.faces, 224);

    for (size_t i = 0; i < s.kps.size(); ++i)
        for (int lm : { 0, 1, 2 })
            check(swappedAt(out, s.faces[i], s.kps[i][lm]),
                  "face " + std::to_string(i) + " landmark " + std::to_string(lm) + " shows its own swap");

    std::vector<FaceMask> masks;
    for (const auto& f : s.faces)
        masks.push_back(buildFaceMask(f.m, 224, out.width, out.height));
    size_t touched = 0;
    bool offSame = true;
    for (int y = 0; y < out.height; ++y)
        for (int x = 0; x < out.width; ++x)
        {
            bool on = false;
            for (const auto& m : masks)
                on |= m.soft.get(x, y) > 0.0f;
            const bool same = !std::memcmp(out.at(x, y), s.photo.at(x, y), 3);
            if (!on && !same)
                offSame = false;
            touched += !same;
        }
    check(offSame, "every pixel off all masks is untouched (" + std::to_string(touched) + " pixels changed)");
    check(rep.overlapping.empty(), "no face cores overlap in this scene");
    check(rep.order == std::vector<int>({ 1, 2, 0 }), "pasted smallest first (1, 2, 0)");

    // The large face's crop covers the small face: without the core cut it paints the small face back.
    Image naive = s.photo;
    compositeNaive(naive, s.faces);
    const bool naiveLoses = !swappedAt(naive, s.faces[1], s.kps[1][0]) || !swappedAt(naive, s.faces[1], s.kps[1][1]);
    check(naiveLoses, "sensitivity: without the core cut the small face's eyes are painted back");

    // Order invariance: the faces handed over in another order give the same picture.
    std::vector<SwappedFace> shuffled = { s.faces[2], s.faces[0], s.faces[1] };
    Image out2 = s.photo;
    compositeFaces(out2, shuffled, 224);
    check(out2.data == out.data, "the order the faces come in does not change the result");

    // Overlapping cores: two faces nearly on top of each other are reported, the larger one wins.
    Scene t;
    t.photo = testPhoto(800, 600, 9);
    t.kps = { faceAt(400, 300, 120, 0), faceAt(420, 310, 70, 0) };
    for (const auto& k : t.kps)
    {
        SwappedFace f;
        f.m = alignToFfhq(k, 224);
        f.crop = warpAffine(t.photo, f.m, 224, 224);
        for (auto& v : f.crop.data)
            v = uint8_t(t.faces.empty() ? 30 : 220);   // face 0 dark, face 1 light
        f.area = faceGeometry(k).area;
        t.faces.push_back(std::move(f));
    }
    Image o3 = t.photo;
    const auto r3 = compositeFaces(o3, t.faces, 224);
    check(r3.overlapping.size() == 1, "overlapping cores are reported");
    check(o3.at(400, 300)[0] < 60, "the larger (nearer) face wins where the cores overlap");
}

void colourChecks()
{
    std::puts("colour transfer");
    const Image a = warpAffine(smoothPhoto(600, 600), alignToFfhq(faceAt(300, 300, 100, 10), 224), 224, 224);
    const Image same = transferColour(a, a);
    int worst = 0;
    for (size_t i = 0; i < a.data.size(); ++i)
        worst = std::max(worst, std::abs(int(a.data[i]) - int(same.data[i])));
    check(worst <= 2, "onto itself: max change " + std::to_string(worst) + " levels");

    Image target = a;   // darker and bluer
    for (int y = 0; y < 224; ++y)
        for (int x = 0; x < 224; ++x)
        {
            uint8_t* p = target.at(x, y);
            p[0] = uint8_t(p[0] * 0.6f);
            p[1] = uint8_t(p[1] * 0.65f);
            p[2] = uint8_t(std::min(255.0f, p[2] * 0.8f + 30));
        }
    const Image moved = transferColour(a, target);
    auto meanLab = [](const Image& im) {
        std::array<double, 3> m{};
        int n = 0;
        for (int y = 45; y < 179; ++y)
            for (int x = 45; x < 179; ++x)
            {
                const auto l = detail::rgbToLab(im.at(x, y));
                for (int i = 0; i < 3; ++i)
                    m[i] += l[i];
                ++n;
            }
        for (auto& v : m)
            v /= n;
        return m;
    };
    const auto mt = meanLab(target), mm = meanLab(moved);
    char buf[200];
    std::snprintf(
        buf,
        sizeof buf,
        "onto a darker, bluer crop: Lab mean %.1f/%.1f/%.1f, target %.1f/%.1f/%.1f",
        mm[0],
        mm[1],
        mm[2],
        mt[0],
        mt[1],
        mt[2]);
    check(std::abs(mm[0] - mt[0]) < 1.5 && std::abs(mm[1] - mt[1]) < 2 && std::abs(mm[2] - mt[2]) < 2, buf);
}

// SCRFD's host side: turning, padding, NMS, decoding and the four-turn search.
ScrfdMaps oneFace(int size, int level, int cx, int cy, int anchor, float score)
{
    ScrfdMaps m;
    for (int l = 0; l < 3; ++l)
    {
        const size_t plane = size_t(size / (8 << l)) * (size / (8 << l));
        m.cls[l].assign(2 * plane, 0.0f), m.reg[l].assign(8 * plane, 0.0f), m.kps[l].assign(20 * plane, 0.0f);
    }
    const int fw = size / (8 << level);
    const size_t plane = size_t(fw) * fw, at = size_t(cy) * fw + cx;
    m.cls[level][anchor * plane + at] = score;
    for (int k = 0; k < 4; ++k)
        m.reg[level][(4 * anchor + k) * plane + at] = 2.0f;
    const float off[10] = { -1.0f, -0.5f, 1.0f, -0.5f, 0.0f, 0.3f, -0.7f, 1.0f, 0.7f, 1.0f };
    for (int k = 0; k < 10; ++k)
        m.kps[level][(10 * anchor + k) * plane + at] = off[k];
    return m;
}

void detectionChecks()
{
    Image im(3, 2, 1);
    for (int i = 0; i < 6; ++i)
        im.data[i] = uint8_t(i + 1);
    const Image r1 = rotate90(im, 1);
    bool ok = r1.width == 2 && r1.height == 3;
    for (int y = 0; y < 2 && ok; ++y)
        for (int x = 0; x < 3; ++x)
            ok &= r1.at(2 - 1 - y, x)[0] == im.at(x, y)[0];   // (x, y) -> (H - 1 - y, x)
    check(ok, "rotate90: one clockwise turn maps (x, y) to (H - 1 - y, x)");
    check(rotate90(rotate90(im, 1), 3).data == im.data && rotate90(rotate90(im, 2), 2).data == im.data,
          "rotate90: turns compose to the identity");

    const Image p = padCentre(im);
    check(p.width == 3 + 2 && p.height == 2 + 2 && p.at(1, 1)[0] == 1 && p.at(3, 2)[0] == 6 && p.at(0, 0)[0] == 0,
          "padCentre: w/2 and h/2 black on each side, the photo centred");

    std::vector<Detection> d(3);
    d[0].box = { 0, 0, 10, 10 }, d[0].score = 0.6f;
    d[1].box = { 1, 1, 11, 11 }, d[1].score = 0.9f;
    d[2].box = { 20, 20, 30, 30 }, d[2].score = 0.7f;
    const std::vector<size_t> keep = nmsOrder(d, 0.4f, true);
    check(keep == std::vector<size_t>{ 1, 2 }, "nmsOrder: the overlapping lower score dropped, score order kept");
    // IoU of [0,10] and [3,13] squares: plain 49/151 = 0.32, +1 areas 64/178 = 0.36
    d[1].box = { 3, 3, 13, 13 };
    check(nmsOrder(d, 0.33f, true).size() == 2 && nmsOrder(d, 0.33f, false).size() == 3,
          "nmsOrder: +1 areas (insightface) differ from plain ones");

    const ScrfdMaps m = oneFace(640, 2, 10, 10, 1, 0.9f);
    const std::vector<Detection> f = scrfdDecode(m, 640, 2.0f);
    ok = f.size() == 1 && std::abs(f[0].box[0] - 128.0f) < 1e-4f && std::abs(f[0].box[3] - 192.0f) < 1e-4f &&
         std::abs(f[0].kps[0].x - 144.0f) < 1e-4f && std::abs(f[0].kps[4].y - 176.0f) < 1e-4f;
    check(ok, "scrfdDecode: centre (x, y) * stride, distances and offsets * stride, over the scale");
    check(upright(f[0]), "upright: an upright layout passes");
    Detection flipped = f[0];
    std::swap(flipped.kps[0], flipped.kps[3]);
    std::swap(flipped.kps[1], flipped.kps[4]);
    check(!upright(flipped), "upright: mouth above the eyes fails");
    check(scrfdDecode(oneFace(640, 0, 3, 4, 0, 0.49f), 640, 1.0f).empty(), "scrfdDecode: below 0.5 is dropped");

    // A detector that only sees the face on the photo turned once (the second turn's first
    // call; turns 0, 2 and 3 each also try the padded canvas: 7 calls): detectRobust must map it back. Photo 100 x 60, turned 60 x 100, blob scale 6.4.
    Image photo(100, 60, 3, 50);
    int calls = 0;
    const std::vector<Detection> got = detectRobust(photo, [&](const std::vector<float>&) {
        return ++calls == 3 ? oneFace(640, 2, 10, 10, 0, 0.8f) : oneFace(640, 2, 10, 10, 0, 0.0f);
    });
    // in the turned photo the left eye is at (288, 304) / 6.4; back: (x, y) -> (y, 59 - x)
    const Point le{ 304.0f / 6.4f, 59.0f - 288.0f / 6.4f };
    ok = calls == 7 && got.size() == 1 && got[0].turn == 90 && std::abs(got[0].kps[0].x - le.x) < 1e-3f &&
         std::abs(got[0].kps[0].y - le.y) < 1e-3f;
    check(ok, "detectRobust: a face found at turn 1 mapped back to the photo (" + std::to_string(calls) + " calls)");
    calls = 0;
    const std::vector<Detection> padded = detectRobust(photo, [&](const std::vector<float>&) {
        return ++calls == 2 ? oneFace(640, 2, 10, 10, 0, 0.8f) : oneFace(640, 2, 10, 10, 0, 0.0f);
    });
    // the padded canvas is 200 x 120 (scale 3.2), the photo at (50, 30) in it
    ok = padded.size() == 1 && padded[0].turn == 0 && std::abs(padded[0].kps[0].x - (288.0f / 3.2f - 50.0f)) < 1e-3f &&
         std::abs(padded[0].kps[0].y - (304.0f / 3.2f - 30.0f)) < 1e-3f;
    check(ok, "detectRobust: the padded retry's landmarks shifted back by the padding");
}

void dump(const std::filesystem::path& dir)
{
    std::filesystem::create_directories(dir);
    const Image photo = testPhoto(1000, 750, 3);
    const Landmarks k = faceAt(520, 380, 180, 25);
    const Affine m = alignToFfhq(k, 224);
    writePpm(dir / "photo.ppm", photo);
    writePpm(dir / "crop.ppm", warpAffine(photo, m, 224, 224));
    for (auto [name, opt] :
         { std::pair{ "mask_simswap", MaskOptions{ true, 40, 41, 1.0f } }, std::pair{ "mask_scaled", MaskOptions{} } })
    {
        const FaceMask fm = buildFaceMask(m, 224, photo.width, photo.height, opt);
        std::vector<float> full(size_t(photo.width) * photo.height, 0.0f);
        for (int y = 0; y < fm.soft.h; ++y)
            for (int x = 0; x < fm.soft.w; ++x)
                full[size_t(fm.soft.y0 + y) * photo.width + fm.soft.x0 + x] = fm.soft.v[size_t(y) * fm.soft.w + x];
        std::ofstream f(dir / (std::string(name) + ".f32"), std::ios::binary);
        f.write(reinterpret_cast<const char*>(full.data()), std::streamsize(full.size() * sizeof(float)));
        std::ofstream kf(dir / (std::string(name) + ".txt"));
        kf << fm.erodeSize << " " << fm.blurSize << "\n";
    }
    // SimSwap template choice: each of the five pose templates placed in the photo (turned 20
    // degrees, scaled 2.3x, shifted) must pick itself; for processing-check.py.
    std::ofstream sf(dir / "simswap.txt");
    sf.precision(10);
    const Affine place{
        2.3 * std::cos(0.35), -2.3 * std::sin(0.35), 310, 2.3 * std::sin(0.35), 2.3 * std::cos(0.35), 140
    };
    for (const auto& tpl : SIMSWAP_TEMPLATES_112)
    {
        Landmarks q;
        for (int i = 0; i < 5; ++i)
            q[i] = place.apply(tpl[i].x, tpl[i].y);
        const TemplateFit fit = alignToSimswap(q, 224);
        for (const auto& p : q)
            sf << p.x << " " << p.y << " ";
        sf << "| " << fit.templateIndex << " " << fit.m.a << " " << fit.m.b << " " << fit.m.tx << " " << fit.m.c << " "
           << fit.m.d << " " << fit.m.ty << "\n";
    }
    std::ofstream t(dir / "case.txt");
    t.precision(10);
    for (const auto& p : k)
        t << p.x << " " << p.y << " ";
    t << "\n" << m.a << " " << m.b << " " << m.tx << " " << m.c << " " << m.d << " " << m.ty << "\n";
    std::printf("wrote %s\n", dir.string().c_str());
}

}   // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc == 3 && std::string(argv[1]) == "--dump")
        {
            dump(argv[2]);
            return 0;
        }
        similarityChecks();
        templateChecks();
        rotationChecks();
        roundTripChecks();
        facesChecks();
        colourChecks();
        detectionChecks();
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("%s (%d failed)\n", failures ? "FAILED" : "all passed", failures);
    return failures ? 1 : 0;
}
