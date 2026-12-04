#include <metal_stdlib>
using namespace metal;

struct LiveFacePostParams {
    uint size;
    float colorMatchEnabled;
    float sharpenAmount;
    float skinSmoothAmount;
    float brightnessOffset;
    float warmthOffset;
    float grainAmount;
    float _pad0;
    float3 origLabMean;
    float3 origLabStd;
    float3 genLabMean;
    float3 genLabStd;
};

static inline float3 srgbToLinear(float3 c) {
    return pow(clamp(c, 0.0f, 1.0f), float3(2.2f));
}

static inline float3 linearToSrgb(float3 c) {
    return pow(clamp(c, 0.0f, 1.0f), float3(1.0f / 2.2f));
}

static inline float labF(float t) {
    return (t > 0.008856f) ? pow(t, 1.0f / 3.0f) : (7.787f * t + 16.0f / 116.0f);
}

static inline float labInvF(float t) {
    float t3 = t * t * t;
    return (t3 > 0.008856f) ? t3 : ((t - 16.0f / 116.0f) / 7.787f);
}

static inline float3 rgbToLab(float3 rgb) {
    float3 lin = srgbToLinear(rgb);
    float x = (lin.r * 0.4124564f + lin.g * 0.3575761f + lin.b * 0.1804375f) / 0.95047f;
    float y = (lin.r * 0.2126729f + lin.g * 0.7151522f + lin.b * 0.0721750f);
    float z = (lin.r * 0.0193339f + lin.g * 0.1191920f + lin.b * 0.9503041f) / 1.08883f;
    float fx = labF(x), fy = labF(y), fz = labF(z);
    return float3(116.0f * fy - 16.0f, 500.0f * (fx - fy), 200.0f * (fy - fz));
}

static inline float3 labToRgb(float3 lab) {
    float fy = (lab.x + 16.0f) / 116.0f;
    float fx = lab.y / 500.0f + fy;
    float fz = fy - lab.z / 200.0f;
    float x = 0.95047f * labInvF(fx);
    float y = labInvF(fy);
    float z = 1.08883f * labInvF(fz);
    float3 lin = float3(
         3.2404542f * x - 1.5371385f * y - 0.4985314f * z,
        -0.9692660f * x + 1.8760108f * y + 0.0415560f * z,
         0.0556434f * x - 0.2040259f * y + 1.0572252f * z
    );
    return linearToSrgb(lin);
}

static inline float3 loadRGB(device const float* planar, uint plane, uint idx) {
    return float3(planar[idx], planar[plane + idx], planar[2 * plane + idx]);
}

/// Exact LiveFaceCam GPU Post-Processor:
/// 1. Optional Edge-Preserving Bilateral Skin Smoothing
/// 2. LiveFaceCam CIE LAB Color Transfer + Brightness & Warmth
/// 3. Contrast Adaptive Sharpening (CAS)
/// 4. Subtle Video Film-Grain Matching
kernel void liveFacePostProcessKernel(
    device const float* origPlanar  [[buffer(0)]],
    device const float* genPlanar   [[buffer(1)]],
    device const float* maskBuf     [[buffer(2)]],
    device float* outPlanar         [[buffer(3)]],
    constant LiveFacePostParams& p  [[buffer(4)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    if (gid.x >= p.size || gid.y >= p.size) return;
    uint plane = p.size * p.size;
    uint idx = gid.y * p.size + gid.x;

    float3 orig = loadRGB(origPlanar, plane, idx);
    float3 gen  = loadRGB(genPlanar,  plane, idx);
    float m = maskBuf[idx];

    // 1. Optional Bilateral Skin Smoothing (keeps eyes, brows, lips razor sharp)
    if (p.skinSmoothAmount > 0.01f && gid.x > 1 && gid.y > 1 && gid.x + 2 < p.size && gid.y + 2 < p.size) {
        int s = int(p.size);
        float3 bSum = gen * 1.2f;
        float wSum = 1.2f;
        float sigmaR = 0.0025f + p.skinSmoothAmount * 0.0080f;
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                if (dx == 0 && dy == 0) continue;
                uint nIdx = uint((int(gid.y) + dy) * s + (int(gid.x) + dx));
                float3 nc = loadRGB(genPlanar, plane, nIdx);
                float3 d = nc - gen;
                float rw = exp(-dot(d, d) / sigmaR);
                float sw = exp(-float(dx * dx + dy * dy) / 5.0f);
                float w = rw * sw;
                bSum += nc * w;
                wSum += w;
            }
        }
        float3 smooth = clamp(bSum / max(wSum, 1e-5f), 0.0f, 1.0f);
        gen = mix(gen, smooth, clamp(p.skinSmoothAmount * 0.75f * m, 0.0f, 0.75f));
    }

    // 2. LiveFaceCam CIE LAB Color Transfer + Brightness / Warmth
    if ((p.colorMatchEnabled > 0.5f || abs(p.brightnessOffset) > 0.01f || abs(p.warmthOffset) > 0.01f) && m > 0.002f) {
        float3 lab = rgbToLab(gen);
        if (p.colorMatchEnabled > 0.5f) {
            float3 ratio = clamp(p.origLabStd / max(p.genLabStd, float3(1e-3f)), float3(0.75f), float3(1.28f));
            float3 delta = clamp(p.origLabMean - p.genLabMean, float3(-28.0f, -16.0f, -16.0f), float3(28.0f, 16.0f, 16.0f));
            lab = (lab - p.genLabMean) * ratio + (p.genLabMean + delta);
        }
        lab.x = clamp(lab.x + p.brightnessOffset * 18.0f * m, 3.0f, 97.0f);
        lab.z = clamp(lab.z + p.warmthOffset * 12.0f * m, -24.0f, 52.0f);
        gen = labToRgb(lab);
    }

    // 3. Contrast Adaptive Sharpening (CAS)
    if (p.sharpenAmount > 0.01f && gid.x > 0 && gid.y > 0 && gid.x + 1 < p.size && gid.y + 1 < p.size) {
        uint iL = idx - 1, iR = idx + 1, iU = idx - p.size, iD = idx + p.size;
        float3 cL = loadRGB(genPlanar, plane, iL);
        float3 cR = loadRGB(genPlanar, plane, iR);
        float3 cU = loadRGB(genPlanar, plane, iU);
        float3 cD = loadRGB(genPlanar, plane, iD);
        float3 mn = min(gen, min(min(cL, cR), min(cU, cD)));
        float3 mx = max(gen, max(max(cL, cR), max(cU, cD)));
        float3 amp = sqrt(clamp(min(mn, 1.0f - mx) / max(mx, float3(1e-4f)), 0.0f, 1.0f));
        float3 w = -amp * (p.sharpenAmount * 0.22f);
        gen = clamp((gen + (cL + cR + cU + cD) * w) / (1.0f + 4.0f * w), 0.0f, 1.0f);
    }

    // 4. Subtle Original Video Film Grain Match
    if (p.grainAmount > 0.01f && gid.x > 0 && gid.y > 0 && gid.x + 1 < p.size && gid.y + 1 < p.size) {
        uint iL = idx - 1, iR = idx + 1, iU = idx - p.size, iD = idx + p.size;
        float3 oBlur = (loadRGB(origPlanar, plane, iL) + loadRGB(origPlanar, plane, iR)
                      + loadRGB(origPlanar, plane, iU) + loadRGB(origPlanar, plane, iD)) * 0.25f;
        gen = clamp(gen + (orig - oBlur) * (p.grainAmount * m), 0.0f, 1.0f);
    }

    outPlanar[idx] = gen.r;
    outPlanar[plane + idx] = gen.g;
    outPlanar[2 * plane + idx] = gen.b;
}
