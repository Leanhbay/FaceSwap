#include <metal_stdlib>
using namespace metal;

struct FacePostParams {
    uint size;
    float sharpenAmount;
    float grainAmount;
    float colorMatchEnabled;
    float hairProtectEnabled;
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

/// GPU Compute Kernel: CIE LAB Color Transfer + Contrast Adaptive Sharpening (CAS)
/// + Original High-Frequency Film Grain + Forehead Hair Occlusion Shadow Preservation.
kernel void facePostProcessKernel(
    device const float* origPlanar [[buffer(0)]],
    device const float* genPlanar  [[buffer(1)]],
    device const float* maskBuf    [[buffer(2)]],
    device float* outPlanar        [[buffer(3)]],
    constant FacePostParams& p     [[buffer(4)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    if (gid.x >= p.size || gid.y >= p.size) return;
    uint plane = p.size * p.size;
    uint idx = gid.y * p.size + gid.x;

    float3 gen = float3(genPlanar[idx], genPlanar[plane + idx], genPlanar[2 * plane + idx]);
    float3 orig = float3(origPlanar[idx], origPlanar[plane + idx], origPlanar[2 * plane + idx]);
    float m = maskBuf[idx];

    // 1. Contrast Adaptive Sharpening (CAS) on interior pixels
    if (p.sharpenAmount > 0.01f && gid.x > 0 && gid.y > 0 && gid.x + 1 < p.size && gid.y + 1 < p.size) {
        uint iL = idx - 1, iR = idx + 1, iU = idx - p.size, iD = idx + p.size;
        float3 cL = float3(genPlanar[iL], genPlanar[plane + iL], genPlanar[2 * plane + iL]);
        float3 cR = float3(genPlanar[iR], genPlanar[plane + iR], genPlanar[2 * plane + iR]);
        float3 cU = float3(genPlanar[iU], genPlanar[plane + iU], genPlanar[2 * plane + iU]);
        float3 cD = float3(genPlanar[iD], genPlanar[plane + iD], genPlanar[2 * plane + iD]);
        float3 mn = min(gen, min(min(cL, cR), min(cU, cD)));
        float3 mx = max(gen, max(max(cL, cR), max(cU, cD)));
        float3 amp = sqrt(clamp(min(mn, 1.0f - mx) / max(mx, float3(1e-4f)), 0.0f, 1.0f));
        float3 w = -amp * (p.sharpenAmount * 0.25f);
        gen = clamp((gen + (cL + cR + cU + cD) * w) / (1.0f + 4.0f * w), 0.0f, 1.0f);
    }

    // 2. CIE LAB Skin Color Matching
    if (p.colorMatchEnabled > 0.5f && m > 0.001f) {
        float3 lab = rgbToLab(gen);
        float3 ratio = clamp(p.origLabStd / max(p.genLabStd, float3(1e-3f)), float3(0.65f), float3(1.40f));
        float3 matchedLab = (lab - p.genLabMean) * ratio + p.origLabMean;
        gen = labToRgb(matchedLab);
    }

    // 3. Frequency-Separation Film Grain Injection (removes plastic skin look)
    if (p.grainAmount > 0.01f && gid.x > 0 && gid.y > 0 && gid.x + 1 < p.size && gid.y + 1 < p.size) {
        uint iL = idx - 1, iR = idx + 1, iU = idx - p.size, iD = idx + p.size;
        float3 oBlur = (
            float3(origPlanar[iL], origPlanar[plane + iL], origPlanar[2 * plane + iL]) +
            float3(origPlanar[iR], origPlanar[plane + iR], origPlanar[2 * plane + iR]) +
            float3(origPlanar[iU], origPlanar[plane + iU], origPlanar[2 * plane + iU]) +
            float3(origPlanar[iD], origPlanar[plane + iD], origPlanar[2 * plane + iD])
        ) * 0.25f;
        float3 highFreq = orig - oBlur;
        gen = clamp(gen + highFreq * p.grainAmount, 0.0f, 1.0f);
    }

    // 4. Forehead & Bangs Hair Occlusion Protection (preserves dark hair strands overlapping upper face)
    if (p.hairProtectEnabled > 0.5f && gid.y < (p.size * 38) / 100) {
        float origLuma = dot(orig, float3(0.299f, 0.587f, 0.114f));
        float genLuma = dot(gen, float3(0.299f, 0.587f, 0.114f));
        float hairDiff = clamp((genLuma - origLuma - 0.14f) * 3.8f, 0.0f, 1.0f);
        gen = mix(gen, orig, hairDiff * 0.85f);
    }

    outPlanar[idx] = gen.r;
    outPlanar[plane + idx] = gen.g;
    outPlanar[2 * plane + idx] = gen.b;
}
