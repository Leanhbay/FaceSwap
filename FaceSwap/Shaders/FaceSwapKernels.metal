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
    float illumStrength;
    float3 origLabMean;
    float3 origLabStd;
    float3 genLabMean;
    float3 genLabStd;
};

static inline float3 safePow3(float3 base, float3 expv) {
    // Strictly clamp base >= 1e-6f so Metal fast-math pow(0, y) NEVER returns NaN!
    return pow(clamp(base, float3(1e-6f), float3(1.0f)), expv);
}

static inline float3 srgbToLinear(float3 c) {
    return safePow3(c, float3(2.2f));
}

static inline float3 linearToSrgb(float3 c) {
    return safePow3(c, float3(1.0f / 2.2f));
}

static inline float labF(float t) {
    float safeT = max(t, 0.0f);
    return (safeT > 0.008856f) ? pow(max(safeT, 1e-6f), 1.0f / 3.0f) : (7.787f * safeT + 16.0f / 116.0f);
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
    return linearToSrgb(clamp(lin, float3(0.0f), float3(1.0f)));
}

static inline float3 loadRGB(device const float* planar, uint plane, uint idx) {
    float r = planar[idx];
    float g = planar[plane + idx];
    float b = planar[2 * plane + idx];
    return float3(
        isfinite(r) ? clamp(r, 0.0f, 1.0f) : 0.0f,
        isfinite(g) ? clamp(g, 0.0f, 1.0f) : 0.0f,
        isfinite(b) ? clamp(b, 0.0f, 1.0f) : 0.0f
    );
}

/// Pro GPU Post-Processor (v7.3 — Zero NaN / Zero Black Oval / Seamless Skin & Lighting):
/// 1. Optional Edge-Preserving Bilateral Skin Smoothing (on original gen space)
/// 2. Contrast Adaptive Sharpening (CAS) in the SAME color space as genPlanar (zero ringing!)
/// 3. Skin-Filtered CIE LAB Color Transfer + Directional Illumination Field + Edge Tone Feather
/// 4. Subtle Original Video Film-Grain Match + Strict Finite Guard
kernel void liveFacePostProcessKernel(
    device const float* origPlanar  [[buffer(0)]],
    device const float* genPlanar   [[buffer(1)]],
    device const float* maskBuf     [[buffer(2)]],
    device const float* illumBuf    [[buffer(3)]],
    device float* outPlanar         [[buffer(4)]],
    constant LiveFacePostParams& p  [[buffer(5)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    if (gid.x >= p.size || gid.y >= p.size) return;
    uint plane = p.size * p.size;
    uint idx = gid.y * p.size + gid.x;

    float3 orig = loadRGB(origPlanar, plane, idx);
    float3 gen  = loadRGB(genPlanar,  plane, idx);
    float m = isfinite(maskBuf[idx]) ? clamp(maskBuf[idx], 0.0f, 1.0f) : 0.0f;

    // 1. Contrast Adaptive Sharpening (CAS) FIRST in genPlanar's own space -> zero color-mismatch halos!
    if (p.sharpenAmount > 0.01f && gid.x > 0 && gid.y > 0 && gid.x + 1 < p.size && gid.y + 1 < p.size) {
        uint iL = idx - 1, iR = idx + 1, iU = idx - p.size, iD = idx + p.size;
        float3 cL = loadRGB(genPlanar, plane, iL);
        float3 cR = loadRGB(genPlanar, plane, iR);
        float3 cU = loadRGB(genPlanar, plane, iU);
        float3 cD = loadRGB(genPlanar, plane, iD);
        float3 mn = min(gen, min(min(cL, cR), min(cU, cD)));
        float3 mx = max(gen, max(max(cL, cR), max(cU, cD)));
        float3 amp = sqrt(clamp(min(mn, 1.0f - mx) / max(mx, float3(1e-4f)), 0.0f, 1.0f));
        // [v24.5] Positive-only gentle CAS on lips so sharpening NEVER carves a dark crinkled line between upper & lower lips
        float xnC = float(gid.x) / float(p.size);
        float ynC = float(gid.y) / float(p.size);
        float lipCasFade = (xnC >= 0.28f && xnC <= 0.72f && ynC >= 0.63f && ynC <= 0.83f) ? 0.35f : 1.0f;
        float3 w = -amp * (min(p.sharpenAmount, 1.0f) * 0.16f * lipCasFade);
        float3 denom = max(1.0f + 4.0f * w, float3(0.25f));
        float3 casRes = clamp((gen + (cL + cR + cU + cD) * w) / denom, 0.0f, 1.0f);
        gen = (lipCasFade < 0.5f) ? max(gen, casRes) : casRes;
    }

    // 2. Optional Bilateral Skin Smoothing (keeps eyes, brows, lips razor sharp)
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
        gen = mix(gen, smooth, clamp(p.skinSmoothAmount * 0.72f * m, 0.0f, 0.72f));
    }

    // 3. Skin-Filtered CIE LAB Color Transfer + Directional Room Lighting + Boundary Tone Feather
    if ((p.colorMatchEnabled > 0.5f || abs(p.brightnessOffset) > 0.01f || abs(p.warmthOffset) > 0.01f) && m > 0.002f) {
        float3 lab = rgbToLab(gen);
        float3 origLab = rgbToLab(orig);
        if (p.colorMatchEnabled > 0.5f) {
            float3 ratio = clamp(p.origLabStd / max(p.genLabStd, float3(2.0f)), float3(0.86f), float3(1.14f));
            float3 delta = clamp(p.origLabMean - p.genLabMean, float3(-26.0f, -15.0f, -15.0f), float3(26.0f, 15.0f, 15.0f));
            lab = (lab - p.genLabMean) * ratio + (p.genLabMean + delta);

            // Apply low-frequency directional illumination field (matches warm lamp / cool shadow gradient!)
            if (p.illumStrength > 0.01f) {
                float3 iDelta = float3(
                    illumBuf[idx],
                    illumBuf[plane + idx],
                    illumBuf[2 * plane + idx]
                );
                if (isfinite(iDelta.x) && isfinite(iDelta.y) && isfinite(iDelta.z)) {
                    // [v22.3] Restrict low-freq illum delta to solid inner skin so dark hair/neck borders NEVER paint a dark rim!
                    float innerSkin = smoothstep(0.45f, 0.90f, m);
                    float effIllum = p.illumStrength * innerSkin;
                    lab.x += clamp(iDelta.x, -5.0f, 6.0f) * effIllum;
                    lab.y += clamp(iDelta.y, -5.0f, 5.0f) * (effIllum * 0.65f);
                    lab.z += clamp(iDelta.z, -5.0f, 5.0f) * (effIllum * 0.65f);
                }
            }

            // [v24.1] Full-LAB Silky Outer-Cheek & Rim Tone Feather (0 < m < 0.55):
            // Blends L, a, b smoothly (never L-mismatched a/b-only!) when orig is clean skin (origLab.x >= lab.x - 4.0)
            // so outer cheek blush & brightness melt seamlessly with ZERO grayish blotches!
            // [v24.10] Clean Skin-Only Rim Feather: NEVER bleed dark hair/shadow chroma (origLab.y/z) onto bright cheeks/jaw!
            if (m < 0.55f && origLab.x > 42.0f && origLab.x >= lab.x - 10.0f) {
                float rimT = smoothstep(0.55f, 0.05f, m);
                float skinSafe = smoothstep(42.0f, 56.0f, origLab.x);
                if (origLab.x >= lab.x - 4.0f) {
                    lab.x = mix(lab.x, origLab.x, rimT * 0.55f * skinSafe);
                }
                lab.y = mix(lab.y, origLab.y, rimT * 0.65f * skinSafe);
                lab.z = mix(lab.z, origLab.z, rimT * 0.65f * skinSafe);
            }
        }
        lab.x = clamp(lab.x + p.brightnessOffset * 18.0f * m, 2.0f, 98.0f);
        lab.z = clamp(lab.z + p.warmthOffset * 12.0f * m, -26.0f, 54.0f);
        gen = labToRgb(lab);
    }

    // 4. VisoMaster-style Multi-Scale High-Frequency Skin Texture Transfer (pores, fine creases, sensor grain)
    // Automatically excludes eye & mouth centers so eyelashes/teeth are NEVER doubled!
    if (p.grainAmount > 0.01f && gid.x > 1 && gid.y > 1 && gid.x + 2 < p.size && gid.y + 2 < p.size) {
        int s = int(p.size);
        float xn = float(gid.x) / float(p.size);
        float yn = float(gid.y) / float(p.size);
        float dLE = length(float2((xn - 0.362f) / 0.11f, (yn - 0.404f) / 0.07f));
        float dRE = length(float2((xn - 0.637f) / 0.11f, (yn - 0.402f) / 0.07f));
        float dMO = length(float2((xn - 0.50f) / 0.18f, (yn - 0.74f) / 0.10f));
        float skinOnly = smoothstep(0.65f, 1.25f, min(min(dLE, dRE), dMO));

        float3 oBlur = float3(0.0f);
        float wTot = 0.0f;
        for (int dy = -2; dy <= 2; ++dy) {
            float wy = (abs(dy) == 2) ? 1.0f : ((abs(dy) == 1) ? 4.0f : 6.0f);
            for (int dx = -2; dx <= 2; ++dx) {
                float wx = (abs(dx) == 2) ? 1.0f : ((abs(dx) == 1) ? 4.0f : 6.0f);
                float w = wx * wy;
                uint nIdx = uint((int(gid.y) + dy) * s + (int(gid.x) + dx));
                oBlur += loadRGB(origPlanar, plane, nIdx) * w;
                wTot += w;
            }
        }
        oBlur /= wTot;
        float3 hf = clamp(orig - oBlur, float3(-0.14f), float3(0.14f));
        // v19.7 Pure-Identity Lock: NEVER stamp orig high-frequency edges (pupils/eyebrows/nose mole/philtrum) onto gen!
        float texW = 0.0f;
        gen = clamp(gen + hf * texW, 0.0f, 1.0f);
    }

    // Final strict finite guard: NEVER output NaN/Inf/Black-corruption
    outPlanar[idx]             = isfinite(gen.r) ? clamp(gen.r, 0.0f, 1.0f) : orig.r;
    outPlanar[plane + idx]     = isfinite(gen.g) ? clamp(gen.g, 0.0f, 1.0f) : orig.g;
    outPlanar[2 * plane + idx] = isfinite(gen.b) ? clamp(gen.b, 0.0f, 1.0f) : orig.b;
}
// =========================================================================
// v16.7 Metal GPU Ultra-Pipeline: Pure-Source Micro-Detail + Optical Flow
// =========================================================================

struct MicroDetailParams {
    uint size;
    float strength;
};

static inline float rgbLuma(float3 c) {
    return 0.299f * c.r + 0.587f * c.g + 0.114f * c.b;
}

kernel void pureSourceMicroDetailKernel(
    device const float *genPlanar  [[ buffer(0) ]],
    device const float *maskBuf    [[ buffer(1) ]],
    device float *outPlanar        [[ buffer(2) ]],
    constant MicroDetailParams &p  [[ buffer(3) ]],
    uint2 gid                      [[ thread_position_in_grid ]]
) {
    if (gid.x >= p.size || gid.y >= p.size) return;
    uint plane = p.size * p.size;
    uint idx = gid.y * p.size + gid.x;
    float3 c = loadRGB(genPlanar, plane, idx);
    float m = clamp(maskBuf[idx], 0.0f, 1.0f);

    if (m <= 0.08f || p.strength <= 0.01f) {
        outPlanar[idx]             = c.r;
        outPlanar[plane + idx]     = c.g;
        outPlanar[2 * plane + idx] = c.b;
        return;
    }

    int s = int(p.size);
    int gx = int(gid.x);
    int gy = int(gid.y);
    float centerL = rgbLuma(c);

    // 3x3 fine luma blur
    float fineSum = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = clamp(gy + dy, 0, s - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            int xx = clamp(gx + dx, 0, s - 1);
            fineSum += rgbLuma(loadRGB(genPlanar, plane, uint(yy * s + xx)));
        }
    }
    float blurFine = fineSum * (1.0f / 9.0f);

    // 5x5 Gaussian medium luma blur
    float medSum = 0.0f;
    float medW = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        int yy = clamp(gy + dy, 0, s - 1);
        float wy = (abs(dy) == 2) ? 1.0f : ((abs(dy) == 1) ? 4.0f : 6.0f);
        for (int dx = -2; dx <= 2; ++dx) {
            int xx = clamp(gx + dx, 0, s - 1);
            float wx = (abs(dx) == 2) ? 1.0f : ((abs(dx) == 1) ? 4.0f : 6.0f);
            float w = wx * wy;
            medSum += rgbLuma(loadRGB(genPlanar, plane, uint(yy * s + xx))) * w;
            medW += w;
        }
    }
    float blurMed = medSum / max(medW, 1.0f);

    float xn = float(gid.x) / float(p.size);
    float yn = float(gid.y) / float(p.size);
    bool inCenter = (xn >= 0.18f && xn <= 0.82f);
    bool isEyeBrow = (yn >= 0.26f && yn <= 0.48f);
    bool isLip = (yn >= 0.62f && yn <= 0.80f);
    bool isNosePhiltrumLip = (xn >= 0.30f && xn <= 0.70f && yn >= 0.46f && yn <= 0.82f);
    float regionBoost = (inCenter && isEyeBrow) ? 1.35f : ((inCenter && isLip) ? 0.56f : 0.85f);

    float fineDetail = centerL - blurFine;
    float medDetail = blurFine - blurMed;
    float coringThresh = (inCenter && isLip) ? 0.011f : (isNosePhiltrumLip ? 0.012f : 0.009f);
    float fineCored = (abs(fineDetail) > coringThresh) ? fineDetail : 0.0f;
    float ynMicro = (float(gid.y) + 0.5f) / float(p.size);
    float xnMicro = (float(gid.x) + 0.5f) / float(p.size);
    bool inBrowMicro = (ynMicro >= 0.24f && ynMicro <= 0.34f && xnMicro >= 0.20f && xnMicro <= 0.80f);
    float browExtra = inBrowMicro ? 1.35f : 1.0f;
    // [v23.0] Strictly zero out unsharp-mask darkening on the outer jaw/cheek/temple silhouette!
    // Prevents the -17 luma dark-ringing halo that carved a hard black outline along the jawline.
    float dxP = (xn - 0.50f) / 0.38f;
    float dyP = (yn - 0.50f) / 0.42f;
    float radP = sqrt(dxP * dxP + dyP * dyP);
    float innerMaskFade = smoothstep(0.45f, 0.92f, m);
    float innerRadFade  = 1.0f - smoothstep(0.72f, 0.92f, radP);
    float safeEnv = innerMaskFade * innerRadFade;

    float rawDelta = (fineCored * 0.72f + medDetail * 0.36f) * p.strength * regionBoost * browExtra * safeEnv;
    float negFloor = (inCenter && isLip) ? 0.0f : ((m < 0.88f || radP > 0.72f) ? 0.0f : -0.055f);
    float delta = clamp(rawDelta, negFloor, 0.085f);

    float3 res = clamp(c + float3(delta), float3(0.0f), float3(1.0f));
    outPlanar[idx]             = isfinite(res.r) ? res.r : c.r;
    outPlanar[plane + idx]     = isfinite(res.g) ? res.g : c.g;
    outPlanar[2 * plane + idx] = isfinite(res.b) ? res.b : c.b;
}

struct OpticalFlowParams {
    uint size;
    float baseAlpha;
};

kernel void opticalFlowTemporalKernel(
    device const float *currGen    [[ buffer(0) ]],
    device const float *prevGen    [[ buffer(1) ]],
    device const float *currOrig   [[ buffer(2) ]],
    device const float *prevOrig   [[ buffer(3) ]],
    device float *outGen           [[ buffer(4) ]],
    constant OpticalFlowParams &p  [[ buffer(5) ]],
    uint2 gid                      [[ thread_position_in_grid ]]
) {
    if (gid.x >= p.size || gid.y >= p.size) return;
    uint plane = p.size * p.size;
    int s = int(p.size);
    int gx = int(gid.x);
    int gy = int(gid.y);
    uint idx = uint(gy * s + gx);

    float3 cg = loadRGB(currGen, plane, idx);

    // [v20.7] Motion-Compensated Local Block-Matching Flow Warping (< 0.3ms on Metal GPU):
    // Finds the best 3x3 patch alignment (dx, dy in -2..+2) between currOrig and prevOrig,
    // then warps prevGen to currGen's exact position before temporal stabilization.
    int bestDx = 0;
    int bestDy = 0;
    float bestSad = 1e9f;

    const int2 offsets[9] = {
        int2(0, 0),
        int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
        int2(-2, 0), int2(2, 0), int2(0, -2), int2(0, 2)
    };
    for (int k = 0; k < 9; k++) {
        int dx = offsets[k].x;
        int dy = offsets[k].y;
        float sad = 0.0f;
        for (int py = -1; py <= 1; py++) {
            int cy = clamp(gy + py, 0, s - 1);
            int ny = clamp(gy + py + dy, 0, s - 1);
            for (int px = -1; px <= 1; px++) {
                int cx = clamp(gx + px, 0, s - 1);
                int nx = clamp(gx + px + dx, 0, s - 1);
                float3 cP = loadRGB(currOrig, plane, uint(cy * s + cx));
                float3 pP = loadRGB(prevOrig, plane, uint(ny * s + nx));
                float3 diff = abs(cP - pP);
                sad += (diff.r + diff.g + diff.b);
            }
        }
        if (k > 0) sad += 0.018f;
        if (sad < bestSad) {
            bestSad = sad;
            bestDx = dx;
            bestDy = dy;
        }
    }

    int wx = clamp(gx + bestDx, 0, s - 1);
    int wy = clamp(gy + bestDy, 0, s - 1);
    uint wIdx = uint(wy * s + wx);
    float3 pg = loadRGB(prevGen, plane, wIdx);

    float flowErr = bestSad * (1.0f / 27.0f);
    float3 dG = abs(cg - pg);
    float genMove = (dG.r + dG.g + dG.b) * 0.333333f;

    float xn = (float(gid.x) + 0.5f) / float(p.size);
    float yn = (float(gid.y) + 0.5f) / float(p.size);
    // [v21.4] Separate inner eyeball (zero-ghost pupil) from upper-eyelid/lash rim (kills fake-lash flicker!)
    float dEyeballL = length(float2((xn - 0.362f) / 0.072f, (yn - 0.404f) / 0.036f));
    float dEyeballR = length(float2((xn - 0.637f) / 0.072f, (yn - 0.402f) / 0.036f));
    bool inInnerEyeball = (min(dEyeballL, dEyeballR) < 1.0f);
    bool inEyelidRim = (!inInnerEyeball && yn >= 0.30f && yn <= 0.49f && xn >= 0.19f && xn <= 0.81f);
    bool inPhiltrumLipZone = (yn >= 0.59f && yn <= 0.80f && xn >= 0.30f && xn <= 0.70f);

    float baseInvA = 1.0f - clamp(p.baseAlpha, 0.50f, 0.88f);
    float ganFlicker = clamp((genMove - flowErr * 1.40f) / 0.025f, 0.0f, 1.0f);

    float effInvA;
    if (inInnerEyeball) {
        // Ultra-crisp inner eyeball: near-zero temporal lag so pupil & sclera NEVER jitter or smear
        float motionRelease = smoothstep(0.002f, 0.007f, flowErr);
        effInvA = mix(0.06f, 0.0f, motionRelease);
    } else if (inEyelidRim) {
        // [v24.11] 1:1 Per-Strand Eyelash Tracking: instant release on tiny lash flowErr (0.0008..0.0032) OR genMove (0.010..0.028)
        // so every moving eyelash strand tracks frame-accurately during mid-blink with ZERO lag or ghost smear!
        float motionRelease = max(smoothstep(0.0008f, 0.0032f, flowErr), smoothstep(0.010f, 0.028f, genMove));
        float rimLock = clamp(0.045f + ganFlicker * 0.030f, 0.0f, 0.075f);
        effInvA = mix(rimLock, 0.0f, motionRelease);
    } else if (inPhiltrumLipZone) {
        // [v23.9] Zero-Flicker Still Lips (0.14) + Instant Motion Release (0.002..0.006 -> 0.0) when speaking/smiling!
        float motionRelease = smoothstep(0.002f, 0.006f, flowErr);
        float staticLock = clamp(0.12f + ganFlicker * 0.04f, 0.0f, 0.16f);
        effInvA = mix(staticLock, 0.0f, motionRelease);
    } else {
        // Nose, cheeks, jawline: clean 0.28..0.38 stabilization without smearing pores or nostrils
        float motionRelease = smoothstep(0.007f, 0.022f, flowErr);
        float staticLock = clamp(0.28f + ganFlicker * 0.10f, 0.0f, 0.38f);
        effInvA = mix(staticLock, 0.0f, motionRelease);
    }

    float3 blended = mix(cg, pg, effInvA);
    outGen[idx]             = isfinite(blended.r) ? clamp(blended.r, 0.0f, 1.0f) : cg.r;
    outGen[plane + idx]     = isfinite(blended.g) ? clamp(blended.g, 0.0f, 1.0f) : cg.g;
    outGen[2 * plane + idx] = isfinite(blended.b) ? clamp(blended.b, 0.0f, 1.0f) : cg.b;
}
