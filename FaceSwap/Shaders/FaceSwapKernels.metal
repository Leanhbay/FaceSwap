#include <metal_stdlib>
using namespace metal;

struct FacePostParams {
    uint size;
    float sharpenAmount;
    float grainAmount;
    float colorMatchEnabled;
    float hairProtectEnabled;
    float occlusionEnabled;
    float shadingMatchAmount;
    float expressionReliefEnabled;
    float smileIntensity;
    float mouthOpenRatio;
    float eyeOpenRatio;
    float browLift;
    float motionBlurX;
    float motionBlurY;
    float vfxRealismEnabled;
    float yawNorm;
    float leftBrowDeltaY;
    float rightBrowDeltaY;
    float faceWidthScale;
    float faceHeightScale;
    float3 origLabMean;
    float3 origLabStd;
    float3 genLabMean;
    float3 genLabStd;
    float3 skinYCbCrMean;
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

static inline float3 rgbToYCbCr(float3 rgb) {
    float y  =  0.299f * rgb.r + 0.587f * rgb.g + 0.114f * rgb.b;
    float cb = -0.168736f * rgb.r - 0.331264f * rgb.g + 0.5f * rgb.b + 0.5f;
    float cr =  0.5f * rgb.r - 0.418688f * rgb.g - 0.081312f * rgb.b + 0.5f;
    return float3(y, cb, cr);
}

static inline float3 loadRGB(device const float* planar, uint plane, uint idx) {
    return float3(planar[idx], planar[plane + idx], planar[2 * plane + idx]);
}

static inline float3 samplePlanarBilinear(device const float* planar, uint size, float2 uv) {
    uint plane = size * size;
    float fx = clamp(uv.x * float(size) - 0.5f, 0.0f, float(size - 1));
    float fy = clamp(uv.y * float(size) - 0.5f, 0.0f, float(size - 1));
    uint x0 = uint(floor(fx));
    uint y0 = uint(floor(fy));
    uint x1 = min(x0 + 1, size - 1);
    uint y1 = min(y0 + 1, size - 1);
    float ax = fx - float(x0);
    float ay = fy - float(y0);
    float3 c00 = loadRGB(planar, plane, y0 * size + x0);
    float3 c10 = loadRGB(planar, plane, y0 * size + x1);
    float3 c01 = loadRGB(planar, plane, y1 * size + x0);
    float3 c11 = loadRGB(planar, plane, y1 * size + x1);
    return mix(mix(c00, c10, ax), mix(c01, c11, ax), ay);
}


/// Stage 1 GPU Kernel: Per-Pixel Occlusion Scanner (Glasses, Masks, Scarves, Hands, Hair, Objects).
/// Computes continuous visibility mask in [0, 1] where 0 = occluded (keep original object), 1 = exposed face skin.
/// Computes per-part anatomical blend weights in InsightFace 128-template space:
/// Sculpting Eyes/Brows (1.00), Nose (0.96), Outer Lips (0.92), Cheeks/Chin (0.74 -> 0.00 smooth taper)
/// so facial parts fuse organically into the video's real skin instead of pasting a flat mask.
static inline float anatomicalPartWeight(float2 uv) {
    // Eyes + Eyebrows
    float dEyeL = length(float2((uv.x - 0.362f) / 0.145f, (uv.y - 0.375f) / 0.095f));
    float dEyeR = length(float2((uv.x - 0.637f) / 0.145f, (uv.y - 0.375f) / 0.095f));
    float wEyes = max(1.0f - smoothstep(0.55f, 1.25f, dEyeL),
                      1.0f - smoothstep(0.55f, 1.25f, dEyeR));

    // Nose bridge + tip + nostrils
    float dNose = length(float2((uv.x - 0.500f) / 0.115f, (uv.y - 0.535f) / 0.145f));
    float wNose = (1.0f - smoothstep(0.50f, 1.20f, dNose)) * 0.98f;

    // Outer lips + philtrum
    float dLips = length(float2((uv.x - 0.500f) / 0.175f, (uv.y - 0.720f) / 0.095f));
    float wLips = (1.0f - smoothstep(0.52f, 1.22f, dLips)) * 0.95f;

    // Cheekbones & chin soft structural support (smoothly tapers into real skin — zero sticker edge)
    float dCore = length(float2((uv.x - 0.500f) / 0.320f, (uv.y - 0.515f) / 0.365f));
    float wSkin = (1.0f - smoothstep(0.45f, 1.05f, dCore)) * 0.82f;

    return clamp(max(max(wEyes, wNose), max(wLips, wSkin)), 0.0f, 1.0f);
}

static inline float distToSegment(float2 p, float2 a, float2 b) {
    float2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6f), 0.0f, 1.0f);
    return length(pa - ba * h);
}

kernel void occlusionDetectKernel(
    device const float* origPlanar [[buffer(0)]],
    device const float* genPlanar  [[buffer(1)]],
    device const float* baseMask   [[buffer(2)]],
    device float* rawVisMask       [[buffer(3)]],
    constant FacePostParams& p     [[buffer(4)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    if (gid.x >= p.size || gid.y >= p.size) return;
    uint plane = p.size * p.size;
    uint idx = gid.y * p.size + gid.x;
    float m = baseMask[idx];
    if (m <= 0.002f) {
        rawVisMask[idx] = 0.0f;
        return;
    }

    if (p.occlusionEnabled < 0.5f) {
        rawVisMask[idx] = m;
        return;
    }

    float nx = (float(gid.x) + 0.5f) / float(p.size);
    float ny = (float(gid.y) + 0.5f) / float(p.size);

    float3 orig = loadRGB(origPlanar, plane, idx);
    float3 gen  = loadRGB(genPlanar,  plane, idx);
    float3 origLab = rgbToLab(orig);
    float3 origYcc = rgbToYCbCr(orig);
    float origLuma = origYcc.x;
    float genLuma  = dot(gen, float3(0.299f, 0.587f, 0.114f));

    // Normalized distances to key natural facial features (in ArcFace 128-template coords)
    // Left eye ~(0.30, 0.40), Right eye ~(0.70, 0.40), Mouth ~(0.50, 0.72)
    // Exact InsightFace 128-template coordinates: EyeL=(0.362, 0.404), EyeR=(0.637, 0.402), Mouth=(0.500, 0.721)
    float dEyeL = length(float2((nx - 0.362f) / 0.085f, (ny - 0.404f) / 0.050f));
    float dEyeR = length(float2((nx - 0.637f) / 0.085f, (ny - 0.402f) / 0.050f));
    float inEyeCore = max(1.0f - smoothstep(0.65f, 1.15f, dEyeL),
                          1.0f - smoothstep(0.65f, 1.15f, dEyeR));
    float dMouth = length(float2((nx - 0.500f) / 0.145f, (ny - 0.721f) / 0.068f));
    float inMouthCore = 1.0f - smoothstep(0.70f, 1.15f, dMouth);

    // Local gradient magnitude (detects crisp rims of glasses, mask borders, fingers, objects)
    float gradMag = 0.0f;
    if (gid.x > 0 && gid.y > 0 && gid.x + 1 < p.size && gid.y + 1 < p.size) {
        float lL = dot(loadRGB(origPlanar, plane, idx - 1), float3(0.299f, 0.587f, 0.114f));
        float lR = dot(loadRGB(origPlanar, plane, idx + 1), float3(0.299f, 0.587f, 0.114f));
        float lU = dot(loadRGB(origPlanar, plane, idx - p.size), float3(0.299f, 0.587f, 0.114f));
        float lD = dot(loadRGB(origPlanar, plane, idx + p.size), float3(0.299f, 0.587f, 0.114f));
        gradMag = length(float2(lR - lL, lD - lU));
    }

    // 1. Skin chrominance distance (YCbCr + CIE LAB) relative to adaptive target face skin
    float dCb = (origYcc.y - p.skinYCbCrMean.y) / 0.055f;
    float dCr = (origYcc.z - p.skinYCbCrMean.z) / 0.055f;
    float chromaDistYcc = length(float2(dCb, dCr));

    float dA = (origLab.y - p.origLabMean.y) / max(p.origLabStd.y * 1.45f, 6.0f);
    float dB = (origLab.z - p.origLabMean.z) / max(p.origLabStd.z * 1.45f, 6.5f);
    float dL = (origLab.x - p.origLabMean.x) / max(p.origLabStd.x * 1.85f, 14.0f);
    float labChromaDist = length(float2(dA, dB));

    // Blue/green/cyan/white/black/bright-cloth mask or scarf or non-skin object score
    float nonSkinScore = smoothstep(2.15f, 3.65f, chromaDistYcc) * 0.65f
                       + smoothstep(2.10f, 3.60f, labChromaDist) * 0.55f;

    // Very white/gray cloth mask or bright plastic object (low chroma + high Luma)
    float chromaMag = length(float2(origLab.y, origLab.z));
    float paleNonSkin = (1.0f - smoothstep(4.5f, 10.0f, chromaMag)) * smoothstep(74.0f, 90.0f, origLab.x);
    // Very dark/black mask, scarf, sunglasses lens, or dark object (much darker than skin & gen)
    float darkNonSkin = smoothstep(0.18f, 0.36f, genLuma - origLuma) * (1.0f - smoothstep(0.16f, 0.42f, origLuma));

    // Lower-face mask & scarf zone (ny > 0.48): strong protection against surgical/cloth masks & scarves
    float lowerZone = smoothstep(0.45f, 0.56f, ny);
    float maskScarfOcc = lowerZone * clamp(
        nonSkinScore * 1.15f + paleNonSkin * 0.95f + darkNonSkin * (1.0f - inMouthCore * 0.70f),
        0.0f, 1.0f
    );

    // 2. Eyeglasses / Sunglasses / Frames zone (ny in [0.22, 0.54])
    float eyeBand = smoothstep(0.18f, 0.27f, ny) * (1.0f - smoothstep(0.49f, 0.57f, ny));
    // Strong rim edge + dark frame OR lens specular highlight OR dark tinted lens
    float frameEdgeOcc = eyeBand * smoothstep(0.11f, 0.25f, gradMag) * (1.0f - inEyeCore * 0.55f);
    float lensGlareOcc = eyeBand * smoothstep(82.0f, 94.0f, origLab.x) * (1.0f - smoothstep(4.0f, 12.0f, chromaMag));
    float sunglassTintOcc = eyeBand * smoothstep(0.20f, 0.38f, genLuma - origLuma) * (1.0f - smoothstep(0.14f, 0.36f, origLuma));
    float glassesOcc = clamp(max(max(frameEdgeOcc * 0.90f, lensGlareOcc * 0.92f), sunglassTintOcc * 0.95f), 0.0f, 1.0f);

    // 3. General foreign objects across any part of the face (cups, hands, microphones, phones)
    float featureGuard = clamp(inEyeCore * 0.80f + inMouthCore * 0.65f, 0.0f, 0.85f);
    float generalObjOcc = clamp(
        (nonSkinScore * 0.95f + smoothstep(2.6f, 4.2f, abs(dL)) * 0.45f * smoothstep(0.08f, 0.20f, gradMag))
        * (1.0f - featureGuard),
        0.0f, 1.0f
    );

    // 4. Full-face Hair Occlusion (forehead bangs + side temples)
    float hairOcc = 0.0f;
    if (p.hairProtectEnabled > 0.5f) {
        float topZone = 1.0f - smoothstep(0.32f, 0.45f, ny);
        float sideZone = max(1.0f - smoothstep(0.14f, 0.26f, nx), smoothstep(0.74f, 0.86f, nx));
        float hairRegion = clamp(max(topZone, sideZone * 0.85f), 0.0f, 1.0f);
        hairOcc = hairRegion * clamp((genLuma - origLuma - 0.12f) * 3.8f, 0.0f, 1.0f) * (1.0f - inEyeCore * 0.85f);
    }

    // 5. Extreme Profile (60°-90° Yaw) Far-Side Silhouette Protection (prevents far cheek bleeding onto background/ear)
    float absYaw = abs(p.yawNorm);
    float profileOcc = 0.0f;
    if (absYaw > 0.48f) {
        float yawStrength = smoothstep(0.48f, 1.05f, absYaw);
        // If yawNorm > 0 (turned right), protect far-right edge (nx > 0.72); if < 0, protect far-left edge (nx < 0.28)
        float farEdge = (p.yawNorm > 0.0f) ? smoothstep(0.68f, 0.88f, nx) : (1.0f - smoothstep(0.12f, 0.32f, nx));
        profileOcc = farEdge * yawStrength * 0.92f;
    }

    float occ = clamp(max(max(maskScarfOcc, glassesOcc), max(max(generalObjOcc, hairOcc), profileOcc)), 0.0f, 1.0f);
    rawVisMask[idx] = m * (1.0f - occ);
}

/// Stage 2 GPU Kernel: Edge-Preserving Joint-Bilateral Mask Refinement (5x5 guided by orig luminance).
/// Keeps crisp boundaries around glasses frames, masks, scarves, hair, and hands with zero halo.
kernel void smoothOcclusionMaskKernel(
    device const float* origPlanar [[buffer(0)]],
    device const float* rawVisMask [[buffer(1)]],
    device float* smoothVisMask    [[buffer(2)]],
    constant FacePostParams& p     [[buffer(3)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    if (gid.x >= p.size || gid.y >= p.size) return;
    uint plane = p.size * p.size;
    uint idx = gid.y * p.size + gid.x;

    if (p.occlusionEnabled < 0.5f) {
        smoothVisMask[idx] = rawVisMask[idx];
        return;
    }

    float centerL = dot(loadRGB(origPlanar, plane, idx), float3(0.299f, 0.587f, 0.114f));
    float wSum = 0.0f;
    float vSum = 0.0f;
    int s = int(p.size);

    for (int dy = -2; dy <= 2; ++dy) {
        int ny = clamp(int(gid.y) + dy, 0, s - 1);
        for (int dx = -2; dx <= 2; ++dx) {
            int nx = clamp(int(gid.x) + dx, 0, s - 1);
            uint nIdx = uint(ny * s + nx);
            float nL = dot(loadRGB(origPlanar, plane, nIdx), float3(0.299f, 0.587f, 0.114f));
            float spatialW = exp(-float(dx * dx + dy * dy) / 4.5f);
            float nx_s = (float(gid.x) + 0.5f) / float(p.size);
            float ny_s = (float(gid.y) + 0.5f) / float(p.size);
            bool onJawBorder = (ny_s > 0.66f || nx_s < 0.20f || nx_s > 0.80f);
            float rangeSigma = onJawBorder ? 0.0042f : 0.0080f;
            float rangeW   = exp(-((nL - centerL) * (nL - centerL)) / rangeSigma);
            float w = spatialW * rangeW;
            wSum += w;
            vSum += rawVisMask[nIdx] * w;
        }
    }
    smoothVisMask[idx] = (wSum > 1e-5f) ? clamp(vSum / wSum, 0.0f, 1.0f) : rawVisMask[idx];
}

/// Stage 3 GPU Kernel: Dense Per-Pixel CIE LAB Color Match + Directional Shading Match +
/// Contrast Adaptive Sharpening (CAS) + High-Frequency Film Grain.
/// Stage 0 GPU Kernel: Clean Pre-Warp for Safe Face Proportion Scaling & Eyebrow Vertical Lock.
/// Runs BEFORE denoise/CAS so neighbor taps in facePostProcessKernel are 100% coordinate-aligned (zero double-edge ghosting!).
kernel void warpFaceGeometryKernel(
    device const float* genInPlanar [[buffer(0)]],
    device const float* maskBuf     [[buffer(1)]],
    device float* genWarpedPlanar   [[buffer(2)]],
    constant FacePostParams& p      [[buffer(3)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    if (gid.x >= p.size || gid.y >= p.size) return;
    uint plane = p.size * p.size;
    uint idx = gid.y * p.size + gid.x;
    float m = maskBuf[idx];

    float2 pxUV = float2((float(gid.x) + 0.5f) / float(p.size), (float(gid.y) + 0.5f) / float(p.size));
    float2 sampleUV = pxUV;

    float wScale = clamp(p.faceWidthScale, 0.88f, 1.12f);
    float hScale = clamp(p.faceHeightScale, 0.88f, 1.12f);
    if (abs(wScale - 1.0f) > 0.002f || abs(hScale - 1.0f) > 0.002f) {
        float2 pivot = float2(0.50f, 0.48f);
        float2 rel = pxUV - pivot;
        float rad = length(float2(rel.x / 0.36f, rel.y / 0.42f));
        float safeT = (1.0f - smoothstep(0.62f, 1.05f, rad)) * m;
        float effW = mix(1.0f, wScale, safeT);
        float effH = mix(1.0f, hScale, safeT);
        sampleUV = pivot + float2(rel.x / effW, rel.y / effH);
    }

    float dBrowL = length(float2((pxUV.x - 0.355f) / 0.115f, (pxUV.y - 0.305f) / 0.052f));
    float dBrowR = length(float2((pxUV.x - 0.645f) / 0.115f, (pxUV.y - 0.305f) / 0.052f));
    float wBrowL = (1.0f - smoothstep(0.45f, 1.15f, dBrowL)) * m;
    float wBrowR = (1.0f - smoothstep(0.45f, 1.15f, dBrowR)) * m;
    sampleUV.y -= (wBrowL * clamp(p.leftBrowDeltaY, -0.042f, 0.042f) + wBrowR * clamp(p.rightBrowDeltaY, -0.042f, 0.042f));

    float3 c = (length(sampleUV - pxUV) > 0.0005f)
        ? samplePlanarBilinear(genInPlanar, p.size, sampleUV)
        : loadRGB(genInPlanar, plane, idx);

    genWarpedPlanar[idx] = c.r;
    genWarpedPlanar[plane + idx] = c.g;
    genWarpedPlanar[2 * plane + idx] = c.b;
}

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

    float3 orig = loadRGB(origPlanar, plane, idx);
    float3 gen  = loadRGB(genPlanar,  plane, idx);
    float m = maskBuf[idx];

    // 1a. Edge-Preserving 3x3 Bilateral Anti-Noise Denoise (removes 128x128 blockiness without blurring eyes/lips)
    if (gid.x > 0 && gid.y > 0 && gid.x + 1 < p.size && gid.y + 1 < p.size) {
        float3 bSum = gen * 1.4f;
        float wSum = 1.4f;
        int s = int(p.size);
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                uint nIdx = uint((int(gid.y) + dy) * s + (int(gid.x) + dx));
                float3 nc = loadRGB(genPlanar, plane, nIdx);
                float3 diff = nc - gen;
                float dist2 = dot(diff, diff);
                float rw = exp(-dist2 / 0.0022f);
                float sw = (dx == 0 || dy == 0) ? 0.85f : 0.60f;
                float w = rw * sw;
                bSum += nc * w;
                wSum += w;
            }
        }
        gen = clamp(bSum / max(wSum, 1e-5f), 0.0f, 1.0f);
    }

    // 1b. Contrast Adaptive Sharpening (CAS) on clean denoised dense pixels (crisp eyes/lips, zero noise amplification)
    if (p.sharpenAmount > 0.01f && gid.x > 0 && gid.y > 0 && gid.x + 1 < p.size && gid.y + 1 < p.size) {
        uint iL = idx - 1, iR = idx + 1, iU = idx - p.size, iD = idx + p.size;
        float3 cL = loadRGB(genPlanar, plane, iL);
        float3 cR = loadRGB(genPlanar, plane, iR);
        float3 cU = loadRGB(genPlanar, plane, iU);
        float3 cD = loadRGB(genPlanar, plane, iD);
        float3 mn = min(gen, min(min(cL, cR), min(cU, cD)));
        float3 mx = max(gen, max(max(cL, cR), max(cU, cD)));
        float3 amp = sqrt(clamp(min(mn, 1.0f - mx) / max(mx, float3(1e-4f)), 0.0f, 1.0f));
        // Boost crisp micro-contrast strictly inside eyes/lashes/brows for ultra-HD realism
        float2 cUV = float2((float(gid.x) + 0.5f) / float(p.size), (float(gid.y) + 0.5f) / float(p.size));
        float eyeBoost = max(1.0f - smoothstep(0.45f, 1.10f, length(float2((cUV.x - 0.362f) / 0.095f, (cUV.y - 0.395f) / 0.060f))),
                             1.0f - smoothstep(0.45f, 1.10f, length(float2((cUV.x - 0.637f) / 0.095f, (cUV.y - 0.395f) / 0.060f))));
        float localSharp = p.sharpenAmount * (0.24f + 0.14f * eyeBoost);
        float3 w = -amp * localSharp;
        gen = clamp((gen + (cL + cR + cU + cD) * w) / (1.0f + 4.0f * w), 0.0f, 1.0f);
    }

    // 2. Occlusion-Safe CIE LAB Skin Color & Directional Illumination Transfer (tight safe clamps = zero color blowout)
    if (p.colorMatchEnabled > 0.5f && m > 0.005f) {
        float3 lab = rgbToLab(gen);
        // Tight anti-bleed LAB transfer: luminance matches video lighting, chrominance strictly guarded against color spill
        float3 ratio = clamp(p.origLabStd / max(p.genLabStd, float3(1e-3f)), float3(0.82f, 0.84f, 0.84f), float3(1.20f, 1.16f, 1.16f));
        float3 deltaMean = clamp(p.origLabMean - p.genLabMean, float3(-26.0f, -15.0f, -15.0f), float3(26.0f, 15.0f, 15.0f));
        float3 matchedLab = (lab - p.genLabMean) * ratio + (p.genLabMean + deltaMean);
        matchedLab.x = clamp(matchedLab.x, 5.0f, 96.0f);
        matchedLab.y = clamp(matchedLab.y, -22.0f, 44.0f);
        matchedLab.z = clamp(matchedLab.z, -18.0f, 48.0f);

        // Subtle local shading match (preserves directional light/shadow across head angles)
        if (p.shadingMatchAmount > 0.01f && gid.x > 2 && gid.y > 2 && gid.x + 2 < p.size && gid.y + 2 < p.size) {
            uint off2 = 2 * p.size;
            float3 oLow = (loadRGB(origPlanar, plane, idx - 2) + loadRGB(origPlanar, plane, idx + 2)
                         + loadRGB(origPlanar, plane, idx - off2) + loadRGB(origPlanar, plane, idx + off2)) * 0.25f;
            float3 gLow = (loadRGB(genPlanar,  plane, idx - 2) + loadRGB(genPlanar,  plane, idx + 2)
                         + loadRGB(genPlanar,  plane, idx - off2) + loadRGB(genPlanar,  plane, idx + off2)) * 0.25f;
            float oLowL = rgbToLab(oLow).x;
            float gLowL = rgbToLab(gLow).x;
            float shadeDelta = clamp((oLowL - p.origLabMean.x) - (gLowL - p.genLabMean.x), -14.0f, 14.0f);
            matchedLab.x = clamp(matchedLab.x + shadeDelta * p.shadingMatchAmount * m, 0.0f, 100.0f);

            // 2b. Nasolabial Fold ("Rãnh cười") & Micro-Expression Pure-L* Relief Transfer (zero chroma bleed!)
            if (p.expressionReliefEnabled > 0.5f) {
                float2 uv = float2((float(gid.x) + 0.5f) / float(p.size), (float(gid.y) + 0.5f) / float(p.size));
                // Anatomical left/right nasolabial folds (wings of nose -> mouth corners) in InsightFace 128 space
                float dNasoL = distToSegment(uv, float2(0.415f, 0.565f), float2(0.325f, 0.745f));
                float dNasoR = distToSegment(uv, float2(0.585f, 0.565f), float2(0.675f, 0.745f));
                float nasoW  = max(1.0f - smoothstep(0.015f, 0.068f, dNasoL),
                                   1.0f - smoothstep(0.015f, 0.068f, dNasoR));
                // Under-eye smile creases & crow's feet (eye corners)
                float dEyeCreaseL = length(float2((uv.x - 0.335f) / 0.095f, (uv.y - 0.445f) / 0.045f));
                float dEyeCreaseR = length(float2((uv.x - 0.665f) / 0.095f, (uv.y - 0.445f) / 0.045f));
                float eyeCreaseW  = max(1.0f - smoothstep(0.40f, 1.05f, dEyeCreaseL),
                                        1.0f - smoothstep(0.40f, 1.05f, dEyeCreaseR));

                // Forehead dynamic wrinkle band (triggered by eyebrow lift / frown)
                float dForehead = length(float2((uv.x - 0.500f) / 0.240f, (uv.y - 0.220f) / 0.075f));
                float foreheadW = (1.0f - smoothstep(0.45f, 1.05f, dForehead)) * (0.25f + 0.75f * clamp(p.browLift, 0.0f, 1.0f));

                float smileBoost = 0.35f + 0.65f * clamp(p.smileIntensity, 0.0f, 1.0f);
                float squintBoost = max(p.smileIntensity, 1.0f - clamp(p.eyeOpenRatio, 0.0f, 1.0f));
                // Eyebrow hair-ridge luminance anchor (eliminates double-brow ghosting during frowns/raised brows)
                float browZoneW = max(1.0f - smoothstep(0.45f, 1.05f, length(float2((uv.x - 0.355f) / 0.105f, (uv.y - 0.308f) / 0.042f))),
                                      1.0f - smoothstep(0.45f, 1.05f, length(float2((uv.x - 0.645f) / 0.105f, (uv.y - 0.308f) / 0.042f))));
                // Philtrum, mouth-corner dimples & subtle lower-lip expression anchor
                float dLipCorners = min(length(uv - float2(0.355f, 0.722f)), length(uv - float2(0.645f, 0.722f)));
                float lipCornerW = (1.0f - smoothstep(0.015f, 0.060f, dLipCorners)) * (0.45f + 0.55f * max(p.smileIntensity, p.mouthOpenRatio));
                float exprZoneW = clamp(max(max(nasoW * smileBoost, eyeCreaseW * (0.30f + 0.58f * squintBoost)),
                                            max(max(foreheadW * 0.65f, browZoneW * 0.72f), lipCornerW * 0.80f)), 0.0f, 1.0f);

                if (exprZoneW > 0.01f) {
                    float origL = rgbToLab(orig).x;
                    float genL  = rgbToLab(gen).x;
                    float origDetailL = origL - oLowL;
                    float genDetailL  = genL - gLowL;
                    float reliefDelta = clamp(origDetailL - genDetailL, -9.5f, 9.5f);
                    matchedLab.x = clamp(matchedLab.x + reliefDelta * (0.58f * exprZoneW * m), 4.0f, 97.0f);
                }
            }
            // 2c. 3D VFX Realism: Eye Catchlight Preservation + T-Zone Specular Sheen + Subsurface Scattering (SSS)
            if (p.vfxRealismEnabled > 0.5f) {
                float2 uv = float2((float(gid.x) + 0.5f) / float(p.size), (float(gid.y) + 0.5f) / float(p.size));
                float3 origLabPx = rgbToLab(orig);

                // (i) Corneal Eye Catchlight & Tear-line Preservation (transfers real specular reflection from video eyes)
                float dEyeL = length(float2((uv.x - 0.362f) / 0.075f, (uv.y - 0.404f) / 0.042f));
                float dEyeR = length(float2((uv.x - 0.637f) / 0.075f, (uv.y - 0.402f) / 0.042f));
                float inEye = max(1.0f - smoothstep(0.55f, 1.05f, dEyeL), 1.0f - smoothstep(0.55f, 1.05f, dEyeR));
                if (inEye > 0.02f && origLabPx.x > 74.0f && origLabPx.x > matchedLab.x + 8.0f) {
                    float catchW = clamp((origLabPx.x - 74.0f) / 20.0f, 0.0f, 1.0f) * inEye;
                    matchedLab.x = mix(matchedLab.x, origLabPx.x, catchW * 0.78f);
                }

                // (ii) T-Zone Specular / Roughness Sheen Transfer (nose bridge, cheekbones, forehead center)
                float dNoseBridge = length(float2((uv.x - 0.500f) / 0.055f, (uv.y - 0.490f) / 0.115f));
                float tZoneW = 1.0f - smoothstep(0.50f, 1.15f, dNoseBridge);
                float origSpec = max(0.0f, origLabPx.x - oLowL - 4.5f);
                if (tZoneW > 0.02f && origSpec > 0.1f) {
                    matchedLab.x = clamp(matchedLab.x + origSpec * (0.42f * tZoneW * m), 4.0f, 98.0f);
                }

                // (iii) Warm Subsurface Scattering (SSS) glow on backlit nostril wings & cheek borders
                float dWings = min(length(uv - float2(0.435f, 0.575f)), length(uv - float2(0.565f, 0.575f)));
                float sssZone = max(1.0f - smoothstep(0.02f, 0.075f, dWings), clamp((1.0f - m) * 1.4f, 0.0f, 0.6f));
                float warmBacklight = clamp((origLabPx.y - p.origLabMean.y - 3.5f) / 14.0f, 0.0f, 1.0f);
                matchedLab.y = clamp(matchedLab.y + warmBacklight * sssZone * 3.8f, -22.0f, 46.0f);
            }
        }
        gen = labToRgb(matchedLab);
    }

    // 2d. Directional Motion Blur Matching (matches real video camera motion blur on fast head turns)
    if (p.vfxRealismEnabled > 0.5f) {
        float2 vel = float2(p.motionBlurX, p.motionBlurY);
        float speed = length(vel);
        if (speed > 0.85f && gid.x > 3 && gid.y > 3 && gid.x + 4 < p.size && gid.y + 4 < p.size) {
            float2 stepV = vel * (min(speed, 4.5f) / speed) * 0.45f;
            int s = int(p.size);
            float3 mbSum = gen * 0.40f;
            float mbW = 0.40f;
            for (int k = -2; k <= 2; ++k) {
                if (k == 0) continue;
                int sx = clamp(int(round(float(gid.x) + stepV.x * float(k))), 0, s - 1);
                int sy = clamp(int(round(float(gid.y) + stepV.y * float(k))), 0, s - 1);
                float wk = (abs(k) == 1) ? 0.20f : 0.10f;
                mbSum += loadRGB(genPlanar, plane, uint(sy * s + sx)) * wk;
                mbW += wk;
            }
            float mbMix = clamp((speed - 0.85f) / 3.0f, 0.0f, 0.55f);
            gen = mix(gen, mbSum / mbW, mbMix);
        }
    }

    // 3. Frequency-Separation Film Grain / Skin Micro-Texture Injection
    if (p.grainAmount > 0.01f && gid.x > 0 && gid.y > 0 && gid.x + 1 < p.size && gid.y + 1 < p.size) {
        uint iL = idx - 1, iR = idx + 1, iU = idx - p.size, iD = idx + p.size;
        float3 oBlur = (loadRGB(origPlanar, plane, iL) + loadRGB(origPlanar, plane, iR)
                      + loadRGB(origPlanar, plane, iU) + loadRGB(origPlanar, plane, iD)) * 0.25f;
        float3 highFreq = orig - oBlur;
        gen = clamp(gen + highFreq * (p.grainAmount * m), 0.0f, 1.0f);
    }

    // 4. Single-Pass 2-Band Seamless Fusion (Poisson-style low-frequency ambient border match, ZERO double-alpha ghosting!)
    if (m > 0.005f && gid.x > 2 && gid.y > 2 && gid.x + 3 < p.size && gid.y + 3 < p.size) {
        float2 uv = float2((float(gid.x) + 0.5f) / float(p.size), (float(gid.y) + 0.5f) / float(p.size));
        float partW = anatomicalPartWeight(uv);
        uint off2 = 2 * p.size;
        float3 oLow = (loadRGB(origPlanar, plane, idx - 2) + loadRGB(origPlanar, plane, idx + 2)
                     + loadRGB(origPlanar, plane, idx - off2) + loadRGB(origPlanar, plane, idx + off2)) * 0.25f;
        float3 gLow = (loadRGB(genPlanar,  plane, idx - 2) + loadRGB(genPlanar,  plane, idx + 2)
                     + loadRGB(genPlanar,  plane, idx - off2) + loadRGB(genPlanar,  plane, idx + off2)) * 0.25f;
        // Blend only low-frequency ambient shading at outer cheeks/jaw/forehead while keeping crisp sculpted organs
        float borderBand = clamp((1.0f - partW) * 0.65f, 0.0f, 0.50f);
        gen = clamp(gen + (oLow - gLow) * (borderBand * 0.48f), 0.0f, 1.0f);
    }

    outPlanar[idx] = gen.r;
    outPlanar[plane + idx] = gen.g;
    outPlanar[2 * plane + idx] = gen.b;
}
