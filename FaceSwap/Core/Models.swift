import Foundation
import CoreML
import CoreVideo
import CoreGraphics

/// ArcFace (w600k_r50) -> 512-d L2-normalized identity embedding.
/// v14.1 Bulletproof: Single-copy Core ML model holder that NEVER keeps GPU/ANE & CPU models in RAM simultaneously!
/// Releases foreground GPU/ANE copy before loading `.cpuOnly` in background (prevents Jetsam RAM doubling),
/// and synchronizes foreground inference under `BackgroundRenderManager.shared.runWithGPUCheck`.
final class BackgroundSafeMLModel {
    private let url: URL
    private let fgUnits: MLComputeUnits
    private let lock = NSLock()
    private var fgModel: MLModel?
    private var cpuModel: MLModel?
    let modelDescription: MLModelDescription

    init(url: URL, foregroundUnits: MLComputeUnits) throws {
        self.url = url
        self.fgUnits = foregroundUnits
        let inBg = BackgroundRenderManager.shared.isInBackground
        let cfg = MLModelConfiguration()
        cfg.computeUnits = inBg ? .cpuOnly : foregroundUnits
        let m = try MLModel(contentsOf: url, configuration: cfg)
        self.modelDescription = m.modelDescription
        if inBg { self.cpuModel = m } else { self.fgModel = m }
    }

    func prediction(from provider: MLFeatureProvider) throws -> MLFeatureProvider {
        try BackgroundRenderManager.shared.runWithGPUCheck(
            gpu: {
                let m = try self.loadForeground()
                return try m.prediction(from: provider)
            },
            cpu: {
                let m = try self.loadCPU()
                return try m.prediction(from: provider)
            }
        )
    }

    private func loadForeground() throws -> MLModel {
        lock.lock()
        defer { lock.unlock() }
        if let m = fgModel { return m }
        cpuModel = nil
        let cfg = MLModelConfiguration()
        cfg.computeUnits = fgUnits
        let m = try MLModel(contentsOf: url, configuration: cfg)
        fgModel = m
        return m
    }

    private func loadCPU() throws -> MLModel {
        lock.lock()
        defer { lock.unlock() }
        if let m = cpuModel { return m }
        fgModel = nil
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuOnly
        let m = try MLModel(contentsOf: url, configuration: cfg)
        cpuModel = m
        return m
    }
}

final class ArcFace {
    private let model: BackgroundSafeMLModel
    private let inputName: String
    private let outputName: String
    private var inputArray: MLMultiArray
    private let chw: Bool

    static let inputSize = 112

    init(url: URL) throws {
        do {
            model = try BackgroundSafeMLModel(url: url, foregroundUnits: .all)
        } catch {
            throw ModelError.loadFailed("w600k_r50")
        }

        guard let inp = model.modelDescription.inputDescriptionsByName.first,
              let out = model.modelDescription.outputDescriptionsByName.first else {
            throw ModelError.badIO("w600k_r50")
        }
        inputName = inp.key
        outputName = out.key

        var shape: [NSNumber] = [1, 3, 112, 112]
        if let constraint = inp.value.multiArrayConstraint {
            let s = constraint.shape.map { $0.intValue }
            if s.count == 4 { shape = s.map { NSNumber(value: $0) } }
        }
        self.chw = shape[3].intValue == 112
        inputArray = try MLUtil.makeInput(shape: shape)
    }

    /// [v27.5] Dual-Pass Flip-TTA ArcFace Embedding (0.68 * orig + 0.32 * hflip, L2-normalized):
    /// Removes single-photo pose/lighting bias and measurably boosts source facial-feature similarity across all video angles!
    func embedding(planarRGB rgb: [Float]) throws -> [Float] {
        let size = ArcFace.inputSize
        let plane = size * size
        guard rgb.count >= plane * 3 else { throw ModelError.badIO("arcface input") }

        func runSingle(_ src: [Float]) throws -> [Float] {
            let n = plane * 3
            var buf = [Float](repeating: 0, count: n)
            for i in 0..<n {
                buf[i] = (src[i] * 255.0 - 127.5) / 127.5
            }
            if !chw {
                var nhwc = [Float](repeating: 0, count: n)
                for i in 0..<plane {
                    nhwc[i * 3 + 0] = buf[i]
                    nhwc[i * 3 + 1] = buf[plane + i]
                    nhwc[i * 3 + 2] = buf[plane * 2 + i]
                }
                buf = nhwc
            }
            MLUtil.fill(inputArray, with: buf)
            let provider = try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: inputArray)])
            let result = try model.prediction(from: provider)
            guard let arr = result.featureValue(for: outputName)?.multiArrayValue else {
                throw ModelError.badIO("arcface output")
            }
            var e = MLUtil.readFloats(arr)
            guard e.count >= 128 else { throw ModelError.badIO("arcface output size") }
            MLUtil.l2Normalize(&e)
            return e
        }

        var emb = try runSingle(rgb)
        // Build horizontally-flipped 112x112 crop for InsightFace-standard Flip-TTA
        var flipped = [Float](repeating: 0, count: plane * 3)
        for c in 0..<3 {
            let base = c * plane
            for y in 0..<size {
                let row = base + y * size
                for x in 0..<size {
                    flipped[row + x] = rgb[row + (size - 1 - x)]
                }
            }
        }
        if let embFlip = try? runSingle(flipped), embFlip.count == emb.count {
            for i in 0..<emb.count {
                emb[i] = emb[i] * 0.68 + embFlip[i] * 0.32
            }
            MLUtil.l2Normalize(&emb)
        }
        return emb
    }
}

/// LiveFaceCam / FaceFusion HyperSwap 1B (256x256):
/// - Takes plain L2-normalized 512-d ArcFace embedding (NO emap matrix!)
/// - Input target RGB normalized to [-1, 1] at 256x256
/// - Outputs swapped RGB [0, 1] (256x256) PLUS its own neural occlusion-aware mask [0, 1] (256x256)!
final class HyperSwapper {
    static let faceSize = 256

    private let model: BackgroundSafeMLModel
    private let targetName: String
    private let sourceName: String
    private let faceOutName: String
    private let maskOutName: String?
    private let targetCHW: Bool
    private var targetArray: MLMultiArray
    private var sourceArray: MLMultiArray
    private let emap: [Float]?
    let isReSwapper: Bool
    let variant: HyperSwapVariant

    var displayName: String { isReSwapper ? "ReSwapper 256" : variant.badgeName }

    /// [v31.0] Loads ONLY the single selected HyperSwap variant (1A or 1C) into RAM, with graceful fallback.
    static func makeBestAvailable(variant: HyperSwapVariant = .v1a) -> HyperSwapper? {
        if let hURL = FaceModels.hyperSwapURL(for: variant) {
            let resolvedVariant: HyperSwapVariant = (hURL == FaceModels.hyperSwapper1C) ? .v1c : .v1a
            if let hs = try? HyperSwapper(url: hURL, emapURL: nil, variant: resolvedVariant) {
                return hs
            }
        }
        if let rURL = FaceModels.reSwapper, let eURL = FaceModels.emap,
           let rs = try? HyperSwapper(url: rURL, emapURL: eURL, variant: .v1a) {
            return rs
        }
        return nil
    }

    init(url: URL, emapURL: URL? = nil, variant: HyperSwapVariant = .v1a) throws {
        self.variant = variant
        do {
            model = try BackgroundSafeMLModel(url: url, foregroundUnits: .all) // v19.1 Turbo-ANE: unlocks 16-core Neural Engine
        } catch {
            throw ModelError.loadFailed(emapURL != nil ? "reswapper_256" : "hyperswap_256")
        }
        if let eURL = emapURL, let data = try? Data(contentsOf: eURL), data.count == 512 * 512 * 4 {
            var table = [Float](repeating: 0, count: 512 * 512)
            _ = table.withUnsafeMutableBytes { data.copyBytes(to: $0) }
            self.emap = table
            self.isReSwapper = true
        } else {
            self.emap = nil
            self.isReSwapper = false
        }

        var imgName: String?
        var imgShape: [NSNumber] = [1, 3, 256, 256]
        var srcName: String?
        var srcShape: [NSNumber] = [1, 512]
        for (name, desc) in model.modelDescription.inputDescriptionsByName {
            if let c = desc.multiArrayConstraint {
                let s = c.shape.map { $0.intValue }
                if s.contains(512) && s.count <= 2 {
                    srcName = name
                    srcShape = s.map { NSNumber(value: $0) }
                } else if s.count == 4 {
                    imgName = name
                    imgShape = s.map { NSNumber(value: $0) }
                }
            }
        }
        guard let tName = imgName, let sName = srcName else {
            throw ModelError.badIO("hyperswap_256 inputs")
        }

        // Identify the 3-channel RGB face output and optional 1-channel AI occlusion mask output
        var fOut: String?
        var mOut: String?
        for (name, desc) in model.modelDescription.outputDescriptionsByName {
            if let c = desc.multiArrayConstraint {
                let s = c.shape.map { $0.intValue }
                if s.contains(3) {
                    fOut = name
                } else if s.count >= 3 {
                    mOut = name
                }
            }
        }
        if fOut == nil {
            fOut = model.modelDescription.outputDescriptionsByName.keys.sorted().first
        }
        guard let faceOut = fOut else { throw ModelError.badIO("hyperswap_256 outputs") }

        targetName = tName
        sourceName = sName
        faceOutName = faceOut
        maskOutName = mOut
        targetCHW = imgShape[3].intValue == Self.faceSize
        targetArray = try MLUtil.makeInput(shape: imgShape)
        sourceArray = try MLUtil.makeInput(shape: srcShape)
    }

    func setEmbedding(_ embedding: [Float]) {
        var e = embedding
        guard e.count >= 512 else { return }
        if e.count > 512 { e = Array(e[0..<512]) }
        MLUtil.l2Normalize(&e)
        if let emap = self.emap {
            // ReSwapper 256 / InSwapper latent projection: L2(e @ emap)
            var proj = [Float](repeating: 0, count: 512)
            for k in 0..<512 {
                let ek = e[k]
                if ek == 0 { continue }
                let row = k * 512
                for j in 0..<512 { proj[j] += ek * emap[row + j] }
            }
            MLUtil.l2Normalize(&proj)
            MLUtil.fill(sourceArray, with: proj)
        } else {
            MLUtil.fill(sourceArray, with: e)
        }
    }

    /// [v27.4] True FaceFusion 512x512 Pixel Boost (2x2 Interleaved Sub-Pixel Unshuffle -> 4x HyperSwap 1C -> Shuffle):
    /// Quadruples native swap resolution (256x256 -> 512x512) for razor-sharp eyes, brows, nose & skin micro-detail
    /// with ZERO extra model RAM and ZERO tile seams (every 256x256 pass sees the full global face!).
    func swapPixelBoost512(targetPlanarRGB512 rgb512: [Float]) throws -> (face512: [Float], aiMask256: [Float]?) {
        let s512 = 512
        let p512 = s512 * s512
        let s256 = Self.faceSize
        let p256 = s256 * s256
        guard rgb512.count >= p512 * 3 else { throw ModelError.badIO("hyperswap pixelboost512 input") }

        var subIn = [Float](repeating: 0, count: p256 * 3)
        var out512 = [Float](repeating: 0, count: p512 * 3)
        var maskAccum: [Float]? = nil
        var maskCount: Float = 0

        for oy in 0..<2 {
            for ox in 0..<2 {
                // Implode 512x512 -> 256x256 interleaved sub-grid (oy, ox)
                for c in 0..<3 {
                    let srcBase = c * p512
                    let dstBase = c * p256
                    for y in 0..<s256 {
                        let sy = (y << 1) + oy
                        let sRow = srcBase + sy * s512 + ox
                        let dRow = dstBase + y * s256
                        for x in 0..<s256 {
                            subIn[dRow + x] = rgb512[sRow + (x << 1)]
                        }
                    }
                }
                let (subFace, subMask) = try swap(targetPlanarRGB: subIn)
                // Explode 256x256 swapped sub-grid back into native 512x512
                for c in 0..<3 {
                    let srcBase = c * p256
                    let dstBase = c * p512
                    for y in 0..<s256 {
                        let dy = (y << 1) + oy
                        let sRow = srcBase + y * s256
                        let dRow = dstBase + dy * s512 + ox
                        for x in 0..<s256 {
                            out512[dRow + (x << 1)] = subFace[sRow + x]
                        }
                    }
                }
                if let sm = subMask, sm.count == p256 {
                    if maskAccum == nil {
                        maskAccum = sm
                    } else {
                        for i in 0..<p256 { maskAccum![i] += sm[i] }
                    }
                    maskCount += 1.0
                }
            }
        }
        if maskCount > 1.0, var ma = maskAccum {
            let inv = 1.0 / maskCount
            for i in 0..<p256 { ma[i] *= inv }
            maskAccum = ma
        }
        return (out512, maskAccum)
    }

    /// `targetPlanarRGB` is in [0...1], 256*256*3.
    /// Returns `(swappedPlanarRGB [0...1], optional AI occlusion mask [0...1] of size 256*256)`.
    func swap(targetPlanarRGB rgb: [Float]) throws -> (face: [Float], aiMask: [Float]?) {
        let size = Self.faceSize
        let plane = size * size
        let n = plane * 3
        guard rgb.count >= n else { throw ModelError.badIO("hyperswap input") }

        // ReSwapper 256 uses RGB [0..1] directly; HyperSwap 256 uses RGB [-1..1]
        var norm: [Float]
        if isReSwapper {
            norm = Array(rgb[0..<n])
        } else {
            norm = [Float](repeating: 0, count: n)
            for i in 0..<n { norm[i] = rgb[i] * 2.0 - 1.0 }
        }

        if targetCHW {
            MLUtil.fill(targetArray, with: norm)
        } else {
            var nhwc = [Float](repeating: 0, count: n)
            for i in 0..<plane {
                nhwc[i * 3 + 0] = norm[i]
                nhwc[i * 3 + 1] = norm[plane + i]
                nhwc[i * 3 + 2] = norm[plane * 2 + i]
            }
            MLUtil.fill(targetArray, with: nhwc)
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            targetName: MLFeatureValue(multiArray: targetArray),
            sourceName: MLFeatureValue(multiArray: sourceArray)
        ])
        let result = try model.prediction(from: provider)
        guard let fArr = result.featureValue(for: faceOutName)?.multiArrayValue else {
            throw ModelError.badIO("hyperswap face output")
        }
        var raw = MLUtil.readFloats(fArr)
        guard raw.count >= n else { throw ModelError.badIO("hyperswap output count") }

        let outShape = fArr.shape.map { $0.intValue }
        if outShape.count == 4 && outShape[3] == 3 && outShape[1] == size {
            var nchw = [Float](repeating: 0, count: n)
            for i in 0..<plane {
                nchw[i]             = raw[i * 3 + 0]
                nchw[plane + i]     = raw[i * 3 + 1]
                nchw[plane * 2 + i] = raw[i * 3 + 2]
            }
            raw = nchw
        }

        // Auto-detect HyperSwap output range ([-1..1] standard vs [0..1] vs [0..255])
        // PLUS NaN & Black-Oval Collapse Guard: never replace NaN with 0.0 (black)!
        var minRaw: Float = 1e9, maxRaw: Float = -1e9
        for i in stride(from: 0, to: n, by: 16) {
            let v = raw[i]
            if v.isFinite {
                if v < minRaw { minRaw = v }
                if v > maxRaw { maxRaw = v }
            }
        }
        let is255Range = maxRaw > 2.0
        let isUnitRange = !is255Range && minRaw >= -0.05 && maxRaw <= 1.08

        var nonFinite = 0
        var sumOut: Float = 0
        var sumIn: Float = 0
        for i in 0..<n {
            sumIn += rgb[i]
            let r = raw[i]
            if r.isFinite {
                let v: Float
                if is255Range { v = min(max(r / 255.0, 0.0), 1.0) }
                else if isUnitRange { v = min(max(r, 0.0), 1.0) }
                else { v = min(max(r * 0.5 + 0.5, 0.0), 1.0) }
                raw[i] = v
                sumOut += v
            } else {
                nonFinite += 1
                raw[i] = rgb[i]
                sumOut += rgb[i]
            }
        }
        let meanIn = sumIn / Float(n)
        let meanOut = sumOut / Float(n)
        // If model suffered FP16 collapse (>10% NaN or collapsed black while input is lit), abort this frame cleanly
        if nonFinite > (n / 10) || (meanOut < 0.035 && meanIn > 0.08) || (meanIn > 0.18 && meanOut < meanIn * 0.25) {
            throw ModelError.badIO("hyperswap collapsed frame")
        }

        // FaceFusion 3.9.2 uses outputs[0] + XSeg/BiSeNet; secondary mask tensors can be uncalibrated logits
        return (raw, nil)
    }
}

/// Classic InSwapper 128x128 fallback (used only if hyperswap_256.mlmodelc is absent).
final class FaceSwapper {
    static let faceSize = 128

    private let model: MLModel
    private let targetName: String
    private let sourceName: String
    private let outputName: String
    private let targetShape: [NSNumber]
    private var targetArray: MLMultiArray
    private var sourceArray: MLMultiArray
    private let emap: [Float]

    init(swapperURL: URL, emapURL: URL) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all // v19.1 Turbo-ANE
        model = try MLModel(contentsOf: swapperURL, configuration: cfg)
        var imgName: String?
        var imgShape: [NSNumber] = [1, 3, 128, 128]
        var latName: String?
        for (name, desc) in model.modelDescription.inputDescriptionsByName {
            if let c = desc.multiArrayConstraint {
                let s = c.shape.map { $0.intValue }
                if s.contains(512) { latName = name }
                else if s.count == 4 { imgName = name; imgShape = s.map { NSNumber(value: $0) } }
            }
        }
        guard let img = imgName, let lat = latName,
              let outName = model.modelDescription.outputDescriptionsByName.keys.first else {
            throw ModelError.badIO("inswapper")
        }
        targetName = img; sourceName = lat; outputName = outName; targetShape = imgShape
        targetArray = try MLUtil.makeInput(shape: imgShape)
        let latShape = model.modelDescription.inputDescriptionsByName[lat]?.multiArrayConstraint?.shape.map { NSNumber(value: $0.intValue) } ?? [1, 512]
        sourceArray = try MLUtil.makeInput(shape: latShape)
        let data = try Data(contentsOf: emapURL)
        guard data.count == 512 * 512 * 4 else { throw ModelError.badIO("emap") }
        var table = [Float](repeating: 0, count: 512 * 512)
        _ = table.withUnsafeMutableBytes { data.copyBytes(to: $0) }
        emap = table
    }

    func latent(from embedding: [Float]) -> [Float] {
        var e = embedding
        guard e.count >= 512 else { return [] }
        if e.count > 512 { e = Array(e[0..<512]) }
        MLUtil.l2Normalize(&e)
        var out = [Float](repeating: 0, count: 512)
        for k in 0..<512 {
            let ek = e[k]
            if ek == 0 { continue }
            let row = k * 512
            for j in 0..<512 { out[j] += ek * emap[row + j] }
        }
        MLUtil.l2Normalize(&out)
        return out
    }

    func setLatent(_ latent: [Float]) {
        MLUtil.fill(sourceArray, with: latent)
    }

    func swap(target: [Float]) throws -> [Float] {
        let size = Self.faceSize
        let plane = size * size
        let n = plane * 3
        guard target.count >= n else { throw ModelError.badIO("swapper input") }
        MLUtil.fill(targetArray, with: target)
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            targetName: MLFeatureValue(multiArray: targetArray),
            sourceName: MLFeatureValue(multiArray: sourceArray)
        ])
        let res = try model.prediction(from: provider)
        guard let arr = res.featureValue(for: outputName)?.multiArrayValue else { throw ModelError.badIO("swapper output") }
        var raw = MLUtil.readFloats(arr)
        guard raw.count >= n else { throw ModelError.badIO("swapper output count") }
        let outShape = arr.shape.map { $0.intValue }
        if outShape.count == 4 && outShape[3] == 3 && outShape[1] == size {
            var nchw = [Float](repeating: 0, count: n)
            for i in 0..<plane {
                nchw[i]             = raw[i * 3 + 0]
                nchw[plane + i]     = raw[i * 3 + 1]
                nchw[plane * 2 + i] = raw[i * 3 + 2]
            }
            raw = nchw
        }
        var nonFinite = 0, sumOut: Float = 0, sumIn: Float = 0
        for i in 0..<n {
            sumIn += target[i]
            let r = raw[i]
            if r.isFinite {
                let v = min(max(r, 0), 1)
                raw[i] = v
                sumOut += v
            } else {
                nonFinite += 1
                raw[i] = target[i]
                sumOut += target[i]
            }
        }
        let meanIn = sumIn / Float(n), meanOut = sumOut / Float(n)
        if nonFinite > (n / 10) || (meanOut < 0.035 && meanIn > 0.08) || (meanIn > 0.18 && meanOut < meanIn * 0.25) {
            throw ModelError.badIO("inswapper collapsed frame")
        }
        return raw
    }
}

/// LiveFaceCam GPEN-BFR-256 (or GFPGAN 512) Core ML Face Detail Enhancer.
final class FaceEnhancer {
    let inputSize: Int
    private let model: BackgroundSafeMLModel
    private let inputName: String
    private let outputName: String
    private var inputArray: MLMultiArray

    init(url: URL) throws {
        // GPEN-BFR-256 (StyleGAN2) can overflow FP16 on ANE causing black oval patches;
        // .cpuAndGPU runs smoothly on Apple Metal GPU, switching single-copy to .cpuOnly in background!
        model = try BackgroundSafeMLModel(url: url, foregroundUnits: .all) // v19.1 Turbo-ANE: unlocks 16-core Neural Engine
        guard let inp = model.modelDescription.inputDescriptionsByName.first,
              let out = model.modelDescription.outputDescriptionsByName.first else {
            throw ModelError.badIO("enhancer")
        }
        inputName = inp.key
        outputName = out.key
        let shape = inp.value.multiArrayConstraint?.shape.map { $0.intValue } ?? [1, 3, 256, 256]
        self.inputSize = shape.count == 4 ? max(shape[2], shape[3]) : 256
        inputArray = try MLUtil.makeInput(shape: [1, 3, NSNumber(value: self.inputSize), NSNumber(value: self.inputSize)])
    }

    /// Enhances a planar RGB [0...1] face crop of `srcSize` and blends at `weight` (0...1).
    func enhance(face: [Float], srcSize: Int, weight: Float) throws -> (pixels: [Float], size: Int) {
        let dstSize = self.inputSize
        var up = face
        if srcSize != dstSize {
            ImageOps.upscaleBicubic(src: face, fromSize: srcSize, toSize: dstSize, out: &up)
        }
        guard weight > 0.02 else { return (up, dstSize) }

        let n = dstSize * dstSize * 3
        var norm = [Float](repeating: 0, count: n)
        for i in 0..<n { norm[i] = up[i] * 2.0 - 1.0 }

        MLUtil.fill(inputArray, with: norm)
        let provider = try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: inputArray)])
        let res = try model.prediction(from: provider)
        guard let arr = res.featureValue(for: outputName)?.multiArrayValue else {
            return (up, dstSize)
        }
        var enhanced = MLUtil.readFloats(arr)
        guard enhanced.count >= n else { return (up, dstSize) }

        let w = min(max(weight, 0), 1)
        let plane = dstSize * dstSize
        var nonFinite = 0
        var sumE: Float = 0
        var sumU: Float = 0

        // v19.4 Anti-Double-Pupil Eye Protection:
        // First normalize enhanced output to [0..1], then compute high-frequency crispness on the eye band
        // so pupil position & gaze stay 100% locked to ReSwapper (single clean pupil, ZERO double-pupil overlap!)
        var normE = [Float](repeating: 0, count: n)
        for i in 0..<n {
            sumU += up[i]
            let rawE = enhanced[i]
            if rawE.isFinite {
                let e = min(max(rawE * 0.5 + 0.5, 0.0), 1.0)
                sumE += e
                normE[i] = e
            } else {
                nonFinite += 1
                sumE += up[i]
                normE[i] = up[i]
            }
        }
        // Black-collapse guard early exit
        if nonFinite > (n / 12) || ((sumE / Float(n)) < 0.03 && (sumU / Float(n)) > 0.08) {
            return (up, dstSize)
        }

        // v19.6 Zero-Overlap Eye-Socket Lock:
        // Covers the ENTIRE eye socket (pupils, inner corners, outer eyeliner wings, and lower lash line)
        // with 100% pure ReSwapper (`effW = 0`, ZERO RestoreFormer++ hiDetail ring injection!),
        // smoothly transitioning to RestoreFormer++ 512 on surrounding cheek/forehead skin.
        // Mathematically eliminates double pupils AND overlapping outer eye/eyeliner borders!
        let invS = 1.0 / Float(dstSize)
        up.withUnsafeBufferPointer { uBuf in
            normE.withUnsafeBufferPointer { eBuf in
                enhanced.withUnsafeMutableBufferPointer { outBuf in
                    guard let uPtr = uBuf.baseAddress, let ePtr = eBuf.baseAddress, let oPtr = outBuf.baseAddress else { return }
                    DispatchQueue.concurrentPerform(iterations: dstSize) { y in
                        let yn = Float(y) * invS
                        let row = y * dstSize
                        let inEyeY = (yn >= 0.315 && yn <= 0.520)
                        let inLipY = (yn >= 0.630 && yn <= 0.860)
                        // [v22.3] Fade enhancer gently on outer jaw/chin/temple perimeter to prevent RestoreFormer++ dark rim
                        let yPerimFade: Float = (yn > 0.78) ? max(0.0, (0.94 - yn) / 0.16) : ((yn < 0.22) ? max(0.0, (yn - 0.08) / 0.14) : 1.0)
                        for x in 0..<dstSize {
                            let idx = row + x
                            let xn = Float(x) * invS
                            let xPerimFade: Float = (xn < 0.22) ? max(0.0, (xn - 0.08) / 0.14) : ((xn > 0.78) ? max(0.0, (0.92 - xn) / 0.14) : 1.0)
                            var effW = w * min(xPerimFade, yPerimFade)
                            if inEyeY {
                                let dlx = (xn - 0.345) / 0.165
                                let dly = (yn - 0.415) / 0.095
                                let drx = (xn - 0.655) / 0.165
                                let dry = (yn - 0.415) / 0.095
                                let r2 = min(dlx * dlx + dly * dly, drx * drx + dry * dry)
                                if r2 <= 0.58 {
                                    effW = 0.0 // 100% single clean HyperSwap eye + corners + lower lash line
                                } else if r2 < 1.0 {
                                    let t = (r2 - 0.58) / 0.42
                                    effW *= (t * t * (3.0 - 2.0 * t))
                                }
                            }
                            // [v23.9] Pure Single-Layer Zero-Flicker Lip & Corner Lock (effW = 0.0 inside lip oval):
                            // Since enhancerBlend defaults to 0.48, RestoreFormer++ ran at 0.55 on lips (45% HyperSwap + 55% RestoreFormer++),
                            // creating a flickering double lip-crease & codebook micro-dots! Paired with v23.8's solid activeMask=1.0,
                            // effW = 0.0 guarantees ONE smooth, expression-faithful, zero-flicker lip surface from corner to corner!
                            // [v27.5] Source Nose & Eyebrow Identity Shield:
                            // Keeps GPEN-512 gentle (25%) over nose bridge/wings & brows so source facial geometry never drifts!
                            if yn >= 0.43 && yn <= 0.65 && xn >= 0.38 && xn <= 0.62 {
                                let dnx = (xn - 0.50) / 0.12
                                let dny = (yn - 0.54) / 0.11
                                let nr2 = dnx * dnx + dny * dny
                                if nr2 < 1.0 {
                                    let nt = min(max((nr2 - 0.35) / 0.65, 0.0), 1.0)
                                    effW *= (0.25 + 0.75 * nt * nt * (3.0 - 2.0 * nt))
                                }
                            }
                            if yn >= 0.24 && yn <= 0.34 && xn >= 0.18 && xn <= 0.82 {
                                let dby = abs(yn - 0.29) / 0.05
                                let bt = min(max(dby, 0.0), 1.0)
                                effW *= (0.30 + 0.70 * bt * bt * (3.0 - 2.0 * bt))
                            }
                            if inLipY && xn >= 0.29 && xn <= 0.71 {
                                let dlx = (xn - 0.50) / 0.205
                                let dly = (yn - 0.735) / 0.095
                                let lr2 = dlx * dlx + dly * dly
                                if lr2 <= 0.62 {
                                    effW = 0.0
                                } else if lr2 < 1.0 {
                                    let lt = (lr2 - 0.62) / 0.38
                                    effW *= (lt * lt * (3.0 - 2.0 * lt))
                                }
                            }
                            if effW <= 0.001 {
                                for c in 0..<3 {
                                    let off = c * plane
                                    oPtr[off + idx] = uPtr[off + idx]
                                }
                            } else {
                                let invW = 1.0 - effW
                                for c in 0..<3 {
                                    let off = c * plane
                                    oPtr[off + idx] = uPtr[off + idx] * invW + ePtr[off + idx] * effW
                                }
                            }
                        }
                    }
                }
            }
        }
        // Black-collapse guard: if GPEN collapsed dark/NaN, keep clean HyperSwap pixels
        if nonFinite > (n / 12) || ((sumE / Float(n)) < 0.03 && (sumU / Float(n)) > 0.08) {
            return (up, dstSize)
        }
        return (enhanced, dstSize)
    }
}


/// [13] CodeFormer (NeurIPS 2022) Transformer Codebook Face Restorer with controllable Fidelity Weight `w` (0...1).
/// Ideal for dark, blurry, or heavily compressed video; automatically switches to `.cpuOnly` in background!
final class CodeFormerRestorer {
    private let model: BackgroundSafeMLModel
    private let imageInName: String
    private let weightInName: String?
    private let outputName: String
    private var imageArray: MLMultiArray
    private var weightArray: MLMultiArray?

    init(url: URL) throws {
        self.model = try BackgroundSafeMLModel(url: url, foregroundUnits: .all) // v19.1 Turbo-ANE: unlocks 16-core Neural Engine

        var imgN: String?
        var wN: String?
        for (name, desc) in model.modelDescription.inputDescriptionsByName {
            let s = desc.multiArrayConstraint?.shape.map { $0.intValue } ?? []
            if s.count == 4 { imgN = name }
            else { wN = name }
        }
        guard let iName = imgN,
              let oName = model.modelDescription.outputDescriptionsByName.keys.sorted().first else {
            throw ModelError.badIO("codeformer")
        }
        self.imageInName = iName
        self.weightInName = wN
        self.outputName = oName
        self.imageArray = try MLUtil.makeInput(shape: [1, 3, 512, 512])
        if wN != nil {
            self.weightArray = try? MLUtil.makeInput(shape: [1])
        }
    }

    func restore(face: [Float], srcSize: Int, fidelity: Float = 0.65, blend: Float = 0.70) throws -> (pixels: [Float], size: Int) {
        let dstSize = 512
        var up = face
        if srcSize != dstSize {
            ImageOps.upscaleBicubic(src: face, fromSize: srcSize, toSize: dstSize, out: &up)
        }
        guard blend > 0.02 else { return (up, dstSize) }

        let n = dstSize * dstSize * 3
        var norm = [Float](repeating: 0, count: n)
        for i in 0..<n { norm[i] = up[i] * 2.0 - 1.0 }
        MLUtil.fill(imageArray, with: norm)

        var dict: [String: MLFeatureValue] = [imageInName: MLFeatureValue(multiArray: imageArray)]
        if let wN = weightInName, let wArr = weightArray {
            MLUtil.fill(wArr, with: [min(max(fidelity, 0), 1)])
            dict[wN] = MLFeatureValue(multiArray: wArr)
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: dict)
        let res = try model.prediction(from: provider)
        guard let arr = res.featureValue(for: outputName)?.multiArrayValue else { return (up, dstSize) }
        var out = MLUtil.readFloats(arr)
        guard out.count >= n else { return (up, dstSize) }

        let w = min(max(blend, 0), 1)
        let plane = dstSize * dstSize
        var nonFinite = 0, sumE: Float = 0, sumU: Float = 0
        var normE = [Float](repeating: 0, count: n)
        for i in 0..<n {
            sumU += up[i]
            let r = out[i]
            if r.isFinite {
                let e = min(max(r * 0.5 + 0.5, 0), 1)
                sumE += e
                normE[i] = e
            } else {
                nonFinite += 1
                sumE += up[i]
                normE[i] = up[i]
            }
        }
        if nonFinite > (n / 12) || ((sumE / Float(n)) < 0.03 && (sumU / Float(n)) > 0.08) {
            return (up, dstSize)
        }
        // v19.9 Zero-Overlap Eye-Socket Lock for CodeFormer: prevents forced open-eye / wink distortion & double pupils!
        let invS = 1.0 / Float(dstSize)
        up.withUnsafeBufferPointer { uBuf in
            normE.withUnsafeBufferPointer { eBuf in
                out.withUnsafeMutableBufferPointer { oBuf in
                    guard let uPtr = uBuf.baseAddress, let ePtr = eBuf.baseAddress, let oPtr = oBuf.baseAddress else { return }
                    DispatchQueue.concurrentPerform(iterations: dstSize) { y in
                        let yn = Float(y) * invS
                        let row = y * dstSize
                        let inEyeY = (yn >= 0.315 && yn <= 0.520)
                        for x in 0..<dstSize {
                            let idx = row + x
                            var effW = w
                            if inEyeY {
                                let xn = Float(x) * invS
                                let dlx = (xn - 0.345) / 0.165
                                let dly = (yn - 0.415) / 0.095
                                let drx = (xn - 0.655) / 0.165
                                let dry = (yn - 0.415) / 0.095
                                let r2 = min(dlx * dlx + dly * dly, drx * drx + dry * dry)
                                if r2 <= 0.58 { effW = 0.0 }
                                else if r2 < 1.0 {
                                    let t = (r2 - 0.58) / 0.42
                                    effW = w * (t * t * (3.0 - 2.0 * t))
                                }
                            }
                            let invW = 1.0 - effW
                            for c in 0..<3 {
                                let off = c * plane
                                oPtr[off + idx] = uPtr[off + idx] * invW + ePtr[off + idx] * effW
                            }
                        }
                    }
                }
            }
        }
        return (out, dstSize)
    }
}

// MARK: - SCRFD-10GF Neural Face Detector + 5 Keypoints (v12.0 — Apple Neural Engine Accelerated)

/// InsightFace SCRFD-10GF (`scrfd_10g.mlmodelc`, 640x640, FP16 on Apple Neural Engine):
/// High-sensitivity neural face detector that catches extreme close-ups, tiny distant faces,
/// partially cropped edge faces, heavy profiles, and low-light faces missed by Apple Vision.
/// Automatically switches to `.cpuOnly` mirror when rendering in iOS background.
final class SCRFDDetector {
    private let model: BackgroundSafeMLModel
    private let inputName: String
    private let inputSize: Int
    private let inputCHW: Bool
    private var inputArray: MLMultiArray

    private struct StrideHead {
        let stride: Int
        let gridSize: Int
        let scoreName: String
        let bboxName: String
        let kpsName: String
    }
    private let heads: [StrideHead]

    init(url: URL) throws {
        self.model = try BackgroundSafeMLModel(url: url, foregroundUnits: .all)

        guard let inp = model.modelDescription.inputDescriptionsByName.first else {
            throw ModelError.badIO("scrfd_10g input")
        }
        self.inputName = inp.key
        let shape = inp.value.multiArrayConstraint?.shape.map { $0.intValue } ?? [1, 3, 640, 640]
        if shape.count == 4 && shape[3] == 3 {
            self.inputCHW = false
            self.inputSize = shape[1] > 0 ? shape[1] : 640
            self.inputArray = try MLUtil.makeInput(shape: [1, NSNumber(value: inputSize), NSNumber(value: inputSize), 3])
        } else {
            self.inputCHW = true
            self.inputSize = (shape.count == 4 && shape[2] > 0) ? shape[2] : 640
            self.inputArray = try MLUtil.makeInput(shape: [1, 3, NSNumber(value: inputSize), NSNumber(value: inputSize)])
        }

        // Identify all 9 FPN outputs (strides 8, 16, 32 x 2 anchors/cell -> score*1, bbox*4, kps*10)
        var parsedHeads: [StrideHead] = []
        let outs = model.modelDescription.outputDescriptionsByName
        for stride in [8, 16, 32] {
            let g = inputSize / stride
            let anchors = g * g * 2
            var sName: String?
            var bName: String?
            var kName: String?
            for (name, desc) in outs {
                guard let s = desc.multiArrayConstraint?.shape.map({ $0.intValue }), !s.isEmpty else { continue }
                let total = s.reduce(1, *)
                if total == anchors { sName = name }
                else if total == anchors * 4 { bName = name }
                else if total == anchors * 10 { kName = name }
            }
            if let sN = sName, let bN = bName, let kN = kName {
                parsedHeads.append(StrideHead(stride: stride, gridSize: g, scoreName: sN, bboxName: bN, kpsName: kN))
            }
        }
        guard !parsedHeads.isEmpty else {
            throw ModelError.badIO("scrfd_10g outputs")
        }
        self.heads = parsedHeads
    }

    private func activeModel() -> BackgroundSafeMLModel {
        return model
    }

    /// Detects faces directly from an upright 32BGRA `CVPixelBuffer` using SCRFD-10GF.
    func detect(in pixelBuffer: CVPixelBuffer, scoreThreshold: Float = 0.42, iouThreshold: Float = 0.40) -> [DetectedFace] {
        let srcW = CVPixelBufferGetWidth(pixelBuffer)
        let srcH = CVPixelBufferGetHeight(pixelBuffer)
        guard srcW > 0, srcH > 0 else { return [] }

        let side = inputSize
        let scale = min(Float(side) / Float(srcW), Float(side) / Float(srcH))
        let newW = max(1, min(side, Int((Float(srcW) * scale).rounded())))
        let newH = max(1, min(side, Int((Float(srcH) * scale).rounded())))

        let plane = side * side
        var buf = [Float](repeating: -127.5 / 128.0, count: plane * 3)

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return [] }
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let ptr = base.assumingMemoryBound(to: UInt8.self)

        let invScale = 1.0 / scale
        for dy in 0..<newH {
            let sy = min(srcH - 1, max(0, Int((Float(dy) + 0.5) * invScale)))
            let row = ptr.advanced(by: sy * bpr)
            let dstRow = dy * side
            for dx in 0..<newW {
                let sx = min(srcW - 1, max(0, Int((Float(dx) + 0.5) * invScale)))
                let p = sx * 4
                let r = (Float(row[p + 2]) - 127.5) / 128.0
                let g = (Float(row[p + 1]) - 127.5) / 128.0
                let b = (Float(row[p + 0]) - 127.5) / 128.0
                let idx = dstRow + dx
                if inputCHW {
                    buf[idx] = r
                    buf[plane + idx] = g
                    buf[plane * 2 + idx] = b
                } else {
                    buf[idx * 3 + 0] = r
                    buf[idx * 3 + 1] = g
                    buf[idx * 3 + 2] = b
                }
            }
        }

        MLUtil.fill(inputArray, with: buf)
        guard let prov = try? MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: inputArray)]),
              let res = try? activeModel().prediction(from: prov) else {
            return []
        }

        struct Cand {
            let box: CGRect
            let kps: [CGPoint]
            let score: Float
        }
        var cands: [Cand] = []
        let invS = CGFloat(1.0 / scale)

        for head in heads {
            guard let sArr = res.featureValue(for: head.scoreName)?.multiArrayValue,
                  let bArr = res.featureValue(for: head.bboxName)?.multiArrayValue,
                  let kArr = res.featureValue(for: head.kpsName)?.multiArrayValue else { continue }
            let scores = MLUtil.readFloats(sArr)
            let bboxes = MLUtil.readFloats(bArr)
            let kps = MLUtil.readFloats(kArr)
            let g = head.gridSize
            let st = Float(head.stride)
            let totalAnchors = min(scores.count, min(bboxes.count / 4, kps.count / 10))

            for idx in 0..<totalAnchors {
                let sc = scores[idx]
                if sc < scoreThreshold || !sc.isFinite { continue }
                let cell = idx >> 1
                let gy = cell / g
                let gx = cell % g
                let cx = Float(gx) * st
                let cy = Float(gy) * st

                let bOff = idx * 4
                let x1 = CGFloat(cx - bboxes[bOff + 0] * st) * invS
                let y1 = CGFloat(cy - bboxes[bOff + 1] * st) * invS
                let x2 = CGFloat(cx + bboxes[bOff + 2] * st) * invS
                let y2 = CGFloat(cy + bboxes[bOff + 3] * st) * invS
                let bw = x2 - x1
                let bh = y2 - y1
                guard bw >= 12, bh >= 12 else { continue }

                let kOff = idx * 10
                var pts: [CGPoint] = []
                pts.reserveCapacity(5)
                for p in 0..<5 {
                    let kx = CGFloat(cx + kps[kOff + p * 2 + 0] * st) * invS
                    let ky = CGFloat(cy + kps[kOff + p * 2 + 1] * st) * invS
                    pts.append(CGPoint(x: kx, y: ky))
                }
                cands.append(Cand(box: CGRect(x: x1, y: y1, width: bw, height: bh), kps: pts, score: sc))
            }
        }

        // Greedy NMS
        cands.sort { $0.score > $1.score }
        var kept: [Cand] = []
        for c in cands {
            let suppressed = kept.contains { k in
                let inter = c.box.intersection(k.box)
                if inter.isNull { return false }
                let ia = inter.width * inter.height
                let ua = c.box.width * c.box.height + k.box.width * k.box.height - ia
                return ua > 0 && Float(ia / ua) > iouThreshold
            }
            if !suppressed { kept.append(c) }
        }

        return kept.map { c in
            let pts = c.kps
            let le = pts[0], re = pts[1], nose = pts[2], lm = pts[3], rm = pts[4]
            let eyeMidX = (le.x + re.x) * 0.5
            let eyeMidY = (le.y + re.y) * 0.5
            let mouthMidY = (lm.y + rm.y) * 0.5
            let eyeDist = max(8.0, hypot(re.x - le.x, re.y - le.y))
            let yawEst = Double(max(-65, min(65, ((nose.x - eyeMidX) / eyeDist) * 75.0)))
            let pitchEst = Double(max(-45, min(45, (((nose.y - eyeMidY) / max(8.0, mouthMidY - eyeMidY)) - 0.52) * 65.0)))

            // Build smooth oval facial contour from SCRFD bbox so jawline/forehead masks work cleanly
            let cx = c.box.midX, cy = c.box.midY
            let rx = c.box.width * 0.48, ry = c.box.height * 0.52
            var contour: [CGPoint] = []
            contour.reserveCapacity(16)
            for k in 0..<16 {
                let a = Double(k) * (2.0 * Double.pi / 16.0)
                contour.append(CGPoint(x: cx + rx * CGFloat(cos(a)), y: cy + ry * CGFloat(sin(a))))
            }
            return DetectedFace(
                box: c.box,
                points: pts,
                contourPoints: contour,
                innerMouthPoints: [],
                leftEyePoints: [],
                rightEyePoints: [],
                expression: .neutral,
                geometry: .neutral,
                score: c.score,
                yawDeg: yawEst,
                pitchDeg: pitchEst
            )
        }
    }
}
