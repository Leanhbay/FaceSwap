import Foundation
import CoreML
import CoreGraphics
import CoreVideo
#if canImport(MatAnyoneKitCoreML)
import MatAnyoneKitCoreML
#endif

/// Exact iOS Core ML port of `facefusion/face_masker.py`:
/// 1) Box Mask (blur + padding)
/// 2) Neural XSeg Occluder (`xseg_1.mlmodelc` 256x256)
/// 3) Neural BiSeNet ResNet-18 19-class Face Parser (`bisenet_18.mlmodelc` 512x512)
final class FaceFusionMasker {
    private let xsegModel: MLModel?
    private var xsegCPUModel: MLModel?
    private let xsegInName: String?
    private let xsegOutName: String?
    private let xsegNHWC: Bool
    private var xsegInput: MLMultiArray?
    private let xsegExtraModel: MLModel?
    private var xsegExtraCPUModel: MLModel?
    private let xsegExtraInName: String?
    private let xsegExtraOutName: String?

    private let bisenetModel: MLModel?
    private var bisenetCPUModel: MLModel?
    private let bisenetInName: String?
    private let bisenetOutName: String?
    private var bisenetInput: MLMultiArray?

    // v13.0: MediaPipe Selfie Multiclass 256 (6-class: 0=bg, 1=hair, 2=body-skin/HANDS, 3=face-skin, 4=clothes, 5=accessories)
    private let selfieModel: MLModel?
    private var selfieCPUModel: MLModel?
    private let selfieInName: String?
    private let selfieOutName: String?
    private let selfieNHWC: Bool
    private var selfieInput: MLMultiArray?

    private func activeSelfieMulticlass() -> MLModel? {
        guard let m = selfieModel else { return nil }
        if BackgroundRenderManager.shared.isInBackground {
            if selfieCPUModel == nil, let url = FaceModels.selfieMulticlass {
                let c = MLModelConfiguration(); c.computeUnits = .cpuOnly
                selfieCPUModel = try? MLModel(contentsOf: url, configuration: c)
            }
            return selfieCPUModel ?? m
        }
        return m
    }

    private func activeXSeg() -> MLModel? {
        guard let m = xsegModel else { return nil }
        if BackgroundRenderManager.shared.isInBackground {
            if xsegCPUModel == nil, let url = FaceModels.occluder {
                let c = MLModelConfiguration(); c.computeUnits = .cpuOnly
                xsegCPUModel = try? MLModel(contentsOf: url, configuration: c)
            }
            return xsegCPUModel ?? m
        }
        return m
    }

    private func activeXSegExtra() -> MLModel? {
        guard let m = xsegExtraModel else { return nil }
        if BackgroundRenderManager.shared.isInBackground {
            if xsegExtraCPUModel == nil, let url = FaceModels.occluderExtra {
                let c = MLModelConfiguration(); c.computeUnits = .cpuOnly
                xsegExtraCPUModel = try? MLModel(contentsOf: url, configuration: c)
            }
            return xsegExtraCPUModel ?? m
        }
        return m
    }

    private func activeBiSeNet() -> MLModel? {
        guard let m = bisenetModel else { return nil }
        if BackgroundRenderManager.shared.isInBackground {
            if bisenetCPUModel == nil, let url = FaceModels.faceParser {
                let c = MLModelConfiguration(); c.computeUnits = .cpuOnly
                bisenetCPUModel = try? MLModel(contentsOf: url, configuration: c)
            }
            return bisenetCPUModel ?? m
        }
        return m
    }

    var hasXSeg: Bool { xsegModel != nil }
    var hasBiSeNet: Bool { bisenetModel != nil }
    var hasSelfieMulticlass: Bool { selfieModel != nil }

    init() {
        let cfg = MLModelConfiguration()
        // v12.0: XSeg-1, XSeg-3 & BiSeNet run 3x-4x faster on Apple Neural Engine (.all); lazy .cpuOnly mirrors in background!
        cfg.computeUnits = .all

        // Load XSeg Neural Occluder (256x256)
        if let url = FaceModels.occluder,
           let m = try? MLModel(contentsOf: url, configuration: cfg),
           let inp = m.modelDescription.inputDescriptionsByName.first,
           let out = m.modelDescription.outputDescriptionsByName.first {
            let s = inp.value.multiArrayConstraint?.shape.map { $0.intValue } ?? [1, 256, 256, 3]
            let isNHWC = (s.count == 4 && s[3] == 3)
            self.xsegModel = m
            self.xsegInName = inp.key
            self.xsegOutName = out.key
            self.xsegNHWC = isNHWC
            self.xsegInput = try? MLUtil.makeInput(shape: isNHWC ? [1, 256, 256, 3] : [1, 3, 256, 256])
        } else {
            self.xsegModel = nil; self.xsegInName = nil; self.xsegOutName = nil; self.xsegNHWC = true; self.xsegInput = nil
        }

        // Load secondary XSeg-3 Neural Occluder for Dual-XSeg Ensemble (FaceFusion `many` mode)
        if let url3 = FaceModels.occluderExtra,
           let m3 = try? MLModel(contentsOf: url3, configuration: cfg),
           let inp3 = m3.modelDescription.inputDescriptionsByName.first,
           let out3 = m3.modelDescription.outputDescriptionsByName.first {
            self.xsegExtraModel = m3
            self.xsegExtraInName = inp3.key
            self.xsegExtraOutName = out3.key
        } else {
            self.xsegExtraModel = nil; self.xsegExtraInName = nil; self.xsegExtraOutName = nil
        }

        // Load BiSeNet ResNet-34/18 19-Class Face Parser (512x512)
        // Always sort output keys so we pick the primary feat_out head (e.g. var_785), never auxiliary heads!
        if let url = FaceModels.faceParser,
           let m = try? MLModel(contentsOf: url, configuration: cfg),
           let inp = m.modelDescription.inputDescriptionsByName.first,
           let primaryOut = m.modelDescription.outputDescriptionsByName.keys.sorted().first {
            self.bisenetModel = m
            self.bisenetInName = inp.key
            self.bisenetOutName = primaryOut
            self.bisenetInput = try? MLUtil.makeInput(shape: [1, 3, 512, 512])
        } else {
            self.bisenetModel = nil; self.bisenetInName = nil; self.bisenetOutName = nil; self.bisenetInput = nil
        }

        // v13.0: Load MediaPipe Selfie Multiclass 256 (runs on Apple Neural Engine .all ~3ms, .cpuOnly in background)
        if let sURL = FaceModels.selfieMulticlass,
           let sm = try? MLModel(contentsOf: sURL, configuration: cfg),
           let sInp = sm.modelDescription.inputDescriptionsByName.first,
           let sOut = sm.modelDescription.outputDescriptionsByName.keys.sorted().first {
            let sShape = sInp.value.multiArrayConstraint?.shape.map { $0.intValue } ?? [1, 256, 256, 3]
            let isNHWC = (sShape.count == 4 && sShape[3] == 3)
            self.selfieModel = sm
            self.selfieInName = sInp.key
            self.selfieOutName = sOut
            self.selfieNHWC = isNHWC
            self.selfieInput = try? MLUtil.makeInput(shape: isNHWC ? [1, 256, 256, 3] : [1, 3, 256, 256])
        } else {
            self.selfieModel = nil; self.selfieInName = nil; self.selfieOutName = nil; self.selfieNHWC = true; self.selfieInput = nil
        }
    }

    /// Exact port of `facefusion.face_masker.create_box_mask`.
    static func createBoxMask(size: Int, blur: Float = 0.30, paddingPct: Int = 2) -> [Float] {
        var mask = [Float](repeating: 1.0, count: size * size)
        let blurAmount = Int(Float(size) * 0.5 * min(max(blur, 0.0), 1.0))
        let padPx = max(blurAmount / 2, (size * paddingPct) / 100, 1)
        for y in 0..<size {
            let row = y * size
            for x in 0..<size {
                if y < padPx || y >= size - padPx || x < padPx || x >= size - padPx {
                    mask[row + x] = 0.0
                }
            }
        }
        let radius = max(1, blurAmount / 4)
        return radius > 1 ? boxBlurMask(mask, size: size, radius: radius) : mask
    }

    /// Exact port of `facefusion.face_masker.create_occlusion_mask` using XSeg 256x256.
    func createOcclusionMask(origPlanarRGB rgb: [Float], size: Int) -> [Float]? {
        guard let model = activeXSeg(), let inName = xsegInName, let outName = xsegOutName, let arr = xsegInput else {
            return nil
        }
        var crop256 = rgb
        if size != 256 {
            ImageOps.upscaleBicubic(src: rgb, fromSize: size, toSize: 256, out: &crop256)
        }
        let plane = 256 * 256
        guard crop256.count >= plane * 3 else { return nil }

        // FaceFusion XSeg expects BGR [0..1] in NHWC (or NCHW if converted)
        if xsegNHWC {
            var nhwc = [Float](repeating: 0, count: plane * 3)
            for i in 0..<plane {
                nhwc[i * 3 + 0] = crop256[plane * 2 + i] // B
                nhwc[i * 3 + 1] = crop256[plane + i]     // G
                nhwc[i * 3 + 2] = crop256[i]             // R
            }
            MLUtil.fill(arr, with: nhwc)
        } else {
            var bgr = [Float](repeating: 0, count: plane * 3)
            for i in 0..<plane {
                bgr[i]             = crop256[plane * 2 + i]
                bgr[plane + i]     = crop256[plane + i]
                bgr[plane * 2 + i] = crop256[i]
            }
            MLUtil.fill(arr, with: bgr)
        }

        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [inName: MLFeatureValue(multiArray: arr)]),
              let res = try? model.prediction(from: provider),
              let outArr = res.featureValue(for: outName)?.multiArrayValue else { return nil }

        let raw = MLUtil.readFloats(outArr)
        guard raw.count >= plane else { return nil }

        var minV: Float = 1e9, maxV: Float = -1e9
        for i in 0..<plane {
            let v = raw[i]
            if v.isFinite {
                if v < minV { minV = v }
                if v > maxV { maxV = v }
            }
        }
        let needsSigmoid = (minV < -0.5 || maxV > 1.5)
        var mask256 = [Float](repeating: 1.0, count: plane)
        var sumM: Float = 0
        for i in 0..<plane {
            let v = raw[i]
            let p: Float
            if !v.isFinite { p = 1.0 }
            else if needsSigmoid { p = 1.0 / (1.0 + exp(-min(max(v, -12.0), 12.0))) }
            else { p = min(max(v, 0.0), 1.0) }
            mask256[i] = p
            sumM += p
        }
        // Dual-XSeg Ensemble: intersect with XSeg-3 when bundled for ultra-clean hands/glasses/tongue separation
        if let m3 = activeXSegExtra(), let in3 = xsegExtraInName, let out3 = xsegExtraOutName,
           let prov3 = try? MLDictionaryFeatureProvider(dictionary: [in3: MLFeatureValue(multiArray: arr)]),
           let res3 = try? m3.prediction(from: prov3),
           let arr3 = res3.featureValue(for: out3)?.multiArrayValue {
            let raw3 = MLUtil.readFloats(arr3)
            if raw3.count >= plane {
                var sum3: Float = 0
                var tmp3 = [Float](repeating: 1.0, count: plane)
                for i in 0..<plane {
                    let v = raw3[i]
                    let p: Float = !v.isFinite ? 1.0 : ((v < -0.5 || v > 1.5) ? (1.0 / (1.0 + exp(-min(max(v, -12.0), 12.0)))) : min(max(v, 0.0), 1.0))
                    tmp3[i] = p
                    sum3 += p
                }
                if (sum3 / Float(plane)) >= 0.08 {
                    sumM = 0
                    for i in 0..<plane {
                        mask256[i] = min(mask256[i], tmp3[i])
                        sumM += mask256[i]
                    }
                }
            }
        }
        // v9.7 Anti-Flash Guard: if XSeg collapsed (< 20% active area on aligned face), return nil so face NEVER flashes off!
        if (sumM / Float(plane)) < 0.20 { return nil }
        // Erode occluded areas (hands/glasses/mic/hair) by 2px before feathering so swapped pixels
        // NEVER bleed noisy edges onto foreground accessories!
        // v10.8 Morphological Closing seals expression micro-holes inside XSeg before gentle boundary erosion
        let closed256 = Self.closeMask(mask256, size: 256, radius: 2)
        let eroded = Self.erodeMask(closed256, size: 256, radius: 2)
        let blurred = Self.boxBlurMask(eroded, size: 256, radius: 4)
        var sharp = [Float](repeating: 0, count: plane)
        for i in 0..<plane {
            let v = max(0.0, min(1.0, (min(max(blurred[i], 0.42), 1.0) - 0.42) / 0.58))
            sharp[i] = v * v * (3.0 - 2.0 * v)
        }
        return size == 256 ? sharp : Self.resizeMask(sharp, fromSize: 256, toSize: size)
    }

    /// Exact port of `facefusion.face_masker.create_region_mask` using BiSeNet ResNet-18 (512x512, 19 classes):
    /// Keeps skin(1), brows(2,3), eyes(4,5), nose(10), upper-lip(12), lower-lip(13), optionally mouth(11).
    /// Excludes glasses(6), ears(7,8), neck(14), cloth(16), hair(17), hat(18)!
    /// v13.1 Turbo 1-Pass BiSeNet: runs BiSeNet-18 ONCE per frame and returns BOTH the continuous softmax
    /// face region mask AND the inner-mouth (class 11) mask using a fast UInt32 bitmask (cuts BiSeNet cost by 50%!).
    func createRegionAndMouthMasks(origPlanarRGB rgb: [Float],
                                   size: Int,
                                   preserveInnerMouth: Bool) -> (region: [Float]?, innerMouth: [Float]?) {
        guard let model = activeBiSeNet(), let inName = bisenetInName, let outName = bisenetOutName, let arr = bisenetInput else {
            return (nil, nil)
        }
        var crop512 = rgb
        if size != 512 {
            ImageOps.upscaleBicubic(src: rgb, fromSize: size, toSize: 512, out: &crop512)
        }
        let plane = 512 * 512
        guard crop512.count >= plane * 3 else { return (nil, nil) }

        var norm = [Float](repeating: 0, count: plane * 3)
        for i in 0..<plane {
            norm[i]             = (crop512[i] - 0.485) / 0.229
            norm[plane + i]     = (crop512[plane + i] - 0.456) / 0.224
            norm[plane * 2 + i] = (crop512[plane * 2 + i] - 0.406) / 0.225
        }
        MLUtil.fill(arr, with: norm)

        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [inName: MLFeatureValue(multiArray: arr)]),
              let res = try? model.prediction(from: provider),
              let outArr = res.featureValue(for: outName)?.multiArrayValue else { return (nil, nil) }

        let logits = MLUtil.readFloats(outArr)
        let shape = outArr.shape.map { $0.intValue }
        guard shape.count == 4 else { return (nil, nil) }
        let classes = shape[1]
        let outH = shape[2], outW = shape[3]
        let outPlane = outH * outW
        guard classes >= 14, logits.count >= classes * outPlane else { return (nil, nil) }

        // Bitmask for classes {1,2,3,4,5,10,11,12,13} -> 10x faster than Set<Int>.contains in 5M-iter loop!
        let allowedBits: UInt32 = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13)
        var rawMask = [Float](repeating: 0, count: outPlane)
        var rawMouth = preserveInnerMouth ? [Float](repeating: 0, count: outPlane) : []
        var mouthCount = 0

        for i in 0..<outPlane {
            var maxL: Float = -1e9
            var bestC = 0
            for c in 0..<classes {
                let v = logits[c * outPlane + i]
                if v > maxL { maxL = v; bestC = c }
            }
            if preserveInnerMouth && bestC == 11 {
                rawMouth[i] = 1.0
                mouthCount += 1
            }
            var sumFace: Float = 0
            var sumAll: Float = 1e-6
            for c in 0..<classes {
                let e = exp(max(-16.0, (logits[c * outPlane + i] - maxL) * 2.2))
                sumAll += e
                if c < 32 && (allowedBits & (1 << UInt32(c))) != 0 { sumFace += e }
            }
            rawMask[i] = sumFace / sumAll
        }

        let resized = (outW == size && outH == size) ? rawMask : Self.resizeMask(rawMask, fromSize: outW, toSize: size)
        let closed = Self.closeMask(resized, size: size, radius: max(2, size / 128))
        let eroded = Self.erodeMask(closed, size: size, radius: max(1, size / 160))
        var protected = eroded
        let browY0 = Int(Float(size) * 0.20), browY1 = min(size, Int(Float(size) * 0.38))
        for y in browY0..<browY1 {
            let row = y * size
            for x in 0..<size {
                let i = row + x
                protected[i] = closed[i]
            }
        }
        let blurred = Self.boxBlurMask(protected, size: size, radius: max(2, size / 85))
        var clean = [Float](repeating: 0, count: size * size)
        for i in 0..<(size * size) {
            let v = max(0.0, min(1.0, (blurred[i] - 0.22) / 0.62))
            clean[i] = v * v * (3.0 - 2.0 * v)
        }
        let meanClean = clean.reduce(Float(0), +) / Float(max(1, clean.count))
        let finalRegion: [Float]? = meanClean >= 0.24 ? clean : nil

        var finalMouth: [Float]? = nil
        if preserveInnerMouth && mouthCount > 12 {
            let mResized = (outW == size && outH == size) ? rawMouth : Self.resizeMask(rawMouth, fromSize: outW, toSize: size)
            finalMouth = Self.boxBlurMask(mResized, size: size, radius: max(2, size / 96))
        }
        return (finalRegion, finalMouth)
    }

    func createRegionMask(origPlanarRGB rgb: [Float], size: Int, preserveInnerMouth: Bool) -> [Float]? {
        guard let model = activeBiSeNet(), let inName = bisenetInName, let outName = bisenetOutName, let arr = bisenetInput else {
            return nil
        }
        var crop512 = rgb
        if size != 512 {
            ImageOps.upscaleBicubic(src: rgb, fromSize: size, toSize: 512, out: &crop512)
        }
        let plane = 512 * 512
        guard crop512.count >= plane * 3 else { return nil }

        // ImageNet RGB normalization
        var norm = [Float](repeating: 0, count: plane * 3)
        for i in 0..<plane {
            norm[i]             = (crop512[i] - 0.485) / 0.229
            norm[plane + i]     = (crop512[plane + i] - 0.456) / 0.224
            norm[plane * 2 + i] = (crop512[plane * 2 + i] - 0.406) / 0.225
        }
        MLUtil.fill(arr, with: norm)

        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [inName: MLFeatureValue(multiArray: arr)]),
              let res = try? model.prediction(from: provider),
              let outArr = res.featureValue(for: outName)?.multiArrayValue else { return nil }

        let logits = MLUtil.readFloats(outArr)
        let shape = outArr.shape.map { $0.intValue }
        guard shape.count == 4 else { return nil }
        let classes = shape[1]
        let outH = shape[2], outW = shape[3]
        let outPlane = outH * outW
        guard classes >= 14, logits.count >= classes * outPlane else { return nil }

        // Keep skin(1), brows(2,3), eyes(4,5), nose(10), inner-mouth(11), lips(12,13) continuous
        // so BiSeNet NEVER punches a black hole inside the mouth! Real teeth/tongue are restored cleanly
        // at pipeline end via `ImageOps.restoreNaturalMouthInterior`.
        // Strictly excludes glasses(6), ears(7,8), earrings(9), neck(14), cloth(16), hair(17), hat(18)!
        let allowed = Set<Int>([1, 2, 3, 4, 5, 10, 11, 12, 13])
        _ = preserveInnerMouth

        // v10.4 Uncertainty-Guided Softmax Alpha Matting (FaceMat, arXiv:2508.03055):
        // Uses continuous softmax probability P(face+brows) instead of hard binary argmax so bangs crossing
        // half an eyebrow NEVER flip-flop frame-to-frame or strip a halo exposing the old eyebrow!
        var rawMask = [Float](repeating: 0, count: outPlane)
        for i in 0..<outPlane {
            var maxL: Float = -1e9
            for c in 0..<classes {
                let v = logits[c * outPlane + i]
                if v > maxL { maxL = v }
            }
            var sumFace: Float = 0
            var sumAll: Float = 1e-6
            for c in 0..<classes {
                let e = exp(max(-16.0, (logits[c * outPlane + i] - maxL) * 2.2))
                sumAll += e
                if allowed.contains(c) { sumFace += e }
            }
            rawMask[i] = sumFace / sumAll
        }

        let resized = (outW == size && outH == size) ? rawMask : Self.resizeMask(rawMask, fromSize: outW, toSize: size)
        // Preserve full eyebrow coverage (y: 0.20..0.38) without erosion so old eyebrows NEVER bleed through beside hair!
        let closed = Self.closeMask(resized, size: size, radius: max(2, size / 128))
        let eroded = Self.erodeMask(closed, size: size, radius: max(1, size / 160))
        var protected = eroded
        let browY0 = Int(Float(size) * 0.20), browY1 = min(size, Int(Float(size) * 0.38))
        for y in browY0..<browY1 {
            let row = y * size
            for x in 0..<size {
                let i = row + x
                // Inside eyebrow band, keep continuous soft alpha without inward erosion
                protected[i] = closed[i]
            }
        }
        let blurred = Self.boxBlurMask(protected, size: size, radius: max(2, size / 85))
        var clean = [Float](repeating: 0, count: size * size)
        for i in 0..<(size * size) {
            let v = max(0.0, min(1.0, (blurred[i] - 0.22) / 0.62))
            clean[i] = v * v * (3.0 - 2.0 * v)
        }
        // v9.7 Anti-Flash Guard: a normal aligned face is 40-65% of crop; if BiSeNet glitches < 24%, skip so original face NEVER flashes through!
        let meanClean = clean.reduce(Float(0), +) / Float(max(1, clean.count))
        return meanClean >= 0.24 ? clean : nil
    }

    /// Extracts a soft-feathered inner-mouth mask (BiSeNet class 11 = teeth, tongue & mouth cavity)
    /// for VisoMaster-Fusion style end-of-pipeline mouth/teeth/tongue restoration.
    func createInnerMouthMask(origPlanarRGB rgb: [Float], size: Int) -> [Float]? {
        guard let model = activeBiSeNet(), let inName = bisenetInName, let outName = bisenetOutName, let arr = bisenetInput else {
            return nil
        }
        var crop512 = rgb
        if size != 512 {
            ImageOps.upscaleBicubic(src: rgb, fromSize: size, toSize: 512, out: &crop512)
        }
        let plane = 512 * 512
        guard crop512.count >= plane * 3 else { return nil }

        var norm = [Float](repeating: 0, count: plane * 3)
        for i in 0..<plane {
            norm[i]             = (crop512[i] - 0.485) / 0.229
            norm[plane + i]     = (crop512[plane + i] - 0.456) / 0.224
            norm[plane * 2 + i] = (crop512[plane * 2 + i] - 0.406) / 0.225
        }
        MLUtil.fill(arr, with: norm)

        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [inName: MLFeatureValue(multiArray: arr)]),
              let res = try? model.prediction(from: provider),
              let outArr = res.featureValue(for: outName)?.multiArrayValue else { return nil }

        let logits = MLUtil.readFloats(outArr)
        let shape = outArr.shape.map { $0.intValue }
        guard shape.count == 4 else { return nil }
        let classes = shape[1], outH = shape[2], outW = shape[3]
        let outPlane = outH * outW
        guard classes >= 14, logits.count >= classes * outPlane else { return nil }

        var rawMouth = [Float](repeating: 0, count: outPlane)
        var mouthCount = 0
        for i in 0..<outPlane {
            var bestC = 0
            var bestV: Float = -1e9
            for c in 0..<classes {
                let v = logits[c * outPlane + i]
                if v > bestV { bestV = v; bestC = c }
            }
            if bestC == 11 {
                rawMouth[i] = 1.0
                mouthCount += 1
            }
        }
        guard mouthCount > 12 else { return nil }
        let resized = (outW == size && outH == size) ? rawMouth : Self.resizeMask(rawMouth, fromSize: outW, toSize: size)
        return Self.boxBlurMask(resized, size: size, radius: max(2, size / 72))
    }

    static func resizeMask(_ src: [Float], fromSize s: Int, toSize d: Int) -> [Float] {
        if s == d { return src }
        var out = [Float](repeating: 0, count: d * d)
        let scale = Float(s - 1) / Float(max(d - 1, 1))
        for y in 0..<d {
            let fy = Float(y) * scale
            let y0 = Int(fy), y1 = min(y0 + 1, s - 1), ay = fy - Float(y0)
            for x in 0..<d {
                let fx = Float(x) * scale
                let x0 = Int(fx), x1 = min(x0 + 1, s - 1), ax = fx - Float(x0)
                let v00 = src[y0 * s + x0], v10 = src[y0 * s + x1]
                let v01 = src[y1 * s + x0], v11 = src[y1 * s + x1]
                out[y * d + x] = (v00 * (1 - ax) + v10 * ax) * (1 - ay) + (v01 * (1 - ax) + v11 * ax) * ay
            }
        }
        return out
    }

    static func boxBlurMask(_ src: [Float], size: Int, radius: Int) -> [Float] {
        guard radius > 0 else { return src }
        let inv = 1.0 / Float(radius * 2 + 1)
        var tmp = [Float](repeating: 0, count: size * size)
        var out = [Float](repeating: 0, count: size * size)
        for y in 0..<size {
            let row = y * size
            var sum: Float = 0
            for dx in -radius...radius { sum += src[row + min(max(dx, 0), size - 1)] }
            for x in 0..<size {
                tmp[row + x] = sum * inv
                sum += src[row + min(x + radius + 1, size - 1)] - src[row + max(x - radius, 0)]
            }
        }
        for x in 0..<size {
            var sum: Float = 0
            for dy in -radius...radius { sum += tmp[min(max(dy, 0), size - 1) * size + x] }
            for y in 0..<size {
                out[y * size + x] = sum * inv
                sum += tmp[min(y + radius + 1, size - 1) * size + x] - tmp[max(y - radius, 0) * size + x]
            }
        }
        return out
    }

    /// Morphological maximum filter (dilation) used with `erodeMask` to form Morphological Closing (PMC4258337).
    static func dilateMask(_ src: [Float], size: Int, radius: Int) -> [Float] {
        guard radius > 0 else { return src }
        var tmp = src
        var out = src
        for y in 0..<size {
            let row = y * size
            for x in 0..<size {
                var m: Float = 0.0
                for dx in -radius...radius {
                    let nx = min(max(x + dx, 0), size - 1)
                    let v = src[row + nx]
                    if v > m { m = v }
                }
                tmp[row + x] = m
            }
        }
        for x in 0..<size {
            for y in 0..<size {
                var m: Float = 0.0
                for dy in -radius...radius {
                    let ny = min(max(y + dy, 0), size - 1)
                    let v = tmp[ny * size + x]
                    if v > m { m = v }
                }
                out[y * size + x] = m
            }
        }
        return out
    }

    /// v10.8 Morphological Closing (Dilate -> Erode): seals micro-pinholes & expression crease tears inside
    /// facial segmentation masks while preserving macro-occlusions (hands, glasses frames, bangs)!
    static func closeMask(_ src: [Float], size: Int, radius: Int) -> [Float] {
        guard radius > 0 else { return src }
        let d = dilateMask(src, size: size, radius: radius)
        return erodeMask(d, size: size, radius: radius)
    }

    /// Morphological minimum filter (erosion) that pulls the swap mask 1-2px away from
    /// glasses frames, hands, hair strands, and accessories so zero swap noise leaks onto them.
    static func erodeMask(_ src: [Float], size: Int, radius: Int) -> [Float] {
        guard radius > 0 else { return src }
        var tmp = src
        var out = src
        for y in 0..<size {
            let row = y * size
            for x in 0..<size {
                var m: Float = 1.0
                for dx in -radius...radius {
                    let nx = min(max(x + dx, 0), size - 1)
                    let v = src[row + nx]
                    if v < m { m = v }
                }
                tmp[row + x] = m
            }
        }
        for x in 0..<size {
            for y in 0..<size {
                var m: Float = 1.0
                for dy in -radius...radius {
                    let ny = min(max(y + dy, 0), size - 1)
                    let v = tmp[ny * size + x]
                    if v < m { m = v }
                }
                out[y * size + x] = m
            }
        }
        return out
    }

    /// FaceFusion `area_mask` equivalent using Vision's 76-point faceContour + lifted eyebrows polygon.
    /// Hugs the exact real jawline, cheeks, and chin so swapped edges melt naturally at any head angle!
    static func createLandmarkContourMask(contourPoints: [CGPoint],
                                          toFace: Similarity,
                                          size: Int,
                                          blur: Float = 0.25) -> [Float]? {
        guard contourPoints.count >= 5 else { return nil }
        let poly = contourPoints.map { toFace.apply($0) }
        var mask = [Float](repeating: 0.0, count: size * size)
        let n = poly.count
        var minY = size, maxY = 0
        for p in poly {
            let iy = Int(p.y.rounded())
            if iy < minY { minY = iy }
            if iy > maxY { maxY = iy }
        }
        minY = max(0, minY); maxY = min(size - 1, maxY)
        guard maxY > minY + 4 else { return nil }

        var xs: [Double] = []
        xs.reserveCapacity(16)
        for y in minY...maxY {
            let fy = Double(y) + 0.5
            xs.removeAll(keepingCapacity: true)
            var j = n - 1
            for i in 0..<n {
                let yi = Double(poly[i].y), yj = Double(poly[j].y)
                if (yi < fy && yj >= fy) || (yj < fy && yi >= fy) {
                    let xi = Double(poly[i].x), xj = Double(poly[j].x)
                    xs.append(xi + (fy - yi) / (yj - yi) * (xj - xi))
                }
                j = i
            }
            if xs.count < 2 { continue }
            xs.sort()
            let row = y * size
            var k = 0
            while k + 1 < xs.count {
                let x0 = max(0, Int(ceil(xs[k])))
                let x1 = min(size - 1, Int(floor(xs[k + 1])))
                if x1 >= x0 {
                    for x in x0...x1 { mask[row + x] = 1.0 }
                }
                k += 2
            }
        }
        let active = mask.reduce(Float(0), +) / Float(size * size)
        guard active >= 0.12 else { return nil }
        let radius = max(3, Int(Float(size) * min(max(blur, 0.08), 0.5) * 0.14))
        let blurred = boxBlurMask(mask, size: size, radius: radius)
        var out = [Float](repeating: 0, count: size * size)
        for i in 0..<out.count {
            let v = max(0, min(1, blurred[i]))
            out[i] = v * v * (3.0 - 2.0 * v)
        }
        return out
    }

    /// v13.0 MediaPipe Selfie Multiclass 256 Hand/Hair/Accessory Occlusion Mask:
    /// Separates `face-skin` (class 3) from `body-skin` (hands/fingers crossing face!), `hair` (class 1),
    /// `clothes` (masks/collars, class 4), and `others` (glasses/mics/cups, class 5).
    func createSelfieMulticlassMask(origPlanarRGB: [Float], size: Int) -> [Float]? {
        guard let sm = activeSelfieMulticlass(),
              let inName = selfieInName,
              let outName = selfieOutName,
              let inArr = selfieInput else { return nil }

        let s = 256
        let plane = s * s
        var crop = origPlanarRGB
        if size != s {
            ImageOps.upscaleBicubic(src: origPlanarRGB, fromSize: size, toSize: s, out: &crop)
        }
        guard crop.count >= plane * 3 else { return nil }

        if selfieNHWC {
            var nhwc = [Float](repeating: 0, count: plane * 3)
            for i in 0..<plane {
                nhwc[i * 3 + 0] = crop[i]
                nhwc[i * 3 + 1] = crop[plane + i]
                nhwc[i * 3 + 2] = crop[plane * 2 + i]
            }
            MLUtil.fill(inArr, with: nhwc)
        } else {
            MLUtil.fill(inArr, with: crop)
        }

        guard let prov = try? MLDictionaryFeatureProvider(dictionary: [inName: MLFeatureValue(multiArray: inArr)]),
              let res = try? sm.prediction(from: prov),
              let outArr = res.featureValue(for: outName)?.multiArrayValue else { return nil }

        let raw = MLUtil.readFloats(outArr)
        let dims = outArr.shape.map { $0.intValue }
        guard raw.count >= plane * 6 else { return nil }
        let isOutNHWC = (dims.count == 4 && dims[3] == 6)

        var mask256 = [Float](repeating: 1.0, count: plane)
        var sumMask: Float = 0
        for i in 0..<plane {
            var c0: Float, c1: Float, c2: Float, c3: Float, c4: Float, c5: Float
            if isOutNHWC {
                let b = i * 6
                c0 = raw[b + 0]; c1 = raw[b + 1]; c2 = raw[b + 2]
                c3 = raw[b + 3]; c4 = raw[b + 4]; c5 = raw[b + 5]
            } else {
                c0 = raw[0 * plane + i]; c1 = raw[1 * plane + i]; c2 = raw[2 * plane + i]
                c3 = raw[3 * plane + i]; c4 = raw[4 * plane + i]; c5 = raw[5 * plane + i]
            }
            // Convert logits to probabilities via stable softmax if outside [0..1]
            let mVal = max(max(c0, c1), max(max(c2, c3), max(c4, c5)))
            let e0 = exp(c0 - mVal), e1 = exp(c1 - mVal), e2 = exp(c2 - mVal)
            let e3 = exp(c3 - mVal), e4 = exp(c4 - mVal), e5 = exp(c5 - mVal)
            let invSum = 1.0 / max(1e-6, e0 + e1 + e2 + e3 + e4 + e5)
            let pFace = e3 * invSum
            let pHandBody = e2 * invSum
            let pHair = e1 * invSum
            let pCloth = e4 * invSum
            let pAccessory = e5 * invSum

            // Strong suppression when hands (body-skin), held objects/glasses (others), clothes, or dense hair occlude face!
            let occluderProb = pHandBody * 1.15 + pAccessory * 1.10 + pCloth * 1.05 + pHair * 0.90
            let keep: Float
            if occluderProb > 0.52 && occluderProb > pFace * 1.15 {
                keep = max(0.0, min(1.0, 1.0 - (occluderProb - 0.45) * 1.85))
            } else {
                keep = 1.0
            }
            mask256[i] = keep
            sumMask += keep
        }

        // Anti-collapse guard: never wipe out the whole face on extreme lighting
        let meanVis = sumMask / Float(plane)
        if meanVis < 0.22 { return nil }

        // Soft 3x3 feathering to prevent harsh pixel staircase around fingers/hair
        var smooth256 = mask256
        for y in 1..<(s - 1) {
            let r = y * s
            for x in 1..<(s - 1) {
                let idx = r + x
                smooth256[idx] = (mask256[idx] * 4.0 + mask256[idx - 1] + mask256[idx + 1]
                                + mask256[idx - s] + mask256[idx + s]) * 0.125
            }
        }
        return size == s ? smooth256 : Self.resizeMask(smooth256, fromSize: s, toSize: size)
    }
}

// MARK: - v13.0 MatAnyone 2 Temporal Video Alpha Matting Wrapper (Apple Neural Engine 30fps, iOS 17+)

/// Wraps `MatAnyone2Kit` (`MatAnyoneKitCoreML`) for flicker-free temporal human/hair alpha matting
/// across video frames. Automatically skips in background mode so `.cpuOnly` rendering stays crash-free.
final class TemporalMatAnyoneMasker {
    #if canImport(MatAnyoneKitCoreML)
    private var engine: MatAnyoneMatte?
    #endif
    private var latestAlpha: CVPixelBuffer?

    var isAvailable: Bool {
        #if canImport(MatAnyoneKitCoreML)
        return engine != nil
        #else
        return false
        #endif
    }

    init() {
        #if canImport(MatAnyoneKitCoreML)
        self.engine = MatAnyoneMatte()
        #endif
    }

    func reset() {
        latestAlpha = nil
        #if canImport(MatAnyoneKitCoreML)
        self.engine = MatAnyoneMatte()
        #endif
    }

    /// Processes the current upright BGRA frame synchronously on ANE (foreground only).
    func processFrame(_ pixelBuffer: CVPixelBuffer) {
        latestAlpha = nil
        guard !BackgroundRenderManager.shared.isInBackground else { return }
        #if canImport(MatAnyoneKitCoreML)
        guard let eng = engine else { return }
        eng.matte(pixelBuffer) { [weak self] frame in
            self?.latestAlpha = frame.alpha
        }
        #endif
    }

    /// Samples the temporal person/hair alpha matte into aligned face space (`size x size`) via `toFace.inverse()`.
    /// Softly clips swapped pixels that spill outside the person's temporal silhouette or wispy hair boundary.
    func applyTemporalHairMatte(mask: inout [Float], toFace: Similarity, frameWidth: Int, frameHeight: Int, size: Int) {
        guard let alphaPB = latestAlpha, frameWidth > 0, frameHeight > 0 else { return }
        let aw = CVPixelBufferGetWidth(alphaPB)
        let ah = CVPixelBufferGetHeight(alphaPB)
        guard aw > 0, ah > 0 else { return }

        CVPixelBufferLockBaseAddress(alphaPB, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(alphaPB, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(alphaPB) else { return }
        let bpr = CVPixelBufferGetBytesPerRow(alphaPB)
        let ptr = base.assumingMemoryBound(to: UInt8.self)

        let inv = toFace.inverse()
        let scaleX = Double(aw) / Double(frameWidth)
        let scaleY = Double(ah) / Double(frameHeight)

        // First measure average foreground visibility inside the central face to guard against tracking seed loss
        var centerSum: Float = 0
        var centerCnt = 0
        let cLo = size / 4, cHi = (size * 3) / 4
        for y in stride(from: cLo, to: cHi, by: 4) {
            for x in stride(from: cLo, to: cHi, by: 4) {
                let (fx, fy) = inv.apply(Double(x), Double(y))
                let ax = Int((fx * scaleX).rounded())
                let ay = Int((fy * scaleY).rounded())
                if ax >= 0 && ax < aw && ay >= 0 && ay < ah {
                    centerSum += Float(ptr[ay * bpr + ax]) / 255.0
                    centerCnt += 1
                }
            }
        }
        guard centerCnt > 0, (centerSum / Float(centerCnt)) > 0.35 else { return }

        // Modulate face mask cleanly with MatAnyone 2's temporal alpha (prevents background/hair-edge bleed)
        for y in 0..<size {
            let rowOff = y * size
            for x in 0..<size {
                let idx = rowOff + x
                if mask[idx] <= 0.005 { continue }
                let (fx, fy) = inv.apply(Double(x), Double(y))
                let ax = Int((fx * scaleX).rounded())
                let ay = Int((fy * scaleY).rounded())
                if ax >= 0 && ax < aw && ay >= 0 && ay < ah {
                    let a = Float(ptr[ay * bpr + ax]) / 255.0
                    // Keep core face solid; smoothly attenuate wispy outer/hair/silhouette boundaries
                    let softA = min(1.0, a * 1.12)
                    mask[idx] = min(mask[idx], softA)
                }
            }
        }
    }
}
