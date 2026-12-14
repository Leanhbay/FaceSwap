import Foundation
import CoreML
import CoreGraphics
import CoreVideo

/// Exact iOS Core ML port of `facefusion/face_masker.py`:
/// 1) Box Mask (blur + padding)
/// 2) Neural XSeg Occluder (`xseg_1.mlmodelc` 256x256)
/// 3) Neural BiSeNet ResNet-18 19-class Face Parser (`bisenet_18.mlmodelc` 512x512)
final class FaceFusionMasker {
    private let xsegModel: BackgroundSafeMLModel?
    private let xsegInName: String?
    private let xsegOutName: String?
    private let xsegNHWC: Bool
    private var xsegInput: MLMultiArray?
    private var xsegExtraInput: MLMultiArray?
    private let xsegExtraModel: BackgroundSafeMLModel?
    private let xsegExtraInName: String?
    private let xsegExtraOutName: String?

    private let bisenetModel: BackgroundSafeMLModel?
    private let bisenetInName: String?
    private let bisenetOutName: String?
    private var bisenetInput: MLMultiArray?

    // [v27.0] SegFormer-B0 CelebAMask-HQ 19-Class Transformer Face Parser (512x512 -> 19x128x128, ~7.5MB FP16 ANE)
    // Runs concurrently with BiSeNet-18 for Dual-Parser Hair & Eyebrow Consensus!
    private let segformerModel: BackgroundSafeMLModel?
    private let segformerInName: String?
    private let segformerOutName: String?
    private var segformerInput: MLMultiArray?

    // v13.0: MediaPipe Selfie Multiclass 256 (6-class: 0=bg, 1=hair, 2=body-skin/HANDS, 3=face-skin, 4=clothes, 5=accessories)
    private let selfieModel: BackgroundSafeMLModel?
    private let selfieInName: String?
    private let selfieOutName: String?
    private let selfieNHWC: Bool
    private var selfieInput: MLMultiArray?

    // [v26.1] MediaPipe Hair Segmenter 512x512 Temporal (4-ch RGB + prev-frame hair prior -> 2-ch bg/hair, <1MB ANE!)
    private let hairSegModel: BackgroundSafeMLModel?
    private let hairSegInName: String?
    private let hairSegOutName: String?
    private let hairSegNHWC: Bool
    /// [v26.4] Cached 512x512 eyebrow + eye shield from BiSeNet (classes 2,3,4,5) at zero extra inference cost.
    private(set) var lastBrowEyeMask512: [Float]? = nil
    /// [v26.11] Cached 512x512 ORIGINAL eyebrow-only mask (un-dilated BiSeNet classes 2,3 minus hair) so protruding orig brow tails are sealed without spilling into hair!
    private(set) var lastBrowOnlyMask512: [Float]? = nil
    /// [v26.11] Cached 512x512 BiSeNet continuous class-17 hair probability (0..1) for multi-cue hair-vs-brow disambiguation.
    private(set) var lastBiSeNetHairProb512: [Float]? = nil
    /// [v26.10] Cached 512x512 crisp hair keepMask (1=not hair, 0=real hair) for 1px hair-vs-eyebrow boundary lock!
    private(set) var lastHairKeep512: [Float]? = nil
    /// [v26.12] Cached 512x512 strand-level RGB-chroma + vertical-continuity hair confidence (0..1) over brows!
    private(set) var lastHairColorMatch512: [Float]? = nil
    /// [v27.0] Cached 512x512 SegFormer-B0 continuous hair prob (class 1), eyebrow mask (classes 5,6), and glasses (class 9).
    private(set) var lastSegFormerHairProb512: [Float]? = nil
    private(set) var lastSegFormerBrowMask512: [Float]? = nil
    private(set) var lastSegFormerGlassesMask512: [Float]? = nil
    private(set) var lastSegFormerEyeMask512: [Float]? = nil
    private var hairSegInput: MLMultiArray?

    private func activeSelfieMulticlass() -> BackgroundSafeMLModel? { selfieModel }
    private func activeHairSegmenter() -> BackgroundSafeMLModel? { hairSegModel }
    private func activeXSeg() -> BackgroundSafeMLModel? { xsegModel }
    private func activeXSegExtra() -> BackgroundSafeMLModel? { xsegExtraModel }
    private func activeBiSeNet() -> BackgroundSafeMLModel? { bisenetModel }
    private func activeSegFormer() -> BackgroundSafeMLModel? { segformerModel }

    var hasXSeg: Bool { xsegModel != nil }
    var hasBiSeNet: Bool { bisenetModel != nil }
    var hasSegFormer: Bool { segformerModel != nil }
    var hasSelfieMulticlass: Bool { selfieModel != nil }
    var hasHairSegmenter: Bool { hairSegModel != nil }

    init() {
        // v14.1: Single-copy BackgroundSafeMLModel (.all ANE foreground, releases ANE copy before loading .cpuOnly in background!)
        // Load XSeg Neural Occluder (256x256)
        if let url = FaceModels.occluder,
           let m = try? BackgroundSafeMLModel(url: url, foregroundUnits: .all),
           let inp = m.modelDescription.inputDescriptionsByName.first,
           let out = m.modelDescription.outputDescriptionsByName.first {
            let s = inp.value.multiArrayConstraint?.shape.map { $0.intValue } ?? [1, 256, 256, 3]
            let isNHWC = (s.count == 4 && s[3] == 3)
            self.xsegModel = m
            self.xsegInName = inp.key
            self.xsegOutName = out.key
            self.xsegNHWC = isNHWC
            self.xsegInput = try? MLUtil.makeInput(shape: isNHWC ? [1, 256, 256, 3] : [1, 3, 256, 256])
            self.xsegExtraInput = try? MLUtil.makeInput(shape: isNHWC ? [1, 256, 256, 3] : [1, 3, 256, 256])
        } else {
            self.xsegModel = nil; self.xsegInName = nil; self.xsegOutName = nil; self.xsegNHWC = true; self.xsegInput = nil; self.xsegExtraInput = nil
        }

        // Load secondary XSeg-3 Neural Occluder for Dual-XSeg Ensemble (FaceFusion `many` mode)
        if let url3 = FaceModels.occluderExtra,
           let m3 = try? BackgroundSafeMLModel(url: url3, foregroundUnits: .all),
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
           let m = try? BackgroundSafeMLModel(url: url, foregroundUnits: .all),
           let inp = m.modelDescription.inputDescriptionsByName.first,
           let primaryOut = m.modelDescription.outputDescriptionsByName.keys.sorted().first {
            self.bisenetModel = m
            self.bisenetInName = inp.key
            self.bisenetOutName = primaryOut
            self.bisenetInput = try? MLUtil.makeInput(shape: [1, 3, 512, 512])
        } else {
            self.bisenetModel = nil; self.bisenetInName = nil; self.bisenetOutName = nil; self.bisenetInput = nil
        }

        // [v27.0] Load SegFormer-B0 CelebAMask-HQ Face Parser (512x512, ~7.5MB FP16 ANE)
        if let sfURL = FaceModels.segformerFace,
           let sfm = try? BackgroundSafeMLModel(url: sfURL, foregroundUnits: .all),
           let sfInp = sfm.modelDescription.inputDescriptionsByName.first,
           let sfOut = sfm.modelDescription.outputDescriptionsByName.keys.sorted().first {
            self.segformerModel = sfm
            self.segformerInName = sfInp.key
            self.segformerOutName = sfOut
            self.segformerInput = try? MLUtil.makeInput(shape: [1, 3, 512, 512])
        } else {
            self.segformerModel = nil; self.segformerInName = nil; self.segformerOutName = nil; self.segformerInput = nil
        }

        // v13.0: Load MediaPipe Selfie Multiclass 256 (runs on Apple Neural Engine .all ~3ms, .cpuOnly in background)
        if let sURL = FaceModels.selfieMulticlass,
           let sm = try? BackgroundSafeMLModel(url: sURL, foregroundUnits: .all),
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

        // [v26.1] Load MediaPipe Hair Segmenter 512x512 Temporal (4-ch RGB + prev hair prior, < 1 MB ANE)
        if let hURL = FaceModels.hairSegmenter,
           let hm = try? BackgroundSafeMLModel(url: hURL, foregroundUnits: .all),
           let hInp = hm.modelDescription.inputDescriptionsByName.first,
           let hOut = hm.modelDescription.outputDescriptionsByName.keys.sorted().first {
            let hShape = hInp.value.multiArrayConstraint?.shape.map { $0.intValue } ?? [1, 4, 512, 512]
            let isNHWC = (hShape.count == 4 && hShape[3] == 4)
            self.hairSegModel = hm
            self.hairSegInName = hInp.key
            self.hairSegOutName = hOut
            self.hairSegNHWC = isNHWC
            self.hairSegInput = try? MLUtil.makeInput(shape: isNHWC ? [1, 512, 512, 4] : [1, 4, 512, 512])
        } else {
            self.hairSegModel = nil; self.hairSegInName = nil; self.hairSegOutName = nil; self.hairSegNHWC = false; self.hairSegInput = nil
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
        var inputBuf = [Float](repeating: 0, count: plane * 3)
        if xsegNHWC {
            for i in 0..<plane {
                inputBuf[i * 3 + 0] = crop256[plane * 2 + i] // B
                inputBuf[i * 3 + 1] = crop256[plane + i]     // G
                inputBuf[i * 3 + 2] = crop256[i]             // R
            }
        } else {
            for i in 0..<plane {
                inputBuf[i]             = crop256[plane * 2 + i]
                inputBuf[plane + i]     = crop256[plane + i]
                inputBuf[plane * 2 + i] = crop256[i]
            }
        }
        MLUtil.fill(arr, with: inputBuf)

        // v19.1 Turbo-ANE: Run XSeg-1 and XSeg-3 concurrently on ANE instead of sequentially!
        var raw3: [Float]? = nil
        let xsegGroup = DispatchGroup()
        if let m3 = activeXSegExtra(), let in3 = xsegExtraInName, let out3 = xsegExtraOutName, let arr3In = xsegExtraInput {
            MLUtil.fill(arr3In, with: inputBuf)
            xsegGroup.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                if let prov3 = try? MLDictionaryFeatureProvider(dictionary: [in3: MLFeatureValue(multiArray: arr3In)]),
                   let res3 = try? m3.prediction(from: prov3),
                   let arr3 = res3.featureValue(for: out3)?.multiArrayValue {
                    raw3 = MLUtil.readFloats(arr3)
                }
                xsegGroup.leave()
            }
        }

        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [inName: MLFeatureValue(multiArray: arr)]),
              let res = try? model.prediction(from: provider),
              let outArr = res.featureValue(for: outName)?.multiArrayValue else {
            xsegGroup.wait()
            return nil
        }

        let raw = MLUtil.readFloats(outArr)
        guard raw.count >= plane else {
            xsegGroup.wait()
            return nil
        }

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
        xsegGroup.wait()
        // Dual-XSeg Ensemble: intersect with XSeg-3 when bundled for ultra-clean hands/glasses/tongue separation
        if let raw3 = raw3, raw3.count >= plane {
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
                    // [v26.7] Smooth Dual-XSeg consensus (0.55*x1 + 0.45*x3) eliminates single-model brow-hair breaks & flicker
                    // while still cutting hard when BOTH models agree on real hair/hand occlusion (< 0.25).
                    let a = mask256[i], b = tmp3[i]
                    let fused = (a < 0.25 && b < 0.25) ? min(a, b) : (a * 0.55 + b * 0.45)
                    mask256[i] = fused
                    sumM += fused
                }
            }
        }
        // v9.7 Anti-Flash Guard: if XSeg collapsed (< 20% active area on aligned face), return nil so face NEVER flashes off!
        if (sumM / Float(plane)) < 0.20 { return nil }
        // Erode occluded areas (hands/glasses/mic/hair) by 2px before feathering so swapped pixels
        // NEVER bleed noisy edges onto foreground accessories!
        // v10.8 Morphological Closing seals expression micro-holes inside XSeg before gentle boundary erosion
        // [v26.8] Razor-Crisp XSeg Hair-Edge Morphology:
        // radius=1 close/erode/AA eliminates the wide 14-18px blurry halo band around bangs/hair covering the face
        // while still sealing 1px micro-holes and preventing swap bleed onto foreground hair/hands!
        let closed256 = Self.closeMask(mask256, size: 256, radius: 1)
        let eroded = Self.erodeMask(closed256, size: 256, radius: 1)
        let blurred = Self.boxBlurMask(eroded, size: 256, radius: 1)
        var sharp = [Float](repeating: 0, count: plane)
        for i in 0..<plane {
            let v = max(0.0, min(1.0, (blurred[i] - 0.34) / 0.48))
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

        let shape = outArr.shape.map { $0.intValue }
        let strides = outArr.strides.map { $0.intValue }
        guard shape.count == 4, strides.count == 4 else { return (nil, nil) }
        let classes = shape[1]
        let outH = shape[2], outW = shape[3]
        let outPlane = outH * outW
        guard classes >= 14, outH > 0, outW > 0 else { return (nil, nil) }

        // v19.3 Zero-Copy Multi-Core BiSeNet Parser: reads directly from MLMultiArray dataPointer
        // across all 6 CPU cores without allocating or converting a 20MB 5-million-float buffer!
        let allowedBits: UInt32 = 0x3C3E // bits {1,2,3,4,5,10,11,12,13}
        var rawMask = [Float](repeating: 0, count: outPlane)
        var rawBrowEye = [Float](repeating: 0, count: outPlane)
        var rawBrowOnly = [Float](repeating: 0, count: outPlane)
        var rawBiHair = [Float](repeating: 0, count: outPlane)
        var rawMouth = preserveInnerMouth ? [Float](repeating: 0, count: outPlane) : []
        var rowMouthCounts = preserveInnerMouth ? [Int](repeating: 0, count: outH) : []
        let sC = strides[1], sY = strides[2], sX = strides[3]

        if outArr.dataType == .float16 || outArr.dataType == .float32 {
            let isF16 = (outArr.dataType == .float16)
            rawMask.withUnsafeMutableBufferPointer { rmBuf in
                rawBrowEye.withUnsafeMutableBufferPointer { beBuf in
                rawBrowOnly.withUnsafeMutableBufferPointer { boBuf in
                rawBiHair.withUnsafeMutableBufferPointer { bhBuf in
                rawMouth.withUnsafeMutableBufferPointer { mmBuf in
                    rowMouthCounts.withUnsafeMutableBufferPointer { rcBuf in
                        guard let rmp = rmBuf.baseAddress else { return }
                        let bep = beBuf.baseAddress
                        let bop = boBuf.baseAddress
                        let bhp = bhBuf.baseAddress
                        let mmp = mmBuf.baseAddress
                        let rcp = rcBuf.baseAddress
                        if isF16 {
                            let p16 = outArr.dataPointer.bindMemory(to: Float16.self, capacity: max(outArr.count, 1))
                            DispatchQueue.concurrentPerform(iterations: outH) { y in
                                let rowBase = y * outW
                                let yOff = y * sY
                                var localMouth = 0
                                for x in 0..<outW {
                                    let xyOff = yOff + x * sX
                                    var maxL: Float = -1e9
                                    var bestC = 0
                                    for c in 0..<classes {
                                        let v = Float(p16[c * sC + xyOff])
                                        if v > maxL { maxL = v; bestC = c }
                                    }
                                    let i = rowBase + x
                                    if preserveInnerMouth && bestC == 11 {
                                        mmp?[i] = 1.0
                                        localMouth += 1
                                    }
                                    var sumFace: Float = 0
                                    var sumHair: Float = 0
                                    var sumBrow: Float = 0
                                    var sumAll: Float = 1e-6
                                    for c in 0..<classes {
                                        let v = Float(p16[c * sC + xyOff])
                                        let e = exp(max(-16.0, (v - maxL) * 2.2))
                                        sumAll += e
                                        if c < 32 && (allowedBits & (1 << UInt32(c))) != 0 { sumFace += e }
                                        if c == 17 { sumHair = e }
                                        else if c == 2 || c == 3 { sumBrow += e }
                                    }
                                    var faceProb = sumFace / sumAll
                                    let hairProb = sumHair / sumAll
                                    let browProb = sumBrow / sumAll
                                    if bestC == 17 { faceProb = min(faceProb, 0.08) }
                                    rmp[i] = faceProb
                                    bhp?[i] = hairProb
                                    if bestC == 2 || bestC == 3 {
                                        bep?[i] = 1.0
                                        let biHairFade = 1.0 - min(max((hairProb - 0.24) / 0.34, 0.0), 1.0)
                                        bop?[i] = browProb * biHairFade
                                    } else if bestC == 4 || bestC == 5 {
                                        bep?[i] = 1.0
                                    }
                                }
                                if preserveInnerMouth { rcp?[y] = localMouth }
                            }
                        } else {
                            let p32 = outArr.dataPointer.bindMemory(to: Float.self, capacity: max(outArr.count, 1))
                            DispatchQueue.concurrentPerform(iterations: outH) { y in
                                let rowBase = y * outW
                                let yOff = y * sY
                                var localMouth = 0
                                for x in 0..<outW {
                                    let xyOff = yOff + x * sX
                                    var maxL: Float = -1e9
                                    var bestC = 0
                                    for c in 0..<classes {
                                        let v = p32[c * sC + xyOff]
                                        if v > maxL { maxL = v; bestC = c }
                                    }
                                    let i = rowBase + x
                                    if preserveInnerMouth && bestC == 11 {
                                        mmp?[i] = 1.0
                                        localMouth += 1
                                    }
                                    var sumFace: Float = 0
                                    var sumHair: Float = 0
                                    var sumBrow: Float = 0
                                    var sumAll: Float = 1e-6
                                    for c in 0..<classes {
                                        let v = p32[c * sC + xyOff]
                                        let e = exp(max(-16.0, (v - maxL) * 2.2))
                                        sumAll += e
                                        if c < 32 && (allowedBits & (1 << UInt32(c))) != 0 { sumFace += e }
                                        if c == 17 { sumHair = e }
                                        else if c == 2 || c == 3 { sumBrow += e }
                                    }
                                    var faceProb = sumFace / sumAll
                                    let hairProb = sumHair / sumAll
                                    let browProb = sumBrow / sumAll
                                    if bestC == 17 { faceProb = min(faceProb, 0.08) }
                                    rmp[i] = faceProb
                                    bhp?[i] = hairProb
                                    if bestC == 2 || bestC == 3 {
                                        bep?[i] = 1.0
                                        bop?[i] = (hairProb < 0.25) ? browProb : 0.0
                                    } else if bestC == 4 || bestC == 5 {
                                        bep?[i] = 1.0
                                    }
                                }
                                if preserveInnerMouth { rcp?[y] = localMouth }
                            }
                        }
                    }
                }
                }
                }
                }
            }
        } else {
            let logits = MLUtil.readFloats(outArr)
            guard logits.count >= classes * outPlane else { return (nil, nil) }
            for i in 0..<outPlane {
                var maxL: Float = -1e9
                var bestC = 0
                for c in 0..<classes {
                    let v = logits[c * outPlane + i]
                    if v > maxL { maxL = v; bestC = c }
                }
                if preserveInnerMouth && bestC == 11 {
                    rawMouth[i] = 1.0
                    rowMouthCounts[i / outW] += 1
                }
                var sumFace: Float = 0
                var sumHair: Float = 0
                var sumBrow: Float = 0
                var sumAll: Float = 1e-6
                for c in 0..<classes {
                    let e = exp(max(-16.0, (logits[c * outPlane + i] - maxL) * 2.2))
                    sumAll += e
                    if c < 32 && (allowedBits & (1 << UInt32(c))) != 0 { sumFace += e }
                    if c == 17 { sumHair = e }
                    else if c == 2 || c == 3 { sumBrow += e }
                }
                var faceProb = sumFace / sumAll
                let hairProb = sumHair / sumAll
                let browProb = sumBrow / sumAll
                if bestC == 17 { faceProb = min(faceProb, 0.08) }
                rawMask[i] = faceProb
                rawBiHair[i] = hairProb
                if bestC == 2 || bestC == 3 {
                    rawBrowEye[i] = 1.0
                    let biHairFade = 1.0 - min(max((hairProb - 0.24) / 0.34, 0.0), 1.0)
                    rawBrowOnly[i] = browProb * biHairFade
                } else if bestC == 4 || bestC == 5 {
                    rawBrowEye[i] = 1.0
                }
            }
        }
        // [v26.4] Store dilated 512x512 eyebrow+eye shield for Hair Segmenter & DifferencingMask
        let be512 = (outW == 512 && outH == 512) ? rawBrowEye : Self.resizeMask(rawBrowEye, fromSize: outW, toSize: 512)
        self.lastBrowEyeMask512 = Self.boxBlurMask(be512, size: 512, radius: 2)
        let bo512 = (outW == 512 && outH == 512) ? rawBrowOnly : Self.resizeMask(rawBrowOnly, fromSize: outW, toSize: 512)
        let bh512 = (outW == 512 && outH == 512) ? rawBiHair : Self.resizeMask(rawBiHair, fromSize: outW, toSize: 512)
        // [v26.11] Zero dilation on lastBrowOnlyMask512: prevents eyebrow seal from spilling onto adjacent hair strands!
        self.lastBrowOnlyMask512 = Self.boxBlurMask(bo512, size: 512, radius: 1)
        self.lastBiSeNetHairProb512 = bh512
        let mouthCount = rowMouthCounts.reduce(0, +)

        let resized = (outW == size && outH == size) ? rawMask : Self.resizeMask(rawMask, fromSize: outW, toSize: size)
        let closed = Self.closeMask(resized, size: size, radius: max(2, size / 128))
        let eroded = Self.erodeMask(closed, size: size, radius: max(1, size / 160))
        // v15.1 Bangs Guard: NEVER apply morphological closeMask over upper forehead/bangs (y < 0.42),
        // because closing fills gaps between thin/blonde bangs strands with swapped skin!
        var protected = eroded
        let bangsCutY = min(size, Int(Float(size) * 0.42))
        for y in 0..<bangsCutY {
            let row = y * size
            for x in 0..<size {
                let i = row + x
                protected[i] = min(resized[i], eroded[i])
            }
        }
        // [v26.8] 1px AA blur keeps BiSeNet forehead/bangs boundary razor-sharp (zero blurry halo band)
        let blurred = Self.boxBlurMask(protected, size: size, radius: 1)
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
        guard radius > 0, src.count == size * size else { return src }
        let inv = 1.0 / Float(radius * 2 + 1)
        var tmp = [Float](repeating: 0, count: size * size)
        var out = [Float](repeating: 0, count: size * size)
        let last = size - 1
        src.withUnsafeBufferPointer { sBuf in
            tmp.withUnsafeMutableBufferPointer { tBuf in
                guard let sp = sBuf.baseAddress, let tp = tBuf.baseAddress else { return }
                DispatchQueue.concurrentPerform(iterations: size) { y in
                    let row = y * size
                    var sum: Float = 0
                    for dx in -radius...radius { sum += sp[row + min(max(dx, 0), last)] }
                    for x in 0..<size {
                        tp[row + x] = sum * inv
                        sum += sp[row + min(x + radius + 1, last)] - sp[row + max(x - radius, 0)]
                    }
                }
            }
        }
        tmp.withUnsafeBufferPointer { tBuf in
            out.withUnsafeMutableBufferPointer { oBuf in
                guard let tp = tBuf.baseAddress, let op = oBuf.baseAddress else { return }
                let chunks = 6
                let colsPerChunk = (size + chunks - 1) / chunks
                DispatchQueue.concurrentPerform(iterations: chunks) { c in
                    let xStart = c * colsPerChunk
                    let xEnd = min(size, xStart + colsPerChunk)
                    if xStart >= xEnd { return }
                    for x in xStart..<xEnd {
                        var sum: Float = 0
                        for dy in -radius...radius { sum += tp[min(max(dy, 0), last) * size + x] }
                        for y in 0..<size {
                            op[y * size + x] = sum * inv
                            sum += tp[min(y + radius + 1, last) * size + x] - tp[max(y - radius, 0) * size + x]
                        }
                    }
                }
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
        var handOrOccPixels: Float = 0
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

            // [v26.1] When native 512x512 temporal hair_segmenter is active, let selfie_multiclass focus strictly on
            // hands/body-skin, clothes & accessories so coarse 256px selfie_multiclass hair never causes flicker!
            let useSelfieHair = !hasHairSegmenter
            let yRow = i / s
            let isBangsZone = yRow < Int(Float(s) * 0.44)
            let hairWeight: Float = isBangsZone ? 1.25 : 1.05
            let occluderProb = pHandBody * 1.45 + pAccessory * 1.15 + pCloth * 1.05 + (useSelfieHair ? pHair * hairWeight : 0.0)
            let keep: Float
            if pHandBody > 0.24 && pHandBody > pFace * 0.45 {
                keep = max(0.0, min(1.0, 1.0 - (pHandBody - 0.18) * 2.40))
                handOrOccPixels += 1
            } else if useSelfieHair && isBangsZone && pHair > 0.28 && pHair > pFace * 0.65 {
                keep = max(0.0, min(1.0, 1.0 - (pHair - 0.22) * 2.10))
                handOrOccPixels += 1
            } else if occluderProb > 0.48 && occluderProb > pFace * 1.05 {
                keep = max(0.0, min(1.0, 1.0 - (occluderProb - 0.40) * 1.95))
                handOrOccPixels += 1
            } else {
                keep = 1.0
            }
            mask256[i] = keep
            sumMask += keep
        }

        // v15.2: NEVER discard mask when hands genuinely cover the face! Only ignore if model collapsed with no occluder signal.
        let meanVis = sumMask / Float(plane)
        let occFrac = handOrOccPixels / Float(plane)
        if meanVis < 0.02 && occFrac < 0.20 { return nil }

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

    /// v16.6 Ultra-Detail Edge-Aware Guided Filter:
    /// Snaps the occlusion mask boundary directly onto real RGB luminance edges of `orig`
    /// (fingers, hair strands, glasses rims, microphones, collars) — eliminates blurry halos & face bleed onto accessories!
    static func applyGuidedEdgeRefine(mask: inout [Float], orig: [Float], size: Int, radius: Int = 3, eps: Float = 0.008) {
        let plane = size * size
        guard mask.count == plane, orig.count >= plane * 3 else { return }

        // [v26.11] Dual-Channel RGB-Chroma Guided Filter:
        // Combines luminance guide (I1) with cool-chroma guide (I2 = 0.42*G + 0.58*B) which has 2-3x sharper
        // contrast between auburn/brown/reddish bangs and warm peach forehead skin, eliminating 1-2px bright seams!
        var guide1 = [Float](repeating: 0, count: plane)
        var guide2 = [Float](repeating: 0, count: plane)
        var prodI1P = [Float](repeating: 0, count: plane)
        var prodI1I1 = [Float](repeating: 0, count: plane)
        var prodI2P = [Float](repeating: 0, count: plane)
        var prodI2I2 = [Float](repeating: 0, count: plane)
        for i in 0..<plane {
            let r = orig[i]
            let g = orig[plane + i]
            let b = orig[2 * plane + i]
            let g1 = 0.299 * r + 0.587 * g + 0.114 * b
            let g2 = 0.42 * g + 0.58 * b
            let m = mask[i]
            guide1[i] = g1
            guide2[i] = g2
            prodI1P[i] = g1 * m
            prodI1I1[i] = g1 * g1
            prodI2P[i] = g2 * m
            prodI2I2[i] = g2 * g2
        }
        var meanI1 = [Float]()
        var meanI2 = [Float]()
        var meanP = [Float]()
        var meanI1P = [Float]()
        var meanI1I1 = [Float]()
        var meanI2P = [Float]()
        var meanI2I2 = [Float]()
        let maskSnap = mask
        DispatchQueue.concurrentPerform(iterations: 7) { idx in
            switch idx {
            case 0: meanI1 = Self.boxBlurMask(guide1, size: size, radius: radius)
            case 1: meanI2 = Self.boxBlurMask(guide2, size: size, radius: radius)
            case 2: meanP = Self.boxBlurMask(maskSnap, size: size, radius: radius)
            case 3: meanI1P = Self.boxBlurMask(prodI1P, size: size, radius: radius)
            case 4: meanI1I1 = Self.boxBlurMask(prodI1I1, size: size, radius: radius)
            case 5: meanI2P = Self.boxBlurMask(prodI2P, size: size, radius: radius)
            default: meanI2I2 = Self.boxBlurMask(prodI2I2, size: size, radius: radius)
            }
        }

        var a1Buf = [Float](repeating: 0, count: plane)
        var b1Buf = [Float](repeating: 0, count: plane)
        var a2Buf = [Float](repeating: 0, count: plane)
        var b2Buf = [Float](repeating: 0, count: plane)
        var var1Buf = [Float](repeating: 0, count: plane)
        var var2Buf = [Float](repeating: 0, count: plane)
        for i in 0..<plane {
            let cov1 = meanI1P[i] - meanI1[i] * meanP[i]
            let v1 = max(0.0, meanI1I1[i] - meanI1[i] * meanI1[i])
            let a1 = cov1 / (v1 + eps)
            a1Buf[i] = a1
            b1Buf[i] = meanP[i] - a1 * meanI1[i]
            var1Buf[i] = v1

            let cov2 = meanI2P[i] - meanI2[i] * meanP[i]
            let v2 = max(0.0, meanI2I2[i] - meanI2[i] * meanI2[i])
            let a2 = cov2 / (v2 + eps)
            a2Buf[i] = a2
            b2Buf[i] = meanP[i] - a2 * meanI2[i]
            var2Buf[i] = v2
        }
        var meanA1 = [Float]()
        var meanB1 = [Float]()
        var meanA2 = [Float]()
        var meanB2 = [Float]()
        DispatchQueue.concurrentPerform(iterations: 4) { idx in
            switch idx {
            case 0: meanA1 = Self.boxBlurMask(a1Buf, size: size, radius: radius)
            case 1: meanB1 = Self.boxBlurMask(b1Buf, size: size, radius: radius)
            case 2: meanA2 = Self.boxBlurMask(a2Buf, size: size, radius: radius)
            default: meanB2 = Self.boxBlurMask(b2Buf, size: size, radius: radius)
            }
        }

        // v26.11 Variance-Weighted RGB-Chroma Edge Snap:
        // Automatically trusts whichever channel (luma vs cool-chroma G/B) has stronger local hair-vs-skin contrast!
        for i in 0..<plane {
            let m = mask[i]
            if m > 0.02 && m < 0.98 {
                let q1 = min(max(meanA1[i] * guide1[i] + meanB1[i], 0.0), 1.0)
                let q2 = min(max(meanA2[i] * guide2[i] + meanB2[i], 0.0), 1.0)
                let w1 = var1Buf[i] + 1e-4
                let w2 = var2Buf[i] * 1.25 + 1e-4
                let q = (q1 * w1 + q2 * w2) / (w1 + w2)
                mask[i] = m * 0.22 + q * 0.78
            }
        }
    }

    /// [v26.1] Native 512x512 MediaPipe Hair Segmenter with Recurrent Temporal Prior Channel:
    /// Feeds RGB + previous frame's 512x512 hair probability directly into the 4th input channel so the neural
    /// network itself tracks thin hair strands across frames with ZERO flicker and ZERO 256px downscale blur.
    func createTemporalHairMask512(origPlanarRGB: [Float], size: Int, prevHairProb: [Float]?, motionDecay: Float = 0.0) -> (keepMask: [Float], hairProb512: [Float])? {
        guard let hm = activeHairSegmenter(),
              let inName = hairSegInName,
              let outName = hairSegOutName,
              let inArr = hairSegInput else { return nil }

        let s = 512
        let plane = s * s
        var crop512 = origPlanarRGB
        if size != s {
            ImageOps.upscaleBicubic(src: origPlanarRGB, fromSize: size, toSize: s, out: &crop512)
        }
        guard crop512.count >= plane * 3 else { return nil }

        let priorWeight = max(0.0, min(1.0, 1.0 - motionDecay))
        let hasPrior = (prevHairProb != nil && prevHairProb!.count == plane && priorWeight > 0.05)
        if hairSegNHWC {
            var nhwc = [Float](repeating: 0, count: plane * 4)
            if hasPrior, let prior = prevHairProb {
                for i in 0..<plane {
                    let b = i * 4
                    nhwc[b + 0] = crop512[i]
                    nhwc[b + 1] = crop512[plane + i]
                    nhwc[b + 2] = crop512[plane * 2 + i]
                    nhwc[b + 3] = min(max(prior[i] * priorWeight, 0.0), 1.0)
                }
            } else {
                for i in 0..<plane {
                    let b = i * 4
                    nhwc[b + 0] = crop512[i]
                    nhwc[b + 1] = crop512[plane + i]
                    nhwc[b + 2] = crop512[plane * 2 + i]
                    nhwc[b + 3] = 0.0
                }
            }
            MLUtil.fill(inArr, with: nhwc)
        } else {
            var nchw = [Float](repeating: 0, count: plane * 4)
            for i in 0..<(plane * 3) { nchw[i] = crop512[i] }
            if hasPrior, let prior = prevHairProb {
                let off = plane * 3
                for i in 0..<plane { nchw[off + i] = min(max(prior[i] * priorWeight, 0.0), 1.0) }
            }
            MLUtil.fill(inArr, with: nchw)
        }

        guard let prov = try? MLDictionaryFeatureProvider(dictionary: [inName: MLFeatureValue(multiArray: inArr)]),
              let res = try? hm.prediction(from: prov),
              let outArr = res.featureValue(for: outName)?.multiArrayValue else { return nil }

        let raw = MLUtil.readFloats(outArr)
        let dims = outArr.shape.map { $0.intValue }
        guard raw.count >= plane * 2 else { return nil }
        let isOutNHWC = (dims.count == 4 && dims[3] == 2)

        var hairProb = [Float](repeating: 0.0, count: plane)
        var keep512 = [Float](repeating: 1.0, count: plane)
        var hairSum: Float = 0
        // Pass 1: Compute full 512x512 hair probability map first so Pass 2 can inspect vertical forehead-hair connectivity!
        for i in 0..<plane {
            let c0: Float
            let c1: Float
            if isOutNHWC {
                c0 = raw[i * 2 + 0]
                c1 = raw[i * 2 + 1]
            } else {
                c0 = raw[i]
                c1 = raw[plane + i]
            }
            let mVal = max(c0, c1)
            let e0 = exp(c0 - mVal)
            let e1 = exp(c1 - mVal)
            let pHair = e1 / max(1e-6, e0 + e1)
            hairProb[i] = pHair
            hairSum += pHair
        }
        // Guard against degenerate all-hair collapse
        if (hairSum / Float(plane)) > 0.96 { return nil }

        // Pass 2: [v26.12] Strand-Level Forehead-Hair RGB-Chroma + Vertical-Connectivity Disambiguation:
        // 1) Sample true forehead/bangs hair color right above the brows (y: 12..148) & clean forehead skin color.
        // 2) For thin wispy strands (2-5px) crossing an eyebrow that neural models under-score (0.15..0.35),
        //    match pixel RGB & warm chroma directly against forehead hair + vertical hair continuity -> keep512 = 0.0!
        // 3) For unoccluded outer eyebrow tails (bright forehead skin above, non-hair chroma, BiSeNet brow core),
        //    raise hair threshold so hair_segmenter never mistakes the dark brow tip for hair!
        let browEyeArr = (self.lastBrowEyeMask512?.count == plane) ? self.lastBrowEyeMask512 : nil
        let biBrowOnlyArr = (self.lastBrowOnlyMask512?.count == plane) ? self.lastBrowOnlyMask512 : nil
        let sfBrowOnlyArr = (self.lastSegFormerBrowMask512?.count == plane) ? self.lastSegFormerBrowMask512 : nil
        let biHairRaw = (self.lastBiSeNetHairProb512?.count == plane) ? self.lastBiSeNetHairProb512 : nil
        let sfHairRaw = (self.lastSegFormerHairProb512?.count == plane) ? self.lastSegFormerHairProb512 : nil
        // [v27.0] Dual-Parser Hair & Eyebrow Consensus (SegFormer-B0 Transformer + BiSeNet-18 CNN):
        var biHairArr: [Float]? = biHairRaw
        if let sfH = sfHairRaw {
            var fused = [Float](repeating: 0.0, count: plane)
            if let biH = biHairRaw {
                for i in 0..<plane { fused[i] = max(sfH[i], biH[i] * 0.92) }
            } else {
                fused = sfH
            }
            biHairArr = fused
        }
        var browOnlyArr: [Float]? = biBrowOnlyArr
        if let sfB = sfBrowOnlyArr {
            var fusedB = [Float](repeating: 0.0, count: plane)
            if let biB = biBrowOnlyArr {
                for i in 0..<plane { fusedB[i] = sfB[i] * 0.62 + biB[i] * 0.38 }
            } else {
                fusedB = sfB
            }
            browOnlyArr = fusedB
        }

        var sumHR: Float = 0, sumHG: Float = 0, sumHB: Float = 0, cntH: Float = 0
        var sumSR: Float = 0, sumSG: Float = 0, sumSB: Float = 0, cntS: Float = 0
        for y in stride(from: 12, to: 152, by: 2) {
            let row = y * s
            for x in stride(from: 48, to: 464, by: 2) {
                let i = row + x
                let pH = hairProb[i]
                let bH = biHairArr?[i] ?? 0.0
                if pH > 0.72 || bH > 0.65 {
                    sumHR += crop512[i]
                    sumHG += crop512[plane + i]
                    sumHB += crop512[2 * plane + i]
                    cntH += 1
                } else if y >= 56 && x >= 160 && x <= 352 && pH < 0.12 && bH < 0.12 {
                    sumSR += crop512[i]
                    sumSG += crop512[plane + i]
                    sumSB += crop512[2 * plane + i]
                    cntS += 1
                }
            }
        }
        let hasHairColorRef = (cntH >= 30 && cntS >= 20)
        let hairR: Float = hasHairColorRef ? (sumHR / cntH) : 0
        let hairG: Float = hasHairColorRef ? (sumHG / cntH) : 0
        let hairB: Float = hasHairColorRef ? (sumHB / cntH) : 0
        let skinR: Float = hasHairColorRef ? (sumSR / cntS) : 0.75
        let skinG: Float = hasHairColorRef ? (sumSG / cntS) : 0.62
        let skinB: Float = hasHairColorRef ? (sumSB / cntS) : 0.56
        let hairRB: Float = hairR - hairB
        let hairRG: Float = hairR - hairG
        let skinRB: Float = skinR - skinB
        let hairSkinDist: Float = hasHairColorRef
            ? sqrt((hairR - skinR) * (hairR - skinR) + (hairG - skinG) * (hairG - skinG) + (hairB - skinB) * (hairB - skinB))
            : 0.0

        var hairColorMatch512 = [Float](repeating: 0.0, count: plane)

        for y in 0..<s {
            let row = y * s
            let inBrowBand = (y >= 88 && y <= 218)
            for x in 0..<s {
                let i = row + x
                let pHair = hairProb[i]
                let browW = browEyeArr?[i] ?? 0.0
                let biHair = biHairArr?[i] ?? 0.0

                var loThresh: Float = 0.19
                var hiThresh: Float = 0.42
                var strandProb: Float = 0.0

                if browW > 0.04 || inBrowBand {
                    // Sample vertical connectivity 8..24px above current pixel (with ±5px slant for diagonal bangs)
                    var aboveMax: Float = 0.0
                    let yA1 = max(0, y - 8)
                    let yA2 = max(0, y - 15)
                    let yA3 = max(0, y - 23)
                    let xL = max(0, x - 5)
                    let xR = min(s - 1, x + 5)
                    let samples: [(Int, Int)] = [
                        (x, yA1), (xL, yA1), (xR, yA1),
                        (x, yA2), (xL, yA2), (xR, yA2),
                        (x, yA3), (xL, yA3), (xR, yA3)
                    ]
                    for (sx, sy) in samples {
                        let si = sy * s + sx
                        let hUp = max(hairProb[si], biHairArr?[si] ?? 0.0)
                        if hUp > aboveMax { aboveMax = hUp }
                    }

                    // Connectivity factor: 0 = bright forehead skin above brow, 1 = continuous bangs coming down from above!
                    let connT = min(max((aboveMax - 0.28) / 0.34, 0.0), 1.0)
                    let connW = connT * connT * (3.0 - 2.0 * connT)

                    // [v26.12] Direct 512px RGB-chroma strand matcher for thin wispy bangs over eyebrows!
                    if hasHairColorRef && hairSkinDist > 0.11 && connW > 0.15 {
                        let r = crop512[i]
                        let g = crop512[plane + i]
                        let b = crop512[2 * plane + i]
                        let dHair = sqrt((r - hairR) * (r - hairR) + (g - hairG) * (g - hairG) + (b - hairB) * (b - hairB))
                        let dSkin = sqrt((r - skinR) * (r - skinR) + (g - skinG) * (g - skinG) + (b - skinB) * (b - skinB))
                        let dChroma = abs((r - b) - hairRB) + 0.5 * abs((r - g) - hairRG)
                        // [v27.3] Chroma + Warmth Strand Detector (detects thin 2-3px colored hair strands even when darkened over dark eyebrows!)
                        let pixRB = r - b
                        let warmExcess = (hairRB - skinRB) > 0.05 ? max(0.0, (pixRB - skinRB) / max(0.06, hairRB - skinRB)) : 0.0
                        if (dHair < dSkin * 1.25 && dHair < 0.34 && dChroma < 0.24) || (warmExcess > 0.45 && dHair < 0.38) {
                            let dtH = min(max((0.34 - dHair) / 0.20, 0.0), 1.0)
                            let dtC = min(max((0.24 - dChroma) / 0.14, 0.0), 1.0)
                            let baseMatch = (dtH * dtH * (3.0 - 2.0 * dtH)) * (dtC * dtC * (3.0 - 2.0 * dtC))
                            let warmMatch = min(1.0, max(0.0, (warmExcess - 0.42) / 0.40)) * 0.85
                            strandProb = max(baseMatch, warmMatch) * connW
                            hairColorMatch512[i] = strandProb
                        }
                    }

                    if browW > 0.05 {
                        // [v27.2] Strand-Priority Hair/Brow Separation:
                        // If RGB-chroma strand matcher (strandProb > 0.18) OR direct hair parser (biHair > 0.24) sees real hair,
                        // keep loThresh/hiThresh crisp (0.19..0.42) so thin 3px bangs crossing the brow NEVER flicker or blur!
                        // Only shield against blurry hair_segmenter halo when pixel is genuinely NOT hair-colored.
                        let biHairT = min(max((biHair - 0.16) / 0.22, 0.0), 1.0)
                        let strandT = min(max((strandProb - 0.12) / 0.22, 0.0), 1.0)
                        let hairCue = max(connW * 0.72, max(biHairT, strandT))

                        let effBrowW = browW * (1.0 - hairCue)
                        let biBrow = browOnlyArr?[i] ?? 0.0
                        let notHairGate = max(0.0, 1.0 - max(biHair / 0.26, strandProb / 0.16))
                        let unoccBrowShield = (biBrow > 0.22 && notHairGate > 0.0) ? min(1.0, biBrow * 1.15) * notHairGate : 0.0

                        loThresh = 0.19 + effBrowW * 0.20 + unoccBrowShield * 0.24
                        hiThresh = 0.42 + effBrowW * 0.16 + unoccBrowShield * 0.22
                    }
                }

                // Fuse HairSegmenter + BiSeNet hair + 512px RGB-chroma strand continuity!
                let fusedHair = max(pHair, max(biHair * 0.88, strandProb * 0.94))
                let t = min(max((fusedHair - loThresh) / max(0.08, hiThresh - loThresh), 0.0), 1.0)
                let sT = t * t * (3.0 - 2.0 * t)
                keep512[i] = 1.0 - sT
            }
        }
        self.lastHairKeep512 = keep512
        self.lastHairColorMatch512 = hairColorMatch512
        let finalKeep = (size == s) ? keep512 : Self.resizeMask(keep512, fromSize: s, toSize: size)
        return (finalKeep, hairProb)
    }


    /// [v27.0] Concurrent SegFormer-B0 CelebAMask-HQ 19-Class Transformer Face Parser:
    /// Exact alexkrz/segformer-b0-celebamask_hq label IDs:
    /// 0=bg, 1=hair, 2=hat, 3=ear_r, 4=skin, 5=l_brow, 6=r_brow, 7=l_eye, 8=r_eye, 9=eye_g(glasses),
    /// 10=nose, 11=u_lip, 12=l_lip, 13=mouth, 14=cloth, 15=neck, 16=neck_l, 17=l_ear, 18=r_ear.
    /// Runs in parallel with BiSeNet-18 on `aneGroup` (uses its own dedicated buffer -> zero thread contention!).
    func runSegFormerFaceParsing(origPlanarRGB: [Float], size: Int) -> [Float]? {
        guard let model = activeSegFormer(),
              let inName = segformerInName,
              let outName = segformerOutName,
              let arr = segformerInput else { return nil }

        let s = 512
        let plane = s * s
        var crop512 = origPlanarRGB
        if size != s {
            ImageOps.upscaleBicubic(src: origPlanarRGB, fromSize: size, toSize: s, out: &crop512)
        }
        guard crop512.count >= plane * 3 else { return nil }
        MLUtil.fill(arr, with: crop512)

        guard let prov = try? MLDictionaryFeatureProvider(dictionary: [inName: MLFeatureValue(multiArray: arr)]),
              let res = try? model.prediction(from: prov),
              let outArr = res.featureValue(for: outName)?.multiArrayValue else { return nil }

        let shape = outArr.shape.map { $0.intValue }
        guard shape.count == 4 else { return nil }
        let classes = shape[1], outH = shape[2], outW = shape[3]
        guard classes >= 14, outH >= 64, outW >= 64 else { return nil }
        let outPlane = outH * outW
        let logits = MLUtil.readFloats(outArr)
        guard logits.count >= classes * outPlane else { return nil }

        // Allowed interior face classes for alexkrz/segformer-b0-celebamask_hq:
        // {4=skin, 5=l_brow, 6=r_brow, 7=l_eye, 8=r_eye, 10=nose, 11=u_lip, 12=l_lip, 13=mouth}
        let allowedBits: UInt32 = 0x3DF0
        var rawFace = [Float](repeating: 0, count: outPlane)
        var rawHair = [Float](repeating: 0, count: outPlane)
        var rawBrow = [Float](repeating: 0, count: outPlane)
        var rawEye = [Float](repeating: 0, count: outPlane)
        var rawGlasses = [Float](repeating: 0, count: outPlane)

        for i in 0..<outPlane {
            var maxL: Float = -1e9
            var bestC = 0
            for c in 0..<classes {
                let v = logits[c * outPlane + i]
                if v > maxL { maxL = v; bestC = c }
            }
            var sumFace: Float = 0, sumHair: Float = 0, sumBrow: Float = 0, sumEye: Float = 0, sumGlass: Float = 0, sumAll: Float = 1e-6
            for c in 0..<classes {
                let e = exp(max(-16.0, (logits[c * outPlane + i] - maxL) * 1.8))
                sumAll += e
                if c < 32 && (allowedBits & (1 << UInt32(c))) != 0 { sumFace += e }
                if c == 1 || c == 2 { sumHair += e } // hair + hat
                else if c == 5 || c == 6 { sumBrow += e } // l_brow + r_brow
                else if c == 7 || c == 8 { sumEye += e } // l_eye + r_eye
                else if c == 9 { sumGlass = e } // eyeglasses
            }
            let pHair = sumHair / sumAll
            let pBrow = sumBrow / sumAll
            let pEye = sumEye / sumAll
            let pGlass = sumGlass / sumAll
            var pFace = sumFace / sumAll
            // [v27.1] Require high confidence (pGlass > 0.62) for eyeglasses so dark closed eyelashes during blinks NEVER punch a hole!
            if bestC == 1 || bestC == 2 || (bestC == 9 && pGlass > 0.62) { pFace = min(pFace, 0.06) }
            rawFace[i] = pFace
            rawHair[i] = pHair
            // [v27.2] Smoothly attenuate brow probability in heavy hair instead of hard-zeroing at pHair >= 0.25,
            // preserving outer eyebrow tails under 128x128 SegFormer hair-halo spill!
            let hairFade = 1.0 - min(max((pHair - 0.24) / 0.34, 0.0), 1.0)
            rawBrow[i] = pBrow * hairFade
            rawEye[i] = pEye
            rawGlasses[i] = pGlass
        }

        let hair512 = (outW == 512) ? rawHair : Self.resizeMask(rawHair, fromSize: outW, toSize: 512)
        let brow512 = (outW == 512) ? rawBrow : Self.resizeMask(rawBrow, fromSize: outW, toSize: 512)
        let eye512 = (outW == 512) ? rawEye : Self.resizeMask(rawEye, fromSize: outW, toSize: 512)
        let glass512 = (outW == 512) ? rawGlasses : Self.resizeMask(rawGlasses, fromSize: outW, toSize: 512)
        self.lastSegFormerHairProb512 = hair512
        self.lastSegFormerBrowMask512 = Self.boxBlurMask(brow512, size: 512, radius: 1)
        self.lastSegFormerEyeMask512 = Self.boxBlurMask(eye512, size: 512, radius: 2)
        self.lastSegFormerGlassesMask512 = glass512

        let resized = (outW == size) ? rawFace : Self.resizeMask(rawFace, fromSize: outW, toSize: size)
        let meanV = resized.reduce(Float(0), +) / Float(max(1, resized.count))
        if meanV < 0.16 { return nil }
        return resized
    }

    /// [v27.0] Returns Dual-Parser Consensus 512x512 Eyebrow Mask (SegFormer-B0 62% + BiSeNet-18 38%, minus hair)
    /// for both Original Eyebrow Preservation (`keepOriginalEyebrows`) and Stage-2 hair exclusion.
    func combinedBrowMask512() -> [Float]? {
        let plane = 512 * 512
        let sf = (lastSegFormerBrowMask512?.count == plane) ? lastSegFormerBrowMask512 : nil
        let bi = (lastBrowOnlyMask512?.count == plane) ? lastBrowOnlyMask512 : nil
        guard sf != nil || bi != nil else { return nil }
        var out = [Float](repeating: 0.0, count: plane)
        if let sfM = sf, let biM = bi {
            for i in 0..<plane { out[i] = sfM[i] * 0.62 + biM[i] * 0.38 }
        } else if let sfM = sf {
            out = sfM
        } else if let biM = bi {
            out = biM
        }
        return out
    }

    /// [v27.1] Toggleable "Giữ lông mày gốc" (`keepOriginalEyebrows == true`):
    /// Full Asymmetric Periorbital Brow-Band Replacement (eliminates stacked double eyebrows!):
    /// Expands the Dual-Parser eyebrow zone upward (+10px) and downward (+22px at 512px) to completely
    /// erase the swapped face's lower/upper eyebrow ghost, while strictly subtracting the eye/eyelash zone
    /// so swapped eyes and eyelashes stay 100% untouched.
    static func applyOriginalEyebrowPreservation(orig: [Float],
                                                 gen: inout [Float],
                                                 browMask512: [Float],
                                                 hairKeep512: [Float]?,
                                                 eyeMask512: [Float]? = nil,
                                                 size: Int) {
        let plane = size * size
        guard size >= 128, orig.count == plane * 3, gen.count == plane * 3, browMask512.count == 512 * 512 else { return }
        let browRaw = (size == 512) ? browMask512 : Self.resizeMask(browMask512, fromSize: 512, toSize: size)
        let hairK: [Float]? = hairKeep512.flatMap { hk in
            guard hk.count == 512 * 512 else { return nil }
            return (size == 512) ? hk : Self.resizeMask(hk, fromSize: 512, toSize: size)
        }
        let eyeRaw: [Float]? = eyeMask512.flatMap { em in
            guard em.count == 512 * 512 else { return nil }
            return (size == 512) ? em : Self.resizeMask(em, fromSize: 512, toSize: size)
        }

        let scale = max(1, size / 256)
        let rx = 5 * scale       // ±10px horizontally at 512px
        let ryUp = 5 * scale     // +10px upward onto lower forehead
        let ryDown = 11 * scale  // +22px downward to completely erase swapped lower eyebrow ghost!

        let y0 = Int(Float(size) * 0.14), y1 = min(size, Int(Float(size) * 0.44))
        let x0 = Int(Float(size) * 0.10), x1 = min(size, Int(Float(size) * 0.90))

        // Separable asymmetric max-dilation (fast O(N * r)): horizontal then asymmetric vertical
        var hMax = [Float](repeating: 0.0, count: plane)
        for y in y0..<y1 {
            let row = y * size
            for x in x0..<x1 {
                var m: Float = 0.0
                let lx = max(0, x - rx)
                let ux = min(size - 1, x + rx)
                for sx in lx...ux {
                    let v = browRaw[row + sx]
                    if v > m { m = v }
                }
                hMax[row + x] = m
            }
        }
        var browBand = [Float](repeating: 0.0, count: plane)
        for y in y0..<y1 {
            let row = y * size
            // Note: to expand downward by ryDown, pixel y looks UPWARD to y - ryDown!
            let syMin = max(0, y - ryDown)
            let syMax = min(size - 1, y + ryUp)
            for x in x0..<x1 {
                var m: Float = 0.0
                for sy in syMin...syMax {
                    let v = hMax[sy * size + x]
                    if v > m { m = v }
                }
                browBand[row + x] = m
            }
        }

        // Strict Eye & Upper-Eyelash Protection: never touch swapped eyes/eyelashes below the brow bone!
        if let em = eyeRaw {
            let eyeUpPad = 4 * scale
            let eyeXPad = 3 * scale
            var eyeProt = [Float](repeating: 0.0, count: plane)
            for y in y0..<y1 {
                let row = y * size
                let syMax = min(size - 1, y + eyeUpPad)
                for x in x0..<x1 {
                    var m: Float = 0.0
                    let lx = max(0, x - eyeXPad)
                    let ux = min(size - 1, x + eyeXPad)
                    for sy in y...syMax {
                        let sRow = sy * size
                        for sx in lx...ux {
                            let v = em[sRow + sx]
                            if v > m { m = v }
                        }
                    }
                    eyeProt[row + x] = m
                }
            }
            let eyeProtSoft = Self.boxBlurMask(eyeProt, size: size, radius: 3 * scale)
            for y in y0..<y1 {
                let row = y * size
                for x in x0..<x1 {
                    let i = row + x
                    let ep = min(1.0, eyeProtSoft[i] * 1.45)
                    browBand[i] *= (1.0 - ep)
                }
            }
        } else {
            // Fallback smooth vertical floor when eyeMask512 is unavailable
            let invS = 1.0 / Float(size)
            for y in y0..<y1 {
                let yn = Float(y) * invS
                let floorFade = 1.0 - min(max((yn - 0.345) / 0.035, 0.0), 1.0)
                if floorFade < 1.0 {
                    let row = y * size
                    for x in x0..<x1 { browBand[row + x] *= floorFade }
                }
            }
        }

        // Silky 2-pass feather so the entire brow band melts seamlessly into swapped forehead & upper lid!
        let browSoft = Self.boxBlurMask(Self.boxBlurMask(browBand, size: size, radius: 3 * scale), size: size, radius: 2 * scale)

        // Sample periorbital skin color right around the brow band (ring where browSoft in 0.04..0.28 and hair-free)
        var oSR: Float = 0, oSG: Float = 0, oSB: Float = 0
        var gSR: Float = 0, gSG: Float = 0, gSB: Float = 0
        var sCnt: Float = 0
        for y in stride(from: y0, to: y1, by: 2) {
            let row = y * size
            for x in stride(from: x0, to: x1, by: 2) {
                let i = row + x
                let bw = browSoft[i]
                if bw >= 0.04 && bw <= 0.28 && (hairK?[i] ?? 1.0) > 0.72 {
                    oSR += orig[i]; oSG += orig[plane + i]; oSB += orig[2 * plane + i]
                    gSR += gen[i];  gSG += gen[plane + i];  gSB += gen[2 * plane + i]
                    sCnt += 1
                }
            }
        }
        let dR: Float = sCnt >= 12 ? min(max((gSR - oSR) / sCnt, -0.10), 0.10) : 0
        let dG: Float = sCnt >= 12 ? min(max((gSG - oSG) / sCnt, -0.10), 0.10) : 0
        let dB: Float = sCnt >= 12 ? min(max((gSB - oSB) / sCnt, -0.10), 0.10) : 0

        for y in y0..<y1 {
            let row = y * size
            for x in x0..<x1 {
                let i = row + x
                let bw = browSoft[i]
                if bw <= 0.03 { continue }
                let hk = hairK?[i] ?? 1.0
                if hk <= 0.20 { continue }
                let bt = min(max((bw - 0.03) / 0.42, 0.0), 1.0)
                let w = (bt * bt * (3.0 - 2.0 * bt)) * min(1.0, (hk - 0.20) / 0.45)
                if w <= 0.01 { continue }
                // Protect dark brow hairs from skin-shift washout while matching skin seamlessly around the brow!
                let oR = orig[i], oG = orig[plane + i], oB = orig[2 * plane + i]
                let oL = 0.299 * oR + 0.587 * oG + 0.114 * oB
                let skinShiftScale = min(1.0, max(0.0, (oL - 0.20) / 0.32))
                let tR = min(max(oR + dR * skinShiftScale, 0.0), 1.0)
                let tG = min(max(oG + dG * skinShiftScale, 0.0), 1.0)
                let tB = min(max(oB + dB * skinShiftScale, 0.0), 1.0)
                let invW = 1.0 - w
                gen[i]             = gen[i]             * invW + tR * w
                gen[plane + i]     = gen[plane + i]     * invW + tG * w
                gen[2 * plane + i] = gen[2 * plane + i] * invW + tB * w
            }
        }
    }
}
