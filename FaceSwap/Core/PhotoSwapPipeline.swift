import Foundation
import UIKit
import CoreVideo
import CoreGraphics

/// FaceFusion Image-to-Image Photo Face Swap Pipeline (HyperSwap 256 + XSeg + BiSeNet + GPEN-256 + Face Debugger).
final class PhotoSwapPipeline {
    private let detector = FaceDetector()
    private let metalProcessor = MetalFaceProcessor()

    func swapPhoto(targetImage: UIImage,
                   sourcePoses: [PoseReferenceFace],
                   customByFaceIndex: [Int: [PoseReferenceFace]] = [:],
                   selectedIndices: Set<Int>? = nil,
                   options: SwapOptions) async throws -> UIImage {
        guard let cg = SwapViewModel.normalizedUpCGImage(from: targetImage) else {
            throw ModelError.badIO("target photo")
        }
        let buffer = try FaceScanner.pixelBuffer(from: cg)
        let faces = try detector.detectWithAutoRotation(in: buffer, tracked: false, allowRotation: options.autoRotation)
        guard !faces.isEmpty else { throw ModelError.badIO("no face in target photo") }

        let hyperSwapper: HyperSwapper? = HyperSwapper.makeBestAvailable(variant: options.hyperSwapVariant)
        let classicSwapper: FaceSwapper? = (hyperSwapper == nil)
            ? {
                guard let sURL = FaceModels.swapper, let eURL = FaceModels.emap else { return nil }
                return try? FaceSwapper(swapperURL: sURL, emapURL: eURL)
            }()
            : nil
        guard hyperSwapper != nil || classicSwapper != nil else { throw ModelError.missing("hyperswap_256") }

        let enhancer: FaceEnhancer? = (options.enhancerBlend > 0.05 && FaceModels.enhancer != nil)
            ? (try? FaceEnhancer(url: FaceModels.enhancer!)) : nil
        let expressionRestorer: ExpressionRestorer? = (options.expressionRestorer || options.faceEditor.isActive) ? ExpressionRestorer() : nil
        let masker = FaceFusionMasker()

        let w = cg.width, h = cg.height
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { throw ModelError.badIO("photo buffer") }
        let bpr = CVPixelBufferGetBytesPerRow(buffer)
        let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * h)

        let box256 = FaceFusionMasker.createBoxMask(size: 256, blur: options.maskBlur, paddingPct: 2)
        var orig256 = [Float](repeating: 0, count: 256 * 256 * 3)

        metalProcessor.resetColorTemporalState()
        CinemaVFXEngine.resetEyelidClosureState()
        let photoLandmarker = DenseFaceLandmarker()
        // v9.6 Back-to-Front Depth Ordering for multi-face photos
        let indexedFaces = faces.enumerated().sorted { $0.element.area < $1.element.area }
        for (idx, face) in indexedFaces {
            if let sel = selectedIndices, !sel.contains(idx) { continue }
            let poses = customByFaceIndex[idx] ?? sourcePoses
            guard let firstEmb = poses.first?.embedding, firstEmb.count == 512 else { continue }

            if let hSwap = hyperSwapper {
                hSwap.setEmbedding(firstEmb)
                guard let to256 = FaceAlign.weightedSimilarity(from: face.points, to: FaceAlign.template(size: 256)) else { continue }
                ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: w, srcHeight: h, srcBPR: bpr,
                                    dstToSrc: to256.inverse(), size: 256, out: &orig256)
                var swapInput256 = orig256
                CinemaVFXEngine.preEnhanceTinyBlurryCrop(&swapInput256, size: 256, faceBoxWidth: face.box.width)
                if let (swapped, aiMask) = try? hSwap.swap(targetPlanarRGB: swapInput256) {
                    var faceOut = swapped
                    var mask = box256
                    if let am = aiMask { for i in 0..<mask.count { mask[i] = min(mask[i], am[i]) } }
                    if options.xsegOcclusion, let xm = masker.createOcclusionMask(origPlanarRGB: orig256, size: 256) {
                        for i in 0..<mask.count { mask[i] = min(mask[i], xm[i]) }
                    }
                    if options.xsegOcclusion, let sm = masker.createSelfieMulticlassMask(origPlanarRGB: orig256, size: 256) {
                        for i in 0..<mask.count { mask[i] = min(mask[i], sm[i]) }
                    }
                    if options.contourMask, let cm = FaceFusionMasker.createLandmarkContourMask(contourPoints: face.contourPoints, toFace: to256, size: 256, blur: options.maskBlur) {
                        for i in 0..<mask.count { mask[i] = min(mask[i], cm[i]) }
                    }
                    var cachedPhotoMouth: [Float]? = nil
                    if options.bisenetRegion {
                        let biRes = masker.createRegionAndMouthMasks(origPlanarRGB: orig256, size: 256, preserveInnerMouth: options.preserveInnerMouth)
                        if let rm = biRes.region {
                            for i in 0..<mask.count { mask[i] = min(mask[i], rm[i]) }
                        }
                        cachedPhotoMouth = biRes.innerMouth
                    }
                    if let enh = enhancer, let res = try? enh.enhance(face: faceOut, srcSize: 256, weight: options.enhancerBlend), res.size == 256 {
                        faceOut = res.pixels
                    }
                    if let expRestorer = expressionRestorer {
                        faceOut = expRestorer.restore(origPlanarRGB: orig256,
                                                      swappedPlanarRGB: faceOut,
                                                      size: 256,
                                                      factor: options.expressionFactor,
                                                      upperFace: options.expressionUpperFace,
                                                      lowerFace: options.expressionLowerFace)
                    }
                    metalProcessor.process(
                        orig: orig256, gen: &faceOut, mask: mask, size: 256,
                        colorMatch: options.colorMatch, sharpenAmount: options.sharpenStrength,
                        skinSmooth: options.skinSmoothing, brightness: options.faceBrightness, warmth: options.faceWarmth,
                        grainAmount: options.textureTransfer,
                        targetIndex: idx
                    )
                    // [v20.9] Full Dual-Model (face_mesh_478 + Vision 76-pt) sync for still photos
                    let photoLM = photoLandmarker.detect(planarRGB: orig256, size: 256)
                    let pmEyeL = photoLM?.leftEye ?? []
                    let pmEyeR = photoLM?.rightEye ?? []
                    let pmIrisL = photoLM?.leftIris ?? []
                    let pmIrisR = photoLM?.rightIris ?? []
                    let pvEyeL = face.leftEyePoints.map { to256.apply($0) }
                    let pvEyeR = face.rightEyePoints.map { to256.apply($0) }
                    if options.restoreEyes && options.restoreEyesBlend > 0.01 {
                        ImageOps.restoreNaturalEyes(orig: orig256, gen: &faceOut,
                                                    leftEyePoints: !pmEyeL.isEmpty ? pmEyeL : face.leftEyePoints,
                                                    rightEyePoints: !pmEyeR.isEmpty ? pmEyeR : face.rightEyePoints,
                                                    toFace: !pmEyeL.isEmpty ? .identity : to256, size: 256,
                                                    blend: options.restoreEyesBlend,
                                                    leftIris: pmIrisL, rightIris: pmIrisR)
                    }
                    if options.mklColorTransfer && options.colorMatch {
                        CinemaVFXEngine.applyMKLColorTransfer(orig: orig256, gen: &faceOut, mask: mask, size: 256, blend: 0.55)
                    }
                    if options.physicsRelighting {
                        CinemaVFXEngine.applyPhysicsRelighting(orig: orig256, gen: &faceOut, mask: mask, size: 256, strength: 0.42)
                    }
                    CinemaVFXEngine.applyEyelidClosureSync(orig: orig256, gen: &faceOut, mask: mask, size: 256,
                                                           meshLeftEye: pmEyeL, meshRightEye: pmEyeR,
                                                           visionLeftEye: pvEyeL, visionRightEye: pvEyeR, targetIndex: idx)
                    CinemaVFXEngine.applyPerPartAndMakeup(orig: orig256, gen: &faceOut, size: 256,
                                                          lipSaturationBoost: options.lipSaturationBoost,
                                                          makeupTransfer: options.makeupTransfer)
                    if options.gazeAlignment {
                        CinemaVFXEngine.applyGazeAlignment(orig: orig256, gen: &faceOut, size: 256, strength: 0.55,
                                                           eyeOpenRatio: face.expression.eyeOpenRatio,
                                                           leftIris: pmIrisL, rightIris: pmIrisR)
                    }
                    if options.glassesReflection {
                        CinemaVFXEngine.preserveGlassesReflection(orig: orig256, gen: &faceOut, size: 256)
                    }
                    if options.preserveInnerMouth {
                        let mouthMask = cachedPhotoMouth
                        let lipPoly: [CGPoint] = (photoLM != nil && !photoLM!.innerLips.isEmpty)
                            ? photoLM!.innerLips
                            : face.innerMouthPoints.map { to256.apply($0) }
                        ImageOps.restoreNaturalMouthInterior(orig: orig256, gen: &faceOut, innerMouthMask: mouthMask, size: 256, innerLipPolygon: lipPoly)
                    }
                    if options.differencingMask {
                        CinemaVFXEngine.applyDifferencingMask(orig: orig256, gen: faceOut, mask: &mask, size: 256, threshold: 0.42)
                    }
                    CinemaVFXEngine.applyPoseAwareJawContour(mask: &mask, size: 256, yawDeg: face.yawDeg, pitchDeg: face.pitchDeg)
                    let frontPhotoHeads = faces.enumerated().filter { $0.offset != idx && $0.element.area > face.area * 1.05 }.map { $0.element.box }
                    if !frontPhotoHeads.isEmpty {
                        CinemaVFXEngine.applyMutualFaceExclusion(mask: &mask, toFace: to256, frontHeadBoxes: frontPhotoHeads, size: 256)
                    }
                    if options.glassesReflection || options.differencingMask {
                        CinemaVFXEngine.applyThinEyewearEdgeLock(orig: orig256, gen: faceOut, mask: &mask, size: 256)
                    }
                    if options.defocusMatch {
                        CinemaVFXEngine.applyDefocusMatch(orig: orig256, gen: &faceOut, mask: mask, size: 256)
                    }
                    if options.spectralReGrain {
                        CinemaVFXEngine.applySpectralReGrain(orig: orig256, gen: &faceOut, mask: mask, size: 256, frameSeed: idx + 1, strength: 0.50)
                    }
                    if options.colorMatch {
                        CinemaVFXEngine.applyLocalContrastNorm(orig: orig256, gen: &faceOut, mask: mask, size: 256, strength: 0.30)
                    }
                    CinemaVFXEngine.applyOpticalChromaAndAberrationMatch(
                        orig: orig256, gen: &faceOut, mask: mask, size: 256,
                        frameNormX: Float(face.center.x / CGFloat(max(1, w))),
                        frameNormY: Float(face.center.y / CGFloat(max(1, h)))
                    )
                    if masker.hasSegFormer {
                        if let sfMask = masker.runSegFormerFaceParsing(origPlanarRGB: orig256, size: 256), sfMask.count == mask.count {
                            for i in 0..<mask.count { mask[i] = min(mask[i], sfMask[i]) }
                        }
                    }
                    if options.keepOriginalEyebrows, let db512 = masker.combinedBrowMask512() {
                        FaceFusionMasker.applyOriginalEyebrowPreservation(
                            orig: orig256, gen: &faceOut, browMask512: db512,
                            hairKeep512: masker.lastHairKeep512, size: 256
                        )
                    }
                    if options.colorMatch {
                        CinemaVFXEngine.applyBoundarySeamlessSkinBlend(orig: orig256, gen: &faceOut, mask: &mask, size: 256)
                    }
                    if options.laplacianBlend {
                        ImageOps.laplacianPasteBack(frame: ptr, width: w, height: h, bpr: bpr,
                                                    faceToFrame: to256.inverse(), face: faceOut, size: 256,
                                                    mask: mask, strength: options.blendStrength)
                    } else {
                        ImageOps.pasteBack(frame: ptr, width: w, height: h, bpr: bpr,
                                           faceToFrame: to256.inverse(), face: faceOut, size: 256,
                                           mask: mask, strength: options.blendStrength)
                    }
                }
            } else if let cSwap = classicSwapper {
                cSwap.setLatent(cSwap.latent(from: firstEmb))
                guard let to128 = FaceAlign.similarity(from: face.points, to: FaceAlign.template(size: 128)) else { continue }
                var orig128 = [Float](repeating: 0, count: 128 * 128 * 3)
                ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: w, srcHeight: h, srcBPR: bpr,
                                    dstToSrc: to128.inverse(), size: 128, out: &orig128)
                let box128 = FaceFusionMasker.createBoxMask(size: 128, blur: options.maskBlur, paddingPct: 2)
                if var faceOut = try? cSwap.swap(target: orig128) {
                    metalProcessor.process(
                        orig: orig128, gen: &faceOut, mask: box128, size: 128,
                        colorMatch: options.colorMatch, sharpenAmount: options.sharpenStrength,
                        skinSmooth: options.skinSmoothing, brightness: options.faceBrightness, warmth: options.faceWarmth
                    )
                    ImageOps.pasteBack(frame: ptr, width: w, height: h, bpr: bpr,
                                       faceToFrame: to128.inverse(), face: faceOut, size: 128,
                                       mask: box128, strength: options.blendStrength)
                }
            }
            if options.faceDebugger {
                VideoPipeline.drawDebugOverlay(frame: ptr, width: w, height: h, bpr: bpr, box: face.box, points: face.points)
            }
        }

        if options.frameEnhancer && options.frameEnhancerBlend > 0.01 {
            let frameEnh = FrameEnhancer()
            frameEnh.enhanceInPlace(frame: ptr, width: w, height: h, bpr: bpr, blend: options.frameEnhancerBlend, faceRegions: faces.map { $0.box })
        }

        guard let outUI = FrameImage.uiImage(from: buffer) else { throw ModelError.badIO("render output photo") }
        return outUI
    }
}
