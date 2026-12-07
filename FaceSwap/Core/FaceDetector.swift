import Foundation
import Vision
import CoreVideo
import CoreImage
import CoreGraphics
import UIKit

struct FaceGeometryMetrics: Codable, Hashable {
    let jawWidthRatio: Float      // jaw/lower-face width / inter-eye distance (~2.0..2.7)
    let faceLengthRatio: Float    // eye-mid to chin length / inter-eye distance (~1.5..2.3)
    let foreheadWidthRatio: Float // [v21.3] forehead width / inter-eye distance (~1.9..2.5)
    let cheekWidthRatio: Float    // [v21.3] zygomatic cheekbone width / inter-eye distance (~2.1..2.7)
    let noseWidthRatio: Float     // [v21.3] nostril/alar width / inter-eye distance (~0.50..0.78)
    let noseBridgeZ: Float        // [v21.3] 3D nasal projection depth from face_mesh_478
    let lipWidthRatio: Float      // [v21.3] mouth corner width / inter-eye distance (~0.72..1.05)
    let chinLengthRatio: Float    // [v21.3] lower-lip to chin length / inter-eye distance (~0.45..0.72)
    let hasMesh3D: Bool           // true when measured from 478-point 3D mesh

    init(jawWidthRatio: Float,
         faceLengthRatio: Float,
         foreheadWidthRatio: Float = 2.15,
         cheekWidthRatio: Float = 2.35,
         noseWidthRatio: Float = 0.62,
         noseBridgeZ: Float = 0.08,
         lipWidthRatio: Float = 0.86,
         chinLengthRatio: Float = 0.56,
         hasMesh3D: Bool = false) {
        self.jawWidthRatio = jawWidthRatio
        self.faceLengthRatio = faceLengthRatio
        self.foreheadWidthRatio = foreheadWidthRatio
        self.cheekWidthRatio = cheekWidthRatio
        self.noseWidthRatio = noseWidthRatio
        self.noseBridgeZ = noseBridgeZ
        self.lipWidthRatio = lipWidthRatio
        self.chinLengthRatio = chinLengthRatio
        self.hasMesh3D = hasMesh3D
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.jawWidthRatio      = (try? c.decode(Float.self, forKey: .jawWidthRatio)) ?? 2.25
        self.faceLengthRatio    = (try? c.decode(Float.self, forKey: .faceLengthRatio)) ?? 1.85
        self.foreheadWidthRatio = (try? c.decode(Float.self, forKey: .foreheadWidthRatio)) ?? 2.15
        self.cheekWidthRatio    = (try? c.decode(Float.self, forKey: .cheekWidthRatio)) ?? 2.35
        self.noseWidthRatio     = (try? c.decode(Float.self, forKey: .noseWidthRatio)) ?? 0.62
        self.noseBridgeZ        = (try? c.decode(Float.self, forKey: .noseBridgeZ)) ?? 0.08
        self.lipWidthRatio      = (try? c.decode(Float.self, forKey: .lipWidthRatio)) ?? 0.86
        self.chinLengthRatio    = (try? c.decode(Float.self, forKey: .chinLengthRatio)) ?? 0.56
        self.hasMesh3D          = (try? c.decode(Bool.self,  forKey: .hasMesh3D)) ?? false
    }

    static let neutral = FaceGeometryMetrics(jawWidthRatio: 2.25, faceLengthRatio: 1.85)

    /// [v21.3] Extracts full 6-region 3D facial anatomy from `face_mesh_478` landmarks & zDepths.
    static func fromMesh478(points: [CGPoint], zDepths: [Float], fallback: FaceGeometryMetrics) -> FaceGeometryMetrics {
        guard points.count >= 468, zDepths.count >= 468 else { return fallback }
        func dist(_ a: Int, _ b: Int) -> Float {
            Float(hypot(points[a].x - points[b].x, points[a].y - points[b].y))
        }
        // Inter-eye center reference (outer/inner corners)
        let eLX = (points[33].x + points[133].x) * 0.5, eLY = (points[33].y + points[133].y) * 0.5
        let eRX = (points[362].x + points[263].x) * 0.5, eRY = (points[362].y + points[263].y) * 0.5
        let eyeDist = max(8.0, Float(hypot(eRX - eLX, eRY - eLY)))
        let eyeMidY = Float((eLY + eRY) * 0.5)

        let foreheadW = min(max(dist(103, 332) / eyeDist, 1.75), 2.65)
        let cheekW    = min(max(dist(234, 454) / eyeDist, 1.90), 2.85)
        let jawW      = min(max(dist(172, 397) / eyeDist, 1.65), 2.65)
        let faceLen   = min(max((Float(points[152].y) - eyeMidY) / eyeDist, 1.45), 2.35)
        let noseW     = min(max(dist(98, 327) / eyeDist, 0.45), 0.85)
        let lipW      = min(max(dist(61, 291) / eyeDist, 0.65), 1.15)
        let chinLen   = min(max((Float(points[152].y) - Float(points[17].y)) / eyeDist, 0.35), 0.82)
        let noseZ     = min(max(((zDepths[234] + zDepths[454]) * 0.5 - zDepths[4]), 0.0), 0.25)

        return FaceGeometryMetrics(
            jawWidthRatio: jawW,
            faceLengthRatio: faceLen,
            foreheadWidthRatio: foreheadW,
            cheekWidthRatio: cheekW,
            noseWidthRatio: noseW,
            noseBridgeZ: noseZ,
            lipWidthRatio: lipW,
            chinLengthRatio: chinLen,
            hasMesh3D: true
        )
    }

    /// [v21.3] Fuses 3D anatomy across all uploaded multi-angle source photos (up to 5 angles):
    /// Frontal (0 deg) leads horizontal widths; side profiles (+-40 deg) lead 3D depth; up/down (+-25 deg) refines chin/forehead.
    static func fuseMultiAngle(_ items: [(geo: FaceGeometryMetrics, yawDeg: Double, pitchDeg: Double)]) -> FaceGeometryMetrics {
        guard !items.isEmpty else { return .neutral }
        if items.count == 1 { return items[0].geo }
        var wH: Float = 0, wZ: Float = 0, wV: Float = 0
        var jaw: Float = 0, faceL: Float = 0, fhead: Float = 0, cheek: Float = 0
        var noseW: Float = 0, noseZ: Float = 0, lipW: Float = 0, chinL: Float = 0
        var any3D = false
        for (g, yaw, pitch) in items {
            let meshBoost: Float = g.hasMesh3D ? 1.8 : 0.7
            if g.hasMesh3D { any3D = true }
            let frontW = max(0.20, 1.0 - Float(abs(yaw)) / 55.0) * meshBoost
            let sideW  = (0.35 + min(1.0, Float(abs(yaw)) / 40.0) * 0.85) * meshBoost
            let vertW  = (0.50 + min(1.0, Float(abs(pitch)) / 25.0) * 0.50) * meshBoost
            jaw   += g.jawWidthRatio * frontW
            fhead += g.foreheadWidthRatio * frontW
            cheek += g.cheekWidthRatio * frontW
            noseW += g.noseWidthRatio * frontW
            lipW  += g.lipWidthRatio * frontW
            wH    += frontW

            noseZ += g.noseBridgeZ * sideW
            wZ    += sideW

            faceL += g.faceLengthRatio * vertW
            chinL += g.chinLengthRatio * vertW
            wV    += vertW
        }
        return FaceGeometryMetrics(
            jawWidthRatio: jaw / max(0.01, wH),
            faceLengthRatio: faceL / max(0.01, wV),
            foreheadWidthRatio: fhead / max(0.01, wH),
            cheekWidthRatio: cheek / max(0.01, wH),
            noseWidthRatio: noseW / max(0.01, wH),
            noseBridgeZ: noseZ / max(0.01, wZ),
            lipWidthRatio: lipW / max(0.01, wH),
            chinLengthRatio: chinL / max(0.01, wV),
            hasMesh3D: any3D
        )
    }
}

struct FaceExpressionMetrics {
    let smileIntensity: Float   // 0..1 (smile width + mouth corner lift)
    let mouthOpenRatio: Float   // 0..1 (inner lips vertical opening)
    let eyeOpenRatio: Float     // 0..1 (average eye openness, drops on blink/squint)
    let browLift: Float         // 0..1 (eyebrow elevation for forehead dynamic wrinkles)
    let leftBrowDeltaY: Float   // normalized vertical brow shift in aligned face space (-0.045..+0.045)
    let rightBrowDeltaY: Float  // normalized vertical brow shift in aligned face space (-0.045..+0.045)

    static let neutral = FaceExpressionMetrics(
        smileIntensity: 0.25, mouthOpenRatio: 0.0, eyeOpenRatio: 0.85,
        browLift: 0.30, leftBrowDeltaY: 0.0, rightBrowDeltaY: 0.0
    )
}

struct DetectedFace {
    /// Pixel rect in the (already upright) frame, top-left origin.
    let box: CGRect
    /// 5 key points in pixel coords, top-left origin:
    /// [left eye, right eye, nose tip, left mouth corner, right mouth corner]
    let points: [CGPoint]
    /// Dense facial polygon (jawline + cheeks + forehead arc) in pixel coords, top-left origin.
    let contourPoints: [CGPoint]
    /// Inner mouth cavity polygon (for preserving real teeth, tongue, and crisp lip-sync).
    let innerMouthPoints: [CGPoint]
    /// Exact Vision 76-point eye polygons (for VisoMaster-style Restore Eyes catchlight & gaze).
    var leftEyePoints: [CGPoint] = []
    var rightEyePoints: [CGPoint] = []
    let expression: FaceExpressionMetrics
    let geometry: FaceGeometryMetrics
    let score: Float
    let yawDeg: Double
    let pitchDeg: Double

    var area: CGFloat { box.width * box.height }
    var center: CGPoint { CGPoint(x: box.midX, y: box.midY) }
}

/// High-Sensitivity Coarse-to-Fine Vision Face Detector:
/// - Full-frame Vision Revision 3 pass for normal/large faces
/// - Automatic VNDetectFaceRectanglesRequest + 2x2 overlapping tiled rescue for tiny/distant faces
/// - Automatic 320x320 magnified ROI re-detection on small faces (<110px) for sub-pixel landmarks & micro-expressions!
final class FaceDetector {
    private let landmarksRequest = VNDetectFaceLandmarksRequest()
    private let rectRequest = VNDetectFaceRectanglesRequest()
    private let roiContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
    private let cpuROIContext = CIContext(options: [.useSoftwareRenderer: true, .cacheIntermediates: false])
    /// v12.0: SCRFD-10GF Core ML neural face detector (runs on Apple Neural Engine, rescues close-up/tiny/profile/blur faces)
    private lazy var scrfdDetector: SCRFDDetector? = FaceModels.scrfdDetector.flatMap { try? SCRFDDetector(url: $0) }

    init() {
        landmarksRequest.revision = VNDetectFaceLandmarksRequestRevision3
        rectRequest.revision = VNDetectFaceRectanglesRequestRevision3
    }

    /// v14.1 Bulletproof: Runs Vision requests under the GPU RW-gate in foreground and forces `usesCPUOnly = true` in background
    /// so iOS NEVER kills the app with `BackgroundExecutionNotPermitted` when locking screen or switching apps!
    private func performVision(_ requests: [VNRequest], on pixelBuffer: CVPixelBuffer) throws {
        try BackgroundRenderManager.shared.runWithGPUCheck(
            gpu: {
                for r in requests { r.usesCPUOnly = false }
                let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
                try handler.perform(requests)
            },
            cpu: {
                for r in requests { r.usesCPUOnly = true }
                let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
                try handler.perform(requests)
            }
        )
    }

    private func performVision(_ requests: [VNRequest], on cgImage: CGImage) throws {
        try BackgroundRenderManager.shared.runWithGPUCheck(
            gpu: {
                for r in requests { r.usesCPUOnly = false }
                let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
                try handler.perform(requests)
            },
            cpu: {
                for r in requests { r.usesCPUOnly = true }
                let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
                try handler.perform(requests)
            }
        )
    }

    private func renderROICGImage(_ image: CIImage, rect: CGRect) -> CGImage? {
        BackgroundRenderManager.shared.runWithGPUCheck(
            gpu: { self.roiContext.createCGImage(image, from: rect) },
            cpu: { self.cpuROIContext.createCGImage(image, from: rect) }
        )
    }

    func detect(in pixelBuffer: CVPixelBuffer, deepSmallFaceScan: Bool = true) throws -> [DetectedFace] {
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        try performVision([landmarksRequest], on: pixelBuffer)
        var faces = Self.parse(landmarksRequest.results, width: w, height: h)

        if deepSmallFaceScan {
            faces = rescueWithSCRFD(pixelBuffer: pixelBuffer, existing: faces, width: w, height: h)
            faces = rescueAndRefineSmallFaces(pixelBuffer: pixelBuffer, existing: faces, width: w, height: h, allowTiledSearch: true)
        }
        return Self.deduplicateByEyeCenter(faces).sorted { $0.area > $1.area }
    }

    /// v10.0: Stateless per-frame VNImageRequestHandler (NEVER gets stuck on recycled pixel buffers or long videos!)
    /// + Kalman ROI rescue + adaptive 2x2 small-face tiling + geometric bbox fallback!
    func detectTracked(in pixelBuffer: CVPixelBuffer, hintBoxes: [CGRect] = [], expectedCount: Int = 1) throws -> [DetectedFace] {
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let req = VNDetectFaceLandmarksRequest()
        req.revision = VNDetectFaceLandmarksRequestRevision3
        try performVision([req], on: pixelBuffer)
        var faces = Self.parse(req.results, width: w, height: h)

        // v9.3: Immediate Kalman-ROI rescue for any tracked target missed on full-frame pass
        if !hintBoxes.isEmpty {
            let fullCI = CIImage(cvPixelBuffer: pixelBuffer)
            let fullRect = CGRect(x: 0, y: 0, width: w, height: h)
            for hb in hintBoxes {
                let matched = faces.contains { Self.iou($0.box, hb) > 0.18 }
                if !matched, let rescued = detectInMagnifiedROI(fullCI: fullCI, frameRect: fullRect, approxBox: hb) {
                    if !faces.contains(where: { Self.iou($0.box, rescued.box) > 0.25 }) {
                        faces.append(rescued)
                    }
                }
            }
        }

        // v12.0 SCRFD-10GF Neural Rescue: runs on Apple Neural Engine (~4ms) whenever Vision misses a target
        // (extreme close-up, tiny face, heavy profile, occlusion, or fast motion blur).
        if faces.count < max(1, expectedCount) {
            faces = rescueWithSCRFD(pixelBuffer: pixelBuffer, existing: faces, width: w, height: h)
        }

        // v10.5 Close-Up & Edge-Cropped Rescue: When full-frame misses a target (e.g., face fills >70% of frame
        // or forehead/chin touches screen border), pad 25% margin around a 480px downscaled frame so Vision ALWAYS locks!
        if faces.count < max(1, expectedCount) {
            var paddedFound = detectInPaddedFrame(pixelBuffer: pixelBuffer, width: w, height: h, maxSide: 480.0)
            if paddedFound.isEmpty {
                paddedFound = detectInPaddedFrame(pixelBuffer: pixelBuffer, width: w, height: h, maxSide: 300.0)
            }
            for pf in paddedFound {
                if !faces.contains(where: { Self.iou($0.box, pf.box) > 0.25 }) {
                    faces.append(pf)
                }
            }
        }

        // v9.8: Adaptive 2x2 Spatial Tiling whenever detected faces < expectedCount (catches small distant faces alongside close-up faces!)
        let missingTargets = faces.count < max(1, expectedCount)
        let needsRescue = missingTargets || faces.contains(where: { min($0.box.width, $0.box.height) < 115 })
        if needsRescue {
            faces = rescueAndRefineSmallFaces(pixelBuffer: pixelBuffer, existing: faces, width: w, height: h, allowTiledSearch: missingTargets, expectedCount: max(1, expectedCount))
        }

        // v9.5 Disney EGSR 2020 Multi-Shift Landmark Ensemble for high-res close-ups (>= 200px):
        // Averages landmarks across +-3px shifted ROIs to cut high-res landmark variance to sub-pixel stability!
        if faces.contains(where: { min($0.box.width, $0.box.height) >= 200 }) {
            let fullCI = CIImage(cvPixelBuffer: pixelBuffer)
            let fullRect = CGRect(x: 0, y: 0, width: w, height: h)
            faces = faces.map { f in
                if min(f.box.width, f.box.height) >= 200 {
                    return refineCloseUpMultiShift(fullCI: fullCI, frameRect: fullRect, base: f)
                }
                return f
            }
        }
        return Self.deduplicateByEyeCenter(faces).sorted { $0.area > $1.area }
    }

    /// v15.5 Anti-Double-Face Eye-Center NMS: removes duplicate Vision + SCRFD boxes for the same person
    /// even when box IoU is low due to head tilt or partial occlusion.
    private static func deduplicateByEyeCenter(_ faces: [DetectedFace]) -> [DetectedFace] {
        guard faces.count > 1 else { return faces }
        let ordered = faces.sorted { ($0.score * Float(max(1.0, $0.area))) > ($1.score * Float(max(1.0, $1.area))) }
        var kept: [DetectedFace] = []
        for f in ordered {
            var isDup = false
            for k in kept {
                if Self.iou(f.box, k.box) > 0.38 {
                    isDup = true
                    break
                }
                if f.points.count >= 2 && k.points.count >= 2 {
                    let fMidX = (f.points[0].x + f.points[1].x) * 0.5
                    let fMidY = (f.points[0].y + f.points[1].y) * 0.5
                    let kMidX = (k.points[0].x + k.points[1].x) * 0.5
                    let kMidY = (k.points[0].y + k.points[1].y) * 0.5
                    let kEyeDist = max(12.0, hypot(k.points[1].x - k.points[0].x, k.points[1].y - k.points[0].y))
                    let dEyes = hypot(fMidX - kMidX, fMidY - kMidY)
                    if dEyes < kEyeDist * 0.45 {
                        isDup = true
                        break
                    }
                }
            }
            if !isDup { kept.append(f) }
        }
        return kept
    }

    /// v12.0 Hybrid Vision + SCRFD-10GF Neural Rescue:
    /// Uses SCRFD-10GF to locate missed faces, then upgrades each hit via magnified Vision ROI for 76-point landmarks
    /// (falling back directly to SCRFD's neural 5 keypoints if Vision cannot lock).
    private func rescueWithSCRFD(pixelBuffer: CVPixelBuffer, existing: [DetectedFace], width: Int, height: Int) -> [DetectedFace] {
        guard let scrfd = scrfdDetector else { return existing }
        let hits = scrfd.detect(in: pixelBuffer, scoreThreshold: 0.42, iouThreshold: 0.40)
        guard !hits.isEmpty else { return existing }

        var merged = existing
        let fullCI = CIImage(cvPixelBuffer: pixelBuffer)
        let fullRect = CGRect(x: 0, y: 0, width: width, height: height)
        for sf in hits {
            if merged.contains(where: { Self.iou($0.box, sf.box) > 0.25 }) { continue }
            if let refined = detectInMagnifiedROI(fullCI: fullCI, frameRect: fullRect, approxBox: sf.box) {
                merged.append(refined)
            } else {
                merged.append(sf)
            }
        }
        return merged
    }

        /// v10.5 Padded-Border Downscaled Rescue: adds 25% black context border around a 480px frame
    /// so Apple Vision reliably detects extreme close-ups and faces partially cropped by screen edges!
    private func detectInPaddedFrame(pixelBuffer: CVPixelBuffer, width: Int, height: Int, maxSide: CGFloat = 480.0) -> [DetectedFace] {
        let scale = min(1.0, maxSide / CGFloat(max(width, height)))
        let sw = max(32, Int((CGFloat(width) * scale).rounded()))
        let sh = max(32, Int((CGFloat(height) * scale).rounded()))
        // v10.6: 40% edge-extended padding (clampedToExtent avoids harsh artificial black step edges!)
        let padX = max(36, Int((CGFloat(sw) * 0.40).rounded()))
        let padY = max(36, Int((CGFloat(sh) * 0.40).rounded()))
        let pw = sw + padX * 2
        let ph = sh + padY * 2

        let scaledCI = CIImage(cvPixelBuffer: pixelBuffer)
            .transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let extended = scaledCI.clampedToExtent()
            .transformed(by: CGAffineTransform(translationX: CGFloat(padX), y: CGFloat(padY)))
            .cropped(to: CGRect(x: 0, y: 0, width: pw, height: ph))
        guard let cg = renderROICGImage(extended, rect: CGRect(x: 0, y: 0, width: pw, height: ph)) else {
            return []
        }

        let lmReq = VNDetectFaceLandmarksRequest()
        lmReq.revision = VNDetectFaceLandmarksRequestRevision3
        try? performVision([lmReq], on: cg)
        var found = Self.parse(lmReq.results, width: pw, height: ph)

        // If landmarks failed on extreme close-up/blur, fall back to VNDetectFaceRectanglesRequest + geometric 5-pt synthesis!
        if found.isEmpty {
            let rReq = VNDetectFaceRectanglesRequest()
            rReq.revision = VNDetectFaceRectanglesRequestRevision3
            if (try? performVision([rReq], on: cg)) != nil, let rects = rReq.results {
                for obs in rects {
                    if let geo = Self.syntheticFaceFromBox(obs, width: pw, height: ph) {
                        found.append(geo)
                    }
                }
            }
        }

        let invScale = 1.0 / scale
        // v10.6: NEVER clamp landmark coordinates to [0, width-1] so partially edge-cropped faces keep exact 3D alignment!
        let mapPt: (CGPoint) -> CGPoint = { p in
            CGPoint(
                x: (p.x - CGFloat(padX)) * invScale,
                y: (p.y - CGFloat(padY)) * invScale
            )
        }
        return found.map { f in
            let bx = (f.box.origin.x - CGFloat(padX)) * invScale
            let by = (f.box.origin.y - CGFloat(padY)) * invScale
            let bw = f.box.width * invScale
            let bh = f.box.height * invScale
            return DetectedFace(
                box: CGRect(x: bx, y: by, width: max(8, bw), height: max(8, bh)),
                points: f.points.map(mapPt),
                contourPoints: f.contourPoints.map(mapPt),
                innerMouthPoints: f.innerMouthPoints.map(mapPt),
                leftEyePoints: f.leftEyePoints.map(mapPt),
                rightEyePoints: f.rightEyePoints.map(mapPt),
                expression: f.expression,
                geometry: f.geometry,
                score: f.score,
                yawDeg: f.yawDeg,
                pitchDeg: f.pitchDeg
            )
        }
    }

    /// Finds tiny faces missed by full-frame landmarking and magnifies small face ROIs to 320x320 for ultra-sharp landmarks.
    private func rescueAndRefineSmallFaces(pixelBuffer: CVPixelBuffer,
                                           existing: [DetectedFace],
                                           width: Int,
                                           height: Int,
                                           allowTiledSearch: Bool,
                                           expectedCount: Int = 1) -> [DetectedFace] {
        var result: [DetectedFace] = []
        result.reserveCapacity(max(existing.count, 4))

        let fullCI = CIImage(cvPixelBuffer: pixelBuffer)
        let fullRect = CGRect(x: 0, y: 0, width: width, height: height)

        // 1. Refine any already-detected small faces (< 105px) on a magnified 320x320 crop
        for f in existing {
            if min(f.box.width, f.box.height) < 105 {
                if let refined = detectInMagnifiedROI(fullCI: fullCI, frameRect: fullRect, approxBox: f.box) {
                    result.append(refined)
                } else {
                    result.append(f)
                }
            } else {
                result.append(f)
            }
        }

        // 2. Run sensitive VNDetectFaceRectanglesRequest to catch tiny faces that VNDetectFaceLandmarksRequest skipped
        if (try? performVision([rectRequest], on: pixelBuffer)) != nil, let rects = rectRequest.results {
            for obs in rects {
                let nb = obs.boundingBox
                let box = CGRect(x: nb.minX * CGFloat(width),
                                 y: (1 - nb.maxY) * CGFloat(height),
                                 width: nb.width * CGFloat(width),
                                 height: nb.height * CGFloat(height))
                guard box.width >= 10, box.height >= 10 else { continue }
                let alreadyFound = result.contains { Self.iou($0.box, box) > 0.25 }
                if !alreadyFound {
                    if let refined = detectInMagnifiedROI(fullCI: fullCI, frameRect: fullRect, approxBox: box) {
                        result.append(refined)
                    } else if let geoFace = Self.syntheticFaceFromBox(obs, width: width, height: height) {
                        // v10.0: Keep blurry/profile face via geometric 5-pt synthesis instead of dropping the frame!
                        result.append(geoFace)
                    }
                }
            }
        }

        // 3. v9.8: Scan 4 overlapping 2x2 high-res tiles (30% overlap + NMS) whenever fewer faces than expectedCount are found!
        if result.count < expectedCount && allowTiledSearch {
            let tw = CGFloat(width) * 0.58
            let th = CGFloat(height) * 0.58
            let tiles: [CGRect] = [
                CGRect(x: 0, y: 0, width: tw, height: th),
                CGRect(x: CGFloat(width) - tw, y: 0, width: tw, height: th),
                CGRect(x: 0, y: CGFloat(height) - th, width: tw, height: th),
                CGRect(x: CGFloat(width) - tw, y: CGFloat(height) - th, width: tw, height: th)
            ]
            for tile in tiles {
                let tileFound = detectInCrop(fullCI: fullCI, frameRect: fullRect, cropTopLeft: tile, targetMaxDim: 960)
                for tf in tileFound {
                    if !result.contains(where: { Self.iou($0.box, tf.box) > 0.25 }) {
                        // Further magnify tiny tile detections for sub-pixel landmarks
                        if min(tf.box.width, tf.box.height) < 95,
                           let refined = detectInMagnifiedROI(fullCI: fullCI, frameRect: fullRect, approxBox: tf.box) {
                            result.append(refined)
                        } else {
                            result.append(tf)
                        }
                    }
                }
            }
        }

        return result
    }

    /// Disney Research (EGSR 2020) Multi-Shift Landmark Ensemble:
    /// Evaluates two +-3px shifted crops around high-res faces and averages the 5 alignment points for sub-pixel lock.
    private func refineCloseUpMultiShift(fullCI: CIImage, frameRect: CGRect, base: DetectedFace) -> DetectedFace {
        guard base.points.count == 5 else { return base }
        let shifts: [(CGFloat, CGFloat)] = [(-3.0, -2.0), (3.0, 2.0)]
        var sumPts = base.points.map { CGPoint(x: $0.x * 0.5, y: $0.y * 0.5) }
        var totalW: CGFloat = 0.5
        for (dx, dy) in shifts {
            let shiftedBox = base.box.offsetBy(dx: dx, dy: dy)
            if let est = detectInMagnifiedROI(fullCI: fullCI, frameRect: frameRect, approxBox: shiftedBox),
               est.points.count == 5,
               Self.iou(est.box, base.box) > 0.65 {
                for i in 0..<5 {
                    sumPts[i].x += est.points[i].x * 0.25
                    sumPts[i].y += est.points[i].y * 0.25
                }
                totalW += 0.25
            }
        }
        guard totalW > 0.51 else { return base }
        let invW = 1.0 / totalW
        let avgPts = sumPts.map { CGPoint(x: $0.x * invW, y: $0.y * invW) }
        return DetectedFace(
            box: base.box,
            points: avgPts,
            contourPoints: base.contourPoints,
            innerMouthPoints: base.innerMouthPoints,
            leftEyePoints: base.leftEyePoints,
            rightEyePoints: base.rightEyePoints,
            expression: base.expression,
            geometry: base.geometry,
            score: base.score,
            yawDeg: base.yawDeg,
            pitchDeg: base.pitchDeg
        )
    }

    private func detectInMagnifiedROI(fullCI: CIImage, frameRect: CGRect, approxBox: CGRect) -> DetectedFace? {
        let pad = max(approxBox.width, approxBox.height) * 1.15
        let roi = CGRect(
            x: approxBox.midX - pad,
            y: approxBox.midY - pad,
            width: pad * 2.0,
            height: pad * 2.0
        ).intersection(frameRect).integral
        guard roi.width >= 14, roi.height >= 14 else { return nil }
        let found = detectInCrop(fullCI: fullCI, frameRect: frameRect, cropTopLeft: roi, targetMaxDim: 320)
        // Pick face closest to approxBox center
        return found.min { a, b in
            hypot(a.center.x - approxBox.midX, a.center.y - approxBox.midY) <
            hypot(b.center.x - approxBox.midX, b.center.y - approxBox.midY)
        }
    }

    private func detectInCrop(fullCI: CIImage, frameRect: CGRect, cropTopLeft: CGRect, targetMaxDim: CGFloat) -> [DetectedFace] {
        // CIImage uses bottom-left origin; convert top-left crop rect -> CIImage bottom-left rect
        let ciCrop = CGRect(
            x: cropTopLeft.origin.x,
            y: frameRect.height - cropTopLeft.maxY,
            width: cropTopLeft.width,
            height: cropTopLeft.height
        )
        let cropped = fullCI.cropped(to: ciCrop)
        let shifted = cropped.transformed(by: CGAffineTransform(translationX: -ciCrop.origin.x, y: -ciCrop.origin.y))
        let scale = max(1.0, targetMaxDim / max(cropTopLeft.width, cropTopLeft.height))
        let upscaled = shifted.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let outW = max(16, Int((cropTopLeft.width * scale).rounded()))
        let outH = max(16, Int((cropTopLeft.height * scale).rounded()))
        guard let cg = renderROICGImage(upscaled, rect: CGRect(x: 0, y: 0, width: outW, height: outH)) else {
            return []
        }

        let req = VNDetectFaceLandmarksRequest()
        req.revision = VNDetectFaceLandmarksRequestRevision3
        guard (try? performVision([req], on: cg)) != nil else { return [] }

        let localFaces = Self.parse(req.results, width: outW, height: outH)
        let invScale = 1.0 / scale
        return localFaces.map { lf in
            let mapPt: (CGPoint) -> CGPoint = { p in
                CGPoint(x: cropTopLeft.origin.x + p.x * invScale,
                        y: cropTopLeft.origin.y + p.y * invScale)
            }
            let mappedBox = CGRect(
                x: cropTopLeft.origin.x + lf.box.origin.x * invScale,
                y: cropTopLeft.origin.y + lf.box.origin.y * invScale,
                width: lf.box.width * invScale,
                height: lf.box.height * invScale
            )
            return DetectedFace(
                box: mappedBox,
                points: lf.points.map(mapPt),
                contourPoints: lf.contourPoints.map(mapPt),
                innerMouthPoints: lf.innerMouthPoints.map(mapPt),
                leftEyePoints: lf.leftEyePoints.map(mapPt),
                rightEyePoints: lf.rightEyePoints.map(mapPt),
                expression: lf.expression,
                geometry: lf.geometry,
                score: lf.score,
                yawDeg: lf.yawDeg,
                pitchDeg: lf.pitchDeg
            )
        }
    }

    private static func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
        let inter = a.intersection(b)
        guard !inter.isNull, inter.width > 0, inter.height > 0 else { return 0 }
        let i = inter.width * inter.height
        let u = a.width * a.height + b.width * b.height - i
        return u > 0 ? i / u : 0
    }

    private static func parse(_ observations: [VNFaceObservation]?, width: Int, height: Int) -> [DetectedFace] {
        guard let observations = observations, !observations.isEmpty else { return [] }
        var out: [DetectedFace] = []
        out.reserveCapacity(observations.count)

        for obs in observations {
            let nb = obs.boundingBox
            let box = CGRect(x: nb.minX * CGFloat(width),
                             y: (1 - nb.maxY) * CGFloat(height),
                             width: nb.width * CGFloat(width),
                             height: nb.height * CGFloat(height))
            guard box.width >= 10, box.height >= 10 else { continue }

            guard let pts = fivePoints(obs, width: width, height: height) ?? syntheticFivePoints(obs, width: width, height: height) else { continue }
            let contour = facePolygon(obs, width: width, height: height)
            let innerMouth = innerMouthPolygon(obs, width: width, height: height)
            let expr = computeExpression(obs, points: pts, width: width, height: height)
            let geom = computeGeometry(points: pts, contour: contour)

            let yawDeg: Double
            if let y = obs.yaw?.doubleValue {
                yawDeg = y * 180.0 / .pi
            } else {
                let eyeMidX = (pts[0].x + pts[1].x) * 0.5
                let eyeDist = max(1.0, abs(pts[1].x - pts[0].x))
                yawDeg = Double((pts[2].x - eyeMidX) / eyeDist) * 75.0
            }
            let pitchDeg: Double
            if let p = obs.pitch?.doubleValue {
                pitchDeg = p * 180.0 / .pi
            } else {
                let eyeY = (pts[0].y + pts[1].y) * 0.5
                let mouthY = (pts[3].y + pts[4].y) * 0.5
                let faceH = max(1.0, mouthY - eyeY)
                let relNose = Double((pts[2].y - eyeY) / faceH)
                pitchDeg = (0.50 - relNose) * 70.0
            }
            let leftEye = eyePolygon(obs, isLeft: true, width: width, height: height)
            let rightEye = eyePolygon(obs, isLeft: false, width: width, height: height)
            out.append(DetectedFace(
                box: box,
                points: pts,
                contourPoints: contour,
                innerMouthPoints: innerMouth,
                leftEyePoints: leftEye,
                rightEyePoints: rightEye,
                expression: expr,
                geometry: geom,
                score: obs.confidence,
                yawDeg: yawDeg,
                pitchDeg: pitchDeg
            ))
        }
        return out.sorted { $0.area > $1.area }
    }

    private static func toPixel(_ p: CGPoint, box b: CGRect, width: Int, height: Int) -> CGPoint {
        let nx = b.minX + p.x * b.width
        let ny = b.minY + p.y * b.height
        return CGPoint(x: nx * CGFloat(width), y: (1 - ny) * CGFloat(height))
    }

    private static func computeGeometry(points pts: [CGPoint], contour: [CGPoint]) -> FaceGeometryMetrics {
        guard pts.count == 5, contour.count >= 5 else { return .neutral }
        let eyeDist = max(1.0, hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y))
        let eyeMidY = (pts[0].y + pts[1].y) * 0.5
        let minX = contour.map(\.x).min() ?? pts[0].x
        let maxX = contour.map(\.x).max() ?? pts[1].x
        let maxY = contour.map(\.y).max() ?? pts[3].y
        let wRatio = min(max(Float((maxX - minX) / eyeDist), 1.60), 3.10)
        let lRatio = min(max(Float((maxY - eyeMidY) / eyeDist), 1.25), 2.65)
        return FaceGeometryMetrics(jawWidthRatio: wRatio, faceLengthRatio: lRatio)
    }

    private static func computeExpression(_ obs: VNFaceObservation,
                                          points pts: [CGPoint],
                                          width: Int,
                                          height: Int) -> FaceExpressionMetrics {
        guard let lm = obs.landmarks, pts.count == 5 else { return .neutral }
        let b = obs.boundingBox
        let eyeDist = max(1.0, hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y))

        let mouthWidth = hypot(pts[4].x - pts[3].x, pts[4].y - pts[3].y)
        let widthRatio = Float(mouthWidth / eyeDist)
        var smile = min(max((widthRatio - 0.62) / 0.36, 0.0), 1.0)
        if let outer = lm.outerLips, outer.pointCount >= 6 {
            let oPts = outer.normalizedPoints.map { toPixel($0, box: b, width: width, height: height) }
            let meanY = oPts.reduce(CGFloat(0)) { $0 + $1.y } / CGFloat(oPts.count)
            let cornerY = (pts[3].y + pts[4].y) * 0.5
            let lift = Float((meanY - cornerY) / eyeDist)
            let liftBonus = min(max((lift + 0.02) / 0.12, 0.0), 1.0)
            smile = min(max(smile * 0.65 + liftBonus * 0.35, 0.0), 1.0)
        }

        var mouthOpen: Float = 0.0
        if let inner = lm.innerLips, inner.pointCount >= 4 {
            let iPts = inner.normalizedPoints.map { toPixel($0, box: b, width: width, height: height) }
            let minY = iPts.map(\.y).min() ?? 0
            let maxY = iPts.map(\.y).max() ?? 0
            mouthOpen = min(max(Float((maxY - minY) / eyeDist) / 0.35, 0.0), 1.0)
        }

        func eyeOpen(_ region: VNFaceLandmarkRegion2D?) -> Float? {
            guard let r = region, r.pointCount >= 4 else { return nil }
            let ep = r.normalizedPoints.map { toPixel($0, box: b, width: width, height: height) }
            let w = max(1.0, (ep.map(\.x).max() ?? 0) - (ep.map(\.x).min() ?? 0))
            let h = max(0.0, (ep.map(\.y).max() ?? 0) - (ep.map(\.y).min() ?? 0))
            return min(max(Float(h / w) / 0.36, 0.0), 1.0)
        }
        let eL = eyeOpen(lm.leftEye) ?? 0.85
        let eR = eyeOpen(lm.rightEye) ?? 0.85
        let avgEye = (eL + eR) * 0.5

        func browOffsetY(_ reg: VNFaceLandmarkRegion2D?, eyeRefY: CGFloat) -> (gap: Float, delta: Float) {
            guard let r = reg, r.pointCount > 0 else { return (0.24, 0.0) }
            var sumY: CGFloat = 0
            for np in r.normalizedPoints { sumY += toPixel(np, box: b, width: width, height: height).y }
            let meanY = sumY / CGFloat(r.pointCount)
            let gap = Float((eyeRefY - meanY) / eyeDist)
            let rawDelta = (0.24 - gap) * 0.26
            let clamped = min(max(rawDelta, -0.042), 0.042)
            return (gap, clamped)
        }
        let leftB = browOffsetY(lm.leftEyebrow, eyeRefY: pts[0].y)
        let rightB = browOffsetY(lm.rightEyebrow, eyeRefY: pts[1].y)
        let avgGap = (leftB.gap + rightB.gap) * 0.5
        let browLift = min(max((avgGap - 0.16) / 0.18, 0.0), 1.0)

        return FaceExpressionMetrics(
            smileIntensity: smile,
            mouthOpenRatio: mouthOpen,
            eyeOpenRatio: avgEye,
            browLift: browLift,
            leftBrowDeltaY: leftB.delta,
            rightBrowDeltaY: rightB.delta
        )
    }

    private static func innerMouthPolygon(_ obs: VNFaceObservation, width: Int, height: Int) -> [CGPoint] {
        guard let inner = obs.landmarks?.innerLips, inner.pointCount >= 4 else { return [] }
        let b = obs.boundingBox
        return inner.normalizedPoints.map { toPixel($0, box: b, width: width, height: height) }
    }

    private static func eyePolygon(_ obs: VNFaceObservation, isLeft: Bool, width: Int, height: Int) -> [CGPoint] {
        guard let lm = obs.landmarks,
              let region = isLeft ? lm.leftEye : lm.rightEye,
              region.pointCount >= 4 else { return [] }
        let b = obs.boundingBox
        return region.normalizedPoints.map { toPixel($0, box: b, width: width, height: height) }
    }

    /// Builds a guaranteed non-self-intersecting 2D Convex Hull (Andrew's Monotone Chain)
    /// over Vision's faceContour + lifted eyebrows so tilted/rotated faces NEVER form bowtie holes.
    private static func facePolygon(_ obs: VNFaceObservation, width: Int, height: Int) -> [CGPoint] {
        guard let lm = obs.landmarks, let contour = lm.faceContour, contour.pointCount >= 5 else {
            return []
        }
        let b = obs.boundingBox
        var pts = contour.normalizedPoints.map { toPixel($0, box: b, width: width, height: height) }
        let faceH = b.height * CGFloat(height)
        let lift = faceH * 0.18

        for reg in [lm.leftEyebrow, lm.rightEyebrow] {
            if let r = reg, r.pointCount > 0 {
                for np in r.normalizedPoints {
                    let p = toPixel(np, box: b, width: width, height: height)
                    pts.append(CGPoint(x: p.x, y: p.y - lift))
                }
            }
        }

        // v10.4 Hair-Occluded Eyebrow Guard: Add a rigid forehead arc anchored to the 2 eyes
        // so when bangs cover half an eyebrow (causing eyebrow landmarks to drop/jitter),
        // contourMask NEVER slices across the eyebrow or exposes a double eyebrow!
        func regCenter(_ r: VNFaceLandmarkRegion2D?) -> CGPoint? {
            guard let r, r.pointCount > 0 else { return nil }
            var sx: CGFloat = 0, sy: CGFloat = 0
            for p in r.normalizedPoints { sx += p.x; sy += p.y }
            return toPixel(CGPoint(x: sx / CGFloat(r.pointCount), y: sy / CGFloat(r.pointCount)), box: b, width: width, height: height)
        }
        if let eL = regCenter(lm.leftEye), let eR = regCenter(lm.rightEye) {
            let (p1, p2) = eL.x <= eR.x ? (eL, eR) : (eR, eL)
            let eyeDist = max(8.0, hypot(p2.x - p1.x, p2.y - p1.y))
            let ux = (p2.x - p1.x) / eyeDist
            let uy = (p2.y - p1.y) / eyeDist
            // Upward normal perpendicular to eye-line (top-left pixel coords: up = (uy, -ux))
            let upX = uy
            let upY = -ux
            let midX = (p1.x + p2.x) * 0.5
            let midY = (p1.y + p2.y) * 0.5
            let arcSamples: [(CGFloat, CGFloat)] = [(-0.78, 0.52), (-0.42, 0.72), (0.0, 0.80), (0.42, 0.72), (0.78, 0.52)]
            for (along, up) in arcSamples {
                pts.append(CGPoint(
                    x: midX + ux * (along * eyeDist) + upX * (up * eyeDist),
                    y: midY + uy * (along * eyeDist) + upY * (up * eyeDist)
                ))
            }
        }
        return convexHull(pts)
    }

    private static func convexHull(_ input: [CGPoint]) -> [CGPoint] {
        guard input.count >= 3 else { return input }
        let sorted = input.sorted { ($0.x == $1.x) ? ($0.y < $1.y) : ($0.x < $1.x) }
        func cross(_ o: CGPoint, _ a: CGPoint, _ b: CGPoint) -> CGFloat {
            (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
        }
        var lower: [CGPoint] = []
        for p in sorted {
            while lower.count >= 2 && cross(lower[lower.count - 2], lower[lower.count - 1], p) <= 0 {
                lower.removeLast()
            }
            lower.append(p)
        }
        var upper: [CGPoint] = []
        for p in sorted.reversed() {
            while upper.count >= 2 && cross(upper[upper.count - 2], upper[upper.count - 1], p) <= 0 {
                upper.removeLast()
            }
            upper.append(p)
        }
        lower.removeLast()
        upper.removeLast()
        return lower + upper
    }

    /// v10.0 Geometric 5-point fallback when eyes/lips are blurred or occluded on profile/fast-motion frames.
    private static func syntheticFivePoints(_ obs: VNFaceObservation, width: Int, height: Int) -> [CGPoint]? {
        let nb = obs.boundingBox
        let bx = nb.minX * CGFloat(width)
        let by = (1 - nb.maxY) * CGFloat(height)
        let bw = nb.width * CGFloat(width)
        let bh = nb.height * CGFloat(height)
        guard bw >= 12, bh >= 12 else { return nil }
        let yawRad = obs.yaw?.doubleValue ?? 0.0
        let yawShift = CGFloat(max(-0.14, min(0.14, sin(yawRad) * 0.16)))
        let e1 = CGPoint(x: bx + bw * (0.33 + yawShift * 0.4), y: by + bh * 0.37)
        let e2 = CGPoint(x: bx + bw * (0.67 + yawShift * 0.4), y: by + bh * 0.37)
        let nose = CGPoint(x: bx + bw * (0.50 + yawShift), y: by + bh * 0.57)
        let m1 = CGPoint(x: bx + bw * (0.36 + yawShift * 0.5), y: by + bh * 0.77)
        let m2 = CGPoint(x: bx + bw * (0.64 + yawShift * 0.5), y: by + bh * 0.77)
        return [e1, e2, nose, m1, m2]
    }

    private static func syntheticFaceFromBox(_ obs: VNFaceObservation, width: Int, height: Int) -> DetectedFace? {
        guard let pts = syntheticFivePoints(obs, width: width, height: height) else { return nil }
        let nb = obs.boundingBox
        let box = CGRect(x: nb.minX * CGFloat(width), y: (1 - nb.maxY) * CGFloat(height),
                         width: nb.width * CGFloat(width), height: nb.height * CGFloat(height))
        let yawDeg = (obs.yaw?.doubleValue ?? 0.0) * 180.0 / .pi
        let pitchDeg = (obs.pitch?.doubleValue ?? 0.0) * 180.0 / .pi
        return DetectedFace(
            box: box, points: pts, contourPoints: [], innerMouthPoints: [],
            leftEyePoints: [], rightEyePoints: [],
            expression: .neutral, geometry: .neutral,
            score: obs.confidence, yawDeg: yawDeg, pitchDeg: pitchDeg
        )
    }

    private static func fivePoints(_ obs: VNFaceObservation, width: Int, height: Int) -> [CGPoint]? {
        guard let lm = obs.landmarks else { return nil }
        let b = obs.boundingBox

        func px(_ p: CGPoint) -> CGPoint {
            toPixel(p, box: b, width: width, height: height)
        }

        func centroid(_ region: VNFaceLandmarkRegion2D?) -> CGPoint? {
            guard let region = region, region.pointCount > 0 else { return nil }
            let pts = region.normalizedPoints
            var sx: CGFloat = 0, sy: CGFloat = 0
            for p in pts { sx += p.x; sy += p.y }
            let n = CGFloat(pts.count)
            return px(CGPoint(x: sx / n, y: sy / n))
        }

        guard let eyeL = centroid(lm.leftPupil) ?? centroid(lm.leftEye),
              let eyeR = centroid(lm.rightPupil) ?? centroid(lm.rightEye),
              let noseCenter = centroid(lm.nose) else { return nil }

        let nose: CGPoint
        if let crest = lm.noseCrest, crest.pointCount > 0, let tipNorm = crest.normalizedPoints.last {
            let tip = px(tipNorm)
            nose = CGPoint(x: tip.x * 0.72 + noseCenter.x * 0.28,
                           y: tip.y * 0.72 + noseCenter.y * 0.28)
        } else {
            nose = noseCenter
        }

        let (e1Pre, e2Pre) = eyeL.x <= eyeR.x ? (eyeL, eyeR) : (eyeR, eyeL)
        var leftCorner: CGPoint
        var rightCorner: CGPoint
        if let lips = lm.outerLips, lips.pointCount > 2 {
            leftCorner = px(lips.normalizedPoints[0])
            rightCorner = leftCorner
            for p in lips.normalizedPoints {
                let q = px(p)
                if q.x < leftCorner.x { leftCorner = q }
                if q.x > rightCorner.x { rightCorner = q }
            }
        } else {
            // Tongue-out / wide-mouth rescue: synthesize mouth corners from eye-line + nose geometry
            // so FaceDetector NEVER drops the face during tongue-out or extreme expressions!
            let dx = e2Pre.x - e1Pre.x
            let dy = e2Pre.y - e1Pre.y
            let eyeMidX = (e1Pre.x + e2Pre.x) * 0.5
            let eyeMidY = (e1Pre.y + e2Pre.y) * 0.5
            let downX = nose.x - eyeMidX
            let downY = nose.y - eyeMidY
            let mouthMidX = eyeMidX + downX * 1.95
            let mouthMidY = eyeMidY + downY * 1.95
            leftCorner = CGPoint(x: mouthMidX - dx * 0.42, y: mouthMidY - dy * 0.42)
            rightCorner = CGPoint(x: mouthMidX + dx * 0.42, y: mouthMidY + dy * 0.42)
        }

        let (e1, e2) = eyeL.x <= eyeR.x ? (eyeL, eyeR) : (eyeR, eyeL)
        let (m1, m2) = leftCorner.x <= rightCorner.x ? (leftCorner, rightCorner) : (rightCorner, leftCorner)

        // v9.3: Rotation-invariant sanity guard (projects nose & mouth onto face's local downward normal
        // perpendicular to eye axis, so 35-85 deg tilted heads NEVER drop out and cause flicker!)
        let eyeDist = hypot(e2.x - e1.x, e2.y - e1.y)
        let mouthDist = hypot(m2.x - m1.x, m2.y - m1.y)
        let eyeMidX = (e1.x + e2.x) * 0.5
        let eyeMidY = (e1.y + e2.y) * 0.5
        let mouthMidX = (m1.x + m2.x) * 0.5
        let mouthMidY = (m1.y + m2.y) * 0.5
        let boxW = b.width * CGFloat(width)
        guard eyeDist >= max(3.5, boxW * 0.11),
              mouthDist >= max(2.0, eyeDist * 0.18) else {
            return nil
        }
        // Unit eye-right vector (ux, uy) and downward normal (-uy, ux) in top-left pixel coords
        let ux = (e2.x - e1.x) / eyeDist
        let uy = (e2.y - e1.y) / eyeDist
        let downX = -uy
        let downY = ux
        let mouthProj = (mouthMidX - eyeMidX) * downX + (mouthMidY - eyeMidY) * downY
        let noseProj = (nose.x - eyeMidX) * downX + (nose.y - eyeMidY) * downY
        guard mouthProj > eyeDist * 0.22,
              noseProj > -eyeDist * 0.22,
              noseProj < mouthProj + eyeDist * 0.22 else {
            return nil
        }

        return [e1, e2, nose, m1, m2]
    }
}

// MARK: - Frame -> UIImage helpers

enum FrameImage {
    private static let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    static func cgImage(from pixelBuffer: CVPixelBuffer) -> CGImage? {
        let ci = CIImage(cvPixelBuffer: pixelBuffer)
        return ciContext.createCGImage(ci, from: ci.extent)
    }

    static func uiImage(from pixelBuffer: CVPixelBuffer) -> UIImage? {
        guard let cg = cgImage(from: pixelBuffer) else { return nil }
        return UIImage(cgImage: cg)
    }

    static func thumbnail(from pixelBuffer: CVPixelBuffer, face: CGRect, size: CGFloat = 220) -> UIImage? {
        guard let cg = cgImage(from: pixelBuffer) else { return nil }
        let full = CGRect(x: 0, y: 0, width: cg.width, height: cg.height)
        let crop = face.expanded(by: 1.5, clampedTo: full).integral
        guard crop.width > 4, crop.height > 4 else { return nil }
        guard let cropped = cg.cropping(to: crop) else { return nil }
        let renderer = UIGraphicsImageRenderer(size: CGSize(width: size, height: size))
        return renderer.image { _ in
            let scale = max(size / crop.width, size / crop.height)
            let w = crop.width * scale
            let h = crop.height * scale
            UIImage(cgImage: cropped).draw(in: CGRect(x: (size - w) / 2, y: (size - h) / 2, width: w, height: h))
        }
    }
}
