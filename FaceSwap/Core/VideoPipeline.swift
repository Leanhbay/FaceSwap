import Foundation
import AVFoundation
import CoreVideo
import CoreImage
import ImageIO
import UIKit

enum PipelineError: LocalizedError {
    case noVideoTrack
    case lowStorage
    case readerFailed(String)
    case writerFailed(String)
    case exportFailed
    case outputCorrupted
    case cancelled

    var errorDescription: String? {
        switch self {
        case .noVideoTrack: return "File này không có track video"
        case .lowStorage: return "Bộ nhớ trống iPhone không đủ (cần trống ít nhất gấp 3 lần dung lượng video gốc)"
        case .readerFailed(let s): return "Không đọc được video: \(s)"
        case .writerFailed(let s): return "Không ghi được video: \(s)"
        case .exportFailed: return "Ghép âm thanh thất bại"
        case .outputCorrupted: return "File video xuất ra bị lỗi, vui lòng thử lại"
        case .cancelled: return "Đã huỷ"
        }
    }
}

struct PoseReferenceFace {
    let yawDeg: Double
    let pitchDeg: Double
    let embedding: [Float]
    let geometry: FaceGeometryMetrics
    let wideSource256: [Float]
    let lipCrop256: [Float]
    let lipOuter256: [CGPoint]
    let lipInner256: [CGPoint]

    init(yawDeg: Double,
         pitchDeg: Double,
         embedding: [Float],
         geometry: FaceGeometryMetrics = .neutral,
         wideSource256: [Float] = [],
         lipCrop256: [Float] = [],
         lipOuter256: [CGPoint] = [],
         lipInner256: [CGPoint] = []) {
        self.yawDeg = yawDeg
        self.pitchDeg = pitchDeg
        self.embedding = embedding
        self.geometry = geometry
        self.wideSource256 = wideSource256
        self.lipCrop256 = lipCrop256
        self.lipOuter256 = lipOuter256
        self.lipInner256 = lipInner256
    }
}

/// Clean LiveFaceCam-parity options (NO auto-proportion warping!).
enum RenderSpeedMode: Int, CaseIterable, Identifiable {
    case turbo = 0        // Siêu tốc 3.5x (256px + skip 3 heavy CPU VFX)
    case balanced = 1     // Cân bằng 2x (Song song ANE + BiSeNet thông minh + 512 cận mặt >= 340px)
    case ultraQuality = 2 // Siêu nét 512 (Full 512 + full BiSeNet + vẫn giữ song song phần cứng)
    var id: Int { rawValue }
    var shortTitle: String {
        switch self {
        case .turbo:        return "Siêu tốc 3.5×"
        case .balanced:     return "Cân bằng 2×"
        case .ultraQuality: return "Siêu nét 512"
        }
    }
}

struct SwapOptions {
    var speedMode: RenderSpeedMode = .balanced
    var colorMatch: Bool = true
    var detailBoost2x: Bool = false      // v13.1 Turbo Realism: 1-pass 256px VFX + Face-Only SPAN x4 (6x faster, zero 4-tile seam!)
    var temporalSmooth: Bool = true      // Frame smoothing (anti-flicker)
    var xsegOcclusion: Bool = true       // FaceFusion XSeg neural occluder
    var bisenetRegion: Bool = true       // FaceFusion BiSeNet 19-class region parser
    var preserveInnerMouth: Bool = true  // Keep original teeth/tongue/mouth natural
    var useVideoMouth: Bool = true       // [v24.3] true = Video-Mouth (v24.2), false = Micro Lip-Corner Warp (Source Lips)
    var keepOriginalEyebrows: Bool = false // [v27.0] true = Giữ lông mày video gốc (tách từ SegFormer + BiSeNet), false = Lông mày ảnh nguồn
    var restoreEyes: Bool = false        // v16.5 Pure Identity: OFF by default so target eyes NEVER overwrite source eyes!
    var restoreEyesBlend: Float = 0.12   // Gentle catchlight blend when manually enabled
    var contourMask: Bool = false        // [v28.3] OFF by default (SegFormer + XSeg handles edges cleanly)
    var textureTransfer: Float = 0.14    // [v28.0] Natural camera skin-pore realism (zero plastic/fake sticker look!)
    var laplacianBlend: Bool = true      // True 3-Level Laplacian Pyramid Multi-Band Blending
    var opticalFlowSmooth: Bool = true   // Motion-compensated optical-flow temporal consistency
    var twoPassTracking: Bool = true     // [v9.4] Two-Pass Bidirectional Zero-Phase Tracking & Gap Bridging
    var dense68Landmarks: Bool = true    // FaceFusion 2DFAN4 68-point 3D facial landmarker
    // v9.0 Full 20-Feature Cinema VFX Options
    var motionBlurMatch: Bool = false    // [v28.3] OFF by default (keeps source eyes crisp; enable only for fast-panning video)
    var defocusMatch: Bool = false       // [v28.3] OFF by default (prevents softening swapped eyes on soft/low-light video)
    var spectralReGrain: Bool = true     // [03] Reality-referenced sensor ISO re-graining
    var mklColorTransfer: Bool = true    // [04] DeepFaceLab MKL 3x3 covariance color transfer
    var hdrWideGamut: Bool = true        // [05] Preserve Display P3 / Rec.709 color profile
    var physicsRelighting: Bool = true   // [06] 2.5D cast-shadow & Cook-Torrance specular transfer
    var glassesReflection: Bool = false  // [v28.3] OFF by default (enable only when subject wears glasses)
    var lipSaturationBoost: Float = 0.0  // [08] Per-part lip color saturation (-0.5..+0.5)
    var makeupTransfer: Float = 0.0      // [v22.2] Zero-Double-Lip: never bleed original lip color/shape over swapped lips!
    var gazeAlignment: Bool = false      // v16.5 Pure Identity: OFF by default (prevents target eye/nose-bridge overwrite)
    var differencingMask: Bool = false   // [11] VisoMaster differencing mask for fine accessories
    var autoRotation: Bool = false       // [v28.3] OFF by default (enable only for sideways/upside-down faces)
    var useCodeFormer: Bool = false      // v14.0 Lean Pro: opt-in when bundled
    var codeFormerFidelity: Float = 0.68 // [13] CodeFormer fidelity weight w (0..1)
    var identityAnchor: Bool = true      // [14] Closed-loop ArcFace identity drift guard
    var sceneMarkers: [SceneMarker] = [] // [18] Per-scene keyframe markers
    var faceEditor = FaceEditorParams()  // [20] Manual LivePortrait Face Editor controls
    var faceDebugger: Bool = false       // FaceFusion Face Debugger overlay (boxes + landmarks)
    var expressionRestorer: Bool = false // v16.5 Pure Identity: OFF when LivePortrait lp_* is not bundled (zero target-shadow bleed!)
    var expressionFactor: Float = 0.65   // v16.8 LivePortrait 3-model sweet spot (natural 1:1 micro-expressions, zero warp!)
    var expressionUpperFace: Bool = true // Restore eyes & brows
    var expressionLowerFace: Bool = true // Restore mouth & chin
    var frameEnhancer: Bool = false      // v14.0 Lean Pro: OFF by default for fast video (use for still photos or manual toggle)
    var frameEnhancerBlend: Float = 0.45 // v13.1 Turbo Realism: Face-Only SPAN x4 crispness
    var maskBlur: Float = 0.25           // Tight cinematic jaw/cheek feathering
    var sharpenStrength: Float = 0.24
    var enhancerBlend: Float = 0.48      // v16.6 Ultra-Detail Pure Identity: razor-sharp 512px eyes/pores without FFHQ identity drift!
    var skinSmoothing: Float = 0.0       // 0..1
    var faceBrightness: Float = 0.0      // -0.5..+0.5
    var faceWarmth: Float = 0.0          // -0.5..+0.5
    var blendStrength: Double = 1.00
    var maxDimension: CGFloat = 1920
    var trimStartSeconds: Double = 0.0
    var trimEndSeconds: Double = 0.0
}

struct PipelineProgress {
    let fraction: Double
    let currentFrame: Int
    let totalFrames: Int
    let etaSeconds: Double?
    let thermalWarning: Bool
    let stageLabel: String

    init(fraction: Double, currentFrame: Int, totalFrames: Int, etaSeconds: Double?, thermalWarning: Bool, stageLabel: String = "") {
        self.fraction = fraction
        self.currentFrame = currentFrame
        self.totalFrames = totalFrames
        self.etaSeconds = etaSeconds
        self.thermalWarning = thermalWarning
        self.stageLabel = stageLabel
    }
}

struct FaceTarget {
    var startTime: CMTime
    var normalizedBox: CGRect
    var embedding: [Float]
    var sourcePoses: [PoseReferenceFace] = []
}

final class TargetTracker {
    private var boxes: [CGRect?]
    private var lastSeenBoxes: [CGRect?]
    private var lastFaces: [DetectedFace?]
    private var lastSmoothPoints: [[CGPoint]?]
    private var lastEyeDist: [CGFloat?]
    private var lastRollRad: [CGFloat?]
    private var kalmanBoxes: [KalmanBox2D]
    private var euroFilters: [FSOneEuroFilterBridge]
    private var landmarkHistory3: [[[CGPoint]]]
    private var misses: [Int]
    private let embeddings: [[Float]]
    private var trackletEmbeddings: [[Float]]
    // v10.0: Multi-Pose Tracklet Bank (up to 6 diverse-angle embeddings per target for long-video Re-ID!)
    private var poseBank: [[[Float]]]
    private let seedNormBoxes: [CGRect]

    init(targets: [FaceTarget]) {
        boxes = targets.map { _ -> CGRect? in nil }
        lastSeenBoxes = targets.map { _ -> CGRect? in nil }
        lastFaces = targets.map { _ -> DetectedFace? in nil }
        lastSmoothPoints = targets.map { _ -> [CGPoint]? in nil }
        lastEyeDist = targets.map { _ -> CGFloat? in nil }
        lastRollRad = targets.map { _ -> CGFloat? in nil }
        kalmanBoxes = targets.map { _ in KalmanBox2D() }
        // [v26.0] Tighter One-Euro cutoff (1.15 / 0.18) suppresses 1.5-2.5px SCRFD eye-landmark jitter during blinks/hair occlusion
        // [v28.0] Responsive Zero-Lag One-Euro Filter: tracks head movement tightly with zero 1-2 frame lag/jitter!
        euroFilters = targets.map { _ in FSOneEuroFilterBridge(pointCount: 5, minCutoff: 1.05, beta: 0.22) }
        landmarkHistory3 = targets.map { _ in [] }
        misses = targets.map { _ in 0 }
        embeddings = targets.map { $0.embedding }
        trackletEmbeddings = targets.map { $0.embedding }
        poseBank = targets.map { $0.embedding.isEmpty ? [] : [$0.embedding] }
        seedNormBoxes = targets.map { $0.normalizedBox }
    }

    /// True when at least one tracked target can safely coast across a 1-10 frame detection drop.
    var hasCoastableTargets: Bool {
        for t in 0..<boxes.count {
            if misses[t] < 8, lastFaces[t] != nil, lastSmoothPoints[t] != nil { return true }
        }
        return false
    }

    /// Predicted Kalman bounding boxes for active targets (used as ROI rescue hints in FaceDetector).
    var predictedBoxes: [CGRect] {
        boxes.compactMap { $0 }
    }

    /// Resets all temporal tracker states cleanly on a detected scene cut.
    func resetAll() {
        for t in 0..<boxes.count {
            boxes[t] = nil
            lastFaces[t] = nil
            lastSmoothPoints[t] = nil
            lastEyeDist[t] = nil
            lastRollRad[t] = nil
            misses[t] = 0
            kalmanBoxes[t].reset()
            euroFilters[t].reset()
            landmarkHistory3[t].removeAll(keepingCapacity: true)
        }
    }

    /// v12.5: Keeps Pass-2 live tracker warm from Two-Pass preMatches so if a gap ever falls through,
    /// tracker immediately coasts seamlessly instead of dropping the swapped face for 1-N frames!
    func syncFromPreScan(_ preMatches: [PreScannedTargetMatch]) {
        for pm in preMatches {
            let t = pm.targetIndex
            guard t >= 0, t < boxes.count else { continue }
            boxes[t] = pm.face.box
            lastSeenBoxes[t] = pm.face.box
            lastFaces[t] = pm.face
            lastSmoothPoints[t] = pm.smoothPoints
            misses[t] = 0
            // v15.5: Keep Kalman & One-Euro warm so any Pass 1 -> Pass 2 fallback has zero 1-frame jump!
            _ = kalmanBoxes[t].update(box: pm.face.box)
            if pm.smoothPoints.count >= 5 {
                let nsPts = pm.smoothPoints.map { NSValue(cgPoint: $0) }
                _ = euroFilters[t].filterPoints(nsPts, dt: 1.0 / 30.0)
                let dx = pm.smoothPoints[1].x - pm.smoothPoints[0].x
                let dy = pm.smoothPoints[1].y - pm.smoothPoints[0].y
                let ed = hypot(dx, dy)
                if ed > 4.0 {
                    lastEyeDist[t] = ed
                    lastRollRad[t] = atan2(dy, dx)
                }
            }
        }
    }

    func update(faces: [DetectedFace],
                dt: Double,
                frameWidth: Int,
                frameHeight: Int,
                framePtr: UnsafePointer<UInt8>,
                bpr: Int,
                recognizer: ArcFace?,
                camDx: CGFloat = 0,
                camDy: CGFloat = 0) -> [(targetIndex: Int, face: DetectedFace, smoothPoints: [CGPoint], coastFade: Double, isRealDetection: Bool)] {
        // v9.5: BoT-SORT Camera Motion Compensation (CMC) before association
        if abs(camDx) > 0.5 || abs(camDy) > 0.5 {
            for t in 0..<boxes.count {
                kalmanBoxes[t].applyCameraShift(dx: camDx, dy: camDy)
                if let b = boxes[t] { boxes[t] = b.offsetBy(dx: camDx, dy: camDy) }
            }
        }

        var result: [(targetIndex: Int, face: DetectedFace, smoothPoints: [CGPoint], coastFade: Double, isRealDetection: Bool)] = []
        var faceEmbeddings: [Int: [Float]] = [:]

        func embeddingForFace(_ idx: Int) -> [Float]? {
            if let cached = faceEmbeddings[idx] { return cached }
            guard let rec = recognizer else { return nil }
            let face = faces[idx]
            guard let toFace = FaceAlign.similarity(from: face.points, to: FaceAlign.template(size: ArcFace.inputSize)) else { return nil }
            var crop = [Float](repeating: 0, count: ArcFace.inputSize * ArcFace.inputSize * 3)
            ImageOps.warpToFace(base: framePtr, srcWidth: frameWidth, srcHeight: frameHeight, srcBPR: bpr,
                                dstToSrc: toFace.inverse(), size: ArcFace.inputSize, out: &crop)
            guard let emb = try? rec.embedding(planarRGB: crop) else { return nil }
            faceEmbeddings[idx] = emb
            return emb
        }

        // v9.5: Global Optimal Hungarian Assignment fusing IoU/Motion + ArcFace Seed & Tracklet Gallery Re-ID!
        var assignedFace = [Int](repeating: -1, count: boxes.count)
        let isMultiPerson = (boxes.count > 1 || faces.count > 1)
        if !faces.isEmpty && !boxes.isEmpty {
            let invalidCost: Float = 100.0
            var costMatrix = [[Float]](repeating: [Float](repeating: invalidCost, count: faces.count), count: boxes.count)

            for t in 0..<boxes.count {
                let hasSeed = !embeddings[t].isEmpty
                let hasTracklet = !trackletEmbeddings[t].isEmpty
                // v10.5: Prefer active box -> lastSeenBox (never lost on long videos!) -> seedNormBox
                let priorBox: CGRect? = boxes[t] ?? lastSeenBoxes[t] ?? {
                    let nb = seedNormBoxes[t]
                    guard nb.width > 0.01 && nb.height > 0.01 else { return nil }
                    return CGRect(x: nb.origin.x * CGFloat(frameWidth),
                                  y: nb.origin.y * CGFloat(frameHeight),
                                  width: nb.width * CGFloat(frameWidth),
                                  height: nb.height * CGFloat(frameHeight))
                }()

                for d in 0..<faces.count {
                    let f = faces[d]
                    var motionCost: Float = 1.0
                    var iouVal: Float = 0.0
                    var hasSpatialGate = false

                    if let known = priorBox {
                        iouVal = Float(TargetTracker.iou(known, f.box))
                        let dist = hypot(f.center.x - known.midX, f.center.y - known.midY)
                        let refDim = max(known.width, known.height, 1.0)
                        let normDist = Float(dist / (refDim * 2.5))
                        let sizeRatio = Float(min(f.box.width, known.width) / max(1.0, max(f.box.width, known.width)))
                        if iouVal > 0.06 || (normDist < 1.0 && sizeRatio > 0.35) {
                            hasSpatialGate = true
                            motionCost = min(1.0, (1.0 - iouVal) * 0.55 + min(1.0, normDist) * 0.45)
                        }
                    }

                    // Always compute ArcFace similarity on multi-person frames or when spatial lock is uncertain
                    var appCost: Float = 0.45
                    var simMax: Float = -1.0
                    let needReID = isMultiPerson || !hasSpatialGate
                    if needReID && (hasSeed || hasTracklet || !poseBank[t].isEmpty), let emb = embeddingForFace(d) {
                        if hasSeed { simMax = max(simMax, MLUtil.cosine(embeddings[t], emb)) }
                        if hasTracklet { simMax = max(simMax, MLUtil.cosine(trackletEmbeddings[t], emb)) }
                        for bankEmb in poseBank[t] {
                            simMax = max(simMax, MLUtil.cosine(bankEmb, emb))
                        }
                        appCost = max(0.0, min(1.0, 1.0 - simMax))
                    }

                    // v10.6 Background-Face Anti-Hijack Guard:
                    // When we have a known foreground box, NEVER jump onto a tiny/distant background face with low Re-ID!
                    let isTinyBackgroundMismatch: Bool = {
                        guard let known = priorBox else { return false }
                        let sr = min(f.box.width, known.width) / max(1.0, max(f.box.width, known.width))
                        let dist = hypot(f.center.x - known.midX, f.center.y - known.midY)
                        let farAndTiny = (sr < 0.32 || dist > max(known.width, known.height) * 2.8)
                        return farAndTiny && (simMax >= 0 && simMax < 0.24)
                    }()

                    if !isMultiPerson {
                        if hasSpatialGate {
                            costMatrix[t][d] = simMax >= 0 ? (0.65 * motionCost + 0.35 * appCost) : (motionCost * 0.80)
                        } else if !isTinyBackgroundMismatch && (simMax >= -0.10 || !hasSeed) {
                            costMatrix[t][d] = min(0.85, 0.15 + 0.65 * appCost)
                        }
                    } else if boxes.count == 1 {
                        // v10.6: User selected 1 target while extra background faces exist -> prefer size/spatial consistency + ReID,
                        // and NEVER hijack onto a tiny background face!
                        if isTinyBackgroundMismatch {
                            // Leave invalidCost so tracker coasts main subject instead of jumping to background person!
                        } else if hasSpatialGate {
                            costMatrix[t][d] = simMax >= 0 ? (0.52 * motionCost + 0.48 * appCost) : (motionCost * 0.85)
                        } else if simMax >= 0.06 {
                            costMatrix[t][d] = min(0.92, 0.20 + 0.75 * appCost)
                        }
                    } else {
                        // Multi-target: NEVER reject spatial lock (iou > 0.18) on profile/expression dips; allow 0.08 re-acquire!
                        if iouVal > 0.18 {
                            costMatrix[t][d] = simMax >= 0 ? (0.50 * motionCost + 0.50 * appCost) : motionCost
                        } else if hasSpatialGate && (simMax >= 0.04 || simMax < 0) {
                            costMatrix[t][d] = simMax >= 0 ? (0.45 * motionCost + 0.55 * appCost) : motionCost
                        } else if simMax >= 0.08 {
                            costMatrix[t][d] = min(0.94, 0.18 + 0.78 * appCost)
                        }
                    }
                }
            }

            let pairs = HungarianMatcher.solve(costMatrix: costMatrix)
            for pair in pairs {
                let c = costMatrix[pair.row][pair.col]
                if c < 0.98 {
                    assignedFace[pair.row] = pair.col
                }
            }
        }

        for t in 0..<boxes.count {
            let best = assignedFace[t]
            if best >= 0 {
                let f = faces[best]
                // Update Tracklet EMA Re-ID Gallery on clear near-frontal frames (RTAT principle)
                if abs(f.yawDeg) < 35.0, let emb = embeddingForFace(best) {
                    if trackletEmbeddings[t].count == emb.count {
                        var sumSq: Float = 0
                        var updated = [Float](repeating: 0, count: emb.count)
                        for k in 0..<emb.count {
                            let v = trackletEmbeddings[t][k] * 0.85 + emb[k] * 0.15
                            updated[k] = v; sumSq += v * v
                        }
                        let invNorm = 1.0 / max(sqrt(sumSq), 1e-6)
                        for k in 0..<emb.count { updated[k] *= invNorm }
                        trackletEmbeddings[t] = updated
                        if poseBank[t].count < 6 {
                            let maxBankSim = poseBank[t].map { MLUtil.cosine($0, emb) }.max() ?? 0
                            if maxBankSim > 0.32 && maxBankSim < 0.84 {
                                poseBank[t].append(emb)
                            }
                        }
                    } else {
                        trackletEmbeddings[t] = emb
                        if poseBank[t].isEmpty { poseBank[t].append(emb) }
                    }
                }
                if let prevBox = boxes[t] {
                    let jumpDist = hypot(f.center.x - prevBox.midX, f.center.y - prevBox.midY)
                    if jumpDist > max(prevBox.width, prevBox.height) * 2.2 {
                        euroFilters[t].reset()
                        landmarkHistory3[t].removeAll(keepingCapacity: true)
                        lastEyeDist[t] = nil
                    }
                }
                // v17.0 Zero-Lag Spike-Only Filter: tracks real head turns with 0-frame lag while rejecting single-frame glitch spikes!
                var stabilizedRaw = f.points
                if f.points.count == 5 {
                    landmarkHistory3[t].append(f.points)
                    if landmarkHistory3[t].count > 3 { landmarkHistory3[t].removeFirst() }
                    if landmarkHistory3[t].count == 3 {
                        let p0 = landmarkHistory3[t][0], p1 = landmarkHistory3[t][1], p2 = landmarkHistory3[t][2]
                        let faceScale = max(24.0, max(f.box.width, f.box.height))
                        let spikeThresh = max(4.5, faceScale * 0.045)
                        for k in 0..<5 {
                            let predX = 2.0 * p1[k].x - p0[k].x
                            let predY = 2.0 * p1[k].y - p0[k].y
                            let err = hypot(p2[k].x - predX, p2[k].y - predY)
                            if err > spikeThresh {
                                let xs = [p0[k].x, p1[k].x, p2[k].x].sorted()
                                let ys = [p0[k].y, p1[k].y, p2[k].y].sorted()
                                stabilizedRaw[k] = CGPoint(x: xs[1], y: ys[1])
                            }
                        }
                    }
                }
                let nsPts = stabilizedRaw.map { NSValue(cgPoint: $0) }
                var filtered = euroFilters[t].filterPoints(nsPts, dt: max(dt, 1.0 / 60.0)).map { $0.cgPointValue }

                // Scale-lock stabilizer: prevents inter-ocular distance pulsing ("co giãn" / breathing face!)
                if filtered.count >= 5 {
                    let curEye = hypot(filtered[1].x - filtered[0].x, filtered[1].y - filtered[0].y)
                    if curEye > 4.0 {
                        if let prevEye = lastEyeDist[t], prevEye > 4.0 {
                            let ratio = curEye / prevEye
                            // Clamp per-frame scale change to +-3.5% unless big zoom/scene jump
                            if ratio > 0.72 && ratio < 1.38 {
                                let clampedRatio = min(max(ratio, 0.90), 1.10)
                                let targetEye = prevEye * clampedRatio
                                let scaleAdj = targetEye / curEye
                                var cx: CGFloat = 0, cy: CGFloat = 0
                                for pt in filtered { cx += pt.x; cy += pt.y }
                                cx /= CGFloat(filtered.count); cy /= CGFloat(filtered.count)
                                filtered = filtered.map {
                                    CGPoint(x: cx + ($0.x - cx) * scaleAdj, y: cy + ($0.y - cy) * scaleAdj)
                                }
                                lastEyeDist[t] = prevEye * 0.35 + targetEye * 0.65
                            } else {
                                lastEyeDist[t] = curEye
                            }
                        } else {
                            lastEyeDist[t] = curEye
                        }
                    }
                    // v15.5 Roll Angle Clamp: suppresses spurious 1-frame rotational twist when hair/glasses occlude one eye!
                    let rdx = filtered[1].x - filtered[0].x
                    let rdy = filtered[1].y - filtered[0].y
                    let curRoll = atan2(rdy, rdx)
                    if let prevRoll = lastRollRad[t] {
                        var dRoll = curRoll - prevRoll
                        while dRoll > .pi { dRoll -= 2.0 * .pi }
                        while dRoll < -.pi { dRoll += 2.0 * .pi }
                        if abs(dRoll) > 0.20 && abs(dRoll) < 0.55 {
                            let clampedDelta = min(max(dRoll, -0.20), 0.20)
                            let corr = clampedDelta - dRoll
                            let cA = cos(corr), sA = sin(corr)
                            var rcx: CGFloat = 0, rcy: CGFloat = 0
                            for pt in filtered { rcx += pt.x; rcy += pt.y }
                            rcx /= CGFloat(filtered.count); rcy /= CGFloat(filtered.count)
                            filtered = filtered.map { pt in
                                let px = pt.x - rcx, py = pt.y - rcy
                                return CGPoint(x: rcx + px * cA - py * sA, y: rcy + px * sA + py * cA)
                            }
                            lastRollRad[t] = prevRoll + clampedDelta
                        } else {
                            lastRollRad[t] = curRoll
                        }
                    } else {
                        lastRollRad[t] = curRoll
                    }
                }

                let updatedBox = misses[t] > 0 ? kalmanBoxes[t].reacquire(box: f.box, missedFrames: misses[t]) : kalmanBoxes[t].update(box: f.box)
                boxes[t] = updatedBox
                lastSeenBoxes[t] = updatedBox
                lastFaces[t] = f
                lastSmoothPoints[t] = filtered
                misses[t] = 0
                result.append((targetIndex: t, face: f, smoothPoints: filtered, coastFade: 1.0, isRealDetection: true))
            } else {
                misses[t] += 1
                // v15.0 Anti-Ghost Coasting: max 5 frames with damped velocity so fast head turns NEVER stamp a ghost face!
                if misses[t] <= 3, let lf = lastFaces[t], let lp = lastSmoothPoints[t] { // [v29.2] Strict 3-frame (0.1s) max coasting -> zero face drift!
                    let prevBox = boxes[t] ?? lf.box
                    let predBox = kalmanBoxes[t].predict() ?? prevBox
                    let maxStep = max(prevBox.width, prevBox.height) * 0.12
                    let dx = min(max(predBox.midX - prevBox.midX, -maxStep), maxStep) * 0.65
                    let dy = min(max(predBox.midY - prevBox.midY, -maxStep), maxStep) * 0.65
                    let clampedBox = prevBox.offsetBy(dx: dx, dy: dy)
                    let shiftPt: (CGPoint) -> CGPoint = { CGPoint(x: $0.x + dx, y: $0.y + dy) }
                    let shiftedPts = lp.map(shiftPt)
                    let shiftedFace = DetectedFace(
                        box: clampedBox,
                        points: lf.points.map(shiftPt),
                        contourPoints: lf.contourPoints.map(shiftPt),
                        innerMouthPoints: lf.innerMouthPoints.map(shiftPt),
                        leftEyePoints: lf.leftEyePoints.map(shiftPt),
                        rightEyePoints: lf.rightEyePoints.map(shiftPt),
                        expression: lf.expression,
                        geometry: lf.geometry,
                        score: lf.score,
                        yawDeg: lf.yawDeg,
                        pitchDeg: lf.pitchDeg
                    )
                    boxes[t] = clampedBox
                    lastFaces[t] = shiftedFace
                    lastSmoothPoints[t] = shiftedPts
                    let fade = max(0.45, 1.0 - Double(misses[t] - 1) * 0.08)
                    result.append((targetIndex: t, face: shiftedFace, smoothPoints: shiftedPts, coastFade: fade, isRealDetection: false))
                } else if misses[t] > 12 {
                    boxes[t] = nil; lastFaces[t] = nil; lastSmoothPoints[t] = nil; lastEyeDist[t] = nil; lastRollRad[t] = nil
                    kalmanBoxes[t].reset()
                    euroFilters[t].reset()
                }
            }
        }
        return result
    }

    func headVelocity(for targetIndex: Int) -> (vx: CGFloat, vy: CGFloat) {
        guard targetIndex >= 0, targetIndex < kalmanBoxes.count else { return (0, 0) }
        return kalmanBoxes[targetIndex].velocity
    }

    static func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
        let inter = a.intersection(b)
        guard !inter.isNull, inter.width > 0, inter.height > 0 else { return 0 }
        let i = inter.width * inter.height
        let u = a.width * a.height + b.width * b.height - i
        return u > 0 ? i / u : 0
    }
}

final class VideoPipeline {
    private let detector = FaceDetector()
    private let metalProcessor = MetalFaceProcessor()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
    private let cpuCIContext = CIContext(options: [.useSoftwareRenderer: true, .cacheIntermediates: false])

    private func renderCI(_ image: CIImage, to dst: CVPixelBuffer, bounds: CGRect) {
        let cs = CGColorSpaceCreateDeviceRGB()
        let _: Void = BackgroundRenderManager.shared.runWithGPUCheck(
            gpu: { self.ciContext.render(image, to: dst, bounds: bounds, colorSpace: cs) },
            cpu: { self.cpuCIContext.render(image, to: dst, bounds: bounds, colorSpace: cs) }
        )
    }

    private static func sampleFrameLuma(ptr: UnsafePointer<UInt8>, outW: Int, outH: Int, bpr: Int) -> [Float] {
        var curLuma = [Float]()
        curLuma.reserveCapacity(256)
        let stepX = max(1, outW / 16)
        let stepY = max(1, outH / 16)
        let inv255: Float = 1.0 / 255.0
        for sy in 0..<16 {
            let py = min(outH - 1, sy * stepY)
            let row = py * bpr
            for sx in 0..<16 {
                let px = min(outW - 1, sx * stepX) * 4
                let bVal: Float = Float(ptr[row + px]) * 0.114
                let gVal: Float = Float(ptr[row + px + 1]) * 0.587
                let rVal: Float = Float(ptr[row + px + 2]) * 0.299
                curLuma.append((bVal + gVal + rVal) * inv255)
            }
        }
        return curLuma
    }

    private let cancelLock = NSLock()
    private var _isCancelled = false
    var isCancelled: Bool {
        get {
            cancelLock.lock()
            defer { cancelLock.unlock() }
            return _isCancelled
        }
        set {
            cancelLock.lock()
            _isCancelled = newValue
            cancelLock.unlock()
        }
    }

    func process(inputURL: URL,
                 outputURL: URL,
                 sourcePoses: [PoseReferenceFace],
                 targets: [FaceTarget],
                 options: SwapOptions = SwapOptions(),
                 progress: @escaping (PipelineProgress) -> Void) async throws {

        try checkStorageSpace(for: inputURL)

        let asset = AVURLAsset(url: inputURL)
        guard let videoTrack = try await asset.loadTracks(withMediaType: .video).first else {
            throw PipelineError.noVideoTrack
        }

        let naturalSize = try await videoTrack.load(.naturalSize)
        let preferred = try await videoTrack.load(.preferredTransform)
        let nominalFPS = max(try await videoTrack.load(.nominalFrameRate), 24)
        let fullDur = CMTimeGetSeconds(try await asset.load(.duration))

        let maxClipSeconds = 300.0
        let trimStart = max(0.0, min(options.trimStartSeconds, max(0, fullDur - 0.5)))
        let rawEnd = (options.trimEndSeconds > trimStart + 0.3) ? min(options.trimEndSeconds, fullDur) : fullDur
        let trimEnd = min(rawEnd, trimStart + maxClipSeconds)
        let clipDuration = max(0.5, trimEnd - trimStart)
        let clipRange = CMTimeRange(
            start: CMTime(seconds: trimStart, preferredTimescale: 600),
            duration: CMTime(seconds: clipDuration, preferredTimescale: 600)
        )

        let exif = VideoPipeline.exifOrientation(preferred)
        let rotated = (exif == .left || exif == .right || exif == .leftMirrored || exif == .rightMirrored)
        let baseW = abs(rotated ? naturalSize.height : naturalSize.width)
        let baseH = abs(rotated ? naturalSize.width : naturalSize.height)

        var scale: CGFloat = 1
        let longest = max(baseW, baseH)
        if options.maxDimension > 0 && longest > options.maxDimension {
            scale = options.maxDimension / longest
        }
        let outW = max(2, Int((baseW * scale).rounded()) & ~1)
        let outH = max(2, Int((baseH * scale).rounded()) & ~1)

        progress(PipelineProgress(fraction: 0.01, currentFrame: 0, totalFrames: 1, etaSeconds: nil, thermalWarning: false, stageLabel: "Đang nạp model HyperSwap…"))

        // Load LiveFaceCam HyperSwap 256 (preferred) or InSwapper 128 fallback
        let hyperSwapper: HyperSwapper? = HyperSwapper.makeBestAvailable()
        let classicSwapper: FaceSwapper? = (hyperSwapper == nil)
            ? (try? FaceSwapper(swapperURL: try req(FaceModels.swapper, "inswapper"), emapURL: try req(FaceModels.emap, "emap.bin")))
            : nil
        guard hyperSwapper != nil || classicSwapper != nil else {
            throw ModelError.missing("hyperswap_256")
        }
        let recognizer = try? ArcFace(url: try req(FaceModels.recognizer, "w600k_r50"))
        let codeFormer: CodeFormerRestorer? = (options.useCodeFormer && FaceModels.codeFormer != nil) ? (try? CodeFormerRestorer(url: FaceModels.codeFormer!)) : nil
        let enhancer: FaceEnhancer? = (codeFormer == nil && options.enhancerBlend > 0.05 && FaceModels.enhancer != nil)
            ? (try? FaceEnhancer(url: FaceModels.enhancer!))
            : nil

        struct PreparedSource {
            let poses: [PoseReferenceFace]
            let nsEmbs: [[NSNumber]]
            let nsYaws: [NSNumber]
            let nsPitches: [NSNumber]
            let baseEmb: [Float]
            let classicLatent: [Float]
            let fusedGeo3D: FaceGeometryMetrics
            let wideSource256: [Float]
            var lipCrop256: [Float]
            var lipOuter256: [CGPoint]
            var lipInner256: [CGPoint]
        }
        var targetSources: [PreparedSource] = targets.map { t in
            let p = t.sourcePoses.isEmpty ? sourcePoses : t.sourcePoses
            let emb = p.first?.embedding ?? []
            let fused = FaceGeometryMetrics.fuseMultiAngle(p.map { ($0.geometry, $0.yawDeg, $0.pitchDeg) })
            let wide256 = p.first(where: { $0.wideSource256.count == 256 * 256 * 3 })?.wideSource256 ?? []
            let lipPose = p.first(where: { $0.lipCrop256.count == 256 * 256 * 3 && $0.lipOuter256.count >= 12 && $0.lipInner256.count == $0.lipOuter256.count })
            return PreparedSource(
                poses: p,
                nsEmbs: p.map { $0.embedding.map { NSNumber(value: $0) } },
                nsYaws: p.map { NSNumber(value: $0.yawDeg) },
                nsPitches: p.map { NSNumber(value: $0.pitchDeg) },
                baseEmb: emb,
                classicLatent: classicSwapper?.latent(from: emb) ?? [],
                fusedGeo3D: fused,
                wideSource256: wide256,
                lipCrop256: lipPose?.lipCrop256 ?? [],
                lipOuter256: lipPose?.lipOuter256 ?? [],
                lipInner256: lipPose?.lipInner256 ?? []
            )
        }

        progress(PipelineProgress(fraction: 0.02, currentFrame: 0, totalFrames: 1, etaSeconds: nil, thermalWarning: false, stageLabel: "Đang nạp XSeg & 3D Mesh…"))

        // FaceFusion Composable Mask Engine (Box Mask + XSeg Occluder + BiSeNet 19-Class Parser)
        let masker = FaceFusionMasker()
        let landmarker68: DenseFaceLandmarker? = options.dense68Landmarks ? DenseFaceLandmarker() : nil
        // [v25.3] Ensure every target has 40-pt source lip landmarks (even when loaded from saved Vault faces!)
        if !options.useVideoMouth, let lmDet = landmarker68 {
            for idx in 0..<targetSources.count {
                if targetSources[idx].lipCrop256.isEmpty && targetSources[idx].wideSource256.count == 256 * 256 * 3 {
                    if let lmSrc = lmDet.detect(planarRGB: targetSources[idx].wideSource256, size: 256),
                       lmSrc.outerLips.count >= 12, lmSrc.innerLips.count == lmSrc.outerLips.count {
                        targetSources[idx].lipCrop256 = targetSources[idx].wideSource256
                        targetSources[idx].lipOuter256 = lmSrc.outerLips
                        targetSources[idx].lipInner256 = lmSrc.innerLips
                    }
                }
            }
        }
        // [v22.5] Lazy-load LivePortrait ONLY when manual Face Editor is active (saves ~300MB RAM & prevents 4GB iPhone startup stall!)
        let expressionRestorer: ExpressionRestorer? = (options.expressionRestorer && options.faceEditor.isActive) ? ExpressionRestorer() : nil
        // [v25.2] Defer LivePortrait 2.3x load until AFTER Pass 1 & ONLY on >=6GB RAM iPhones (protects 4GB iPhone 13 mini from 3% GPU freeze/overheat!)
        var livePortraitMouth: LivePortraitMouthEngine? = nil
        defer { livePortraitMouth?.releaseAll() }
        let frameEnhancer: FrameEnhancer? = (options.frameEnhancer && options.frameEnhancerBlend > 0.01) ? FrameEnhancer() : nil
        let ellipse256 = FaceFusionMasker.createBoxMask(size: 256, blur: options.maskBlur, paddingPct: 2)
        let ellipse512 = FaceFusionMasker.createBoxMask(size: 512, blur: options.maskBlur, paddingPct: 2)
        let ellipse128 = Self.liveFaceCamEllipseMask(size: 128)
        var orig256 = [Float](repeating: 0, count: 256 * 256 * 3)
        var orig512 = [Float](repeating: 0, count: 512 * 512 * 3)
        var orig128 = [Float](repeating: 0, count: 128 * 128 * 3)

        let reader = try AVAssetReader(asset: asset)
        reader.timeRange = clipRange
        let videoOut = AVAssetReaderTrackOutput(
            track: videoTrack,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        )
        videoOut.alwaysCopiesSampleData = false
        guard reader.canAdd(videoOut) else { throw PipelineError.readerFailed("canAdd = false") }
        reader.add(videoOut)

        let tempURL = outputURL.deletingLastPathComponent().appendingPathComponent("video_part_\(UUID().uuidString).mp4")
        try? FileManager.default.removeItem(at: tempURL)
        let writer = try AVAssetWriter(outputURL: tempURL, fileType: .mp4)
        writer.shouldOptimizeForNetworkUse = true

        let bitrate = max(8_000_000, Int(Double(outW * outH) * 0.22))
        var settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: outW,
            AVVideoHeightKey: outH,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: bitrate,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                AVVideoMaxKeyFrameIntervalKey: 60
            ]
        ]
        if options.hdrWideGamut {
            settings[AVVideoColorPropertiesKey] = [
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_P3_D65,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2
            ]
        }
        let writerInput = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        writerInput.expectsMediaDataInRealTime = false
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: writerInput,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: outW,
                kCVPixelBufferHeightKey as String: outH,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:]
            ]
        )
        guard writer.canAdd(writerInput) else { throw PipelineError.writerFailed("canAdd = false") }
        writer.add(writerInput)

        let totalFrames = max(1, Int((clipDuration * Double(nominalFPS)).rounded()))
        let nominalDt = 1.0 / Double(nominalFPS)
        let startWallTime = Date()
        var renderLoopStart: Date? = nil
        var lastProgressWall = Date()
        var lastProgressFrame = 0
        var emaRenderFPS: Double = 0.0
        let bounds = CGRect(x: 0, y: 0, width: outW, height: outH)

        // v9.4: Pass 1 — Fast Bidirectional Zero-Phase Trajectory Pre-Scan (0% -> 16% progress)
        var preScannedFrames: [[PreScannedTargetMatch]]? = nil
        if options.twoPassTracking && !targets.isEmpty {
            preScannedFrames = try await runPass1PreScan(
                asset: asset, videoTrack: videoTrack, clipRange: clipRange,
                exif: exif, scale: scale, outW: outW, outH: outH, bounds: bounds,
                nominalDt: nominalDt, totalFrames: totalFrames,
                targets: targets, recognizer: recognizer, options: options,
                progress: progress
            )
        }

        // [v25.2] RAM-Safe LivePortrait Mouth Activation: requires >= 5.5 GB physical RAM (iPhone 14 Pro / 15 Pro / 16+).
        // On 4 GB RAM iPhones (e.g. iPhone 13 mini), HyperSwap + v25.2 Zero-Split 100%-Shielded Mouth runs cool, fast & sharper!
        let hasHighRAMForLP = ProcessInfo.processInfo.physicalMemory >= 5_500_000_000
        if !options.useVideoMouth && hasHighRAMForLP {
            var wideByTarget: [Int: [Float]] = [:]
            for (idx, src) in targetSources.enumerated() where src.wideSource256.count == 256 * 256 * 3 {
                wideByTarget[idx] = src.wideSource256
            }
            if !wideByTarget.isEmpty {
                let engine = LivePortraitMouthEngine()
                if engine.isAvailable && engine.prepareSources(targetWideCrops: wideByTarget) > 0 {
                    livePortraitMouth = engine
                }
            }
        }

        guard writer.startWriting() else { throw PipelineError.writerFailed(writer.error?.localizedDescription ?? "startWriting") }
        writer.startSession(atSourceTime: .zero)
        guard reader.startReading() else { throw PipelineError.readerFailed(reader.error?.localizedDescription ?? "startReading") }

        let tracker = TargetTracker(targets: targets)
        let lightingStabilizer = TemporalLightingStabilizer()
        let cameraMotion = CameraMotionEstimator()
        var prevFaceCache: [Int: [Float]] = [:]
        var prev3DPoseCache: [Int: (yaw: Double, pitch: Double)] = [:]
        var prevOrigCache: [Int: [Float]] = [:]
        var prevMaskCache: [Int: [Float]] = [:]
        var prevFinalMaskCache: [Int: [Float]] = [:]
        var prevOuterLipCache: [Int: [CGPoint]] = [:]
        var prevInnerLipCache: [Int: [CGPoint]] = [:]
        var prevOccMaskCache: [Int: [Float]] = [:]
        var prevMouthOpenCache: [Int: Float] = [:]
        var prevHairPriorCache: [Int: [Float]] = [:]
        var cleanOrigCache: [Int: [Float]] = [:]
        var use512State: [Int: Bool] = [:]
        var prevBiRegionCache: [Int: [Float]] = [:]
        var prevBiMouthCache: [Int: [Float]] = [:]
        let aneQueue = DispatchQueue(label: "com.faceswap.ane.parallel", qos: .userInitiated, attributes: .concurrent)
        // v19.2 Max-Speed: Async double-buffered H.264/HEVC encode queue overlaps VideoToolbox encoding with next-frame AI!
        let encodeQueue = DispatchQueue(label: "com.faceswap.video.encode", qos: .userInitiated)
        let encodeSem = DispatchSemaphore(value: 2)
        let encodeGroup = DispatchGroup()
        let encodeLock = NSLock()
        var encodeError: Error? = nil
        var prevFrameLumaSample: [Float] = []
        metalProcessor.resetColorTemporalState()
        CinemaVFXEngine.resetEyelidClosureState()
        var frameIndex = 0
        var lastOutPTS: CMTime = .invalid

        while reader.status == .reading {
            if isCancelled {
                encodeGroup.wait()
                reader.cancelReading(); writer.cancelWriting()
                try? FileManager.default.removeItem(at: tempURL)
                throw PipelineError.cancelled
            }
            guard let sample = videoOut.copyNextSampleBuffer() else { break }

            let rawPTS = CMSampleBufferGetPresentationTimeStamp(sample)
            let relPTS = CMTimeSubtract(rawPTS, clipRange.start)
            var outPTS = CMTimeCompare(relPTS, .zero) < 0 ? .zero : relPTS
            // v14.1: Enforce strictly monotonic PTS so trimmed / B-frame videos NEVER fail AVAssetWriter append!
            if lastOutPTS.isValid && CMTimeCompare(outPTS, lastOutPTS) <= 0 {
                outPTS = CMTimeAdd(lastOutPTS, CMTime(value: 1, timescale: 600))
            }
            lastOutPTS = outPTS

            let thermal = ProcessInfo.processInfo.thermalState
            if thermal == .critical { try await Task.sleep(nanoseconds: 25_000_000) }

            var dstBuffer: CVPixelBuffer? = nil
            autoreleasepool {
                guard let srcBuffer = CMSampleBufferGetImageBuffer(sample),
                      let pool = adaptor.pixelBufferPool else { return }
                var dstOut: CVPixelBuffer?
                guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &dstOut) == kCVReturnSuccess,
                      let dst = dstOut else { return }

                let ci = CIImage(cvPixelBuffer: srcBuffer).oriented(exif)
                let extent = ci.extent
                let shifted = ci.transformed(by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
                let scaled = shifted.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
                self.renderCI(scaled, to: dst, bounds: bounds)

                let rawPre: [PreScannedTargetMatch]? = (preScannedFrames != nil && frameIndex < preScannedFrames!.count)
                    ? preScannedFrames![frameIndex] : nil
                // [v29.2] If Pass 1 missed this frame OR only has synthetic interpolated matches, run live Pass-2 rescue detection so landmarks NEVER drift off the head!
                let preHasReal = (rawPre?.contains(where: { $0.isRealDetection }) == true)
                let preMatches: [PreScannedTargetMatch]? = preHasReal ? rawPre : nil
                let faces: [DetectedFace] = (preMatches != nil) ? [] : ((try? detector.detectWithAutoRotation(
                    in: dst, tracked: true, allowRotation: options.autoRotation, hintBoxes: tracker.predictedBoxes, expectedCount: max(1, targets.count)
                )) ?? [])
                let hasWork = (preMatches != nil) || !faces.isEmpty || tracker.hasCoastableTargets
                if hasWork {
                    CVPixelBufferLockBaseAddress(dst, [])
                    var swappedFaceBoxes: [CGRect] = []
                    if let base = CVPixelBufferGetBaseAddress(dst) {
                        let bpr = CVPixelBufferGetBytesPerRow(dst)
                        let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * outH)

                        // v9.4: Scene-Cut Auto-Reset (16x16 luma MAD > 0.48 resets tracker + lighting + all temporal caches)
                        let curLuma = Self.sampleFrameLuma(ptr: UnsafePointer(ptr), outW: outW, outH: outH, bpr: bpr)
                        if prevFrameLumaSample.count == curLuma.count {
                            var mad: Float = 0
                            for i in 0..<curLuma.count { mad += abs(curLuma[i] - prevFrameLumaSample[i]) }
                            if (mad / Float(curLuma.count)) > 0.48 {
                                tracker.resetAll()
                                lightingStabilizer.reset()
                                cameraMotion.reset()
                                prevFaceCache.removeAll()
                                prevOrigCache.removeAll()
                                prevMaskCache.removeAll()
                                prevFinalMaskCache.removeAll()
                                prevOuterLipCache.removeAll()
                                prevInnerLipCache.removeAll()
                                prevOccMaskCache.removeAll()
                                prevMouthOpenCache.removeAll()
                                prevHairPriorCache.removeAll()
                                cleanOrigCache.removeAll()
                                use512State.removeAll()
                                metalProcessor.resetColorTemporalState()
                            }
                        }
                        prevFrameLumaSample = curLuma

                        let camShift = cameraMotion.estimateShift(framePtr: UnsafePointer(ptr), width: outW, height: outH, bpr: bpr)
                        let rawMatches: [(targetIndex: Int, face: DetectedFace, smoothPoints: [CGPoint], coastFade: Double, vx: CGFloat, vy: CGFloat, isReal: Bool)]
                        if let pm = preMatches {
                            tracker.syncFromPreScan(pm)
                            rawMatches = pm.map { ($0.targetIndex, $0.face, $0.smoothPoints, $0.coastFade, $0.vx, $0.vy, $0.isRealDetection) }
                        } else {
                            rawMatches = tracker.update(
                                faces: faces, dt: nominalDt,
                                frameWidth: outW, frameHeight: outH,
                                framePtr: UnsafePointer(ptr), bpr: bpr,
                                recognizer: recognizer,
                                camDx: camShift.dx, camDy: camShift.dy
                            ).map {
                                let v = tracker.headVelocity(for: $0.targetIndex)
                                return ($0.targetIndex, $0.face, $0.smoothPoints, $0.coastFade, v.vx, v.vy, $0.isRealDetection)
                            }
                        }
                        // v9.5 Back-to-Front Depth Ordering: paste smaller (farther) faces first, larger (closer) faces on top!
                        let matches = rawMatches.sorted { $0.face.area < $1.face.area }

                        for m in matches {
                            // v15.5 Anti-Double-Face Guard: never paste two targets onto the same overlapping face region!
                            if swappedFaceBoxes.contains(where: { TargetTracker.iou($0, m.face.box) > 0.35 }) {
                                continue
                            }
                            swappedFaceBoxes.append(m.face.box)
                            // Collect closer/larger foreground heads for Mutual Inter-Face Occlusion Exclusion (#5)
                            let frontHeads = matches.filter { $0.targetIndex != m.targetIndex && $0.face.area > m.face.area * 1.05 }.map { $0.face.box }
                            let srcInfo = targetSources[m.targetIndex]
                            var activeEmb = srcInfo.baseEmb
                            if srcInfo.poses.count > 1 {
                                let p3d = prev3DPoseCache[m.targetIndex]
                                let blendYaw = p3d != nil ? (m.face.yawDeg * 0.45 + p3d!.yaw * 0.55) : m.face.yawDeg
                                let blendPitch = p3d != nil ? (m.face.pitchDeg * 0.45 + p3d!.pitch * 0.55) : m.face.pitchDeg
                                let blendedNS = FSPoseIdentityBlender.interpolateEmbeddings(
                                    srcInfo.nsEmbs, yawsDeg: srcInfo.nsYaws, pitchesDeg: srcInfo.nsPitches,
                                    targetYawDeg: blendYaw, targetPitchDeg: blendPitch
                                )
                                let b = blendedNS.map { $0.floatValue }
                                if b.count == 512 { activeEmb = b }
                            }

                            if let hSwap = hyperSwapper {
                                hSwap.setEmbedding(activeEmb)

                                // Estimate mouth-open proxy from 5-pt landmarks for rigid upper-face alignment
                                let eyeDist5 = m.smoothPoints.count >= 5 ? hypot(m.smoothPoints[1].x - m.smoothPoints[0].x, m.smoothPoints[1].y - m.smoothPoints[0].y) : 1.0
                                let mouthMidY5 = m.smoothPoints.count >= 5 ? (m.smoothPoints[3].y + m.smoothPoints[4].y) * 0.5 : 0.0
                                let noseToMouth5 = m.smoothPoints.count >= 5 ? max(0.0, mouthMidY5 - m.smoothPoints[2].y) : 0.0
                                let mouthOpenRatio5: Float = Self.smoothedMouthOpen(exprRatio: m.face.expression.mouthOpenRatio, noseToMouth: noseToMouth5, eyeDist: eyeDist5, targetIndex: m.targetIndex, cache: &prevMouthOpenCache)

                                if options.detailBoost2x {
                                    // Exact LiveFaceCam 2x Pixel Boost (512x512 interleaved 4-tile weave!)
                                    guard let to512 = FaceAlign.weightedSimilarity(from: m.smoothPoints, to: FaceAlign.template(size: 512), mouthOpenRatio: mouthOpenRatio5) else { continue }
                                    ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: outW, srcHeight: outH, srcBPR: bpr,
                                                        dstToSrc: to512.inverse(), size: 512, out: &orig512)
                                    var swapInput512 = orig512
                                    CinemaVFXEngine.preEnhanceTinyBlurryCrop(&swapInput512, size: 512, faceBoxWidth: m.face.box.width)
                                    let swapRes512: ([Float], [Float]?)? = Self.swapPixelBoost2x(swapper: hSwap, orig512: swapInput512)
                                        ?? prevFaceCache[m.targetIndex].flatMap { $0.count == 512 * 512 * 3 ? ($0, nil) : nil }
                                    if let (swapped512, aiMask512) = swapRes512 {
                                        var face = swapped512
                                        var mask = ellipse512
                                        if let am = aiMask512 {
                                            for i in 0..<mask.count { mask[i] = min(mask[i], am[i]) }
                                        }
                                        if options.xsegOcclusion, let xm = masker.createOcclusionMask(origPlanarRGB: orig512, size: 512) {
                                            for i in 0..<mask.count { mask[i] = min(mask[i], xm[i]) }
                                        }
                                        if options.xsegOcclusion, let sm = masker.createSelfieMulticlassMask(origPlanarRGB: orig512, size: 512) {
                                            for i in 0..<mask.count { mask[i] = min(mask[i], sm[i]) }
                                        }
                                        if options.contourMask, let cm = FaceFusionMasker.createLandmarkContourMask(contourPoints: m.face.contourPoints, toFace: to512, size: 512, blur: options.maskBlur) {
                                            for i in 0..<mask.count { mask[i] = min(mask[i], cm[i]) }
                                        }
                                        var cachedMouth512: [Float]? = nil
                                        if options.bisenetRegion {
                                            let biRes = masker.createRegionAndMouthMasks(origPlanarRGB: orig512, size: 512, preserveInnerMouth: options.preserveInnerMouth)
                                            if let rm = biRes.region {
                                                for i in 0..<mask.count { mask[i] = min(mask[i], rm[i]) }
                                            }
                                            cachedMouth512 = biRes.innerMouth
                                        }
                                        let hairDecay512 = Self.hairMotionDecay(yaw: m.face.yawDeg, pitch: m.face.pitchDeg, prev: prev3DPoseCache[m.targetIndex])
                                        Self.applyTemporalHair512(enabled: options.xsegOcclusion, masker: masker, orig: orig512, size: 512, targetIndex: m.targetIndex, cache: &prevHairPriorCache, occMask: &mask, motionDecay: hairDecay512)
                                        if let expRestorer = expressionRestorer {
                                            face = expRestorer.restore(origPlanarRGB: orig512,
                                                                       swappedPlanarRGB: face,
                                                                       size: 512,
                                                                       factor: options.expressionFactor,
                                                                       upperFace: options.expressionUpperFace,
                                                                       lowerFace: options.expressionLowerFace,
                                                                       editor: options.faceEditor)
                                        }
                                        let curSec512 = CMTimeGetSeconds(outPTS)
                                        let activeMarker512 = options.sceneMarkers.last(where: { $0.timeSeconds <= curSec512 })
                                        let effBright512 = activeMarker512?.brightness ?? options.faceBrightness
                                        let effWarmth512 = activeMarker512?.warmth ?? options.faceWarmth
                                        let effEyes512 = activeMarker512?.restoreEyesBlend ?? options.restoreEyesBlend
                                        let effBlend512 = (activeMarker512?.blendStrength ?? options.blendStrength) * m.coastFade

                                        metalProcessor.process(
                                            orig: orig512, gen: &face, mask: mask, size: 512,
                                            colorMatch: options.colorMatch,
                                            sharpenAmount: options.sharpenStrength,
                                            skinSmooth: options.skinSmoothing,
                                            brightness: effBright512,
                                            warmth: effWarmth512,
                                            grainAmount: options.textureTransfer,
                                            targetIndex: m.targetIndex
                                        )
                                        // [v20.6] Full Dual-Model (face_mesh_478 + Vision 76-pt) on 512 HD path
                                        let lm512 = landmarker68?.detect(planarRGB: orig512, size: 512)
                                        let mEyeL512 = lm512?.leftEye ?? []
                                        let mEyeR512 = lm512?.rightEye ?? []
                                        let mIrisL512 = lm512?.leftIris ?? []
                                        let mIrisR512 = lm512?.rightIris ?? []
                                        let vEyeL512 = m.face.leftEyePoints.map { to512.apply($0) }
                                        let vEyeR512 = m.face.rightEyePoints.map { to512.apply($0) }
                                        if options.restoreEyes && effEyes512 > 0.01 {
                                            ImageOps.restoreNaturalEyes(orig: orig512, gen: &face,
                                                                        leftEyePoints: !mEyeL512.isEmpty ? mEyeL512 : m.face.leftEyePoints,
                                                                        rightEyePoints: !mEyeR512.isEmpty ? mEyeR512 : m.face.rightEyePoints,
                                                                        toFace: !mEyeL512.isEmpty ? .identity : to512, size: 512,
                                                                        blend: effEyes512,
                                                                        leftIris: mIrisL512, rightIris: mIrisR512)
                                        }
                                        if options.mklColorTransfer && options.colorMatch {
                                            CinemaVFXEngine.applyMKLColorTransfer(orig: orig512, gen: &face, mask: mask, size: 512, blend: 0.55)
                                        }
                                        if options.physicsRelighting {
                                            CinemaVFXEngine.applyPhysicsRelighting(orig: orig512, gen: &face, mask: mask, size: 512, strength: 0.42)
                                        }
                                        if options.gazeAlignment {
                                            CinemaVFXEngine.applyGazeAlignment(orig: orig512, gen: &face, size: 512, strength: 0.45,
                                                                               eyeOpenRatio: m.face.expression.eyeOpenRatio,
                                                                               leftIris: mIrisL512, rightIris: mIrisR512,
                                                                               meshLeftEye: mEyeL512, meshRightEye: mEyeR512,
                                                                               visionLeftEye: vEyeL512, visionRightEye: vEyeR512)
                                        }
                                        CinemaVFXEngine.applyEyelidClosureSync(orig: orig512, gen: &face, mask: mask, size: 512,
                                                                               meshLeftEye: mEyeL512, meshRightEye: mEyeR512,
                                                                               visionLeftEye: vEyeL512, visionRightEye: vEyeR512, targetIndex: m.targetIndex)
                                        CinemaVFXEngine.applyEyelashPreservation(orig: orig512, gen: &face, mask: mask, size: 512,
                                                                                 meshLeftEye: mEyeL512, meshRightEye: mEyeR512,
                                                                                 visionLeftEye: vEyeL512, visionRightEye: vEyeR512)
                                        // [v21.0] 3D Hybrid Mesh Normal + Spherical Harmonics Relighting & Volume Sculpting
                                        let srcGeo512 = srcInfo.fusedGeo3D
                                        var effYaw512 = m.face.yawDeg
                                        var effPitch512 = m.face.pitchDeg
                                        CinemaVFXEngine.cleanOuterMaskBorder(&mask, size: 512)
                                        if let lm512 = lm512 {
                                            if let pose3D = CinemaVFXEngine.estimate3DPoseDegrees(meshPoints: lm512.points, zDepths: lm512.zDepths, size: 512, meshScale: 1.0) {
                                                effYaw512 = effYaw512 * 0.45 + pose3D.yawDeg * 0.55
                                                effPitch512 = effPitch512 * 0.45 + pose3D.pitchDeg * 0.55
                                                prev3DPoseCache[m.targetIndex] = (pose3D.yawDeg, pose3D.pitchDeg)
                                            }
                                            CinemaVFXEngine.apply3DSphericalHarmonicsRelight(
                                                orig: orig512, gen: &face, mask: mask,
                                                meshPoints: lm512.points, zDepths: lm512.zDepths,
                                                size: 512, meshScale: 1.0, strength: 0.55
                                            )
                                        }
                                        CinemaVFXEngine.applyPerPartAndMakeup(orig: orig512, gen: &face, size: 512,
                                                                              lipSaturationBoost: options.lipSaturationBoost,
                                                                              makeupTransfer: options.makeupTransfer)
                                        CinemaVFXEngine.apply3DMicroFeatureLock(
                                            orig: orig512, gen: &face, mask: mask, size: 512,
                                            yawDeg: effYaw512,
                                            eyeOpenRatio: m.face.expression.eyeOpenRatio,
                                            mouthOpenRatio: mouthOpenRatio5
                                        )
                                        if options.glassesReflection {
                                            CinemaVFXEngine.preserveGlassesReflection(orig: orig512, gen: &face, size: 512)
                                        }
                                        if options.preserveInnerMouth {
                                            let mouthMask = cachedMouth512
                                            let lipPoly512: [CGPoint] = (lm512 != nil && !lm512!.innerLips.isEmpty)
                                                ? lm512!.innerLips
                                                : m.face.innerMouthPoints.map { to512.apply($0) }
                                            ImageOps.restoreNaturalMouthInterior(orig: orig512, gen: &face, innerMouthMask: mouthMask, size: 512, innerLipPolygon: lipPoly512)
                                        }
                                        CinemaVFXEngine.applyPoseAwareJawContour(mask: &mask, size: 512, yawDeg: effYaw512, pitchDeg: effPitch512)
                                        if !frontHeads.isEmpty {
                                            CinemaVFXEngine.applyMutualFaceExclusion(mask: &mask, toFace: to512, frontHeadBoxes: frontHeads, size: 512)
                                        }
                                        if options.glassesReflection || options.differencingMask {
                                            CinemaVFXEngine.applyThinEyewearEdgeLock(orig: orig512, gen: face, mask: &mask, size: 512)
                                        }
                                        if options.temporalSmooth, let prevM = prevMaskCache[m.targetIndex], prevM.count == mask.count {
                                            // v12.3 Velocity-Adaptive Hysteresis Mask Filter: stops glasses/hair/accessory edges from boiling/vibrating!
                                            let curVis = mask.reduce(Float(0), +) / Float(max(1, mask.count))
                                            let prevVis = prevM.reduce(Float(0), +) / Float(max(1, prevM.count))
                                            let relSpeed = Float(hypot(m.vx, m.vy) / max(32.0, max(m.face.box.width, m.face.box.height)))
                                            // v19.6 Anti-Hairline-Shimmer: smooth calm mask fluctuations (0.58..0.84) while keeping instant 0.96 cut-through on moving hands!
                                            let baseAlpha: Float = min(0.84, max(0.58, 0.58 + relSpeed * 7.5))
                                            let prevOrig512 = prevOrigCache[m.targetIndex]
                                            let hasMotionRef512 = (prevOrig512 != nil && prevOrig512!.count == orig512.count)
                                            let mPlane512 = 512 * 512
                                            var frameDelta512: Float = 0
                                            if hasMotionRef512, let po = prevOrig512 {
                                                var ds: Float = 0, dc: Float = 0
                                                for i in stride(from: 0, to: mPlane512, by: 64) {
                                                    let d1: Float = abs(orig512[i] - po[i])
                                                    let d2: Float = abs(orig512[mPlane512 + i] - po[mPlane512 + i])
                                                    let d3: Float = abs(orig512[2 * mPlane512 + i] - po[2 * mPlane512 + i])
                                                    ds += (d1 + d2 + d3) * 0.3333; dc += 1
                                                }
                                                frameDelta512 = dc > 0 ? ds / dc : 0
                                            }
                                            if curVis < prevVis * 0.72 && frameDelta512 > 0.045 {
                                                // v15.2: Real moving hand/object covering face -> instant cut-through (never smear old mask onto hands!)
                                                for i in 0..<mask.count { mask[i] = 0.92 * mask[i] + 0.08 * prevM[i] }
                                            } else if prevVis > 0.18 && curVis < prevVis * 0.55 && frameDelta512 <= 0.03 {
                                                // Static blink/lighting hiccup -> smooth gently to prevent flicker
                                                for i in 0..<mask.count { mask[i] = 0.25 * mask[i] + 0.75 * prevM[i] }
                                            } else {
                                                for i in 0..<mask.count {
                                                    let cur = mask[i]
                                                    let prv = prevM[i]
                                                    let diff = abs(cur - prv)
                                                    var isMovingObstacle = false
                                                    if hasMotionRef512, let po = prevOrig512, diff > 0.12 {
                                                        let dr512: Float = abs(orig512[i] - po[i])
                                                        let dg512: Float = abs(orig512[mPlane512 + i] - po[mPlane512 + i])
                                                        let db512: Float = abs(orig512[2 * mPlane512 + i] - po[2 * mPlane512 + i])
                                                        let pixDelta: Float = (dr512 + dg512 + db512) * 0.3333
                                                        if pixDelta > 0.11 { isMovingObstacle = true }
                                                    }
                                                    let a: Float = isMovingObstacle ? 0.96 : baseAlpha
                                                    mask[i] = a * cur + (1.0 - a) * prv
                                                }
                                            }
                                        }
                                        prevMaskCache[m.targetIndex] = mask
                                        if options.defocusMatch {
                                            CinemaVFXEngine.applyDefocusMatch(orig: orig512, gen: &face, mask: mask, size: 512)
                                        }
                                        if options.temporalSmooth && options.colorMatch {
                                            lightingStabilizer.stabilize(targetIndex: m.targetIndex, orig: orig512, gen: &face, mask: mask, size: 512)
                                        }
                                        if options.motionBlurMatch {
                                            let scaleF = Float(to512.scale)
                                            CinemaVFXEngine.applyMotionBlurMatch(gen: &face, size: 512, vx: Float(m.vx) * scaleF, vy: Float(m.vy) * scaleF, strength: 0.65)
                                        }
                                        if options.spectralReGrain {
                                            CinemaVFXEngine.applySpectralReGrain(orig: orig512, gen: &face, mask: mask, size: 512, frameSeed: frameIndex, strength: 0.55)
                                        }
                                        if options.temporalSmooth, let prev = prevFaceCache[m.targetIndex], prev.count == face.count {
                                            ImageOps.perPartTemporalStabilize(current: &face, previous: prev, size: 512)
                                        }
                                        prevFaceCache[m.targetIndex] = face
                                        prevOrigCache[m.targetIndex] = orig512
                                        if options.colorMatch {
                                            CinemaVFXEngine.applyLocalContrastNorm(orig: orig512, gen: &face, mask: mask, size: 512, strength: 0.32)
                                        }
                                        CinemaVFXEngine.applyOpticalChromaAndAberrationMatch(
                                            orig: orig512, gen: &face, mask: mask, size: 512,
                                            frameNormX: Float(m.face.center.x / CGFloat(max(1, outW))),
                                            frameNormY: Float(m.face.center.y / CGFloat(max(1, outH)))
                                        )
                                        CinemaVFXEngine.applyFinalSkinPoreAndCrispFinish(
                                            orig: orig512, gen: &face, mask: mask, size: 512,
                                            poreStrength: max(0.18, options.textureTransfer * 0.75),
                                            crispAmount: 0.22
                                        )
                                        // v15.1: Core Face Solidity Lock starts below bangs tips (0.38..0.80) & never overwrites hair/bangs (cur > 0.56)!
                                        let invS512 = 1.0 / Float(512)
                                        for y in Int(512 * 0.38)..<Int(512 * 0.80) {
                                            let dy = (Float(y) * invS512 - 0.59) / 0.21
                                            let row = y * 512
                                            for x in Int(512 * 0.26)..<Int(512 * 0.74) {
                                                let dx = (Float(x) * invS512 - 0.50) / 0.24
                                                let r2 = dx * dx + dy * dy
                                                if r2 >= 1.0 { continue }
                                                let idx = row + x
                                                let cur = mask[idx]
                                                if cur > 0.56 && cur < 0.98 {
                                                    let boost = pow(1.0 - r2, 0.8) * 0.65
                                                    mask[idx] = min(1.0, cur + (1.0 - cur) * boost)
                                                }
                                            }
                                        }
                                        let vis512 = mask.reduce(Float(0), +) / Float(max(1, mask.count))
                                        // v15.2: If hands/objects cover >96% of face (vis512 <= 0.04), skip pasting cleanly instead of stamping ellipse over hands!
                                        guard vis512 > 0.04 else { continue }
                                        if options.colorMatch {
                                            CinemaVFXEngine.applyBoundarySeamlessSkinBlend(orig: orig512, gen: &face, mask: &mask, size: 512)
                                        }
                                        ImageOps.pasteBack(frame: ptr, width: outW, height: outH, bpr: bpr,
                                                           faceToFrame: to512.inverse(), face: face, size: 512,
                                                           mask: mask, strength: effBlend512)
                                    }
                                } else {
                                    // Native LiveFaceCam HyperSwap 1B 256x256 + AI Occlusion Mask + Optional GPEN-BFR-256
                                    guard let to256 = FaceAlign.weightedSimilarity(from: m.smoothPoints, to: FaceAlign.template(size: 256), mouthOpenRatio: mouthOpenRatio5) else { continue }
                                    ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: outW, srcHeight: outH, srcBPR: bpr,
                                                        dstToSrc: to256.inverse(), size: 256, out: &orig256)
                                    // v15.0 Anti-Ghost Alignment Guard: if this frame is coasted/bridged (not a real detection)
                                    // and the underlying crop shifted significantly from prevOrigCache, skip pasting to prevent a detached ghost face!
                                    // [v29.3] Fixed Anti-Ghost Alignment Guard: works for BOTH 256x256 and 512x512 prevOrigCache!
                                    if !m.isReal, let prevO = prevOrigCache[m.targetIndex],
                                       (prevO.count == 256 * 256 * 3 || prevO.count == 512 * 512 * 3) {
                                        let is512Prev = (prevO.count == 512 * 512 * 3)
                                        let pPrev = is512Prev ? (512 * 512) : (256 * 256)
                                        let p256 = 256 * 256
                                        var madSum: Float = 0
                                        var madCnt: Float = 0
                                        for y in stride(from: 32, to: 224, by: 8) {
                                            let row256 = y * 256
                                            let rowPrev = is512Prev ? ((y * 2) * 512) : row256
                                            for x in stride(from: 32, to: 224, by: 8) {
                                                let i256 = row256 + x
                                                let iPrev = rowPrev + (is512Prev ? (x * 2) : x)
                                                let dr = abs(orig256[i256] - prevO[iPrev])
                                                let dg = abs(orig256[p256 + i256] - prevO[pPrev + iPrev])
                                                let db = abs(orig256[2 * p256 + i256] - prevO[2 * pPrev + iPrev])
                                                madSum += (dr + dg + db) * 0.3333
                                                madCnt += 1
                                            }
                                        }
                                        if madCnt > 0 && (madSum / madCnt) > 0.13 {
                                            continue
                                        }
                                    }
                                    // v13.3/v15.5 Velocity-Gated Pre-Swap Clean Infill: only infill when head is steady (relSpeed < 0.045)
                                    // so fast turns never smear stale previous-angle pixels into HyperSwap!
                                    var swapInput256 = orig256
                                    let headRelSpeed = hypot(m.vx, m.vy) / max(32.0, max(m.face.box.width, m.face.box.height))
                                    if headRelSpeed < 0.045 {
                                        Self.applyPreSwapCleanInfill(orig: orig256, cleanCache: cleanOrigCache[m.targetIndex], prevMask: prevMaskCache[m.targetIndex], size: 256, out: &swapInput256)
                                    }
                                    CinemaVFXEngine.preEnhanceTinyBlurryCrop(&swapInput256, size: 256, faceBoxWidth: m.face.box.width)

                                    // v16.4 Full Parallel ANE + GPU Overlap: XSeg + SelfieMulticlass + BiSeNet + 478-Mesh run CONCURRENTLY with ReSwapper 256!
                                    let aneGroup = DispatchGroup()
                                    var parXSeg: [Float]? = nil
                                    var parSelfie: [Float]? = nil
                                    var parBiRegion: [Float]? = nil
                                    var parBiMouth: [Float]? = nil
                                    var parSegFormer: [Float]? = nil
                                    var parLM68: DenseFaceLandmarker.Landmarks68? = nil
                                    let origSnap256 = orig256
                                    let runXSeg = options.xsegOcclusion
                                    let speedMode = options.speedMode
                                    let motionMag = hypot(m.vx, m.vy)
                                    let canReuseBi = false // v17.5: Always run BiSeNet every frame in parallel on ANE (eliminates odd-frame cheek/chin seam!)
                                    let runBi = options.bisenetRegion && !canReuseBi
                                    let runSegFormer = masker.hasSegFormer && (options.bisenetRegion || options.xsegOcclusion || options.keepOriginalEyebrows)
                                    // [v27.2] Native 512x512 1080p HD warp for SegFormer-B0 & BiSeNet-18 so 2-3px hair strands & brow edges are NEVER blurred by 256px upscale!
                                    let origSnap512: [Float]? = {
                                        guard (runBi || runSegFormer || speedMode != .turbo),
                                              let to512HD = FaceAlign.weightedSimilarity(from: m.smoothPoints, to: FaceAlign.template(size: 512), mouthOpenRatio: mouthOpenRatio5) else { return nil }
                                        var hd512 = [Float](repeating: 0, count: 512 * 512 * 3)
                                        ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: outW, srcHeight: outH, srcBPR: bpr,
                                                            dstToSrc: to512HD.inverse(), size: 512, out: &hd512)
                                        return hd512
                                    }()
                                    // [v20.5] Always run face_mesh_478 in parallel on ANE so BOTH 478-pt 3D mesh and Vision 76-pt drive eyelid closure!
                                    let runMesh478 = (landmarker68 != nil)
                                    // [v24.13] When 478-mesh native 1080p mouth cutout is available, do NOT let BiSeNet punch a blobby
                                    // 256px inner-mouth hole into occMask256 (which leaked orig's dark center lip line into OFF mode!).
                                    let keepMouth = options.preserveInnerMouth && !runMesh478

                                    if runXSeg {
                                        aneGroup.enter()
                                        aneQueue.async {
                                            parXSeg = masker.createOcclusionMask(origPlanarRGB: origSnap256, size: 256)
                                            aneGroup.leave()
                                        }
                                        aneGroup.enter()
                                        aneQueue.async {
                                            parSelfie = masker.createSelfieMulticlassMask(origPlanarRGB: origSnap256, size: 256)
                                            aneGroup.leave()
                                        }
                                    }
                                    if runBi {
                                        aneGroup.enter()
                                        aneQueue.async {
                                            let biInput = origSnap512 ?? origSnap256
                                            let biInSize = origSnap512 != nil ? 512 : 256
                                            let biRes = masker.createRegionAndMouthMasks(origPlanarRGB: biInput, size: biInSize, preserveInnerMouth: keepMouth)
                                            parBiRegion = biRes.region.map { $0.count == 256 * 256 ? $0 : FaceFusionMasker.resizeMask($0, fromSize: biInSize, toSize: 256) }
                                            parBiMouth = biRes.innerMouth.map { $0.count == 256 * 256 ? $0 : FaceFusionMasker.resizeMask($0, fromSize: biInSize, toSize: 256) }
                                            aneGroup.leave()
                                        }
                                    }
                                    // [v27.0/v27.2] Concurrent SegFormer-B0 Transformer Face Parser (~7.5MB FP16 ANE) fed native 512x512 HD crop!
                                    if runSegFormer {
                                        aneGroup.enter()
                                        aneQueue.async {
                                            let sfInput = origSnap512 ?? origSnap256
                                            let sfInSize = origSnap512 != nil ? 512 : 256
                                            if let sfOut = masker.runSegFormerFaceParsing(origPlanarRGB: sfInput, size: sfInSize) {
                                                parSegFormer = (sfInSize == 256) ? sfOut : FaceFusionMasker.resizeMask(sfOut, fromSize: sfInSize, toSize: 256)
                                            }
                                            aneGroup.leave()
                                        }
                                    } else if canReuseBi {
                                        parBiRegion = prevBiRegionCache[m.targetIndex]
                                        parBiMouth = prevBiMouthCache[m.targetIndex]
                                    }
                                    // [v24.7] Run face_mesh_478 first (~1.2ms while XSeg/Selfie/BiSeNet already run in parallel on aneGroup)
                                    // so BOTH Pre-Swap Lip-Crease Neutralizer AND Open-Eye Floating Fake-Lash Neutralizer use exact 3D landmarks!
                                    if runMesh478, let lmDet = landmarker68 {
                                        parLM68 = lmDet.detect(planarRGB: origSnap256, size: 256)
                                    }
                                    if !options.useVideoMouth {
                                        if let lm = parLM68, !lm.outerLips.isEmpty {
                                            ImageOps.neutralizePreSwapLipCrease(&swapInput256, size: 256, outerLipPolygon: lm.outerLips, innerLipPolygon: lm.innerLips)
                                        } else if !m.face.innerMouthPoints.isEmpty {
                                            let vIn = m.face.innerMouthPoints.map { to256.apply($0) }
                                            ImageOps.neutralizePreSwapLipCrease(&swapInput256, size: 256, outerLipPolygon: vIn, innerLipPolygon: vIn)
                                        }
                                    }
                                    // [v24.8] Do NOT erase pre-swap lashes with pale eyelid skin (v24.7's 1.6..5.8px pale-skin paint faded
                                    // the source lash body and left a pale gap below tall lash tips!). Instead, preserve 100% full lash density
                                    // into HyperSwap 1A and seal XSeg/Selfie lash-tip holes cleanly in the upper-eyelid mask lock below.

                                    // [v27.4] Scene-Locked True 512x512 Pixel Boost (HyperSwap 1C 2x2 Interleaved Sub-Pixel):
                                    // Quadruples real facial-feature detail (eyes, brows, nose, lips) with 0 MB extra model RAM!
                                    let faceMaxDimPre = max(m.face.box.width, m.face.box.height)
                                    let wantPB512: Bool = {
                                        if let locked = use512State[m.targetIndex] { return locked }
                                        let v: Bool
                                        switch speedMode {
                                        case .turbo:        v = false
                                        case .balanced:     v = (faceMaxDimPre >= 260.0)
                                        case .ultraQuality: v = (faceMaxDimPre >= 180.0)
                                        }
                                        use512State[m.targetIndex] = v
                                        return v
                                    }()
                                    var usedPixelBoost512 = false
                                    var pbFace512: [Float]? = nil
                                    let swapRes256: ([Float], [Float]?)? = {
                                        // [v28.0] Clean 1-Pass HyperSwap 1A Pure FP16 (removed 2x2 PixelBoost which caused checkerboard eye blur & 4x lag!)
                                        _ = wantPB512
                                        if let ok = try? hSwap.swap(targetPlanarRGB: swapInput256) { return ok }
                                        guard let prev = prevFaceCache[m.targetIndex] else { return nil }
                                        if prev.count == 256 * 256 * 3 { return (prev, nil) }
                                        if prev.count == 512 * 512 * 3 {
                                            var down = [Float](repeating: 0, count: 256 * 256 * 3)
                                            ImageOps.upscaleBicubic(src: prev, fromSize: 512, toSize: 256, out: &down)
                                            return (down, nil)
                                        }
                                        return nil
                                    }()
                                    aneGroup.wait()

                                    if runBi {
                                        if let br = parBiRegion { prevBiRegionCache[m.targetIndex] = br }
                                        if let bm = parBiMouth { prevBiMouthCache[m.targetIndex] = bm }
                                    }

                                    if let (swapped256, aiMask256) = swapRes256 {
                                        var face = swapped256
                                        var outSize = 256
                                        // [v22.9] 2-Tier Dual-Mask Separation:
                                        // Tier 1 (outerMask256): silky-smooth cheek/jaw/chin/forehead envelope.
                                        // Tier 2 (occMask256): razor-sharp hair strands, bangs, hands, glasses & accessories.
                                        var outerMask256 = ellipse256
                                        var occMask256 = [Float](repeating: 1.0, count: 256 * 256)
                                        if let am = aiMask256 {
                                            for i in 0..<occMask256.count { occMask256[i] = min(occMask256[i], am[i]) }
                                        }
                                        if let xm = parXSeg {
                                            for i in 0..<occMask256.count { occMask256[i] = min(occMask256[i], xm[i]) }
                                        }
                                        // [v28.0] Removed parSelfie & contourMask slicing: both aggressively cut half the right eyebrow down to the right cheek
                                        // whenever hair hangs near the right temple! Clean ellipse256 + SegFormer-B0 + xseg_1 + hair_segmenter handle everything cleanly.
                                        _ = parSelfie
                                        let cachedMouth256: [Float]? = parBiMouth
                                        // [v27.1] Blink-Safe Dual-Parser Consensus Fusion (SegFormer-B0 + BiSeNet-18):
                                        // Inside the interior face (eyes/brows/nose/cheeks), if one parser momentarily glitches during a blink,
                                        // the other parser holds the face rock-solid (max), while real hair/glasses (both low) still cut cleanly!
                                        let validBi: [Float]? = {
                                            guard let rm = parBiRegion, rm.count == occMask256.count else { return nil }
                                            let rmMean = rm.reduce(Float(0), +) / Float(max(1, rm.count))
                                            return rmMean > 0.20 ? rm : nil
                                        }()
                                        let validSF: [Float]? = (parSegFormer?.count == occMask256.count) ? parSegFormer : nil
                                        if let rm = validBi, let sf = validSF {
                                            for y in 0..<256 {
                                                let inInteriorY = (y >= 54 && y <= 200)
                                                let row = y * 256
                                                for x in 0..<256 {
                                                    let i = row + x
                                                    let rV = rm[i]
                                                    let sV = sf[i]
                                                    let fused: Float
                                                    if inInteriorY && x >= 46 && x <= 210 {
                                                        // Real occluder/hair -> both drop below 0.72; blink glitch -> one stays > 0.72
                                                        fused = (min(rV, sV) < 0.25 && max(rV, sV) < 0.72) ? min(rV, sV) : max(rV, sV)
                                                    } else {
                                                        fused = min(rV, sV)
                                                    }
                                                    occMask256[i] = min(occMask256[i], fused)
                                                }
                                            }
                                        } else if let rm = validBi {
                                            for i in 0..<occMask256.count { occMask256[i] = min(occMask256[i], rm[i]) }
                                        } else if let sf = validSF {
                                            for i in 0..<occMask256.count { occMask256[i] = min(occMask256[i], sf[i]) }
                                        }
                                        var mask = [Float](repeating: 0.0, count: 256 * 256)
                                        for i in 0..<mask.count { mask[i] = min(outerMask256[i], occMask256[i]) }
                                        Self.updateCleanOrigCache(cache: &cleanOrigCache, targetIndex: m.targetIndex, orig: orig256, mask: mask, size: 256)
                                        // v17.5: Keep parLM68 for eye landmarks ONLY — never slice cheek/jaw with rigid 478-mesh polygon (eliminates 00:03.39 diagonal cheek cut!)
                                        let lm68 = parLM68

                                        let preVis = mask.reduce(Float(0), +) / Float(max(1, mask.count))
                                        let faceMaxDim = max(m.face.box.width, m.face.box.height)
                                        // v19.5 Scene-Locked 512 State: NEVER flip 256 <-> 512 mid-scene during head turns
                                        // (eliminates the sudden 5.5x sharpness/eyebrow pop at 0:02.83-0:03.10!). Resets cleanly on scene cuts.
                                        let next512: Bool
                                        if let locked = use512State[m.targetIndex] {
                                            next512 = locked
                                        } else {
                                            switch speedMode {
                                            case .turbo:        next512 = false
                                            case .balanced:     next512 = (faceMaxDim >= 260.0)
                                            case .ultraQuality: next512 = (faceMaxDim >= 180.0)
                                            }
                                            use512State[m.targetIndex] = next512
                                        }
                                        let allow512Enhancer = (speedMode != .turbo) && ((enhancer?.inputSize ?? 256) <= 256 || next512)
                                        let visScale = min(1.0, max(0.0, (preVis - 0.12) / 0.12))
                                        let rawGpenW: Float = allow512Enhancer ? (options.enhancerBlend * visScale) : 0.0
                                        // [v27.4] When native 512x512 Pixel Boost already rendered crisp facial features,
                                        // keep GPEN-512 blend gentle (<= 0.32) so pores sharpen WITHOUT altering source facial identity!
                                        let effectiveGpenWeight: Float = usedPixelBoost512 ? min(rawGpenW, 0.32) : rawGpenW
                                        var activeOrig = orig256
                                        var activeMask = mask
                                        var activeOuterMask = outerMask256
                                        var activeOccMask = occMask256
                                        var activeToFace = to256
                                        if usedPixelBoost512, let f512 = pbFace512, let hd512 = origSnap512 {
                                            face = f512
                                            outSize = 512
                                            activeOrig = hd512
                                            activeToFace = FaceAlign.weightedSimilarity(from: m.smoothPoints, to: FaceAlign.template(size: 512), mouthOpenRatio: mouthOpenRatio5) ?? to256
                                            activeMask = FaceFusionMasker.resizeMask(mask, fromSize: 256, toSize: 512)
                                            activeOuterMask = FaceFusionMasker.resizeMask(outerMask256, fromSize: 256, toSize: 512)
                                            activeOccMask = FaceFusionMasker.resizeMask(occMask256, fromSize: 256, toSize: 512)
                                        }
                                        // [v22.4] Bypass LivePortrait on tight ArcFace 256 crops during normal video swap.
                                        // Keep LivePortrait active ONLY when user explicitly uses manual Face Editor sliders.
                                        if !usedPixelBoost512, speedMode != .turbo, let expRestorer = expressionRestorer, options.faceEditor.isActive {
                                            face = expRestorer.restore(origPlanarRGB: orig256,
                                                                       swappedPlanarRGB: face,
                                                                       size: 256,
                                                                       factor: options.expressionFactor,
                                                                       upperFace: options.expressionUpperFace,
                                                                       lowerFace: options.expressionLowerFace,
                                                                       editor: options.faceEditor)
                                        }
                                        if let cf = codeFormer, effectiveGpenWeight > 0.05,
                                           let res = try? cf.restore(face: face, srcSize: outSize, fidelity: options.codeFormerFidelity, blend: effectiveGpenWeight) {
                                            face = res.pixels
                                            if res.size == 512 && outSize != 512 {
                                                outSize = 512
                                                activeToFace = FaceAlign.weightedSimilarity(from: m.smoothPoints, to: FaceAlign.template(size: 512), mouthOpenRatio: mouthOpenRatio5) ?? to256
                                                activeOrig = [Float](repeating: 0, count: 512 * 512 * 3)
                                                ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: outW, srcHeight: outH, srcBPR: bpr,
                                                                    dstToSrc: activeToFace.inverse(), size: 512, out: &activeOrig)
                                                activeMask = FaceFusionMasker.resizeMask(mask, fromSize: 256, toSize: 512)
                                                activeOuterMask = FaceFusionMasker.resizeMask(outerMask256, fromSize: 256, toSize: 512)
                                                activeOccMask = FaceFusionMasker.resizeMask(occMask256, fromSize: 256, toSize: 512)
                                            }
                                        } else if let enh = enhancer, effectiveGpenWeight > 0.05,
                                           let res = try? enh.enhance(face: face, srcSize: outSize, weight: effectiveGpenWeight),
                                           (res.size == 256 || res.size == 512) {
                                            let prevOutSize = outSize
                                            face = res.pixels
                                            outSize = res.size
                                            if outSize == 512 && prevOutSize != 512 {
                                                // [v24.10] Native 512x512 HD warp directly from full-res frame `ptr` (2x sharper teeth, lips, hair & skin!)
                                                activeToFace = FaceAlign.weightedSimilarity(from: m.smoothPoints, to: FaceAlign.template(size: 512), mouthOpenRatio: mouthOpenRatio5) ?? to256
                                                activeOrig = [Float](repeating: 0, count: 512 * 512 * 3)
                                                ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: outW, srcHeight: outH, srcBPR: bpr,
                                                                    dstToSrc: activeToFace.inverse(), size: 512, out: &activeOrig)
                                                activeMask = FaceFusionMasker.resizeMask(mask, fromSize: 256, toSize: 512)
                                                activeOuterMask = FaceFusionMasker.resizeMask(outerMask256, fromSize: 256, toSize: 512)
                                                activeOccMask = FaceFusionMasker.resizeMask(occMask256, fromSize: 256, toSize: 512)
                                            }
                                        }
                                        Self.promoteToNative512IfNeeded(next512: next512, outSize: &outSize, face: &face, activeOrig: &activeOrig, activeMask: &activeMask, activeOuterMask: &activeOuterMask, activeOccMask: &activeOccMask, activeToFace: &activeToFace, smoothPoints: m.smoothPoints, mouthOpenRatio: mouthOpenRatio5, ptr: UnsafePointer(ptr), outW: outW, outH: outH, bpr: bpr)
                                        let hairDecayH = Self.hairMotionDecay(yaw: m.face.yawDeg, pitch: m.face.pitchDeg, prev: prev3DPoseCache[m.targetIndex])
                                        Self.applyTemporalHair512Dual(enabled: options.xsegOcclusion, masker: masker, orig: activeOrig, size: outSize, targetIndex: m.targetIndex, cache: &prevHairPriorCache, occCache: &prevOccMaskCache, occMask: &activeOccMask, activeMask: &activeMask, motionDecay: hairDecayH)
                                        // [18] Resolve active SceneMarker overrides for current timestamp (if any)
                                        let curSec = CMTimeGetSeconds(outPTS)
                                        let activeMarker = options.sceneMarkers.last(where: { $0.timeSeconds <= curSec })
                                        let effBright = activeMarker?.brightness ?? options.faceBrightness
                                        let effWarmth = activeMarker?.warmth ?? options.faceWarmth
                                        let effEyesBlend = activeMarker?.restoreEyesBlend ?? options.restoreEyesBlend
                                        var effBlendStr = (activeMarker?.blendStrength ?? options.blendStrength) * m.coastFade

                                        // [14] Closed-Loop Identity Anchor check on keyframes / extreme angles
                                        if options.identityAnchor && (frameIndex % 15 == 0 || abs(m.face.yawDeg) > 35.0),
                                           let idScore = IdentityAnchorVerifier.scoreIdentity(swappedPlanarRGB: face, size: outSize, referenceEmb: activeEmb, recognizer: recognizer),
                                           idScore < 0.25 {
                                            effBlendStr = min(1.0, effBlendStr + 0.04)
                                        }

                                        metalProcessor.process(
                                            orig: activeOrig, gen: &face, mask: activeMask, size: outSize,
                                            colorMatch: options.colorMatch,
                                            sharpenAmount: options.sharpenStrength,
                                            skinSmooth: options.skinSmoothing,
                                            brightness: effBright,
                                            warmth: effWarmth,
                                            grainAmount: options.textureTransfer,
                                            targetIndex: m.targetIndex
                                        )
                                        let meshScale = CGFloat(outSize) / 256.0
                                        let mIrisL = lm68?.leftIris.map { CGPoint(x: $0.x * meshScale, y: $0.y * meshScale) } ?? []
                                        let mIrisR = lm68?.rightIris.map { CGPoint(x: $0.x * meshScale, y: $0.y * meshScale) } ?? []
                                        if options.restoreEyes && effEyesBlend > 0.01 {
                                            let eyeL = lm68 != nil ? lm68!.leftEye.map { CGPoint(x: $0.x * meshScale, y: $0.y * meshScale) } : m.face.leftEyePoints
                                            let eyeR = lm68 != nil ? lm68!.rightEye.map { CGPoint(x: $0.x * meshScale, y: $0.y * meshScale) } : m.face.rightEyePoints
                                            let eyeTransform: Similarity = (lm68 != nil) ? .identity : activeToFace
                                            ImageOps.restoreNaturalEyes(orig: activeOrig, gen: &face,
                                                                        leftEyePoints: eyeL, rightEyePoints: eyeR,
                                                                        toFace: eyeTransform, size: outSize,
                                                                        blend: effEyesBlend,
                                                                        leftIris: mIrisL, rightIris: mIrisR)
                                        }
                                        // [04] MKL 3x3 Covariance Color Transfer (handles neon / colored lights)
                                        if options.mklColorTransfer && options.colorMatch {
                                            CinemaVFXEngine.applyMKLColorTransfer(orig: activeOrig, gen: &face, mask: activeMask, size: outSize, blend: 0.35)
                                        }
                                        // [v24.0] Bypass 2.5D cast-shadow relighting on 256->512 video swap:
                                        // prevents dark hair next to blushed cheeks from pulling outer cheek skin into a muddy gray shadow!
                                        _ = options.physicsRelighting
                                        // [v20.6] Dual-Model Geometric EAR Eyelid Closure Sync (face_mesh_478 + Vision 76-pt)
                                        let mEyeL = lm68?.leftEye.map { CGPoint(x: $0.x * meshScale, y: $0.y * meshScale) } ?? []
                                        let mEyeR = lm68?.rightEye.map { CGPoint(x: $0.x * meshScale, y: $0.y * meshScale) } ?? []
                                        let vEyeL = m.face.leftEyePoints.map { activeToFace.apply($0) }
                                        let vEyeR = m.face.rightEyePoints.map { activeToFace.apply($0) }
                                        // [v21.9] Run per-eye gated Gaze Alignment BEFORE Eyelid Closure so winking/blinking eyes NEVER twitch sideways!
                                        if options.gazeAlignment {
                                            CinemaVFXEngine.applyGazeAlignment(orig: activeOrig, gen: &face, size: outSize, strength: 0.42,
                                                                               eyeOpenRatio: m.face.expression.eyeOpenRatio,
                                                                               leftIris: mIrisL, rightIris: mIrisR,
                                                                               meshLeftEye: mEyeL, meshRightEye: mEyeR,
                                                                               visionLeftEye: vEyeL, visionRightEye: vEyeR)
                                        }

                                        // [v21.0] 3D Hybrid Mesh Normal + Spherical Harmonics Relighting & Volume Sculpting
                                        let srcGeo256 = srcInfo.fusedGeo3D
                                        var effYaw256 = m.face.yawDeg
                                        var effPitch256 = m.face.pitchDeg
                                        let prevYawForOcc = prev3DPoseCache[m.targetIndex]?.yaw ?? effYaw256
                                        CinemaVFXEngine.cleanOuterMaskBorder(&activeOuterMask, size: outSize)
                                        CinemaVFXEngine.cleanOuterMaskBorder(&activeMask, size: outSize)
                                        if let lm = lm68 {
                                            if let pose3D = CinemaVFXEngine.estimate3DPoseDegrees(meshPoints: lm.points, zDepths: lm.zDepths, size: outSize, meshScale: meshScale) {
                                                effYaw256 = effYaw256 * 0.45 + pose3D.yawDeg * 0.55
                                                effPitch256 = effPitch256 * 0.45 + pose3D.pitchDeg * 0.55
                                                prev3DPoseCache[m.targetIndex] = (pose3D.yawDeg, pose3D.pitchDeg)
                                            }
                                            CinemaVFXEngine.apply3DSphericalHarmonicsRelight(
                                                orig: activeOrig, gen: &face, mask: activeMask,
                                                meshPoints: lm.points, zDepths: lm.zDepths,
                                                size: outSize, meshScale: meshScale, strength: 0.24
                                            )
                                        }
                                        // [08] & [09] Per-Part Lip Grading + Layered Makeup Preservation (only when enabled)
                                        if options.makeupTransfer > 0.01 || abs(options.lipSaturationBoost) > 0.01 {
                                            CinemaVFXEngine.applyPerPartAndMakeup(orig: activeOrig, gen: &face, size: outSize,
                                                                                  lipSaturationBoost: options.lipSaturationBoost,
                                                                                  makeupTransfer: options.makeupTransfer)
                                        }
                                        // [10] 3D Micro-Feature Lock: gated by restoreEyes/gazeAlignment so target eyes/nose never bleed over source!
                                        if options.restoreEyes || options.gazeAlignment {
                                            CinemaVFXEngine.apply3DMicroFeatureLock(
                                                orig: activeOrig, gen: &face, mask: activeMask, size: outSize,
                                                yawDeg: effYaw256,
                                                eyeOpenRatio: m.face.expression.eyeOpenRatio,
                                                mouthOpenRatio: options.useVideoMouth ? mouthOpenRatio5 : 0.0
                                            )
                                        }
                                        // [07] Eyeglasses Specular Reflection Recovery
                                        if options.glassesReflection {
                                            CinemaVFXEngine.preserveGlassesReflection(orig: activeOrig, gen: &face, size: outSize)
                                        }
                                        // [v24.12] Skip pre-temporal 512px restoreNaturalMouthInterior whenever 68-pt innerLips are present
                                        // (carveNativeInnerMouthMask handles teeth & inner mouth at true native 1080p right before pasteBack
                                        //  with ZERO temporal optical-flow blur and ZERO faint orig-lip bleed!).
                                        let hasNativeMouthCutout = (lm68 != nil && !lm68!.outerLips.isEmpty && !lm68!.innerLips.isEmpty)
                                        if options.preserveInnerMouth && !options.useVideoMouth && !hasNativeMouthCutout {
                                            let mouthMask: [Float]? = cachedMouth256.map { outSize == 256 ? $0 : FaceFusionMasker.resizeMask($0, fromSize: 256, toSize: outSize) }
                                            let lipPoly: [CGPoint] = m.face.innerMouthPoints.map { activeToFace.apply($0) }
                                            ImageOps.restoreNaturalMouthInterior(orig: activeOrig, gen: &face, innerMouthMask: mouthMask, size: outSize, innerLipPolygon: lipPoly, sourceLipMode: true)
                                        }
                                        // [v24.16] Source-lip polish & black-line eraser moved AFTER opticalFlowStabilize & pureSourceMicroDetail
                                        // so temporal flow & sharpening NEVER re-smear or re-sharpen the original video's lip line!
                                        // [v22.9] Route occluder/accessory masks to Tier-2 (activeOccMask) & jaw/cheek envelope to Tier-1 (activeOuterMask):
                                        if options.differencingMask {
                                            CinemaVFXEngine.applyDifferencingMask(orig: activeOrig, gen: face, mask: &activeOccMask, size: outSize, threshold: 0.42, shieldMask: masker.lastBrowEyeMask512)
                                        }
                                        // v9.4: 3D Pose-Aware Jaw & Cheek Silhouette Adaptation (Tier 1 outer envelope)
                                        CinemaVFXEngine.applyPoseAwareJawContour(mask: &activeOuterMask, size: outSize, yawDeg: effYaw256, pitchDeg: effPitch256)
                                        // v9.5: Mutual Inter-Face Exclusion (Tier 2 foreground person's hair/ear/cheek)
                                        if !frontHeads.isEmpty {
                                            CinemaVFXEngine.applyMutualFaceExclusion(mask: &activeOccMask, toFace: activeToFace, frontHeadBoxes: frontHeads, size: outSize)
                                        }
                                        // v9.2/v9.3: Thin-Frame Eyewear Edge Lock (Tier 2 thin metal rims & nose bridge)
                                        if options.glassesReflection || options.differencingMask {
                                            CinemaVFXEngine.applyThinEyewearEdgeLock(orig: activeOrig, gen: face, mask: &activeOccMask, size: outSize)
                                        }
                                        // [v25.7] Motion-Gated Temporal Stabilization directly on Tier-2 Occluder Mask (`activeOccMask`):
                                        // Eliminates 1-frame XSeg/Selfie/BiSeNet hair-strand popping & boiling on static/slow-moving bangs
                                        // (alpha=0.36 when pixel is steady) while tracking fast-swinging hair & hands instantly (alpha=0.92 when pixDelta>0.065)!
                                        if options.temporalSmooth,
                                           let prevOcc = prevOccMaskCache[m.targetIndex],
                                           prevOcc.count == activeOccMask.count {
                                            let prevO = prevOrigCache[m.targetIndex]
                                            let hasRef = (prevO != nil && prevO!.count == activeOrig.count)
                                            let oPlane = outSize * outSize
                                            // [v25.9] Single-Stage Head-Turn + Spatial-Gradient-Normalized Motion Gate:
                                            // - Steady head (headSpeed<=0.004 & yawDelta<=0.6°): occAlpha=0.34 -> zero flicker on bangs & blonde hair!
                                            // - Turning head (headSpeed>0.012 or yawDelta>1.8°) or moving hand/hair: opens smoothly to 0.90..0.96
                                            //   -> ZERO hair blur/ghost trail when rotating face and ZERO lagging hair hole cutting into eyebrows!
                                            let headSpeed = Float(hypot(m.vx, m.vy) / max(32.0, max(m.face.box.width, m.face.box.height)))
                                            let yawDelta = Float(abs(effYaw256 - prevYawForOcc))
                                            let spT = min(max((headSpeed - 0.004) / 0.010, 0.0), 1.0)
                                            let ywT = min(max((yawDelta - 0.6) / 1.4, 0.0), 1.0)
                                            let turnW = max(spT * spT * (3.0 - 2.0 * spT), ywT * ywT * (3.0 - 2.0 * ywT))
                                            // [v26.9] Calmer head-turn mask tracking (0.30..0.72) stops forehead/brow flicker during turns
                                            let minOccAlpha: Float = 0.30 + 0.42 * turnW
                                            for y in 0..<outSize {
                                                let row = y * outSize
                                                let ym = max(0, y - 1) * outSize
                                                let yp = min(outSize - 1, y + 1) * outSize
                                                for x in 0..<outSize {
                                                    let i = row + x
                                                    let cur = activeOccMask[i]
                                                    let prv = prevOcc[i]
                                                    var normMotion: Float = 0.0
                                                    if hasRef, let po = prevO {
                                                        let pixDelta = (abs(activeOrig[i] - po[i]) +
                                                                        abs(activeOrig[oPlane + i] - po[oPlane + i]) +
                                                                        abs(activeOrig[2 * oPlane + i] - po[2 * oPlane + i])) * 0.3333
                                                        let xm = max(0, x - 1), xp = min(outSize - 1, x + 1)
                                                        let gx = abs(activeOrig[row + xp] - activeOrig[row + xm])
                                                        let gy = abs(activeOrig[yp + x] - activeOrig[ym + x])
                                                        let localGrad = max(gx, gy)
                                                        normMotion = max(0.0, pixDelta - localGrad * 0.55)
                                                    }
                                                    let mt = min(max((normMotion - 0.025) / 0.055, 0.0), 1.0)
                                                    let motionW = mt * mt * (3.0 - 2.0 * mt)
                                                    let occAlpha: Float = min(0.96, max(minOccAlpha, 0.34 + 0.62 * motionW))
                                                    activeOccMask[i] = occAlpha * cur + (1.0 - occAlpha) * prv
                                                }
                                            }
                                        }
                                        prevOccMaskCache[m.targetIndex] = activeOccMask
                                        for i in 0..<activeMask.count {
                                            activeMask[i] = min(activeOuterMask[i], activeOccMask[i])
                                        }
                                        // v9.3: Temporal Mask EMA + Anti-Collapse Guard (prevents sudden mask dropout flashing!)
                                        if options.temporalSmooth, let prevM = prevMaskCache[m.targetIndex], prevM.count == activeMask.count {
                                            // v12.3 Velocity-Adaptive Hysteresis Mask Filter: stops glasses/hair/accessory edges from boiling/vibrating!
                                            let curVis = activeMask.reduce(Float(0), +) / Float(max(1, activeMask.count))
                                            let prevVis = prevM.reduce(Float(0), +) / Float(max(1, prevM.count))
                                            let relSpeed = Float(hypot(m.vx, m.vy) / max(32.0, max(m.face.box.width, m.face.box.height)))
                                            let baseAlpha: Float = min(0.95, max(0.58, 0.58 + relSpeed * 10.0))
                                            let prevOrig = prevOrigCache[m.targetIndex]
                                            let hasMotionRef = (prevOrig != nil && prevOrig!.count == activeOrig.count)
                                            let mPlane = outSize * outSize
                                            var frameDelta256: Float = 0
                                            if hasMotionRef, let po = prevOrig {
                                                var ds: Float = 0, dc: Float = 0
                                                for i in stride(from: 0, to: mPlane, by: 32) {
                                                    let d1: Float = abs(activeOrig[i] - po[i])
                                                    let d2: Float = abs(activeOrig[mPlane + i] - po[mPlane + i])
                                                    let d3: Float = abs(activeOrig[2 * mPlane + i] - po[2 * mPlane + i])
                                                    ds += (d1 + d2 + d3) * 0.3333; dc += 1
                                                }
                                                frameDelta256 = dc > 0 ? ds / dc : 0
                                            }
                                            if curVis < prevVis * 0.72 && frameDelta256 > 0.045 {
                                                // v15.2: Real moving hand/object covering face -> instant cut-through (zero face bleed onto hands!)
                                                for i in 0..<activeMask.count {
                                                    activeMask[i] = 0.92 * activeMask[i] + 0.08 * prevM[i]
                                                }
                                            } else if prevVis > 0.18 && curVis < prevVis * 0.55 && frameDelta256 <= 0.03 {
                                                // Static blink/lighting hiccup -> smooth gently to eliminate flicker
                                                for i in 0..<activeMask.count {
                                                    activeMask[i] = 0.25 * activeMask[i] + 0.75 * prevM[i]
                                                }
                                            } else {
                                                let invOutS = 1.0 / Float(outSize)
                                                for y in 0..<outSize {
                                                    let ynE = Float(y) * invOutS
                                                    let inBlinkBandY = (ynE >= 0.24 && ynE <= 0.50)
                                                    let row = y * outSize
                                                    for x in 0..<outSize {
                                                        let i = row + x
                                                        let cur = activeMask[i]
                                                        let prv = prevM[i]
                                                        let diff = abs(cur - prv)
                                                        var isMovingObstacle = false
                                                        if hasMotionRef, let po = prevOrig, diff > 0.12 {
                                                            let xnE = Float(x) * invOutS
                                                            let inBlinkBox = inBlinkBandY && (xnE >= 0.20 && xnE <= 0.80)
                                                            // [v27.1] Eyelid blink changes pixel RGB inside the eye box — NEVER treat as moving obstacle unless solid hand/hair (cur < 0.20)!
                                                            if !inBlinkBox || cur < 0.20 {
                                                                let dr256: Float = abs(activeOrig[i] - po[i])
                                                                let dg256: Float = abs(activeOrig[mPlane + i] - po[mPlane + i])
                                                                let db256: Float = abs(activeOrig[2 * mPlane + i] - po[2 * mPlane + i])
                                                                let pixDelta: Float = (dr256 + dg256 + db256) * 0.3333
                                                                if pixDelta > 0.11 { isMovingObstacle = true }
                                                            }
                                                        }
                                                        let dRamp = min(max((diff - 0.06) / 0.28, 0.0), 1.0)
                                                        let dSmooth = dRamp * dRamp * (3.0 - 2.0 * dRamp)
                                                        let a: Float = isMovingObstacle ? 0.92 : (baseAlpha + (0.86 - baseAlpha) * dSmooth)
                                                        activeMask[i] = a * cur + (1.0 - a) * prv
                                                    }
                                                }
                                            }
                                        }
                                        prevMaskCache[m.targetIndex] = activeMask
                                        // [v23.0] True Radial 2-Tier Dual-Mask Feathering:
                                        // - Interior face (rad <= 0.68): razor-sharp Guided Edge Refine (eps=0.006) + 1px AA for bangs, hair strands, hands & glasses.
                                        // - Outer jaw/cheek/chin/temple silhouette (rad >= 0.84): silky-wide 2-pass feather (7px+4px at 512px) on BOTH outerMask & occMask
                                        //   so BiSeNet/XSeg NEVER create a hard 1px black cut along the jawline or cheek!
                                        // [v23.5] Silky Curved-Arc Cheek/Chin Feather + Eyebrow-Tail Razor-Sharp Hair Separation:
                                        // - Outer facial arc (cheeks & chin): smooth 9px+5px curved Gaussian roll-off for zero gray rim!
                                        // - Eyebrow band (yn 0.21..0.37): strictly exempt from 8px occSoft blur so hair near eyebrow tails
                                        //   stays 1px crisp and NEVER smears or erases the outer eyebrow tail at any head angle!
                                        // [v24.3] Silky Seamless Cheek-to-Chin Feather (9px+5px outer, 4px+2px occSoft):
                                        // Smoothly melts cheek-to-chin skin link with zero faint transition line!
                                        // [v24.9] Wide Silky Cheek-Jaw-Chin Feather (15px+9px outer, 7px+4px occSoft at 512px):
                                        // Melts both sides of the chin & jawline seamlessly with zero visible skin-tone transition line!
                                        let fOut1 = outSize >= 512 ? 19 : 10
                                        let fOut2 = outSize >= 512 ? 11 : 6
                                        // [v26.8] Tight occSoft radii (4+2 at 512px) prevent wide blurry halo along hair edges
                                        let fOcc1 = outSize >= 512 ? 4 : 2
                                        let fOcc2 = outSize >= 512 ? 2 : 1
                                        let outerSilky = FaceFusionMasker.boxBlurMask(
                                            FaceFusionMasker.boxBlurMask(activeOuterMask, size: outSize, radius: fOut1),
                                            size: outSize, radius: fOut2
                                        )

                                        var occSharp = activeOccMask
                                        if speedMode != .turbo {
                                            FaceFusionMasker.applyGuidedEdgeRefine(mask: &occSharp, orig: activeOrig, size: outSize, radius: outSize >= 512 ? 3 : 2, eps: 0.004)
                                        }
                                        // [v23.8] Eyebrow Hair-Strand Precision Recovery:
                                        // BiSeNet/XSeg create wide 12-16px blobby holes around thin 3px hair strands crossing the eyebrow tail,
                                        // erasing bright skin & brow hairs adjacent to the strand and causing flicker. Recover occSharp smoothly
                                        // on genuinely bright skin pixels (oLum > 0.38) in the eyebrow band while keeping real dark hair strands 100% intact!
                                        let occPlane = outSize * outSize
                                        let ebY0 = Int(Float(outSize) * 0.21), ebY1 = min(outSize, Int(Float(outSize) * 0.37))
                                        let ebX0 = Int(Float(outSize) * 0.16), ebX1 = min(outSize, Int(Float(outSize) * 0.84))
                                        for y in ebY0..<ebY1 {
                                            let row = y * outSize
                                            for x in ebX0..<ebX1 {
                                                let i = row + x
                                                if occSharp[i] < 0.88 && occSharp[i] > 0.06 {
                                                    let oR = activeOrig[i], oG = activeOrig[occPlane + i], oB = activeOrig[2 * occPlane + i]
                                                    let oLum = 0.299 * oR + 0.587 * oG + 0.114 * oB
                                                    // [v25.7] Warm-Hair-Safe Skin Gate (protects light-brown/golden bangs crossing the eyebrow tail!):
                                                    // Real pale eyebrow skin has high luminance (>0.58) AND low yellow/orange saturation ((R-B)/R < 0.28),
                                                    // whereas warm brown/blonde hair highlights have high saturation (>0.32) or low occSharp (<0.30).
                                                    let hairSat = (oR - oB) / max(oR, 0.01)
                                                    if occSharp[i] > 0.32 && oLum > 0.58 && oR > 0.60 && oG > 0.48 && oB > 0.44 && hairSat < 0.28 {
                                                        let st = min(max((oLum - 0.58) / 0.14, 0.0), 1.0)
                                                        let rec = st * st * (3.0 - 2.0 * st) * 0.65
                                                        occSharp[i] = min(1.0, occSharp[i] + (1.0 - occSharp[i]) * rec)
                                                    }
                                                }
                                            }
                                        }
                                        // [v24.0] Crisp Cheek-Side Wispy Hair Guard:
                                        // Prevents thin dark side-locks over blushed cheeks from hovering at 0.3..0.6 alpha (muddy gray smudge).
                                        let chY0 = Int(Float(outSize) * 0.36), chY1 = min(outSize, Int(Float(outSize) * 0.86))
                                        for y in chY0..<chY1 {
                                            let row = y * outSize
                                            for x in 0..<outSize {
                                                let xnC = Float(x) / Float(outSize)
                                                if xnC > 0.26 && xnC < 0.74 { continue }
                                                let i = row + x
                                                let v = occSharp[i]
                                                if v > 0.08 && v < 0.72 {
                                                    let oR = activeOrig[i], oG = activeOrig[occPlane + i], oB = activeOrig[2 * occPlane + i]
                                                    let oLum = 0.299 * oR + 0.587 * oG + 0.114 * oB
                                                    if oLum < 0.28 {
                                                        // Genuine dark hair strand -> tighten smoothly toward 0.0 (no semi-transparent gray haze!)
                                                        let ht = min(max((v - 0.15) / 0.55, 0.0), 1.0)
                                                        occSharp[i] = v * (ht * ht)
                                                    }
                                                }
                                            }
                                        }
                                        let occAA = FaceFusionMasker.boxBlurMask(occSharp, size: outSize, radius: 1)
                                        let occSoft = FaceFusionMasker.boxBlurMask(
                                            FaceFusionMasker.boxBlurMask(occSharp, size: outSize, radius: fOcc1),
                                            size: outSize, radius: fOcc2
                                        )
                                        // [v24.11] Ultra-wide lower-cheek/chin clean-skin feather (13px+7px at 512px) so BiSeNet/Selfie
                                        // NEVER leave a diagonal cut across clean lower cheek & chin skin while dark hair stays 1px crisp!
                                        let fLow1 = outSize >= 512 ? 13 : 7
                                        let fLow2 = outSize >= 512 ? 7 : 4
                                        let occLowerSoft = FaceFusionMasker.boxBlurMask(
                                            FaceFusionMasker.boxBlurMask(occSharp, size: outSize, radius: fLow1),
                                            size: outSize, radius: fLow2
                                        )

                                        // [v23.8] Yaw-Adaptive Curved-Arc Center & Width:
                                        // Shifts radial feather center smoothly with head yaw so sideways turns NEVER leave a hard dark/gray rim on the far cheek!
                                        let yawRadShift = min(max(Float(effYaw256) * 0.0020, -0.075), 0.075)
                                        let yawRx = max(0.28, 0.38 - min(0.08, abs(Float(effYaw256)) * 0.0024))
                                        let invDualS = 1.0 / Float(outSize)
                                        for y in 0..<outSize {
                                            let ynD = Float(y) * invDualS
                                            let dy = (ynD - 0.50) / 0.42
                                            let dy2 = dy * dy
                                            // Keep eyebrow band (yn 0.21..0.37) 100% razor-sharp on occSharp so hair never blurs away eyebrow tails!
                                            let browBandProtect: Float
                                            if ynD >= 0.21 && ynD <= 0.37 {
                                                let by = min((ynD - 0.21) / 0.035, (0.37 - ynD) / 0.035)
                                                browBandProtect = min(max(by, 0.0), 1.0)
                                            } else {
                                                browBandProtect = 0.0
                                            }
                                            let lowerFaceT = min(max((ynD - 0.46) / 0.14, 0.0), 1.0)
                                            let lowerFaceW = lowerFaceT * lowerFaceT * (3.0 - 2.0 * lowerFaceT)
                                            let row = y * outSize
                                            for x in 0..<outSize {
                                                let i = row + x
                                                let xnD = Float(x) * invDualS
                                                let dx = (xnD - (0.50 + yawRadShift)) / yawRx
                                                let rad = sqrt(dx * dx + dy2)

                                                // [v24.12] Continuous C2 skin-luminance ramp (ZERO binary oLum==0.34 jump -> eliminates noisy gray jaw/chin fringe!):
                                                // Clean cheek/chin skin transitions smoothly to occLowerSoft while dark hair (oLum < 0.24) stays 1px crisp!
                                                let oR = activeOrig[i], oG = activeOrig[occPlane + i], oB = activeOrig[2 * occPlane + i]
                                                let oLumD = 0.299 * oR + 0.587 * oG + 0.114 * oB
                                                let lT = min(max((oLumD - 0.24) / 0.18, 0.0), 1.0)
                                                let wT = min(max((oR / max(oB, 0.01) - 0.94) / 0.08, 0.0), 1.0)
                                                let skinRamp = (lT * lT * (3.0 - 2.0 * lT)) * (wT * wT * (3.0 - 2.0 * wT))
                                                // [v25.7] Never apply wide 13px+7px skin feather over warm brown/blonde hair strands (occSharp < 0.55)!
                                                let maskSkinT = min(max((occSharp[i] - 0.55) / 0.30, 0.0), 1.0)
                                                let maskSkinGate = maskSkinT * maskSkinT * (3.0 - 2.0 * maskSkinT)
                                                let skinLowerW: Float = skinRamp * lowerFaceW * maskSkinGate
                                                let radStart: Float = 0.66 - 0.20 * skinLowerW
                                                let radSpan: Float  = 0.22 + 0.04 * skinLowerW
                                                let rt = min(max((rad - radStart) / radSpan, 0.0), 1.0)
                                                let baseOuterW = rt * rt * rt * (rt * (rt * 6.0 - 15.0) + 10.0)
                                                let inBrowX = (xnD >= 0.16 && xnD <= 0.84) ? 1.0 : 0.0
                                                let outerW = baseOuterW * (1.0 - browBandProtect * Float(inBrowX))

                                                // [v24.11] Ultra-Gentle Linear+Smoothstep Roll-Off (0.04..0.96) + wider lower-cheek soft mask
                                                let osT = min(max((outerSilky[i] - 0.04) / 0.92, 0.0), 1.0)
                                                let osSmooth = osT * osT * (3.0 - 2.0 * osT)
                                                let outerInward = osT * 0.50 + osSmooth * 0.50
                                                let occBlendSrc = occSoft[i] * (1.0 - skinLowerW) + occLowerSoft[i] * skinLowerW
                                                let ocT = min(max((occBlendSrc - 0.06) / 0.88, 0.0), 1.0)
                                                let ocSmooth = ocT * ocT * (3.0 - 2.0 * ocT)
                                                let softInward = ocT * 0.48 + ocSmooth * 0.52

                                                let sharpVal = occAA[i]
                                                // [v26.8] Hair-Edge Proximity Shield:
                                                // Whenever we are on or within ~8px of a real hair edge (occSharp < 0.90 or occSoft < 0.85),
                                                // lock strictly onto 1px-AA `sharpVal` so occSoft NEVER creates a wide blurry halo band
                                                // around bangs/hair covering the forehead or cheeks!
                                                let hairShieldT = min(max((occSharp[i] - 0.22) / 0.38, 0.0), 1.0)
                                                let hairShield = hairShieldT * hairShieldT * (3.0 - 2.0 * hairShieldT)
                                                let edgeProxT = min(max((min(occSharp[i], occSoft[i]) - 0.55) / 0.35, 0.0), 1.0)
                                                let edgeProxGate = edgeProxT * edgeProxT * (3.0 - 2.0 * edgeProxT)
                                                let effOuterW = outerW * hairShield * edgeProxGate
                                                let occVal = sharpVal * (1.0 - effOuterW) + softInward * effOuterW
                                                let dualMask = min(outerInward, occVal)
                                                // Smooth temporal blend (no hard occVal < 0.30 binary switch -> zero hair/eyebrow flicker!)
                                                let occCutW = 1.0 - min(max((occVal - 0.20) / 0.35, 0.0), 1.0)
                                                let instBlend = min(activeMask[i], dualMask)
                                                let calmBlend = dualMask * 0.88 + activeMask[i] * 0.12
                                                activeMask[i] = calmBlend * (1.0 - occCutW) + instBlend * occCutW
                                            }
                                        }
                                        // [02] Lens Defocus / Depth-of-Field Sharpness Match
                                        if options.defocusMatch && speedMode != .turbo && m.face.box.width >= 100.0 {
                                            CinemaVFXEngine.applyDefocusMatch(orig: activeOrig, gen: &face, mask: activeMask, size: outSize)
                                        }
                                        // v9.4: Sliding-Window Temporal Lighting & Local-Contrast Lock
                                        // [v27.1] Run lightingStabilizer on hair-free, blink-invariant `outerSilky` so whole-face brightness NEVER flashes on blinks!
                                        if options.temporalSmooth && options.colorMatch {
                                            lightingStabilizer.stabilize(targetIndex: m.targetIndex, orig: activeOrig, gen: &face, mask: outerSilky, size: outSize)
                                        }
                                        // [01] Directional Shutter Motion Blur Matching from zero-phase central-difference velocity
                                        if options.motionBlurMatch {
                                            let scaleF = Float(activeToFace.scale)
                                            CinemaVFXEngine.applyMotionBlurMatch(gen: &face, size: outSize, vx: Float(m.vx) * scaleF, vy: Float(m.vy) * scaleF, strength: 0.22)
                                        }
                                        // [v24.0] Disable cheek/face ISO re-graining on 256->512 video swap:
                                        // keeps cheek skin silky-clean without noisy/muddy gray grain along the outer blush transition!
                                        _ = options.spectralReGrain
                                        if options.temporalSmooth, let prev = prevFaceCache[m.targetIndex], prev.count == face.count {
                                            if options.opticalFlowSmooth, let prevO = prevOrigCache[m.targetIndex], prevO.count == activeOrig.count {
                                                // [v26.7] Dual-zone Optical-Flow: rock-steady alpha=0.54 on skin (zero face jitter!)
                                                // + fast eye/mouth sharpness restore so blinks & talking never ghost!
                                                let rawBeforeFlow = face
                                                metalProcessor.opticalFlowStabilize(current: &face, previous: prev, currOrig: activeOrig, prevOrig: prevO, size: outSize, alpha: 0.44)
                                                CinemaVFXEngine.restoreEyesMouthSharpnessAfterFlow(raw: rawBeforeFlow, stabilized: &face, size: outSize, eyeBrowMask: masker.lastBrowEyeMask512, currOrig: activeOrig, prevOrig: prevO)
                                            } else {
                                                ImageOps.perPartTemporalStabilize(current: &face, previous: prev, size: outSize)
                                            }
                                        }
                                        let prevFaceForLayers = prevFaceCache[m.targetIndex]
                                        let prevOrigForLayers = prevOrigCache[m.targetIndex]
                                        // [v29.4] Run Layer 2 (Unified Forehead + Eyebrow Lock) & Layer 3B (Eye-Socket & Iris Stabilizer)
                                        // BEFORE pureSourceMicroDetail so both current & prevFaceForLayers share the exact same pre-sharpen domain
                                        // -> 100% razor-sharp eyebrows & eyes with ZERO forehead/brow twitch during blinks or turns!
                                        if options.temporalSmooth && !options.keepOriginalEyebrows {
                                            let preBrowMask: [Float]? = masker.combinedBrowMask512().map { raw in
                                                let base = (outSize == 512) ? raw : FaceFusionMasker.resizeMask(raw, fromSize: 512, toSize: outSize)
                                                return FaceFusionMasker.dilateMask(base, size: outSize, radius: max(4, outSize / 128))
                                            }
                                            ImageOps.applyLayer2EyebrowTemporalLock(
                                                orig: activeOrig,
                                                prevOrig: prevOrigForLayers,
                                                gen: &face,
                                                prevGen: prevFaceForLayers,
                                                browMask: preBrowMask,
                                                foreheadMask: outerSilky,
                                                size: outSize
                                            )
                                        }
                                        let layer3EyeLPre = !mEyeL.isEmpty ? mEyeL : vEyeL
                                        let layer3EyeRPre = !mEyeR.isEmpty ? mEyeR : vEyeR
                                        if options.temporalSmooth && (!layer3EyeLPre.isEmpty || !layer3EyeRPre.isEmpty) {
                                            ImageOps.applyLayer3BEyeSocketAndIrisStabilizer(
                                                orig: activeOrig,
                                                prevOrig: prevOrigForLayers,
                                                gen: &face,
                                                prevGen: prevFaceForLayers,
                                                size: outSize,
                                                leftEye: layer3EyeLPre,
                                                rightEye: layer3EyeRPre
                                            )
                                        }
                                        prevFaceCache[m.targetIndex] = face
                                        prevOrigCache[m.targetIndex] = activeOrig
                                        // v9.5: Disney Local Contrast Normalization (#8) + Optical Chroma 4:2:0 & Lens CA Match (#7)
                                        // v10.6 Final-Stage Skin-Pore & Crisp Finish right before Laplacian PasteBack!
                                        // v16.6 Ultra-Detail Pure-Source Micro-Contrast: razor-sharp iris/lashes/brows/lips/pores with ZERO target-person bleed!
                                        // v17.0 Clean Micro-Detail: single balanced GPU pass (removed redundant double-sharpen to eliminate noise/artifacts!)
                                        metalProcessor.pureSourceMicroDetail(
                                            gen: &face, mask: activeMask, size: outSize,
                                            strength: speedMode == .ultraQuality ? 0.34 : 0.28
                                        )
                                        // [v26.9] Post-Temporal Crisp Eyelid Closure + Full Curled Eyelash Preservation:
                                        // Runs AFTER opticalFlowStabilize, prevFaceCache save & microDetail so blinking eyelids never ghost
                                        // onto open-eye frames and open/blinking eyelashes stay 100% dense & razor-sharp!
                                        CinemaVFXEngine.applyEyelidClosureSync(orig: activeOrig, gen: &face, mask: activeMask, size: outSize,
                                                                               meshLeftEye: mEyeL, meshRightEye: mEyeR,
                                                                               visionLeftEye: vEyeL, visionRightEye: vEyeR, targetIndex: m.targetIndex)
                                        CinemaVFXEngine.applyEyelashPreservation(orig: activeOrig, gen: &face, mask: activeMask, size: outSize,
                                                                                 meshLeftEye: mEyeL, meshRightEye: mEyeR,
                                                                                 visionLeftEye: vEyeL, visionRightEye: vEyeR)
                                        // [v24.16] Post-Temporal & Post-Sharpen Lip Finalizer:
                                        // - ON  (useVideoMouth=true):  clears stray corner dots & matches perioral border around native 1080p video lips!
                                        // - OFF (useVideoMouth=false): erases 100% of any residual original video lip-contour line & polishes source lips!
                                        var usedLivePortraitMouth = false
                                        var usedSourceLip40 = false
                                        // [v28.8] Velocity-Adaptive Temporal Lip Polygon Lock (keeps native 1080p video mouth 1:1 in phase with smoothed face!)
                                        let rawOutLipPoly: [CGPoint] = (lm68 != nil && !lm68!.outerLips.isEmpty)
                                            ? lm68!.outerLips.map { CGPoint(x: $0.x * meshScale, y: $0.y * meshScale) }
                                            : m.face.innerMouthPoints.map { activeToFace.apply($0) }
                                        let rawInLipPoly: [CGPoint] = (lm68 != nil && !lm68!.innerLips.isEmpty)
                                            ? lm68!.innerLips.map { CGPoint(x: $0.x * meshScale, y: $0.y * meshScale) }
                                            : rawOutLipPoly
                                        let smoothPoly: ([CGPoint], [CGPoint]?) -> [CGPoint] = { cur, prev in
                                            guard options.temporalSmooth, let p = prev, p.count == cur.count, !cur.isEmpty else { return cur }
                                            let normS = max(1.0, CGFloat(outSize) / 512.0)
                                            var out = [CGPoint](repeating: .zero, count: cur.count)
                                            for k in 0..<cur.count {
                                                let dx = cur[k].x - p[k].x
                                                let dy = cur[k].y - p[k].y
                                                let d = hypot(dx, dy) / normS
                                                let mt = min(max((d - 1.2) / 4.8, 0.0), 1.0)
                                                let mw = mt * mt * (3.0 - 2.0 * mt)
                                                let a: CGFloat = 0.68 + 0.27 * mw
                                                out[k] = CGPoint(x: p[k].x + dx * a, y: p[k].y + dy * a)
                                            }
                                            return out
                                        }
                                        let smoothedOutLipRaw = smoothPoly(rawOutLipPoly, prevOuterLipCache[m.targetIndex])
                                        let stableInLipPoly = smoothPoly(rawInLipPoly, prevInnerLipCache[m.targetIndex])
                                        if !smoothedOutLipRaw.isEmpty { prevOuterLipCache[m.targetIndex] = smoothedOutLipRaw }
                                        if !stableInLipPoly.isEmpty { prevInnerLipCache[m.targetIndex] = stableInLipPoly }
                                        // [v28.9] Lift upper-lip arc (+2.6px at 512px, tapered to 0 at corners) so the entire Cupid's bow &
                                        // upper vermilion edge stay 100% inside the native 1080p video lip cutout (zero pale upper-lip washout!)
                                        let stableOutLipPoly: [CGPoint] = {
                                            guard options.useVideoMouth, smoothedOutLipRaw.count >= 8 else { return smoothedOutLipRaw }
                                            var mnX = CGFloat.greatestFiniteMagnitude, mxX = -CGFloat.greatestFiniteMagnitude
                                            var mnY = CGFloat.greatestFiniteMagnitude, mxY = -CGFloat.greatestFiniteMagnitude
                                            for pt in smoothedOutLipRaw {
                                                if pt.x < mnX { mnX = pt.x }; if pt.x > mxX { mxX = pt.x }
                                                if pt.y < mnY { mnY = pt.y }; if pt.y > mxY { mxY = pt.y }
                                            }
                                            let midY = (mnY + mxY) * 0.5
                                            let halfW = max(6.0, (mxX - mnX) * 0.5)
                                            let midX = (mnX + mxX) * 0.5
                                            let upLift = 3.2 * (CGFloat(outSize) / 512.0)
                                            return smoothedOutLipRaw.map { pt in
                                                if pt.y < midY {
                                                    let nx = min(1.0, abs(pt.x - midX) / halfW)
                                                    let cornerTaper = max(0.0, 1.0 - nx * nx)
                                                    return CGPoint(x: pt.x, y: pt.y - upLift * cornerTaper)
                                                }
                                                return pt
                                            }
                                        }()
                                        if options.useVideoMouth {
                                            if stableOutLipPoly.count >= 8 {
                                                ImageOps.alignLipContourAndCorners(orig: activeOrig, gen: &face, size: outSize, outerLipPolygon: stableOutLipPoly, innerLipPolygon: stableInLipPoly)
                                            }
                                        } else if let lm = lm68, !lm.outerLips.isEmpty {
                                            let outLipPoly = lm.outerLips.map { CGPoint(x: $0.x * meshScale, y: $0.y * meshScale) }
                                            let inLipPoly = lm.innerLips.map { CGPoint(x: $0.x * meshScale, y: $0.y * meshScale) }
                                            // [v25.0] Use LivePortrait 2.3x pure source-lip retargeting when models are installed;
                                            // otherwise fall back seamlessly to v24.16 warpSourceLipsToVideoContour.
                                            usedLivePortraitMouth = livePortraitMouth?.retargetMouthToFace(
                                                targetIndex: m.targetIndex,
                                                framePtr: UnsafePointer(ptr),
                                                frameW: outW,
                                                frameH: outH,
                                                frameBPR: bpr,
                                                faceBox: m.face.box,
                                                toFace: activeToFace,
                                                face: &face,
                                                outSize: outSize,
                                                outerLipPolygon: outLipPoly,
                                                innerLipPolygon: inLipPoly
                                            ) ?? false
                                            if !usedLivePortraitMouth {
                                                // [v25.4] Pure HyperSwap 256 + RestoreFormer++ 512 3D-lit lips (reverts v25.3 2D sticker warp!)
                                                // Pre-swap neutralizePreSwapLipCrease v25.4 already unifies both dark creases AND thin bright teeth slits
                                                // on swapInput256 so HyperSwap natively generates ONE unbroken glossy source upper & lower lip!
                                                usedSourceLip40 = false
                                                ImageOps.warpSourceLipsToVideoContour(orig: activeOrig, gen: &face, size: outSize, outerLipPolygon: outLipPoly, innerLipPolygon: inLipPoly)
                                            }
                                        }
                                        // v19.5 Core Face + Eyebrow + Anti-Fake-Lash Solidity Lock:
                                        // 1) Covers eyebrows (0.27..0.80) when unoccluded (cur > 0.56) so eyebrows stay crisp at every head angle.
                                        // 2) Seals tiny XSeg fake-eyelash pinholes inside the eye ovals (cur > 0.30) so spiky original lashes never bleed through,
                                        //    while real hands/bangs (cur <= 0.30) still cut cleanly!
                                        let invSolidS = 1.0 / Float(outSize)
                                        // [v25.9] Live 478-Mesh Eyebrow Anchors (tracks blinking, looking down & head turns 1:1!)
                                        let yawShiftFB = min(max(Float(effYaw256) * 0.0014, -0.045), 0.045)
                                        let pitchShiftFB = min(max(Float(effPitch256) * 0.0011, -0.032), 0.032)
                                        var lBrowCX: Float = 0.340 + yawShiftFB
                                        var lBrowCY: Float = 0.295 + pitchShiftFB
                                        var rBrowCX: Float = 0.660 + yawShiftFB
                                        var rBrowCY: Float = 0.295 + pitchShiftFB
                                        if let lm = lm68, lm.isMesh478, lm.points.count >= 468 {
                                            let lIdx = [70, 63, 105, 66, 107]
                                            let rIdx = [300, 293, 334, 296, 336]
                                            var lx: Float = 0, ly: Float = 0, rx: Float = 0, ry: Float = 0
                                            for k in lIdx { lx += Float(lm.points[k].x * meshScale) * invSolidS; ly += Float(lm.points[k].y * meshScale) * invSolidS }
                                            for k in rIdx { rx += Float(lm.points[k].x * meshScale) * invSolidS; ry += Float(lm.points[k].y * meshScale) * invSolidS }
                                            let c1x = lx / Float(lIdx.count), c1y = ly / Float(lIdx.count)
                                            let c2x = rx / Float(rIdx.count), c2y = ry / Float(rIdx.count)
                                            // Ensure screen-left is lBrow and screen-right is rBrow
                                            if c1x <= c2x {
                                                lBrowCX = c1x; lBrowCY = c1y; rBrowCX = c2x; rBrowCY = c2y
                                            } else {
                                                lBrowCX = c2x; lBrowCY = c2y; rBrowCX = c1x; rBrowCY = c1y
                                            }
                                        }
                                        let hairKeepForLock: [Float]? = masker.lastHairKeep512.flatMap { hk in
                                            guard hk.count == 512 * 512 else { return nil }
                                            return (outSize == 512) ? hk : FaceFusionMasker.resizeMask(hk, fromSize: 512, toSize: outSize)
                                        }
                                        let strandMatchForLock: [Float]? = masker.lastHairColorMatch512.flatMap { sm in
                                            guard sm.count == 512 * 512 else { return nil }
                                            return (outSize == 512) ? sm : FaceFusionMasker.resizeMask(sm, fromSize: 512, toSize: outSize)
                                        }
                                        let sy0 = Int(Float(outSize) * 0.20), sy1 = min(outSize, Int(Float(outSize) * 0.80))
                                        let sx0 = Int(Float(outSize) * 0.18), sx1 = min(outSize, Int(Float(outSize) * 0.82))
                                        for y in sy0..<sy1 {
                                            let yn = Float(y) * invSolidS
                                            let dy = (yn - 0.520) / 0.280
                                            let inEyeY = (yn >= 0.295 && yn <= 0.495)
                                            let inBrowY = (yn >= 0.24 && yn <= 0.34)
                                            let row = y * outSize
                                            for x in sx0..<sx1 {
                                                let xn = Float(x) * invSolidS
                                                let idx = row + x
                                                var cur = activeMask[idx]
                                                // [v23.4] Continuous Occluder-Gated Solidity Lock (ZERO binary on/off cliff under hair/accessories!):
                                                // Uses actual unblurred hair/hand/glasses mask `occSharp[idx]` so wispy hair or glasses over the eyebrow tail
                                                // stay 100% smoothly ON TOP with zero popping/flickering, while unoccluded brows/eyes/lips remain razor-sharp!
                                                let occFree = occSharp[idx]
                                                // 1) [v24.7] Eyes + Upper Eyelid Lash-Zone Lock:
                                                // Covers the upper eyelid (yn 0.305..0.495) using occSoft so XSeg/Selfie false-eyelash pinholes
                                                // NEVER let tall original fake lashes float detached above the swapped upper lashline,
                                                // while real thick bangs/hands/glasses (occSoft <= 0.52) still cut cleanly!
                                                // [v24.8] Expanded Upper-Eyelid & Full-Lash Solidity Lock (yn 0.295..0.495):
                                                // Seals XSeg/Selfie false-eyelash cutouts across the entire lash arc so tall original fake lashes
                                                // NEVER bleed through or float detached above the swapped eyelid, while real thick bangs/hands still cut cleanly!
                                                // [v25.7] Hair-Strand-Safe Eye Solidity Lock:
                                                // Never let blurred `occSoft` paint face skin over thin hair strands crossing the outer eye/temple!
                                                // Only allow `occSoft` lash-pinhole rescue strictly inside the tight eyeball/lash core (er2 < 0.45)
                                                // AND only when `occFree > 0.15` (real hair strands with occFree <= 0.15 stay 100% solid hair!).
                                                let hkEye = hairKeepForLock?[idx] ?? occFree
                                                let smEye = strandMatchForLock?[idx] ?? 0.0
                                                if inEyeY && cur < 0.995 {
                                                    let dlx = (xn - 0.345) / 0.156
                                                    let dly = (yn - 0.394) / 0.098
                                                    let drx = (xn - 0.655) / 0.156
                                                    let dry = (yn - 0.394) / 0.098
                                                    let er2 = min(dlx * dlx + dly * dly, drx * drx + dry * dry)
                                                    if er2 < 1.0 {
                                                        // [v27.1] Hair-Free Blink-Safe Eye Lock: when hairKeep confirms no hair over the eye,
                                                        // seal closed-eyelash XSeg/SegFormer dips cleanly to 1.0 -> zero blink flicker!
                                                        let hairFreeEye = (hkEye > 0.65 && smEye < 0.20)
                                                        let eyeOccRef: Float = (hairFreeEye && er2 < 0.80 && occFree > 0.12)
                                                            ? max(occFree, occSoft[idx] * 0.96)
                                                            : ((er2 < 0.45 && occFree > 0.15) ? max(occFree, occSoft[idx] * 0.92) : occFree)
                                                        let eyeLo: Float = hairFreeEye ? 0.34 : 0.46
                                                        if eyeOccRef > eyeLo {
                                                            let et = min(max((eyeOccRef - eyeLo) / 0.28, 0.0), 1.0)
                                                            let eGate = et * et * (3.0 - 2.0 * et)
                                                            let eBoost = (1.0 - er2 * 0.55) * 0.97 * eGate
                                                            cur = min(1.0, cur + (1.0 - cur) * eBoost)
                                                            activeMask[idx] = cur
                                                        }
                                                    }
                                                }
                                                // 2) [v23.5] Pose-Adaptive Eyebrow Solidity Lock (tracks head yaw & pitch at every angle!):
                                                // Wider arch coverage (rx=0.145) + yaw/pitch shift keeps outer eyebrow tails 100% crisp when turning head,
                                                // while smoothly yielding to real hair/accessories (occFree <= 0.46 -> 0 boost, smooth 0.46..0.78)!
                                                // [v25.9] 478-Mesh-Anchored Hair-Safe Eyebrow Solidity Lock:
                                                // Anchored 1:1 to live MediaPipe eyebrow centers (lBrowCX/Y, rBrowCX/Y) with sweet-spot occFree > 0.50:
                                                // - Unoccluded eyebrows (occFree >= 0.52) lock solidly to 1.0 -> ZERO 50/50 original-eyebrow bleed / broken brow!
                                                // - Real hair strands crossing the brow (occFree <= 0.35) stay 100% crisp hair!
                                                // [v26.9] Full-Tail Eyebrow Continuity Lock (eliminates broken/stepped outer eyebrow tails!):
                                                // Covers full brow arch + tail (rx=0.168, ry=0.062) and locks unoccluded brow (occFree > 0.42)
                                                // cleanly to 1.0 so original higher/darker brow tails never poke out beside swapped brows,
                                                // while real hair strands (occFree <= 0.36) stay 100% opaque hair!
                                                // [v26.12] Strand-Vetoed Eyebrow Solidity Lock:
                                                // Vetoes boost whenever 512px hair keep < 0.58 OR RGB-chroma strand detector > 0.22
                                                // so thin auburn/brown hair strands crossing the brow are NEVER erased!
                                                // [v27.3] Eyebrow-vs-Hair authority moved cleanly to Single-Source Stage-2 Hair Matte below
                                                // (eliminates conflicting lock that previously erased thin 2-3px hair strands crossing the brow!)
                                                _ = (lBrowCX, lBrowCY, rBrowCX, rBrowCY)
                                                // 3) [v23.8] Zero-Ghost Solid Lip & Lip-Corner Lock + Nose/Philtrum Lock:
                                                // XSeg/SelfieMulticlass often dip to 0.15..0.55 on dark lip seams & glossy corners, causing 50/50
                                                // orig-on-gen double-lip overlap! Use local wide-neighborhood visibility (occSoft[idx] > 0.42)
                                                // so real hands/mics covering the mouth still cut cleanly, while false lip-seam dips lock solidly to 1.0!
                                                if yn >= 0.47 && yn <= 0.84 && xn >= 0.28 && xn <= 0.72 && cur < 0.995 {
                                                    let nlx = (xn - 0.50) / 0.22
                                                    let nly = (yn - 0.660) / 0.185
                                                    let nlr2 = nlx * nlx + nly * nly
                                                    if nlr2 < 1.0 {
                                                        let inLipCore = (yn >= 0.63 && yn <= 0.83 && xn >= 0.29 && xn <= 0.71)
                                                        let occRef = inLipCore ? max(occFree, occSoft[idx]) : occFree
                                                        if occRef > 0.38 {
                                                            let nt = min(max((occRef - 0.38) / 0.24, 0.0), 1.0)
                                                            let nGate = nt * nt * (3.0 - 2.0 * nt)
                                                            let nlBoost = (inLipCore ? 0.98 : (1.0 - nlr2 * 0.45) * 0.92) * nGate
                                                            cur = min(1.0, cur + (1.0 - cur) * nlBoost)
                                                            activeMask[idx] = cur
                                                        }
                                                    }
                                                }
                                                let dx = (xn - 0.50) / 0.28
                                                let r2 = dx * dx + dy * dy
                                                if r2 >= 1.0 { continue }
                                                if occFree > 0.62 && cur < 0.99 {
                                                    let ct = min(max((occFree - 0.62) / 0.26, 0.0), 1.0)
                                                    let cGate = ct * ct * (3.0 - 2.0 * ct)
                                                    let boost = pow(1.0 - r2, 0.75) * 0.75 * cGate
                                                    activeMask[idx] = min(1.0, cur + (1.0 - cur) * boost)
                                                }
                                            }
                                        }
                                        // [v26.12] Hair-Color-Safe BiSeNet Original-Eyebrow Tail Seal:
                                        // Seals protruding unoccluded original eyebrow tips at side angles (04.51s, 07.04s) cleanly to 1.0
                                        // whenever BiSeNet confirms eyebrow (`bw > 0.22`), BiSeNet hair is low (`biH < 0.18`), 512px hair keep
                                        // is clear (`hk > 0.55`), RGB-chroma strand match is clear (`sm < 0.20`), and not blocked by a solid
                                        // hand/object (`occV > 0.14`). Never overwrites a single hair strand!
                                        if let browOnly512 = masker.lastBrowOnlyMask512, browOnly512.count == 512 * 512 {
                                            let browM = (outSize == 512) ? browOnly512 : FaceFusionMasker.resizeMask(browOnly512, fromSize: 512, toSize: outSize)
                                            let biHairM: [Float]? = masker.lastBiSeNetHairProb512.flatMap { bh in
                                                guard bh.count == 512 * 512 else { return nil }
                                                return (outSize == 512) ? bh : FaceFusionMasker.resizeMask(bh, fromSize: 512, toSize: outSize)
                                            }
                                            let by0 = Int(Float(outSize) * 0.16), by1 = min(outSize, Int(Float(outSize) * 0.40))
                                            let bx0 = Int(Float(outSize) * 0.10), bx1 = min(outSize, Int(Float(outSize) * 0.90))
                                            for y in by0..<by1 {
                                                let row = y * outSize
                                                for x in bx0..<bx1 {
                                                    let idx = row + x
                                                    let bw = browM[idx]
                                                    if bw <= 0.22 { continue }
                                                    let biH = biHairM?[idx] ?? 0.0
                                                    if biH >= 0.18 { continue }
                                                    let sm = strandMatchForLock?[idx] ?? 0.0
                                                    if sm >= 0.20 { continue }
                                                    let hk = hairKeepForLock?[idx] ?? occSharp[idx]
                                                    if hk <= 0.55 { continue }
                                                    let occV = occSharp[idx]
                                                    if occV <= 0.14 { continue }
                                                    let bt = min(max((bw - 0.22) / 0.30, 0.0), 1.0)
                                                    let ht = min(max((hk - 0.55) / 0.25, 0.0), 1.0)
                                                    let ot = min(max((occV - 0.14) / 0.22, 0.0), 1.0)
                                                    let bhGate = (1.0 - min(1.0, biH / 0.18)) * (1.0 - min(1.0, sm / 0.20))
                                                    let seal = (bt * bt * (3.0 - 2.0 * bt)) * (ht * ht * (3.0 - 2.0 * ht)) * (ot * ot * (3.0 - 2.0 * ot)) * bhGate
                                                    if seal > activeMask[idx] {
                                                        activeMask[idx] = seal
                                                    }
                                                }
                                            }
                                        }
                                        let visRatio = activeMask.reduce(Float(0), +) / Float(max(1, activeMask.count))
                                        // v15.2: NEVER stamp full ellipse256 over hands when occluders cover the face!
                                        if visRatio > 0.04 {
                                            // =========================================================================
                                            // [v27.0] TRUE 2-STAGE VFX COMPOSITING ARCHITECTURE:
                                            //   STAGE 1 (Clean Full-Face Swap): Uses ONLY smooth `outerSilky` envelope
                                            //           with 100% solid eyebrow/eye/cheek coverage (ZERO hair cutouts!)
                                            //           -> `applyBoundarySeamlessSkinBlend` NEVER touches hair edges
                                            //           -> ZERO vertical cheek scar seam & ZERO double-eyebrow overlap!
                                            //   OPTIONAL: `keepOriginalEyebrows` blends original eyebrows cleanly here.
                                            //   STAGE 2 (Dedicated Foreground Hair & Occluder Alpha Overlay):
                                            //           Applies razor-sharp 512px/1080p hair + occluder alpha matte ON TOP
                                            //           of Stage 1 (strictly protecting unoccluded eyebrows -> alpha=0)!
                                            // =========================================================================
                                            // [v28.9] 3D FaceMesh-478 Geometric Eyebrow-Tail Boxes (shared by Stage-1 & Stage-2!):
                                            // Guarantees stage1Mask = 1.0 across outer brow tails even during head turns when outerSilky fades
                                            // AND even when SegFormer mislabels the dark outer brow tail as hair!
                                            let browPadX = Float(outSize) * 0.024
                                            let browPadUp = Float(outSize) * 0.030
                                            let browPadDn = Float(outSize) * 0.012
                                            var lbX0: Float = (lBrowCX - 0.108) * Float(outSize), lbX1: Float = (lBrowCX + 0.095) * Float(outSize)
                                            var lbY0: Float = (lBrowCY - 0.044) * Float(outSize), lbY1: Float = (lBrowCY + 0.028) * Float(outSize)
                                            var rbX0: Float = (rBrowCX - 0.095) * Float(outSize), rbX1: Float = (rBrowCX + 0.108) * Float(outSize)
                                            var rbY0: Float = (rBrowCY - 0.044) * Float(outSize), rbY1: Float = (rBrowCY + 0.028) * Float(outSize)
                                            if let lm = lm68, lm.isMesh478, lm.points.count >= 468 {
                                                let lAll = [70, 63, 105, 66, 107, 46, 53, 52, 65, 55]
                                                let rAll = [300, 293, 334, 296, 336, 276, 283, 282, 295, 285]
                                                var ax0 = Float.greatestFiniteMagnitude, ax1 = -Float.greatestFiniteMagnitude
                                                var ay0 = Float.greatestFiniteMagnitude, ay1 = -Float.greatestFiniteMagnitude
                                                for k in lAll {
                                                    let px = Float(lm.points[k].x * meshScale), py = Float(lm.points[k].y * meshScale)
                                                    if px < ax0 { ax0 = px }; if px > ax1 { ax1 = px }
                                                    if py < ay0 { ay0 = py }; if py > ay1 { ay1 = py }
                                                }
                                                var bx0 = Float.greatestFiniteMagnitude, bx1 = -Float.greatestFiniteMagnitude
                                                var by0 = Float.greatestFiniteMagnitude, by1 = -Float.greatestFiniteMagnitude
                                                for k in rAll {
                                                    let px = Float(lm.points[k].x * meshScale), py = Float(lm.points[k].y * meshScale)
                                                    if px < bx0 { bx0 = px }; if px > bx1 { bx1 = px }
                                                    if py < by0 { by0 = py }; if py > by1 { by1 = py }
                                                }
                                                lbX0 = ax0 - browPadX; lbX1 = ax1 + browPadX; lbY0 = ay0 - browPadUp; lbY1 = ay1 + browPadDn
                                                rbX0 = bx0 - browPadX; rbX1 = bx1 + browPadX; rbY0 = by0 - browPadUp; rbY1 = by1 + browPadDn
                                            }
                                            let boxFeather = max(3.5, Float(outSize) * 0.008)
                                            let geomBrowWeight: (Float, Float) -> Float = { px, py in
                                                let dl = max(max(lbX0 - px, px - lbX1), max(lbY0 - py, py - lbY1))
                                                let dr = max(max(rbX0 - px, px - rbX1), max(rbY0 - py, py - rbY1))
                                                let d = min(dl, dr)
                                                if d <= 0.0 { return 1.0 }
                                                if d >= boxFeather { return 0.0 }
                                                let t = 1.0 - d / boxFeather
                                                return t * t * (3.0 - 2.0 * t)
                                            }

                                            var stage1Mask = outerSilky
                                            // Guarantee 100% solid Stage-1 coverage across both eyebrows (Dual-Parser + 3D FaceMesh-478)
                                            // so original higher-arched outer brow tails NEVER poke out during head turns!
                                            let dualBrow512 = masker.combinedBrowMask512()
                                            if let db512 = dualBrow512 {
                                                let db = (outSize == 512) ? db512 : FaceFusionMasker.resizeMask(db512, fromSize: 512, toSize: outSize)
                                                let dbSoft = FaceFusionMasker.boxBlurMask(FaceFusionMasker.dilateMask(db, size: outSize, radius: max(4, outSize / 128)), size: outSize, radius: max(2, outSize / 200))
                                                for i in 0..<stage1Mask.count {
                                                    if dbSoft[i] > stage1Mask[i] { stage1Mask[i] = min(1.0, dbSoft[i]) }
                                                }
                                            }
                                            let s1BrowY0 = Int(Float(outSize) * 0.14)
                                            let s1BrowY1 = min(outSize, Int(Float(outSize) * 0.42))
                                            for y in s1BrowY0..<s1BrowY1 {
                                                let row = y * outSize
                                                let fy = Float(y) + 0.5
                                                for x in 0..<outSize {
                                                    let gb = geomBrowWeight(Float(x) + 0.5, fy)
                                                    if gb > stage1Mask[row + x] { stage1Mask[row + x] = min(1.0, gb) }
                                                }
                                            }
                                            // Stage 1 seamless skin blend strictly on smooth hair-free `stage1Mask` -> ZERO cheek scar!
                                            if options.colorMatch {
                                                CinemaVFXEngine.applyBoundarySeamlessSkinBlend(orig: activeOrig, gen: &face, mask: &stage1Mask, size: outSize)
                                            }

                                            // [v27.1] Optional Toggle: "Giữ lông mày gốc" (`keepOriginalEyebrows == true`)
                                            if options.keepOriginalEyebrows, let db512 = dualBrow512 {
                                                FaceFusionMasker.applyOriginalEyebrowPreservation(
                                                    orig: activeOrig, gen: &face, browMask512: db512,
                                                    hairKeep512: masker.lastHairKeep512,
                                                    eyeMask512: masker.lastSegFormerEyeMask512,
                                                    size: outSize
                                                )
                                            }

                                            // Stage 2: Build clean foreground hair/occluder keep factor (`fgKeep` = 1 - alphaFG)
                                            // [v27.1] Dual-Parser Brow-Tail Continuity Rescue (when keepOriginalEyebrows == false):
                                            // Wherever SegFormer+BiSeNet confirm eyebrow tail (NOT hair!), override blurry XSeg/HairSegmenter
                                            // halos so the original video's higher brow tail NEVER pokes out as a broken smudged notch under hair!
                                            // [v28.7] Universal 512px Chroma-Guided Hair-vs-Eyebrow Matte (active in BOTH eyebrow modes!):
                                            // Eliminates 50/50 semi-transparent double-brow smudge & frame-to-frame flicker at bangs–eyebrow intersections.
                                            let dbStage2: [Float]? = dualBrow512.map { raw in
                                                let base = (outSize == 512) ? raw : FaceFusionMasker.resizeMask(raw, fromSize: 512, toSize: outSize)
                                                return FaceFusionMasker.boxBlurMask(
                                                    FaceFusionMasker.dilateMask(base, size: outSize, radius: max(4, outSize / 128)),
                                                    size: outSize,
                                                    radius: max(2, outSize / 200)
                                                )
                                            }
                                            let sfHairS2: [Float]? = masker.lastSegFormerHairProb512.flatMap { h in
                                                guard h.count == 512 * 512 else { return nil }
                                                return (outSize == 512) ? h : FaceFusionMasker.resizeMask(h, fromSize: 512, toSize: outSize)
                                            }
                                            let biHairS2: [Float]? = masker.lastBiSeNetHairProb512.flatMap { h in
                                                guard h.count == 512 * 512 else { return nil }
                                                return (outSize == 512) ? h : FaceFusionMasker.resizeMask(h, fromSize: 512, toSize: outSize)
                                            }

                                            // Sample true foreground hair RGB/chroma from high-confidence crown/bangs pixels (y: 0..30%)
                                            let oPlaneS2 = outSize * outSize
                                            var hairSumR: Float = 0.0, hairSumG: Float = 0.0, hairSumB: Float = 0.0
                                            var hairSampleCount: Int = 0
                                            let crownEndY = min(outSize, Int(Float(outSize) * 0.30))
                                            if activeOrig.count >= oPlaneS2 * 3 {
                                                for y in stride(from: 0, to: crownEndY, by: 2) {
                                                    let row = y * outSize
                                                    for x in stride(from: 0, to: outSize, by: 2) {
                                                        let i = row + x
                                                        let sfH = sfHairS2?[i] ?? 0.0
                                                        let hkV = hairKeepForLock?[i] ?? 1.0
                                                        let dbV = dbStage2?[i] ?? 0.0
                                                        if dbV < 0.05 && (sfH > 0.72 || (1.0 - hkV) > 0.72) {
                                                            hairSumR += activeOrig[i]
                                                            hairSumG += activeOrig[oPlaneS2 + i]
                                                            hairSumB += activeOrig[2 * oPlaneS2 + i]
                                                            hairSampleCount += 1
                                                        }
                                                    }
                                                }
                                            }
                                            let hasHairColorRef = (hairSampleCount >= 40)
                                            let invHairN: Float = hasHairColorRef ? (1.0 / Float(hairSampleCount)) : 0.0
                                            let hairMeanR = hairSumR * invHairN
                                            let hairMeanG = hairSumG * invHairN
                                            let hairMeanB = hairSumB * invHairN
                                            let hairRG = hairMeanR - hairMeanG
                                            let hairGB = hairMeanG - hairMeanB

                                            // [v28.8] 3D-Anchored Chroma-Guided Stage-2 Hair vs Eyebrow Matte:
                                            // Inside the 3D eyebrow-tail boxes, ONLY pixels matching the real sampled foreground hair chroma
                                            // may carve to 0.0 (real bangs on top); cool/dark original brow tails mislabeled as hair by SegFormer
                                            // are forced to 1.0 -> ZERO floating dark brow smudge & ZERO flicker!
                                            let browBandY0 = Int(Float(outSize) * 0.15)
                                            let browBandY1 = min(outSize, Int(Float(outSize) * 0.40))
                                            var fgKeepBuf = [Float](repeating: 1.0, count: oPlaneS2)
                                            var browProtBuf = [Float](repeating: 0.0, count: oPlaneS2)
                                            for y in 0..<outSize {
                                                let inBrowBand = (y >= browBandY0 && y < browBandY1)
                                                let row = y * outSize
                                                let fy = Float(y) + 0.5
                                                for x in 0..<outSize {
                                                    let i = row + x
                                                    let oS = max(outerSilky[i], 1e-4)
                                                    var fgKeep = min(1.0, max(0.0, activeMask[i] / oS))
                                                    if inBrowBand {
                                                        let smV = strandMatchForLock?[i] ?? 0.0
                                                        let hkV = hairKeepForLock?[i] ?? 1.0
                                                        let sfH = sfHairS2?[i] ?? 0.0
                                                        let biH = biHairS2?[i] ?? 0.0
                                                        let dbV = dbStage2?[i] ?? 0.0
                                                        let gBrow = geomBrowWeight(Float(x) + 0.5, fy)
                                                        let browProt = max(dbV, gBrow)
                                                        browProtBuf[i] = browProt
                                                        let hkHair = 1.0 - hkV
                                                        let rawHair = max(hkHair, max(sfH * 0.92, max(biH * 0.85, smV)))
                                                        var effHair = rawHair
                                                        if browProt > 0.08 {
                                                            // [v29.0] Continuous-Strand Rescue + Dual-Model Gate:
                                                            // Real bangs flowing continuously from forehead above (`contW > 0.55`) stay crisp 100% foreground hair
                                                            // instead of turning into a semi-transparent brown notch; isolated brow tails (`contW < 0.25`) stay 100% swapped brow.
                                                            // [v29.4] 3-Ray Diagonal Fan Continuity (-31 deg, 0 deg, +31 deg) so side-swept curtain bangs
                                                            // crossing outer eyebrow tails stay 100% crisp while isolated brow tails remain blocked!
                                                            let aboveStep = max(6, outSize / 52)
                                                            let fanDX = max(4, (aboveStep * 3) / 5)
                                                            let aboveRow = max(0, y - aboveStep) * outSize
                                                            let xL = max(0, x - fanDX)
                                                            let xR = min(outSize - 1, x + fanDX)
                                                            let hC = max(1.0 - (hairKeepForLock?[aboveRow + x] ?? 1.0),  sfHairS2?[aboveRow + x] ?? 0.0)
                                                            let hL = max(1.0 - (hairKeepForLock?[aboveRow + xL] ?? 1.0), sfHairS2?[aboveRow + xL] ?? 0.0)
                                                            let hR = max(1.0 - (hairKeepForLock?[aboveRow + xR] ?? 1.0), sfHairS2?[aboveRow + xR] ?? 0.0)
                                                            let hairAbove = max(hC, max(hL, hR))
                                                            let contT = min(max((hairAbove - 0.30) / 0.28, 0.0), 1.0)
                                                            let contW = contT * contT * (3.0 - 2.0 * contT)
                                                            let hiHair = max(hkHair, sfH)
                                                            let loHair = min(hkHair, sfH)
                                                            let consensusHair: Float = (sfHairS2 != nil && hairKeepForLock != nil)
                                                                ? ((contW > 0.55 && hiHair > 0.58) ? (0.65 * hiHair + 0.35 * loHair) : loHair)
                                                                : rawHair * 0.85
                                                            effHair = consensusHair * contW
                                                        }
                                                        // Crisp Anti-50/50 S-curve: decisive 1.0 on brow tails, crisp 0.0 on continuous real bangs
                                                        let ht = min(max((effHair - 0.40) / 0.20, 0.0), 1.0)
                                                        let hairOnlyKeep = 1.0 - (ht * ht * (3.0 - 2.0 * ht))
                                                        let solidNonHairOccluder = (occSoft[i] < 0.08 && rawHair < 0.18)
                                                        if browProt > 0.08 && !solidNonHairOccluder {
                                                            let bwT = min(max((browProt - 0.08) / 0.18, 0.0), 1.0)
                                                            let bwW = bwT * bwT * (3.0 - 2.0 * bwT)
                                                            fgKeep = fgKeep * (1.0 - bwW) + hairOnlyKeep * bwW
                                                        } else if effHair > 0.34 {
                                                            fgKeep = min(fgKeep, hairOnlyKeep)
                                                        }
                                                    }
                                                    fgKeepBuf[i] = fgKeep
                                                }
                                            }
                                            // [v29.1] Layer 6 — Multi-Scale 7x7 Integral Guided Foreground Hair Over-Compositing
                                            ImageOps.applyLayer5GuidedHairOverComposite(
                                                orig: activeOrig,
                                                fgKeep: &fgKeepBuf,
                                                browProt: browProtBuf,
                                                size: outSize
                                            )
                                            var finalMask = [Float](repeating: 0.0, count: oPlaneS2)
                                            for i in 0..<oPlaneS2 {
                                                finalMask[i] = stage1Mask[i] * fgKeepBuf[i]
                                            }
                                            // [v29.2] Upper-Forehead & 3D Brow-Hair Intersection Temporal Anti-Flicker Lock (y: 0..42%):
                                            // CRITICAL FIX: use `prevOrigForLayers` (true previous frame) instead of `prevOrigCache` (already overwritten with current frame!),
                                            // so motion-gating releases immediately on head turns -> ZERO brow/hair ghost trail!
                                            if options.temporalSmooth,
                                               let prevFM = prevFinalMaskCache[m.targetIndex],
                                               prevFM.count == finalMask.count {
                                                let prevO = prevOrigForLayers
                                                let hasRef = (prevO != nil && prevO!.count == activeOrig.count)
                                                let fhEndY = min(outSize, Int(Float(outSize) * 0.42))
                                                for y in 0..<fhEndY {
                                                    let inBrowBand = (y >= browBandY0 && y < browBandY1)
                                                    let row = y * outSize
                                                    let fy = Float(y) + 0.5
                                                    for x in 0..<outSize {
                                                        let i = row + x
                                                        var pDelta: Float = 0.0
                                                        if hasRef, let po = prevO {
                                                            pDelta = (abs(activeOrig[i] - po[i]) +
                                                                      abs(activeOrig[oPlaneS2 + i] - po[oPlaneS2 + i]) +
                                                                      abs(activeOrig[2 * oPlaneS2 + i] - po[2 * oPlaneS2 + i])) * 0.3333
                                                        }
                                                        let mt = min(max((pDelta - 0.020) / 0.060, 0.0), 1.0)
                                                        let mw = mt * mt * (3.0 - 2.0 * mt)
                                                        let isBrowEdge = inBrowBand && (((dbStage2?[i] ?? 0.0) > 0.08) || (geomBrowWeight(Float(x) + 0.5, fy) > 0.08))
                                                        let a: Float = isBrowEdge ? (0.26 + 0.66 * mw) : (0.40 + 0.54 * mw)
                                                        finalMask[i] = a * finalMask[i] + (1.0 - a) * prevFM[i]
                                                    }
                                                }
                                            }
                                            prevFinalMaskCache[m.targetIndex] = finalMask

                                            // [v28.8] True Zero-Resample Native 1080p Teeth & Inner-Lip Passthrough using phase-locked lip polygon:
                                            if (options.useVideoMouth || options.preserveInnerMouth) {
                                                if stableOutLipPoly.count >= 6 && stableInLipPoly.count >= 6 {
                                                    ImageOps.carveNativeInnerMouthMask(
                                                        orig: activeOrig, gen: face, mask: &finalMask, size: outSize,
                                                        outerLipPolygon: stableOutLipPoly, innerLipPolygon: stableInLipPoly,
                                                        useVideoMouth: options.useVideoMouth,
                                                        livePortraitActive: usedLivePortraitMouth,
                                                        sourceLipRetargeted: usedSourceLip40
                                                    )
                                                }
                                            }
                                            // [v29.3] Layer 3A — Blink-Aware Eyelid & Upper-Lash Ring Layer (runs right before 1080p pasteBack)
                                            let layer3EyeL = !mEyeL.isEmpty ? mEyeL : vEyeL
                                            let layer3EyeR = !mEyeR.isEmpty ? mEyeR : vEyeR
                                            if !layer3EyeL.isEmpty || !layer3EyeR.isEmpty {
                                                ImageOps.applyLayer3BlinkAndLashLayer(
                                                    orig: activeOrig,
                                                    gen: face,
                                                    finalMask: &finalMask,
                                                    size: outSize,
                                                    leftEye: layer3EyeL,
                                                    rightEye: layer3EyeR
                                                )
                                            }
                                            // [v29.0] Single-Pass 1080p 5-Layer Composite (Skin -> Brow -> Eye/Blink -> Lip -> Guided Hair)!
                                            ImageOps.pasteBack(frame: ptr, width: outW, height: outH, bpr: bpr,
                                                               faceToFrame: activeToFace.inverse(), face: face, size: outSize,
                                                               mask: finalMask, strength: effBlendStr)
                                        }
                                        if options.faceDebugger {
                                            Self.drawDebugOverlay(frame: ptr, width: outW, height: outH, bpr: bpr, box: m.face.box, points: m.smoothPoints)
                                        }
                                    }
                                }
                            } else if let cSwap = classicSwapper {
                                cSwap.setLatent(srcInfo.poses.count > 1 ? cSwap.latent(from: activeEmb) : srcInfo.classicLatent)
                                guard let to128 = FaceAlign.similarity(from: m.smoothPoints, to: FaceAlign.template(size: 128)) else { continue }
                                ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: outW, srcHeight: outH, srcBPR: bpr,
                                                    dstToSrc: to128.inverse(), size: 128, out: &orig128)
                                if var face = (try? cSwap.swap(target: orig128))
                                    ?? prevFaceCache[m.targetIndex].flatMap({ $0.count == 128 * 128 * 3 ? $0 : nil }) {
                                    if options.temporalSmooth, let prev = prevFaceCache[m.targetIndex], prev.count == face.count {
                                        for i in 0..<face.count { face[i] = 0.72 * face[i] + 0.28 * prev[i] }
                                    }
                                    prevFaceCache[m.targetIndex] = face
                                    var cMask = ellipse128
                                    if options.xsegOcclusion, let xm = masker.createOcclusionMask(origPlanarRGB: orig128, size: 128) {
                                        for i in 0..<cMask.count { cMask[i] = min(cMask[i], xm[i]) }
                                    }
                                    if options.xsegOcclusion, let sm = masker.createSelfieMulticlassMask(origPlanarRGB: orig128, size: 128) {
                                        for i in 0..<cMask.count { cMask[i] = min(cMask[i], sm[i]) }
                                    }
                                    if options.bisenetRegion, let rm = masker.createRegionMask(origPlanarRGB: orig128, size: 128, preserveInnerMouth: options.preserveInnerMouth) {
                                        for i in 0..<cMask.count { cMask[i] = min(cMask[i], rm[i]) }
                                    }
                                    metalProcessor.process(
                                        orig: orig128, gen: &face, mask: cMask, size: 128,
                                        colorMatch: options.colorMatch,
                                        sharpenAmount: options.sharpenStrength,
                                        skinSmooth: options.skinSmoothing,
                                        brightness: options.faceBrightness,
                                        warmth: options.faceWarmth,
                                        targetIndex: m.targetIndex
                                    )
                                    if options.preserveInnerMouth {
                                        ImageOps.restoreNaturalMouthInterior(orig: orig128, gen: &face, innerMouthMask: nil, size: 128)
                                    }
                                    ImageOps.pasteBack(frame: ptr, width: outW, height: outH, bpr: bpr,
                                                       faceToFrame: to128.inverse(), face: face, size: 128,
                                                       mask: cMask, strength: options.blendStrength)
                                }
                            }
                        }
                    }
                    if let fEnh = frameEnhancer,
                       let fBase = CVPixelBufferGetBaseAddress(dst) {
                        let fPtr = fBase.bindMemory(to: UInt8.self, capacity: CVPixelBufferGetBytesPerRow(dst) * outH)
                        fEnh.enhanceInPlace(frame: fPtr, width: outW, height: outH, bpr: CVPixelBufferGetBytesPerRow(dst), blend: options.frameEnhancerBlend, faceRegions: swappedFaceBoxes)
                    }
                    CVPixelBufferUnlockBaseAddress(dst, [])
                }
                dstBuffer = dst
            }

            guard let dst = dstBuffer else {
                encodeGroup.wait()
                throw PipelineError.writerFailed("pool exhausted")
            }
            encodeLock.lock()
            let prevEncErr = encodeError
            encodeLock.unlock()
            if let err = prevEncErr {
                encodeGroup.wait()
                throw err
            }
            encodeSem.wait()
            let encPTS = outPTS
            encodeGroup.enter()
            encodeQueue.async {
                defer {
                    encodeSem.signal()
                    encodeGroup.leave()
                }
                encodeLock.lock()
                let hasErr = (encodeError != nil)
                encodeLock.unlock()
                if hasErr { return }
                while !writerInput.isReadyForMoreMediaData {
                    if writer.status != .writing { break }
                    usleep(1000)
                }
                if writer.status != .writing {
                    encodeLock.lock()
                    encodeError = PipelineError.writerFailed(writer.error?.localizedDescription ?? "writer stopped")
                    encodeLock.unlock()
                    return
                }
                if !adaptor.append(dst, withPresentationTime: encPTS) {
                    encodeLock.lock()
                    encodeError = PipelineError.writerFailed(writer.error?.localizedDescription ?? "append")
                    encodeLock.unlock()
                }
            }

            if renderLoopStart == nil {
                renderLoopStart = Date()
                lastProgressWall = Date()
                lastProgressFrame = 0
            }
            frameIndex += 1
            if frameIndex % 3 == 0 || frameIndex == totalFrames {
                let baseFrac = preScannedFrames != nil ? 0.16 : 0.0
                let frac = min(0.97, baseFrac + (0.97 - baseFrac) * (Double(frameIndex) / Double(totalFrames)))
                let now = Date()
                let dt = max(0.05, now.timeIntervalSince(lastProgressWall))
                let df = Double(frameIndex - lastProgressFrame)
                let instFPS = df / dt
                emaRenderFPS = emaRenderFPS <= 0.001 ? instFPS : (emaRenderFPS * 0.80 + instFPS * 0.20)
                lastProgressWall = now
                lastProgressFrame = frameIndex
                let totalElapsed = now.timeIntervalSince(renderLoopStart ?? startWallTime)
                let avgFPS = Double(frameIndex) / max(0.1, totalElapsed)
                let effFPS = max(0.05, emaRenderFPS * 0.65 + avgFPS * 0.35)
                let remFrames = max(0, totalFrames - frameIndex)
                let eta: Double? = frameIndex >= 6 ? (Double(remFrames) / effFPS) : nil
                progress(PipelineProgress(fraction: frac, currentFrame: frameIndex, totalFrames: totalFrames,
                                          etaSeconds: eta, thermalWarning: thermal == .serious || thermal == .critical,
                                          stageLabel: "Đang ghép AI"))
            }
        }

        // v14.1: Free Pass 1 trajectory cache before final mux & verify reader did not abort mid-stream
        preScannedFrames = nil
        if reader.status == .failed {
            writer.cancelWriting()
            try? FileManager.default.removeItem(at: tempURL)
            throw PipelineError.readerFailed(reader.error?.localizedDescription ?? "reader failed")
        }
        guard frameIndex > 0 else {
            writer.cancelWriting()
            try? FileManager.default.removeItem(at: tempURL)
            throw PipelineError.readerFailed("không đọc được khung hình nào")
        }

        // v19.2 Max-Speed: Drain in-flight async encode frames before closing writer
        encodeGroup.wait()
        encodeLock.lock()
        let finalEncErr = encodeError
        encodeLock.unlock()
        if let err = finalEncErr {
            writer.cancelWriting()
            try? FileManager.default.removeItem(at: tempURL)
            throw err
        }
        writerInput.markAsFinished()
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            writer.finishWriting {
                if writer.status == .completed { cont.resume() }
                else { cont.resume(throwing: PipelineError.writerFailed(writer.error?.localizedDescription ?? "finishWriting")) }
            }
        }

        try await mux(videoURL: tempURL, original: asset, audioRange: clipRange, outputURL: outputURL)
        try? FileManager.default.removeItem(at: tempURL)

        let attrs = try? FileManager.default.attributesOfItem(atPath: outputURL.path)
        let fSize = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
        let outAsset = AVURLAsset(url: outputURL)
        let playable = (try? await outAsset.load(.isPlayable)) ?? false
        guard fSize > 1024, playable else { throw PipelineError.outputCorrupted }

        progress(PipelineProgress(fraction: 1.0, currentFrame: frameIndex, totalFrames: max(frameIndex, 1), etaSeconds: 0, thermalWarning: false))
    }

    /// v9.4 Pass 1: Fast lightweight trajectory pre-scan + bidirectional gap bridging + zero-phase smoothing.
    private func runPass1PreScan(asset: AVAsset,
                                 videoTrack: AVAssetTrack,
                                 clipRange: CMTimeRange,
                                 exif: CGImagePropertyOrientation,
                                 scale: CGFloat,
                                 outW: Int,
                                 outH: Int,
                                 bounds: CGRect,
                                 nominalDt: Double,
                                 totalFrames: Int,
                                 targets: [FaceTarget],
                                 recognizer: ArcFace?,
                                 options: SwapOptions,
                                 progress: @escaping (PipelineProgress) -> Void) async throws -> [[PreScannedTargetMatch]] {
        let reader1 = try AVAssetReader(asset: asset)
        reader1.timeRange = clipRange
        let out1 = AVAssetReaderTrackOutput(
            track: videoTrack,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        )
        out1.alwaysCopiesSampleData = false
        guard reader1.canAdd(out1) else { return [] }
        reader1.add(out1)
        guard reader1.startReading() else { return [] }

        var pbOpt: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:]
        ]
        guard CVPixelBufferCreate(kCFAllocatorDefault, outW, outH, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pbOpt) == kCVReturnSuccess,
              let workBuf = pbOpt else {
            reader1.cancelReading()
            return []
        }

        // v14.1: Reuse self.detector instead of loading a duplicate SCRFD Core ML model in RAM!
        let scanDetector = self.detector
        let scanTracker = TargetTracker(targets: targets)
        let scanCam = CameraMotionEstimator()
        let scanStart = Date()
        var rawFrames: [[PreScannedTargetMatch]] = []
        rawFrames.reserveCapacity(totalFrames + 16)
        var prevLuma: [Float] = []
        var lastScanBox: CGRect? = nil
        var lastMoveRatio: CGFloat = 1.0
        var sceneId = 0
        var idx = 0

        while reader1.status == .reading {
            if isCancelled {
                reader1.cancelReading()
                throw PipelineError.cancelled
            }
            guard let sample = out1.copyNextSampleBuffer() else { break }

            // v16.1 Velocity-Adaptive Pass 1 Stride: skip odd frames ONLY when head is calm (move < 5.5%);
            // automatically switches to 100% full-frame scanning during fast head shakes/actions!
            if idx > 1 && (idx & 1) == 1 && lastMoveRatio < 0.006 && !rawFrames.isEmpty && !rawFrames[rawFrames.count - 1].isEmpty { // [v29.2] Scan 100% of frames during any head tilt/turn
                rawFrames.append([])
                idx += 1
                continue
            }

            var frameMatches: [PreScannedTargetMatch] = []
            autoreleasepool {
                guard let srcBuf = CMSampleBufferGetImageBuffer(sample) else { return }
                let ci = CIImage(cvPixelBuffer: srcBuf).oriented(exif)
                let extent = ci.extent
                let shifted = ci.transformed(by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
                let scaled = shifted.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
                self.renderCI(scaled, to: workBuf, bounds: bounds)

                let faces = (try? scanDetector.detectWithAutoRotation(
                    in: workBuf, tracked: true, allowRotation: options.autoRotation, hintBoxes: scanTracker.predictedBoxes, expectedCount: max(1, targets.count)
                )) ?? []

                CVPixelBufferLockBaseAddress(workBuf, .readOnly)
                defer { CVPixelBufferUnlockBaseAddress(workBuf, .readOnly) }
                guard let base = CVPixelBufferGetBaseAddress(workBuf) else { return }
                let bpr = CVPixelBufferGetBytesPerRow(workBuf)
                let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * outH)
                let curLuma = Self.sampleFrameLuma(ptr: UnsafePointer(ptr), outW: outW, outH: outH, bpr: bpr)
                if prevLuma.count == curLuma.count {
                    var mad: Float = 0
                    for i in 0..<curLuma.count { mad += abs(curLuma[i] - prevLuma[i]) }
                    if (mad / Float(curLuma.count)) > 0.48 {
                        sceneId += 1
                        scanTracker.resetAll()
                        scanCam.reset()
                    }
                }
                prevLuma = curLuma

                let p1Cam = scanCam.estimateShift(framePtr: UnsafePointer(ptr), width: outW, height: outH, bpr: bpr)
                let updated = scanTracker.update(
                    faces: faces, dt: nominalDt,
                    frameWidth: outW, frameHeight: outH,
                    framePtr: UnsafePointer(ptr), bpr: bpr,
                    recognizer: recognizer,
                    camDx: p1Cam.dx, camDy: p1Cam.dy
                )
                frameMatches = updated.map { m in
                    PreScannedTargetMatch(
                        targetIndex: m.targetIndex,
                        face: m.face,
                        smoothPoints: m.smoothPoints,
                        coastFade: m.coastFade,
                        isRealDetection: m.isRealDetection,
                        sceneId: sceneId,
                        vx: 0, vy: 0
                    )
                }
            }
            if let firstBox = frameMatches.first?.face.box {
                if let prevB = lastScanBox {
                    let mv = hypot(firstBox.midX - prevB.midX, firstBox.midY - prevB.midY)
                    lastMoveRatio = mv / max(32.0, max(prevB.width, prevB.height))
                } else {
                    lastMoveRatio = 1.0
                }
                lastScanBox = firstBox
            } else {
                lastMoveRatio = 1.0
                lastScanBox = nil
            }
            rawFrames.append(frameMatches)
            idx += 1
            if idx % 6 == 0 || idx == totalFrames {
                let frac = min(0.155, 0.155 * (Double(idx) / Double(max(1, totalFrames))))
                let scanElapsed = max(0.05, Date().timeIntervalSince(scanStart))
                let scanFPS = Double(idx) / scanElapsed
                let scanEta: Double? = idx >= 6 ? (Double(max(0, totalFrames - idx)) / max(0.5, scanFPS)) : nil
                progress(PipelineProgress(fraction: frac, currentFrame: idx, totalFrames: totalFrames, etaSeconds: scanEta, thermalWarning: false, stageLabel: "Đang quét 3D"))
            }
        }

        return TwoPassBidirectionalSmoother.refine(frames: rawFrames, targetCount: targets.count)
    }

    /// v13.3 Pre-Swap Clean Infill: fills occluded regions (hands, mics, cups, dark rims) with luminance-matched
    /// clean face pixels from previous frames BEFORE feeding into HyperSwap so HyperSwap never blurs or distorts!
    private static func applyPreSwapCleanInfill(orig: [Float],
                                                cleanCache: [Float]?,
                                                prevMask: [Float]?,
                                                size: Int,
                                                out: inout [Float]) {
        let plane = size * size
        guard let clean = cleanCache, let pm = prevMask,
              clean.count == plane * 3, pm.count == plane, orig.count == plane * 3 else { return }

        var sumOrig: Float = 0, sumClean: Float = 0, cnt: Float = 0
        for i in stride(from: 0, to: plane, by: 4) {
            if pm[i] > 0.80 {
                sumOrig += 0.299 * orig[i] + 0.587 * orig[plane + i] + 0.114 * orig[2 * plane + i]
                sumClean += 0.299 * clean[i] + 0.587 * clean[plane + i] + 0.114 * clean[2 * plane + i]
                cnt += 1
            }
        }
        guard cnt >= 32, sumClean > 1e-3 else { return }
        let gain = min(1.45, max(0.65, sumOrig / sumClean))

        // v20.0 Expression-Safe Infill: NEVER overwrite live winking/blinking eyes (y: 0.30..0.54)
        // or talking/smiling lips (y: 0.66..0.88) with stale cached open-eye pixels!
        let eyeY0 = Int(Float(size) * 0.30), eyeY1 = Int(Float(size) * 0.54)
        let mouthY0 = Int(Float(size) * 0.66), mouthY1 = Int(Float(size) * 0.88)
        for y in 0..<size {
            if (y >= eyeY0 && y <= eyeY1) || (y >= mouthY0 && y <= mouthY1) { continue }
            let row = y * size
            for x in 0..<size {
                let i = row + x
                let m = pm[i]
                if m < 0.55 {
                    let fillW = min(0.85, (0.55 - m) / 0.55)
                    let invW = 1.0 - fillW
                    out[i]             = orig[i] * invW + min(1.0, clean[i] * gain) * fillW
                    out[plane + i]     = orig[plane + i] * invW + min(1.0, clean[plane + i] * gain) * fillW
                    out[2 * plane + i] = orig[2 * plane + i] * invW + min(1.0, clean[2 * plane + i] * gain) * fillW
                }
            }
        }
    }

    /// [v26.0/v26.2] Extracted temporal EMA for mouthOpenRatio5 (keeps autoreleasepool closure fast to type-check!)
    private static func smoothedMouthOpen(exprRatio: Float, noseToMouth: CGFloat, eyeDist: CGFloat, targetIndex: Int, cache: inout [Int: Float]) -> Float {
        let geom = Float(max(0.0, min(1.0, (noseToMouth / max(1.0, eyeDist) - 0.52) * 3.0)))
        let raw = max(exprRatio, geom)
        let smoothed: Float = cache[targetIndex].map { $0 * 0.78 + raw * 0.22 } ?? raw
        cache[targetIndex] = smoothed
        return smoothed
    }

    /// [v26.1/v26.2] Native 512x512 Temporal Hair Segmenter helper (single-mask variant for detailBoost2x)
    private static func hairMotionDecay(yaw: Double, pitch: Double, prev: (yaw: Double, pitch: Double)?) -> Float {
        guard let p = prev else { return 0.0 }
        let delta = Float(abs(yaw - p.yaw) + abs(pitch - p.pitch))
        return min(0.90, delta / 5.5)
    }

    private static func applyTemporalHair512(enabled: Bool, masker: FaceFusionMasker, orig: [Float], size: Int, targetIndex: Int, cache: inout [Int: [Float]], occMask: inout [Float], motionDecay: Float = 0.0) {
        guard enabled && masker.hasHairSegmenter,
              let hRes = masker.createTemporalHairMask512(origPlanarRGB: orig, size: size, prevHairProb: cache[targetIndex], motionDecay: motionDecay) else { return }
        cache[targetIndex] = hRes.hairProb512
        let n = min(occMask.count, hRes.keepMask.count)
        for i in 0..<n { occMask[i] = min(occMask[i], hRes.keepMask[i]) }
    }

    /// [v26.3] Guarantees true native 512x512 HD warp from 1080p frame for hair_segmenter & compositing
    /// whenever next512 is active — even if RestoreFormer++ enhancer is unavailable or disabled!
    private static func promoteToNative512IfNeeded(
        next512: Bool,
        outSize: inout Int,
        face: inout [Float],
        activeOrig: inout [Float],
        activeMask: inout [Float],
        activeOuterMask: inout [Float],
        activeOccMask: inout [Float],
        activeToFace: inout Similarity,
        smoothPoints: [CGPoint],
        mouthOpenRatio: Float,
        ptr: UnsafePointer<UInt8>,
        outW: Int,
        outH: Int,
        bpr: Int
    ) {
        guard next512 && outSize == 256 else { return }
        guard let to512 = FaceAlign.weightedSimilarity(from: smoothPoints, to: FaceAlign.template(size: 512), mouthOpenRatio: mouthOpenRatio) else { return }
        var face512 = [Float](repeating: 0, count: 512 * 512 * 3)
        ImageOps.upscaleBicubic(src: face, fromSize: 256, toSize: 512, out: &face512)
        var orig512 = [Float](repeating: 0, count: 512 * 512 * 3)
        ImageOps.warpToFace(base: ptr, srcWidth: outW, srcHeight: outH, srcBPR: bpr, dstToSrc: to512.inverse(), size: 512, out: &orig512)
        face = face512
        activeOrig = orig512
        activeToFace = to512
        activeMask = FaceFusionMasker.resizeMask(activeMask, fromSize: 256, toSize: 512)
        activeOuterMask = FaceFusionMasker.resizeMask(activeOuterMask, fromSize: 256, toSize: 512)
        activeOccMask = FaceFusionMasker.resizeMask(activeOccMask, fromSize: 256, toSize: 512)
        outSize = 512
    }

    /// [v26.1/v26.2] Native 512x512 Temporal Hair Segmenter helper (dual-mask variant for main HyperSwap path)
    private static func applyTemporalHair512Dual(enabled: Bool, masker: FaceFusionMasker, orig: [Float], size: Int, targetIndex: Int, cache: inout [Int: [Float]], occCache: inout [Int: [Float]], occMask: inout [Float], activeMask: inout [Float], motionDecay: Float = 0.0) {
        if enabled && masker.hasHairSegmenter,
           let hRes = masker.createTemporalHairMask512(origPlanarRGB: orig, size: size, prevHairProb: cache[targetIndex], motionDecay: motionDecay) {
            cache[targetIndex] = hRes.hairProb512
            let n = min(occMask.count, hRes.keepMask.count)
            for i in 0..<n { occMask[i] = min(occMask[i], hRes.keepMask[i]) }
        }
        // [v26.8] Edge-preserving temporal EMA on combined XSeg+Hair occMask (read-only peek of prevOcc;
        // main pipeline writes prevOccMaskCache once after full occlusion assembly so motion-gated EMA works cleanly!)
        if let prevOcc = occCache[targetIndex], prevOcc.count == occMask.count {
            let adapt = min(0.90, 0.62 + motionDecay * 0.28)
            // [v26.12] Smooth continuous diff ramp (zero 1-frame occlusion popping when turning head or blinking!)
            for i in 0..<occMask.count {
                let c = occMask[i], p = prevOcc[i]
                let diff = abs(c - p)
                let dt = min(max((diff - 0.10) / 0.32, 0.0), 1.0)
                let effAdapt = adapt + (1.0 - adapt) * (dt * dt * (3.0 - 2.0 * dt))
                occMask[i] = c * effAdapt + p * (1.0 - effAdapt)
            }
        }
        let n2 = min(activeMask.count, occMask.count)
        for i in 0..<n2 { activeMask[i] = min(activeMask[i], occMask[i]) }
    }

    private static func updateCleanOrigCache(cache: inout [Int: [Float]],
                                             targetIndex: Int,
                                             orig: [Float],
                                             mask: [Float],
                                             size: Int) {
        let plane = size * size
        guard orig.count == plane * 3, mask.count == plane else { return }
        if var existing = cache[targetIndex], existing.count == plane * 3 {
            for i in 0..<plane where mask[i] > 0.82 {
                existing[i]             = existing[i] * 0.82 + orig[i] * 0.18
                existing[plane + i]     = existing[plane + i] * 0.82 + orig[plane + i] * 0.18
                existing[2 * plane + i] = existing[2 * plane + i] * 0.82 + orig[2 * plane + i] * 0.18
            }
            cache[targetIndex] = existing
        } else {
            cache[targetIndex] = orig
        }
    }

    /// Exact port of LiveFaceCam's `_run_swapper` 2x Pixel Boost:
    /// Splits 512x512 aligned crop into 4 interleaved 256x256 tiles, swaps each with HyperSwap 256, and weaves back to 512x512!
    private static func swapPixelBoost2x(swapper: HyperSwapper, orig512: [Float]) -> ([Float], [Float]?)? {
        let s = 256, big = 512
        let sPlane = s * s, bPlane = big * big
        var outFace = [Float](repeating: 0, count: bPlane * 3)
        var outMask = [Float](repeating: 1.0, count: bPlane)
        var hasMask = false
        var tile = [Float](repeating: 0, count: sPlane * 3)

        for dy in 0..<2 {
            for dx in 0..<2 {
                for c in 0..<3 {
                    let sOff = c * sPlane, bOff = c * bPlane
                    for y in 0..<s {
                        let by = y * 2 + dy
                        for x in 0..<s {
                            tile[sOff + y * s + x] = orig512[bOff + by * big + (x * 2 + dx)]
                        }
                    }
                }
                guard let tileRes = try? swapper.swap(targetPlanarRGB: tile) else {
                    // v12.5 Anti-Flash Fix: NEVER paste raw unswapped `tile` back into 512px output!
                    // Returning nil triggers clean `prevFaceCache` hold so swapped face never flashes back to original.
                    return nil
                }
                let swappedTile = tileRes.face
                let maskTile = tileRes.aiMask
                for c in 0..<3 {
                    let sOff = c * sPlane, bOff = c * bPlane
                    for y in 0..<s {
                        let by = y * 2 + dy
                        for x in 0..<s {
                            outFace[bOff + by * big + (x * 2 + dx)] = swappedTile[sOff + y * s + x]
                        }
                    }
                }
                if let mt = maskTile {
                    hasMask = true
                    for y in 0..<s {
                        let by = y * 2 + dy
                        for x in 0..<s {
                            outMask[by * big + (x * 2 + dx)] = mt[y * s + x]
                        }
                    }
                }
            }
        }
        return (outFace, hasMask ? outMask : nil)
    }

    /// Exact port of LiveFaceCam's `_create_elliptical_mask` (center=0.5, axes=0.44, wide smooth feather).
    private static func liveFaceCamEllipseMask(size: Int) -> [Float] {
        var mask = [Float](repeating: 0, count: size * size)
        let cx = Double(size) * 0.5
        let cy = Double(size) * 0.5
        let rx = Double(size) * 0.44
        let ry = Double(size) * 0.44
        let inner = 0.72
        let outer = 1.00
        for y in 0..<size {
            for x in 0..<size {
                let dx = (Double(x) - cx) / rx
                let dy = (Double(y) - cy) / ry
                let d = (dx * dx + dy * dy).squareRoot()
                let v: Double
                if d <= inner { v = 1.0 }
                else if d >= outer { v = 0.0 }
                else {
                    let t = (d - inner) / (outer - inner)
                    v = 1.0 - (t * t * (3.0 - 2.0 * t))
                }
                mask[y * size + x] = Float(v)
            }
        }
        return mask
    }

    private func checkStorageSpace(for videoURL: URL) throws {
        let attrs = try? FileManager.default.attributesOfItem(atPath: videoURL.path)
        let srcBytes = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
        let values = try? URL(fileURLWithPath: NSTemporaryDirectory()).resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        if let avail = values?.volumeAvailableCapacityForImportantUsage, srcBytes > 0, avail < srcBytes * 3 {
            throw PipelineError.lowStorage
        }
    }

    private func req(_ url: URL?, _ name: String) throws -> URL {
        guard let url = url else { throw ModelError.missing(name) }
        return url
    }

    private func mux(videoURL: URL, original: AVAsset, audioRange: CMTimeRange, outputURL: URL) async throws {
        let comp = AVMutableComposition()
        let videoAsset = AVURLAsset(url: videoURL)
        guard let srcVideo = try await videoAsset.loadTracks(withMediaType: .video).first,
              let vTrack = comp.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid) else {
            throw PipelineError.exportFailed
        }
        let vDur = try await videoAsset.load(.duration)
        try vTrack.insertTimeRange(CMTimeRange(start: .zero, duration: vDur), of: srcVideo, at: .zero)

        if let srcAudio = try await original.loadTracks(withMediaType: .audio).first,
           let aTrack = comp.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid) {
            let useDur = CMTimeCompare(audioRange.duration, vDur) < 0 ? audioRange.duration : vDur
            try? aTrack.insertTimeRange(CMTimeRange(start: audioRange.start, duration: useDur), of: srcAudio, at: .zero)
        }

        // v14.1 Bulletproof 3-tier audio mux:
        // Tier 1: Fast passthrough to .mp4 (zero re-encode)
        // Tier 2: Re-encode audio/container via HighestQuality if iPhone .mov uses LPCM/ALAC/Spatial audio incompatible with .mp4 passthrough
        // Tier 3: Never discard a finished swap at 98% — copy swapped video track cleanly if audio track is unexportable
        func runExport(preset: String) async -> Bool {
            try? FileManager.default.removeItem(at: outputURL)
            guard let export = AVAssetExportSession(asset: comp, presetName: preset) else { return false }
            export.outputURL = outputURL
            export.outputFileType = .mp4
            export.shouldOptimizeForNetworkUse = true
            return await withCheckedContinuation { (cont: CheckedContinuation<Bool, Never>) in
                export.exportAsynchronously {
                    cont.resume(returning: export.status == .completed)
                }
            }
        }

        if await runExport(preset: AVAssetExportPresetPassthrough) { return }
        if await runExport(preset: AVAssetExportPresetHighestQuality) { return }
        try? FileManager.default.removeItem(at: outputURL)
        try FileManager.default.copyItem(at: videoURL, to: outputURL)
    }


    /// FaceFusion Face Debugger overlay: draws cyan bounding box + bright green 5-point landmarks directly on frame.
    static func drawDebugOverlay(frame ptr: UnsafeMutablePointer<UInt8>,
                                 width: Int, height: Int, bpr: Int,
                                 box: CGRect, points: [CGPoint]) {
        func putPx(_ x: Int, _ y: Int, _ r: UInt8, _ g: UInt8, _ b: UInt8) {
            guard x >= 0, y >= 0, x < width, y < height else { return }
            let p = y * bpr + x * 4
            ptr[p] = b; ptr[p + 1] = g; ptr[p + 2] = r
        }
        let x0 = max(0, Int(box.minX)), y0 = max(0, Int(box.minY))
        let x1 = min(width - 1, Int(box.maxX)), y1 = min(height - 1, Int(box.maxY))
        for t in 0..<2 {
            for x in x0...x1 { putPx(x, y0 + t, 0, 235, 255); putPx(x, y1 - t, 0, 235, 255) }
            for y in y0...y1 { putPx(x0 + t, y, 0, 235, 255); putPx(x1 - t, y, 0, 235, 255) }
        }
        for pt in points {
            let cx = Int(pt.x.rounded()), cy = Int(pt.y.rounded())
            for dy in -3...3 { for dx in -3...3 { if dx * dx + dy * dy <= 9 { putPx(cx + dx, cy + dy, 40, 255, 110) } } }
        }
    }

    static func exifOrientation(_ t: CGAffineTransform) -> CGImagePropertyOrientation {
        let eps: CGFloat = 0.01
        func eq(_ a: CGFloat, _ b: CGFloat) -> Bool { abs(a - b) < eps }
        if eq(t.a, 1) && eq(t.b, 0) && eq(t.c, 0) && eq(t.d, 1) { return .up }
        if eq(t.a, 0) && eq(t.b, 1) && eq(t.c, -1) && eq(t.d, 0) { return .right }
        if eq(t.a, 0) && eq(t.b, -1) && eq(t.c, 1) && eq(t.d, 0) { return .left }
        if eq(t.a, -1) && eq(t.b, 0) && eq(t.c, 0) && eq(t.d, -1) { return .down }
        if eq(t.a, -1) && eq(t.b, 0) && eq(t.c, 0) && eq(t.d, 1) { return .upMirrored }
        if eq(t.a, 1) && eq(t.b, 0) && eq(t.c, 0) && eq(t.d, -1) { return .downMirrored }
        if eq(t.a, 0) && eq(t.b, -1) && eq(t.c, -1) && eq(t.d, 0) { return .leftMirrored }
        if eq(t.a, 0) && eq(t.b, 1) && eq(t.c, 1) && eq(t.d, 0) { return .rightMirrored }
        return .up
    }
}
