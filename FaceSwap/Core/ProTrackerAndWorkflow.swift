import Foundation
import UIKit
import CoreGraphics
import CoreVideo
import CoreImage
import Vision
import AVFoundation

// MARK: - [18] Per-Scene Video Markers (Keyframes)

struct SceneMarker: Identifiable, Equatable {
    let id = UUID()
    var timeSeconds: Double
    var label: String
    var brightness: Float
    var warmth: Float
    var blendStrength: Double
    var restoreEyesBlend: Float
}

struct VideoIssueReport {
    let totalSampled: Int
    let missedTimestamps: [Double]
    var summary: String {
        if missedTimestamps.isEmpty {
            return "Quét ổn định: 100% khung kiểm tra đều bám mặt tốt ✔"
        }
        let secs = missedTimestamps.prefix(5).map { String(format: "%.1fs", $0) }.joined(separator: ", ")
        return "Cảnh báo hụt mặt tại \(missedTimestamps.count) mốc (\(secs)) — nên bật Auto Rotation."
    }
}

// MARK: - [19] ByteTrack-Style 2D Constant-Velocity Kalman Box Predictor

final class KalmanBox2D {
    private var cx: CGFloat = 0
    private var cy: CGFloat = 0
    private var w: CGFloat = 0
    private var h: CGFloat = 0
    private var vx: CGFloat = 0
    private var vy: CGFloat = 0
    private var lastObsX: CGFloat = 0
    private var lastObsY: CGFloat = 0
    private var initialized = false

    func reset() { initialized = false; vx = 0; vy = 0; lastObsX = 0; lastObsY = 0 }

    /// v9.5 BoT-SORT Camera Motion Compensation (CMC): shifts tracked state by global camera pan/tilt.
    func applyCameraShift(dx: CGFloat, dy: CGFloat) {
        guard initialized else { return }
        cx += dx; cy += dy
        lastObsX += dx; lastObsY += dy
    }

    func predict() -> CGRect? {
        guard initialized else { return nil }
        cx += vx * 0.85
        cy += vy * 0.85
        vx *= 0.82
        vy *= 0.82
        return CGRect(x: cx - w * 0.5, y: cy - h * 0.5, width: w, height: h)
    }

    /// Returns instantaneous head velocity `(vx, vy)` in frame pixels/frame (for [01] Motion Blur!).
    var velocity: (vx: CGFloat, vy: CGFloat) { (vx, vy) }

    /// v9.5 OC-SORT Observation-Centric Virtual Trajectory Re-Acquisition:
    /// Fixes accumulated Kalman velocity drift after multi-frame occlusion/non-linear turns!
    func reacquire(box: CGRect, missedFrames: Int) -> CGRect {
        guard initialized, missedFrames > 0 else { return update(box: box) }
        let ncx = box.midX, ncy = box.midY
        let span = CGFloat(max(1, missedFrames + 1))
        // Compute true observation-centric velocity along virtual trajectory from last real observation
        vx = (ncx - lastObsX) / span
        vy = (ncy - lastObsY) / span
        cx = ncx; cy = ncy
        w = w * 0.30 + box.width * 0.70
        h = h * 0.30 + box.height * 0.70
        lastObsX = ncx; lastObsY = ncy
        return CGRect(x: cx - w * 0.5, y: cy - h * 0.5, width: w, height: h)
    }

    func update(box: CGRect) -> CGRect {
        if !initialized {
            cx = box.midX; cy = box.midY; w = box.width; h = box.height
            lastObsX = cx; lastObsY = cy
            vx = 0; vy = 0; initialized = true
            return box
        }
        let ncx = box.midX, ncy = box.midY
        vx = vx * 0.55 + (ncx - cx) * 0.45
        vy = vy * 0.55 + (ncy - cy) * 0.45
        cx = cx * 0.25 + ncx * 0.75
        cy = cy * 0.25 + ncy * 0.75
        w  = w  * 0.35 + box.width * 0.65
        h  = h  * 0.35 + box.height * 0.65
        lastObsX = ncx; lastObsY = ncy
        return CGRect(x: cx - w * 0.5, y: cy - h * 0.5, width: w, height: h)
    }
}

// MARK: - [v9.5] Exact Hungarian (Kuhn-Munkres) Optimal Global Assignment for Multi-Face Tracking

enum HungarianMatcher {
    /// Solves the global minimum-cost bipartite assignment between `rows` (targets) and `cols` (detected faces).
    /// Returns array of `(row, col)` pairs that globally minimize total cost (eliminates multi-face ID switching!).
    static func solve(costMatrix: [[Float]]) -> [(row: Int, col: Int)] {
        let numRows = costMatrix.count
        guard numRows > 0 else { return [] }
        let numCols = costMatrix[0].count
        guard numCols > 0 else { return [] }

        let dim = max(numRows, numCols)
        let padVal: Float = 1e4
        var a = [[Float]](repeating: [Float](repeating: padVal, count: dim + 1), count: dim + 1)
        for i in 0..<numRows {
            for j in 0..<numCols {
                a[i + 1][j + 1] = costMatrix[i][j]
            }
        }

        var u = [Float](repeating: 0, count: dim + 1)
        var v = [Float](repeating: 0, count: dim + 1)
        var p = [Int](repeating: 0, count: dim + 1)
        var way = [Int](repeating: 0, count: dim + 1)

        for i in 1...dim {
            p[0] = i
            var j0 = 0
            var minv = [Float](repeating: Float.greatestFiniteMagnitude, count: dim + 1)
            var used = [Bool](repeating: false, count: dim + 1)
            repeat {
                used[j0] = true
                let i0 = p[j0]
                var delta = Float.greatestFiniteMagnitude
                var j1 = 0
                for j in 1...dim where !used[j] {
                    let cur = a[i0][j] - u[i0] - v[j]
                    if cur < minv[j] {
                        minv[j] = cur
                        way[j] = j0
                    }
                    if minv[j] < delta {
                        delta = minv[j]
                        j1 = j
                    }
                }
                for j in 0...dim {
                    if used[j] {
                        u[p[j]] += delta
                        v[j] -= delta
                    } else {
                        minv[j] -= delta
                    }
                }
                j0 = j1
            } while p[j0] != 0

            repeat {
                let j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
            } while j0 != 0
        }

        var pairs: [(row: Int, col: Int)] = []
        for j in 1...dim {
            let r = p[j] - 1
            let c = j - 1
            if r >= 0 && r < numRows && c >= 0 && c < numCols {
                pairs.append((row: r, col: c))
            }
        }
        return pairs
    }
}

// MARK: - [v9.5] BoT-SORT Camera Motion Compensation (CMC) Global Pan/Tilt Estimator

final class CameraMotionEstimator {
    private let gridW = 32
    private let gridH = 18
    private var prevGrid: [Float] = []

    func reset() { prevGrid.removeAll() }

    /// Estimates global background camera pan/tilt `(dx, dy)` in full-frame pixels via coarse 32x18 block matching.
    func estimateShift(framePtr: UnsafePointer<UInt8>, width: Int, height: Int, bpr: Int) -> (dx: CGFloat, dy: CGFloat) {
        var cur = [Float](repeating: 0, count: gridW * gridH)
        let sx = max(1, width / gridW)
        let sy = max(1, height / gridH)
        for gy in 0..<gridH {
            let py = min(height - 1, gy * sy + sy / 2)
            let row = py * bpr
            for gx in 0..<gridW {
                let px = min(width - 1, gx * sx + sx / 2) * 4
                cur[gy * gridW + gx] = (0.114 * Float(framePtr[row + px]) + 0.587 * Float(framePtr[row + px + 1]) + 0.299 * Float(framePtr[row + px + 2])) / 255.0
            }
        }
        defer { prevGrid = cur }
        guard prevGrid.count == cur.count else { return (0, 0) }

        var bestSAD: Float = 1e9
        var bestDx = 0, bestDy = 0
        // Search +-2 grid cells (~+-6% of frame width/height) using outer border + upper background cells
        for dy in -2...2 {
            for dx in -2...2 {
                var sad: Float = 0
                var cnt = 0
                for gy in 2..<(gridH - 2) {
                    for gx in 2..<(gridW - 2) {
                        // Prioritize background border ring (ignore center subject region)
                        let isBorder = (gy < 5 || gy > gridH - 5 || gx < 6 || gx > gridW - 6)
                        if !isBorder { continue }
                        let v1 = cur[gy * gridW + gx]
                        let v0 = prevGrid[(gy - dy) * gridW + (gx - dx)]
                        sad += abs(v1 - v0)
                        cnt += 1
                    }
                }
                if cnt > 0 {
                    let avg = sad / Float(cnt)
                    if avg < bestSAD {
                        bestSAD = avg
                        bestDx = dx
                        bestDy = dy
                    }
                }
            }
        }
        // Only apply CMC if background match is confident (not a scene cut)
        guard bestSAD < 0.14 else { return (0, 0) }
        return (CGFloat(bestDx * sx), CGFloat(bestDy * sy))
    }
}

// MARK: - [12] Auto Rotation Detector Extension (Handles 90 / 180 / 270 degree tilted/lying faces!)

extension FaceDetector {
    private static let sharedDiagGPUContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
    private static let sharedDiagCPUContext = CIContext(options: [.useSoftwareRenderer: true, .cacheIntermediates: false])
    /// Automatically retries Vision face detection at 90°, 270°, and 180° when upright detection finds 0 faces
    /// (e.g., actor lying down, leaning sideways, or upside down), mapping all points back to upright coordinates!
    func detectWithAutoRotation(in pixelBuffer: CVPixelBuffer,
                                tracked: Bool,
                                allowRotation: Bool,
                                hintBoxes: [CGRect] = [],
                                expectedCount: Int = 1) throws -> [DetectedFace] {
        let upright = tracked ? (try detectTracked(in: pixelBuffer, hintBoxes: hintBoxes, expectedCount: expectedCount)) : (try detect(in: pixelBuffer, deepSmallFaceScan: true))
        if !upright.isEmpty || !allowRotation { return upright }

        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let orientations: [(CGImagePropertyOrientation, Int)] = [(.right, 90), (.left, 270), (.down, 180)]
        let req = VNDetectFaceLandmarksRequest()
        req.revision = VNDetectFaceLandmarksRequestRevision3

        for (ori, deg) in orientations {
            try? BackgroundRenderManager.shared.runWithGPUCheck(
                gpu: {
                    req.usesCPUOnly = false
                    let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: ori, options: [:])
                    try handler.perform([req])
                },
                cpu: {
                    req.usesCPUOnly = true
                    let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: ori, options: [:])
                    try handler.perform([req])
                }
            )
            guard let results = req.results, !results.isEmpty else { continue }
            let rw = (deg == 90 || deg == 270) ? h : w
            let rh = (deg == 90 || deg == 270) ? w : h

            func unrotate(_ p: CGPoint) -> CGPoint {
                switch deg {
                case 90:  return CGPoint(x: p.y, y: CGFloat(h) - p.x)
                case 270: return CGPoint(x: CGFloat(w) - p.y, y: p.x)
                default:  return CGPoint(x: CGFloat(w) - p.x, y: CGFloat(h) - p.y)
                }
            }

            var mapped: [DetectedFace] = []
            for obs in results {
                guard let lm = obs.landmarks else { continue }
                let b = obs.boundingBox
                func px(_ np: CGPoint) -> CGPoint {
                    CGPoint(x: (b.origin.x + np.x * b.width) * CGFloat(rw),
                            y: (1.0 - (b.origin.y + np.y * b.height)) * CGFloat(rh))
                }
                func cent(_ r: VNFaceLandmarkRegion2D?) -> CGPoint? {
                    guard let r, r.pointCount > 0 else { return nil }
                    var sx: CGFloat = 0, sy: CGFloat = 0
                    for p in r.normalizedPoints { sx += p.x; sy += p.y }
                    return unrotate(px(CGPoint(x: sx / CGFloat(r.pointCount), y: sy / CGFloat(r.pointCount))))
                }
                guard let eL = cent(lm.leftPupil) ?? cent(lm.leftEye),
                      let eR = cent(lm.rightPupil) ?? cent(lm.rightEye),
                      let nose = cent(lm.nose) else { continue }
                let dx = eR.x - eL.x, dy = eR.y - eL.y
                let eyeMidX = (eL.x + eR.x) * 0.5, eyeMidY = (eL.y + eR.y) * 0.5
                let mMidX = eyeMidX + (nose.x - eyeMidX) * 1.95
                let mMidY = eyeMidY + (nose.y - eyeMidY) * 1.95
                let mL = CGPoint(x: mMidX - dx * 0.42, y: mMidY - dy * 0.42)
                let mR = CGPoint(x: mMidX + dx * 0.42, y: mMidY + dy * 0.42)

                let c0 = unrotate(CGPoint(x: b.minX * CGFloat(rw), y: (1 - b.maxY) * CGFloat(rh)))
                let c1 = unrotate(CGPoint(x: b.maxX * CGFloat(rw), y: (1 - b.minY) * CGFloat(rh)))
                let rect = CGRect(x: min(c0.x, c1.x), y: min(c0.y, c1.y), width: abs(c1.x - c0.x), height: abs(c1.y - c0.y))
                let rotContour = (lm.faceContour?.normalizedPoints ?? []).map { unrotate(px($0)) }
                let rotInnerMouth = (lm.innerLips?.normalizedPoints ?? []).map { unrotate(px($0)) }
                let rotLeftEye = (lm.leftEye?.normalizedPoints ?? []).map { unrotate(px($0)) }
                let rotRightEye = (lm.rightEye?.normalizedPoints ?? []).map { unrotate(px($0)) }
                mapped.append(DetectedFace(
                    box: rect,
                    points: [eL, eR, nose, mL, mR],
                    contourPoints: rotContour,
                    innerMouthPoints: rotInnerMouth,
                    leftEyePoints: rotLeftEye,
                    rightEyePoints: rotRightEye,
                    expression: .neutral,
                    geometry: .neutral,
                    score: obs.confidence,
                    yawDeg: 0,
                    pitchDeg: 0
                ))
            }
            if !mapped.isEmpty { return mapped }
        }

        // v11.0: +-45 degree diagonal roll rescue (closes Apple Vision's 40-65 deg diagonal blind spot for full 360 deg coverage!)
        let diagAngles: [Double] = [45.0, -45.0]
        let maxSide: CGFloat = 540.0
        let sc = min(1.0, maxSide / CGFloat(max(w, h)))
        let sw = max(32, Int((CGFloat(w) * sc).rounded()))
        let sh = max(32, Int((CGFloat(h) * sc).rounded()))
        let diagSide = Int(ceil(hypot(Double(sw), Double(sh))))
        let cx = CGFloat(sw) * 0.5, cy = CGFloat(sh) * 0.5
        let dcx = CGFloat(diagSide) * 0.5, dcy = CGFloat(diagSide) * 0.5
        let baseCI = CIImage(cvPixelBuffer: pixelBuffer).transformed(by: CGAffineTransform(scaleX: sc, y: sc))
        let diagRect = CGRect(x: 0, y: 0, width: diagSide, height: diagSide)

        for deg in diagAngles {
            let rad = CGFloat(deg * .pi / 180.0)
            // Rotate around image center into a square canvas of size diagSide x diagSide
            let t1 = CGAffineTransform(translationX: -cx, y: -cy)
            let t2 = CGAffineTransform(rotationAngle: rad)
            let t3 = CGAffineTransform(translationX: dcx, y: dcy)
            let rotCI = baseCI.transformed(by: t1.concatenating(t2).concatenating(t3))
            let bg = CIImage(color: .black).cropped(to: diagRect)
            let composed = rotCI.composited(over: bg)
            guard let cg = BackgroundRenderManager.shared.runWithGPUCheck(
                gpu: { Self.sharedDiagGPUContext.createCGImage(composed, from: diagRect) },
                cpu: { Self.sharedDiagCPUContext.createCGImage(composed, from: diagRect) }
            ) else { continue }

            let dReq = VNDetectFaceLandmarksRequest()
            dReq.revision = VNDetectFaceLandmarksRequestRevision3
            try? BackgroundRenderManager.shared.runWithGPUCheck(
                gpu: {
                    dReq.usesCPUOnly = false
                    let dHandler = VNImageRequestHandler(cgImage: cg, orientation: .up, options: [:])
                    try dHandler.perform([dReq])
                },
                cpu: {
                    dReq.usesCPUOnly = true
                    let dHandler = VNImageRequestHandler(cgImage: cg, orientation: .up, options: [:])
                    try dHandler.perform([dReq])
                }
            )
            guard let dResults = dReq.results, !dResults.isEmpty else { continue }

            let cosA = cos(rad), sinA = sin(rad)
            let invSc = 1.0 / sc
            // Inverse map top-left pixel in rotated canvas -> top-left pixel in original frame
            func unrotDiag(_ p: CGPoint) -> CGPoint {
                // Convert top-left to CI bottom-left, invert rotation around center, convert back to top-left
                let bx = p.x - dcx
                let by = (CGFloat(diagSide) - p.y) - dcy
                let ox = bx * cosA + by * sinA + cx
                let oyBL = -bx * sinA + by * cosA + cy
                let oyTL = CGFloat(sh) - oyBL
                return CGPoint(x: ox * invSc, y: oyTL * invSc)
            }

            var diagMapped: [DetectedFace] = []
            for obs in dResults {
                guard let lm = obs.landmarks else { continue }
                let b = obs.boundingBox
                func px(_ np: CGPoint) -> CGPoint {
                    CGPoint(x: (b.origin.x + np.x * b.width) * CGFloat(diagSide),
                            y: (1.0 - (b.origin.y + np.y * b.height)) * CGFloat(diagSide))
                }
                func cent(_ r: VNFaceLandmarkRegion2D?) -> CGPoint? {
                    guard let r, r.pointCount > 0 else { return nil }
                    var sx: CGFloat = 0, sy: CGFloat = 0
                    for p in r.normalizedPoints { sx += p.x; sy += p.y }
                    return unrotDiag(px(CGPoint(x: sx / CGFloat(r.pointCount), y: sy / CGFloat(r.pointCount))))
                }
                guard let eL = cent(lm.leftPupil) ?? cent(lm.leftEye),
                      let eR = cent(lm.rightPupil) ?? cent(lm.rightEye),
                      let nose = cent(lm.nose) else { continue }
                let dx = eR.x - eL.x, dy = eR.y - eL.y
                let eyeMidX = (eL.x + eR.x) * 0.5, eyeMidY = (eL.y + eR.y) * 0.5
                let mMidX = eyeMidX + (nose.x - eyeMidX) * 1.95
                let mMidY = eyeMidY + (nose.y - eyeMidY) * 1.95
                let mL = CGPoint(x: mMidX - dx * 0.42, y: mMidY - dy * 0.42)
                let mR = CGPoint(x: mMidX + dx * 0.42, y: mMidY + dy * 0.42)

                let corners = [
                    unrotDiag(CGPoint(x: b.minX * CGFloat(diagSide), y: (1 - b.maxY) * CGFloat(diagSide))),
                    unrotDiag(CGPoint(x: b.maxX * CGFloat(diagSide), y: (1 - b.maxY) * CGFloat(diagSide))),
                    unrotDiag(CGPoint(x: b.minX * CGFloat(diagSide), y: (1 - b.minY) * CGFloat(diagSide))),
                    unrotDiag(CGPoint(x: b.maxX * CGFloat(diagSide), y: (1 - b.minY) * CGFloat(diagSide)))
                ]
                let minX = corners.map(\.x).min() ?? 0, maxX = corners.map(\.x).max() ?? 0
                let minY = corners.map(\.y).min() ?? 0, maxY = corners.map(\.y).max() ?? 0
                let rect = CGRect(x: minX, y: minY, width: max(12, maxX - minX), height: max(12, maxY - minY))
                diagMapped.append(DetectedFace(
                    box: rect,
                    points: [eL, eR, nose, mL, mR],
                    contourPoints: (lm.faceContour?.normalizedPoints ?? []).map { unrotDiag(px($0)) },
                    innerMouthPoints: (lm.innerLips?.normalizedPoints ?? []).map { unrotDiag(px($0)) },
                    leftEyePoints: (lm.leftEye?.normalizedPoints ?? []).map { unrotDiag(px($0)) },
                    rightEyePoints: (lm.rightEye?.normalizedPoints ?? []).map { unrotDiag(px($0)) },
                    expression: .neutral,
                    geometry: .neutral,
                    score: obs.confidence,
                    yawDeg: (obs.yaw?.doubleValue ?? 0) * 180.0 / .pi,
                    pitchDeg: (obs.pitch?.doubleValue ?? 0) * 180.0 / .pi
                ))
            }
            if !diagMapped.isEmpty { return diagMapped }
        }
        return []
    }
}

// MARK: - [14] Closed-Loop Identity Anchor Scorer

enum IdentityAnchorVerifier {
    /// Scores swapped face identity similarity against reference embedding using ArcFace.
    /// Returns cosine similarity in [-1...1].
    static func scoreIdentity(swappedPlanarRGB: [Float], size: Int, referenceEmb: [Float], recognizer: ArcFace?) -> Float? {
        guard let rec = recognizer, referenceEmb.count == 512 else { return nil }
        var crop112 = swappedPlanarRGB
        if size != ArcFace.inputSize {
            ImageOps.upscaleBicubic(src: swappedPlanarRGB, fromSize: size, toSize: ArcFace.inputSize, out: &crop112)
        }
        guard let emb = try? rec.embedding(planarRGB: crop112) else { return nil }
        return MLUtil.cosine(emb, referenceEmb)
    }
}


// MARK: - [v9.4] Two-Pass Bidirectional Zero-Phase Trajectory Smoother & Gap Bridger

struct PreScannedTargetMatch {
    let targetIndex: Int
    var face: DetectedFace
    var smoothPoints: [CGPoint]
    var coastFade: Double
    let isRealDetection: Bool
    let sceneId: Int
    var vx: CGFloat
    var vy: CGFloat
}

enum TwoPassBidirectionalSmoother {
    /// Bridges missed-detection gaps bidirectionally (using BOTH past & future frames inside the same scene)
    /// and applies a symmetric 5-frame Zero-Phase Gaussian/Savitzky-Golay filter to landmarks, pose, and scale
    /// -> ZERO phase lag + ZERO micro-jitter + ZERO on/off face flashing!
    static func refine(frames: [[PreScannedTargetMatch]], targetCount: Int) -> [[PreScannedTargetMatch]] {
        let n = frames.count
        guard n >= 3, targetCount > 0 else { return frames }

        var output = [[PreScannedTargetMatch]](repeating: [], count: n)

        for t in 0..<targetCount {
            var track = [PreScannedTargetMatch?](repeating: nil, count: n)
            for f in 0..<n {
                if let m = frames[f].first(where: { $0.targetIndex == t }) {
                    track[f] = m
                }
            }

            // Step 1: Bidirectional Gap Interpolation (bridges up to 20-frame gaps inside the same sceneId!)
            var f = 0
            while f < n {
                let isAnchor = (track[f]?.isRealDetection == true)
                if !isAnchor {
                    let gapStart = f
                    while f < n && (track[f]?.isRealDetection != true) { f += 1 }
                    let gapEnd = f - 1
                    let leftIdx = gapStart - 1
                    let rightIdx = f
                    if leftIdx >= 0, rightIdx < n,
                       let L = track[leftIdx], let R = track[rightIdx],
                       L.smoothPoints.count == R.smoothPoints.count {
                        let gapLen = rightIdx - leftIdx
                        let sameScene = (L.sceneId == R.sceneId)
                        let flashBridge = (!sameScene && gapLen <= 12 &&
                                           hypot(L.face.center.x - R.face.center.x, L.face.center.y - R.face.center.y) < max(L.face.box.width, L.face.box.height) * 1.1)
                        if (sameScene && gapLen <= 10) || flashBridge { // [v29.2] Cap blind Pass-1 bridging at 10 frames so longer gaps trigger live Pass-2 face detection (prevents 30px face drift!)
                        // v19.8 Catmull-Rom Cubic Spline for curved nodding/dancing gaps (3..24 frames)
                        // Follows curved head arcs smoothly without cutting corners or detaching from the skull!
                        let p0Anchor: PreScannedTargetMatch = {
                            let prevI = leftIdx - 1
                            if prevI >= 0, let p0 = track[prevI], p0.sceneId == L.sceneId, p0.smoothPoints.count == L.smoothPoints.count {
                                return p0
                            }
                            return L
                        }()
                        let p3Anchor: PreScannedTargetMatch = {
                            let nextI = rightIdx + 1
                            if nextI < n, let p3 = track[nextI], p3.sceneId == R.sceneId, p3.smoothPoints.count == R.smoothPoints.count {
                                return p3
                            }
                            return R
                        }()
                        let useSpline = (gapLen >= 3 && gapLen <= 24)
                        @inline(__always)
                        func catmull(_ p0: CGFloat, _ p1: CGFloat, _ p2: CGFloat, _ p3: CGFloat, _ t: CGFloat) -> CGFloat {
                            let t2 = t * t
                            let t3 = t2 * t
                            let v = 0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
                            let lo = min(p1, p2) - abs(p2 - p1) * 0.25
                            let hi = max(p1, p2) + abs(p2 - p1) * 0.25
                            return min(max(v, lo), hi)
                        }

                        let span = Double(rightIdx - leftIdx)
                        for k in gapStart...gapEnd {
                            let u = Double(k - leftIdx) / span
                            let s = (gapLen <= 4) ? CGFloat(u) : CGFloat(u * u * (3.0 - 2.0 * u))
                            let invS = 1.0 - s
                            let tf = CGFloat(u)
                            let interpPts: [CGPoint]
                            if useSpline {
                                interpPts = (0..<L.smoothPoints.count).map { pi in
                                    CGPoint(
                                        x: catmull(p0Anchor.smoothPoints[pi].x, L.smoothPoints[pi].x, R.smoothPoints[pi].x, p3Anchor.smoothPoints[pi].x, tf),
                                        y: catmull(p0Anchor.smoothPoints[pi].y, L.smoothPoints[pi].y, R.smoothPoints[pi].y, p3Anchor.smoothPoints[pi].y, tf)
                                    )
                                }
                            } else {
                                interpPts = zip(L.smoothPoints, R.smoothPoints).map { a, b in
                                    CGPoint(x: a.x * invS + b.x * s, y: a.y * invS + b.y * s)
                                }
                            }
                            let interpBox = CGRect(
                                x: useSpline ? catmull(p0Anchor.face.box.origin.x, L.face.box.origin.x, R.face.box.origin.x, p3Anchor.face.box.origin.x, tf) : (L.face.box.origin.x * invS + R.face.box.origin.x * s),
                                y: useSpline ? catmull(p0Anchor.face.box.origin.y, L.face.box.origin.y, R.face.box.origin.y, p3Anchor.face.box.origin.y, tf) : (L.face.box.origin.y * invS + R.face.box.origin.y * s),
                                width: L.face.box.width * invS + R.face.box.width * s,
                                height: L.face.box.height * invS + R.face.box.height * s
                            )
                            let ref = (u < 0.5) ? L.face : R.face
                            let dx = interpBox.midX - ref.box.midX
                            let dy = interpBox.midY - ref.box.midY
                            let shift: (CGPoint) -> CGPoint = { CGPoint(x: $0.x + dx, y: $0.y + dy) }
                            let bridgedFace = DetectedFace(
                                box: interpBox,
                                points: interpPts,
                                contourPoints: ref.contourPoints.map(shift),
                                innerMouthPoints: ref.innerMouthPoints.map(shift),
                                leftEyePoints: ref.leftEyePoints.map(shift),
                                rightEyePoints: ref.rightEyePoints.map(shift),
                                expression: ref.expression,
                                geometry: ref.geometry,
                                score: ref.score,
                                yawDeg: L.face.yawDeg * Double(invS) + R.face.yawDeg * Double(s),
                                pitchDeg: L.face.pitchDeg * Double(invS) + R.face.pitchDeg * Double(s)
                            )
                            track[k] = PreScannedTargetMatch(
                                targetIndex: t,
                                face: bridgedFace,
                                smoothPoints: interpPts,
                                coastFade: 1.0,
                                isRealDetection: false,
                                sceneId: L.sceneId,
                                vx: 0, vy: 0
                            )
                        }
                        }
                    }
                } else {
                    f += 1
                }
            }

            // Step 1b (v9.8): Auto Scene-Chunk Edge Hold (bridges blurred first/last 10 frames of each scene chunk!)
            var firstReal = -1
            for i in 0..<n {
                if track[i]?.isRealDetection == true { firstReal = i; break }
            }
            // v15.0 Anti-Ghost Fix: NEVER freeze a stale face for 30 frames at video start/end when the head moves!
            // Only hold <= 3 frames (0.1s) with gentle fade so fast turns never stamp a detached ghost face on cheek/neck.
            if firstReal > 0 && firstReal <= 3, let anchor = track[firstReal] {
                for k in 0..<firstReal where track[k] == nil {
                    let dist = firstReal - k
                    track[k] = PreScannedTargetMatch(
                        targetIndex: t, face: anchor.face, smoothPoints: anchor.smoothPoints,
                        coastFade: max(0.35, 1.0 - Double(dist) * 0.22), isRealDetection: false, sceneId: anchor.sceneId, vx: 0, vy: 0
                    )
                }
            }
            var lastReal = -1
            for i in stride(from: n - 1, through: 0, by: -1) {
                if track[i]?.isRealDetection == true { lastReal = i; break }
            }
            if lastReal >= 0 && (n - 1 - lastReal) > 0 && (n - 1 - lastReal) <= 3, let anchor = track[lastReal] {
                for k in (lastReal + 1)..<n where track[k] == nil {
                    let dist = k - lastReal
                    track[k] = PreScannedTargetMatch(
                        targetIndex: t, face: anchor.face, smoothPoints: anchor.smoothPoints,
                        coastFade: max(0.35, 1.0 - Double(dist) * 0.22), isRealDetection: false, sceneId: anchor.sceneId, vx: 0, vy: 0
                    )
                }
            }

            // Step 2a (v12.3): Hampel Temporal Median Outlier Gate per Landmark!
            // Eliminates single-frame landmark spikes caused by glasses rims, sunglasses, hair clips, masks, or mics.
            var despiked = track
            for i in 0..<n {
                guard var cur = track[i], cur.smoothPoints.count == 5 else { continue }
                let sid = cur.sceneId
                let faceScale = max(24.0, max(cur.face.box.width, cur.face.box.height))
                var fixedPts = cur.smoothPoints
                for p in 0..<5 {
                    var xs: [CGFloat] = []
                    var ys: [CGFloat] = []
                    for off in -2...2 {
                        let j = i + off
                        guard j >= 0, j < n, let nb = track[j], nb.sceneId == sid, nb.smoothPoints.count == 5 else { continue }
                        let dCenter = hypot(nb.face.center.x - cur.face.center.x, nb.face.center.y - cur.face.center.y)
                        if off != 0 && dCenter > faceScale * CGFloat(abs(off)) * 0.55 { continue }
                        xs.append(nb.smoothPoints[p].x)
                        ys.append(nb.smoothPoints[p].y)
                    }
                    if xs.count >= 3 {
                        xs.sort(); ys.sort()
                        let medX = xs[xs.count / 2]
                        let medY = ys[ys.count / 2]
                        let dev = hypot(fixedPts[p].x - medX, fixedPts[p].y - medY)
                        var devs = zip(xs, ys).map { hypot($0 - medX, $1 - medY) }
                        devs.sort()
                        let mad = devs[devs.count / 2]
                        let spikeThresh = max(faceScale * 0.012, mad * 2.6)
                        if dev > spikeThresh {
                            // Pull occluded impulse spike strongly back to temporal median
                            fixedPts[p] = CGPoint(x: medX * 0.82 + fixedPts[p].x * 0.18,
                                                  y: medY * 0.82 + fixedPts[p].y * 0.18)
                        }
                    }
                }
                cur.smoothPoints = fixedPts
                despiked[i] = cur
            }

            // Step 2b (v20.7): Velocity-Adaptive One-Euro 7-Frame Anti-Jitter + Zero-Lag Savitzky-Golay
            // - Static/slow head (velocity < 0.008 * faceScale): 7-frame zero-phase Gaussian crushes ±1px SCRFD nose/lip/eye jitter
            // - Medium/fast head rotation: 2nd-order Savitzky-Golay [-3, 12, 17, 12, -3]/35 tracks curve with ZERO rubber-band lag!
            let gaussK: [CGFloat] = [0.10, 0.22, 0.36, 0.22, 0.10]
            let sgK: [CGFloat]    = [-3.0/35.0, 12.0/35.0, 17.0/35.0, 12.0/35.0, -3.0/35.0]
            var smoothed = despiked
            for i in 0..<n {
                guard var cur = despiked[i], cur.smoothPoints.count == 5 else { continue }
                let sid = cur.sceneId
                let faceScale = max(24.0, max(cur.face.box.width, cur.face.box.height))

                // Check if full 5-frame contiguous window exists in the same scene for exact Savitzky-Golay
                var window: [PreScannedTargetMatch?] = [nil, nil, cur, nil, nil]
                var hasFull5 = true
                for (kIdx, offset) in (-2...2).enumerated() {
                    if offset == 0 { continue }
                    // v19.6 Mirror Boundary Clamp: keeps full 5-frame smoothness on first 2 & last 2 frames of the video!
                    let j = min(n - 1, max(0, i + offset))
                    if let nb = despiked[j], nb.sceneId == sid, nb.smoothPoints.count == 5 {
                        let dist = hypot(nb.face.center.x - cur.face.center.x, nb.face.center.y - cur.face.center.y)
                        if dist <= faceScale * CGFloat(max(1, abs(offset))) * 0.55 {
                            window[kIdx] = nb
                        } else {
                            hasFull5 = false
                        }
                    } else {
                        hasFull5 = false
                    }
                }

                // Estimate normalized head speed from symmetric central difference (i-1 -> i+1)
                var relSpeed: CGFloat = 0
                if let pPrev = window[1], let pNext = window[3] {
                    let span = hypot(pNext.face.center.x - pPrev.face.center.x, pNext.face.center.y - pPrev.face.center.y) * 0.5
                    relSpeed = span / faceScale
                }
                // Blend smoothly from pure anti-jitter Gaussian (still) to zero-lag Savitzky-Golay (turning/moving)
                let sgBlend: CGFloat = hasFull5 ? min(1.0, max(0.0, (relSpeed - 0.008) / 0.022)) : 0.0

                var avgPts = [CGPoint](repeating: .zero, count: 5)
                var sumYaw: Double = 0
                var sumPitch: Double = 0
                var wTotal: CGFloat = 0

                for p in 0..<5 {
                    var gx: CGFloat = 0, gy: CGFloat = 0, gw: CGFloat = 0
                    var sx: CGFloat = 0, sy: CGFloat = 0
                    for (kIdx, offset) in (-2...2).enumerated() {
                        guard let nb = window[kIdx] else { continue }
                        let pt = nb.smoothPoints[p]
                        let pDiff = hypot(pt.x - cur.smoothPoints[p].x, pt.y - cur.smoothPoints[p].y)
                        let sigma = max(2.2, faceScale * 0.022 * CGFloat(max(1, abs(offset))))
                        let rangeW = exp(-0.5 * (pDiff * pDiff) / (sigma * sigma))
                        let w = gaussK[kIdx] * rangeW
                        gx += pt.x * w; gy += pt.y * w; gw += w
                        if hasFull5 {
                            sx += pt.x * sgK[kIdx]
                            sy += pt.y * sgK[kIdx]
                        }
                    }
                    let gPt = gw > 1e-5 ? CGPoint(x: gx / gw, y: gy / gw) : cur.smoothPoints[p]
                    if hasFull5 && sgBlend > 0.001 {
                        avgPts[p] = CGPoint(x: gPt.x * (1.0 - sgBlend) + sx * sgBlend,
                                            y: gPt.y * (1.0 - sgBlend) + sy * sgBlend)
                    } else {
                        avgPts[p] = gPt
                    }
                }
                for (kIdx, _) in (-2...2).enumerated() {
                    guard let nb = window[kIdx] else { continue }
                    let bw = gaussK[kIdx]
                    sumYaw += nb.face.yawDeg * Double(bw)
                    sumPitch += nb.face.pitchDeg * Double(bw)
                    wTotal += bw
                }

                if wTotal > 0.01 {
                    let invW = 1.0 / wTotal
                    cur.smoothPoints = avgPts
                    let smYaw = sumYaw * Double(invW)
                    let smPitch = sumPitch * Double(invW)
                    cur.face = DetectedFace(
                        box: cur.face.box,
                        points: cur.face.points,
                        contourPoints: cur.face.contourPoints,
                        innerMouthPoints: cur.face.innerMouthPoints,
                        leftEyePoints: cur.face.leftEyePoints,
                        rightEyePoints: cur.face.rightEyePoints,
                        expression: cur.face.expression,
                        geometry: cur.face.geometry,
                        score: cur.face.score,
                        yawDeg: smYaw,
                        pitchDeg: smPitch
                    )
                }

                // Step 3: Exact central-difference head velocity (for zero-lag directional motion blur!)
                let prevM = (i > 0 && track[i - 1]?.sceneId == sid) ? track[i - 1] : nil
                let nextM = (i + 1 < n && track[i + 1]?.sceneId == sid) ? track[i + 1] : nil
                if let pm = prevM, let nm = nextM {
                    cur.vx = (nm.face.center.x - pm.face.center.x) * 0.5
                    cur.vy = (nm.face.center.y - pm.face.center.y) * 0.5
                } else if let pm = prevM {
                    cur.vx = cur.face.center.x - pm.face.center.x
                    cur.vy = cur.face.center.y - pm.face.center.y
                } else if let nm = nextM {
                    cur.vx = nm.face.center.x - cur.face.center.x
                    cur.vy = nm.face.center.y - cur.face.center.y
                }

                smoothed[i] = cur
            }

            // Step 2c (v20.7): One-Euro Velocity-Adaptive 7-Frame Nose/Mouth/Eye Lock
            // When nose & mouth are near-stationary across +-3 frames, widen smoothing to 7 frames
            // to eliminate residual 0.3-1.0px SCRFD sub-pixel wobble without adding any lag during motion.
            let gauss7K: [CGFloat] = [0.06, 0.12, 0.20, 0.24, 0.20, 0.12, 0.06]
            var finalSmoothed = smoothed
            for i in 0..<n {
                guard var cur = smoothed[i], cur.smoothPoints.count == 5 else { continue }
                let sid = cur.sceneId
                let faceScale = max(24.0, max(cur.face.box.width, cur.face.box.height))
                var pts = cur.smoothPoints
                for p in 0..<5 {
                    var maxStep: CGFloat = 0
                    var sumX: CGFloat = 0, sumY: CGFloat = 0, wSum: CGFloat = 0
                    for (kIdx, off) in (-3...3).enumerated() {
                        let j = min(n - 1, max(0, i + off))
                        guard let nb = smoothed[j], nb.sceneId == sid, nb.smoothPoints.count == 5 else { continue }
                        let d = hypot(nb.smoothPoints[p].x - cur.smoothPoints[p].x, nb.smoothPoints[p].y - cur.smoothPoints[p].y)
                        if abs(off) <= 1 && d > maxStep { maxStep = d }
                        if d <= faceScale * 0.05 {
                            let w = gauss7K[kIdx]
                            sumX += nb.smoothPoints[p].x * w
                            sumY += nb.smoothPoints[p].y * w
                            wSum += w
                        }
                    }
                    // One-Euro cutoff ramp: 100% 7-frame lock when motion < 0.45% faceScale, 0% when > 1.2%
                    let velNorm = maxStep / faceScale
                    let lockW = min(1.0, max(0.0, (0.012 - velNorm) / 0.0075))
                    if lockW > 0.01 && wSum > 0.5 {
                        let sx = sumX / wSum
                        let sy = sumY / wSum
                        pts[p] = CGPoint(x: pts[p].x * (1.0 - lockW) + sx * lockW,
                                         y: pts[p].y * (1.0 - lockW) + sy * lockW)
                    }
                }
                cur.smoothPoints = pts
                finalSmoothed[i] = cur
            }
            smoothed = finalSmoothed

            for i in 0..<n {
                if let m = smoothed[i] {
                    output[i].append(m)
                }
            }
        }
        return output
    }
}


// MARK: - [v9.9] Source-Video Multi-Angle 3D Harvester (Auto-extracts 5 main slots + up to 12 sharp yaw/pitch bins!)

struct HarvestedSourceAngle: Identifiable {
    let id = UUID()
    let thumb: UIImage
    let embedding: [Float]
    let yawDeg: Double
    let pitchDeg: Double
    let geometry: FaceGeometryMetrics
    let sharpness: Float
}

struct SourceVideoHarvestResult {
    let slotBest: [SourceAngleSlot: HarvestedSourceAngle]
    let allPoses: [PoseReferenceFace]
    let scannedFrames: Int
    let validFaces: Int
    var harvestedAngles: [HarvestedSourceAngle] = []
}

enum SourceVideoHarvester {
    /// Scans a short source video (e.g. 5-20s of the source person turning left/right/up/down/smiling),
    /// scores Laplacian sharpness + yaw/pitch coverage, fills the 5 UI slots AND builds up to 12 high-sharpness
    /// 3D pose reference embeddings for ultra-accurate multi-angle identity interpolation!
    static func harvest(url: URL, sampleCount: Int = 120) async throws -> SourceVideoHarvestResult {
        let asset = AVURLAsset(url: url)
        let dur = CMTimeGetSeconds(try await asset.load(.duration))
        guard dur.isFinite && dur > 0.15 else { throw PipelineError.noVideoTrack }

        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        gen.requestedTimeToleranceBefore = CMTime(seconds: 0.08, preferredTimescale: 600)
        gen.requestedTimeToleranceAfter = CMTime(seconds: 0.08, preferredTimescale: 600)
        gen.maximumSize = CGSize(width: 1080, height: 1080)

        let detector = FaceDetector()
        guard let recURL = FaceModels.recognizer else { throw ModelError.missing("w600k_r50") }
        let recognizer = try ArcFace(url: recURL)

        let totalSamples = max(16, min(sampleCount, Int((dur * 8.0).rounded())))
        var candidates: [HarvestedSourceAngle] = []
        candidates.reserveCapacity(totalSamples)

        for i in 0..<totalSamples {
            let tSec = dur * (Double(i) + 0.5) / Double(totalSamples)
            let cm = CMTime(seconds: tSec, preferredTimescale: 600)
            guard let cg = try? gen.copyCGImage(at: cm, actualTime: nil) else { continue }
            let ui = UIImage(cgImage: cg)
            guard let pb = pixelBuffer(from: cg) else { continue }
            guard let faces = try? detector.detect(in: pb, deepSmallFaceScan: false),
                  let bestFace = faces.first,
                  bestFace.box.width >= 48 else { continue }

            CVPixelBufferLockBaseAddress(pb, .readOnly)
            guard let base = CVPixelBufferGetBaseAddress(pb) else {
                CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                continue
            }
            let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * h)

            guard let to112 = FaceAlign.similarity(from: bestFace.points, to: FaceAlign.template(size: ArcFace.inputSize)) else {
                CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                continue
            }
            var crop112 = [Float](repeating: 0, count: ArcFace.inputSize * ArcFace.inputSize * 3)
            ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: w, srcHeight: h, srcBPR: bpr,
                                dstToSrc: to112.inverse(), size: ArcFace.inputSize, out: &crop112)
            CVPixelBufferUnlockBaseAddress(pb, .readOnly)

            let sharp = laplacianSharpness(crop112, size: ArcFace.inputSize)
            guard sharp > 0.008, let emb = try? recognizer.embedding(planarRGB: crop112) else { continue }
            let thumb = FrameImage.thumbnail(from: pb, face: bestFace.box, size: 220) ?? ui

            candidates.append(HarvestedSourceAngle(
                thumb: thumb,
                embedding: emb,
                yawDeg: bestFace.yawDeg,
                pitchDeg: bestFace.pitchDeg,
                geometry: bestFace.geometry,
                sharpness: sharp
            ))
        }

        guard !candidates.isEmpty else {
            throw NSError(domain: "SourceVideoHarvester", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Không tìm thấy khuôn mặt rõ nét trong video nguồn"])
        }

        // 1. Fill the 5 UI angle slots (Front, Left, Right, Up, Down) with the sharpest best-matching angle
        var slotBest: [SourceAngleSlot: HarvestedSourceAngle] = [:]
        for slot in SourceAngleSlot.allCases {
            var bestCand: HarvestedSourceAngle?
            var bestScore: Double = -1e9
            for c in candidates {
                let yawErr = abs(c.yawDeg - slot.targetYaw)
                let pitchErr = abs(c.pitchDeg - slot.targetPitch)
                // Accept only reasonable angle matches for non-front slots
                if slot != .front && (yawErr > 32.0 || pitchErr > 26.0) { continue }
                let score = Double(c.sharpness) * 120.0 - (yawErr * 1.1 + pitchErr * 1.1)
                if score > bestScore { bestScore = score; bestCand = c }
            }
            if let bc = bestCand { slotBest[slot] = bc }
        }
        // Always guarantee .front is populated with the most frontal sharpest candidate
        if slotBest[.front] == nil, let fallbackFront = candidates.min(by: { abs($0.yawDeg) + abs($0.pitchDeg) < abs($1.yawDeg) + abs($1.pitchDeg) }) {
            slotBest[.front] = fallbackFront
        }

        // 2. [v28.1] Identity Consistency Guard + 36-Bin 3D Pose Coverage Grid (9 yaw bins x 4 pitch bins):
        // Filters out wrong-person/heavily-occluded frames (cosSim < 0.50 vs front anchor) and retains up to 36 crisp 3D angles!
        let anchorEmb = slotBest[.front]?.embedding
        let filteredCands: [HarvestedSourceAngle] = candidates.filter { c in
            guard let ref = anchorEmb, ref.count == c.embedding.count else { return true }
            var dot: Float = 0
            for k in 0..<ref.count { dot += ref[k] * c.embedding[k] }
            return dot >= 0.50
        }
        let useCands = filteredCands.isEmpty ? candidates : filteredCands

        var binBest: [Int: HarvestedSourceAngle] = [:]
        for c in useCands {
            // 9 fine yaw buckets covering -60..+60 deg (~14 deg each)
            let yBin = min(8, max(0, Int(floor((c.yawDeg + 63.0) / 14.0))))
            // 4 fine pitch buckets covering -28..+28 deg (~14 deg each)
            let pBin = min(3, max(0, Int(floor((c.pitchDeg + 28.0) / 14.0))))
            let key = yBin * 4 + pBin
            if let existing = binBest[key] {
                if c.sharpness > existing.sharpness { binBest[key] = c }
            } else {
                binBest[key] = c
            }
        }

        let sortedBins = binBest.values.sorted { $0.sharpness > $1.sharpness }.prefix(40)
        let allPoses = sortedBins.map {
            PoseReferenceFace(yawDeg: $0.yawDeg, pitchDeg: $0.pitchDeg, embedding: $0.embedding, geometry: $0.geometry)
        }
        return SourceVideoHarvestResult(slotBest: slotBest, allPoses: allPoses, scannedFrames: totalSamples, validFaces: useCands.count, harvestedAngles: Array(sortedBins))
    }

    /// [v28.2] Streams an unlimited number of user-selected Photos (100..2000+) one-by-one into the 36-angle 3D Pose Bank without OOM!
    static func harvestFromProviders(_ providers: [NSItemProvider],
                                     onProgress: ((Int, Int) -> Void)? = nil) async throws -> SourceVideoHarvestResult {
        guard !providers.isEmpty else {
            throw NSError(domain: "SourceVideoHarvester", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "Chưa chọn ảnh nguồn nào"])
        }
        let detector = FaceDetector()
        guard let recURL = FaceModels.recognizer else { throw ModelError.missing("w600k_r50") }
        let recognizer = try ArcFace(url: recURL)

        var candidates: [HarvestedSourceAngle] = []
        candidates.reserveCapacity(min(providers.count, 512))

        for (idx, provider) in providers.enumerated() {
            if idx % 5 == 0 || idx + 1 == providers.count {
                onProgress?(idx + 1, providers.count)
            }
            guard let ui = await MultiImagePicker.loadFastImage(from: provider, maxPixel: 1080) else { continue }
            autoreleasepool {
                guard let cg = ui.cgImage, let pb = pixelBuffer(from: cg) else { return }
                guard let faces = try? detector.detect(in: pb, deepSmallFaceScan: false),
                      let bestFace = faces.first,
                      bestFace.box.width >= 48 else { return }

                CVPixelBufferLockBaseAddress(pb, .readOnly)
                guard let base = CVPixelBufferGetBaseAddress(pb) else {
                    CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                    return
                }
                let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
                let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * h)

                guard let to112 = FaceAlign.similarity(from: bestFace.points, to: FaceAlign.template(size: ArcFace.inputSize)) else {
                    CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                    return
                }
                var crop112 = [Float](repeating: 0, count: ArcFace.inputSize * ArcFace.inputSize * 3)
                ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: w, srcHeight: h, srcBPR: bpr,
                                    dstToSrc: to112.inverse(), size: ArcFace.inputSize, out: &crop112)
                CVPixelBufferUnlockBaseAddress(pb, .readOnly)

                let sharp = laplacianSharpness(crop112, size: ArcFace.inputSize)
                guard let emb = try? recognizer.embedding(planarRGB: crop112) else { return }
                let thumb = FrameImage.thumbnail(from: pb, face: bestFace.box, size: 220) ?? ui
                candidates.append(HarvestedSourceAngle(
                    thumb: thumb,
                    embedding: emb,
                    yawDeg: bestFace.yawDeg,
                    pitchDeg: bestFace.pitchDeg,
                    geometry: bestFace.geometry,
                    sharpness: sharp
                ))
            }
        }

        guard !candidates.isEmpty else {
            throw NSError(domain: "SourceVideoHarvester", code: 3,
                          userInfo: [NSLocalizedDescriptionKey: "Không tìm thấy khuôn mặt rõ nét trong các ảnh đã chọn"])
        }

        // Identity Consistency Guard against the sharpest near-front face
        let frontAnchor = candidates.min(by: {
            (abs($0.yawDeg) + abs($0.pitchDeg)) - Double($0.sharpness) * 20.0 <
            (abs($1.yawDeg) + abs($1.pitchDeg)) - Double($1.sharpness) * 20.0
        })
        let filteredCands: [HarvestedSourceAngle]
        if let anchor = frontAnchor {
            let sameID = candidates.filter { cand in
                var dot: Float = 0
                let n = min(anchor.embedding.count, cand.embedding.count)
                for i in 0..<n { dot += anchor.embedding[i] * cand.embedding[i] }
                return dot >= 0.50
            }
            filteredCands = sameID.isEmpty ? candidates : sameID
        } else {
            filteredCands = candidates
        }

        var slotBest: [SourceAngleSlot: HarvestedSourceAngle] = [:]
        for slot in SourceAngleSlot.allCases {
            var bestCand: HarvestedSourceAngle?
            var bestScore: Double = -1e9
            for c in filteredCands {
                let yawErr = abs(c.yawDeg - slot.targetYaw)
                let pitchErr = abs(c.pitchDeg - slot.targetPitch)
                if slot != .front && (yawErr > 35.0 || pitchErr > 28.0) { continue }
                let score = Double(c.sharpness) * 120.0 - (yawErr * 1.1 + pitchErr * 1.1)
                if score > bestScore { bestScore = score; bestCand = c }
            }
            if let bc = bestCand { slotBest[slot] = bc }
        }
        if slotBest[.front] == nil, let fallbackFront = filteredCands.min(by: { abs($0.yawDeg) + abs($0.pitchDeg) < abs($1.yawDeg) + abs($1.pitchDeg) }) {
            slotBest[.front] = fallbackFront
        }

        var binBest: [Int: HarvestedSourceAngle] = [:]
        for c in filteredCands {
            let yBin = min(8, max(0, Int(floor((c.yawDeg + 63.0) / 14.0))))
            let pBin = min(3, max(0, Int(floor((c.pitchDeg + 28.0) / 14.0))))
            let key = yBin * 4 + pBin
            if let existing = binBest[key] {
                if c.sharpness > existing.sharpness { binBest[key] = c }
            } else {
                binBest[key] = c
            }
        }
        let sortedBins = binBest.values.sorted { $0.sharpness > $1.sharpness }.prefix(40)
        let allPoses = sortedBins.map {
            PoseReferenceFace(yawDeg: $0.yawDeg, pitchDeg: $0.pitchDeg, embedding: $0.embedding, geometry: $0.geometry)
        }
        return SourceVideoHarvestResult(slotBest: slotBest, allPoses: allPoses, scannedFrames: providers.count, validFaces: filteredCands.count, harvestedAngles: Array(sortedBins))
    }

    /// [v28.1] Harvests up to 36 diverse 3D yaw/pitch angles directly from a batch of user-selected Photos (up to 30 images)!
    static func harvestFromImages(_ images: [UIImage]) async throws -> SourceVideoHarvestResult {
        guard !images.isEmpty else {
            throw NSError(domain: "SourceVideoHarvester", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "Chưa chọn ảnh nguồn nào"])
        }
        let detector = FaceDetector()
        guard let recURL = FaceModels.recognizer else { throw ModelError.missing("w600k_r50") }
        let recognizer = try ArcFace(url: recURL)

        var candidates: [HarvestedSourceAngle] = []
        candidates.reserveCapacity(images.count)

        for ui in images {
            let maxSide: CGFloat = 1080
            let scaledUI: UIImage = {
                let s = ui.size
                let m = max(s.width, s.height)
                guard m > maxSide else { return ui }
                let scale = maxSide / m
                let newSize = CGSize(width: floor(s.width * scale), height: floor(s.height * scale))
                let renderer = UIGraphicsImageRenderer(size: newSize)
                return renderer.image { _ in ui.draw(in: CGRect(origin: .zero, size: newSize)) }
            }()
            guard let cg = scaledUI.cgImage, let pb = pixelBuffer(from: cg) else { continue }
            guard let faces = try? detector.detect(in: pb, deepSmallFaceScan: false),
                  let bestFace = faces.first,
                  bestFace.box.width >= 48 else { continue }

            CVPixelBufferLockBaseAddress(pb, .readOnly)
            guard let base = CVPixelBufferGetBaseAddress(pb) else {
                CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                continue
            }
            let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * h)

            guard let to112 = FaceAlign.similarity(from: bestFace.points, to: FaceAlign.template(size: ArcFace.inputSize)) else {
                CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                continue
            }
            var crop112 = [Float](repeating: 0, count: ArcFace.inputSize * ArcFace.inputSize * 3)
            ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: w, srcHeight: h, srcBPR: bpr,
                                dstToSrc: to112.inverse(), size: ArcFace.inputSize, out: &crop112)
            CVPixelBufferUnlockBaseAddress(pb, .readOnly)

            let sharp = laplacianSharpness(crop112, size: ArcFace.inputSize)
            guard let emb = try? recognizer.embedding(planarRGB: crop112) else { continue }
            let thumb = FrameImage.thumbnail(from: pb, face: bestFace.box, size: 220) ?? scaledUI
            candidates.append(HarvestedSourceAngle(
                thumb: thumb,
                embedding: emb,
                yawDeg: bestFace.yawDeg,
                pitchDeg: bestFace.pitchDeg,
                geometry: bestFace.geometry,
                sharpness: sharp
            ))
        }

        guard !candidates.isEmpty else {
            throw NSError(domain: "SourceVideoHarvester", code: 3,
                          userInfo: [NSLocalizedDescriptionKey: "Không tìm thấy khuôn mặt rõ nét trong các ảnh đã chọn"])
        }

        var slotBest: [SourceAngleSlot: HarvestedSourceAngle] = [:]
        for slot in SourceAngleSlot.allCases {
            var bestCand: HarvestedSourceAngle?
            var bestScore: Double = -1e9
            for c in candidates {
                let yawErr = abs(c.yawDeg - slot.targetYaw)
                let pitchErr = abs(c.pitchDeg - slot.targetPitch)
                if slot != .front && (yawErr > 35.0 || pitchErr > 28.0) { continue }
                let score = Double(c.sharpness) * 120.0 - (yawErr * 1.1 + pitchErr * 1.1)
                if score > bestScore { bestScore = score; bestCand = c }
            }
            if let bc = bestCand { slotBest[slot] = bc }
        }
        if slotBest[.front] == nil, let fallbackFront = candidates.min(by: { abs($0.yawDeg) + abs($0.pitchDeg) < abs($1.yawDeg) + abs($1.pitchDeg) }) {
            slotBest[.front] = fallbackFront
        }

        var binBest: [Int: HarvestedSourceAngle] = [:]
        for c in candidates {
            let yBin = min(8, max(0, Int(floor((c.yawDeg + 63.0) / 14.0))))
            let pBin = min(3, max(0, Int(floor((c.pitchDeg + 28.0) / 14.0))))
            let key = yBin * 4 + pBin
            if let existing = binBest[key] {
                if c.sharpness > existing.sharpness { binBest[key] = c }
            } else {
                binBest[key] = c
            }
        }
        let sortedBins = binBest.values.sorted { $0.sharpness > $1.sharpness }.prefix(40)
        let allPoses = sortedBins.map {
            PoseReferenceFace(yawDeg: $0.yawDeg, pitchDeg: $0.pitchDeg, embedding: $0.embedding, geometry: $0.geometry)
        }
        return SourceVideoHarvestResult(slotBest: slotBest, allPoses: allPoses, scannedFrames: images.count, validFaces: candidates.count, harvestedAngles: Array(sortedBins))
    }

    /// [v28.4] Extracts a single HarvestedSourceAngle from a UIImage (used for incremental 1-by-1 or batch upload up to 40 photos).
    static func extractAngle(from ui: UIImage, detector: FaceDetector, recognizer: ArcFace) -> HarvestedSourceAngle? {
        var result: HarvestedSourceAngle? = nil
        autoreleasepool {
            let maxSide: CGFloat = 1080
            let scaledUI: UIImage = {
                let s = ui.size
                let m = max(s.width, s.height)
                guard m > maxSide else { return ui }
                let scale = maxSide / m
                let newSize = CGSize(width: floor(s.width * scale), height: floor(s.height * scale))
                let renderer = UIGraphicsImageRenderer(size: newSize)
                return renderer.image { _ in ui.draw(in: CGRect(origin: .zero, size: newSize)) }
            }()
            guard let cg = scaledUI.cgImage, let pb = pixelBuffer(from: cg) else { return }
            guard let faces = try? detector.detect(in: pb, deepSmallFaceScan: false),
                  let bestFace = faces.first,
                  bestFace.box.width >= 48 else { return }

            CVPixelBufferLockBaseAddress(pb, .readOnly)
            guard let base = CVPixelBufferGetBaseAddress(pb) else {
                CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                return
            }
            let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * h)

            guard let to112 = FaceAlign.similarity(from: bestFace.points, to: FaceAlign.template(size: ArcFace.inputSize)) else {
                CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                return
            }
            var crop112 = [Float](repeating: 0, count: ArcFace.inputSize * ArcFace.inputSize * 3)
            ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: w, srcHeight: h, srcBPR: bpr,
                                dstToSrc: to112.inverse(), size: ArcFace.inputSize, out: &crop112)
            CVPixelBufferUnlockBaseAddress(pb, .readOnly)

            let sharp = laplacianSharpness(crop112, size: ArcFace.inputSize)
            guard let emb = try? recognizer.embedding(planarRGB: crop112) else { return }
            let thumb = FrameImage.thumbnail(from: pb, face: bestFace.box, size: 220) ?? scaledUI
            result = HarvestedSourceAngle(
                thumb: thumb,
                embedding: emb,
                yawDeg: bestFace.yawDeg,
                pitchDeg: bestFace.pitchDeg,
                geometry: bestFace.geometry,
                sharpness: sharp
            )
        }
        return result
    }

    /// [v28.4] Builds the 5 main slots + up to 40 pose references directly from the user's curated photo bank.
    static func buildResult(from bank: [HarvestedSourceAngle], scannedCount: Int) -> SourceVideoHarvestResult {
        var slotBest: [SourceAngleSlot: HarvestedSourceAngle] = [:]
        for slot in SourceAngleSlot.allCases {
            var bestCand: HarvestedSourceAngle?
            var bestScore: Double = -1e9
            for c in bank {
                let yawErr = abs(c.yawDeg - slot.targetYaw)
                let pitchErr = abs(c.pitchDeg - slot.targetPitch)
                if slot != .front && (yawErr > 35.0 || pitchErr > 28.0) { continue }
                let score = Double(c.sharpness) * 120.0 - (yawErr * 1.1 + pitchErr * 1.1)
                if score > bestScore { bestScore = score; bestCand = c }
            }
            if let bc = bestCand { slotBest[slot] = bc }
        }
        if slotBest[.front] == nil, let fallbackFront = bank.min(by: { abs($0.yawDeg) + abs($0.pitchDeg) < abs($1.yawDeg) + abs($1.pitchDeg) }) {
            slotBest[.front] = fallbackFront
        }
        let allPoses = bank.prefix(40).map {
            PoseReferenceFace(yawDeg: $0.yawDeg, pitchDeg: $0.pitchDeg, embedding: $0.embedding, geometry: $0.geometry)
        }
        return SourceVideoHarvestResult(slotBest: slotBest, allPoses: allPoses, scannedFrames: scannedCount, validFaces: bank.count, harvestedAngles: Array(bank.prefix(40)))
    }

    /// [v28.4] Appends 1 or many photo library providers into the user's curated 40-photo bank.
    static func appendFromProviders(_ providers: [NSItemProvider],
                                    existing: [HarvestedSourceAngle],
                                    maxTotal: Int = 40,
                                    onProgress: ((Int, Int) -> Void)? = nil) async throws -> ([HarvestedSourceAngle], SourceVideoHarvestResult) {
        let remaining = max(0, maxTotal - existing.count)
        guard remaining > 0 else {
            return (existing, buildResult(from: existing, scannedCount: 0))
        }
        let slice = Array(providers.prefix(remaining))
        let detector = FaceDetector()
        guard let recURL = FaceModels.recognizer else { throw ModelError.missing("w600k_r50") }
        let recognizer = try ArcFace(url: recURL)

        var added: [HarvestedSourceAngle] = []
        for (idx, provider) in slice.enumerated() {
            onProgress?(idx + 1, slice.count)
            guard let ui = await MultiImagePicker.loadFastImage(from: provider, maxPixel: 1080) else { continue }
            if let angle = extractAngle(from: ui, detector: detector, recognizer: recognizer) {
                added.append(angle)
            }
        }
        let merged = Array((existing + added).prefix(maxTotal))
        guard !merged.isEmpty else {
            throw NSError(domain: "SourceVideoHarvester", code: 3,
                          userInfo: [NSLocalizedDescriptionKey: "Không tìm thấy khuôn mặt rõ nét trong các ảnh đã chọn"])
        }
        return (merged, buildResult(from: merged, scannedCount: slice.count))
    }

    /// [v28.4] Appends 1 or many image file URLs from the iOS Files app into the user's curated 40-photo bank.
    static func appendFromFileURLs(_ urls: [URL],
                                   existing: [HarvestedSourceAngle],
                                   maxTotal: Int = 40,
                                   onProgress: ((Int, Int) -> Void)? = nil) async throws -> ([HarvestedSourceAngle], SourceVideoHarvestResult) {
        let remaining = max(0, maxTotal - existing.count)
        guard remaining > 0 else {
            return (existing, buildResult(from: existing, scannedCount: 0))
        }
        let slice = Array(urls.prefix(remaining))
        let detector = FaceDetector()
        guard let recURL = FaceModels.recognizer else { throw ModelError.missing("w600k_r50") }
        let recognizer = try ArcFace(url: recURL)

        var added: [HarvestedSourceAngle] = []
        for (idx, url) in slice.enumerated() {
            onProgress?(idx + 1, slice.count)
            guard let ui = FileImagePicker.loadFastImage(from: url, maxPixel: 1080) else { continue }
            if let angle = extractAngle(from: ui, detector: detector, recognizer: recognizer) {
                added.append(angle)
            }
        }
        let merged = Array((existing + added).prefix(maxTotal))
        guard !merged.isEmpty else {
            throw NSError(domain: "SourceVideoHarvester", code: 3,
                          userInfo: [NSLocalizedDescriptionKey: "Không tìm thấy khuôn mặt rõ nét trong các tệp ảnh đã chọn"])
        }
        return (merged, buildResult(from: merged, scannedCount: slice.count))
    }

    private static func laplacianSharpness(_ planar: [Float], size: Int) -> Float {
        let plane = size * size
        guard planar.count >= plane * 3 else { return 0 }
        var sum: Float = 0, cnt: Float = 0
        for y in stride(from: 8, to: size - 8, by: 2) {
            let row = y * size
            for x in stride(from: 8, to: size - 8, by: 2) {
                let i = plane + row + x // green channel luma proxy
                let lap = abs(4 * planar[i] - planar[i - 1] - planar[i + 1] - planar[i - size] - planar[i + size])
                sum += lap; cnt += 1
            }
        }
        return cnt > 0 ? sum / cnt : 0
    }

    private static func pixelBuffer(from cg: CGImage) -> CVPixelBuffer? {
        let w = cg.width, h = cg.height
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
        ]
        guard CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb) == kCVReturnSuccess,
              let buf = pb else { return nil }
        CVPixelBufferLockBaseAddress(buf, [])
        defer { CVPixelBufferUnlockBaseAddress(buf, []) }
        guard let ctx = CGContext(
            data: CVPixelBufferGetBaseAddress(buf),
            width: w, height: h, bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buf),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        ) else { return nil }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        return buf
    }
}


// MARK: - [v10.9] AI Auto-Scene Calibrator (Measures real face size, sharpness, lighting, occlusion & dynamics)

struct AutoCalibrationReport {
    let tunedOptions: SwapOptions
    let summary: String
    let recommendedPresetName: String
}

enum AutoSceneCalibrator {
    /// Samples up to 8 representative frames from the target video, measures real face size (px),
    /// Laplacian sharpness, luminance, yaw dynamics, and eyewear/bangs edge density, then automatically
    /// calibrates `SwapOptions` for maximum photorealism without manual slider guesswork!
    static func calibrate(url: URL, base: SwapOptions) async -> AutoCalibrationReport {
        var opts = base
        let asset = AVURLAsset(url: url)
        guard let durVal = try? await asset.load(.duration) else {
            return AutoCalibrationReport(tunedOptions: opts, summary: "AI Auto: Chuẩn siêu thực", recommendedPresetName: "Siêu thực")
        }
        let dur = CMTimeGetSeconds(durVal)
        guard dur.isFinite && dur > 0.1 else {
            return AutoCalibrationReport(tunedOptions: opts, summary: "AI Auto: Chuẩn siêu thực", recommendedPresetName: "Siêu thực")
        }

        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        let tol = CMTime(seconds: min(0.85, max(0.25, dur * 0.04)), preferredTimescale: 600)
        gen.requestedTimeToleranceBefore = tol
        gen.requestedTimeToleranceAfter = tol
        gen.maximumSize = CGSize(width: 640, height: 640)

        let detector = FaceDetector()
        let samples = 5
        var widths: [CGFloat] = []
        var sharpVals: [Float] = []
        var lumaVals: [Float] = []
        var maxYaw: Double = 0
        var maxMouth: Float = 0
        var eyewearSignals = 0

        for i in 0..<samples {
            let t = dur * (Double(i) + 0.5) / Double(samples)
            guard let cg = try? gen.copyCGImage(at: CMTime(seconds: t, preferredTimescale: 600), actualTime: nil),
                  let pb = makeBGRA(from: cg),
                  let faces = try? detector.detect(in: pb, deepSmallFaceScan: false),
                  let f = faces.first else { continue }

            widths.append(min(f.box.width, f.box.height))
            maxYaw = max(maxYaw, abs(f.yawDeg))
            maxMouth = max(maxMouth, f.expression.mouthOpenRatio)

            CVPixelBufferLockBaseAddress(pb, .readOnly)
            if let baseAddr = CVPixelBufferGetBaseAddress(pb),
               let to128 = FaceAlign.similarity(from: f.points, to: FaceAlign.template(size: 128)) {
                let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
                var crop = [Float](repeating: 0, count: 128 * 128 * 3)
                ImageOps.warpToFace(base: UnsafePointer(baseAddr.bindMemory(to: UInt8.self, capacity: bpr * h)),
                                    srcWidth: w, srcHeight: h, srcBPR: bpr,
                                    dstToSrc: to128.inverse(), size: 128, out: &crop)
                let (sharp, luma, hasRim) = analyzeCrop(crop, size: 128)
                sharpVals.append(sharp)
                lumaVals.append(luma)
                if hasRim { eyewearSignals += 1 }
            }
            CVPixelBufferUnlockBaseAddress(pb, .readOnly)
        }

        guard !widths.isEmpty else {
            return AutoCalibrationReport(tunedOptions: opts, summary: "AI Auto: Chuẩn siêu thực", recommendedPresetName: "Siêu thực")
        }

        let avgPx = widths.reduce(0, +) / CGFloat(widths.count)
        let avgSharp = sharpVals.isEmpty ? Float(0.03) : (sharpVals.reduce(0, +) / Float(sharpVals.count))
        let avgLuma = lumaVals.isEmpty ? Float(0.50) : (lumaVals.reduce(0, +) / Float(lumaVals.count))
        let hasEyewear = eyewearSignals >= max(2, widths.count / 3)

        // Core always-on Full AI Max photorealism locks (v12.1)
        opts.twoPassTracking = true
        opts.dense68Landmarks = true
        opts.xsegOcclusion = true
        opts.bisenetRegion = true
        opts.useCodeFormer = false
        opts.codeFormerFidelity = 0.68
        opts.identityAnchor = true
        opts.expressionRestorer = false // v20.0: NEVER auto-enable LivePortrait (prevents cross-eyed gaze & broken winking!)
        opts.laplacianBlend = true
        opts.opticalFlowSmooth = true
        opts.colorMatch = true
        opts.mklColorTransfer = true
        opts.physicsRelighting = true
        opts.spectralReGrain = true
        opts.defocusMatch = true
        opts.motionBlurMatch = true
        opts.autoRotation = true
        opts.blendStrength = 1.00

        var tags: [String] = []
        var presetLabel = "Siêu thực"

        // 1. Face Size Calibration (v13.1 Turbo Realism: 1-pass 256px + Face-Only SPAN x4 for crisp speed; 4-tile 512px only if macro >= 320px)
        if avgPx >= 140 {
            opts.detailBoost2x = false
            opts.sharpenStrength = 0.48
            opts.textureTransfer = 0.38
            opts.maskBlur = 0.25
            opts.enhancerBlend = 0.84
            opts.frameEnhancer = false
            opts.frameEnhancerBlend = (avgSharp < 0.025) ? 0.50 : 0.42
            tags.append(avgPx >= 320 ? "Macro \(Int(avgPx))px · 512px" : "Turbo Siêu Thực \(Int(avgPx))px")
            presetLabel = "AI Tối Đa"
        } else if avgPx < 105 {
            opts.detailBoost2x = false
            opts.sharpenStrength = 0.35
            opts.textureTransfer = 0.24
            opts.maskBlur = 0.32
            opts.enhancerBlend = 0.68
            tags.append("Mặt nhỏ \(Int(avgPx))px")
        } else {
            opts.detailBoost2x = false
            opts.sharpenStrength = 0.44
            opts.textureTransfer = 0.34
            opts.maskBlur = 0.28
            opts.enhancerBlend = 0.78
            tags.append("Cỡ vừa \(Int(avgPx))px")
        }

        // 2. Footage Sharpness Calibration (match real camera lens crispness)
        if avgSharp < 0.018 {
            opts.sharpenStrength = min(opts.sharpenStrength, 0.30)
            opts.textureTransfer = min(opts.textureTransfer, 0.22)
            tags.append("Mềm nét")
        } else if avgSharp > 0.045 {
            opts.sharpenStrength = min(0.52, opts.sharpenStrength + 0.04)
            tags.append("Nét cao")
        }

        // 3. Lighting & Eye Catchlight Calibration
        if avgLuma < 0.28 {
            opts.restoreEyesBlend = 0.22
            opts.maskBlur = max(opts.maskBlur, 0.30)
            tags.append("Thiếu sáng")
        } else if avgLuma > 0.72 {
            opts.restoreEyesBlend = 0.25
            tags.append("Sáng mạnh")
        } else {
            opts.restoreEyesBlend = 0.28
        }

        // 4. Eyewear / Hair Occlusion Auto-Lock
        if hasEyewear {
            opts.glassesReflection = false // v20.0: Keep OFF unless user picks Glasses preset
            opts.differencingMask = true
            opts.maskBlur = min(opts.maskBlur, 0.24)
            tags.append("Khóa kính/tóc")
            presetLabel = "Kính / Tóc che"
        } else {
            opts.differencingMask = false
        }

        // 5. Dynamic Expression Calibration
        opts.expressionFactor = (maxMouth > 0.30 || maxYaw > 25.0) ? 0.88 : 0.82

        return AutoCalibrationReport(
            tunedOptions: opts,
            summary: "AI tự chỉnh: " + tags.joined(separator: " · "),
            recommendedPresetName: presetLabel
        )
    }

    private static func analyzeCrop(_ crop: [Float], size: Int) -> (sharp: Float, luma: Float, hasRim: Bool) {
        let plane = size * size
        guard crop.count >= plane * 3 else { return (0.03, 0.5, false) }
        var sumLap: Float = 0, sumL: Float = 0, cnt: Float = 0
        var rimHits = 0, rimTot = 0
        let invS = 1.0 / Float(size)
        for y in stride(from: 10, to: size - 10, by: 2) {
            let yn = Float(y) * invS
            let row = y * size
            for x in stride(from: 10, to: size - 10, by: 2) {
                let i = row + x
                let l = 0.299 * crop[i] + 0.587 * crop[plane + i] + 0.114 * crop[2 * plane + i]
                let g = crop[plane + i]
                let lap = abs(4 * g - crop[plane + i - 1] - crop[plane + i + 1] - crop[plane + i - size] - crop[plane + i + size])
                sumLap += lap; sumL += l; cnt += 1
                let xn = Float(x) * invS
                if yn > 0.33 && yn < 0.54 && xn > 0.43 && xn < 0.57 {
                    rimTot += 1
                    if lap > 0.12 { rimHits += 1 }
                }
            }
        }
        let hasRim = rimTot > 8 && (Float(rimHits) / Float(rimTot)) > 0.14
        return (cnt > 0 ? sumLap / cnt : 0.03, cnt > 0 ? sumL / cnt : 0.5, hasRim)
    }

    private static func makeBGRA(from cg: CGImage) -> CVPixelBuffer? {
        let w = cg.width, h = cg.height
        var pb: CVPixelBuffer?
        guard CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, nil, &pb) == kCVReturnSuccess,
              let buf = pb else { return nil }
        CVPixelBufferLockBaseAddress(buf, [])
        defer { CVPixelBufferUnlockBaseAddress(buf, []) }
        guard let ctx = CGContext(
            data: CVPixelBufferGetBaseAddress(buf), width: w, height: h, bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buf), space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        ) else { return nil }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        return buf
    }
}
