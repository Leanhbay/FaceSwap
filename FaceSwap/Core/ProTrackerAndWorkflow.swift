import Foundation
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
    private var initialized = false

    func reset() { initialized = false; vx = 0; vy = 0 }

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

    func update(box: CGRect) -> CGRect {
        if !initialized {
            cx = box.midX; cy = box.midY; w = box.width; h = box.height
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
        return CGRect(x: cx - w * 0.5, y: cy - h * 0.5, width: w, height: h)
    }
}

// MARK: - [12] Auto Rotation Detector Extension (Handles 90 / 180 / 270 degree tilted/lying faces!)

extension FaceDetector {
    /// Automatically retries Vision face detection at 90°, 270°, and 180° when upright detection finds 0 faces
    /// (e.g., actor lying down, leaning sideways, or upside down), mapping all points back to upright coordinates!
    func detectWithAutoRotation(in pixelBuffer: CVPixelBuffer,
                                tracked: Bool,
                                allowRotation: Bool,
                                hintBoxes: [CGRect] = []) throws -> [DetectedFace] {
        let upright = tracked ? (try detectTracked(in: pixelBuffer, hintBoxes: hintBoxes)) : (try detect(in: pixelBuffer, deepSmallFaceScan: true))
        if !upright.isEmpty || !allowRotation { return upright }

        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let orientations: [(CGImagePropertyOrientation, Int)] = [(.right, 90), (.left, 270), (.down, 180)]
        let req = VNDetectFaceLandmarksRequest()
        req.revision = VNDetectFaceLandmarksRequestRevision3

        for (ori, deg) in orientations {
            let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: ori, options: [:])
            try? handler.perform([req])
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
                       L.sceneId == R.sceneId,
                       (rightIdx - leftIdx) <= 22,
                       L.smoothPoints.count == R.smoothPoints.count {
                        let span = Double(rightIdx - leftIdx)
                        for k in gapStart...gapEnd {
                            let u = Double(k - leftIdx) / span
                            // Smoothstep ease for natural head acceleration/deceleration
                            let s = CGFloat(u * u * (3.0 - 2.0 * u))
                            let invS = 1.0 - s
                            let interpPts = zip(L.smoothPoints, R.smoothPoints).map { a, b in
                                CGPoint(x: a.x * invS + b.x * s, y: a.y * invS + b.y * s)
                            }
                            let interpBox = CGRect(
                                x: L.face.box.origin.x * invS + R.face.box.origin.x * s,
                                y: L.face.box.origin.y * invS + R.face.box.origin.y * s,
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
                } else {
                    f += 1
                }
            }

            // Step 2: Zero-Phase Symmetric 5-Frame Bidirectional Smoothing ([0.10, 0.22, 0.36, 0.22, 0.10])
            let kernel: [CGFloat] = [0.10, 0.22, 0.36, 0.22, 0.10]
            var smoothed = track
            for i in 0..<n {
                guard var cur = track[i], cur.smoothPoints.count == 5 else { continue }
                let sid = cur.sceneId
                var sumPts = [CGPoint](repeating: .zero, count: 5)
                var sumYaw: Double = 0
                var sumPitch: Double = 0
                var wTotal: CGFloat = 0

                for (kIdx, offset) in (-2...2).enumerated() {
                    let j = i + offset
                    guard j >= 0, j < n, let nb = track[j], nb.sceneId == sid, nb.smoothPoints.count == 5 else { continue }
                    // Guard against sudden large jumps within same scene
                    let dist = hypot(nb.face.center.x - cur.face.center.x, nb.face.center.y - cur.face.center.y)
                    let maxJump = max(cur.face.box.width, cur.face.box.height) * CGFloat(max(1, abs(offset))) * 0.65
                    if offset != 0 && dist > maxJump { continue }
                    let w = kernel[kIdx]
                    for p in 0..<5 {
                        sumPts[p].x += nb.smoothPoints[p].x * w
                        sumPts[p].y += nb.smoothPoints[p].y * w
                    }
                    sumYaw += nb.face.yawDeg * Double(w)
                    sumPitch += nb.face.pitchDeg * Double(w)
                    wTotal += w
                }

                if wTotal > 0.01 {
                    let invW = 1.0 / wTotal
                    cur.smoothPoints = sumPts.map { CGPoint(x: $0.x * invW, y: $0.y * invW) }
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

            for i in 0..<n {
                if let m = smoothed[i] {
                    output[i].append(m)
                }
            }
        }
        return output
    }
}
