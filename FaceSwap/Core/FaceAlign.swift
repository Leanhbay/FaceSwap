import Foundation
import CoreGraphics

/// Affine similarity transform:  q = R*p + t  where R = [[a, -b], [b, a]].
/// Used to map "frame pixel coords (top-left origin)" -> "aligned face coords".
struct Similarity {
    var a: Double
    var b: Double
    var tx: Double
    var ty: Double

    static let identity = Similarity(a: 1, b: 0, tx: 0, ty: 0)

    @inline(__always)
    func apply(_ x: Double, _ y: Double) -> (Double, Double) {
        return (a * x - b * y + tx, b * x + a * y + ty)
    }

    @inline(__always)
    func apply(_ p: CGPoint) -> CGPoint {
        let (x, y) = apply(Double(p.x), Double(p.y))
        return CGPoint(x: x, y: y)
    }

    /// a^2 + b^2  (the squared scale factor)
    var det: Double { a * a + b * b }

    var scale: Double { det.squareRoot() }

    func inverse() -> Similarity {
        let d = det
        guard d > 1e-12 else { return .identity }
        let na = a / d
        let nb = -b / d
        let ntx = -(na * tx - nb * ty)
        let nty = -(nb * tx + na * ty)
        return Similarity(a: na, b: nb, tx: ntx, ty: nty)
    }
}

enum FaceAlign {
    /// Standard InsightFace ArcFace 5-point template for 112x112.
    /// Order: left eye, right eye, nose tip, left mouth corner, right mouth corner.
    static let template112: [(Double, Double)] = [
        (38.2946, 51.6963),
        (73.5318, 51.5014),
        (56.0252, 71.7366),
        (41.5493, 92.3655),
        (70.7299, 92.2041)
    ]

    /// Exact InsightFace `estimate_norm` template scaling:
    /// - Multiples of 112 (e.g. 112 for ArcFace w600k_r50): ratio = size / 112, diff_x = 0
    /// - Multiples of 128 (e.g. 128 for inswapper_128, 256 dense, 512 GFPGAN): ratio = size / 128, diff_x = 8 * ratio
    /// Prevents vertical/scale stretch on nose, lips, teeth, and chin.
    static func template(size: Int) -> [CGPoint] {
        if size % 112 == 0 {
            let ratio = Double(size) / 112.0
            return template112.map { CGPoint(x: $0.0 * ratio, y: $0.1 * ratio) }
        } else {
            let ratio = Double(size) / 128.0
            let diffX = 8.0 * ratio
            return template112.map { CGPoint(x: $0.0 * ratio + diffX, y: $0.1 * ratio) }
        }
    }

    /// Least-squares similarity transform mapping `src` -> `dst` (Umeyama, 2D, no reflection).
    static func similarity(from src: [CGPoint], to dst: [CGPoint]) -> Similarity? {
        guard src.count == dst.count, src.count >= 2 else { return nil }
        let n = Double(src.count)

        var sx = 0.0, sy = 0.0, dx = 0.0, dy = 0.0
        for i in 0..<src.count {
            sx += Double(src[i].x); sy += Double(src[i].y)
            dx += Double(dst[i].x); dy += Double(dst[i].y)
        }
        sx /= n; sy /= n; dx /= n; dy /= n

        var numA = 0.0, numB = 0.0, den = 0.0
        for i in 0..<src.count {
            let px = Double(src[i].x) - sx
            let py = Double(src[i].y) - sy
            let qx = Double(dst[i].x) - dx
            let qy = Double(dst[i].y) - dy
            numA += px * qx + py * qy
            numB += px * qy - py * qx
            den += px * px + py * py
        }
        guard den > 1e-9 else { return nil }

        let a = numA / den
        let b = numB / den
        let tx = dx - (a * sx - b * sy)
        let ty = dy - (b * sx + a * sy)

        guard a.isFinite, b.isFinite, tx.isFinite, ty.isFinite else { return nil }
        let s = (a * a + b * b).squareRoot()
        guard s > 1e-4 && s < 1e4 else { return nil }
        return Similarity(a: a, b: b, tx: tx, ty: ty)
    }

    /// v12.3 Huber-IRLS Robust Rigid Upper-Face Weighted Umeyama 2D similarity:
    /// Runs 3-iteration Iteratively Reweighted Least Squares (Huber M-estimator) so a single occluded
    /// landmark (glasses rim, sunglasses, mask, mic, hair strand, hand) CANNOT pull, rotate, or shake
    /// the aligned face transform!
    static func weightedSimilarity(from src: [CGPoint], to dst: [CGPoint], mouthOpenRatio: Float = 0.0) -> Similarity? {
        guard src.count == dst.count, src.count == 5 else {
            return similarity(from: src, to: dst)
        }
        // v19.8 Anti-Scale-Pump Singing/Laughing Lock:
        // When singing, talking, or laughing wide, mouth corners stretch strongly; drop mouth weight
        // cleanly down to 0.02 so the rigid upper skull (2 eyes + nose bridge) locks scale & roll rock-steady!
        // v20.0 Balanced Skull + Lower-Face Lock:
        // Keeps mouthW >= 0.24 so closing one eye during a wink NEVER turns the nose & mouth into a shaking lever arm!
        let open = Double(min(max(mouthOpenRatio, 0.0), 1.0))
        let mouthW = max(0.24, 0.54 - open * 0.30)
        let baseWeights: [Double] = [1.0, 1.0, 0.95, mouthW, mouthW]
        var weights = baseWeights

        let dstEyeDist = max(12.0, hypot(Double(dst[1].x - dst[0].x), Double(dst[1].y - dst[0].y)))
        let huberDelta = dstEyeDist * 0.028

        var bestSim: Similarity? = nil
        for iter in 0..<3 {
            var wSum = 0.0, sx = 0.0, sy = 0.0, dx = 0.0, dy = 0.0
            for i in 0..<5 {
                let w = weights[i]
                wSum += w
                sx += Double(src[i].x) * w; sy += Double(src[i].y) * w
                dx += Double(dst[i].x) * w; dy += Double(dst[i].y) * w
            }
            guard wSum > 1e-6 else { break }
            sx /= wSum; sy /= wSum; dx /= wSum; dy /= wSum

            var numA = 0.0, numB = 0.0, den = 0.0
            for i in 0..<5 {
                let w = weights[i]
                let px = Double(src[i].x) - sx
                let py = Double(src[i].y) - sy
                let qx = Double(dst[i].x) - dx
                let qy = Double(dst[i].y) - dy
                numA += w * (px * qx + py * qy)
                numB += w * (px * qy - py * qx)
                den  += w * (px * px + py * py)
            }
            guard den > 1e-9 else { break }
            let a = numA / den
            let b = numB / den
            let tx = dx - (a * sx - b * sy)
            let ty = dy - (b * sx + a * sy)
            guard a.isFinite, b.isFinite, tx.isFinite, ty.isFinite else { break }
            let s = (a * a + b * b).squareRoot()
            guard s > 1e-4 && s < 1e4 else { break }
            let sim = Similarity(a: a, b: b, tx: tx, ty: ty)
            bestSim = sim

            if iter < 2 {
                // Reweight each landmark with Huber M-estimator to suppress accessory-occluded outliers
                for i in 0..<5 {
                    let (px, py) = sim.apply(Double(src[i].x), Double(src[i].y))
                    let err = hypot(px - Double(dst[i].x), py - Double(dst[i].y))
                    let hW = (err <= huberDelta) ? 1.0 : max(0.12, huberDelta / err)
                    weights[i] = baseWeights[i] * hW
                }
            }
        }
        return bestSim ?? similarity(from: src, to: dst)
    }
}

extension CGRect {
    func expanded(by factor: CGFloat, clampedTo bounds: CGRect) -> CGRect {
        let w = width * factor
        let h = height * factor
        let cx = midX, cy = midY
        let r = CGRect(x: cx - w / 2, y: cy - h / 2, width: w, height: h)
        return r.intersection(bounds)
    }
}
