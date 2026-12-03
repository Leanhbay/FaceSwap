import Foundation
import Vision
import CoreVideo
import CoreImage
import CoreGraphics
import UIKit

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
    let score: Float
    let yawDeg: Double
    let pitchDeg: Double

    var area: CGFloat { box.width * box.height }
    var center: CGPoint { CGPoint(x: box.midX, y: box.midY) }
}

/// Thin wrapper around Vision. No bundled detection model needed -> saves ~340MB.
final class FaceDetector {
    private let request = VNDetectFaceLandmarksRequest()
    private let sequenceHandler = VNSequenceRequestHandler()

    init() {
        request.revision = VNDetectFaceLandmarksRequestRevision3
    }

    func detect(in pixelBuffer: CVPixelBuffer) throws -> [DetectedFace] {
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        try handler.perform([request])
        return try Self.parse(request.results, width: CVPixelBufferGetWidth(pixelBuffer), height: CVPixelBufferGetHeight(pixelBuffer))
    }

    /// Detect on consecutive frames reusing the previous frame as a hint (faster + more stable).
    func detectTracked(in pixelBuffer: CVPixelBuffer) throws -> [DetectedFace] {
        try sequenceHandler.perform([request], on: pixelBuffer, orientation: .up)
        return try Self.parse(request.results, width: CVPixelBufferGetWidth(pixelBuffer), height: CVPixelBufferGetHeight(pixelBuffer))
    }

    private static func parse(_ observations: [VNFaceObservation]?, width: Int, height: Int) throws -> [DetectedFace] {
        guard let observations = observations, !observations.isEmpty else { return [] }
        var out: [DetectedFace] = []
        out.reserveCapacity(observations.count)

        for obs in observations {
            let nb = obs.boundingBox
            let box = CGRect(x: nb.minX * CGFloat(width),
                             y: (1 - nb.maxY) * CGFloat(height),
                             width: nb.width * CGFloat(width),
                             height: nb.height * CGFloat(height))
            guard box.width > 12, box.height > 12 else { continue }

            guard let pts = fivePoints(obs, width: width, height: height) else { continue }
            let contour = facePolygon(obs, width: width, height: height)
            let innerMouth = innerMouthPolygon(obs, width: width, height: height)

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
            out.append(DetectedFace(
                box: box,
                points: pts,
                contourPoints: contour,
                innerMouthPoints: innerMouth,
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

    private static func innerMouthPolygon(_ obs: VNFaceObservation, width: Int, height: Int) -> [CGPoint] {
        guard let inner = obs.landmarks?.innerLips, inner.pointCount >= 4 else { return [] }
        let b = obs.boundingBox
        return inner.normalizedPoints.map { toPixel($0, box: b, width: width, height: height) }
    }

    /// Builds a closed polygon from Vision's faceContour + extrapolated forehead above eyebrows.
    private static func facePolygon(_ obs: VNFaceObservation, width: Int, height: Int) -> [CGPoint] {
        guard let lm = obs.landmarks, let contour = lm.faceContour, contour.pointCount >= 5 else {
            return []
        }
        let b = obs.boundingBox
        var poly = contour.normalizedPoints.map { toPixel($0, box: b, width: width, height: height) }

        var browPts: [CGPoint] = []
        if let rb = lm.rightEyebrow, rb.pointCount > 0 {
            browPts.append(contentsOf: rb.normalizedPoints.reversed().map { toPixel($0, box: b, width: width, height: height) })
        }
        if let lb = lm.leftEyebrow, lb.pointCount > 0 {
            browPts.append(contentsOf: lb.normalizedPoints.reversed().map { toPixel($0, box: b, width: width, height: height) })
        }
        if !browPts.isEmpty {
            let faceH = b.height * CGFloat(height)
            let lift = faceH * 0.14
            let startX = poly.last?.x ?? 0
            let endX = poly.first?.x ?? 0
            let sortedBrows = browPts.sorted { startX > endX ? $0.x > $1.x : $0.x < $1.x }
            for bp in sortedBrows {
                poly.append(CGPoint(x: bp.x, y: bp.y - lift))
            }
        }
        return poly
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

        // Use exact nose tip (end of noseCrest blended with nose centroid) for zero nose/mouth vertical drift
        let nose: CGPoint
        if let crest = lm.noseCrest, crest.pointCount > 0, let tipNorm = crest.normalizedPoints.last {
            let tip = px(tipNorm)
            nose = CGPoint(x: tip.x * 0.72 + noseCenter.x * 0.28,
                           y: tip.y * 0.72 + noseCenter.y * 0.28)
        } else {
            nose = noseCenter
        }

        guard let lips = lm.outerLips, lips.pointCount > 3 else { return nil }
        var leftCorner = px(lips.normalizedPoints[0])
        var rightCorner = leftCorner
        for p in lips.normalizedPoints {
            let q = px(p)
            if q.x < leftCorner.x { leftCorner = q }
            if q.x > rightCorner.x { rightCorner = q }
        }

        let (e1, e2) = eyeL.x <= eyeR.x ? (eyeL, eyeR) : (eyeR, eyeL)
        let (m1, m2) = leftCorner.x <= rightCorner.x ? (leftCorner, rightCorner) : (rightCorner, leftCorner)

        // Geometric sanity guard: prevent collapsed/crossed landmarks from causing warped or distorted swaps
        let eyeDist = hypot(e2.x - e1.x, e2.y - e1.y)
        let mouthDist = hypot(m2.x - m1.x, m2.y - m1.y)
        let eyeMidY = (e1.y + e2.y) * 0.5
        let mouthMidY = (m1.y + m2.y) * 0.5
        let boxW = b.width * CGFloat(width)
        guard eyeDist >= max(6.0, boxW * 0.14),
              mouthDist >= max(4.0, eyeDist * 0.25),
              mouthMidY > eyeMidY + eyeDist * 0.30,
              nose.y > eyeMidY - eyeDist * 0.15,
              nose.y < mouthMidY + eyeDist * 0.15 else {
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

    /// Crops a square-ish thumbnail around a face box.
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
