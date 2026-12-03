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
    /// [left eye, right eye, nose, left mouth corner, right mouth corner]
    let points: [CGPoint]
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
            // Vision: normalized, bottom-left origin
            let nb = obs.boundingBox
            let box = CGRect(x: nb.minX * CGFloat(width),
                             y: (1 - nb.maxY) * CGFloat(height),
                             width: nb.width * CGFloat(width),
                             height: nb.height * CGFloat(height))
            guard box.width > 12, box.height > 12 else { continue }

            guard let pts = fivePoints(obs, width: width, height: height) else { continue }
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
            out.append(DetectedFace(box: box, points: pts, score: obs.confidence, yawDeg: yawDeg, pitchDeg: pitchDeg))
        }
        return out.sorted { $0.area > $1.area }
    }

    private static func fivePoints(_ obs: VNFaceObservation, width: Int, height: Int) -> [CGPoint]? {
        guard let lm = obs.landmarks else { return nil }
        let b = obs.boundingBox

        func toPixel(_ p: CGPoint) -> CGPoint {
            let nx = b.minX + p.x * b.width
            let ny = b.minY + p.y * b.height
            return CGPoint(x: nx * CGFloat(width), y: (1 - ny) * CGFloat(height))
        }

        func centroid(_ region: VNFaceLandmarkRegion2D?) -> CGPoint? {
            guard let region = region, region.pointCount > 0 else { return nil }
            let pts = region.normalizedPoints
            var sx: CGFloat = 0, sy: CGFloat = 0
            for p in pts { sx += p.x; sy += p.y }
            let n = CGFloat(pts.count)
            return toPixel(CGPoint(x: sx / n, y: sy / n))
        }

        guard let eyeL = centroid(lm.leftPupil) ?? centroid(lm.leftEye),
              let eyeR = centroid(lm.rightPupil) ?? centroid(lm.rightEye),
              let nose = centroid(lm.nose) else { return nil }

        // Mouth corners from the outer lips region.
        guard let lips = lm.outerLips, lips.pointCount > 3 else { return nil }
        var leftCorner = toPixel(lips.normalizedPoints[0])
        var rightCorner = leftCorner
        for p in lips.normalizedPoints {
            let q = toPixel(p)
            if q.x < leftCorner.x { leftCorner = q }
            if q.x > rightCorner.x { rightCorner = q }
        }

        // Order by x so the template always matches (left = smaller x in the image).
        let (e1, e2) = eyeL.x <= eyeR.x ? (eyeL, eyeR) : (eyeR, eyeL)
        let (m1, m2) = leftCorner.x <= rightCorner.x ? (leftCorner, rightCorner) : (rightCorner, leftCorner)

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
