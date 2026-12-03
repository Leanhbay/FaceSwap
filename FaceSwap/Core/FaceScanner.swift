import Foundation
import AVFoundation
import UIKit
import CoreVideo
import CoreImage

/// One face found in the video, shown as a thumbnail the user can pick.
struct FaceCandidate: Identifiable {
    let id = UUID()
    let image: UIImage
    let box: CGRect
    /// Resolution-independent normalized box in [0...1] top-left coords
    let normalizedBox: CGRect
    let time: CMTime
    let embedding: [Float]
}

/// Scans a handful of frames spread across the video and collects up to `maxFaces`
/// distinct people (deduplicated by ArcFace embedding, so the same person at
/// different timestamps shows up once).
final class FaceScanner {
    private let detector = FaceDetector()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    func scan(url: URL, maxFaces: Int = 5, sampleCount: Int = 12) async throws -> [FaceCandidate] {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw PipelineError.noVideoTrack
        }
        let duration = try await asset.load(.duration)
        let total = CMTimeGetSeconds(duration)
        guard total > 0.05 else { return [] }

        let recognizer = try ArcFace(url: try requireModel(FaceModels.recognizer, "w600k_r50"))
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.requestedTimeToleranceBefore = CMTime(seconds: 0.15, preferredTimescale: 600)
        generator.requestedTimeToleranceAfter = CMTime(seconds: 0.15, preferredTimescale: 600)
        generator.maximumSize = CGSize(width: 1280, height: 1280)

        var found: [FaceCandidate] = []

        for i in 0..<sampleCount {
            let t = total * (Double(i) + 0.5) / Double(sampleCount)
            let time = CMTime(seconds: t, preferredTimescale: 600)
            guard let cg = try? await generator.image(at: time).image else { continue }

            let buffer = try Self.pixelBuffer(from: cg)
            guard let faces = try? detector.detect(in: buffer), !faces.isEmpty else { continue }

            for face in faces {
                // skip tiny background faces
                let minSide = min(CGFloat(cg.width), CGFloat(cg.height)) * 0.06
                if face.box.width < minSide { continue }

                guard let toFace = FaceAlign.similarity(from: face.points,
                                                        to: FaceAlign.template(size: ArcFace.inputSize)) else { continue }

                var crop = [Float](repeating: 0, count: ArcFace.inputSize * ArcFace.inputSize * 3)
                CVPixelBufferLockBaseAddress(buffer, .readOnly)
                let warpedOK: Bool
                if let base = CVPixelBufferGetBaseAddress(buffer) {
                    let bpr = CVPixelBufferGetBytesPerRow(buffer)
                    ImageOps.warpToFace(base: UnsafePointer(base.bindMemory(to: UInt8.self, capacity: bpr * cg.height)),
                                        srcWidth: cg.width, srcHeight: cg.height,
                                        srcBPR: bpr,
                                        dstToSrc: toFace.inverse(),
                                        size: ArcFace.inputSize,
                                        out: &crop)
                    warpedOK = true
                } else {
                    warpedOK = false
                }
                CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
                guard warpedOK else { continue }
                guard let emb = try? recognizer.embedding(planarRGB: crop) else { continue }

                // dedupe
                var duplicate = false
                for existing in found where MLUtil.cosine(existing.embedding, emb) > 0.42 {
                    duplicate = true
                    break
                }
                if duplicate { continue }

                guard let thumb = FrameImage.thumbnail(from: buffer, face: face.box) else { continue }
                let normBox = CGRect(x: face.box.origin.x / CGFloat(cg.width),
                                     y: face.box.origin.y / CGFloat(cg.height),
                                     width: face.box.width / CGFloat(cg.width),
                                     height: face.box.height / CGFloat(cg.height))
                found.append(FaceCandidate(image: thumb,
                                           box: face.box,
                                           normalizedBox: normBox,
                                           time: time,
                                           embedding: emb))
                if found.count >= maxFaces { break }
            }
            if found.count >= maxFaces { break }
        }

        // biggest face first
        return found.sorted { $0.box.width > $1.box.width }
    }

    private func requireModel(_ url: URL?, _ name: String) throws -> URL {
        guard let url = url else { throw ModelError.missing(name) }
        return url
    }

    static func pixelBuffer(from cg: CGImage) throws -> CVPixelBuffer {
        let w = cg.width, h = cg.height
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
        ]
        let status = CVPixelBufferCreate(kCFAllocatorDefault, w, h,
                                         kCVPixelFormatType_32BGRA,
                                         attrs as CFDictionary, &pb)
        guard status == kCVReturnSuccess, let buffer = pb else {
            throw PipelineError.readerFailed("CVPixelBufferCreate \(status)")
        }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let ctx = CGContext(data: CVPixelBufferGetBaseAddress(buffer),
                                  width: w, height: h,
                                  bitsPerComponent: 8,
                                  bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue) else {
            throw PipelineError.readerFailed("CGContext")
        }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        return buffer
    }
}
