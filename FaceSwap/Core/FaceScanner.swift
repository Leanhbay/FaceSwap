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
    let geometry: FaceGeometryMetrics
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
        // v12.3 Fast-Scan: snap to nearest H.264/HEVC keyframe (~0.85s tolerance) and decode at 960px (4x fewer pixels -> 5-8x faster!)
        let tol = CMTime(seconds: min(0.85, max(0.25, total * 0.04)), preferredTimescale: 600)
        generator.requestedTimeToleranceBefore = tol
        generator.requestedTimeToleranceAfter = tol
        generator.maximumSize = CGSize(width: 960, height: 960)

        var found: [FaceCandidate] = []
        var staleFrames = 0

        for i in 0..<sampleCount {
            let t = total * (Double(i) + 0.5) / Double(sampleCount)
            let time = CMTime(seconds: t, preferredTimescale: 600)
            guard let cg = try? await generator.image(at: time).image else { continue }

            let buffer = try Self.pixelBuffer(from: cg)
            // Fast full-frame Vision first; only run heavy SCRFD + 2x2 tile deep scan if no face found!
            var faces = (try? detector.detect(in: buffer, deepSmallFaceScan: false)) ?? []
            if faces.isEmpty {
                faces = (try? detector.detect(in: buffer, deepSmallFaceScan: true)) ?? []
            }
            guard !faces.isEmpty else { continue }
            let countBefore = found.count

            for face in faces {
                // skip tiny background faces
                let minSide = max(16.0, min(CGFloat(cg.width), CGFloat(cg.height)) * 0.018)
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

                // Multi-pass identity consolidation: merge repeated sightings into an averaged L2 embedding
                // and keep the clearest, most front-facing frame as each person's reference thumbnail.
                var matchedIdx: Int? = nil
                var bestSim: Float = 0.42
                for (idx, existing) in found.enumerated() {
                    let sim = MLUtil.cosine(existing.embedding, emb)
                    if sim > bestSim {
                        bestSim = sim
                        matchedIdx = idx
                    }
                }
                if let mIdx = matchedIdx {
                    var avgEmb = found[mIdx].embedding
                    // Quality-weighted embedding consolidation (front-facing sharp sightings carry higher weight)
                    let frontScore = max(0.25, 1.0 - min(abs(Float(face.yawDeg)), 60.0) / 80.0)
                    let qWeight = min(max(0.18 + 0.22 * frontScore * face.score, 0.15), 0.38)
                    if avgEmb.count == emb.count {
                        var nSq: Float = 0
                        for k in 0..<avgEmb.count {
                            avgEmb[k] = avgEmb[k] * (1.0 - qWeight) + emb[k] * qWeight
                            nSq += avgEmb[k] * avgEmb[k]
                        }
                        let inv = nSq > 1e-12 ? 1.0 / sqrt(nSq) : 1.0
                        for k in 0..<avgEmb.count { avgEmb[k] *= inv }
                    }
                    let betterFrame = face.box.width > found[mIdx].box.width * 1.08 && abs(face.yawDeg) < 28.0
                    let bestThumb = betterFrame ? (FrameImage.thumbnail(from: buffer, face: face.box) ?? found[mIdx].image) : found[mIdx].image
                    let bestBox = betterFrame ? face.box : found[mIdx].box
                    let bestNorm = betterFrame ? CGRect(x: face.box.origin.x / CGFloat(cg.width),
                                                        y: face.box.origin.y / CGFloat(cg.height),
                                                        width: face.box.width / CGFloat(cg.width),
                                                        height: face.box.height / CGFloat(cg.height)) : found[mIdx].normalizedBox
                    let bestTime = betterFrame ? time : found[mIdx].time
                    found[mIdx] = FaceCandidate(image: bestThumb,
                                                box: bestBox,
                                                normalizedBox: bestNorm,
                                                time: bestTime,
                                                embedding: avgEmb,
                                                geometry: betterFrame ? face.geometry : found[mIdx].geometry)
                    continue
                }

                guard found.count < maxFaces else { continue }
                guard let thumb = FrameImage.thumbnail(from: buffer, face: face.box) else { continue }
                let normBox = CGRect(x: face.box.origin.x / CGFloat(cg.width),
                                     y: face.box.origin.y / CGFloat(cg.height),
                                     width: face.box.width / CGFloat(cg.width),
                                     height: face.box.height / CGFloat(cg.height))
                found.append(FaceCandidate(image: thumb,
                                           box: face.box,
                                           normalizedBox: normBox,
                                           time: time,
                                           embedding: emb,
                                           geometry: face.geometry))
            }
            if found.count > countBefore {
                staleFrames = 0
            } else if !found.isEmpty {
                staleFrames += 1
            }
            // Early exit once we've scanned >= 8 evenly-spread frames and found no new distinct person for 5 frames
            if i >= 7 && !found.isEmpty && staleFrames >= 5 {
                break
            }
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
