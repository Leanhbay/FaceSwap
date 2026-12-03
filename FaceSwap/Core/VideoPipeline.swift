import Foundation
import AVFoundation
import CoreVideo
import CoreImage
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
}

struct SwapOptions {
    var colorMatch: Bool = true
    var hairProtection: Bool = true
    var sharpenStrength: Float = 0.65
    var enhancerBlend: Float = 0.70
    var blendStrength: Double = 0.96
    var maxDimension: CGFloat = 1920
    var trimStartSeconds: Double = 0.0
    var trimEndSeconds: Double = 0.0   // 0 = full video
}

struct PipelineProgress {
    let fraction: Double
    let currentFrame: Int
    let totalFrames: Int
    let etaSeconds: Double?
    let thermalWarning: Bool
}

struct FaceTarget {
    var startTime: CMTime
    var normalizedBox: CGRect
    var embedding: [Float]
}

final class TargetTracker {
    private var boxes: [CGRect?]
    private var euroFilters: [FSOneEuroFilterBridge]
    private var misses: [Int]
    private let embeddings: [[Float]]
    private let seedNormBoxes: [CGRect]

    init(targets: [FaceTarget]) {
        boxes = targets.map { _ -> CGRect? in nil }
        euroFilters = targets.map { _ in FSOneEuroFilterBridge(pointCount: 5, minCutoff: 1.5, beta: 0.025) }
        misses = targets.map { _ in 0 }
        embeddings = targets.map { $0.embedding }
        seedNormBoxes = targets.map { $0.normalizedBox }
    }

    func update(faces: [DetectedFace],
                dt: Double,
                frameWidth: Int,
                frameHeight: Int,
                framePtr: UnsafePointer<UInt8>,
                bpr: Int,
                recognizer: ArcFace?) -> [(targetIndex: Int, face: DetectedFace, smoothPoints: [CGPoint])] {
        guard !faces.isEmpty else {
            for t in 0..<boxes.count {
                misses[t] += 1
                if misses[t] > 4 {
                    boxes[t] = nil
                    euroFilters[t].reset()
                }
            }
            return []
        }

        var result: [(targetIndex: Int, face: DetectedFace, smoothPoints: [CGPoint])] = []
        var used = Set<Int>()
        var faceEmbeddings: [Int: [Float]] = [:]

        func embeddingForFace(_ idx: Int) -> [Float]? {
            if let cached = faceEmbeddings[idx] { return cached }
            guard let rec = recognizer else { return nil }
            let face = faces[idx]
            guard let toFace = FaceAlign.similarity(from: face.points,
                                                    to: FaceAlign.template(size: ArcFace.inputSize)) else { return nil }
            var crop = [Float](repeating: 0, count: ArcFace.inputSize * ArcFace.inputSize * 3)
            ImageOps.warpToFace(base: framePtr,
                                srcWidth: frameWidth, srcHeight: frameHeight, srcBPR: bpr,
                                dstToSrc: toFace.inverse(),
                                size: ArcFace.inputSize,
                                out: &crop)
            guard let emb = try? rec.embedding(planarRGB: crop) else { return nil }
            faceEmbeddings[idx] = emb
            return emb
        }

        for t in 0..<boxes.count {
            var best = -1
            var bestScore: CGFloat = 0

            if let known = boxes[t] {
                for (i, f) in faces.enumerated() where !used.contains(i) {
                    let iou = TargetTracker.iou(known, f.box)
                    if iou > bestScore { bestScore = iou; best = i }
                }
                if bestScore < 0.18 { best = -1; bestScore = 0 }
            }

            if best < 0, !embeddings[t].isEmpty {
                var bestCos: Float = 0.34
                for i in 0..<faces.count where !used.contains(i) {
                    if let emb = embeddingForFace(i) {
                        let sim = MLUtil.cosine(embeddings[t], emb)
                        if sim > bestCos { bestCos = sim; best = i }
                    }
                }
            }

            if best < 0, recognizer == nil {
                let ref = boxes[t] ?? CGRect(
                    x: seedNormBoxes[t].origin.x * CGFloat(frameWidth),
                    y: seedNormBoxes[t].origin.y * CGFloat(frameHeight),
                    width: seedNormBoxes[t].width * CGFloat(frameWidth),
                    height: seedNormBoxes[t].height * CGFloat(frameHeight)
                )
                let refDiag = max(ref.width, ref.height)
                for (i, f) in faces.enumerated() where !used.contains(i) {
                    let dist = hypot(f.center.x - ref.midX, f.center.y - ref.midY)
                    let score = max(0, 1 - dist / max(1, refDiag * 1.25))
                    if score > bestScore { bestScore = score; best = i }
                }
                if bestScore < 0.25 { best = -1 }
            }

            if best >= 0 {
                used.insert(best)
                let f = faces[best]
                if let prevBox = boxes[t], TargetTracker.iou(prevBox, f.box) < 0.25 {
                    euroFilters[t].reset()
                }
                let nsPts = f.points.map { NSValue(cgPoint: $0) }
                let filtered = euroFilters[t].filterPoints(nsPts, dt: max(dt, 1.0 / 60.0)).map { $0.cgPointValue }
                boxes[t] = f.box
                misses[t] = 0
                result.append((targetIndex: t, face: f, smoothPoints: filtered))
            } else {
                misses[t] += 1
                if misses[t] > 4 {
                    boxes[t] = nil
                    euroFilters[t].reset()
                }
            }
        }
        return result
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

    var isCancelled = false

    func process(inputURL: URL,
                 outputURL: URL,
                 sourcePoses: [PoseReferenceFace],
                 targets: [FaceTarget],
                 options: SwapOptions = SwapOptions(),
                 progress: @escaping (PipelineProgress) -> Void) async throws {

        // 1. Storage Pre-Check (>= 3x source video size)
        try checkStorageSpace(for: inputURL)

        let asset = AVURLAsset(url: inputURL)
        guard let videoTrack = try await asset.loadTracks(withMediaType: .video).first else {
            throw PipelineError.noVideoTrack
        }

        let naturalSize = try await videoTrack.load(.naturalSize)
        let preferred = try await videoTrack.load(.preferredTransform)
        let nominalFPS = max(try await videoTrack.load(.nominalFrameRate), 24)
        let fullDur = CMTimeGetSeconds(try await asset.load(.duration))

        let trimStart = max(0.0, min(options.trimStartSeconds, max(0, fullDur - 0.5)))
        let trimEnd = (options.trimEndSeconds > trimStart + 0.3) ? min(options.trimEndSeconds, fullDur) : fullDur
        let clipDuration = max(0.5, trimEnd - trimStart)
        let clipRange = CMTimeRange(
            start: CMTime(seconds: trimStart, preferredTimescale: 600),
            duration: CMTime(seconds: clipDuration, preferredTimescale: 600)
        )

        let exif = VideoPipeline.exifOrientation(preferred)
        let rotated = (exif == .left || exif == .right || exif == .leftMirrored || exif == .rightMirrored)
        var baseW = abs(rotated ? naturalSize.height : naturalSize.width)
        var baseH = abs(rotated ? naturalSize.width : naturalSize.height)

        var scale: CGFloat = 1
        let longest = max(baseW, baseH)
        if options.maxDimension > 0 && longest > options.maxDimension {
            scale = options.maxDimension / longest
        }
        let outW = max(2, Int((baseW * scale).rounded()) & ~1)
        let outH = max(2, Int((baseH * scale).rounded()) & ~1)

        // 2. Load Core ML models
        let swapper = try FaceSwapper(swapperURL: try req(FaceModels.swapper, "inswapper"),
                                      emapURL: try req(FaceModels.emap, "emap.bin"))
        let recognizer = try? ArcFace(url: try req(FaceModels.recognizer, "w600k_r50"))
        let enhancer: FaceEnhancer? = (options.enhancerBlend > 0.05 && FaceModels.enhancer != nil)
            ? (try? FaceEnhancer(url: FaceModels.enhancer!))
            : nil

        // Pre-prepare C++ pose-aware arrays
        let nsEmbs = sourcePoses.map { $0.embedding.map { NSNumber(value: $0) } }
        let nsYaws = sourcePoses.map { NSNumber(value: $0.yawDeg) }
        let nsPitches = sourcePoses.map { NSNumber(value: $0.pitchDeg) }
        let singleLatent = swapper.latent(from: sourcePoses.first?.embedding ?? [])
        swapper.setLatent(singleLatent)

        let faceSize = FaceSwapper.faceSize
        let mask128 = ImageOps.faceMask(size: faceSize)
        let mask512 = enhancer != nil ? ImageOps.faceMask(size: FaceEnhancer.inputSize) : []
        var faceBuf = [Float](repeating: 0, count: faceSize * faceSize * 3)
        var origBuf = [Float](repeating: 0, count: faceSize * faceSize * 3)

        // 3. Reader & Writer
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

        let bitrate = max(4_800_000, Int(Double(outW * outH) * 0.15))
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: outW,
            AVVideoHeightKey: outH,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: bitrate,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                AVVideoMaxKeyFrameIntervalKey: 60
            ]
        ]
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

        guard writer.startWriting() else {
            throw PipelineError.writerFailed(writer.error?.localizedDescription ?? "startWriting")
        }
        writer.startSession(atSourceTime: .zero)
        guard reader.startReading() else {
            throw PipelineError.readerFailed(reader.error?.localizedDescription ?? "startReading")
        }

        let tracker = TargetTracker(targets: targets)
        let totalFrames = max(1, Int((clipDuration * Double(nominalFPS)).rounded()))
        let nominalDt = 1.0 / Double(nominalFPS)
        var frameIndex = 0
        let startWallTime = Date()
        let bounds = CGRect(x: 0, y: 0, width: outW, height: outH)

        while reader.status == .reading {
            if isCancelled {
                reader.cancelReading()
                writer.cancelWriting()
                try? FileManager.default.removeItem(at: tempURL)
                throw PipelineError.cancelled
            }
            guard let sample = videoOut.copyNextSampleBuffer() else { break }

            let rawPTS = CMSampleBufferGetPresentationTimeStamp(sample)
            let relPTS = CMTimeSubtract(rawPTS, clipRange.start)
            let outPTS = CMTimeCompare(relPTS, .zero) < 0 ? .zero : relPTS

            // Thermal guard: gentle breather if device gets critically hot
            let thermal = ProcessInfo.processInfo.thermalState
            if thermal == .critical {
                try await Task.sleep(nanoseconds: 25_000_000)
            }

            let dstBuffer = autoreleasepool { () -> CVPixelBuffer? in
                guard let srcBuffer = CMSampleBufferGetImageBuffer(sample),
                      let pool = adaptor.pixelBufferPool else { return nil }
                var dstOut: CVPixelBuffer?
                guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &dstOut) == kCVReturnSuccess,
                      let dst = dstOut else { return nil }

                let ci = CIImage(cvPixelBuffer: srcBuffer).oriented(forExifOrientation: exif)
                let extent = ci.extent
                let shifted = ci.transformed(by: CGAffineTransform(translationX: -extent.origin.x,
                                                                   y: -extent.origin.y))
                let scaled = shifted.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
                ciContext.render(scaled, to: dst, bounds: bounds, colorSpace: CGColorSpaceCreateDeviceRGB())

                let faces = (try? detector.detectTracked(in: dst)) ?? []
                if !faces.isEmpty {
                    CVPixelBufferLockBaseAddress(dst, [])
                    if let base = CVPixelBufferGetBaseAddress(dst) {
                        let bpr = CVPixelBufferGetBytesPerRow(dst)
                        let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * outH)

                        let matches = tracker.update(
                            faces: faces,
                            dt: nominalDt,
                            frameWidth: outW,
                            frameHeight: outH,
                            framePtr: UnsafePointer(ptr),
                            bpr: bpr,
                            recognizer: recognizer
                        )

                        for m in matches {
                            // Pose-Aware 5-angle embedding interpolation via C++
                            if sourcePoses.count > 1 {
                                let blendedNS = FSPoseIdentityBlender.interpolateEmbeddings(
                                    nsEmbs,
                                    yawsDeg: nsYaws,
                                    pitchesDeg: nsPitches,
                                    targetYawDeg: m.face.yawDeg,
                                    targetPitchDeg: m.face.pitchDeg
                                )
                                let blendedEmb = blendedNS.map { $0.floatValue }
                                if blendedEmb.count == 512 {
                                    swapper.setLatent(swapper.latent(from: blendedEmb))
                                }
                            }

                            guard let toFace = FaceAlign.similarity(from: m.smoothPoints,
                                                                    to: FaceAlign.template(size: faceSize)) else { continue }

                            ImageOps.warpToFace(base: UnsafePointer(ptr),
                                                srcWidth: outW, srcHeight: outH, srcBPR: bpr,
                                                dstToSrc: toFace.inverse(),
                                                size: faceSize,
                                                out: &origBuf)

                            if let swapped = try? swapper.swap(target: origBuf) {
                                faceBuf = swapped
                                // GPU Metal Compute Shader: CIE LAB Color Transfer + CAS Sharpen + Film Grain + Hair Protection
                                metalProcessor.process(
                                    orig: origBuf,
                                    gen: &faceBuf,
                                    mask: mask128,
                                    size: faceSize,
                                    colorMatch: options.colorMatch,
                                    sharpenAmount: options.sharpenStrength,
                                    grainAmount: 0.16,
                                    hairProtect: options.hairProtection
                                )

                                // Optional 512x512 GFPGAN Enhancer pass
                                if let enh = enhancer,
                                   let res = try? enh.enhance(face128: faceBuf, weight: options.enhancerBlend),
                                   let toFace512 = FaceAlign.similarity(from: m.smoothPoints,
                                                                        to: FaceAlign.template(size: res.size)) {
                                    ImageOps.pasteBack(frame: ptr, width: outW, height: outH, bpr: bpr,
                                                       faceToFrame: toFace512.inverse(),
                                                       face: res.pixels, size: res.size, mask: mask512,
                                                       strength: options.blendStrength)
                                } else {
                                    ImageOps.pasteBack(frame: ptr, width: outW, height: outH, bpr: bpr,
                                                       faceToFrame: toFace.inverse(),
                                                       face: faceBuf, size: faceSize, mask: mask128,
                                                       strength: options.blendStrength)
                                }
                            }
                        }
                    }
                    CVPixelBufferUnlockBaseAddress(dst, [])
                }
                return dst
            }

            guard let dst = dstBuffer else { throw PipelineError.writerFailed("pool exhausted") }

            while !writerInput.isReadyForMoreMediaData {
                try await Task.sleep(nanoseconds: 2_000_000)
                if writer.status == .failed { break }
            }
            if writer.status == .failed {
                throw PipelineError.writerFailed(writer.error?.localizedDescription ?? "unknown")
            }
            if !adaptor.append(dst, withPresentationTime: outPTS) {
                throw PipelineError.writerFailed(writer.error?.localizedDescription ?? "append")
            }

            frameIndex += 1
            if frameIndex % 3 == 0 || frameIndex == totalFrames {
                let frac = min(0.97, Double(frameIndex) / Double(totalFrames))
                let elapsed = Date().timeIntervalSince(startWallTime)
                let eta: Double? = (frameIndex >= 12 && frac > 0.01) ? max(0, elapsed * (1.0 - frac) / frac) : nil
                progress(PipelineProgress(fraction: frac,
                                          currentFrame: frameIndex,
                                          totalFrames: totalFrames,
                                          etaSeconds: eta,
                                          thermalWarning: thermal == .serious || thermal == .critical))
            }
        }

        writerInput.markAsFinished()
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            writer.finishWriting {
                if writer.status == .completed {
                    cont.resume()
                } else {
                    cont.resume(throwing: PipelineError.writerFailed(writer.error?.localizedDescription ?? "finishWriting"))
                }
            }
        }

        // 4. Passthrough audio mux with exact trimmed timeRange + moov-at-front
        try await mux(videoURL: tempURL, original: asset, audioRange: clipRange, outputURL: outputURL)
        try? FileManager.default.removeItem(at: tempURL)

        // 5. Post-Export Verification (file exists, > 0 bytes, playable)
        let attrs = try? FileManager.default.attributesOfItem(atPath: outputURL.path)
        let fSize = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
        let outAsset = AVURLAsset(url: outputURL)
        let playable = (try? await outAsset.load(.isPlayable)) ?? false
        guard fSize > 1024, playable else {
            throw PipelineError.outputCorrupted
        }

        progress(PipelineProgress(fraction: 1.0, currentFrame: frameIndex, totalFrames: max(frameIndex, 1), etaSeconds: 0, thermalWarning: false))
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
              let vTrack = comp.addMutableTrack(withMediaType: .video,
                                                preferredTrackID: kCMPersistentTrackID_Invalid) else {
            throw PipelineError.exportFailed
        }
        let vDur = try await videoAsset.load(.duration)
        try vTrack.insertTimeRange(CMTimeRange(start: .zero, duration: vDur), of: srcVideo, at: .zero)

        if let srcAudio = try await original.loadTracks(withMediaType: .audio).first,
           let aTrack = comp.addMutableTrack(withMediaType: .audio,
                                             preferredTrackID: kCMPersistentTrackID_Invalid) {
            let useDur = CMTimeCompare(audioRange.duration, vDur) < 0 ? audioRange.duration : vDur
            let safeRange = CMTimeRange(start: audioRange.start, duration: useDur)
            try? aTrack.insertTimeRange(safeRange, of: srcAudio, at: .zero)
        }

        try? FileManager.default.removeItem(at: outputURL)
        guard let export = AVAssetExportSession(asset: comp, presetName: AVAssetExportPresetPassthrough) else {
            throw PipelineError.exportFailed
        }
        export.outputURL = outputURL
        export.outputFileType = .mp4
        export.shouldOptimizeForNetworkUse = true

        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            export.exportAsynchronously {
                if export.status == .completed {
                    cont.resume()
                } else {
                    cont.resume(throwing: export.error ?? PipelineError.exportFailed)
                }
            }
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
