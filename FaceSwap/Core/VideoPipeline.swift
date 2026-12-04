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

    init(yawDeg: Double, pitchDeg: Double, embedding: [Float], geometry: FaceGeometryMetrics = .neutral) {
        self.yawDeg = yawDeg
        self.pitchDeg = pitchDeg
        self.embedding = embedding
        self.geometry = geometry
    }
}

struct SwapOptions {
    var colorMatch: Bool = true
    var hairProtection: Bool = true
    var occlusionShield: Bool = true
    var expressionRelief: Bool = true
    var vfxRealism: Bool = true
    var faceWidthScale: Float = 1.0    // 0.90 (hẹp) .. 1.10 (rộng)
    var faceHeightScale: Float = 1.0   // 0.90 (ngắn) .. 1.10 (dài)
    var autoProportionMatch: Bool = true
    var highIdentityBoost: Bool = false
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
    /// Optional per-person source face poses (falls back to global sourcePoses if empty).
    var sourcePoses: [PoseReferenceFace] = []
}

final class TargetTracker {
    private var boxes: [CGRect?]
    private var prevPoints: [[CGPoint]?]
    private var euroFilters: [FSOneEuroFilterBridge]
    private var misses: [Int]
    private let embeddings: [[Float]]
    private let seedNormBoxes: [CGRect]

    init(targets: [FaceTarget]) {
        boxes = targets.map { _ -> CGRect? in nil }
        prevPoints = targets.map { _ -> [CGPoint]? in nil }
        euroFilters = targets.map { _ in FSOneEuroFilterBridge(pointCount: 5, minCutoff: 1.35, beta: 0.020) }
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
                if misses[t] > 8 {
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
                if bestScore < 0.14 { best = -1; bestScore = 0 }

                // Small-face center-proximity fallback (prevents dropping tiny distant faces that shift by >15px)
                if best < 0 {
                    let maxDist = max(known.width, known.height) * 1.85
                    var bestProx: CGFloat = 0
                    for (i, f) in faces.enumerated() where !used.contains(i) {
                        let dist = hypot(f.center.x - known.midX, f.center.y - known.midY)
                        let sizeRatio = min(f.box.width, known.width) / max(1, max(f.box.width, known.width))
                        if dist < maxDist && sizeRatio > 0.45 {
                            let score = (1.0 - dist / maxDist) * sizeRatio
                            if score > bestProx { bestProx = score; best = i }
                        }
                    }
                }
            }

            if best < 0, !embeddings[t].isEmpty {
                var bestCos: Float = 0.27 // Sensitive threshold handles both close-up and small/distant faces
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
                    prevPoints[t] = nil
                }
                var candidatePts = f.points
                // Outlier scale-jump guard: dampen sudden landmark distortion during fast turn or partial occlusion
                if let prev = prevPoints[t], prev.count == 5, candidatePts.count == 5 {
                    let prevEye = max(1.0, hypot(prev[1].x - prev[0].x, prev[1].y - prev[0].y))
                    let currEye = max(1.0, hypot(candidatePts[1].x - candidatePts[0].x, candidatePts[1].y - candidatePts[0].y))
                    let scaleRatio = currEye / prevEye
                    if scaleRatio < 0.72 || scaleRatio > 1.35 {
                        candidatePts = zip(prev, candidatePts).map { p, c in
                            CGPoint(x: p.x * 0.65 + c.x * 0.35, y: p.y * 0.65 + c.y * 0.35)
                        }
                    }
                }
                let nsPts = candidatePts.map { NSValue(cgPoint: $0) }
                let filtered = euroFilters[t].filterPoints(nsPts, dt: max(dt, 1.0 / 60.0)).map { $0.cgPointValue }
                boxes[t] = f.box
                prevPoints[t] = filtered
                misses[t] = 0
                result.append((targetIndex: t, face: f, smoothPoints: filtered))
            } else {
                misses[t] += 1
                if misses[t] > 8 {
                    boxes[t] = nil
                    prevPoints[t] = nil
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

        let maxClipSeconds = 300.0 // Hỗ trợ tối đa 5 phút (300 giây)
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

        // Pre-prepare per-target C++ pose-aware source arrays (supports different source faces for each person in video!)
        struct PreparedSource {
            let poses: [PoseReferenceFace]
            let nsEmbs: [[NSNumber]]
            let nsYaws: [NSNumber]
            let nsPitches: [NSNumber]
            let singleLatent: [Float]
        }
        let targetSources: [PreparedSource] = targets.map { t in
            let p = t.sourcePoses.isEmpty ? sourcePoses : t.sourcePoses
            return PreparedSource(
                poses: p,
                nsEmbs: p.map { $0.embedding.map { NSNumber(value: $0) } },
                nsYaws: p.map { NSNumber(value: $0.yawDeg) },
                nsPitches: p.map { NSNumber(value: $0.pitchDeg) },
                singleLatent: swapper.latent(from: p.first?.embedding ?? [])
            )
        }

        let faceSize = FaceSwapper.faceSize
        let denseSize = 256 // 65,536 pixels/face/frame (~2M+ pixels/sec @ 30fps)
        let baseMaskDense = ImageOps.faceMask(size: denseSize)
        let baseMask512 = enhancer != nil ? ImageOps.faceMask(size: FaceEnhancer.inputSize) : []
        var origBuf128 = [Float](repeating: 0, count: faceSize * faceSize * 3)
        var origBufDense = [Float](repeating: 0, count: denseSize * denseSize * 3)
        var faceBufDense = [Float](repeating: 0, count: denseSize * denseSize * 3)
        var visMaskDense = [Float](repeating: 0, count: denseSize * denseSize)
        var origBuf512 = enhancer != nil ? [Float](repeating: 0, count: FaceEnhancer.inputSize * FaceEnhancer.inputSize * 3) : []
        var visMask512 = enhancer != nil ? [Float](repeating: 0, count: FaceEnhancer.inputSize * FaceEnhancer.inputSize) : []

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

        let bitrate = max(8_000_000, Int(Double(outW * outH) * 0.22))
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
        var prevFaceCache: [Int: [Float]] = [:]
        var prevCenterCache: [Int: CGPoint] = [:]
        var smoothRatioCache: [Int: SIMD2<Float>] = [:]
        var prevLumaCache: [Int: Float] = [:]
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

                let ci = CIImage(cvPixelBuffer: srcBuffer).oriented(exif)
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
                            let srcInfo = targetSources[m.targetIndex]
                            if srcInfo.poses.count > 1 {
                                let blendedNS = FSPoseIdentityBlender.interpolateEmbeddings(
                                    srcInfo.nsEmbs,
                                    yawsDeg: srcInfo.nsYaws,
                                    pitchesDeg: srcInfo.nsPitches,
                                    targetYawDeg: m.face.yawDeg,
                                    targetPitchDeg: m.face.pitchDeg
                                )
                                let blendedEmb = blendedNS.map { $0.floatValue }
                                if blendedEmb.count == 512 {
                                    swapper.setLatent(swapper.latent(from: blendedEmb))
                                } else {
                                    swapper.setLatent(srcInfo.singleLatent)
                                }
                            } else {
                                swapper.setLatent(srcInfo.singleLatent)
                            }

                            guard let toFace128 = FaceAlign.similarity(from: m.smoothPoints,
                                                                       to: FaceAlign.template(size: faceSize)),
                                  let toFaceDense = FaceAlign.similarity(from: m.smoothPoints,
                                                                         to: FaceAlign.template(size: denseSize)) else { continue }

                            ImageOps.warpToFace(base: UnsafePointer(ptr),
                                                srcWidth: outW, srcHeight: outH, srcBPR: bpr,
                                                dstToSrc: toFace128.inverse(),
                                                size: faceSize,
                                                out: &origBuf128)

                            // Compute directional head velocity in aligned face space for authentic motion-blur matching
                            let currCenter = m.face.center
                            var motionVec = SIMD2<Float>(0, 0)
                            if let prevC = prevCenterCache[m.targetIndex] {
                                let (fx0, fy0) = toFaceDense.apply(Double(prevC.x), Double(prevC.y))
                                let (fx1, fy1) = toFaceDense.apply(Double(currCenter.x), Double(currCenter.y))
                                motionVec = SIMD2<Float>(Float(fx1 - fx0), Float(fy1 - fy0))
                            }
                            prevCenterCache[m.targetIndex] = currCenter

                            // Auto Anthropometric Ratio Matching: compares source photo vs video face width/length
                            var effWidthScale = options.faceWidthScale
                            var effHeightScale = options.faceHeightScale
                            if options.autoProportionMatch, let srcGeom = srcInfo.poses.first?.geometry {
                                let rawW = min(max(srcGeom.jawWidthRatio / max(m.face.geometry.jawWidthRatio, 0.5), 0.92), 1.08)
                                let rawH = min(max(srcGeom.faceLengthRatio / max(m.face.geometry.faceLengthRatio, 0.5), 0.92), 1.08)
                                let prevR = smoothRatioCache[m.targetIndex] ?? SIMD2<Float>(rawW, rawH)
                                let smR = SIMD2<Float>(prevR.x * 0.80 + rawW * 0.20, prevR.y * 0.80 + rawH * 0.20)
                                smoothRatioCache[m.targetIndex] = smR
                                effWidthScale = min(max(smR.x * options.faceWidthScale, 0.88), 1.12)
                                effHeightScale = min(max(smR.y * options.faceHeightScale, 0.88), 1.12)
                            }

                            if var swapped128 = try? swapper.swap(target: origBuf128) {
                                // Dual-Pass Identity Refinement: boosts resemblance to source photo while preserving live video expression
                                if options.highIdentityBoost, options.blendStrength >= 0.88,
                                   let refined = try? swapper.swap(target: swapped128),
                                   refined.count == swapped128.count {
                                    for idxR in 0..<swapped128.count {
                                        swapped128[idxR] = swapped128[idxR] * 0.72 + refined[idxR] * 0.28
                                    }
                                }
                                // Optional 512x512 GFPGAN Enhancer + 512x512 GPU Occlusion Shield
                                if let enh = enhancer,
                                   let res = try? enh.enhance(face128: swapped128, weight: options.enhancerBlend),
                                   let toFace512 = FaceAlign.similarity(from: m.smoothPoints,
                                                                        to: FaceAlign.template(size: res.size)) {
                                    ImageOps.warpToFace(base: UnsafePointer(ptr),
                                                        srcWidth: outW, srcHeight: outH, srcBPR: bpr,
                                                        dstToSrc: toFace512.inverse(),
                                                        size: res.size,
                                                        out: &origBuf512)
                                    var contourMask512 = ImageOps.denseFaceMask(
                                        size: res.size,
                                        baseMask: baseMask512,
                                        contourInFrame: m.face.contourPoints,
                                        frameToFace: toFace512
                                    )
                                    ImageOps.applyInnerMouthPreservation(
                                        mask: &contourMask512,
                                        size: res.size,
                                        innerMouthInFrame: m.face.innerMouthPoints,
                                        frameToFace: toFace512
                                    )
                                    var enhanced512 = res.pixels
                                    ImageOps.sanitizePlanar(&enhanced512)
                                    metalProcessor.processDense(
                                        orig: origBuf512,
                                        gen: &enhanced512,
                                        baseMask: contourMask512,
                                        outMask: &visMask512,
                                        size: res.size,
                                        colorMatch: options.colorMatch,
                                        sharpenAmount: options.sharpenStrength * 0.45,
                                        grainAmount: 0.14,
                                        hairProtect: options.hairProtection,
                                        occlusionShield: options.occlusionShield,
                                        expressionRelief: options.expressionRelief,
                                        expression: m.face.expression,
                                        motionBlur: motionVec,
                                        vfxRealism: options.vfxRealism,
                                        faceWidthScale: effWidthScale,
                                        faceHeightScale: effHeightScale,
                                        yawDeg: m.face.yawDeg
                                    )
                                    if let prev = prevFaceCache[m.targetIndex], prev.count == enhanced512.count {
                                        ImageOps.temporalStabilize(current: &enhanced512, previous: prev, alpha: 0.84)
                                    }
                                    prevFaceCache[m.targetIndex] = enhanced512
                                    ImageOps.pasteBack(frame: ptr, width: outW, height: outH, bpr: bpr,
                                                       faceToFrame: toFace512.inverse(),
                                                       face: enhanced512, size: res.size, mask: visMask512,
                                                       strength: options.blendStrength)
                                } else {
                                    // Dense 256x256 real-frame crop + Catmull-Rom bicubic upscale + 3-stage Metal GPU Occlusion & Detail Pipeline
                                    ImageOps.warpToFace(base: UnsafePointer(ptr),
                                                        srcWidth: outW, srcHeight: outH, srcBPR: bpr,
                                                        dstToSrc: toFaceDense.inverse(),
                                                        size: denseSize,
                                                        out: &origBufDense)
                                    var cleanSwap = swapped128
                                    ImageOps.sanitizePlanar(&cleanSwap)
                                    // Corrupt-frame luminance sanity guard: if CoreML produced an anomalous black/white flash, hold previous clean frame
                                    var sMean: Float = 0
                                    let sampleStep = 17
                                    var sCnt: Float = 0
                                    for si in stride(from: 0, to: cleanSwap.count, by: sampleStep) {
                                        sMean += cleanSwap[si]; sCnt += 1
                                    }
                                    sMean /= max(sCnt, 1)
                                    if (sMean < 0.025 || sMean > 0.975), let prev = prevFaceCache[m.targetIndex], prev.count == faceBufDense.count {
                                        faceBufDense = prev
                                        ImageOps.pasteBack(frame: ptr, width: outW, height: outH, bpr: bpr,
                                                           faceToFrame: toFaceDense.inverse(),
                                                           face: faceBufDense, size: denseSize, mask: visMaskDense,
                                                           strength: options.blendStrength)
                                        continue
                                    }
                                    ImageOps.upscaleBicubic(src: cleanSwap,
                                                            fromSize: faceSize,
                                                            toSize: denseSize,
                                                            out: &faceBufDense)
                                    var contourMaskDense = ImageOps.denseFaceMask(
                                        size: denseSize,
                                        baseMask: baseMaskDense,
                                        contourInFrame: m.face.contourPoints,
                                        frameToFace: toFaceDense
                                    )
                                    ImageOps.applyInnerMouthPreservation(
                                        mask: &contourMaskDense,
                                        size: denseSize,
                                        innerMouthInFrame: m.face.innerMouthPoints,
                                        frameToFace: toFaceDense
                                    )
                                    metalProcessor.processDense(
                                        orig: origBufDense,
                                        gen: &faceBufDense,
                                        baseMask: contourMaskDense,
                                        outMask: &visMaskDense,
                                        size: denseSize,
                                        colorMatch: options.colorMatch,
                                        sharpenAmount: options.sharpenStrength,
                                        grainAmount: 0.14,
                                        hairProtect: options.hairProtection,
                                        occlusionShield: options.occlusionShield,
                                        expressionRelief: options.expressionRelief,
                                        expression: m.face.expression,
                                        motionBlur: motionVec,
                                        vfxRealism: options.vfxRealism,
                                        faceWidthScale: effWidthScale,
                                        faceHeightScale: effHeightScale,
                                        yawDeg: m.face.yawDeg
                                    )
                                    // Strobe/Flash-lighting guard: instantly bypass temporal lag on sudden exposure jumps (> 0.12 luma)
                                    var origLuma: Float = 0
                                    let lStep = 31
                                    var lCnt: Float = 0
                                    for li in stride(from: 0, to: origBufDense.count, by: lStep) {
                                        origLuma += origBufDense[li]; lCnt += 1
                                    }
                                    origLuma /= max(lCnt, 1)
                                    let prevLuma = prevLumaCache[m.targetIndex] ?? origLuma
                                    let isFlashJump = abs(origLuma - prevLuma) > 0.11
                                    prevLumaCache[m.targetIndex] = origLuma

                                    if !isFlashJump, let prev = prevFaceCache[m.targetIndex], prev.count == faceBufDense.count {
                                        ImageOps.temporalStabilize(current: &faceBufDense, previous: prev, alpha: 0.84)
                                    }
                                    prevFaceCache[m.targetIndex] = faceBufDense

                                    // Smooth strength taper at extreme 72°-90° side profile to eliminate silhouette artifacts
                                    let absYawDeg = abs(m.face.yawDeg)
                                    let profileTaper = absYawDeg > 66.0 ? max(0.35, 1.0 - (absYawDeg - 66.0) / 36.0) : 1.0
                                    ImageOps.pasteBack(frame: ptr, width: outW, height: outH, bpr: bpr,
                                                       faceToFrame: toFaceDense.inverse(),
                                                       face: faceBufDense, size: denseSize, mask: visMaskDense,
                                                       strength: options.blendStrength * profileTaper)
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
