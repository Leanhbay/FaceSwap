import Foundation
import AVFoundation
import CoreVideo
import CoreImage
import UIKit
import Photos

/// Real-Time Live Camera Face Swap Engine (v7.8 — High-FPS, Ultra-Sharp, Anti-Flicker + Live Video Recording).
final class LiveCameraSwapEngine: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published var previewImage: UIImage? = nil
    @Published var isRunning: Bool = false
    @Published var isRecording: Bool = false
    @Published var recordSeconds: Int = 0
    @Published var isFrontCamera: Bool = true
    @Published var swapEnabled: Bool = true
    @Published var fps: Int = 0
    @Published var statusMessage: String = "Sẵn sàng bật camera"

    private let session = AVCaptureSession()
    private let videoQueue = DispatchQueue(label: "com.leanhbay.faceswap.livecam", qos: .userInteractive)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
    private let cpuCIContext = CIContext(options: [.useSoftwareRenderer: true, .cacheIntermediates: false])
    private let detector = FaceDetector()
    private let metalProcessor = MetalFaceProcessor()
    private let euroFilter = FSOneEuroFilterBridge(pointCount: 5, minCutoff: 1.0, beta: 0.018)

    private var hyperSwapper: HyperSwapper?
    private var classicSwapper: FaceSwapper?
    private var sourcePoses: [PoseReferenceFace] = []
    private var nsEmbs: [[NSNumber]] = []
    private var nsYaws: [NSNumber] = []
    private var nsPitches: [NSNumber] = []
    private var activeOptions = SwapOptions()

    private let box256 = FaceFusionMasker.createBoxMask(size: 256, blur: 0.32, paddingPct: 2)
    private let box128 = FaceFusionMasker.createBoxMask(size: 128, blur: 0.32, paddingPct: 2)
    private var orig256 = [Float](repeating: 0, count: 256 * 256 * 3)
    private var orig128 = [Float](repeating: 0, count: 128 * 128 * 3)
    private var prevFace: [Float]? = nil
    private var lastDetectedFace: DetectedFace? = nil
    private var lastSmoothPts: [CGPoint]? = nil
    private var missCount: Int = 0
    private var lastFrameTime: CFTimeInterval = 0
    private var fpsCount = 0
    private var fpsTick: CFTimeInterval = 0
    private var isProcessingFrame = false

    // Live Video Recorder (AVAssetWriter)
    private var assetWriter: AVAssetWriter?
    private var writerInput: AVAssetWriterInput?
    private var pixelAdaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var recordingURL: URL?
    private var recordingStartPTS: CMTime?
    private var recordingStartWall: CFTimeInterval = 0
    private var wantsRecording: Bool = false

    func updateSource(poses: [PoseReferenceFace], options: SwapOptions) {
        videoQueue.async {
            self.sourcePoses = poses
            self.nsEmbs = poses.map { $0.embedding.map { NSNumber(value: $0) } }
            self.nsYaws = poses.map { NSNumber(value: $0.yawDeg) }
            self.nsPitches = poses.map { NSNumber(value: $0.pitchDeg) }
            self.activeOptions = options
            self.prevFace = nil
        }
    }

    func start(poses: [PoseReferenceFace], options: SwapOptions) {
        updateSource(poses: poses, options: options)

        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            guard let self = self else { return }
            guard granted else {
                DispatchQueue.main.async { self.statusMessage = "Chưa cấp quyền Camera trong Cài đặt" }
                return
            }
            self.videoQueue.async {
                self.loadModelsIfNeeded()
                self.configureAndStartSession()
            }
        }
    }

    func stop() {
        videoQueue.async {
            if self.wantsRecording {
                self.finishRecordingLocked()
            }
            if self.session.isRunning {
                self.session.stopRunning()
            }
            self.prevFace = nil
            self.lastDetectedFace = nil
            self.lastSmoothPts = nil
            self.missCount = 0
            self.euroFilter.reset()
            DispatchQueue.main.async {
                self.isRunning = false
                self.isRecording = false
                self.recordSeconds = 0
                self.fps = 0
                self.statusMessage = "Đã dừng camera"
            }
        }
    }

    func flipCamera() {
        videoQueue.async {
            self.isFrontCamera.toggle()
            self.prevFace = nil
            self.lastDetectedFace = nil
            self.lastSmoothPts = nil
            self.missCount = 0
            self.euroFilter.reset()
            if self.session.isRunning {
                self.configureAndStartSession()
            }
        }
    }

    func toggleRecording() {
        videoQueue.async {
            guard self.session.isRunning else { return }
            if self.wantsRecording {
                self.finishRecordingLocked()
            } else {
                self.wantsRecording = true
                self.recordingStartPTS = nil
                self.recordingStartWall = CACurrentMediaTime()
                DispatchQueue.main.async {
                    self.isRecording = true
                    self.recordSeconds = 0
                    self.statusMessage = "Đang quay video Live…"
                }
            }
        }
    }

    private func startWriterLocked(width: Int, height: Int, startPTS: CMTime) {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("LiveFaceSwap_\(UUID().uuidString).mp4")
        try? FileManager.default.removeItem(at: url)
        guard let writer = try? AVAssetWriter(outputURL: url, fileType: .mp4) else { return }
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: 10_000_000,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel
            ]
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = true
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height
            ]
        )
        guard writer.canAdd(input) else { return }
        writer.add(input)
        guard writer.startWriting() else {
            try? FileManager.default.removeItem(at: url)
            return
        }
        writer.startSession(atSourceTime: startPTS)

        self.assetWriter = writer
        self.writerInput = input
        self.pixelAdaptor = adaptor
        self.recordingURL = url
        self.recordingStartPTS = startPTS
    }

    private func finishRecordingLocked() {
        wantsRecording = false
        guard let writer = assetWriter, let input = writerInput, let url = recordingURL else {
            DispatchQueue.main.async {
                self.isRecording = false
                self.recordSeconds = 0
            }
            return
        }
        assetWriter = nil
        writerInput = nil
        pixelAdaptor = nil
        recordingURL = nil
        recordingStartPTS = nil

        input.markAsFinished()
        writer.finishWriting { [weak self] in
            guard let self = self else { return }
            DispatchQueue.main.async {
                self.isRecording = false
                self.recordSeconds = 0
            }
            if writer.status == .completed {
                self.saveVideoToPhotos(url)
            } else {
                try? FileManager.default.removeItem(at: url)
                DispatchQueue.main.async {
                    self.statusMessage = "Lỗi lưu video quay Live"
                }
            }
        }
    }

    private func saveVideoToPhotos(_ url: URL) {
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { [weak self] status in
            guard status == .authorized || status == .limited else {
                try? FileManager.default.removeItem(at: url)
                DispatchQueue.main.async { self?.statusMessage = "Chưa cấp quyền lưu Video vào Ảnh" }
                return
            }
            PHPhotoLibrary.shared().performChanges {
                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: url)
            } completionHandler: { ok, err in
                try? FileManager.default.removeItem(at: url)
                DispatchQueue.main.async {
                    self?.statusMessage = ok ? "Đã lưu video Live vào Ảnh ✔" : (err?.localizedDescription ?? "Lỗi lưu video")
                }
            }
        }
    }

    func saveSnapshotToPhotos() {
        guard let img = previewImage else { return }
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { [weak self] status in
            guard status == .authorized || status == .limited else {
                DispatchQueue.main.async { self?.statusMessage = "Chưa cấp quyền lưu Ảnh" }
                return
            }
            PHPhotoLibrary.shared().performChanges {
                PHAssetChangeRequest.creationRequestForAsset(from: img)
            } completionHandler: { ok, err in
                DispatchQueue.main.async {
                    self?.statusMessage = ok ? "Đã chụp & lưu ảnh ✔" : (err?.localizedDescription ?? "Lỗi lưu ảnh")
                }
            }
        }
    }

    private func loadModelsIfNeeded() {
        if hyperSwapper == nil, let url = FaceModels.hyperSwapper {
            hyperSwapper = try? HyperSwapper(url: url)
        }
        if hyperSwapper == nil && classicSwapper == nil,
           let sURL = FaceModels.swapper, let eURL = FaceModels.emap {
            classicSwapper = try? FaceSwapper(swapperURL: sURL, emapURL: eURL)
        }
    }

    private func configureAndStartSession() {
        session.beginConfiguration()
        session.sessionPreset = .hd1280x720
        for inp in session.inputs { session.removeInput(inp) }
        for out in session.outputs { session.removeOutput(out) }

        let pos: AVCaptureDevice.Position = isFrontCamera ? .front : .back
        guard let dev = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: pos),
              let input = try? AVCaptureDeviceInput(device: dev),
              session.canAddInput(input) else {
            session.commitConfiguration()
            DispatchQueue.main.async { self.statusMessage = "Không mở được camera" }
            return
        }
        session.addInput(input)

        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: videoQueue)
        guard session.canAddOutput(output) else {
            session.commitConfiguration()
            return
        }
        session.addOutput(output)

        if let conn = output.connection(with: .video) {
            if conn.isVideoOrientationSupported { conn.videoOrientation = .portrait }
            if conn.isVideoMirroringSupported { conn.isVideoMirrored = isFrontCamera }
        }
        session.commitConfiguration()

        if !session.isRunning { session.startRunning() }
        DispatchQueue.main.async {
            self.isRunning = true
            self.statusMessage = self.hyperSwapper != nil ? "Live · HyperSwap 256" : "Live · InSwapper 128"
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        if isProcessingFrame { return }
        isProcessingFrame = true
        defer { isProcessingFrame = false }

        autoreleasepool {
            guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
            let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
            let now = CACurrentMediaTime()
            let dt = lastFrameTime > 0 ? max(now - lastFrameTime, 1.0 / 60.0) : (1.0 / 30.0)
            lastFrameTime = now

            if swapEnabled, !sourcePoses.isEmpty {
                // Fast single-pass detection (no slow 2x2 tiled rescue on live selfie cam -> much higher FPS!)
                let faces = (try? detector.detect(in: pb, deepSmallFaceScan: false)) ?? []
                let activeFace: DetectedFace?
                let smoothPts: [CGPoint]?

                if let f = faces.first {
                    let nsPts = f.points.map { NSValue(cgPoint: $0) }
                    let filtered = euroFilter.filterPoints(nsPts, dt: dt).map { $0.cgPointValue }
                    lastDetectedFace = f
                    lastSmoothPts = filtered
                    missCount = 0
                    activeFace = f
                    smoothPts = filtered
                } else if missCount < 5, let lf = lastDetectedFace, let lp = lastSmoothPts {
                    // 5-frame coasting prevents live flicker during blinks / tongue-out!
                    missCount += 1
                    activeFace = lf
                    smoothPts = lp
                } else {
                    missCount += 1
                    activeFace = nil
                    smoothPts = nil
                    prevFace = nil
                }

                if let face = activeFace, let pts5 = smoothPts {
                    var activeEmb = sourcePoses[0].embedding
                    if sourcePoses.count > 1 {
                        let blended = FSPoseIdentityBlender.interpolateEmbeddings(
                            nsEmbs, yawsDeg: nsYaws, pitchesDeg: nsPitches,
                            targetYawDeg: face.yawDeg, targetPitchDeg: face.pitchDeg
                        ).map { $0.floatValue }
                        if blended.count == 512 { activeEmb = blended }
                    }

                    CVPixelBufferLockBaseAddress(pb, [])
                    if let base = CVPixelBufferGetBaseAddress(pb) {
                        let w = CVPixelBufferGetWidth(pb)
                        let h = CVPixelBufferGetHeight(pb)
                        let bpr = CVPixelBufferGetBytesPerRow(pb)
                        let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * h)

                        if let hSwap = hyperSwapper,
                           let to256 = FaceAlign.weightedSimilarity(from: pts5, to: FaceAlign.template(size: 256), mouthOpenRatio: face.expression.mouthOpenRatio) {
                            hSwap.setEmbedding(activeEmb)
                            ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: w, srcHeight: h, srcBPR: bpr,
                                                dstToSrc: to256.inverse(), size: 256, out: &orig256)
                            if let (swapped, _) = try? hSwap.swap(targetPlanarRGB: orig256) {
                                var faceOut = swapped
                                var mask = box256
                                if activeOptions.contourMask,
                                   let cm = FaceFusionMasker.createLandmarkContourMask(contourPoints: face.contourPoints, toFace: to256, size: 256, blur: activeOptions.maskBlur) {
                                    for i in 0..<mask.count { mask[i] = min(mask[i], cm[i]) }
                                }
                                metalProcessor.process(
                                    orig: orig256, gen: &faceOut, mask: mask, size: 256,
                                    colorMatch: activeOptions.colorMatch,
                                    sharpenAmount: max(activeOptions.sharpenStrength, 0.38),
                                    skinSmooth: activeOptions.skinSmoothing,
                                    brightness: activeOptions.faceBrightness,
                                    warmth: activeOptions.faceWarmth,
                                    grainAmount: max(activeOptions.textureTransfer, 0.20)
                                )
                                if activeOptions.restoreEyes && activeOptions.restoreEyesBlend > 0.01 {
                                    ImageOps.restoreNaturalEyes(orig: orig256, gen: &faceOut,
                                                                leftEyePoints: face.leftEyePoints,
                                                                rightEyePoints: face.rightEyePoints,
                                                                toFace: to256, size: 256,
                                                                blend: activeOptions.restoreEyesBlend)
                                }
                                if activeOptions.preserveInnerMouth {
                                    ImageOps.restoreNaturalMouthInterior(orig: orig256, gen: &faceOut, innerMouthMask: nil, size: 256)
                                }
                                CinemaVFXEngine.applyPoseAwareJawContour(mask: &mask, size: 256, yawDeg: face.yawDeg, pitchDeg: face.pitchDeg)
                                if activeOptions.glassesReflection || activeOptions.differencingMask {
                                    CinemaVFXEngine.applyThinEyewearEdgeLock(orig: orig256, gen: faceOut, mask: &mask, size: 256)
                                }
                                if activeOptions.temporalSmooth, let prev = prevFace, prev.count == faceOut.count {
                                    ImageOps.perPartTemporalStabilize(current: &faceOut, previous: prev, size: 256)
                                }
                                prevFace = faceOut
                                // fastLiveMode: 4x faster pasteBack while GPU CAS keeps 256px face crisp!
                                ImageOps.pasteBack(frame: ptr, width: w, height: h, bpr: bpr,
                                                   faceToFrame: to256.inverse(), face: faceOut, size: 256,
                                                   mask: mask, strength: activeOptions.blendStrength,
                                                   fastLiveMode: true)
                            }
                        } else if let cSwap = classicSwapper,
                                  let to128 = FaceAlign.similarity(from: pts5, to: FaceAlign.template(size: 128)) {
                            cSwap.setLatent(cSwap.latent(from: activeEmb))
                            ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: w, srcHeight: h, srcBPR: bpr,
                                                dstToSrc: to128.inverse(), size: 128, out: &orig128)
                            if var faceOut = try? cSwap.swap(target: orig128) {
                                metalProcessor.process(
                                    orig: orig128, gen: &faceOut, mask: box128, size: 128,
                                    colorMatch: activeOptions.colorMatch,
                                    sharpenAmount: max(activeOptions.sharpenStrength, 0.36),
                                    skinSmooth: activeOptions.skinSmoothing,
                                    brightness: activeOptions.faceBrightness,
                                    warmth: activeOptions.faceWarmth,
                                    grainAmount: 0.12
                                )
                                ImageOps.pasteBack(frame: ptr, width: w, height: h, bpr: bpr,
                                                   faceToFrame: to128.inverse(), face: faceOut, size: 128,
                                                   mask: box128, strength: activeOptions.blendStrength,
                                                   fastLiveMode: true)
                            }
                        }
                    }
                    CVPixelBufferUnlockBaseAddress(pb, [])
                }
            }

            // Record swapped frame if Live Recording is active
            if wantsRecording {
                let w = CVPixelBufferGetWidth(pb)
                let h = CVPixelBufferGetHeight(pb)
                if assetWriter == nil {
                    startWriterLocked(width: w, height: h, startPTS: pts)
                }
                if let input = writerInput, let adaptor = pixelAdaptor, input.isReadyForMoreMediaData {
                    adaptor.append(pb, withPresentationTime: pts)
                    let elapsed = Int(max(0, now - recordingStartWall))
                    DispatchQueue.main.async {
                        if self.recordSeconds != elapsed { self.recordSeconds = elapsed }
                    }
                }
            }

            // Render live frame to UIImage (background-safe via RW GPU gate!)
            if BackgroundRenderManager.shared.isInBackground { return }
            let ci = CIImage(cvPixelBuffer: pb)
            let cgOpt: CGImage? = BackgroundRenderManager.shared.runWithGPUCheck(
                gpu: { self.ciContext.createCGImage(ci, from: ci.extent) },
                cpu: { self.cpuCIContext.createCGImage(ci, from: ci.extent) }
            )
            if let cg = cgOpt {
                let uiImg = UIImage(cgImage: cg)
                fpsCount += 1
                var updatedFPS: Int? = nil
                if now - fpsTick >= 0.8 {
                    updatedFPS = Int((Double(fpsCount) / max(now - fpsTick, 0.1)).rounded())
                    fpsCount = 0
                    fpsTick = now
                }
                DispatchQueue.main.async {
                    self.previewImage = uiImg
                    if let f = updatedFPS { self.fps = f }
                }
            }
        }
    }
}
