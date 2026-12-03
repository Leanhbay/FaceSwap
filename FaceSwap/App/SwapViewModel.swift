import Foundation
import SwiftUI
import UIKit
import CoreVideo
import Photos
import AVFoundation

enum SourceAngleSlot: String, CaseIterable, Identifiable {
    case front = "Chính diện"
    case left  = "Nghiêng trái"
    case right = "Nghiêng phải"
    case up    = "Ngước lên"
    case down  = "Cúi xuống"

    var id: String { rawValue }
    var isRequired: Bool { self == .front }
    var guideLabel: String {
        switch self {
        case .front: return "0° · Bắt buộc"
        case .left:  return "+40°"
        case .right: return "-40°"
        case .up:    return "+25°"
        case .down:  return "-25°"
        }
    }
    var targetYaw: Double {
        switch self {
        case .left: return 40.0
        case .right: return -40.0
        default: return 0.0
        }
    }
    var targetPitch: Double {
        switch self {
        case .up: return 25.0
        case .down: return -25.0
        default: return 0.0
        }
    }
}

struct SourceSlotState {
    var thumb: UIImage?
    var embedding: [Float]?
    var detectedYaw: Double = 0
    var detectedPitch: Double = 0
    var statusText: String = ""
    var isValid: Bool = false
}

final class SwapViewModel: ObservableObject {

    enum Phase: Equatable {
        case idle
        case scanning
        case ready
        case processing
        case done
        case failed(String)
    }

    @Published var videoURL: URL?
    @Published var videoName: String = ""
    @Published var videoDuration: Double = 0
    @Published var videoMetaSummary: String = ""
    @Published var candidates: [FaceCandidate] = []
    @Published var selectedIDs: Set<UUID> = []

    // 5-Angle Multi-Angle Source Face Slots (default source)
    @Published var slots: [SourceAngleSlot: SourceSlotState] = [:]
    @Published var activePickerSlot: SourceAngleSlot = .front
    // Per-person custom source photos mapped by detected FaceCandidate.id
    @Published var customSources: [UUID: SourceSlotState] = [:]
    @Published var activeTargetFaceID: UUID? = nil

    @Published var options = SwapOptions()
    @Published var phase: Phase = .idle
    @Published var progress: Double = 0
    @Published var progressDetail: String = ""
    @Published var thermalWarning: Bool = false
    @Published var outputURL: URL?
    @Published var hint: String = ""

    private var pipeline: VideoPipeline?
    private var workTask: Task<Void, Never>?

    var modelsReady: Bool { FaceModels.isReady }
    var hasEnhancer: Bool { FaceModels.enhancer != nil }
    var missingModels: [String] { FaceModels.missingList }

    var validAngleCount: Int {
        SourceAngleSlot.allCases.filter { slots[$0]?.isValid == true }.count
    }

    /// 3D Accuracy Meter: 1 front photo = 65%, 3 angles = 88%, 5 full angles = 98%
    var accuracyPercent: Int {
        guard slots[.front]?.isValid == true else { return 0 }
        switch validAngleCount {
        case 1: return 65
        case 2: return 78
        case 3: return 88
        case 4: return 94
        default: return 98
        }
    }

    var canStart: Bool {
        guard videoURL != nil, !selectedIDs.isEmpty,
              phase != .processing, phase != .scanning else { return false }
        let hasDefault = slots[.front]?.isValid == true
        return selectedIDs.allSatisfy { id in
            (customSources[id]?.isValid == true) || hasDefault
        }
    }

    // MARK: - Video

    func loadVideo(_ url: URL) {
        videoURL = url
        videoName = url.lastPathComponent
        candidates = []
        selectedIDs = []
        customSources = [:]
        outputURL = nil
        videoMetaSummary = ""

        guard modelsReady else {
            phase = .failed("Thiếu model Core ML — build qua GitHub Actions sẽ tự tải và chuyển model")
            return
        }

        phase = .scanning
        hint = "Đang đọc thông số và quét mặt trong video…"

        workTask?.cancel()
        workTask = Task { [weak self] in
            guard let self = self else { return }
            do {
                let asset = AVURLAsset(url: url)
                let dur = CMTimeGetSeconds(try await asset.load(.duration))
                var meta = String(format: "%.1fs", dur)
                if let track = try await asset.loadTracks(withMediaType: .video).first {
                    let sz = try await track.load(.naturalSize)
                    let fps = try await track.load(.nominalFrameRate)
                    meta = String(format: "%.0f×%.0f · %.0f FPS · %.1fs", abs(sz.width), abs(sz.height), fps, dur)
                }

                let maxAllowedDuration = 300.0 // Tối đa 5 phút (300 giây)
                let adaptiveSamples = min(30, max(12, Int(min(dur, maxAllowedDuration) / 10.0)))
                let faces = try await FaceScanner().scan(url: url, maxFaces: 8, sampleCount: adaptiveSamples)
                await MainActor.run {
                    self.videoDuration = dur
                    self.videoMetaSummary = dur > maxAllowedDuration ? "\(meta) · Cắt tối đa 5p" : meta
                    self.options.trimStartSeconds = 0
                    self.options.trimEndSeconds = min(dur, maxAllowedDuration)
                    self.candidates = faces
                    if let first = faces.first { self.selectedIDs = [first.id] }
                    if faces.isEmpty {
                        self.phase = .failed("Không thấy mặt rõ trong video này")
                        self.hint = "Thử clip có khuôn mặt rõ sáng hơn"
                    } else {
                        self.phase = .ready
                        self.hint = "Phát hiện \(faces.count) khuôn mặt — bấm chọn hoặc gắn ảnh riêng cho từng người"
                    }
                }
            } catch {
                await MainActor.run {
                    self.phase = .failed(error.localizedDescription)
                    self.hint = error.localizedDescription
                }
            }
        }
    }

    // MARK: - 5-Angle Source Photo Validation

    func loadSource(_ image: UIImage, for slot: SourceAngleSlot) {
        hint = "Đang kiểm tra góc mặt (\(slot.rawValue))…"
        Task { [weak self] in
            guard let self = self else { return }
            do {
                let (emb, thumb, yaw, pitch) = try await SwapViewModel.extractSource(from: image)
                let yawErr = abs(yaw - slot.targetYaw)
                let pitchErr = abs(pitch - slot.targetPitch)
                let angleNote = (slot == .front && yawErr > 22)
                    ? "Hơi nghiêng (\(Int(yaw))°)"
                    : (yawErr > 35 || pitchErr > 30 ? "Lệch góc nhẹ" : "Đạt chuẩn")

                await MainActor.run {
                    self.slots[slot] = SourceSlotState(
                        thumb: thumb,
                        embedding: emb,
                        detectedYaw: yaw,
                        detectedPitch: pitch,
                        statusText: angleNote,
                        isValid: true
                    )
                    self.hint = "Đã nhận mặt \(slot.rawValue) (\(angleNote)) · Độ chính xác 3D: \(self.accuracyPercent)%"
                }
            } catch {
                await MainActor.run {
                    self.slots[slot] = SourceSlotState(
                        thumb: nil,
                        embedding: nil,
                        statusText: "Không thấy mặt",
                        isValid: false
                    )
                    self.hint = "Ảnh \(slot.rawValue) không có mặt rõ — hãy chọn ảnh sáng hơn"
                }
            }
        }
    }


    func loadCustomSource(_ image: UIImage, for targetID: UUID) {
        hint = "Đang trích xuất khuôn mặt ảnh riêng…"
        Task { [weak self] in
            guard let self = self else { return }
            do {
                let (emb, thumb, yaw, pitch) = try await SwapViewModel.extractSource(from: image)
                await MainActor.run {
                    self.customSources[targetID] = SourceSlotState(
                        thumb: thumb,
                        embedding: emb,
                        detectedYaw: yaw,
                        detectedPitch: pitch,
                        statusText: "Ảnh riêng",
                        isValid: true
                    )
                    self.selectedIDs.insert(targetID)
                    self.hint = "Đã gắn ảnh khuôn mặt riêng cho người được chọn ✔"
                }
            } catch {
                await MainActor.run {
                    self.hint = "Ảnh riêng không có khuôn mặt rõ — hãy chọn ảnh sáng hơn"
                }
            }
        }
    }

    func clearCustomSource(for targetID: UUID) {
        customSources.removeValue(forKey: targetID)
    }

    static func normalizedUpCGImage(from image: UIImage) -> CGImage? {
        if image.imageOrientation == .up, let cg = image.cgImage { return cg }
        let fmt = UIGraphicsImageRendererFormat.default()
        fmt.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: image.size, format: fmt)
        return renderer.image { _ in
            image.draw(in: CGRect(origin: .zero, size: image.size))
        }.cgImage
    }

    static func extractSource(from image: UIImage) async throws -> ([Float], UIImage, Double, Double) {
        guard let cg = normalizedUpCGImage(from: image) else { throw ModelError.badIO("source image") }
        guard let recognizerURL = FaceModels.recognizer else { throw ModelError.missing("w600k_r50") }

        let buffer = try FaceScanner.pixelBuffer(from: cg)
        let detector = FaceDetector()
        let faces = try detector.detect(in: buffer)
        guard let face = faces.first else { throw ModelError.badIO("no face in source") }

        guard let toFace = FaceAlign.similarity(from: face.points,
                                                to: FaceAlign.template(size: ArcFace.inputSize)) else {
            throw ModelError.badIO("align source face")
        }

        let recognizer = try ArcFace(url: recognizerURL)
        var crop = [Float](repeating: 0, count: ArcFace.inputSize * ArcFace.inputSize * 3)
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        if let base = CVPixelBufferGetBaseAddress(buffer) {
            let bpr = CVPixelBufferGetBytesPerRow(buffer)
            let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * cg.height)
            ImageOps.warpToFace(base: UnsafePointer(ptr),
                                srcWidth: cg.width, srcHeight: cg.height, srcBPR: bpr,
                                dstToSrc: toFace.inverse(),
                                size: ArcFace.inputSize,
                                out: &crop)
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
        } else {
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
            throw ModelError.badIO("lock source pixel buffer")
        }

        let emb = try recognizer.embedding(planarRGB: crop)
        let thumb = FrameImage.thumbnail(from: buffer, face: face.box, size: 220) ?? image
        return (emb, thumb, face.yawDeg, face.pitchDeg)
    }

    // MARK: - Run Render

    func start() {
        guard canStart, let url = videoURL else { return }
        let chosen = candidates.filter { selectedIDs.contains($0.id) }
        guard !chosen.isEmpty else { return }

        var defaultPoseRefs: [PoseReferenceFace] = []
        for slot in SourceAngleSlot.allCases {
            if let st = slots[slot], st.isValid, let emb = st.embedding {
                defaultPoseRefs.append(PoseReferenceFace(yawDeg: st.detectedYaw, pitchDeg: st.detectedPitch, embedding: emb))
            }
        }

        phase = .processing
        progress = 0
        progressDetail = ""
        thermalWarning = false
        hint = "Đang xử lý offline trên Neural Engine & Metal GPU…"

        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("FaceSwapPro-\(Int(Date().timeIntervalSince1970)).mp4")

        workTask?.cancel()
        workTask = Task { [weak self] in
            guard let self = self else { return }
            do {
                await MainActor.run { UIApplication.shared.isIdleTimerDisabled = true }
                let pipe = VideoPipeline()
                await MainActor.run { self.pipeline = pipe }
                let customMap = await MainActor.run { self.customSources }
                let targets: [FaceTarget] = chosen.compactMap { cand in
                    let poses: [PoseReferenceFace]
                    if let cst = customMap[cand.id], cst.isValid, let emb = cst.embedding {
                        poses = [PoseReferenceFace(yawDeg: cst.detectedYaw, pitchDeg: cst.detectedPitch, embedding: emb)]
                    } else {
                        poses = defaultPoseRefs
                    }
                    guard !poses.isEmpty else { return nil }
                    return FaceTarget(startTime: cand.time,
                                      normalizedBox: cand.normalizedBox,
                                      embedding: cand.embedding,
                                      sourcePoses: poses)
                }
                guard !targets.isEmpty else { throw ModelError.badIO("no valid source face") }
                let opts = await MainActor.run { self.options }

                try await pipe.process(inputURL: url,
                                       outputURL: outURL,
                                       sourcePoses: defaultPoseRefs,
                                       targets: targets,
                                       options: opts) { p in
                    Task { @MainActor in
                        self.progress = p.fraction
                        self.thermalWarning = p.thermalWarning
                        if let eta = p.etaSeconds, eta > 1 {
                            let mins = Int(eta) / 60
                            let secs = Int(eta) % 60
                            let etaStr = mins > 0 ? "\(mins)p \(secs)s" : "\(secs)s"
                            self.progressDetail = "Khung \(p.currentFrame)/\(p.totalFrames) · còn ~\(etaStr)"
                        } else {
                            self.progressDetail = "Khung \(p.currentFrame)/\(p.totalFrames)"
                        }
                    }
                }

                await MainActor.run {
                    UIApplication.shared.isIdleTimerDisabled = false
                    self.outputURL = outURL
                    self.progress = 1
                    self.phase = .done
                    self.hint = "Hoàn tất! Kéo thanh so sánh Trước/Sau hoặc lưu về Photos."
                }
            } catch {
                await MainActor.run {
                    UIApplication.shared.isIdleTimerDisabled = false
                    self.phase = .failed(error.localizedDescription)
                    self.hint = error.localizedDescription
                }
            }
        }
    }

    func cancel() {
        UIApplication.shared.isIdleTimerDisabled = false
        pipeline?.isCancelled = true
        workTask?.cancel()
        phase = .idle
        progress = 0
        hint = "Đã huỷ xử lý an toàn"
    }

    func toggle(_ id: UUID) {
        if selectedIDs.contains(id) {
            selectedIDs.remove(id)
        } else if selectedIDs.count < 8 {
            selectedIDs.insert(id)
        }
    }

    func saveToPhotos() {
        guard let url = outputURL else { return }
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { [weak self] status in
            guard status == .authorized || status == .limited else {
                Task { @MainActor in self?.hint = "Chưa cấp quyền Ảnh — hãy dùng nút Chia sẻ / Lưu vào Tệp" }
                return
            }
            PHPhotoLibrary.shared().performChanges {
                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: url)
            } completionHandler: { ok, err in
                Task { @MainActor in
                    self?.hint = ok ? "Đã lưu video thành công vào Thư viện Ảnh ✔" : (err?.localizedDescription ?? "Lưu thất bại")
                }
            }
        }
    }

    func reset() {
        UIApplication.shared.isIdleTimerDisabled = false
        workTask?.cancel()
        pipeline?.isCancelled = true
        videoURL = nil
        videoName = ""
        videoDuration = 0
        videoMetaSummary = ""
        candidates = []
        selectedIDs = []
        slots = [:]
        customSources = [:]
        outputURL = nil
        phase = .idle
        progress = 0
        progressDetail = ""
        hint = ""
    }
}
