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

struct ExtractedPhotoFace: Identifiable {
    let id = UUID()
    let thumb: UIImage
    let embedding: [Float]
    let yawDeg: Double
    let pitchDeg: Double
    let geometry: FaceGeometryMetrics
}

struct SourceSlotState {
    var thumb: UIImage?
    var embedding: [Float]?
    var detectedYaw: Double = 0
    var detectedPitch: Double = 0
    var geometry: FaceGeometryMetrics = .neutral
    var statusText: String = ""
    var isValid: Bool = false
}

enum ComputeEngineMode: Int, CaseIterable, Identifiable {
    case offline = 0      // 100% Offline trên iPhone (ANE + Metal GPU, không cần mạng)
    case onlineColab = 1  // Online Colab GPU miễn phí (GHOST 2.0 đổi cấu trúc xương)
    var id: Int { rawValue }
    var title: String {
        switch self {
        case .offline:     return "Offline (iPhone)"
        case .onlineColab: return "Online (Colab GPU)"
        }
    }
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
    @Published var harvestedExtraPoses: [PoseReferenceFace] = []
    @Published var isHarvestingSourceVideo: Bool = false
    @Published var activePickerSlot: SourceAngleSlot = .front
    // Per-person custom source photos mapped by detected FaceCandidate.id
    @Published var customSources: [UUID: SourceSlotState] = [:]
    @Published var activeTargetFaceID: UUID? = nil

    enum CinemaPreset: String, CaseIterable, Identifiable {
        case ultraMax = "AI Tối Đa"
        case realistic = "Siêu thực"
        case closeUp512 = "Cận mặt 512"
        case glassesHair = "Kính / Tóc che"
        var id: String { rawValue }
    }

    private var isRestoringSettings = false
    private static let savedTuningKey = "faceswap.pro.savedTuning.v1"

    @Published var options = SwapOptions() { didSet { saveTuningSettingsIfReady() } }
    @Published var activePreset: CinemaPreset = .ultraMax { didSet { saveTuningSettingsIfReady() } }
    @Published var autoAITuning: Bool = true { didSet { saveTuningSettingsIfReady() } }
    @Published var autoTuneSummary: String = "Full AI Max + Tự hiệu chỉnh đang bật"

    func applyCinemaPreset(_ preset: CinemaPreset) {
        activePreset = preset
        var o = SwapOptions()
        o.speedMode = options.speedMode
        o.trimStartSeconds = options.trimStartSeconds
        o.trimEndSeconds = options.trimEndSeconds
        o.sceneMarkers = options.sceneMarkers
        o.faceEditor = options.faceEditor
        switch preset {
        case .ultraMax:
            autoAITuning = false
            // v16.5 Pure Identity Lock: ReSwapper 256 + crisp 42% RestoreFormer++ + zero target-feature ghosting!
            o.detailBoost2x = false
            o.useCodeFormer = false
            o.codeFormerFidelity = 0.68
            o.enhancerBlend = 0.42
            o.frameEnhancer = false
            o.frameEnhancerBlend = 0.38
            o.twoPassTracking = true
            o.dense68Landmarks = true
            o.xsegOcclusion = true
            o.bisenetRegion = true
            o.differencingMask = false
            o.glassesReflection = true
            o.expressionRestorer = false
            o.expressionFactor = 0.65
            o.laplacianBlend = true
            o.opticalFlowSmooth = true
            o.mklColorTransfer = true
            o.physicsRelighting = true
            o.motionBlurMatch = true
            o.defocusMatch = true
            o.spectralReGrain = true
            o.identityAnchor = true
            o.restoreEyes = false
            o.restoreEyesBlend = 0.12
            o.gazeAlignment = false
            o.makeupTransfer = 0.08
            o.textureTransfer = 0.14
            o.sharpenStrength = 0.42
            o.maskBlur = 0.25
            o.blendStrength = 1.00
            autoTuneSummary = "Pure Identity Pro: Giữ 100% ngũ quan nguồn + tách vật cản song song"
        case .realistic:
            o.detailBoost2x = false
            o.twoPassTracking = true
            o.expressionRestorer = false
            o.enhancerBlend = 0.38
            o.laplacianBlend = true
            o.opticalFlowSmooth = true
            o.restoreEyes = false
            o.restoreEyesBlend = 0.12
            o.gazeAlignment = false
            o.makeupTransfer = 0.08
            o.textureTransfer = 0.14
            o.sharpenStrength = 0.40
            o.maskBlur = 0.28
            o.blendStrength = 1.00
        case .closeUp512:
            o.detailBoost2x = true
            o.twoPassTracking = true
            o.expressionRestorer = false
            o.enhancerBlend = 0.50
            o.laplacianBlend = true
            o.opticalFlowSmooth = true
            o.restoreEyes = false
            o.restoreEyesBlend = 0.12
            o.gazeAlignment = false
            o.makeupTransfer = 0.08
            o.textureTransfer = 0.14
            o.sharpenStrength = 0.44
            o.maskBlur = 0.25
            o.blendStrength = 1.00
        case .glassesHair:
            o.detailBoost2x = false
            o.twoPassTracking = true
            o.expressionRestorer = false
            o.enhancerBlend = 0.40
            o.xsegOcclusion = true
            o.bisenetRegion = true
            o.glassesReflection = true
            o.differencingMask = true
            o.laplacianBlend = true
            o.opticalFlowSmooth = true
            o.restoreEyes = false
            o.restoreEyesBlend = 0.12
            o.gazeAlignment = false
            o.makeupTransfer = 0.08
            o.textureTransfer = 0.14
            o.sharpenStrength = 0.40
            o.maskBlur = 0.24
            o.blendStrength = 1.00
        }
        options = o
        hint = "Đã bật chế độ \(preset.rawValue)"
    }

    func runAutoAICalibration(for url: URL? = nil) {
        guard let targetURL = url ?? self.videoURL else { return }
        let baseOpts = self.options
        Task { [weak self] in
            let report = await AutoSceneCalibrator.calibrate(url: targetURL, base: baseOpts)
            await MainActor.run {
                guard let self else { return }
                self.options = report.tunedOptions
                self.autoTuneSummary = report.summary
                if let matched = CinemaPreset(rawValue: report.recommendedPresetName) {
                    self.activePreset = matched
                }
                self.hint = report.summary
            }
        }
    }
    @Published var phase: Phase = .idle
    @Published var progress: Double = 0
    @Published var progressDetail: String = ""
    @Published var thermalWarning: Bool = false
    @Published var outputURL: URL?
    @Published var targetPhoto: UIImage? = nil
    @Published var outputPhoto: UIImage? = nil
    @Published var livePreviewImage: UIImage? = nil
    @Published var livePreviewOrigImage: UIImage? = nil
    @Published var previewTimeSeconds: Double = 0.0
    @Published var isRenderingPreview: Bool = false
    @Published var issueReport: VideoIssueReport? = nil
    @Published var isScanningIssues: Bool = false
    @Published var isPhotoMode: Bool = false
    @Published var hint: String = ""
    @Published var backgroundEnabled: Bool = true { didSet { saveTuningSettingsIfReady() } }
    // v18.0: Completely separate Offline (iPhone) vs Online (Colab GPU) state
    @Published var engineMode: ComputeEngineMode = .offline { didSet { saveColabPrefs() } }
    @Published var colabURL: String = "" { didSet { saveColabPrefs() } }
    @Published var colabPIN: String = "" { didSet { saveColabPrefs() } }
    @Published var colabConnected: Bool = false
    @Published var colabStatusText: String = "Chưa kết nối Colab GPU"
    @Published var isTestingColab: Bool = false
    @Published var savedVideos: [SavedSwapVideo] = []
    @Published var savedFaces: [SavedFaceProfile] = []
    @Published var pendingPhotoFaces: [ExtractedPhotoFace] = []
    @Published var pendingAssignmentTargetID: UUID? = nil
    @Published var pendingAssignmentSlot: SourceAngleSlot? = nil

    init() {
        restoreTuningSettings()
        restoreColabPrefs()
        reloadVault()
        // v16.3 Anti-Crash: NEVER invoke UNUserNotificationCenter during app launch (prevents SIGABRT/SIGTRAP on sideloaded IPAs).
    }

    func reloadVault() {
        savedVideos = LocalVaultStore.shared.loadVideos()
        savedFaces = LocalVaultStore.shared.loadFaces()
    }

    private var pipeline: VideoPipeline?
    private var workTask: Task<Void, Never>?

    var modelsReady: Bool { FaceModels.isReady }
    var hasEnhancer: Bool { FaceModels.enhancer != nil }
    var hasExpressionRestorer: Bool { FaceModels.hasExpressionRestorer }
    var hasFrameEnhancer: Bool { FaceModels.hasFrameEnhancer }
    var hasHyperSwap: Bool { FaceModels.hasHyperSwap }
    var activeSwapperName: String { FaceModels.hasReSwapper ? "ReSwapper 256" : (FaceModels.hyperSwapper != nil ? "HyperSwap 1A" : "InSwapper 128") }
    var hasXSeg: Bool { FaceModels.occluder != nil }
    var hasBiSeNet: Bool { FaceModels.faceParser != nil }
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
        guard phase != .processing, phase != .scanning else { return false }
        if engineMode == .onlineColab {
            let hasLink = !colabURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            let hasSrc = slots[.front]?.thumb != nil
            return !isPhotoMode && videoURL != nil && hasSrc && hasLink
        }
        if isPhotoMode {
            return targetPhoto != nil && slots[.front]?.isValid == true
        }
        guard videoURL != nil, !selectedIDs.isEmpty else { return false }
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
        targetPhoto = nil
        outputPhoto = nil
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
                // v12.3 Fast-Scan: 8-24 keyframe-snapped samples (12-40s videos scan in ~1-3s instead of 20s+)
                let adaptiveSamples = min(24, max(8, Int(min(dur, maxAllowedDuration) / 4.0)))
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
                        if self.autoAITuning {
                            self.runAutoAICalibration(for: url)
                        }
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
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let (emb, thumb, yaw, pitch, geom) = try await SwapViewModel.extractSource(from: image)
                guard let self = self else { return }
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
                        geometry: geom,
                        statusText: angleNote,
                        isValid: true
                    )
                    self.hint = "Đã lưu góc \(slot.rawValue) · 3D: \(self.accuracyPercent)%"
                    LocalVaultStore.shared.saveFaceProfile(name: "", slots: self.slots)
                    self.savedFaces = LocalVaultStore.shared.loadFaces()
                }
            } catch {
                await MainActor.run {
                    guard let self else { return }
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


    /// v9.9: Auto-harvest 5 UI slots + up to 12 sharp 3D yaw/pitch pose embeddings from a 5-20s source video!
    func loadSourceFromVideo(_ url: URL) {
        isHarvestingSourceVideo = true
        hint = "Đang quét video nguồn trích xuất đa góc 3D…"
        Task { [weak self] in
            guard let self = self else { return }
            do {
                let res = try await SourceVideoHarvester.harvest(url: url, sampleCount: 36)
                await MainActor.run {
                    for (slot, angle) in res.slotBest {
                        self.slots[slot] = SourceSlotState(
                            thumb: angle.thumb,
                            embedding: angle.embedding,
                            detectedYaw: angle.yawDeg,
                            detectedPitch: angle.pitchDeg,
                            geometry: angle.geometry,
                            statusText: "Video 3D",
                            isValid: true
                        )
                    }
                    self.harvestedExtraPoses = res.allPoses
                    self.isHarvestingSourceVideo = false
                    self.hint = "Đã trích xuất \(res.allPoses.count) góc 3D sắc nét từ video (\(res.slotBest.count)/5 ô chính) · 3D: \(self.accuracyPercent)%"
                    LocalVaultStore.shared.saveFaceProfile(name: "", slots: self.slots)
                    self.savedFaces = LocalVaultStore.shared.loadFaces()
                }
            } catch {
                await MainActor.run {
                    self.isHarvestingSourceVideo = false
                    self.hint = error.localizedDescription
                }
            }
        }
    }

    func loadCustomSource(_ image: UIImage, for targetID: UUID) {
        hint = "Đang trích xuất khuôn mặt ảnh riêng…"
        Task { [weak self] in
            guard let self = self else { return }
            do {
                let (emb, thumb, yaw, pitch, geom) = try await SwapViewModel.extractSource(from: image)
                await MainActor.run {
                    self.customSources[targetID] = SourceSlotState(
                        thumb: thumb,
                        embedding: emb,
                        detectedYaw: yaw,
                        detectedPitch: pitch,
                        geometry: geom,
                        statusText: "Ảnh riêng",
                        isValid: true
                    )
                    self.selectedIDs.insert(targetID)
                    self.hint = "Đã gắn & lưu khuôn mặt riêng ✔"
                    LocalVaultStore.shared.saveSingleFace(name: "", thumb: thumb, embedding: emb, yaw: yaw, pitch: pitch, geometry: geom)
                    self.savedFaces = LocalVaultStore.shared.loadFaces()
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


    /// Scans ALL faces inside a source photo. If 1 face is found, applies immediately;
    /// if multiple faces are found in the photo, populates `pendingPhotoFaces` so the user picks which face to map.
    func loadPhotoForMapping(_ image: UIImage, targetFaceID: UUID?, slot: SourceAngleSlot?) {
        hint = "Đang quét khuôn mặt trong ảnh…"
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let faces = try await SwapViewModel.extractAllSources(from: image)
                guard let self = self else { return }
                guard !faces.isEmpty else {
                    await MainActor.run { self.hint = "Không thấy khuôn mặt rõ trong ảnh này" }
                    return
                }
                await MainActor.run {
                    if faces.count == 1 {
                        self.applyExtractedPhotoFace(faces[0], targetFaceID: targetFaceID, slot: slot)
                    } else {
                        self.pendingAssignmentTargetID = targetFaceID
                        self.pendingAssignmentSlot = slot
                        self.pendingPhotoFaces = faces
                        self.hint = "Ảnh có \(faces.count) người — hãy chọn đúng khuôn mặt cần ghép"
                    }
                }
            } catch {
                await MainActor.run { self?.hint = "Lỗi tải ảnh mặt: \(error.localizedDescription)" }
            }
        }
    }

    func applyExtractedPhotoFace(_ picked: ExtractedPhotoFace, targetFaceID: UUID?, slot: SourceAngleSlot?) {
        pendingPhotoFaces = []
        if let tid = targetFaceID {
            customSources[tid] = SourceSlotState(
                thumb: picked.thumb,
                embedding: picked.embedding,
                detectedYaw: picked.yawDeg,
                detectedPitch: picked.pitchDeg,
                geometry: picked.geometry,
                statusText: "Đã ghép",
                isValid: true
            )
            selectedIDs.insert(tid)
            LocalVaultStore.shared.saveSingleFace(name: "", thumb: picked.thumb, embedding: picked.embedding, yaw: picked.yawDeg, pitch: picked.pitchDeg, geometry: picked.geometry)
            savedFaces = LocalVaultStore.shared.loadFaces()
            hint = "Đã chỉ định khuôn mặt nguồn cho người trong video ✔"
        } else if let sl = slot {
            let yawErr = abs(picked.yawDeg - sl.targetYaw)
            let pitchErr = abs(picked.pitchDeg - sl.targetPitch)
            let note = (sl == .front && yawErr > 22) ? "Hơi nghiêng" : (yawErr > 35 || pitchErr > 30 ? "Lệch nhẹ" : "Đạt chuẩn")
            slots[sl] = SourceSlotState(
                thumb: picked.thumb,
                embedding: picked.embedding,
                detectedYaw: picked.yawDeg,
                detectedPitch: picked.pitchDeg,
                geometry: picked.geometry,
                statusText: note,
                isValid: true
            )
            LocalVaultStore.shared.saveFaceProfile(name: "", slots: slots)
            savedFaces = LocalVaultStore.shared.loadFaces()
            hint = "Đã chọn góc \(sl.rawValue) · 3D: \(accuracyPercent)%"
        }
    }

    private static let photoRecLock = NSLock()
    private static var _cachedPhotoRec: ArcFace?
    private static func sharedPhotoRecognizer(url: URL) throws -> ArcFace {
        photoRecLock.lock()
        defer { photoRecLock.unlock() }
        if let existing = _cachedPhotoRec { return existing }
        let rec = try ArcFace(url: url)
        _cachedPhotoRec = rec
        return rec
    }

    static func extractAllSources(from image: UIImage) async throws -> [ExtractedPhotoFace] {
        guard let cg = normalizedUpCGImage(from: image) else { throw ModelError.badIO("source image") }
        guard let recognizerURL = FaceModels.recognizer else { throw ModelError.missing("w600k_r50") }
        let buffer = try FaceScanner.pixelBuffer(from: cg)
        let detector = FaceDetector()
        // v13.3 Fast-First Photo Scan: full-frame Vision first (~40ms); only run heavy SCRFD+2x2 tiles if no face found!
        var faces = (try? detector.detect(in: buffer, deepSmallFaceScan: false)) ?? []
        if faces.isEmpty {
            faces = try detector.detect(in: buffer, deepSmallFaceScan: true)
        }
        guard !faces.isEmpty else { return [] }

        let recognizer = try SwapViewModel.sharedPhotoRecognizer(url: recognizerURL)
        let sz = ArcFace.inputSize
        let plane = sz * sz
        let cx = Double(sz) * 0.5, cy = Double(sz) * 0.5
        let baseTpl = FaceAlign.template(size: sz)
        let zoomInTpl = baseTpl.map { CGPoint(x: cx + (Double($0.x) - cx) * 1.07, y: cy + (Double($0.y) - cy) * 1.07) }
        let zoomOutTpl = baseTpl.map { CGPoint(x: cx + (Double($0.x) - cx) * 0.93, y: cy + (Double($0.y) - cy) * 0.93) }

        var results: [ExtractedPhotoFace] = []
        for face in faces.prefix(6) {
            guard let toFace = FaceAlign.similarity(from: face.points, to: baseTpl) else { continue }
            let toFaceIn = FaceAlign.similarity(from: face.points, to: zoomInTpl) ?? toFace
            let toFaceOut = FaceAlign.similarity(from: face.points, to: zoomOutTpl) ?? toFace

            var crop1 = [Float](repeating: 0, count: plane * 3)
            var crop2 = [Float](repeating: 0, count: plane * 3)
            var crop3 = [Float](repeating: 0, count: plane * 3)
            CVPixelBufferLockBaseAddress(buffer, .readOnly)
            if let base = CVPixelBufferGetBaseAddress(buffer) {
                let bpr = CVPixelBufferGetBytesPerRow(buffer)
                let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * cg.height)
                ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: cg.width, srcHeight: cg.height, srcBPR: bpr, dstToSrc: toFace.inverse(), size: sz, out: &crop1)
                ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: cg.width, srcHeight: cg.height, srcBPR: bpr, dstToSrc: toFaceIn.inverse(), size: sz, out: &crop2)
                ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: cg.width, srcHeight: cg.height, srcBPR: bpr, dstToSrc: toFaceOut.inverse(), size: sz, out: &crop3)
            }
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)

            ImageOps.delightFaceCrop(&crop1, size: sz, strength: 0.35)
            ImageOps.delightFaceCrop(&crop2, size: sz, strength: 0.35)
            ImageOps.delightFaceCrop(&crop3, size: sz, strength: 0.35)

            var cropFlip = [Float](repeating: 0, count: plane * 3)
            for c in 0..<3 {
                let off = c * plane
                for y in 0..<sz {
                    let row = off + y * sz
                    for x in 0..<sz { cropFlip[row + (sz - 1 - x)] = crop1[row + x] }
                }
            }
            guard let e1 = try? recognizer.embedding(planarRGB: crop1) else { continue }
            let e2 = (try? recognizer.embedding(planarRGB: crop2)) ?? e1
            let e3 = (try? recognizer.embedding(planarRGB: crop3)) ?? e1
            let e4 = (try? recognizer.embedding(planarRGB: cropFlip)) ?? e1
            var emb = [Float](repeating: 0, count: e1.count)
            var normSq: Float = 0
            for i in 0..<e1.count {
                let v = e1[i] * 0.42 + e2[i] * 0.24 + e3[i] * 0.16 + e4[i] * 0.18
                emb[i] = v
                normSq += v * v
            }
            let inv = normSq > 1e-12 ? 1.0 / sqrt(normSq) : 1.0
            for i in 0..<emb.count { emb[i] *= inv }

            let thumb = FrameImage.thumbnail(from: buffer, face: face.box, size: 220) ?? image
            results.append(ExtractedPhotoFace(thumb: thumb, embedding: emb, yawDeg: face.yawDeg, pitchDeg: face.pitchDeg, geometry: face.geometry))
        }
        return results
    }

    /// v13.2: Normalizes EXIF orientation to `.up` AND caps huge 48MP iPhone photos to max 1600px
    /// so face detection & ArcFace extraction are instant (<0.2s) and never trigger OOM!
    static func normalizedUpCGImage(from image: UIImage) -> CGImage? {
        let maxSide: CGFloat = 1600.0
        let w = image.size.width
        let h = image.size.height
        guard w > 0, h > 0 else { return image.cgImage }
        let scale = min(1.0, maxSide / max(w, h))
        if image.imageOrientation == .up, scale >= 0.999, let cg = image.cgImage {
            return cg
        }
        let targetSize = CGSize(width: max(32, (w * scale).rounded()), height: max(32, (h * scale).rounded()))
        let fmt = UIGraphicsImageRendererFormat.default()
        fmt.scale = 1.0
        fmt.opaque = true
        let renderer = UIGraphicsImageRenderer(size: targetSize, format: fmt)
        return renderer.image { _ in
            image.draw(in: CGRect(origin: .zero, size: targetSize))
        }.cgImage
    }

    static func extractSource(from image: UIImage) async throws -> ([Float], UIImage, Double, Double, FaceGeometryMetrics) {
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
        let sz = ArcFace.inputSize
        let plane = sz * sz
        // Exact LiveFaceCam ArcFace 112x112 norm_crop extraction (clean, zero zoom distortion!)
        var crop = [Float](repeating: 0, count: plane * 3)
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        if let base = CVPixelBufferGetBaseAddress(buffer) {
            let bpr = CVPixelBufferGetBytesPerRow(buffer)
            let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * cg.height)
            ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: cg.width, srcHeight: cg.height, srcBPR: bpr,
                                dstToSrc: toFace.inverse(), size: sz, out: &crop)
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
        } else {
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
            throw ModelError.badIO("lock source pixel buffer")
        }
        let emb = try recognizer.embedding(planarRGB: crop)

        let thumb = FrameImage.thumbnail(from: buffer, face: face.box, size: 220) ?? image
        return (emb, thumb, face.yawDeg, face.pitchDeg, face.geometry)
    }

    // MARK: - Vault (Saved Faces & Saved Videos)

    func applySavedFace(_ profile: SavedFaceProfile) {
        var loaded: [SourceAngleSlot: SourceSlotState] = [:]
        for angle in profile.angles {
            if let slot = SourceAngleSlot(rawValue: angle.slotRaw) {
                loaded[slot] = SourceSlotState(
                    thumb: LocalVaultStore.shared.faceThumb(fileName: angle.thumbFileName),
                    embedding: angle.embedding,
                    detectedYaw: angle.yawDeg,
                    detectedPitch: angle.pitchDeg,
                    geometry: FaceGeometryMetrics(jawWidthRatio: angle.jawWidthRatio ?? 2.25, faceLengthRatio: angle.faceLengthRatio ?? 1.85),
                    statusText: "Đã lưu",
                    isValid: true
                )
            }
        }
        if !loaded.isEmpty {
            slots = loaded
            hint = "Đã nạp \(profile.name) (\(profile.angleCount) góc · 3D \(accuracyPercent)%)"
        }
    }

    func assignSavedFace(_ profile: SavedFaceProfile, to targetID: UUID) {
        guard let primary = profile.angles.first(where: { $0.slotRaw == SourceAngleSlot.front.rawValue }) ?? profile.angles.first else { return }
        customSources[targetID] = SourceSlotState(
            thumb: LocalVaultStore.shared.faceThumb(fileName: primary.thumbFileName),
            embedding: primary.embedding,
            detectedYaw: primary.yawDeg,
            detectedPitch: primary.pitchDeg,
            geometry: FaceGeometryMetrics(jawWidthRatio: primary.jawWidthRatio ?? 2.25, faceLengthRatio: primary.faceLengthRatio ?? 1.85),
            statusText: profile.name,
            isValid: true
        )
        selectedIDs.insert(targetID)
        hint = "Đã ghép \(profile.name) vào người được chọn"
    }

    func deleteSavedFace(_ profile: SavedFaceProfile) {
        LocalVaultStore.shared.deleteFace(profile)
        savedFaces = LocalVaultStore.shared.loadFaces()
    }

    func deleteSavedVideo(_ item: SavedSwapVideo) {
        if outputURL == LocalVaultStore.shared.videoURL(for: item) {
            outputURL = nil
        }
        LocalVaultStore.shared.deleteVideo(item)
        savedVideos = LocalVaultStore.shared.loadVideos()
    }

    func saveVideoToPhotos(_ url: URL) {
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { [weak self] status in
            guard status == .authorized || status == .limited else {
                Task { @MainActor in self?.hint = "Chưa cấp quyền Ảnh" }
                return
            }
            PHPhotoLibrary.shared().performChanges {
                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: url)
            } completionHandler: { ok, err in
                Task { @MainActor in
                    self?.hint = ok ? "Đã lưu vào Thư viện Ảnh ✔" : (err?.localizedDescription ?? "Lưu thất bại")
                }
            }
        }
    }

    // MARK: - FaceFusion Photo-to-Photo Mode

    func loadTargetPhoto(_ image: UIImage) {
        targetPhoto = image
        outputPhoto = nil
        isPhotoMode = true
        hint = "Đã chọn ảnh đích — bấm Hoán đổi để ghép ngay"
    }

    func startPhotoSwap() {
        guard let target = targetPhoto else { return }
        var defaultPoseRefs: [PoseReferenceFace] = []
        for slot in SourceAngleSlot.allCases {
            if let st = slots[slot], st.isValid, let emb = st.embedding {
                defaultPoseRefs.append(PoseReferenceFace(yawDeg: st.detectedYaw, pitchDeg: st.detectedPitch, embedding: emb, geometry: st.geometry))
            }
        }
        if !harvestedExtraPoses.isEmpty {
            defaultPoseRefs.append(contentsOf: harvestedExtraPoses)
        }
        guard !defaultPoseRefs.isEmpty else { return }

        phase = .processing
        progress = 0.25
        progressDetail = "Đang ghép ảnh bằng FaceFusion Core ML…"
        let opts = options
        workTask?.cancel()
        workTask = Task { [weak self] in
            guard let self = self else { return }
            do {
                let res = try await PhotoSwapPipeline().swapPhoto(targetImage: target, sourcePoses: defaultPoseRefs, options: opts)
                await MainActor.run {
                    self.outputPhoto = res
                    self.progress = 1.0
                    self.phase = .done
                    self.hint = "Hoán đổi ảnh hoàn tất ✔"
                }
            } catch {
                await MainActor.run {
                    self.phase = .failed(error.localizedDescription)
                    self.hint = error.localizedDescription
                }
            }
        }
    }

    func savePhotoToLibrary(_ image: UIImage) {
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { [weak self] status in
            guard status == .authorized || status == .limited else {
                Task { @MainActor in self?.hint = "Chưa cấp quyền Ảnh" }
                return
            }
            PHPhotoLibrary.shared().performChanges {
                PHAssetChangeRequest.creationRequestForAsset(from: image)
            } completionHandler: { ok, err in
                Task { @MainActor in
                    self?.hint = ok ? "Đã lưu ảnh vào Thư viện ✔" : (err?.localizedDescription ?? "Lưu thất bại")
                }
            }
        }
    }

    // MARK: - Run Render

    func start() {
        if engineMode == .onlineColab { startOnlineColabSwap(); return }
        if isPhotoMode { startPhotoSwap(); return }
        guard canStart, let url = videoURL else { return }
        let chosen = candidates.filter { selectedIDs.contains($0.id) }
        guard !chosen.isEmpty else { return }

        var defaultPoseRefs: [PoseReferenceFace] = []
        for slot in SourceAngleSlot.allCases {
            if let st = slots[slot], st.isValid, let emb = st.embedding {
                defaultPoseRefs.append(PoseReferenceFace(yawDeg: st.detectedYaw, pitchDeg: st.detectedPitch, embedding: emb, geometry: st.geometry))
            }
        }
        if !harvestedExtraPoses.isEmpty {
            defaultPoseRefs.append(contentsOf: harvestedExtraPoses)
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
                let useBg = await MainActor.run {
                    UIApplication.shared.isIdleTimerDisabled = true
                    return self.backgroundEnabled
                }
                BackgroundRenderManager.shared.beginBackgroundWork(keepAliveAudio: useBg)
                let pipe = VideoPipeline()
                await MainActor.run { self.pipeline = pipe }
                let customMap = await MainActor.run { self.customSources }
                let targets: [FaceTarget] = chosen.compactMap { cand in
                    let poses: [PoseReferenceFace]
                    if let cst = customMap[cand.id], cst.isValid, let emb = cst.embedding {
                        poses = [PoseReferenceFace(yawDeg: cst.detectedYaw, pitchDeg: cst.detectedPitch, embedding: emb, geometry: cst.geometry)]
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
                    BackgroundRenderManager.shared.updateProgress(
                        fraction: p.fraction,
                        currentFrame: p.currentFrame,
                        totalFrames: p.totalFrames,
                        etaSeconds: p.etaSeconds
                    )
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

                let archived = await LocalVaultStore.shared.archiveSwappedVideo(from: outURL, title: self.videoName)
                let finalURL = archived.map { LocalVaultStore.shared.videoURL(for: $0) } ?? outURL
                // v14.1: Remove temporary export copy once safely archived in LocalVaultStore
                if archived != nil {
                    try? FileManager.default.removeItem(at: outURL)
                }
                BackgroundRenderManager.shared.endBackgroundWork(notifySuccess: true)
                await MainActor.run {
                    UIApplication.shared.isIdleTimerDisabled = false
                    self.outputURL = finalURL
                    self.savedVideos = LocalVaultStore.shared.loadVideos()
                    self.progress = 1
                    self.phase = .done
                    self.hint = "Hoàn tất & đã lưu vào Kho ✔"
                }
            } catch {
                BackgroundRenderManager.shared.endBackgroundWork(notifySuccess: false)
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
        BackgroundRenderManager.shared.endBackgroundWork(notifySuccess: false)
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

    // MARK: - [17] Live 1-Frame Preview Before Full Render

    func renderLivePreviewFrame() {
        let poses: [PoseReferenceFace] = SourceAngleSlot.allCases.compactMap { slot in
            guard let st = slots[slot], st.isValid, let emb = st.embedding else { return nil }
            return PoseReferenceFace(yawDeg: st.detectedYaw, pitchDeg: st.detectedPitch, embedding: emb, geometry: st.geometry)
        }
        guard let url = videoURL, !poses.isEmpty, !isRenderingPreview else { return }
        isRenderingPreview = true
        let targetTime = max(0, min(previewTimeSeconds, max(0, videoDuration - 0.1)))
        let opts = options

        Task {
            do {
                let asset = AVURLAsset(url: url)
                let gen = AVAssetImageGenerator(asset: asset)
                gen.appliesPreferredTrackTransform = true
                gen.requestedTimeToleranceBefore = CMTime(seconds: 0.15, preferredTimescale: 600)
                gen.requestedTimeToleranceAfter = CMTime(seconds: 0.15, preferredTimescale: 600)
                let cg = try gen.copyCGImage(at: CMTime(seconds: targetTime, preferredTimescale: 600), actualTime: nil)
                let origUI = UIImage(cgImage: cg)
                let swappedUI = try await PhotoSwapPipeline().swapPhoto(targetImage: origUI, sourcePoses: poses, options: opts)
                await MainActor.run {
                    self.livePreviewOrigImage = origUI
                    self.livePreviewImage = swappedUI
                    self.isRenderingPreview = false
                }
            } catch {
                await MainActor.run {
                    self.isRenderingPreview = false
                    self.hint = "Không xem thử được khung hình này: \(error.localizedDescription)"
                }
            }
        }
    }

    // MARK: - [18] Scene Markers & Pre-Render Video Issue Scanner

    func addSceneMarkerAtCurrentTime() {
        let t = max(0, min(previewTimeSeconds, videoDuration))
        let marker = SceneMarker(
            timeSeconds: t,
            label: String(format: "Cảnh %.1fs", t),
            brightness: options.faceBrightness,
            warmth: options.faceWarmth,
            blendStrength: options.blendStrength,
            restoreEyesBlend: options.restoreEyesBlend
        )
        options.sceneMarkers.append(marker)
        options.sceneMarkers.sort { $0.timeSeconds < $1.timeSeconds }
    }

    func removeSceneMarker(_ id: UUID) {
        options.sceneMarkers.removeAll { $0.id == id }
    }

    func scanVideoForIssues() {
        guard let url = videoURL, videoDuration > 0.2, !isScanningIssues else { return }
        isScanningIssues = true
        let allowRot = options.autoRotation
        let dur = videoDuration
        Task.detached(priority: .userInitiated) {
            let asset = AVURLAsset(url: url)
            let gen = AVAssetImageGenerator(asset: asset)
            gen.appliesPreferredTrackTransform = true
            let det = FaceDetector()
            let samples = min(16, max(4, Int(dur / 2.0)))
            var missed: [Double] = []
            for i in 0..<samples {
                let t = (dur * Double(i) + 0.2) / Double(samples)
                if let cg = try? gen.copyCGImage(at: CMTime(seconds: t, preferredTimescale: 600), actualTime: nil),
                   let pb = try? FaceScanner.pixelBuffer(from: cg) {
                    let found = (try? det.detectWithAutoRotation(in: pb, tracked: false, allowRotation: allowRot)) ?? []
                    if found.isEmpty { missed.append(t) }
                }
            }
            let report = VideoIssueReport(totalSampled: samples, missedTimestamps: missed)
            await MainActor.run {
                self.issueReport = report
                self.isScanningIssues = false
            }
        }
    }

    // MARK: - v17.1 Persistent Tuning Memory (Auto-saves every slider, toggle, preset & speed mode!)

    private struct PersistedTuningSettings: Codable {
        var speedModeRaw: Int
        var activePresetRaw: String
        var autoAITuning: Bool
        var backgroundEnabled: Bool
        var colorMatch: Bool
        var detailBoost2x: Bool
        var temporalSmooth: Bool
        var xsegOcclusion: Bool
        var bisenetRegion: Bool
        var preserveInnerMouth: Bool
        var restoreEyes: Bool
        var restoreEyesBlend: Float
        var contourMask: Bool
        var textureTransfer: Float
        var laplacianBlend: Bool
        var opticalFlowSmooth: Bool
        var twoPassTracking: Bool
        var dense68Landmarks: Bool
        var motionBlurMatch: Bool
        var defocusMatch: Bool
        var spectralReGrain: Bool
        var mklColorTransfer: Bool
        var hdrWideGamut: Bool
        var physicsRelighting: Bool
        var glassesReflection: Bool
        var lipSaturationBoost: Float
        var makeupTransfer: Float
        var gazeAlignment: Bool
        var differencingMask: Bool
        var autoRotation: Bool
        var useCodeFormer: Bool
        var codeFormerFidelity: Float
        var identityAnchor: Bool
        var faceDebugger: Bool
        var expressionRestorer: Bool
        var expressionFactor: Float
        var expressionUpperFace: Bool
        var expressionLowerFace: Bool
        var frameEnhancer: Bool
        var frameEnhancerBlend: Float
        var maskBlur: Float
        var sharpenStrength: Float
        var enhancerBlend: Float
        var skinSmoothing: Float
        var faceBrightness: Float
        var faceWarmth: Float
        var blendStrength: Double
        var maxDimension: Double
        var editorEnabled: Bool
        var editorSmile: Float
        var editorEyeOpen: Float
        var editorLipOpen: Float
        var editorHeadYaw: Float
        var editorHeadPitch: Float
    }

    private func saveTuningSettingsIfReady() {
        guard !isRestoringSettings else { return }
        let o = options
        let s = PersistedTuningSettings(
            speedModeRaw: o.speedMode.rawValue,
            activePresetRaw: activePreset.rawValue,
            autoAITuning: autoAITuning,
            backgroundEnabled: backgroundEnabled,
            colorMatch: o.colorMatch,
            detailBoost2x: o.detailBoost2x,
            temporalSmooth: o.temporalSmooth,
            xsegOcclusion: o.xsegOcclusion,
            bisenetRegion: o.bisenetRegion,
            preserveInnerMouth: o.preserveInnerMouth,
            restoreEyes: o.restoreEyes,
            restoreEyesBlend: o.restoreEyesBlend,
            contourMask: o.contourMask,
            textureTransfer: o.textureTransfer,
            laplacianBlend: o.laplacianBlend,
            opticalFlowSmooth: o.opticalFlowSmooth,
            twoPassTracking: o.twoPassTracking,
            dense68Landmarks: o.dense68Landmarks,
            motionBlurMatch: o.motionBlurMatch,
            defocusMatch: o.defocusMatch,
            spectralReGrain: o.spectralReGrain,
            mklColorTransfer: o.mklColorTransfer,
            hdrWideGamut: o.hdrWideGamut,
            physicsRelighting: o.physicsRelighting,
            glassesReflection: o.glassesReflection,
            lipSaturationBoost: o.lipSaturationBoost,
            makeupTransfer: o.makeupTransfer,
            gazeAlignment: o.gazeAlignment,
            differencingMask: o.differencingMask,
            autoRotation: o.autoRotation,
            useCodeFormer: o.useCodeFormer,
            codeFormerFidelity: o.codeFormerFidelity,
            identityAnchor: o.identityAnchor,
            faceDebugger: o.faceDebugger,
            expressionRestorer: o.expressionRestorer,
            expressionFactor: o.expressionFactor,
            expressionUpperFace: o.expressionUpperFace,
            expressionLowerFace: o.expressionLowerFace,
            frameEnhancer: o.frameEnhancer,
            frameEnhancerBlend: o.frameEnhancerBlend,
            maskBlur: o.maskBlur,
            sharpenStrength: o.sharpenStrength,
            enhancerBlend: o.enhancerBlend,
            skinSmoothing: o.skinSmoothing,
            faceBrightness: o.faceBrightness,
            faceWarmth: o.faceWarmth,
            blendStrength: o.blendStrength,
            maxDimension: Double(o.maxDimension),
            editorEnabled: o.faceEditor.enabled,
            editorSmile: o.faceEditor.smile,
            editorEyeOpen: o.faceEditor.eyeOpen,
            editorLipOpen: o.faceEditor.lipOpen,
            editorHeadYaw: o.faceEditor.headYawDeg,
            editorHeadPitch: o.faceEditor.headPitchDeg
        )
        if let data = try? JSONEncoder().encode(s) {
            UserDefaults.standard.set(data, forKey: Self.savedTuningKey)
        }
    }

    private func restoreTuningSettings() {
        guard let data = UserDefaults.standard.data(forKey: Self.savedTuningKey),
              let s = try? JSONDecoder().decode(PersistedTuningSettings.self, from: data) else {
            return
        }
        isRestoringSettings = true
        defer { isRestoringSettings = false }

        var o = SwapOptions()
        o.speedMode = RenderSpeedMode(rawValue: s.speedModeRaw) ?? .balanced
        o.colorMatch = s.colorMatch
        o.detailBoost2x = s.detailBoost2x
        o.temporalSmooth = s.temporalSmooth
        o.xsegOcclusion = s.xsegOcclusion
        o.bisenetRegion = s.bisenetRegion
        o.preserveInnerMouth = s.preserveInnerMouth
        o.restoreEyes = s.restoreEyes
        o.restoreEyesBlend = s.restoreEyesBlend
        o.contourMask = s.contourMask
        o.textureTransfer = s.textureTransfer
        o.laplacianBlend = s.laplacianBlend
        o.opticalFlowSmooth = s.opticalFlowSmooth
        o.twoPassTracking = s.twoPassTracking
        o.dense68Landmarks = s.dense68Landmarks
        o.motionBlurMatch = s.motionBlurMatch
        o.defocusMatch = s.defocusMatch
        o.spectralReGrain = s.spectralReGrain
        o.mklColorTransfer = s.mklColorTransfer
        o.hdrWideGamut = s.hdrWideGamut
        o.physicsRelighting = s.physicsRelighting
        o.glassesReflection = s.glassesReflection
        o.lipSaturationBoost = s.lipSaturationBoost
        o.makeupTransfer = s.makeupTransfer
        o.gazeAlignment = s.gazeAlignment
        o.differencingMask = s.differencingMask
        o.autoRotation = s.autoRotation
        o.useCodeFormer = s.useCodeFormer
        o.codeFormerFidelity = s.codeFormerFidelity
        o.identityAnchor = s.identityAnchor
        o.faceDebugger = s.faceDebugger
        o.expressionRestorer = s.expressionRestorer
        o.expressionFactor = s.expressionFactor
        o.expressionUpperFace = s.expressionUpperFace
        o.expressionLowerFace = s.expressionLowerFace
        o.frameEnhancer = s.frameEnhancer
        o.frameEnhancerBlend = s.frameEnhancerBlend
        o.maskBlur = s.maskBlur
        o.sharpenStrength = s.sharpenStrength
        o.enhancerBlend = s.enhancerBlend
        o.skinSmoothing = s.skinSmoothing
        o.faceBrightness = s.faceBrightness
        o.faceWarmth = s.faceWarmth
        o.blendStrength = s.blendStrength
        o.maxDimension = CGFloat(s.maxDimension)
        o.faceEditor = FaceEditorParams(
            enabled: s.editorEnabled,
            smile: s.editorSmile,
            eyeOpen: s.editorEyeOpen,
            lipOpen: s.editorLipOpen,
            headYawDeg: s.editorHeadYaw,
            headPitchDeg: s.editorHeadPitch
        )

        options = o
        if let preset = CinemaPreset(rawValue: s.activePresetRaw) {
            activePreset = preset
        }
        autoAITuning = s.autoAITuning
        backgroundEnabled = s.backgroundEnabled
    }

    // MARK: - v18.0 Online Colab GPU Mode (Isolated from Offline Core ML Engine)

    private func saveColabPrefs() {
        guard !isRestoringSettings else { return }
        UserDefaults.standard.set(engineMode.rawValue, forKey: "faceswap.colab.engineMode")
        UserDefaults.standard.set(colabURL, forKey: "faceswap.colab.url")
        UserDefaults.standard.set(colabPIN, forKey: "faceswap.colab.pin")
    }

    private func restoreColabPrefs() {
        isRestoringSettings = true
        defer { isRestoringSettings = false }
        let rawMode = UserDefaults.standard.integer(forKey: "faceswap.colab.engineMode")
        engineMode = ComputeEngineMode(rawValue: rawMode) ?? .offline
        colabURL = UserDefaults.standard.string(forKey: "faceswap.colab.url") ?? ""
        colabPIN = UserDefaults.standard.string(forKey: "faceswap.colab.pin") ?? ""
    }

    func pasteColabFromClipboard() {
        guard let raw = UIPasteboard.general.string?.trimmingCharacters(in: .whitespacesAndNewlines),
              !raw.isEmpty else {
            hint = "Bộ nhớ tạm đang trống — hãy sao chép Link + PIN từ Colab trước."
            return
        }
        // Format 1: faceswap://colab?url=...&pin=...
        if raw.lowercased().hasPrefix("faceswap://"), let deep = URL(string: raw) {
            handleColabDeepLink(deep)
            return
        }
        // Format 2: https://xxxx.trycloudflare.com|4829
        if raw.contains("|") {
            let parts = raw.split(separator: "|", maxSplits: 1).map { String($0).trimmingCharacters(in: .whitespacesAndNewlines) }
            if let u = parts.first, !u.isEmpty { colabURL = u }
            if parts.count > 1, !parts[1].isEmpty { colabPIN = parts[1] }
            engineMode = .onlineColab
            hint = "Đã tự điền Link & PIN — đang kết nối Colab GPU…"
            testColabConnection()
            return
        }
        // Format 3: Multi-line or plain URL + optional 4-digit PIN
        if let range = raw.range(of: #"https?://[A-Za-z0-9\-\.]+(?:\:[0-9]+)?(?:/[^\s|]*)?"#, options: .regularExpression) {
            colabURL = String(raw[range])
        } else if raw.contains("trycloudflare.com") {
            colabURL = raw
        }
        if let pinRange = raw.range(of: #"(?:PIN\s*[:=]?\s*|\b)([0-9]{4})\b"#, options: .regularExpression) {
            let digits = String(raw[pinRange]).filter { $0.isNumber }
            if digits.count == 4 { colabPIN = digits }
        }
        engineMode = .onlineColab
        hint = "Đã dán Link từ bộ nhớ tạm — đang kiểm tra kết nối…"
        testColabConnection()
    }

    func handleColabDeepLink(_ url: URL) {
        guard url.scheme?.lowercased() == "faceswap",
              let comps = URLComponents(url: url, resolvingAgainstBaseURL: false),
              let items = comps.queryItems else { return }
        if let u = items.first(where: { $0.name == "url" })?.value, !u.isEmpty {
            colabURL = u
        }
        if let p = items.first(where: { $0.name == "pin" })?.value, !p.isEmpty {
            colabPIN = p
        }
        engineMode = .onlineColab
        hint = "Đã tự điền Link & PIN từ Colab — đang kiểm tra kết nối…"
        testColabConnection()
    }

    func testColabConnection() {
        let u = colabURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let p = colabPIN.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !u.isEmpty else {
            colabConnected = false
            colabStatusText = "Chưa có link Colab"
            return
        }
        isTestingColab = true
        colabStatusText = "Đang kiểm tra Colab GPU…"
        Task { [weak self] in
            do {
                let info = try await CloudColabClient.checkHealth(baseURL: u, pin: p)
                await MainActor.run {
                    guard let self else { return }
                    self.isTestingColab = false
                    self.colabConnected = true
                    self.colabStatusText = info
                    self.hint = "Đã kết nối \(info) ✔"
                }
            } catch {
                await MainActor.run {
                    guard let self else { return }
                    self.isTestingColab = false
                    self.colabConnected = false
                    self.colabStatusText = error.localizedDescription
                    self.hint = error.localizedDescription
                }
            }
        }
    }

    private func startOnlineColabSwap() {
        guard let url = videoURL, let srcImg = slots[.front]?.thumb else {
            hint = "Hãy chọn ảnh mặt nguồn và video đích trước khi ghép Online."
            return
        }
        let base = colabURL
        let pin = colabPIN
        let opts = options

        phase = .processing
        progress = 0.03
        progressDetail = "Đang kết nối Colab Full Pro GPU…"
        hint = "Đang ghép Online Full Pro (512 + BiSeNet-34 + Dual-XSeg)…"

        workTask?.cancel()
        workTask = Task { [weak self] in
            guard let self else { return }
            do {
                await MainActor.run { UIApplication.shared.isIdleTimerDisabled = true }
                let outURL = try await CloudColabClient.swapVideo(
                    baseURL: base,
                    pin: pin,
                    sourceImage: srcImg,
                    videoURL: url,
                    options: opts
                ) { frac, detail in
                    Task { @MainActor [weak self] in
                        self?.progress = frac
                        self?.progressDetail = detail
                    }
                }
                let saved = await LocalVaultStore.shared.archiveSwappedVideo(from: outURL, title: "Colab GPU · " + (self.videoName.isEmpty ? "Video" : self.videoName))
                await MainActor.run {
                    UIApplication.shared.isIdleTimerDisabled = false
                    self.reloadVault()
                    self.outputURL = saved.map { LocalVaultStore.shared.videoURL(for: $0) } ?? outURL
                    self.progress = 1.0
                    self.progressDetail = "Hoàn tất từ Colab GPU"
                    self.phase = .done
                    self.hint = "Đã ghép xong trên Colab GPU và lưu vào Kho ✔"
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
}
