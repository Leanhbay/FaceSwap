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
    var wideSource256: [Float] = []
    var lipCrop256: [Float] = []
    var lipOuter256: [CGPoint] = []
    var lipInner256: [CGPoint] = []
}

struct SourceSlotState {
    var thumb: UIImage?
    var embedding: [Float]?
    var detectedYaw: Double = 0
    var detectedPitch: Double = 0
    var geometry: FaceGeometryMetrics = .neutral
    var statusText: String = ""
    var isValid: Bool = false
    var wideSource256: [Float] = []
    var lipCrop256: [Float] = []
    var lipOuter256: [CGPoint] = []
    var lipInner256: [CGPoint] = []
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
    @Published var sourcePhotoBank: [HarvestedSourceAngle] = []
    @Published var isSourceBankLocked: Bool = false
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
    private static let sourceBankLockKey = "faceswap.pro.sourceBankLocked.v1"

    @Published var options = SwapOptions() { didSet { saveTuningSettingsIfReady() } }
    @Published var activePreset: CinemaPreset = .ultraMax { didSet { saveTuningSettingsIfReady() } }
    @Published var autoAITuning: Bool = true { didSet { saveTuningSettingsIfReady() } }
    @Published var autoTuneSummary: String = "Full AI Max + Tự hiệu chỉnh đang bật"

    func applyCinemaPreset(_ preset: CinemaPreset) {
        activePreset = preset
        var o = SwapOptions()
        o.hyperSwapVariant = options.hyperSwapVariant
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
            o.glassesReflection = false // v19.4: Avoid stamping original sclera/catchlights onto swapped pupils (still ON in .glassesHair!)
            o.expressionRestorer = false
            o.expressionFactor = 0.65
            o.laplacianBlend = true
            o.opticalFlowSmooth = true
            o.mklColorTransfer = true
            o.physicsRelighting = true
            o.motionBlurMatch = false
            o.defocusMatch = false
            o.spectralReGrain = true
            o.identityAnchor = true
            o.restoreEyes = false
            o.restoreEyesBlend = 0.12
            o.gazeAlignment = false
            o.makeupTransfer = 0.0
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
            o.makeupTransfer = 0.0
            o.textureTransfer = 0.14
            o.sharpenStrength = 0.40
            o.maskBlur = 0.28
            o.blendStrength = 1.00
        case .closeUp512:
            o.detailBoost2x = false
            o.twoPassTracking = true
            o.expressionRestorer = false
            o.enhancerBlend = 0.50
            o.laplacianBlend = true
            o.opticalFlowSmooth = true
            o.restoreEyes = false
            o.restoreEyesBlend = 0.12
            o.gazeAlignment = false
            o.makeupTransfer = 0.0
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
            o.differencingMask = false
            o.laplacianBlend = true
            o.opticalFlowSmooth = true
            o.restoreEyes = false
            o.restoreEyesBlend = 0.12
            o.gazeAlignment = false
            o.makeupTransfer = 0.0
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
    @Published var stageLabel: String = ""
    @Published var etaCountdownText: String = ""
    @Published var isScanningVideo: Bool = false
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
    @Published var savedVideos: [SavedSwapVideo] = []
    @Published var savedFaces: [SavedFaceProfile] = []
    @Published var pendingPhotoFaces: [ExtractedPhotoFace] = []
    @Published var pendingAssignmentTargetID: UUID? = nil
    @Published var pendingAssignmentSlot: SourceAngleSlot? = nil

    init() {
        restoreTuningSettings()
        reloadVault()
        isSourceBankLocked = UserDefaults.standard.bool(forKey: Self.sourceBankLockKey)
        // [v31.0] Auto-restore locked 40-angle source profile on every app launch
        if isSourceBankLocked,
           let bestProfile = savedFaces.max(by: {
               max($0.bankAngles?.count ?? 0, $0.angles.count) < max($1.bankAngles?.count ?? 0, $1.angles.count)
           }) {
            applySavedFace(bestProfile, force: true)
            let total = max(sourcePhotoBank.count, slots.count)
            hint = "🔒 Đã tự nạp cố định \(total)/40 ảnh nguồn"
        }
        // v16.3 Anti-Crash: NEVER invoke UNUserNotificationCenter during app launch (prevents SIGABRT/SIGTRAP on sideloaded IPAs).
    }

    @MainActor
    func toggleSourceBankLock() {
        if isSourceBankLocked {
            isSourceBankLocked = false
            UserDefaults.standard.set(false, forKey: Self.sourceBankLockKey)
            hint = "Đã mở khoá ảnh nguồn — có thể thêm, đổi hoặc xoá ảnh."
            return
        }
        let total = max(sourcePhotoBank.count, slots.count)
        guard total > 0 else {
            hint = "Cần nạp ảnh nguồn trước khi khoá cố định."
            return
        }
        LocalVaultStore.shared.saveFaceProfile(name: "", slots: slots, bank: sourcePhotoBank)
        savedFaces = LocalVaultStore.shared.loadFaces()
        isSourceBankLocked = true
        UserDefaults.standard.set(true, forKey: Self.sourceBankLockKey)
        hint = "🔒 Đã khoá cố định \(total)/40 ảnh — tự động nạp lại mỗi lần mở app."
    }

    func reloadVault() {
        savedVideos = LocalVaultStore.shared.loadVideos()
        savedFaces = LocalVaultStore.shared.loadFaces()
    }

    private var pipeline: VideoPipeline?
    private var workTask: Task<Void, Never>?
    private var activeRunID = UUID()
    private var swapStartedAt: Date = .distantPast

    var modelsReady: Bool { FaceModels.isReady }
    var hasEnhancer: Bool { FaceModels.enhancer != nil }
    var hasExpressionRestorer: Bool { FaceModels.hasExpressionRestorer }
    var hasFrameEnhancer: Bool { FaceModels.hasFrameEnhancer }
    var hasHyperSwap: Bool { FaceModels.hasHyperSwap }
    var hasDualHyperSwap: Bool { FaceModels.hasDualHyperSwap }
    var activeSwapperName: String {
        if FaceModels.hasReSwapper && FaceModels.hyperSwapper == nil && FaceModels.hyperSwapper1C == nil {
            return "ReSwapper 256"
        }
        if let url = FaceModels.hyperSwapURL(for: options.hyperSwapVariant) {
            return (url == FaceModels.hyperSwapper1C) ? "HyperSwap 1C" : "HyperSwap 1A"
        }
        return "InSwapper 128"
    }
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

        let scanRunID = UUID()
        activeRunID = scanRunID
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
                let estScanSecs = max(2, Int(Double(adaptiveSamples) * 0.22))
                await MainActor.run {
                    self.isScanningVideo = true
                    self.stageLabel = "Đang quét khuôn mặt"
                    self.etaCountdownText = "Còn ~\(estScanSecs)s"
                    self.hint = "Đang quét \(adaptiveSamples) mốc khung hình trong video…"
                }
                let scanTimerTask = Task { [weak self] in
                    var rem = estScanSecs
                    while !Task.isCancelled && rem > 1 {
                        try? await Task.sleep(nanoseconds: 1_000_000_000)
                        rem -= 1
                        await MainActor.run {
                            if self?.isScanningVideo == true {
                                self?.etaCountdownText = "Còn ~\(rem)s"
                            }
                        }
                    }
                }
                let faces = try await FaceScanner().scan(url: url, maxFaces: 8, sampleCount: adaptiveSamples)
                scanTimerTask.cancel()
                await MainActor.run {
                    self.isScanningVideo = false
                    self.stageLabel = ""
                    self.etaCountdownText = "" 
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
                if error is CancellationError { return }
                await MainActor.run {
                    guard self.activeRunID == scanRunID else { return }
                    self.isScanningVideo = false
                    self.phase = .failed(error.localizedDescription)
                    self.hint = error.localizedDescription
                }
            }
        }
    }

    // MARK: - 5-Angle Source Photo Validation

    func loadSource(_ image: UIImage, for slot: SourceAngleSlot) {
        guard !isSourceBankLocked else {
            hint = "🔒 Bộ ảnh nguồn đang khoá cố định. Bấm Mở khoá để thay đổi."
            return
        }
        hint = "Đang kiểm tra góc mặt (\(slot.rawValue))…"
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let (emb, thumb, yaw, pitch, geom, wide256) = try await SwapViewModel.extractSource(from: image)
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
                        isValid: true,
                        wideSource256: wide256
                    )
                    // [v28.5] Sync single-slot upload into unified 40-photo bank
                    if self.sourcePhotoBank.count < 40 {
                        let newAngle = HarvestedSourceAngle(thumb: thumb, embedding: emb, yawDeg: yaw, pitchDeg: pitch, geometry: geom, sharpness: 1.0)
                        self.sourcePhotoBank.append(newAngle)
                        self.harvestedExtraPoses = self.sourcePhotoBank.prefix(40).map {
                            PoseReferenceFace(yawDeg: $0.yawDeg, pitchDeg: $0.pitchDeg, embedding: $0.embedding, geometry: $0.geometry)
                        }
                    }
                    self.hint = "Đã lưu góc \(slot.rawValue) (\(max(self.sourcePhotoBank.count, self.slots.count))/40) · 3D: \(self.accuracyPercent)%"
                    LocalVaultStore.shared.saveFaceProfile(name: "", slots: self.slots, bank: self.sourcePhotoBank)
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
        guard !isSourceBankLocked else {
            hint = "🔒 Bộ ảnh nguồn đang khoá cố định. Bấm Mở khoá để quét lại."
            return
        }
        isHarvestingSourceVideo = true
        hint = "Đang quét video nguồn trích xuất đa góc 3D…"
        Task { [weak self] in
            guard let self = self else { return }
            do {
                let res = try await SourceVideoHarvester.harvest(url: url, sampleCount: 120)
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
                    self.sourcePhotoBank = Array(res.harvestedAngles.prefix(40))
                    self.harvestedExtraPoses = res.allPoses
                    self.isHarvestingSourceVideo = false
                    self.hint = "Đã trích xuất \(res.allPoses.count) góc 3D sắc nét từ video (\(res.slotBest.count)/5 ô chính) · 3D: \(self.accuracyPercent)%"
                    LocalVaultStore.shared.saveFaceProfile(name: "", slots: self.slots, bank: self.sourcePhotoBank)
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

    /// [v28.1] Batch-scan up to 30 source photos into the 5 main slots + up to 36-angle 3D Pose Bank!
    /// [v28.4] Appends 1 or many photos from Photos library into the 40-photo bank.
    func addSourcePhotosFromLibrary(_ providers: [NSItemProvider]) {
        guard !providers.isEmpty else { return }
        guard !isSourceBankLocked else {
            hint = "🔒 Bộ ảnh nguồn đang khoá cố định. Bấm Mở khoá để thêm ảnh."
            return
        }
        if sourcePhotoBank.count >= 40 {
            hint = "Đã đạt tối đa 40 ảnh nguồn. Hãy xóa bớt nếu muốn thêm ảnh mới."
            return
        }
        isHarvestingSourceVideo = true
        let existing = sourcePhotoBank
        hint = "Đang nạp ảnh từ Thư viện (\(existing.count)/40)…"
        Task { [weak self] in
            guard let self = self else { return }
            do {
                let (merged, res) = try await SourceVideoHarvester.appendFromProviders(providers, existing: existing, maxTotal: 40) { done, total in
                    Task { @MainActor [weak self] in
                        self?.hint = "Đang quét \(done)/\(total) ảnh từ Thư viện…"
                    }
                }
                await MainActor.run {
                    self.applyCuratedBank(merged, res: res)
                }
            } catch {
                await MainActor.run {
                    self.isHarvestingSourceVideo = false
                    self.hint = "Lỗi nạp ảnh Thư viện: \(error.localizedDescription)"
                }
            }
        }
    }

    /// [v28.4] Appends 1 or many image files from the iOS Files app into the 40-photo bank.
    func addSourcePhotosFromFiles(_ urls: [URL]) {
        guard !urls.isEmpty else { return }
        guard !isSourceBankLocked else {
            hint = "🔒 Bộ ảnh nguồn đang khoá cố định. Bấm Mở khoá để thêm tệp ảnh."
            return
        }
        if sourcePhotoBank.count >= 40 {
            hint = "Đã đạt tối đa 40 ảnh nguồn. Hãy xóa bớt nếu muốn thêm ảnh mới."
            return
        }
        isHarvestingSourceVideo = true
        let existing = sourcePhotoBank
        hint = "Đang nạp tệp ảnh (\(existing.count)/40)…"
        Task { [weak self] in
            guard let self = self else { return }
            do {
                let (merged, res) = try await SourceVideoHarvester.appendFromFileURLs(urls, existing: existing, maxTotal: 40) { done, total in
                    Task { @MainActor [weak self] in
                        self?.hint = "Đang quét \(done)/\(total) tệp ảnh…"
                    }
                }
                await MainActor.run {
                    self.applyCuratedBank(merged, res: res)
                }
            } catch {
                await MainActor.run {
                    self.isHarvestingSourceVideo = false
                    self.hint = "Lỗi nạp tệp ảnh: \(error.localizedDescription)"
                }
            }
        }
    }

    @MainActor
    private func applyCuratedBank(_ merged: [HarvestedSourceAngle], res: SourceVideoHarvestResult, allowShrink: Bool = false) {
        self.sourcePhotoBank = merged
        self.slots.removeAll()
        for (slot, angle) in res.slotBest {
            self.slots[slot] = SourceSlotState(
                thumb: angle.thumb,
                embedding: angle.embedding,
                detectedYaw: angle.yawDeg,
                detectedPitch: angle.pitchDeg,
                geometry: angle.geometry,
                statusText: "40-Góc 3D",
                isValid: true
            )
        }
        self.harvestedExtraPoses = res.allPoses
        self.isHarvestingSourceVideo = false
        self.hint = "Đã nạp \(merged.count)/40 ảnh nguồn (\(res.slotBest.count)/5 ô chính) · 3D: \(self.accuracyPercent)%"
        if !self.slots.isEmpty || !self.sourcePhotoBank.isEmpty {
            LocalVaultStore.shared.saveFaceProfile(name: "", slots: self.slots, bank: self.sourcePhotoBank, allowShrink: allowShrink)
            self.savedFaces = LocalVaultStore.shared.loadFaces()
        }
    }

    @MainActor
    func removeSourcePhotoFromBank(id: UUID) {
        guard !isSourceBankLocked else {
            hint = "🔒 Bộ ảnh nguồn đang khoá cố định. Bấm Mở khoá để xoá ảnh."
            return
        }
        let updated = sourcePhotoBank.filter { $0.id != id }
        if updated.isEmpty {
            clearSourcePhotoBank()
        } else {
            let res = SourceVideoHarvester.buildResult(from: updated, scannedCount: updated.count)
            applyCuratedBank(updated, res: res, allowShrink: true)
        }
    }

    @MainActor
    func clearSourcePhotoBank() {
        guard !isSourceBankLocked else {
            hint = "🔒 Bộ ảnh nguồn đang khoá cố định. Bấm Mở khoá để xoá."
            return
        }
        sourcePhotoBank.removeAll()
        harvestedExtraPoses.removeAll()
        slots.removeAll()
        hint = "Đã xóa danh sách ảnh nguồn."
    }

    /// [v28.2] Streams unlimited photo providers (100..2000+) into the 36-angle 3D Pose Bank without spiking RAM.
    func loadMultipleSourceProviders(_ providers: [NSItemProvider]) {
        guard !providers.isEmpty else { return }
        isHarvestingSourceVideo = true
        hint = "Đang quét 0/\(providers.count) ảnh nguồn (36 góc 3D)…"
        Task { [weak self] in
            guard let self = self else { return }
            do {
                let res = try await SourceVideoHarvester.harvestFromProviders(providers) { done, total in
                    Task { @MainActor [weak self] in
                        self?.hint = "Đang quét \(done)/\(total) ảnh nguồn (36 góc 3D)…"
                    }
                }
                await MainActor.run {
                    for (slot, angle) in res.slotBest {
                        self.slots[slot] = SourceSlotState(
                            thumb: angle.thumb,
                            embedding: angle.embedding,
                            detectedYaw: angle.yawDeg,
                            detectedPitch: angle.pitchDeg,
                            geometry: angle.geometry,
                            statusText: "Đa góc 3D",
                            isValid: true
                        )
                    }
                    self.sourcePhotoBank = Array(res.harvestedAngles.prefix(40))
                    self.harvestedExtraPoses = res.allPoses
                    self.isHarvestingSourceVideo = false
                    self.hint = "Đã quét \(res.validFaces)/\(providers.count) ảnh → lưu \(self.sourcePhotoBank.count) góc 3D sắc nét nhất! · 3D: \(self.accuracyPercent)%"
                    LocalVaultStore.shared.saveFaceProfile(name: "", slots: self.slots, bank: self.sourcePhotoBank)
                    self.savedFaces = LocalVaultStore.shared.loadFaces()
                }
            } catch {
                await MainActor.run {
                    self.isHarvestingSourceVideo = false
                    self.hint = "Lỗi quét ảnh nguồn: \(error.localizedDescription)"
                }
            }
        }
    }

    func loadMultipleSourcePhotos(_ images: [UIImage]) {
        guard !images.isEmpty else { return }
        isHarvestingSourceVideo = true
        hint = "Đang quét \(images.count) ảnh nguồn xây dựng đa góc 3D…"
        Task { [weak self] in
            guard let self = self else { return }
            do {
                let res = try await SourceVideoHarvester.harvestFromImages(images)
                await MainActor.run {
                    for (slot, angle) in res.slotBest {
                        self.slots[slot] = SourceSlotState(
                            thumb: angle.thumb,
                            embedding: angle.embedding,
                            detectedYaw: angle.yawDeg,
                            detectedPitch: angle.pitchDeg,
                            geometry: angle.geometry,
                            statusText: "Đa góc 3D",
                            isValid: true
                        )
                    }
                    self.sourcePhotoBank = Array(res.harvestedAngles.prefix(40))
                    self.harvestedExtraPoses = res.allPoses
                    self.isHarvestingSourceVideo = false
                    self.hint = "Đã quét \(self.sourcePhotoBank.count) góc 3D từ \(res.validFaces)/\(images.count) ảnh (\(res.slotBest.count)/5 ô chính) · 3D: \(self.accuracyPercent)%"
                    LocalVaultStore.shared.saveFaceProfile(name: "", slots: self.slots, bank: self.sourcePhotoBank)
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
                let (emb, thumb, yaw, pitch, geom, wide256) = try await SwapViewModel.extractSource(from: image)
                await MainActor.run {
                    self.customSources[targetID] = SourceSlotState(
                        thumb: thumb,
                        embedding: emb,
                        detectedYaw: yaw,
                        detectedPitch: pitch,
                        geometry: geom,
                        statusText: "Ảnh riêng",
                        isValid: true,
                        wideSource256: wide256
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
                isValid: true,
                wideSource256: picked.wideSource256,
                lipCrop256: picked.lipCrop256,
                lipOuter256: picked.lipOuter256,
                lipInner256: picked.lipInner256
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
                isValid: true,
                wideSource256: picked.wideSource256,
                lipCrop256: picked.lipCrop256,
                lipOuter256: picked.lipOuter256,
                lipInner256: picked.lipInner256
            )
            if sourcePhotoBank.count < 40 {
                let newAngle = HarvestedSourceAngle(thumb: picked.thumb, embedding: picked.embedding, yawDeg: picked.yawDeg, pitchDeg: picked.pitchDeg, geometry: picked.geometry, sharpness: 1.0)
                sourcePhotoBank.append(newAngle)
                harvestedExtraPoses = sourcePhotoBank.prefix(40).map {
                    PoseReferenceFace(yawDeg: $0.yawDeg, pitchDeg: $0.pitchDeg, embedding: $0.embedding, geometry: $0.geometry)
                }
            }
            LocalVaultStore.shared.saveFaceProfile(name: "", slots: slots, bank: sourcePhotoBank)
            savedFaces = LocalVaultStore.shared.loadFaces()
            hint = "Đã chọn góc \(sl.rawValue) (\(max(sourcePhotoBank.count, slots.count))/40) · 3D: \(accuracyPercent)%"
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
            var wide256: [Float] = []
            CVPixelBufferLockBaseAddress(buffer, .readOnly)
            if let base = CVPixelBufferGetBaseAddress(buffer) {
                let bpr = CVPixelBufferGetBytesPerRow(buffer)
                let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * cg.height)
                ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: cg.width, srcHeight: cg.height, srcBPR: bpr, dstToSrc: toFace.inverse(), size: sz, out: &crop1)
                ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: cg.width, srcHeight: cg.height, srcBPR: bpr, dstToSrc: toFaceIn.inverse(), size: sz, out: &crop2)
                ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: cg.width, srcHeight: cg.height, srcBPR: bpr, dstToSrc: toFaceOut.inverse(), size: sz, out: &crop3)
                wide256 = LivePortraitMouthEngine.extractWideCrop256(ptr: UnsafePointer(ptr), width: cg.width, height: cg.height, bpr: bpr, faceBox: face.box, scaleFactor: 2.3).0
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

            // [v21.3] Scan full 478-point 3D facial anatomy (forehead, eyes, cheeks, nose, jaw, chin, lips) on EVERY uploaded source photo!
            var detailedGeo = face.geometry
            var srcLipCrop256: [Float] = []
            var srcLipOuter256: [CGPoint] = []
            var srcLipInner256: [CGPoint] = []
            if let to256 = FaceAlign.similarity(from: face.points, to: FaceAlign.template(size: 256)) {
                var crop256 = [Float](repeating: 0, count: 256 * 256 * 3)
                CVPixelBufferLockBaseAddress(buffer, .readOnly)
                if let base = CVPixelBufferGetBaseAddress(buffer) {
                    let bpr = CVPixelBufferGetBytesPerRow(buffer)
                    let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * cg.height)
                    ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: cg.width, srcHeight: cg.height, srcBPR: bpr,
                                        dstToSrc: to256.inverse(), size: 256, out: &crop256)
                }
                CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
                if let lm478 = DenseFaceLandmarker().detect(planarRGB: crop256, size: 256) {
                    detailedGeo = FaceGeometryMetrics.fromMesh478(points: lm478.points, zDepths: lm478.zDepths, fallback: face.geometry)
                    if lm478.outerLips.count >= 12 && lm478.innerLips.count == lm478.outerLips.count {
                        srcLipCrop256 = crop256
                        srcLipOuter256 = lm478.outerLips
                        srcLipInner256 = lm478.innerLips
                    }
                }
            }
            let thumb = FrameImage.thumbnail(from: buffer, face: face.box, size: 220) ?? image
            results.append(ExtractedPhotoFace(thumb: thumb, embedding: emb, yawDeg: face.yawDeg, pitchDeg: face.pitchDeg, geometry: detailedGeo, wideSource256: wide256, lipCrop256: srcLipCrop256, lipOuter256: srcLipOuter256, lipInner256: srcLipInner256))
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

    static func extractSource(from image: UIImage) async throws -> ([Float], UIImage, Double, Double, FaceGeometryMetrics, [Float]) {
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
        var wide256: [Float] = []
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        if let base = CVPixelBufferGetBaseAddress(buffer) {
            let bpr = CVPixelBufferGetBytesPerRow(buffer)
            let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * cg.height)
            ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: cg.width, srcHeight: cg.height, srcBPR: bpr,
                                dstToSrc: toFace.inverse(), size: sz, out: &crop)
            wide256 = LivePortraitMouthEngine.extractWideCrop256(ptr: UnsafePointer(ptr), width: cg.width, height: cg.height, bpr: bpr, faceBox: face.box, scaleFactor: 2.3).0
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
        } else {
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
            throw ModelError.badIO("lock source pixel buffer")
        }
        let emb = try recognizer.embedding(planarRGB: crop)

        var detailedGeo = face.geometry
        if let to256 = FaceAlign.similarity(from: face.points, to: FaceAlign.template(size: 256)) {
            var crop256 = [Float](repeating: 0, count: 256 * 256 * 3)
            CVPixelBufferLockBaseAddress(buffer, .readOnly)
            if let base = CVPixelBufferGetBaseAddress(buffer) {
                let bpr = CVPixelBufferGetBytesPerRow(buffer)
                let ptr = base.bindMemory(to: UInt8.self, capacity: bpr * cg.height)
                ImageOps.warpToFace(base: UnsafePointer(ptr), srcWidth: cg.width, srcHeight: cg.height, srcBPR: bpr,
                                    dstToSrc: to256.inverse(), size: 256, out: &crop256)
            }
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
            if let lm478 = DenseFaceLandmarker().detect(planarRGB: crop256, size: 256) {
                detailedGeo = FaceGeometryMetrics.fromMesh478(points: lm478.points, zDepths: lm478.zDepths, fallback: face.geometry)
            }
        }
        let thumb = FrameImage.thumbnail(from: buffer, face: face.box, size: 220) ?? image
        return (emb, thumb, face.yawDeg, face.pitchDeg, detailedGeo, wide256)
    }

    // MARK: - Vault (Saved Faces & Saved Videos)

    /// [v25.1] Reconstructs a 256x256 LivePortrait-ready planar RGB crop from a saved Vault thumbnail
    /// so LivePortrait 2.3x source-mouth retargeting activates 100% even when loading saved Vault faces!
    private static func makeWide256FromThumb(_ thumb: UIImage?) -> [Float] {
        guard let img = thumb, let cg = normalizedUpCGImage(from: img) else { return [] }
        let side = 256
        var bgra = [UInt8](repeating: 0, count: side * side * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        let info = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let ctx = CGContext(data: &bgra, width: side, height: side, bitsPerComponent: 8, bytesPerRow: side * 4, space: cs, bitmapInfo: info) else {
            return []
        }
        ctx.interpolationQuality = .high
        // Vault thumbnails are ~1.65x face crops; scale gently to ~0.76 of canvas with edge-padded backdrop to match 2.3x LivePortrait domain
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: side, height: side))
        let inset = CGFloat(side) * 0.12
        ctx.draw(cg, in: CGRect(x: inset, y: inset, width: CGFloat(side) - inset * 2, height: CGFloat(side) - inset * 2))
        let plane = side * side
        var out = [Float](repeating: 0, count: plane * 3)
        let inv255: Float = 1.0 / 255.0
        for i in 0..<plane {
            let off = i * 4
            out[i]             = Float(bgra[off + 2]) * inv255
            out[plane + i]     = Float(bgra[off + 1]) * inv255
            out[2 * plane + i] = Float(bgra[off])     * inv255
        }
        return out
    }

    func applySavedFace(_ profile: SavedFaceProfile, force: Bool = false) {
        if isSourceBankLocked && !force {
            hint = "🔒 Bộ ảnh nguồn đang khoá cố định. Bấm Mở khoá nếu muốn đổi khuôn mặt khác."
            return
        }
        var loaded: [SourceAngleSlot: SourceSlotState] = [:]
        for angle in profile.angles {
            if let slot = SourceAngleSlot(rawValue: angle.slotRaw) {
                let thumbImg = LocalVaultStore.shared.faceThumb(fileName: angle.thumbFileName)
                loaded[slot] = SourceSlotState(
                    thumb: thumbImg,
                    embedding: angle.embedding,
                    detectedYaw: angle.yawDeg,
                    detectedPitch: angle.pitchDeg,
                    geometry: FaceGeometryMetrics(jawWidthRatio: angle.jawWidthRatio ?? 2.25, faceLengthRatio: angle.faceLengthRatio ?? 1.85),
                    statusText: "Đã lưu",
                    isValid: true,
                    wideSource256: Self.makeWide256FromThumb(thumbImg)
                )
            }
        }

        // [v28.11] Restore ALL up to 40 scanned photos & 3D pose embeddings from Vault (compatible with legacy 5-angle profiles)
        let bankSource = (profile.bankAngles?.isEmpty == false) ? profile.bankAngles! : profile.angles
        var restoredBank: [HarvestedSourceAngle] = []
        var restoredPoses: [PoseReferenceFace] = []
        restoredBank.reserveCapacity(bankSource.count)
        restoredPoses.reserveCapacity(bankSource.count)

        let fallbackThumb = loaded[.front]?.thumb ?? loaded.values.first?.thumb ?? UIImage()
        for item in bankSource.prefix(40) {
            let geom = FaceGeometryMetrics(
                jawWidthRatio: item.jawWidthRatio ?? 2.25,
                faceLengthRatio: item.faceLengthRatio ?? 1.85
            )
            let img = LocalVaultStore.shared.faceThumb(fileName: item.thumbFileName) ?? fallbackThumb
            restoredBank.append(HarvestedSourceAngle(
                thumb: img,
                embedding: item.embedding,
                yawDeg: item.yawDeg,
                pitchDeg: item.pitchDeg,
                geometry: geom,
                sharpness: item.sharpness ?? 1.0
            ))
            restoredPoses.append(PoseReferenceFace(
                yawDeg: item.yawDeg,
                pitchDeg: item.pitchDeg,
                embedding: item.embedding,
                geometry: geom
            ))
        }

        if !loaded.isEmpty || !restoredBank.isEmpty {
            slots = loaded
            sourcePhotoBank = restoredBank
            harvestedExtraPoses = restoredPoses
            let total = max(restoredBank.count, loaded.count)
            hint = "Đã nạp \(profile.name) (\(total)/40 góc · 3D \(accuracyPercent)%)"
        }
    }

    func assignSavedFace(_ profile: SavedFaceProfile, to targetID: UUID) {
        guard let primary = profile.angles.first(where: { $0.slotRaw == SourceAngleSlot.front.rawValue }) ?? profile.angles.first else { return }
        let thumbImg = LocalVaultStore.shared.faceThumb(fileName: primary.thumbFileName)
        customSources[targetID] = SourceSlotState(
            thumb: thumbImg,
            embedding: primary.embedding,
            detectedYaw: primary.yawDeg,
            detectedPitch: primary.pitchDeg,
            geometry: FaceGeometryMetrics(jawWidthRatio: primary.jawWidthRatio ?? 2.25, faceLengthRatio: primary.faceLengthRatio ?? 1.85),
            statusText: profile.name,
            isValid: true,
            wideSource256: Self.makeWide256FromThumb(thumbImg)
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
                defaultPoseRefs.append(PoseReferenceFace(yawDeg: st.detectedYaw, pitchDeg: st.detectedPitch, embedding: emb, geometry: st.geometry, wideSource256: st.wideSource256, lipCrop256: st.lipCrop256, lipOuter256: st.lipOuter256, lipInner256: st.lipInner256))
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
        let photoRunID = UUID()
        activeRunID = photoRunID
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
                if error is CancellationError { return }
                await MainActor.run {
                    guard self.activeRunID == photoRunID else { return }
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
        if isPhotoMode { startPhotoSwap(); return }
        guard canStart, let url = videoURL else { return }
        let chosen = candidates.filter { selectedIDs.contains($0.id) }
        guard !chosen.isEmpty else { return }

        var defaultPoseRefs: [PoseReferenceFace] = []
        for slot in SourceAngleSlot.allCases {
            if let st = slots[slot], st.isValid, let emb = st.embedding {
                defaultPoseRefs.append(PoseReferenceFace(yawDeg: st.detectedYaw, pitchDeg: st.detectedPitch, embedding: emb, geometry: st.geometry, wideSource256: st.wideSource256, lipCrop256: st.lipCrop256, lipOuter256: st.lipOuter256, lipInner256: st.lipInner256))
            }
        }
        if !harvestedExtraPoses.isEmpty {
            defaultPoseRefs.append(contentsOf: harvestedExtraPoses)
        }

        phase = .processing
        progress = 0
        stageLabel = "Đang khởi tạo AI…"
        etaCountdownText = ""
        progressDetail = ""
        thermalWarning = false
        hint = "Đang xử lý offline trên Neural Engine & Metal GPU…"

        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("FaceSwapPro-\(Int(Date().timeIntervalSince1970)).mp4")

        // [v22.7] Snapshot all @MainActor state, assign unique runID & start background work safely on MainActor
        UIApplication.shared.isIdleTimerDisabled = true
        let useBg = self.backgroundEnabled
        BackgroundRenderManager.shared.beginBackgroundWork(keepAliveAudio: useBg)
        let customMap = self.customSources
        let opts = self.options
        let capturedVideoName = self.videoName
        let capturedDefaultPoses = defaultPoseRefs
        let capturedChosen = chosen

        let runID = UUID()
        activeRunID = runID
        swapStartedAt = Date()
        workTask?.cancel()
        workTask = Task.detached(priority: .userInitiated) { [weak self] in
            guard let self = self else { return }
            do {
                let pipe = VideoPipeline()
                await MainActor.run { self.pipeline = pipe }
                let targets: [FaceTarget] = capturedChosen.compactMap { cand in
                    let poses: [PoseReferenceFace]
                    if let cst = customMap[cand.id], cst.isValid, let emb = cst.embedding {
                        poses = [PoseReferenceFace(yawDeg: cst.detectedYaw, pitchDeg: cst.detectedPitch, embedding: emb, geometry: cst.geometry, wideSource256: cst.wideSource256, lipCrop256: cst.lipCrop256, lipOuter256: cst.lipOuter256, lipInner256: cst.lipInner256)]
                    } else {
                        poses = capturedDefaultPoses
                    }
                    guard !poses.isEmpty else { return nil }
                    return FaceTarget(startTime: cand.time,
                                      normalizedBox: cand.normalizedBox,
                                      embedding: cand.embedding,
                                      sourcePoses: poses)
                }
                guard !targets.isEmpty else { throw ModelError.badIO("no valid source face") }

                try await pipe.process(inputURL: url,
                                       outputURL: outURL,
                                       sourcePoses: capturedDefaultPoses,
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
                        self.stageLabel = p.stageLabel.isEmpty ? "Đang xử lý" : p.stageLabel
                        if let eta = p.etaSeconds, eta >= 1 {
                            let mins = Int(eta) / 60
                            let secs = Int(eta) % 60
                            let etaStr = mins > 0 ? String(format: "%dp %02ds", mins, secs) : "\(secs)s"
                            self.etaCountdownText = "Còn ~\(etaStr)"
                            self.progressDetail = "Khung \(p.currentFrame)/\(p.totalFrames)"
                        } else {
                            self.etaCountdownText = p.fraction >= 0.96 ? "Đang xuất file…" : "Đang đo tốc độ…"
                            self.progressDetail = "Khung \(p.currentFrame)/\(p.totalFrames)"
                        }
                    }
                }

                let archived = await LocalVaultStore.shared.archiveSwappedVideo(from: outURL, title: capturedVideoName)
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
                if error is CancellationError {
                    await MainActor.run {
                        guard self.activeRunID == runID else { return }
                        UIApplication.shared.isIdleTimerDisabled = false
                        BackgroundRenderManager.shared.endBackgroundWork(notifySuccess: false)
                        self.phase = .idle
                        self.progress = 0
                        self.hint = "Đã huỷ xử lý an toàn"
                    }
                    return
                }
                await MainActor.run {
                    guard self.activeRunID == runID else { return }
                    BackgroundRenderManager.shared.endBackgroundWork(notifySuccess: false)
                    UIApplication.shared.isIdleTimerDisabled = false
                    self.phase = .failed(error.localizedDescription)
                    self.hint = error.localizedDescription
                }
            }
        }
    }

    func cancel() {
        if Date().timeIntervalSince(swapStartedAt) < 0.6 { return }
        activeRunID = UUID()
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
        if !isSourceBankLocked {
            slots = [:]
            sourcePhotoBank = []
            harvestedExtraPoses = []
        }
        customSources = [:]
        outputURL = nil
        phase = .idle
        progress = 0
        progressDetail = ""
        hint = isSourceBankLocked
            ? "Đã làm mới video (giữ nguyên bộ \(max(sourcePhotoBank.count, slots.count))/40 ảnh đang khoá)."
            : ""
    }

    // MARK: - [17] Live 1-Frame Preview Before Full Render

    func renderLivePreviewFrame() {
        let poses: [PoseReferenceFace] = SourceAngleSlot.allCases.compactMap { slot in
            guard let st = slots[slot], st.isValid, let emb = st.embedding else { return nil }
            return PoseReferenceFace(yawDeg: st.detectedYaw, pitchDeg: st.detectedPitch, embedding: emb, geometry: st.geometry, wideSource256: st.wideSource256, lipCrop256: st.lipCrop256, lipOuter256: st.lipOuter256, lipInner256: st.lipInner256)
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
        var hyperSwapVariantRaw: Int?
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
        var useVideoMouth: Bool?
        var keepOriginalEyebrows: Bool?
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
            hyperSwapVariantRaw: o.hyperSwapVariant.rawValue,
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
            useVideoMouth: o.useVideoMouth,
            keepOriginalEyebrows: o.keepOriginalEyebrows,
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
        o.hyperSwapVariant = HyperSwapVariant(rawValue: s.hyperSwapVariantRaw ?? 0) ?? .v1a
        o.speedMode = RenderSpeedMode(rawValue: s.speedModeRaw) ?? .balanced
        o.colorMatch = s.colorMatch
        o.detailBoost2x = s.detailBoost2x
        o.temporalSmooth = s.temporalSmooth
        o.xsegOcclusion = s.xsegOcclusion
        o.bisenetRegion = s.bisenetRegion
        o.preserveInnerMouth = s.preserveInnerMouth
        o.useVideoMouth = s.useVideoMouth ?? true
        o.keepOriginalEyebrows = s.keepOriginalEyebrows ?? false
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

        // v20.1 Fixed One-Time Clean Migration: actually persists cleaned defaults to UserDefaults
        // (v19.9 ran inside `isRestoringSettings = true` so `didSet` skipped saving and reloaded LivePortrait 100% on next launch!)
        let migKey = "faceswap.tuning.migrated_v20_1"
        var didMigrate = false
        if !UserDefaults.standard.bool(forKey: migKey) {
            o.expressionRestorer = false
            o.useCodeFormer = false
            o.glassesReflection = false
            o.restoreEyes = false
            o.gazeAlignment = false
            o.textureTransfer = 0.0
            if o.skinSmoothing > 0.12 { o.skinSmoothing = 0.08 }
            UserDefaults.standard.set(true, forKey: migKey)
            didMigrate = true
        }
        // [v28.3] One-Time Lean Defaults Migration: turns off dead/blurring/identity-drifting toggles on existing installs
        let migKey283 = "faceswap.tuning.migrated_v28_3"
        if !UserDefaults.standard.bool(forKey: migKey283) {
            o.useCodeFormer = false
            o.expressionRestorer = false
            o.faceEditor.enabled = false
            o.detailBoost2x = false
            o.contourMask = false
            o.bisenetRegion = true
            o.faceDebugger = false
            o.restoreEyes = false
            o.gazeAlignment = false
            o.makeupTransfer = 0.0
            o.differencingMask = false
            o.motionBlurMatch = false
            o.defocusMatch = false
            o.glassesReflection = false
            o.autoRotation = false
            o.textureTransfer = 0.14
            UserDefaults.standard.set(true, forKey: migKey283)
            didMigrate = true
        }

        options = o
        if let preset = CinemaPreset(rawValue: s.activePresetRaw) {
            activePreset = preset
        }
        autoAITuning = s.autoAITuning
        backgroundEnabled = s.backgroundEnabled
        if didMigrate {
            isRestoringSettings = false
            saveTuningSettingsIfReady()
        }
    }

}
