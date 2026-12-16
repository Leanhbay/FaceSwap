import Foundation
import UIKit
import AVFoundation

struct SavedFaceAngle: Codable, Hashable {
    let slotRaw: String
    let yawDeg: Double
    let pitchDeg: Double
    let embedding: [Float]
    let thumbFileName: String
    let jawWidthRatio: Float?
    let faceLengthRatio: Float?
    let sharpness: Float?

    init(
        slotRaw: String,
        yawDeg: Double,
        pitchDeg: Double,
        embedding: [Float],
        thumbFileName: String,
        jawWidthRatio: Float?,
        faceLengthRatio: Float?,
        sharpness: Float? = nil
    ) {
        self.slotRaw = slotRaw
        self.yawDeg = yawDeg
        self.pitchDeg = pitchDeg
        self.embedding = embedding
        self.thumbFileName = thumbFileName
        self.jawWidthRatio = jawWidthRatio
        self.faceLengthRatio = faceLengthRatio
        self.sharpness = sharpness
    }
}

struct SavedFaceProfile: Codable, Identifiable, Hashable {
    let id: UUID
    var name: String
    let createdAt: Date
    let angles: [SavedFaceAngle]
    /// [v28.11] Full scanned photo bank (up to 40 photos). Optional for 100% backward compatibility with older faces.json.
    let bankAngles: [SavedFaceAngle]?

    init(
        id: UUID,
        name: String,
        createdAt: Date,
        angles: [SavedFaceAngle],
        bankAngles: [SavedFaceAngle]? = nil
    ) {
        self.id = id
        self.name = name
        self.createdAt = createdAt
        self.angles = angles
        self.bankAngles = bankAngles
    }

    var angleCount: Int { max(angles.count, bankAngles?.count ?? 0) }
    var primaryThumbFileName: String? {
        angles.first(where: { $0.slotRaw == SourceAngleSlot.front.rawValue })?.thumbFileName
            ?? angles.first?.thumbFileName
            ?? bankAngles?.first?.thumbFileName
    }
}

struct SavedSwapVideo: Codable, Identifiable, Hashable {
    let id: UUID
    var title: String
    let createdAt: Date
    let durationSec: Double
    let fileSizeMB: Double
    let videoFileName: String
    let thumbFileName: String
}

/// Manages persistent on-device storage inside Documents/FaceSwapVault/
/// for both previously swapped videos and previously scanned face embeddings.
final class LocalVaultStore {
    static let shared = LocalVaultStore()

    private let fm = FileManager.default
    private let thumbCache: NSCache<NSString, UIImage> = {
        let c = NSCache<NSString, UIImage>()
        c.countLimit = 160
        return c
    }()
    private let baseDir: URL
    private let videosDir: URL
    private let facesDir: URL
    private let thumbsDir: URL
    private let videosIndexURL: URL
    private let facesIndexURL: URL

    private init() {
        let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())
        baseDir = docs.appendingPathComponent("FaceSwapVault", isDirectory: true)
        videosDir = baseDir.appendingPathComponent("Videos", isDirectory: true)
        facesDir = baseDir.appendingPathComponent("Faces", isDirectory: true)
        thumbsDir = baseDir.appendingPathComponent("Thumbs", isDirectory: true)
        videosIndexURL = baseDir.appendingPathComponent("videos.json")
        facesIndexURL = baseDir.appendingPathComponent("faces.json")

        try? fm.createDirectory(at: videosDir, withIntermediateDirectories: true)
        try? fm.createDirectory(at: facesDir, withIntermediateDirectories: true)
        try? fm.createDirectory(at: thumbsDir, withIntermediateDirectories: true)
    }

    // MARK: - Saved Videos

    func loadVideos() -> [SavedSwapVideo] {
        guard let data = try? Data(contentsOf: videosIndexURL),
              let list = try? JSONDecoder().decode([SavedSwapVideo].self, from: data) else {
            return []
        }
        return list.filter { fm.fileExists(atPath: videoURL(for: $0).path) }
            .sorted { $0.createdAt > $1.createdAt }
    }

    func videoURL(for item: SavedSwapVideo) -> URL {
        videosDir.appendingPathComponent(item.videoFileName)
    }

    func videoThumb(for item: SavedSwapVideo) -> UIImage? {
        let key = ("v_" + item.thumbFileName) as NSString
        if let cached = thumbCache.object(forKey: key) { return cached }
        let url = thumbsDir.appendingPathComponent(item.thumbFileName)
        guard let data = try? Data(contentsOf: url), let img = UIImage(data: data) else { return nil }
        thumbCache.setObject(img, forKey: key)
        return img
    }

    func archiveSwappedVideo(from tempURL: URL, title: String) async -> SavedSwapVideo? {
        let id = UUID()
        let vName = "swap_\(id.uuidString).mp4"
        let tName = "vthumb_\(id.uuidString).jpg"
        let dstURL = videosDir.appendingPathComponent(vName)
        let thumbURL = thumbsDir.appendingPathComponent(tName)

        do {
            try? fm.removeItem(at: dstURL)
            try fm.copyItem(at: tempURL, to: dstURL)
        } catch {
            return nil
        }

        let attrs = try? fm.attributesOfItem(atPath: dstURL.path)
        let bytes = (attrs?[.size] as? NSNumber)?.doubleValue ?? 0
        let sizeMB = bytes / (1024.0 * 1024.0)

        let asset = AVURLAsset(url: dstURL)
        let durCM = (try? await asset.load(.duration)) ?? .zero
        let dur = CMTimeGetSeconds(durCM)
        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        gen.maximumSize = CGSize(width: 480, height: 480)
        if let cg = try? await gen.image(at: CMTime(seconds: min(0.5, max(0, dur * 0.2)), preferredTimescale: 600)).image {
            let ui = UIImage(cgImage: cg)
            if let jpg = ui.jpegData(compressionQuality: 0.82) {
                try? jpg.write(to: thumbURL)
            }
        }

        let entry = SavedSwapVideo(
            id: id,
            title: title.isEmpty ? "Video hoán đổi" : title,
            createdAt: Date(),
            durationSec: dur,
            fileSizeMB: sizeMB,
            videoFileName: vName,
            thumbFileName: tName
        )
        var all = loadVideos()
        all.insert(entry, at: 0)
        persistVideos(all)
        return entry
    }

    func deleteVideo(_ item: SavedSwapVideo) {
        try? fm.removeItem(at: videoURL(for: item))
        try? fm.removeItem(at: thumbsDir.appendingPathComponent(item.thumbFileName))
        let remaining = loadVideos().filter { $0.id != item.id }
        persistVideos(remaining)
    }

    private func persistVideos(_ list: [SavedSwapVideo]) {
        if let data = try? JSONEncoder().encode(list) {
            try? data.write(to: videosIndexURL, options: .atomic)
        }
    }

    // MARK: - Saved Face Profiles

    func loadFaces() -> [SavedFaceProfile] {
        guard let data = try? Data(contentsOf: facesIndexURL),
              let list = try? JSONDecoder().decode([SavedFaceProfile].self, from: data) else {
            return []
        }
        return list.sorted { $0.createdAt > $1.createdAt }
    }

    func faceThumb(fileName: String?) -> UIImage? {
        guard let name = fileName else { return nil }
        let key = ("f_" + name) as NSString
        if let cached = thumbCache.object(forKey: key) { return cached }
        let url = facesDir.appendingPathComponent(name)
        guard let data = try? Data(contentsOf: url), let img = UIImage(data: data) else { return nil }
        thumbCache.setObject(img, forKey: key)
        return img
    }

    @discardableResult
    func saveFaceProfile(
        name: String,
        slots: [SourceAngleSlot: SourceSlotState],
        bank: [HarvestedSourceAngle] = [],
        allowShrink: Bool = false
    ) -> SavedFaceProfile? {
        var savedAngles: [SavedFaceAngle] = []
        for slot in SourceAngleSlot.allCases {
            guard let st = slots[slot], st.isValid, let emb = st.embedding else { continue }
            let fName = "face_\(UUID().uuidString).jpg"
            if let img = st.thumb, let jpg = img.jpegData(compressionQuality: 0.85) {
                try? jpg.write(to: facesDir.appendingPathComponent(fName))
            }
            savedAngles.append(SavedFaceAngle(
                slotRaw: slot.rawValue,
                yawDeg: st.detectedYaw,
                pitchDeg: st.detectedPitch,
                embedding: emb,
                thumbFileName: fName,
                jawWidthRatio: st.geometry.jawWidthRatio,
                faceLengthRatio: st.geometry.faceLengthRatio,
                sharpness: 1.0
            ))
        }

        // [v28.11] Persist ALL scanned photos in the 40-photo bank (not just the 5 primary slots)
        var savedBank: [SavedFaceAngle] = []
        let limitedBank = Array(bank.prefix(40))
        if !limitedBank.isEmpty {
            savedBank.reserveCapacity(limitedBank.count)
            for (idx, item) in limitedBank.enumerated() {
                let fName = "bank_\(UUID().uuidString).jpg"
                if let jpg = item.thumb.jpegData(compressionQuality: 0.80) {
                    try? jpg.write(to: facesDir.appendingPathComponent(fName))
                }
                savedBank.append(SavedFaceAngle(
                    slotRaw: "bank_\(idx)",
                    yawDeg: item.yawDeg,
                    pitchDeg: item.pitchDeg,
                    embedding: item.embedding,
                    thumbFileName: fName,
                    jawWidthRatio: item.geometry.jawWidthRatio,
                    faceLengthRatio: item.geometry.faceLengthRatio,
                    sharpness: item.sharpness
                ))
            }
        }

        guard !savedAngles.isEmpty || !savedBank.isEmpty else { return nil }

        let newCount = max(savedAngles.count, savedBank.count)
        let primaryEmb = savedAngles.first(where: { $0.slotRaw == SourceAngleSlot.front.rawValue })?.embedding
            ?? savedAngles.first?.embedding
            ?? savedBank.first?.embedding

        // Deduplicate by primary embedding cosine similarity (> 0.90 updates existing profile)
        var all = loadFaces()
        if let firstEmb = primaryEmb,
           let dupIdx = all.firstIndex(where: { prof in
               let oldEmb = prof.angles.first(where: { $0.slotRaw == SourceAngleSlot.front.rawValue })?.embedding
                   ?? prof.angles.first?.embedding
                   ?? prof.bankAngles?.first?.embedding
               guard let oldEmb else { return false }
               return MLUtil.cosine(oldEmb, firstEmb) > 0.90 && (allowShrink || prof.angleCount <= newCount)
           }) {
            let old = all[dupIdx]
            for a in old.angles { try? fm.removeItem(at: facesDir.appendingPathComponent(a.thumbFileName)) }
            for b in (old.bankAngles ?? []) { try? fm.removeItem(at: facesDir.appendingPathComponent(b.thumbFileName)) }
            let updated = SavedFaceProfile(
                id: old.id,
                name: old.name,
                createdAt: Date(),
                angles: savedAngles,
                bankAngles: savedBank.isEmpty ? nil : savedBank
            )
            all[dupIdx] = updated
            persistFaces(all)
            return updated
        }

        let cleanName = name.isEmpty ? "Mặt #\(all.count + 1)" : name
        let profile = SavedFaceProfile(
            id: UUID(),
            name: cleanName,
            createdAt: Date(),
            angles: savedAngles,
            bankAngles: savedBank.isEmpty ? nil : savedBank
        )
        all.insert(profile, at: 0)
        persistFaces(all)
        return profile
    }

    @discardableResult
    func saveSingleFace(name: String, thumb: UIImage, embedding: [Float], yaw: Double, pitch: Double, geometry: FaceGeometryMetrics = .neutral) -> SavedFaceProfile? {
        let state = SourceSlotState(thumb: thumb, embedding: embedding, detectedYaw: yaw, detectedPitch: pitch, geometry: geometry, statusText: "Đã lưu", isValid: true)
        return saveFaceProfile(name: name, slots: [.front: state])
    }

    func deleteFace(_ profile: SavedFaceProfile) {
        for a in profile.angles {
            try? fm.removeItem(at: facesDir.appendingPathComponent(a.thumbFileName))
        }
        for b in (profile.bankAngles ?? []) {
            try? fm.removeItem(at: facesDir.appendingPathComponent(b.thumbFileName))
        }
        let remaining = loadFaces().filter { $0.id != profile.id }
        persistFaces(remaining)
    }

    private func persistFaces(_ list: [SavedFaceProfile]) {
        if let data = try? JSONEncoder().encode(list) {
            try? data.write(to: facesIndexURL, options: .atomic)
        }
    }
}
