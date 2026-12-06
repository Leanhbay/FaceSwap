import Foundation
import UIKit
import AVFoundation

enum CloudColabError: LocalizedError {
    case invalidURL
    case missingSourcePhoto
    case unauthorized
    case serverError(String)
    case downloadFailed

    var errorDescription: String? {
        switch self {
        case .invalidURL: return "Link Colab không hợp lệ. Hãy bấm Mở Colab GPU rồi chạm nút Kết nối 1-chạm."
        case .missingSourcePhoto: return "Hãy chọn ít nhất 1 ảnh mặt chính diện trước khi ghép Online."
        case .unauthorized: return "Sai mã PIN kết nối Colab GPU."
        case .serverError(let msg): return "Colab GPU: \(msg)"
        case .downloadFailed: return "Không tải được video kết quả từ Colab."
        }
    }
}

struct ColabHealthResponse: Decodable {
    let ok: Bool
    let gpu: String?
    let engine: String?
}

struct ColabJobStartResponse: Decodable {
    let job_id: String
}

struct ColabJobStatusResponse: Decodable {
    let status: String
    let progress: Double?
    let detail: String?
    let error: String?
}

/// v18.0: Completely isolated Online Cloud GPU client (zero network activity when user stays in Offline mode!).
final class CloudColabClient {
    static let notebookURL = URL(string: "https://colab.research.google.com/github/Leanhbay/FaceSwap/blob/main/colab/FaceSwap_CloudGPU_Server.ipynb")!

    private static func normalizedBase(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while s.hasSuffix("/") { s.removeLast() }
        if !s.isEmpty && !s.hasPrefix("http://") && !s.hasPrefix("https://") {
            s = "https://" + s
        }
        return s
    }

    static func checkHealth(baseURL: String, pin: String) async throws -> String {
        let base = normalizedBase(baseURL)
        guard let url = URL(string: "\(base)/health") else { throw CloudColabError.invalidURL }
        var req = URLRequest(url: url)
        req.timeoutInterval = 15
        req.setValue(pin.trimmingCharacters(in: .whitespacesAndNewlines), forHTTPHeaderField: "X-Pin")
        let (data, resp) = try await URLSession.shared.data(for: req)
        guard let http = resp as? HTTPURLResponse else { throw CloudColabError.serverError("Không có phản hồi") }
        if http.statusCode == 401 || http.statusCode == 403 { throw CloudColabError.unauthorized }
        guard (200..<300).contains(http.statusCode) else {
            throw CloudColabError.serverError("HTTP \(http.statusCode)")
        }
        let info = try JSONDecoder().decode(ColabHealthResponse.self, from: data)
        guard info.ok else { throw CloudColabError.serverError("Server chưa sẵn sàng") }
        let gpu = info.gpu ?? "Colab GPU"
        let eng = info.engine ?? "Full Pro GPU"
        return "\(gpu) · \(eng)"
    }

    static func swapVideo(baseURL: String,
                          pin: String,
                          sourceImage: UIImage,
                          videoURL: URL,
                          options: SwapOptions,
                          progress: @escaping @Sendable (Double, String) -> Void) async throws -> URL {
        let trimStart = options.trimStartSeconds
        let trimEnd = options.trimEndSeconds
        let base = normalizedBase(baseURL)
        guard let uploadURL = URL(string: "\(base)/swap_video") else { throw CloudColabError.invalidURL }
        guard let jpgData = sourceImage.jpegData(compressionQuality: 0.92) else {
            throw CloudColabError.missingSourcePhoto
        }

        progress(0.05, "Đang chuẩn bị video gửi lên Colab GPU…")
        let sendVideoURL = try await exportTrimmedIfNeeded(videoURL: videoURL, start: trimStart, end: trimEnd)
        defer {
            if sendVideoURL != videoURL { try? FileManager.default.removeItem(at: sendVideoURL) }
        }
        let videoData = try Data(contentsOf: sendVideoURL)

        progress(0.14, "Đang tải ảnh & video lên Colab GPU…")
        let boundary = "Boundary-\(UUID().uuidString)"
        var body = Data()
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"source\"; filename=\"source.jpg\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: image/jpeg\r\n\r\n".data(using: .utf8)!)
        body.append(jpgData)
        body.append("\r\n".data(using: .utf8)!)

        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"video\"; filename=\"target.mp4\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: video/mp4\r\n\r\n".data(using: .utf8)!)
        body.append(videoData)
        body.append("\r\n".data(using: .utf8)!)

        let optsDict: [String: Any] = [
            "speedMode": options.speedMode.rawValue,
            "blendStrength": options.blendStrength,
            "enhancerBlend": Double(options.enhancerBlend),
            "detailBoost2x": options.detailBoost2x,
            "useCodeFormer": options.useCodeFormer,
            "xsegOcclusion": options.xsegOcclusion,
            "bisenetRegion": options.bisenetRegion,
            "preserveInnerMouth": options.preserveInnerMouth,
            "maskBlur": Double(options.maskBlur),
            "expressionRestorer": options.expressionRestorer,
            "expressionFactor": Double(options.expressionFactor),
            "frameEnhancer": options.frameEnhancer,
            "skinSmoothing": Double(options.skinSmoothing),
            "faceBrightness": Double(options.faceBrightness),
            "faceWarmth": Double(options.faceWarmth),
            "maxDimension": Double(options.maxDimension)
        ]
        let optsJSON = (try? JSONSerialization.data(withJSONObject: optsDict)) ?? Data("{}".utf8)
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"options_json\"\r\n\r\n".data(using: .utf8)!)
        body.append(optsJSON)
        body.append("\r\n--\(boundary)--\r\n".data(using: .utf8)!)

        var req = URLRequest(url: uploadURL)
        req.httpMethod = "POST"
        req.timeoutInterval = 300
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        req.setValue(pin.trimmingCharacters(in: .whitespacesAndNewlines), forHTTPHeaderField: "X-Pin")
        req.httpBody = body

        let (startData, startResp) = try await URLSession.shared.data(for: req)
        guard let http = startResp as? HTTPURLResponse else { throw CloudColabError.serverError("Mất kết nối") }
        if http.statusCode == 401 || http.statusCode == 403 { throw CloudColabError.unauthorized }
        guard (200..<300).contains(http.statusCode) else {
            let txt = String(data: startData, encoding: .utf8) ?? "HTTP \(http.statusCode)"
            throw CloudColabError.serverError(txt)
        }
        let started = try JSONDecoder().decode(ColabJobStartResponse.self, from: startData)
        let jobID = started.job_id

        // Poll job status until done
        guard let statusURL = URL(string: "\(base)/status/\(jobID)"),
              let dlURL = URL(string: "\(base)/download/\(jobID)") else {
            throw CloudColabError.invalidURL
        }

        while true {
            try Task.checkCancellation()
            try await Task.sleep(nanoseconds: 2_000_000_000)
            var sReq = URLRequest(url: statusURL)
            sReq.timeoutInterval = 30
            sReq.setValue(pin.trimmingCharacters(in: .whitespacesAndNewlines), forHTTPHeaderField: "X-Pin")
            let (sData, _) = try await URLSession.shared.data(for: sReq)
            if let st = try? JSONDecoder().decode(ColabJobStatusResponse.self, from: sData) {
                let p = min(max(st.progress ?? 0.2, 0.0), 1.0)
                let scaled = 0.18 + p * 0.74
                progress(scaled, st.detail ?? "Colab GPU đang ghép (\(Int(p * 100))%)…")
                if st.status == "done" {
                    break
                } else if st.status == "failed" {
                    throw CloudColabError.serverError(st.error ?? "Xử lý thất bại trên Colab")
                }
            }
        }

        progress(0.94, "Đang tải video kết quả từ Colab về iPhone…")
        var dReq = URLRequest(url: dlURL)
        dReq.timeoutInterval = 300
        dReq.setValue(pin.trimmingCharacters(in: .whitespacesAndNewlines), forHTTPHeaderField: "X-Pin")
        let (tmpURL, dResp) = try await URLSession.shared.download(for: dReq)
        guard let dHttp = dResp as? HTTPURLResponse, (200..<300).contains(dHttp.statusCode) else {
            throw CloudColabError.downloadFailed
        }
        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("FaceSwapColab-\(Int(Date().timeIntervalSince1970)).mp4")
        try? FileManager.default.removeItem(at: outURL)
        try FileManager.default.moveItem(at: tmpURL, to: outURL)
        progress(1.0, "Hoàn tất từ Colab GPU")
        return outURL
    }

    private static func exportTrimmedIfNeeded(videoURL: URL, start: Double, end: Double) async throws -> URL {
        let asset = AVURLAsset(url: videoURL)
        let dur = CMTimeGetSeconds((try? await asset.load(.duration)) ?? .zero)
        let validTrim = (end > start + 0.5) && (start > 0.1 || (dur > 0 && end < dur - 0.2))
        guard validTrim, let exporter = AVAssetExportSession(asset: asset, presetName: AVAssetExportPresetPassthrough) else {
            return videoURL
        }
        let out = FileManager.default.temporaryDirectory.appendingPathComponent("colab_trim_\(UUID().uuidString).mp4")
        try? FileManager.default.removeItem(at: out)
        exporter.outputURL = out
        exporter.outputFileType = .mp4
        exporter.timeRange = CMTimeRange(
            start: CMTime(seconds: max(0, start), preferredTimescale: 600),
            end: CMTime(seconds: min(dur > 0 ? dur : end, end), preferredTimescale: 600)
        )
        await exporter.export()
        return exporter.status == .completed ? out : videoURL
    }
}
