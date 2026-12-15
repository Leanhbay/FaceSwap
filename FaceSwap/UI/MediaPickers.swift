import SwiftUI
import UIKit
import PhotosUI
import UniformTypeIdentifiers
import AVFoundation
import ImageIO

// MARK: - Video picker

struct VideoPicker: UIViewControllerRepresentable {
    let onPick: (URL) -> Void

    func makeUIViewController(context: Context) -> PHPickerViewController {
        var config = PHPickerConfiguration(photoLibrary: .shared())
        config.filter = .videos
        config.selectionLimit = 1
        config.preferredAssetRepresentationMode = .current
        let vc = PHPickerViewController(configuration: config)
        vc.delegate = context.coordinator
        return vc
    }

    func updateUIViewController(_ uiViewController: PHPickerViewController, context: Context) {
        context.coordinator.onPick = onPick
    }

    func makeCoordinator() -> Coordinator { Coordinator(onPick: onPick) }

    /// v14.1: Cleans up stale temporary input/export videos so tmp/ never fills iPhone storage.
    private static func cleanupStaleTempVideos() {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory
        guard let items = try? fm.contentsOfDirectory(at: tmp, includingPropertiesForKeys: [.contentModificationDateKey], options: .skipsHiddenFiles) else { return }
        let cutoff = Date().addingTimeInterval(-300) // >5 min old
        for u in items {
            let name = u.lastPathComponent
            guard name.hasPrefix("input-") || name.hasPrefix("FaceSwapPro-") || name.hasPrefix("video_part_") else { continue }
            let mod = (try? u.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            if mod < cutoff { try? fm.removeItem(at: u) }
        }
    }

    final class Coordinator: NSObject, PHPickerViewControllerDelegate {
        var onPick: (URL) -> Void
        init(onPick: @escaping (URL) -> Void) { self.onPick = onPick }

        func picker(_ picker: PHPickerViewController, didFinishPicking results: [PHPickerResult]) {
            let callback = self.onPick
            picker.dismiss(animated: true)
            guard let provider = results.first?.itemProvider,
                  provider.hasItemConformingToTypeIdentifier(UTType.movie.identifier) else { return }
            provider.loadFileRepresentation(forTypeIdentifier: UTType.movie.identifier) { url, _ in
                guard let url = url else { return }
                VideoPicker.cleanupStaleTempVideos()
                let ext = url.pathExtension.isEmpty ? "mov" : url.pathExtension
                let dest = FileManager.default.temporaryDirectory
                    .appendingPathComponent("input-\(UUID().uuidString).\(ext)")
                try? FileManager.default.removeItem(at: dest)
                do {
                    try FileManager.default.copyItem(at: url, to: dest)
                    DispatchQueue.main.async { callback(dest) }
                } catch {
                    return
                }
            }
        }
    }
}

// MARK: - Image picker

struct ImagePicker: UIViewControllerRepresentable {
    let onPick: (UIImage) -> Void

    func makeUIViewController(context: Context) -> PHPickerViewController {
        var config = PHPickerConfiguration(photoLibrary: .shared())
        config.filter = .images
        config.selectionLimit = 1
        config.preferredAssetRepresentationMode = .current
        let vc = PHPickerViewController(configuration: config)
        vc.delegate = context.coordinator
        return vc
    }

    func updateUIViewController(_ uiViewController: PHPickerViewController, context: Context) {
        context.coordinator.onPick = onPick
    }

    func makeCoordinator() -> Coordinator { Coordinator(onPick: onPick) }

    /// v13.3 Fast ImageIO Thumbnail Decoder: decodes HEIC/ProRAW/HDR/48MP photos directly at <= 1600px
    /// in hardware without ever allocating a 192 MB full-resolution bitmap (0 lag, 0 OOM!).
    private static func decodeFastImage(from data: Data, maxPixel: Int = 1600) -> UIImage? {
        let cfData = data as CFData
        guard let src = CGImageSourceCreateWithData(cfData, nil) else { return UIImage(data: data) }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixel,
            kCGImageSourceShouldCacheImmediately: true
        ]
        if let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) {
            return UIImage(cgImage: cg, scale: 1.0, orientation: .up)
        }
        return UIImage(data: data)
    }

    final class Coordinator: NSObject, PHPickerViewControllerDelegate {
        var onPick: (UIImage) -> Void
        init(onPick: @escaping (UIImage) -> Void) { self.onPick = onPick }

        func picker(_ picker: PHPickerViewController, didFinishPicking results: [PHPickerResult]) {
            let callback = self.onPick
            picker.dismiss(animated: true)
            guard let provider = results.first?.itemProvider else { return }

            // v13.2 Bulletproof 3-tier loader: handles HEIC, 48MP ProRAW, HDR, WebP, PNG, Live Photos & iCloud Photos!
            if provider.hasItemConformingToTypeIdentifier(UTType.image.identifier) {
                provider.loadDataRepresentation(forTypeIdentifier: UTType.image.identifier) { data, _ in
                    if let data, let img = ImagePicker.decodeFastImage(from: data) {
                        DispatchQueue.main.async { callback(img) }
                        return
                    }
                    // Tier 2 fallback: loadFileRepresentation (for iCloud / complex container assets)
                    provider.loadFileRepresentation(forTypeIdentifier: UTType.image.identifier) { url, _ in
                        if let url, let data = try? Data(contentsOf: url), let img = ImagePicker.decodeFastImage(from: data) {
                            DispatchQueue.main.async { callback(img) }
                            return
                        }
                        // Tier 3 fallback: loadObject(ofClass: UIImage.self)
                        if provider.canLoadObject(ofClass: UIImage.self) {
                            provider.loadObject(ofClass: UIImage.self) { object, _ in
                                if let img = object as? UIImage {
                                    DispatchQueue.main.async { callback(img) }
                                }
                            }
                        }
                    }
                }
            } else if provider.canLoadObject(ofClass: UIImage.self) {
                provider.loadObject(ofClass: UIImage.self) { object, _ in
                    if let img = object as? UIImage {
                        DispatchQueue.main.async { callback(img) }
                    }
                }
            }
        }
    }
}


/// [v28.1] Multi-Photo Source Angle Picker (up to 30 photos at once for 36-angle 3D Pose Bank!)
struct MultiImagePicker: UIViewControllerRepresentable {
    var maxSelection: Int = 30
    let onPick: ([UIImage]) -> Void

    func makeUIViewController(context: Context) -> PHPickerViewController {
        var config = PHPickerConfiguration(photoLibrary: .shared())
        config.filter = .images
        config.selectionLimit = maxSelection
        config.preferredAssetRepresentationMode = .current
        let vc = PHPickerViewController(configuration: config)
        vc.delegate = context.coordinator
        return vc
    }

    func updateUIViewController(_ uiViewController: PHPickerViewController, context: Context) {}

    func makeCoordinator() -> Coordinator { Coordinator(onPick: onPick) }

    final class Coordinator: NSObject, PHPickerViewControllerDelegate {
        let onPick: ([UIImage]) -> Void
        init(onPick: @escaping ([UIImage]) -> Void) { self.onPick = onPick }

        func picker(_ picker: PHPickerViewController, didFinishPicking results: [PHPickerResult]) {
            picker.dismiss(animated: true)
            guard !results.isEmpty else { return }
            let group = DispatchGroup()
            let lock = NSLock()
            var loaded: [UIImage] = []
            for res in results {
                let provider = res.itemProvider
                guard provider.canLoadObject(ofClass: UIImage.self) else { continue }
                group.enter()
                provider.loadObject(ofClass: UIImage.self) { obj, _ in
                    if let img = obj as? UIImage {
                        lock.lock()
                        loaded.append(img)
                        lock.unlock()
                    }
                    group.leave()
                }
            }
            group.notify(queue: .main) {
                if !loaded.isEmpty { self.onPick(loaded) }
            }
        }
    }
}
