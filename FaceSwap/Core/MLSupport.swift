import Foundation
import CoreML
import UIKit

enum ModelError: LocalizedError {
    case missing(String)
    case badIO(String)
    case loadFailed(String)

    var errorDescription: String? {
        switch self {
        case .missing(let n): return "Thiếu model: \(n)"
        case .badIO(let n): return "Model \(n) có input/output không như mong đợi"
        case .loadFailed(let n): return "Không nạp được \(n)"
        }
    }
}

/// [v31.0] Selectable HyperSwap 256 variant (only 1 model is loaded in RAM at any time).
enum HyperSwapVariant: Int, CaseIterable, Identifiable {
    case v1a = 0
    case v1c = 1

    var id: Int { rawValue }

    var shortTitle: String {
        switch self {
        case .v1a: return "1A · Tự nhiên"
        case .v1c: return "1C · Giống nhất"
        }
    }

    var badgeName: String {
        switch self {
        case .v1a: return "HyperSwap 1A"
        case .v1c: return "HyperSwap 1C"
        }
    }

    var subtitle: String {
        switch self {
        case .v1a: return "Tách tóc/vật che, giữ trang điểm & chuyển động mượt nhất"
        case .v1c: return "Bám nét mắt, mũi, phom xương ảnh nguồn tối đa"
        }
    }
}

/// Locates the converted Core ML models inside the app bundle.
enum FaceModels {
    static func url(_ name: String) -> URL? {
        Bundle.main.url(forResource: name, withExtension: "mlmodelc")
            ?? Bundle.main.url(forResource: name, withExtension: "mlmodel")
    }

    static var reSwapper: URL? { url("reswapper_256") }
    static var hasReSwapper: Bool { reSwapper != nil && emap != nil }
    static var hyperSwapper: URL? { url("hyperswap_256") ?? url("hyperswap_1a_256") }
    static var hyperSwapper1C: URL? { url("hyperswap_1c_256") }
    static var hasHyperSwap1C: Bool { hyperSwapper1C != nil }
    static var hasDualHyperSwap: Bool { hyperSwapper != nil && hyperSwapper1C != nil }

    static func hyperSwapURL(for variant: HyperSwapVariant) -> URL? {
        switch variant {
        case .v1a: return hyperSwapper ?? hyperSwapper1C
        case .v1c: return hyperSwapper1C ?? hyperSwapper
        }
    }
    static var swapper: URL? { url("inswapper") }
    static var recognizer: URL? { url("w600k_r50") }
    static var scrfdDetector: URL? { url("scrfd_10g") }
    static var hasSCRFD: Bool { scrfdDetector != nil }
    static var enhancer: URL? { url("restoreformer_pp") ?? url("gpen_512") ?? url("gpen_256") ?? url("gfpgan") }
    static var hasRestoreFormerPP: Bool { url("restoreformer_pp") != nil }
    static var hasGPEN512: Bool { url("gpen_512") != nil }
    static var codeFormer: URL? { url("codeformer") }
    static var hasCodeFormer: Bool { codeFormer != nil }
    static var occluder: URL? { url("xseg_1") }
    static var occluderExtra: URL? { url("xseg_3") }
    static var faceParser: URL? { url("bisenet_18") }
    static var segformerFace: URL? { url("segformer_face") }
    static var hasSegFormerFace: Bool { segformerFace != nil }
    static var selfieMulticlass: URL? { url("selfie_multiclass") }
    static var hasSelfieMulticlass: Bool { selfieMulticlass != nil }
    static var hairSegmenter: URL? { url("hair_segmenter") }
    static var hasHairSegmenter: Bool { hairSegmenter != nil }
    static var faceMesh478: URL? { url("face_mesh_478") }
    static var hasFaceMesh478: Bool { faceMesh478 != nil }
    static var landmarker68: URL? { url("fan68") }
    static var lpFeature: URL? { url("lp_feature") }
    static var lpMotion: URL? { url("lp_motion") }
    static var lpStitcher: URL? { url("lp_stitcher") }
    static var lpEyeRetargeter: URL? { url("lp_eye_retarget") }
    static var lpLipRetargeter: URL? { url("lp_lip_retarget") }
    static var lpGenerator: URL? { url("lp_generator") }
    static var frameEnhancerSpan: URL? { url("span_x4") }
    static var frameEnhancerESRGAN: URL? { url("realesrgan_x2") }
    static var emap: URL? { Bundle.main.url(forResource: "emap", withExtension: "bin") }

    static var hasExpressionRestorer: Bool { lpFeature != nil && lpMotion != nil && lpGenerator != nil }
    static var hasFrameEnhancer: Bool { frameEnhancerSpan != nil || frameEnhancerESRGAN != nil }

    static var hasHyperSwap: Bool { hasReSwapper || hyperSwapper != nil || hyperSwapper1C != nil }
    static var isReady: Bool {
        recognizer != nil && (hasReSwapper || hyperSwapper != nil || hyperSwapper1C != nil || (swapper != nil && emap != nil))
    }

    static var missingList: [String] {
        var m: [String] = []
        if recognizer == nil { m.append("w600k_r50.mlmodelc") }
        if !hasReSwapper && hyperSwapper == nil && hyperSwapper1C == nil && (swapper == nil || emap == nil) {
            m.append("reswapper_256.mlmodelc")
        }
        return m
    }
}

// MARK: - MLMultiArray helpers

enum MLUtil {

    static func makeInput(shape: [NSNumber]) throws -> MLMultiArray {
        try MLMultiArray(shape: shape, dataType: .float32)
    }

    /// Stride-aware MLMultiArray writer: handles both contiguous and padded Apple Neural Engine strides
    /// so rows/channels are NEVER sheared or scrambled on iPhone.
    static func fill(_ arr: MLMultiArray, with values: [Float]) {
        let n = min(values.count, arr.count)
        guard n > 0 else { return }

        if arr.dataType == .float32, isContiguous(arr) {
            let dst = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            values.withUnsafeBufferPointer { src in
                dst.update(from: src.baseAddress!, count: n)
            }
            return
        }

        // v19.3 Zero-Copy Float16/Float32 fast paths (eliminates NSNumber boxing & MLShapedArray copies!)
        if arr.dataType == .float16, isContiguous(arr) {
            let dst = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            values.withUnsafeBufferPointer { src in
                guard let sp = src.baseAddress else { return }
                if n >= 65536 {
                    let chunks = 6
                    let per = (n + chunks - 1) / chunks
                    DispatchQueue.concurrentPerform(iterations: chunks) { c in
                        let s = c * per, e = min(n, s + per)
                        if s < e {
                            for i in s..<e { dst[i] = Float16(sp[i]) }
                        }
                    }
                } else {
                    for i in 0..<n { dst[i] = Float16(sp[i]) }
                }
            }
            return
        }

        let dims = arr.shape.map { $0.intValue }
        let strides = arr.strides.map { $0.intValue }

        if arr.dataType == .float16 && dims.count == 4 {
            let basePtr = arr.dataPointer.bindMemory(to: Float16.self, capacity: max(arr.count, 1))
            let d1 = dims[1], d2 = dims[2], d3 = dims[3]
            let s1 = strides[1], s2 = strides[2], s3 = strides[3]
            values.withUnsafeBufferPointer { src in
                guard let sp = src.baseAddress else { return }
                let plane = d2 * d3
                DispatchQueue.concurrentPerform(iterations: d1) { c in
                    let cOff = c * s1
                    let srcBase = c * plane
                    for y in 0..<d2 {
                        let yOff = cOff + y * s2
                        let rowBase = srcBase + y * d3
                        for x in 0..<d3 {
                            let idx = rowBase + x
                            if idx < n { basePtr[yOff + x * s3] = Float16(sp[idx]) }
                        }
                    }
                }
            }
            return
        }

        if arr.dataType == .float32 && dims.count == 4 {
            let basePtr = arr.dataPointer.bindMemory(to: Float.self, capacity: max(arr.count, 1))
            let d1 = dims[1], d2 = dims[2], d3 = dims[3]
            let s1 = strides[1], s2 = strides[2], s3 = strides[3]
            values.withUnsafeBufferPointer { src in
                guard let sp = src.baseAddress else { return }
                let plane = d2 * d3
                DispatchQueue.concurrentPerform(iterations: d1) { c in
                    let cOff = c * s1
                    let srcBase = c * plane
                    for y in 0..<d2 {
                        let yOff = cOff + y * s2
                        let rowBase = srcBase + y * d3
                        for x in 0..<d3 {
                            let idx = rowBase + x
                            if idx < n { basePtr[yOff + x * s3] = sp[idx] }
                        }
                    }
                }
            }
            return
        }

        if arr.dataType == .float32 && dims.count == 3 {
            let basePtr = arr.dataPointer.bindMemory(to: Float.self, capacity: max(arr.count, 1))
            let d1 = dims[1], d2 = dims[2]
            let s1 = strides[1], s2 = strides[2]
            var srcIdx = 0
            for j in 0..<d1 {
                let jOff = j * s1
                for k in 0..<d2 {
                    if srcIdx >= n { return }
                    basePtr[jOff + k * s2] = values[srcIdx]
                    srcIdx += 1
                }
            }
            return
        }

        if arr.dataType == .float32 && dims.count == 2 {
            let basePtr = arr.dataPointer.bindMemory(to: Float.self, capacity: max(arr.count, 1))
            let d1 = dims[1], s1 = strides[1]
            for j in 0..<min(d1, n) {
                basePtr[j * s1] = values[j]
            }
            return
        }

        // Generic fallback for any other shape/dataType
        for i in 0..<n {
            arr[i] = NSNumber(value: values[i])
        }
    }

    /// Reads an MLMultiArray into a flat [Float], with v19.3 Zero-Copy multi-core Float16/Float32 fast paths!
    static func readFloats(_ arr: MLMultiArray) -> [Float] {
        let count = arr.count
        guard count > 0 else { return [] }

        if arr.dataType == .float32, isContiguous(arr) {
            var out = [Float](repeating: 0, count: count)
            let p = arr.dataPointer.bindMemory(to: Float.self, capacity: count)
            out.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress!.update(from: p, count: count)
            }
            return out
        }

        if arr.dataType == .float16, isContiguous(arr) {
            var out = [Float](repeating: 0, count: count)
            let p = arr.dataPointer.bindMemory(to: Float16.self, capacity: count)
            out.withUnsafeMutableBufferPointer { dst in
                guard let dp = dst.baseAddress else { return }
                if count >= 65536 {
                    let chunks = 6
                    let per = (count + chunks - 1) / chunks
                    DispatchQueue.concurrentPerform(iterations: chunks) { c in
                        let s = c * per, e = min(count, s + per)
                        if s < e {
                            for i in s..<e { dp[i] = Float(p[i]) }
                        }
                    }
                } else {
                    for i in 0..<count { dp[i] = Float(p[i]) }
                }
            }
            return out
        }

        let dims = arr.shape.map { $0.intValue }
        let strides = arr.strides.map { $0.intValue }
        if dims.count == 4 && (arr.dataType == .float16 || arr.dataType == .float32) {
            let d1 = dims[1], d2 = dims[2], d3 = dims[3]
            let s1 = strides[1], s2 = strides[2], s3 = strides[3]
            let plane = d2 * d3
            if d1 * plane == count {
                var out = [Float](repeating: 0, count: count)
                let isF16 = (arr.dataType == .float16)
                out.withUnsafeMutableBufferPointer { dst in
                    guard let dp = dst.baseAddress else { return }
                    if isF16 {
                        let p16 = arr.dataPointer.bindMemory(to: Float16.self, capacity: max(count, 1))
                        DispatchQueue.concurrentPerform(iterations: d1) { c in
                            let cOff = c * s1, dstBase = c * plane
                            for y in 0..<d2 {
                                let yOff = cOff + y * s2, rowBase = dstBase + y * d3
                                for x in 0..<d3 { dp[rowBase + x] = Float(p16[yOff + x * s3]) }
                            }
                        }
                    } else {
                        let p32 = arr.dataPointer.bindMemory(to: Float.self, capacity: max(count, 1))
                        DispatchQueue.concurrentPerform(iterations: d1) { c in
                            let cOff = c * s1, dstBase = c * plane
                            for y in 0..<d2 {
                                let yOff = cOff + y * s2, rowBase = dstBase + y * d3
                                for x in 0..<d3 { dp[rowBase + x] = p32[yOff + x * s3] }
                            }
                        }
                    }
                }
                return out
            }
        }

        switch arr.dataType {
        case .float16:
            return MLShapedArray<Float16>(converting: arr).scalars.map { Float($0) }
        case .double:
            return MLShapedArray<Double>(converting: arr).scalars.map { Float($0) }
        default:
            return MLShapedArray<Float32>(converting: arr).scalars.map { Float($0) }
        }
    }

    static func isContiguous(_ arr: MLMultiArray) -> Bool {
        let dims = arr.shape.map { $0.intValue }
        guard !dims.isEmpty else { return true }
        var expected = [Int](repeating: 1, count: dims.count)
        var acc = 1
        for i in Swift.stride(from: dims.count - 1, through: 0, by: -1) {
            expected[i] = acc
            acc *= dims[i]
        }
        for i in 0..<dims.count where arr.strides[i].intValue != expected[i] {
            return false
        }
        return true
    }

    /// Softmax-free L2 normalisation (in place).
    static func l2Normalize(_ v: inout [Float]) {
        var sum: Float = 0
        for x in v { sum += x * x }
        let n = sum.squareRoot()
        guard n > 1e-8 else { return }
        for i in 0..<v.count { v[i] /= n }
    }

    static func cosine(_ a: [Float], _ b: [Float]) -> Float {
        let n = min(a.count, b.count)
        var dot: Float = 0, na: Float = 0, nb: Float = 0
        for i in 0..<n {
            dot += a[i] * b[i]
            na += a[i] * a[i]
            nb += b[i] * b[i]
        }
        let d = (na.squareRoot() * nb.squareRoot())
        return d > 1e-8 ? dot / d : 0
    }
}
