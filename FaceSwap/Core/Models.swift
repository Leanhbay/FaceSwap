import Foundation
import CoreML

/// ArcFace (w600k_r50) -> 512-d identity embedding.
final class ArcFace {
    private let model: MLModel
    private let inputName: String
    private let outputName: String
    private var inputArray: MLMultiArray

    static let inputSize = 112

    init(url: URL) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all
        do {
            model = try MLModel(contentsOf: url, configuration: cfg)
        } catch {
            throw ModelError.loadFailed("w600k_r50")
        }

        guard let inp = model.modelDescription.inputDescriptionsByName.first,
              let out = model.modelDescription.outputDescriptionsByName.first else {
            throw ModelError.badIO("w600k_r50")
        }
        inputName = inp.key
        outputName = out.key

        // Shape can be [1,3,112,112] or [1,112,112,3] depending on conversion; handle both.
        var shape: [NSNumber] = [1, 3, 112, 112]
        if let constraint = inp.value.multiArrayConstraint {
            let s = constraint.shape.map { $0.intValue }
            if s.count == 4 { shape = s.map { NSNumber(value: $0) } }
        }
        self.chw = shape[3].intValue == 112   // true when layout is NCHW
        inputArray = try MLUtil.makeInput(shape: shape)
    }

    private let chw: Bool

    /// `rgb` is planar RGB in 0...1 with layout [R plane][G plane][B plane], 112*112.
    func embedding(planarRGB rgb: [Float]) throws -> [Float] {
        let size = ArcFace.inputSize
        let plane = size * size
        guard rgb.count >= plane * 3 else { throw ModelError.badIO("arcface input") }

        let n = plane * 3
        var buf = [Float](repeating: 0, count: n)
        // ArcFace normalisation: (x*255 - 127.5) / 127.5
        for c in 0..<3 {
            for i in 0..<plane {
                buf[c * plane + i] = (rgb[c * plane + i] * 255.0 - 127.5) / 127.5
            }
        }

        if !chw {
            // NHWC: interleave
            var nhwc = [Float](repeating: 0, count: n)
            for i in 0..<plane {
                nhwc[i * 3 + 0] = buf[i]
                nhwc[i * 3 + 1] = buf[plane + i]
                nhwc[i * 3 + 2] = buf[plane * 2 + i]
            }
            buf = nhwc
        }

        MLUtil.fill(inputArray, with: buf)
        let provider = try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: inputArray)])
        let result = try model.prediction(from: provider)
        guard let arr = result.featureValue(for: outputName)?.multiArrayValue else {
            throw ModelError.badIO("arcface output")
        }
        var emb = MLUtil.readFloats(arr)
        guard emb.count >= 128 else { throw ModelError.badIO("arcface output size") }
        MLUtil.l2Normalize(&emb)
        return emb
    }
}

/// inswapper_128 wrapped in Core ML.
final class FaceSwapper {
    static let faceSize = 128

    private let model: MLModel
    private let targetName: String
    private let sourceName: String
    private let outputName: String
    private let targetShape: [NSNumber]

    private var targetArray: MLMultiArray
    private var sourceArray: MLMultiArray
    private let emap: [Float]   // 512 x 512, row-major

    init(swapperURL: URL, emapURL: URL) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all
        do {
            model = try MLModel(contentsOf: swapperURL, configuration: cfg)
        } catch {
            throw ModelError.loadFailed("inswapper")
        }

        // Find the image input (3x128x128) and the latent input (512).
        var imgName: String?
        var imgShape: [NSNumber] = [1, 3, 128, 128]
        var latName: String?
        for (name, desc) in model.modelDescription.inputDescriptionsByName {
            if let c = desc.multiArrayConstraint {
                let shape = c.shape.map { $0.intValue }
                if shape.contains(512) {
                    latName = name
                } else if shape.count == 4 {
                    imgName = name
                    imgShape = shape.map { NSNumber(value: $0) }
                }
            }
        }
        guard let img = imgName, let lat = latName,
              let outName = model.modelDescription.outputDescriptionsByName.keys.first else {
            throw ModelError.badIO("inswapper")
        }
        targetName = img
        sourceName = lat
        outputName = outName
        targetShape = imgShape

        targetArray = try MLUtil.makeInput(shape: imgShape)
        let latShape = model.modelDescription.inputDescriptionsByName[lat]?.multiArrayConstraint?.shape.map { NSNumber(value: $0.intValue) } ?? [1, 512]
        sourceArray = try MLUtil.makeInput(shape: latShape)

        let data = try Data(contentsOf: emapURL)
        guard data.count == 512 * 512 * 4 else { throw ModelError.badIO("emap") }
        var table = [Float](repeating: 0, count: 512 * 512)
        _ = table.withUnsafeMutableBytes { raw in
            data.copyBytes(to: raw)
        }
        emap = table
    }

    /// insightface emap: latent = embedding * emap  (i.e. emapᵀ · e), then L2 normalise.
    func latent(from embedding: [Float]) -> [Float] {
        var e = embedding
        guard e.count >= 512 else { return [] }
        if e.count > 512 { e = Array(e[0..<512]) }
        MLUtil.l2Normalize(&e)

        var out = [Float](repeating: 0, count: 512)
        e.withUnsafeBufferPointer { ep in
            emap.withUnsafeBufferPointer { mp in
                out.withUnsafeMutableBufferPointer { op in
                    for k in 0..<512 {
                        let ek = ep[k]
                        if ek == 0 { continue }
                        let row = k * 512
                        for j in 0..<512 {
                            op[j] += ek * mp[row + j]
                        }
                    }
                }
            }
        }
        MLUtil.l2Normalize(&out)
        return out
    }

    /// `target` is planar RGB 0...1, 128*128*3.
    func swap(target: [Float]) throws -> [Float] {
        let size = FaceSwapper.faceSize
        let plane = size * size
        guard target.count >= plane * 3 else { throw ModelError.badIO("swapper input") }

        // NCHW (standard for inswapper). If conversion produced NHWC, adapt.
        let nchw = targetShape.count == 4 && targetShape[3].intValue == size
        if nchw {
            MLUtil.fill(targetArray, with: target)
        } else if targetShape.count == 4 {
            var nhwc = [Float](repeating: 0, count: plane * 3)
            for i in 0..<plane {
                nhwc[i * 3 + 0] = target[i]
                nhwc[i * 3 + 1] = target[plane + i]
                nhwc[i * 3 + 2] = target[plane * 2 + i]
            }
            MLUtil.fill(targetArray, with: nhwc)
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            targetName: MLFeatureValue(multiArray: targetArray),
            sourceName: MLFeatureValue(multiArray: sourceArray)
        ])
        let result = try model.prediction(from: provider)
        guard let arr = result.featureValue(for: outputName)?.multiArrayValue else {
            throw ModelError.badIO("swapper output")
        }
        var raw = MLUtil.readFloats(arr)
        guard raw.count >= plane * 3 else { throw ModelError.badIO("swapper output size") }

        // Check output layout (convert NHWC -> NCHW if CoreML exported NHWC)
        let outShape = arr.shape.map { $0.intValue }
        if outShape.count == 4 && outShape[3] == 3 && outShape[1] == size {
            var nchwOut = [Float](repeating: 0, count: plane * 3)
            for i in 0..<plane {
                nchwOut[i]             = raw[i * 3 + 0]
                nchwOut[plane + i]     = raw[i * 3 + 1]
                nchwOut[plane * 2 + i] = raw[i * 3 + 2]
            }
            raw = nchwOut
        }

        // Robust range detection using mean & negative fraction (prevents a single outlier pixel from
        // triggering [-1,1] or /255 rescaling and causing random gray/black flash frames!)
        let count = plane * 3
        var sumV: Double = 0
        var negCount = 0
        var highCount = 0
        for i in 0..<count {
            let v = raw[i]
            if !v.isFinite { raw[i] = 0; continue }
            sumV += Double(v)
            if v < -0.15 { negCount += 1 }
            if v > 2.5 { highCount += 1 }
        }
        let meanV = sumV / Double(count)
        let negFrac = Double(negCount) / Double(count)
        let highFrac = Double(highCount) / Double(count)

        if highFrac > 0.15 || meanV > 4.0 {
            for i in 0..<count { raw[i] = raw[i] / 255.0 }
        } else if negFrac > 0.12 && meanV < 0.25 {
            for i in 0..<count { raw[i] = (raw[i] + 1.0) * 0.5 }
        }
        for i in 0..<count {
            raw[i] = min(max(raw[i], 0.0), 1.0)
        }
        return raw
    }

    func setLatent(_ latent: [Float]) {
        MLUtil.fill(sourceArray, with: latent)
    }
}


/// Optional 512x512 Face Enhancer (GFPGAN v1.4) wrapped in Core ML for ultra-crisp eyes, lips, and skin.
final class FaceEnhancer {
    static let inputSize = 512

    private let model: MLModel
    private let inputName: String
    private let outputName: String
    private var inputArray: MLMultiArray

    init(url: URL) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndGPU
        model = try MLModel(contentsOf: url, configuration: cfg)
        guard let inp = model.modelDescription.inputDescriptionsByName.first,
              let out = model.modelDescription.outputDescriptionsByName.first else {
            throw ModelError.badIO("gfpgan")
        }
        inputName = inp.key
        outputName = out.key
        inputArray = try MLUtil.makeInput(shape: [1, 3, NSNumber(value: Self.inputSize), NSNumber(value: Self.inputSize)])
    }

    /// Upsamples 128x128 planar RGB [0...1] -> 512x512 -> runs GFPGAN -> blends back at `weight` (0...1).
    func enhance(face128: [Float], weight: Float) throws -> (pixels: [Float], size: Int) {
        let dstSize = Self.inputSize
        let up = Self.bilinearResize(face128, srcSize: 128, dstSize: dstSize)
        guard weight > 0.02 else { return (up, dstSize) }

        let n = dstSize * dstSize * 3
        var norm = [Float](repeating: 0, count: n)
        for i in 0..<n { norm[i] = up[i] * 2.0 - 1.0 }

        MLUtil.fill(inputArray, with: norm)
        let provider = try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: inputArray)])
        let res = try model.prediction(from: provider)
        guard let arr = res.featureValue(for: outputName)?.multiArrayValue else {
            return (up, dstSize)
        }
        var enhanced = MLUtil.readFloats(arr)
        guard enhanced.count >= n else { return (up, dstSize) }

        let w = min(max(weight, 0), 1)
        for i in 0..<n {
            let e = min(max((enhanced[i] + 1.0) * 0.5, 0.0), 1.0)
            enhanced[i] = up[i] * (1.0 - w) + e * w
        }
        return (enhanced, dstSize)
    }

    private static func bilinearResize(_ src: [Float], srcSize: Int, dstSize: Int) -> [Float] {
        let sPlane = srcSize * srcSize
        let dPlane = dstSize * dstSize
        var out = [Float](repeating: 0, count: dPlane * 3)
        let scale = Float(srcSize - 1) / Float(max(dstSize - 1, 1))
        for c in 0..<3 {
            let sOff = c * sPlane
            let dOff = c * dPlane
            for y in 0..<dstSize {
                let fy = Float(y) * scale
                let y0 = Int(fy), y1 = min(y0 + 1, srcSize - 1)
                let ay = fy - Float(y0)
                for x in 0..<dstSize {
                    let fx = Float(x) * scale
                    let x0 = Int(fx), x1 = min(x0 + 1, srcSize - 1)
                    let ax = fx - Float(x0)
                    let v00 = src[sOff + y0 * srcSize + x0]
                    let v10 = src[sOff + y0 * srcSize + x1]
                    let v01 = src[sOff + y1 * srcSize + x0]
                    let v11 = src[sOff + y1 * srcSize + x1]
                    out[dOff + y * dstSize + x] = (v00 * (1 - ax) + v10 * ax) * (1 - ay) + (v01 * (1 - ax) + v11 * ax) * ay
                }
            }
        }
        return out
    }
}
