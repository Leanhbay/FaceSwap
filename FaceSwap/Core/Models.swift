import Foundation
import CoreML

/// ArcFace (w600k_r50) -> 512-d L2-normalized identity embedding.
final class ArcFace {
    private let model: MLModel
    private let modelURL: URL
    private var cpuModel: MLModel?
    private let inputName: String
    private let outputName: String
    private var inputArray: MLMultiArray
    private let chw: Bool

    static let inputSize = 112

    init(url: URL) throws {
        self.modelURL = url
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndGPU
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

        var shape: [NSNumber] = [1, 3, 112, 112]
        if let constraint = inp.value.multiArrayConstraint {
            let s = constraint.shape.map { $0.intValue }
            if s.count == 4 { shape = s.map { NSNumber(value: $0) } }
        }
        self.chw = shape[3].intValue == 112
        inputArray = try MLUtil.makeInput(shape: shape)
    }

    /// `rgb` is planar RGB in [0...1], layout [R][G][B], 112*112.
    func embedding(planarRGB rgb: [Float]) throws -> [Float] {
        let size = ArcFace.inputSize
        let plane = size * size
        guard rgb.count >= plane * 3 else { throw ModelError.badIO("arcface input") }

        let n = plane * 3
        var buf = [Float](repeating: 0, count: n)
        for i in 0..<n {
            buf[i] = (rgb[i] * 255.0 - 127.5) / 127.5
        }

        if !chw {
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
        let activeModel: MLModel
        if BackgroundRenderManager.shared.isInBackground {
            if cpuModel == nil {
                let cpuCfg = MLModelConfiguration(); cpuCfg.computeUnits = .cpuOnly
                cpuModel = try? MLModel(contentsOf: modelURL, configuration: cpuCfg)
            }
            activeModel = cpuModel ?? model
        } else {
            activeModel = model
        }
        let result = try activeModel.prediction(from: provider)
        guard let arr = result.featureValue(for: outputName)?.multiArrayValue else {
            throw ModelError.badIO("arcface output")
        }
        var emb = MLUtil.readFloats(arr)
        guard emb.count >= 128 else { throw ModelError.badIO("arcface output size") }
        MLUtil.l2Normalize(&emb)
        return emb
    }
}

/// LiveFaceCam / FaceFusion HyperSwap 1B (256x256):
/// - Takes plain L2-normalized 512-d ArcFace embedding (NO emap matrix!)
/// - Input target RGB normalized to [-1, 1] at 256x256
/// - Outputs swapped RGB [0, 1] (256x256) PLUS its own neural occlusion-aware mask [0, 1] (256x256)!
final class HyperSwapper {
    static let faceSize = 256

    private let model: MLModel
    private let modelURL: URL
    private var cpuModel: MLModel?
    private let targetName: String
    private let sourceName: String
    private let faceOutName: String
    private let maskOutName: String?
    private let targetCHW: Bool
    private var targetArray: MLMultiArray
    private var sourceArray: MLMultiArray

    init(url: URL) throws {
        let cfg = MLModelConfiguration()
        self.modelURL = url
        // Use Metal GPU + CPU in foreground; lazy `.cpuOnly` mirror runs seamlessly in background!
        cfg.computeUnits = .cpuAndGPU
        do {
            model = try MLModel(contentsOf: url, configuration: cfg)
        } catch {
            throw ModelError.loadFailed("hyperswap_256")
        }

        var imgName: String?
        var imgShape: [NSNumber] = [1, 3, 256, 256]
        var srcName: String?
        var srcShape: [NSNumber] = [1, 512]
        for (name, desc) in model.modelDescription.inputDescriptionsByName {
            if let c = desc.multiArrayConstraint {
                let s = c.shape.map { $0.intValue }
                if s.contains(512) && s.count <= 2 {
                    srcName = name
                    srcShape = s.map { NSNumber(value: $0) }
                } else if s.count == 4 {
                    imgName = name
                    imgShape = s.map { NSNumber(value: $0) }
                }
            }
        }
        guard let tName = imgName, let sName = srcName else {
            throw ModelError.badIO("hyperswap_256 inputs")
        }

        // Identify the 3-channel RGB face output and optional 1-channel AI occlusion mask output
        var fOut: String?
        var mOut: String?
        for (name, desc) in model.modelDescription.outputDescriptionsByName {
            if let c = desc.multiArrayConstraint {
                let s = c.shape.map { $0.intValue }
                if s.contains(3) {
                    fOut = name
                } else if s.count >= 3 {
                    mOut = name
                }
            }
        }
        if fOut == nil {
            fOut = model.modelDescription.outputDescriptionsByName.keys.sorted().first
        }
        guard let faceOut = fOut else { throw ModelError.badIO("hyperswap_256 outputs") }

        targetName = tName
        sourceName = sName
        faceOutName = faceOut
        maskOutName = mOut
        targetCHW = imgShape[3].intValue == Self.faceSize
        targetArray = try MLUtil.makeInput(shape: imgShape)
        sourceArray = try MLUtil.makeInput(shape: srcShape)
    }

    func setEmbedding(_ embedding: [Float]) {
        var e = embedding
        guard e.count >= 512 else { return }
        if e.count > 512 { e = Array(e[0..<512]) }
        MLUtil.l2Normalize(&e)
        MLUtil.fill(sourceArray, with: e)
    }

    /// `targetPlanarRGB` is in [0...1], 256*256*3.
    /// Returns `(swappedPlanarRGB [0...1], optional AI occlusion mask [0...1] of size 256*256)`.
    func swap(targetPlanarRGB rgb: [Float]) throws -> (face: [Float], aiMask: [Float]?) {
        let size = Self.faceSize
        let plane = size * size
        let n = plane * 3
        guard rgb.count >= n else { throw ModelError.badIO("hyperswap input") }

        // Exact LiveFaceCam HyperSwapper normalization: RGB [0..1] -> [-1..1]
        var norm = [Float](repeating: 0, count: n)
        for i in 0..<n {
            norm[i] = rgb[i] * 2.0 - 1.0
        }

        if targetCHW {
            MLUtil.fill(targetArray, with: norm)
        } else {
            var nhwc = [Float](repeating: 0, count: n)
            for i in 0..<plane {
                nhwc[i * 3 + 0] = norm[i]
                nhwc[i * 3 + 1] = norm[plane + i]
                nhwc[i * 3 + 2] = norm[plane * 2 + i]
            }
            MLUtil.fill(targetArray, with: nhwc)
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            targetName: MLFeatureValue(multiArray: targetArray),
            sourceName: MLFeatureValue(multiArray: sourceArray)
        ])
        let activeModel: MLModel
        if BackgroundRenderManager.shared.isInBackground {
            if cpuModel == nil {
                let cpuCfg = MLModelConfiguration(); cpuCfg.computeUnits = .cpuOnly
                cpuModel = try? MLModel(contentsOf: modelURL, configuration: cpuCfg)
            }
            activeModel = cpuModel ?? model
        } else {
            activeModel = model
        }
        let result = try activeModel.prediction(from: provider)
        guard let fArr = result.featureValue(for: faceOutName)?.multiArrayValue else {
            throw ModelError.badIO("hyperswap face output")
        }
        var raw = MLUtil.readFloats(fArr)
        guard raw.count >= n else { throw ModelError.badIO("hyperswap output count") }

        let outShape = fArr.shape.map { $0.intValue }
        if outShape.count == 4 && outShape[3] == 3 && outShape[1] == size {
            var nchw = [Float](repeating: 0, count: n)
            for i in 0..<plane {
                nchw[i]             = raw[i * 3 + 0]
                nchw[plane + i]     = raw[i * 3 + 1]
                nchw[plane * 2 + i] = raw[i * 3 + 2]
            }
            raw = nchw
        }

        // Auto-detect HyperSwap output range ([-1..1] standard vs [0..1] vs [0..255])
        // PLUS NaN & Black-Oval Collapse Guard: never replace NaN with 0.0 (black)!
        var minRaw: Float = 1e9, maxRaw: Float = -1e9
        for i in stride(from: 0, to: n, by: 16) {
            let v = raw[i]
            if v.isFinite {
                if v < minRaw { minRaw = v }
                if v > maxRaw { maxRaw = v }
            }
        }
        let is255Range = maxRaw > 2.0
        let isUnitRange = !is255Range && minRaw >= -0.05 && maxRaw <= 1.08

        var nonFinite = 0
        var sumOut: Float = 0
        var sumIn: Float = 0
        for i in 0..<n {
            sumIn += rgb[i]
            let r = raw[i]
            if r.isFinite {
                let v: Float
                if is255Range { v = min(max(r / 255.0, 0.0), 1.0) }
                else if isUnitRange { v = min(max(r, 0.0), 1.0) }
                else { v = min(max(r * 0.5 + 0.5, 0.0), 1.0) }
                raw[i] = v
                sumOut += v
            } else {
                nonFinite += 1
                raw[i] = rgb[i]
                sumOut += rgb[i]
            }
        }
        let meanIn = sumIn / Float(n)
        let meanOut = sumOut / Float(n)
        // If model suffered FP16 collapse (>10% NaN or collapsed black while input is lit), abort this frame cleanly
        if nonFinite > (n / 10) || (meanOut < 0.035 && meanIn > 0.08) || (meanIn > 0.18 && meanOut < meanIn * 0.25) {
            throw ModelError.badIO("hyperswap collapsed frame")
        }

        // FaceFusion 3.9.2 uses outputs[0] + XSeg/BiSeNet; secondary mask tensors can be uncalibrated logits
        return (raw, nil)
    }
}

/// Classic InSwapper 128x128 fallback (used only if hyperswap_256.mlmodelc is absent).
final class FaceSwapper {
    static let faceSize = 128

    private let model: MLModel
    private let targetName: String
    private let sourceName: String
    private let outputName: String
    private let targetShape: [NSNumber]
    private var targetArray: MLMultiArray
    private var sourceArray: MLMultiArray
    private let emap: [Float]

    init(swapperURL: URL, emapURL: URL) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndGPU
        model = try MLModel(contentsOf: swapperURL, configuration: cfg)
        var imgName: String?
        var imgShape: [NSNumber] = [1, 3, 128, 128]
        var latName: String?
        for (name, desc) in model.modelDescription.inputDescriptionsByName {
            if let c = desc.multiArrayConstraint {
                let s = c.shape.map { $0.intValue }
                if s.contains(512) { latName = name }
                else if s.count == 4 { imgName = name; imgShape = s.map { NSNumber(value: $0) } }
            }
        }
        guard let img = imgName, let lat = latName,
              let outName = model.modelDescription.outputDescriptionsByName.keys.first else {
            throw ModelError.badIO("inswapper")
        }
        targetName = img; sourceName = lat; outputName = outName; targetShape = imgShape
        targetArray = try MLUtil.makeInput(shape: imgShape)
        let latShape = model.modelDescription.inputDescriptionsByName[lat]?.multiArrayConstraint?.shape.map { NSNumber(value: $0.intValue) } ?? [1, 512]
        sourceArray = try MLUtil.makeInput(shape: latShape)
        let data = try Data(contentsOf: emapURL)
        guard data.count == 512 * 512 * 4 else { throw ModelError.badIO("emap") }
        var table = [Float](repeating: 0, count: 512 * 512)
        _ = table.withUnsafeMutableBytes { data.copyBytes(to: $0) }
        emap = table
    }

    func latent(from embedding: [Float]) -> [Float] {
        var e = embedding
        guard e.count >= 512 else { return [] }
        if e.count > 512 { e = Array(e[0..<512]) }
        MLUtil.l2Normalize(&e)
        var out = [Float](repeating: 0, count: 512)
        for k in 0..<512 {
            let ek = e[k]
            if ek == 0 { continue }
            let row = k * 512
            for j in 0..<512 { out[j] += ek * emap[row + j] }
        }
        MLUtil.l2Normalize(&out)
        return out
    }

    func setLatent(_ latent: [Float]) {
        MLUtil.fill(sourceArray, with: latent)
    }

    func swap(target: [Float]) throws -> [Float] {
        let size = Self.faceSize
        let plane = size * size
        let n = plane * 3
        guard target.count >= n else { throw ModelError.badIO("swapper input") }
        MLUtil.fill(targetArray, with: target)
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            targetName: MLFeatureValue(multiArray: targetArray),
            sourceName: MLFeatureValue(multiArray: sourceArray)
        ])
        let res = try model.prediction(from: provider)
        guard let arr = res.featureValue(for: outputName)?.multiArrayValue else { throw ModelError.badIO("swapper output") }
        var raw = MLUtil.readFloats(arr)
        guard raw.count >= n else { throw ModelError.badIO("swapper output count") }
        let outShape = arr.shape.map { $0.intValue }
        if outShape.count == 4 && outShape[3] == 3 && outShape[1] == size {
            var nchw = [Float](repeating: 0, count: n)
            for i in 0..<plane {
                nchw[i]             = raw[i * 3 + 0]
                nchw[plane + i]     = raw[i * 3 + 1]
                nchw[plane * 2 + i] = raw[i * 3 + 2]
            }
            raw = nchw
        }
        var nonFinite = 0, sumOut: Float = 0, sumIn: Float = 0
        for i in 0..<n {
            sumIn += target[i]
            let r = raw[i]
            if r.isFinite {
                let v = min(max(r, 0), 1)
                raw[i] = v
                sumOut += v
            } else {
                nonFinite += 1
                raw[i] = target[i]
                sumOut += target[i]
            }
        }
        let meanIn = sumIn / Float(n), meanOut = sumOut / Float(n)
        if nonFinite > (n / 10) || (meanOut < 0.035 && meanIn > 0.08) || (meanIn > 0.18 && meanOut < meanIn * 0.25) {
            throw ModelError.badIO("inswapper collapsed frame")
        }
        return raw
    }
}

/// LiveFaceCam GPEN-BFR-256 (or GFPGAN 512) Core ML Face Detail Enhancer.
final class FaceEnhancer {
    let inputSize: Int
    private let model: MLModel
    private let modelURL: URL
    private var cpuModel: MLModel?
    private let inputName: String
    private let outputName: String
    private var inputArray: MLMultiArray

    init(url: URL) throws {
        let cfg = MLModelConfiguration()
        // GPEN-BFR-256 (StyleGAN2) can overflow FP16 on ANE causing black oval patches;
        // .cpuAndGPU runs smoothly on Apple Metal GPU with zero FP16 black-face corruption!
        self.modelURL = url
        cfg.computeUnits = .cpuAndGPU
        model = try MLModel(contentsOf: url, configuration: cfg)
        guard let inp = model.modelDescription.inputDescriptionsByName.first,
              let out = model.modelDescription.outputDescriptionsByName.first else {
            throw ModelError.badIO("enhancer")
        }
        inputName = inp.key
        outputName = out.key
        let shape = inp.value.multiArrayConstraint?.shape.map { $0.intValue } ?? [1, 3, 256, 256]
        self.inputSize = shape.count == 4 ? max(shape[2], shape[3]) : 256
        inputArray = try MLUtil.makeInput(shape: [1, 3, NSNumber(value: self.inputSize), NSNumber(value: self.inputSize)])
    }

    /// Enhances a planar RGB [0...1] face crop of `srcSize` and blends at `weight` (0...1).
    func enhance(face: [Float], srcSize: Int, weight: Float) throws -> (pixels: [Float], size: Int) {
        let dstSize = self.inputSize
        var up = face
        if srcSize != dstSize {
            ImageOps.upscaleBicubic(src: face, fromSize: srcSize, toSize: dstSize, out: &up)
        }
        guard weight > 0.02 else { return (up, dstSize) }

        let n = dstSize * dstSize * 3
        var norm = [Float](repeating: 0, count: n)
        for i in 0..<n { norm[i] = up[i] * 2.0 - 1.0 }

        MLUtil.fill(inputArray, with: norm)
        let provider = try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: inputArray)])
        let activeEnh: MLModel
        if BackgroundRenderManager.shared.isInBackground {
            if cpuModel == nil {
                let cpuCfg = MLModelConfiguration(); cpuCfg.computeUnits = .cpuOnly
                cpuModel = try? MLModel(contentsOf: modelURL, configuration: cpuCfg)
            }
            activeEnh = cpuModel ?? model
        } else {
            activeEnh = model
        }
        let res = try activeEnh.prediction(from: provider)
        guard let arr = res.featureValue(for: outputName)?.multiArrayValue else {
            return (up, dstSize)
        }
        var enhanced = MLUtil.readFloats(arr)
        guard enhanced.count >= n else { return (up, dstSize) }

        let w = min(max(weight, 0), 1)
        var nonFinite = 0
        var sumE: Float = 0
        var sumU: Float = 0
        for i in 0..<n {
            sumU += up[i]
            let rawE = enhanced[i]
            if rawE.isFinite {
                let e = min(max(rawE * 0.5 + 0.5, 0.0), 1.0)
                sumE += e
                enhanced[i] = up[i] * (1.0 - w) + e * w
            } else {
                nonFinite += 1
                sumE += up[i]
                enhanced[i] = up[i]
            }
        }
        // Black-collapse guard: if GPEN collapsed dark/NaN, keep clean HyperSwap pixels
        if nonFinite > (n / 12) || ((sumE / Float(n)) < 0.03 && (sumU / Float(n)) > 0.08) {
            return (up, dstSize)
        }
        return (enhanced, dstSize)
    }
}


/// [13] CodeFormer (NeurIPS 2022) Transformer Codebook Face Restorer with controllable Fidelity Weight `w` (0...1).
/// Ideal for dark, blurry, or heavily compressed video; automatically switches to `.cpuOnly` in background!
final class CodeFormerRestorer {
    private let model: MLModel
    private let modelURL: URL
    private var cpuModel: MLModel?
    private let imageInName: String
    private let weightInName: String?
    private let outputName: String
    private var imageArray: MLMultiArray
    private var weightArray: MLMultiArray?

    init(url: URL) throws {
        self.modelURL = url
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndGPU
        self.model = try MLModel(contentsOf: url, configuration: cfg)

        var imgN: String?
        var wN: String?
        for (name, desc) in model.modelDescription.inputDescriptionsByName {
            let s = desc.multiArrayConstraint?.shape.map { $0.intValue } ?? []
            if s.count == 4 { imgN = name }
            else { wN = name }
        }
        guard let iName = imgN,
              let oName = model.modelDescription.outputDescriptionsByName.keys.sorted().first else {
            throw ModelError.badIO("codeformer")
        }
        self.imageInName = iName
        self.weightInName = wN
        self.outputName = oName
        self.imageArray = try MLUtil.makeInput(shape: [1, 3, 512, 512])
        if wN != nil {
            self.weightArray = try? MLUtil.makeInput(shape: [1])
        }
    }

    func restore(face: [Float], srcSize: Int, fidelity: Float = 0.65, blend: Float = 0.70) throws -> (pixels: [Float], size: Int) {
        let dstSize = 512
        var up = face
        if srcSize != dstSize {
            ImageOps.upscaleBicubic(src: face, fromSize: srcSize, toSize: dstSize, out: &up)
        }
        guard blend > 0.02 else { return (up, dstSize) }

        let n = dstSize * dstSize * 3
        var norm = [Float](repeating: 0, count: n)
        for i in 0..<n { norm[i] = up[i] * 2.0 - 1.0 }
        MLUtil.fill(imageArray, with: norm)

        var dict: [String: MLFeatureValue] = [imageInName: MLFeatureValue(multiArray: imageArray)]
        if let wN = weightInName, let wArr = weightArray {
            MLUtil.fill(wArr, with: [min(max(fidelity, 0), 1)])
            dict[wN] = MLFeatureValue(multiArray: wArr)
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: dict)
        let activeModel: MLModel
        if BackgroundRenderManager.shared.isInBackground {
            if cpuModel == nil {
                let c = MLModelConfiguration(); c.computeUnits = .cpuOnly
                cpuModel = try? MLModel(contentsOf: modelURL, configuration: c)
            }
            activeModel = cpuModel ?? model
        } else {
            activeModel = model
        }

        let res = try activeModel.prediction(from: provider)
        guard let arr = res.featureValue(for: outputName)?.multiArrayValue else { return (up, dstSize) }
        var out = MLUtil.readFloats(arr)
        guard out.count >= n else { return (up, dstSize) }

        let w = min(max(blend, 0), 1)
        var nonFinite = 0, sumE: Float = 0, sumU: Float = 0
        for i in 0..<n {
            sumU += up[i]
            let r = out[i]
            if r.isFinite {
                let e = min(max(r * 0.5 + 0.5, 0), 1)
                sumE += e
                out[i] = up[i] * (1 - w) + e * w
            } else {
                nonFinite += 1
                sumE += up[i]
                out[i] = up[i]
            }
        }
        if nonFinite > (n / 12) || ((sumE / Float(n)) < 0.03 && (sumU / Float(n)) > 0.08) {
            return (up, dstSize)
        }
        return (out, dstSize)
    }
}
