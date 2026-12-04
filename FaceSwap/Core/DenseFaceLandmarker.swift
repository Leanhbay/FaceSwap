import Foundation
import CoreML
import CoreGraphics

/// Native iOS Core ML port of FaceFusion's `2dfan4` 68-point 3D facial landmarker (`fan68.mlmodelc`).
/// Extracts exact sub-pixel 68-point jawline (0..16), eyebrows (17..26), nose (27..35),
/// left/right eyes (36..47), outer lips (48..59), and inner mouth/lips (60..67) in aligned face space.
final class DenseFaceLandmarker {
    private let model: MLModel?
    private var cpuModel: MLModel?
    private let inputName: String
    private let outputName: String
    private var inputArray: MLMultiArray?

    var isReady: Bool { model != nil }

    init() {
        let cfg = MLModelConfiguration()
        // v12.0: 2DFAN4 hourglass CNN runs 3x faster on Apple Neural Engine (.all); lazy .cpuOnly mirror in background!
        cfg.computeUnits = .all
        if let url = FaceModels.landmarker68,
           let m = try? MLModel(contentsOf: url, configuration: cfg),
           let inp = m.modelDescription.inputDescriptionsByName.first,
           let out = m.modelDescription.outputDescriptionsByName.keys.sorted().first {
            self.model = m
            self.inputName = inp.key
            self.outputName = out
            self.inputArray = try? MLUtil.makeInput(shape: [1, 3, 256, 256])
        } else {
            self.model = nil
            self.inputName = "input"
            self.outputName = "output"
            self.inputArray = nil
        }
    }

    struct Landmarks68 {
        let points: [CGPoint]   // 68 points in `size x size` aligned face coordinates
        var jawContour: [CGPoint] { Array(points[0...16]) + Array(points[17...26].reversed()) }
        var leftEye: [CGPoint] { Array(points[36...41]) }
        var rightEye: [CGPoint] { Array(points[42...47]) }
        var outerLips: [CGPoint] { Array(points[48...59]) }
        var innerLips: [CGPoint] { Array(points[60...67]) }
    }

    /// Detects 68 facial landmarks inside an aligned planar RGB [0..1] face crop of `size x size`.
    func detect(planarRGB: [Float], size: Int) -> Landmarks68? {
        guard let model, let inputArray else { return nil }
        var crop256 = planarRGB
        if size != 256 {
            ImageOps.upscaleBicubic(src: planarRGB, fromSize: size, toSize: 256, out: &crop256)
        }
        guard crop256.count >= 256 * 256 * 3 else { return nil }
        MLUtil.fill(inputArray, with: crop256)

        let activeModel: MLModel
        if BackgroundRenderManager.shared.isInBackground {
            if cpuModel == nil, let url = FaceModels.landmarker68 {
                let c = MLModelConfiguration(); c.computeUnits = .cpuOnly
                cpuModel = try? MLModel(contentsOf: url, configuration: c)
            }
            activeModel = cpuModel ?? model
        } else {
            activeModel = model
        }
        guard let prov = try? MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: inputArray)]),
              let res = try? activeModel.prediction(from: prov),
              let outArr = res.featureValue(for: outputName)?.multiArrayValue else { return nil }

        let raw = MLUtil.readFloats(outArr)
        let dims = outArr.shape.map { $0.intValue }

        // Handle either direct [1, 68, 3] coordinate output or [1, 68, 64, 64] heatmap output
        var pts: [CGPoint] = []
        pts.reserveCapacity(68)
        let scaleOut = Double(size) / 256.0

        if dims.count == 3 && dims[1] == 68 && dims[2] >= 2 {
            let strideC = dims[2]
            for i in 0..<68 {
                let x = Double(raw[i * strideC]) * (Double(size) / 64.0)
                let y = Double(raw[i * strideC + 1]) * (Double(size) / 64.0)
                pts.append(CGPoint(x: max(0, min(Double(size - 1), x)),
                                   y: max(0, min(Double(size - 1), y))))
            }
        } else if dims.count == 4 && dims[1] == 68 {
            let hmH = dims[2], hmW = dims[3]
            let hmPlane = hmH * hmW
            guard raw.count >= 68 * hmPlane else { return nil }
            let sx = 256.0 / Double(max(hmW, 1)) * scaleOut
            let sy = 256.0 / Double(max(hmH, 1)) * scaleOut
            for k in 0..<68 {
                let off = k * hmPlane
                var bestIdx = 0
                var bestVal: Float = -1e9
                for i in 0..<hmPlane {
                    let v = raw[off + i]
                    if v > bestVal { bestVal = v; bestIdx = i }
                }
                let py = bestIdx / hmW
                let px = bestIdx % hmW
                // Sub-pixel quadratic refinement around peak
                var fx = Double(px)
                var fy = Double(py)
                if px > 0 && px + 1 < hmW {
                    let l = raw[off + py * hmW + (px - 1)]
                    let r = raw[off + py * hmW + (px + 1)]
                    let denom = (l - 2 * bestVal + r)
                    if abs(denom) > 1e-5 { fx += Double(0.5 * (l - r) / denom) }
                }
                if py > 0 && py + 1 < hmH {
                    let u = raw[off + (py - 1) * hmW + px]
                    let d = raw[off + (py + 1) * hmW + px]
                    let denom = (u - 2 * bestVal + d)
                    if abs(denom) > 1e-5 { fy += Double(0.5 * (u - d) / denom) }
                }
                pts.append(CGPoint(x: max(0, min(Double(size - 1), (fx + 0.5) * sx)),
                                   y: max(0, min(Double(size - 1), (fy + 0.5) * sy))))
            }
        } else {
            return nil
        }

        return pts.count == 68 ? Landmarks68(points: pts) : nil
    }
}
