import Foundation
import CoreML
import CoreGraphics

/// v16.0: Native iOS Core ML 478-Point 3D Face Mesh & Iris Landmarker (`face_mesh_478.mlmodelc`, ~2.5 MB FP16 ANE)
/// with seamless fallback to 2DFAN4 68-point 3D landmarker (`fan68.mlmodelc`).
/// Extracts dense 3D (x, y, z) contours for jawline+forehead oval (36 pts), left/right eyes (16 pts each),
/// 10 iris landmarks (5 left + 5 right), and outer/inner lips (20 pts each) in aligned face space.
final class DenseFaceLandmarker {
    private let model: BackgroundSafeMLModel?
    private let isMesh478: Bool
    private let inputNHWC: Bool
    private let inputName: String
    private let outputName: String
    private var inputArray: MLMultiArray?

    var isReady: Bool { model != nil }

    private static let mpFaceOval: [Int] = [
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
    ]
    private static let mpLeftEye: [Int] = [
        33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
    ]
    private static let mpRightEye: [Int] = [
        362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
    ]
    private static let mpOuterLips: [Int] = [
        61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185
    ]
    private static let mpInnerLips: [Int] = [
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191
    ]

    init() {
        if let url478 = FaceModels.faceMesh478,
           let m = try? BackgroundSafeMLModel(url: url478, foregroundUnits: .all),
           let inp = m.modelDescription.inputDescriptionsByName.first {
            let chosenOut: String = {
                for (k, desc) in m.modelDescription.outputDescriptionsByName {
                    let prod = (desc.multiArrayConstraint?.shape ?? []).reduce(1) { $0 * max(1, $1.intValue) }
                    if prod >= 1404 { return k }
                }
                return m.modelDescription.outputDescriptionsByName.keys.sorted().first ?? "Identity"
            }()
            let shape = inp.value.multiArrayConstraint?.shape.map { $0.intValue } ?? [1, 256, 256, 3]
            let nhwc = (shape.count == 4 && shape[3] == 3)
            self.model = m
            self.isMesh478 = true
            self.inputNHWC = nhwc
            self.inputName = inp.key
            self.outputName = chosenOut
            self.inputArray = try? MLUtil.makeInput(shape: nhwc ? [1, 256, 256, 3] : [1, 3, 256, 256])
        } else if let url68 = FaceModels.landmarker68,
                  let m = try? BackgroundSafeMLModel(url: url68, foregroundUnits: .all),
                  let inp = m.modelDescription.inputDescriptionsByName.first,
                  let out = m.modelDescription.outputDescriptionsByName.keys.sorted().first {
            self.model = m
            self.isMesh478 = false
            self.inputNHWC = false
            self.inputName = inp.key
            self.outputName = out
            self.inputArray = try? MLUtil.makeInput(shape: [1, 3, 256, 256])
        } else {
            self.model = nil
            self.isMesh478 = false
            self.inputNHWC = false
            self.inputName = "input"
            self.outputName = "output"
            self.inputArray = nil
        }
    }

    struct Landmarks68 {
        let points: [CGPoint]
        let zDepths: [Float]
        let isMesh478: Bool

        var jawContour: [CGPoint] {
            if isMesh478 && points.count >= 468 {
                return DenseFaceLandmarker.mpFaceOval.map { points[$0] }
            }
            return points.count >= 27 ? Array(points[0...16]) + Array(points[17...26].reversed()) : []
        }
        var leftEye: [CGPoint] {
            if isMesh478 && points.count >= 468 {
                return DenseFaceLandmarker.mpLeftEye.map { points[$0] }
            }
            return points.count >= 42 ? Array(points[36...41]) : []
        }
        var rightEye: [CGPoint] {
            if isMesh478 && points.count >= 468 {
                return DenseFaceLandmarker.mpRightEye.map { points[$0] }
            }
            return points.count >= 48 ? Array(points[42...47]) : []
        }
        // [v21.2] Spatially sorted iris clusters: guarantees `leftIris` is ALWAYS screen-left (smaller X)
        // and `rightIris` is ALWAYS screen-right (larger X), preventing MediaPipe anatomical L/R inversion
        // that pulled the right eye inward (cross-eyed)!
        var leftIris: [CGPoint] {
            guard isMesh478 && points.count >= 478 else { return [] }
            return points[468].x <= points[473].x ? Array(points[468...472]) : Array(points[473...477])
        }
        var rightIris: [CGPoint] {
            guard isMesh478 && points.count >= 478 else { return [] }
            return points[468].x <= points[473].x ? Array(points[473...477]) : Array(points[468...472])
        }
        var outerLips: [CGPoint] {
            if isMesh478 && points.count >= 468 {
                return DenseFaceLandmarker.mpOuterLips.map { points[$0] }
            }
            return points.count >= 60 ? Array(points[48...59]) : []
        }
        var innerLips: [CGPoint] {
            if isMesh478 && points.count >= 468 {
                return DenseFaceLandmarker.mpInnerLips.map { points[$0] }
            }
            return points.count >= 68 ? Array(points[60...67]) : []
        }
    }

    func detect(planarRGB: [Float], size: Int) -> Landmarks68? {
        guard let model, let inputArray else { return nil }
        let s = 256
        let plane = s * s
        var crop256 = planarRGB
        if size != s {
            ImageOps.upscaleBicubic(src: planarRGB, fromSize: size, toSize: s, out: &crop256)
        }
        guard crop256.count >= plane * 3 else { return nil }

        if inputNHWC {
            var nhwc = [Float](repeating: 0, count: plane * 3)
            for i in 0..<plane {
                nhwc[i * 3 + 0] = crop256[i]
                nhwc[i * 3 + 1] = crop256[plane + i]
                nhwc[i * 3 + 2] = crop256[plane * 2 + i]
            }
            MLUtil.fill(inputArray, with: nhwc)
        } else {
            MLUtil.fill(inputArray, with: crop256)
        }

        guard let prov = try? MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: inputArray)]),
              let res = try? model.prediction(from: prov),
              let outArr = res.featureValue(for: outputName)?.multiArrayValue else { return nil }

        let raw = MLUtil.readFloats(outArr)
        if isMesh478 {
            let numPts = min(478, raw.count / 3)
            guard numPts >= 468 else { return nil }
            var maxCoord: Float = 0
            for i in stride(from: 0, to: numPts * 3, by: 15) {
                maxCoord = max(maxCoord, abs(raw[i]), abs(raw[i + 1]))
            }
            let coordScale: Double = maxCoord <= 2.0 ? Double(size) : (Double(size) / 256.0)
            var pts = [CGPoint]()
            var zs = [Float]()
            pts.reserveCapacity(numPts)
            zs.reserveCapacity(numPts)
            for i in 0..<numPts {
                let x = Double(raw[i * 3 + 0]) * coordScale
                let y = Double(raw[i * 3 + 1]) * coordScale
                let z = raw[i * 3 + 2]
                pts.append(CGPoint(x: max(0, min(Double(size - 1), x)),
                                   y: max(0, min(Double(size - 1), y))))
                zs.append(z)
            }
            return Landmarks68(points: pts, zDepths: zs, isMesh478: true)
        }

        let dims = outArr.shape.map { $0.intValue }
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
            let sx = Double(size) / Double(hmW)
            let sy = Double(size) / Double(hmH)
            for k in 0..<68 {
                let base = k * hmPlane
                var bestIdx = 0
                var bestVal: Float = -1e9
                for j in 0..<hmPlane {
                    let v = raw[base + j]
                    if v > bestVal { bestVal = v; bestIdx = j }
                }
                let hy = bestIdx / hmW
                let hx = bestIdx % hmW
                var subX = Double(hx), subY = Double(hy)
                if hx > 0 && hx < hmW - 1 {
                    let l = raw[base + hy * hmW + (hx - 1)], r = raw[base + hy * hmW + (hx + 1)]
                    subX += (r > l ? 0.25 : (l > r ? -0.25 : 0.0))
                }
                if hy > 0 && hy < hmH - 1 {
                    let u = raw[base + (hy - 1) * hmW + hx], d = raw[base + (hy + 1) * hmW + hx]
                    subY += (d > u ? 0.25 : (u > d ? -0.25 : 0.0))
                }
                pts.append(CGPoint(x: max(0, min(Double(size - 1), (subX + 0.5) * sx)),
                                   y: max(0, min(Double(size - 1), (subY + 0.5) * sy))))
            }
        } else if raw.count >= 136 {
            for i in 0..<68 {
                let x = Double(raw[i * 2]) * scaleOut
                let y = Double(raw[i * 2 + 1]) * scaleOut
                pts.append(CGPoint(x: max(0, min(Double(size - 1), x)),
                                   y: max(0, min(Double(size - 1), y))))
            }
        }
        guard pts.count == 68 else { return nil }
        return Landmarks68(points: pts, zDepths: [Float](repeating: 0, count: 68), isMesh478: false)
    }
}
