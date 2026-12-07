import Foundation
import CoreML

/// Native iOS port of FaceFusion 3.9.2 `expression_restorer` (KwaiVGI LivePortrait 3-model pipeline).
///
/// Exact FaceFusion pipeline:
/// 1. Takes aligned original target face crop (`origRGB`, planar RGB [0..1], 256x256)
///    and swapped face crop (`swappedRGB`, planar RGB [0..1], 256x256).
/// 2. Extracts 3D feature volume from `swappedRGB` via `lp_feature.mlmodelc`.
/// 3. Extracts 21x3 expression deltas & head pose (pitch, yaw, roll, scale, translation, motion_points)
///    from both crops via `lp_motion.mlmodelc`.
/// 4. Restricts expression deltas by `upperFace` / `lowerFace` landmark indices, blends by
///    `factor * 1.2`, clamps to FaceFusion's exact `EXPRESSION_MIN..EXPRESSION_MAX` bounds,
///    and reconstructs `target_motion_points` & `temp_motion_points` using extrinsic Euler `xyz` rotation.
/// 5. Synthesizes the expression-restored 512x512 face via `lp_generator.mlmodelc` and resizes cleanly
///    to the active swap size.
///
/// If Core ML LivePortrait models are not bundled on device, gracefully falls back to a
/// high-frequency luminance micro-expression transfer (eyes/brows/mouth contrast preservation)
/// so the toggle always works cleanly without crashing.
/// [20] Manual LivePortrait Face Editor controls (Smile, Eye Open, Lip Open, Head Yaw/Pitch offsets).
struct FaceEditorParams: Equatable {
    var enabled: Bool = false
    var smile: Float = 0.0        // -0.5 .. +1.0
    var eyeOpen: Float = 0.0      // -0.5 .. +0.5
    var lipOpen: Float = 0.0      // -0.3 .. +0.8
    var headYawDeg: Float = 0.0   // -15 .. +15
    var headPitchDeg: Float = 0.0 // -12 .. +12

    var isActive: Bool {
        enabled && (abs(smile) > 0.02 || abs(eyeOpen) > 0.02 || abs(lipOpen) > 0.02 || abs(headYawDeg) > 0.5 || abs(headPitchDeg) > 0.5)
    }
}

final class ExpressionRestorer {
    private let featureModel: BackgroundSafeMLModel?
    private let motionModel: BackgroundSafeMLModel?
    private let generatorModel: BackgroundSafeMLModel?
    private let stitcherModel: BackgroundSafeMLModel?
    private let eyeRetargetModel: BackgroundSafeMLModel?
    private let lipRetargetModel: BackgroundSafeMLModel?

    private let featureInName: String
    private let featureOutName: String
    private let motionInName: String
    private let motionOutNames: [String]
    private let genFeatureName: String
    private let genSourceName: String
    private let genTargetName: String
    private let genOutName: String

    private var featureInArray: MLMultiArray?
    private var motionInArray: MLMultiArray?

    var isNeuralReady: Bool {
        featureModel != nil && motionModel != nil && generatorModel != nil
    }

    // Exact FaceFusion 3.9.2 `live_portrait.py` EXPRESSION_MIN (21 x 3)
    private static let expressionMin: [[Float]] = [
        [-2.88067125e-02, -8.12731311e-02, -1.70541159e-03],
        [-4.88598682e-02, -3.32196616e-02, -1.67431499e-04],
        [-6.75425082e-02, -4.28681746e-02, -1.98950816e-04],
        [-7.23103955e-02, -3.28503326e-02, -7.31324719e-04],
        [-3.87073644e-02, -6.01546466e-02, -5.50269964e-04],
        [-6.38048723e-02, -2.23840728e-01, -7.13261834e-04],
        [-3.02710701e-02, -3.93195450e-02, -8.24086510e-06],
        [-2.95799859e-02, -5.39318882e-02, -1.74219604e-04],
        [-2.92359516e-02, -1.53050944e-02, -6.30460854e-05],
        [-5.56493877e-03, -2.34344602e-02, -1.26858242e-04],
        [-4.37593013e-02, -2.77768299e-02, -2.70503685e-02],
        [-1.76926646e-02, -1.91676542e-02, -1.15090821e-04],
        [-8.34268332e-03, -3.99775570e-03, -3.27481248e-05],
        [-3.40162888e-02, -2.81868968e-02, -1.96679524e-04],
        [-2.91855410e-02, -3.97511162e-02, -2.81230678e-05],
        [-1.50395725e-02, -2.49494594e-02, -9.42573533e-05],
        [-1.67938769e-02, -2.00953931e-02, -4.00750607e-04],
        [-1.86435618e-02, -2.48535164e-02, -2.74416432e-02],
        [-4.61211195e-03, -1.21660791e-02, -2.93173041e-04],
        [-4.10017073e-02, -7.43824020e-02, -4.42762971e-02],
        [-1.90370996e-02, -3.74363363e-02, -1.34740388e-02]
    ]

    // Exact FaceFusion 3.9.2 `live_portrait.py` EXPRESSION_MAX (21 x 3)
    private static let expressionMax: [[Float]] = [
        [4.46682945e-02, 7.08772913e-02, 4.08344204e-04],
        [2.14308221e-02, 6.15894832e-02, 4.85319615e-05],
        [3.02363783e-02, 4.45043296e-02, 1.28298725e-05],
        [3.05869691e-02, 3.79812494e-02, 6.57040102e-04],
        [4.45670523e-02, 3.97259220e-02, 7.10966764e-04],
        [9.43699256e-02, 9.85926315e-02, 2.02551950e-04],
        [1.61131397e-02, 2.92906128e-02, 3.44733417e-06],
        [5.23825921e-02, 1.07065082e-01, 6.61510974e-04],
        [2.85718683e-03, 8.32320191e-03, 2.39314613e-04],
        [2.57947259e-02, 1.60935968e-02, 2.41853559e-05],
        [4.90833223e-02, 3.43903080e-02, 3.22353356e-02],
        [1.44766076e-02, 3.39248963e-02, 1.42291479e-04],
        [8.75749043e-04, 6.82212645e-03, 2.76097053e-05],
        [1.86958015e-02, 3.84016186e-02, 7.33085908e-05],
        [2.01714113e-02, 4.90544215e-02, 2.34028921e-05],
        [2.46518422e-02, 3.29151377e-02, 3.48571630e-05],
        [2.22457591e-02, 1.21796541e-02, 1.56396593e-04],
        [1.72109623e-02, 3.01626958e-02, 1.36556877e-02],
        [1.83460284e-02, 1.61141958e-02, 2.87440169e-04],
        [3.57594155e-02, 1.80554688e-01, 2.75554154e-02],
        [2.17450950e-02, 8.66811201e-02, 3.34241726e-02]
    ]

    private static let upperFaceIndices: Set<Int> = [1, 2, 6, 10, 11, 12, 13, 15, 16]
    private static let lowerFaceIndices: Set<Int> = [3, 7, 14, 17, 18, 19, 20]
    private static let lockedAnchorIndices: Set<Int> = [0, 4, 5, 8, 9]

    init() {
        // v14.0/v14.2 Anti-OOM Guard: NEVER load partial lp_* unless lp_generator is bundled, using single-copy BackgroundSafeMLModel!
        let canRunLP = FaceModels.hasExpressionRestorer
        let fMod = canRunLP ? FaceModels.lpFeature.flatMap { try? BackgroundSafeMLModel(url: $0, foregroundUnits: .cpuAndGPU) } : nil
        let mMod = canRunLP ? FaceModels.lpMotion.flatMap { try? BackgroundSafeMLModel(url: $0, foregroundUnits: .cpuAndGPU) } : nil
        let gMod = canRunLP ? FaceModels.lpGenerator.flatMap { try? BackgroundSafeMLModel(url: $0, foregroundUnits: .cpuAndGPU) } : nil
        self.stitcherModel = canRunLP ? FaceModels.lpStitcher.flatMap { try? BackgroundSafeMLModel(url: $0, foregroundUnits: .cpuAndGPU) } : nil
        self.eyeRetargetModel = canRunLP ? FaceModels.lpEyeRetargeter.flatMap { try? BackgroundSafeMLModel(url: $0, foregroundUnits: .cpuAndGPU) } : nil
        self.lipRetargetModel = canRunLP ? FaceModels.lpLipRetargeter.flatMap { try? BackgroundSafeMLModel(url: $0, foregroundUnits: .cpuAndGPU) } : nil

        if let fMod, let mMod, let gMod,
           let fIn = fMod.modelDescription.inputDescriptionsByName.first?.key,
           let fOut = fMod.modelDescription.outputDescriptionsByName.first?.key,
           let mIn = mMod.modelDescription.inputDescriptionsByName.first?.key,
           let gOut = gMod.modelDescription.outputDescriptionsByName.first?.key {
            self.featureModel = fMod
            self.motionModel = mMod
            self.generatorModel = gMod
            self.featureInName = fIn
            self.featureOutName = fOut
            self.motionInName = mIn
            self.motionOutNames = mMod.modelDescription.outputDescriptionsByName.keys.sorted()

            // Identify generator inputs by name or tensor rank (5D = feature_volume, 3D = source/target)
            var gf = "feature_volume"
            var gs = "source"
            var gt = "target"
            var motionInputs: [String] = []
            for (name, desc) in gMod.modelDescription.inputDescriptionsByName {
                let rank = desc.multiArrayConstraint?.shape.count ?? 0
                let low = name.lowercased()
                if rank == 5 || low.contains("feature") {
                    gf = name
                } else if low.contains("source") {
                    gs = name
                } else if low.contains("target") {
                    gt = name
                } else if rank == 3 {
                    motionInputs.append(name)
                }
            }
            if motionInputs.count >= 2 && gMod.modelDescription.inputDescriptionsByName[gs] == nil {
                motionInputs.sort()
                gs = motionInputs[0]
                gt = motionInputs[1]
            }
            self.genFeatureName = gf
            self.genSourceName = gs
            self.genTargetName = gt
            self.genOutName = gOut
            self.featureInArray = try? MLUtil.makeInput(shape: [1, 3, 256, 256])
            self.motionInArray = try? MLUtil.makeInput(shape: [1, 3, 256, 256])
        } else {
            self.featureModel = nil
            self.motionModel = nil
            self.generatorModel = nil
            self.featureInName = "input"
            self.featureOutName = "output"
            self.motionInName = "input"
            self.motionOutNames = []
            self.genFeatureName = "feature_volume"
            self.genSourceName = "source"
            self.genTargetName = "target"
            self.genOutName = "output"
            self.featureInArray = nil
            self.motionInArray = nil
        }
    }

    /// Restores original facial expression from `origPlanarRGB` onto `swappedPlanarRGB` (both planar RGB [0..1] at `size`x`size`).
    func restore(origPlanarRGB: [Float],
                 swappedPlanarRGB: [Float],
                 size: Int,
                 factor: Float,
                 upperFace: Bool = true,
                 lowerFace: Bool = true,
                 editor: FaceEditorParams = FaceEditorParams()) -> [Float] {
        let clampedFactor = max(0, min(1, factor))
        guard (clampedFactor > 0.01 && (upperFace || lowerFace)) || editor.isActive else { return swappedPlanarRGB }

        if isNeuralReady,
           let neural = runLivePortrait(origPlanarRGB: origPlanarRGB,
                                        swappedPlanarRGB: swappedPlanarRGB,
                                        size: size,
                                        factor: clampedFactor,
                                        upperFace: upperFace,
                                        lowerFace: lowerFace,
                                        editor: editor) {
            return neural
        }

        // Graceful fallback: localized high-frequency micro-expression detail transfer
        return fallbackExpressionTransfer(orig: origPlanarRGB,
                                          swapped: swappedPlanarRGB,
                                          size: size,
                                          factor: clampedFactor * 0.45,
                                          upperFace: upperFace,
                                          lowerFace: lowerFace)
    }

    // MARK: - LivePortrait Neural Pipeline

    private struct MotionBundle {
        let pitch: Float
        let yaw: Float
        let roll: Float
        let scale: Float
        let translation: (Float, Float, Float)
        let expression: [Float]     // 63 floats (21 x 3)
        let motionPoints: [Float]   // 63 floats (21 x 3)
    }

    private func runLivePortrait(origPlanarRGB: [Float],
                                 swappedPlanarRGB: [Float],
                                 size: Int,
                                 factor: Float,
                                 upperFace: Bool,
                                 lowerFace: Bool,
                                 editor: FaceEditorParams) -> [Float]? {
        guard let fMod = featureModel,
              let mMod = motionModel,
              let gMod = generatorModel,
              let fArr = featureInArray,
              let mArr = motionInArray else { return nil }

        let orig256 = (size == 256) ? origPlanarRGB : Self.resizePlanar(origPlanarRGB, from: size, to: 256)
        let swap256 = (size == 256) ? swappedPlanarRGB : Self.resizePlanar(swappedPlanarRGB, from: size, to: 256)

        // 1. Extract 3D feature volume from swapped face
        MLUtil.fill(fArr, with: swap256)
        guard let fProv = try? MLDictionaryFeatureProvider(dictionary: [featureInName: MLFeatureValue(multiArray: fArr)]),
              let fRes = try? fMod.prediction(from: fProv),
              let featureVol = fRes.featureValue(for: featureOutName)?.multiArrayValue else {
            return nil
        }

        // 2. Extract motion & expression from original target face and swapped face
        guard let targetMotion = extractMotion(mMod, arr: mArr, planar256: orig256),
              let tempMotion = extractMotion(mMod, arr: mArr, planar256: swap256) else {
            return nil
        }

        // 3. Exact FaceFusion expression blending & area restriction
        // factor in [0..1] -> [0..1.2] matching numpy.interp(factor, [0, 100], [0, 1.2])
        let scaledFactor = factor * 1.2
        var blendedExpr = [Float](repeating: 0, count: 63)
        for pt in 0..<21 {
            let keepTemp: Bool
            if Self.lockedAnchorIndices.contains(pt) {
                keepTemp = true
            } else if !upperFace && Self.upperFaceIndices.contains(pt) {
                keepTemp = true
            } else if !lowerFace && Self.lowerFaceIndices.contains(pt) {
                keepTemp = true
            } else {
                keepTemp = false
            }

            for axis in 0..<3 {
                let idx = pt * 3 + axis
                let tVal = tempMotion.expression[idx]
                let rawVal = keepTemp ? tVal : (targetMotion.expression[idx] * scaledFactor + tVal * (1.0 - scaledFactor))
                let lo = Self.expressionMin[pt][axis]
                let hi = Self.expressionMax[pt][axis]
                blendedExpr[idx] = max(lo, min(hi, rawVal))
            }
        }

        // 4. Compute 3D motion points: scale * (motion_points @ R^T + expr) + translation
        // [20] Apply manual LivePortrait Face Editor deltas (smile, eyeOpen, lipOpen, headYaw, headPitch)
        if editor.isActive {
            // Smile lifts mouth corners (pts 19, 20 y-axis); lipOpen widens jaw (pt 19/14); eyeOpen lifts upper eyelids (pts 11, 15)
            blendedExpr[19 * 3 + 1] = max(Self.expressionMin[19][1], min(Self.expressionMax[19][1], blendedExpr[19 * 3 + 1] - editor.smile * 0.030 + editor.lipOpen * 0.045))
            blendedExpr[20 * 3 + 1] = max(Self.expressionMin[20][1], min(Self.expressionMax[20][1], blendedExpr[20 * 3 + 1] - editor.smile * 0.025))
            blendedExpr[11 * 3 + 1] = max(Self.expressionMin[11][1], min(Self.expressionMax[11][1], blendedExpr[11 * 3 + 1] - editor.eyeOpen * 0.018))
            blendedExpr[15 * 3 + 1] = max(Self.expressionMin[15][1], min(Self.expressionMax[15][1], blendedExpr[15 * 3 + 1] - editor.eyeOpen * 0.018))
        }
        let rot = Self.createRotation(
            pitchDeg: tempMotion.pitch + (editor.isActive ? editor.headPitchDeg : 0),
            yawDeg: tempMotion.yaw + (editor.isActive ? editor.headYawDeg : 0),
            rollDeg: tempMotion.roll
        )
        var targetPoints = [Float](repeating: 0, count: 63)
        var tempPoints = [Float](repeating: 0, count: 63)
        let s = tempMotion.scale
        let tx = tempMotion.translation.0
        let ty = tempMotion.translation.1
        let tz = tempMotion.translation.2

        for pt in 0..<21 {
            let i = pt * 3
            let px = tempMotion.motionPoints[i]
            let py = tempMotion.motionPoints[i + 1]
            let pz = tempMotion.motionPoints[i + 2]

            // row-vector * R^T == R * col-vector
            let rx = rot[0] * px + rot[1] * py + rot[2] * pz
            let ry = rot[3] * px + rot[4] * py + rot[5] * pz
            let rz = rot[6] * px + rot[7] * py + rot[8] * pz

            targetPoints[i + 0] = s * (rx + blendedExpr[i + 0]) + tx
            targetPoints[i + 1] = s * (ry + blendedExpr[i + 1]) + ty
            targetPoints[i + 2] = s * (rz + blendedExpr[i + 2]) + tz

            tempPoints[i + 0] = s * (rx + tempMotion.expression[i + 0]) + tx
            tempPoints[i + 1] = s * (ry + tempMotion.expression[i + 1]) + ty
            tempPoints[i + 2] = s * (rz + tempMotion.expression[i + 2]) + tz
        }

        guard let srcArr = try? MLUtil.makeInput(shape: [1, 21, 3]),
              let dstArr = try? MLUtil.makeInput(shape: [1, 21, 3]) else { return nil }
        MLUtil.fill(srcArr, with: targetPoints)
        MLUtil.fill(dstArr, with: tempPoints)

        // 4a. [v20.8] Apply LivePortrait Eye & Lip Retargeting MLPs when bundled (fixes incomplete wink closure & lip sync)
        func applyRetargetMLP(_ mod: BackgroundSafeMLModel?, extraScalars: [Float], weight: Float) {
            guard let mod,
                  let inDesc = mod.modelDescription.inputDescriptionsByName.first,
                  let outKey = mod.modelDescription.outputDescriptionsByName.first?.key else { return }
            let shape = inDesc.value.multiArrayConstraint?.shape.map { $0.intValue } ?? [1, 63 + extraScalars.count]
            let total = shape.reduce(1) { $0 * max(1, $1) }
            guard total >= 63, total <= 128,
                  let arr = try? MLUtil.makeInput(shape: shape.map { NSNumber(value: max(1, $0)) }) else { return }
            var vec = [Float](repeating: 0, count: total)
            for i in 0..<min(63, total) { vec[i] = tempPoints[i] }
            for (k, val) in extraScalars.enumerated() where (63 + k) < total { vec[63 + k] = val }
            MLUtil.fill(arr, with: vec)
            guard let prov = try? MLDictionaryFeatureProvider(dictionary: [inDesc.key: MLFeatureValue(multiArray: arr)]),
                  let res = try? mod.prediction(from: prov),
                  let dArr = res.featureValue(for: outKey)?.multiArrayValue else { return }
            let dVals = MLUtil.readFloats(dArr)
            guard dVals.count >= 63 else { return }
            for i in 0..<63 {
                let d = min(max(dVals[i], -0.045), 0.045) * weight
                targetPoints[i] += d
            }
            MLUtil.fill(srcArr, with: targetPoints)
        }
        // [v22.0] Skip uncalibrated lp_eye_retarget / lp_lip_retarget MLP scalar deltas:
        // core LivePortrait (lp_motion + lp_generator + lp_stitcher) already transfers blink & lip motion cleanly
        // without smearing nostril base / lip corners or twitching the iris sideways during one-eye winks!
        _ = (eyeRetargetModel, lipRetargetModel)

        // 4b. Apply LivePortrait Stitching MLP when bundled (aligns transformed jaw/head seamlessly)
        if let stMod = stitcherModel,
           let stIn = stMod.modelDescription.inputDescriptionsByName.first?.key,
           let stOut = stMod.modelDescription.outputDescriptionsByName.first?.key,
           let stArr = try? MLUtil.makeInput(shape: [1, 126]) {
            var cat126 = [Float](repeating: 0, count: 126)
            for i in 0..<63 {
                cat126[i] = tempPoints[i]
                cat126[63 + i] = targetPoints[i]
            }
            MLUtil.fill(stArr, with: cat126)
            if let stProv = try? MLDictionaryFeatureProvider(dictionary: [stIn: MLFeatureValue(multiArray: stArr)]),
               let stRes = try? stMod.prediction(from: stProv),
               let deltaArr = stRes.featureValue(for: stOut)?.multiArrayValue {
                let dVals = MLUtil.readFloats(deltaArr)
                if dVals.count >= 65 {
                    let dx = dVals[63], dy = dVals[64]
                    for pt in 0..<21 {
                        let i = pt * 3
                        targetPoints[i + 0] += dVals[i + 0] + dx
                        targetPoints[i + 1] += dVals[i + 1] + dy
                        targetPoints[i + 2] += dVals[i + 2]
                    }
                    MLUtil.fill(srcArr, with: targetPoints)
                }
            }
        }

        // 5. Generate restored 512x512 face crop
        guard let gProv = try? MLDictionaryFeatureProvider(dictionary: [
            genFeatureName: MLFeatureValue(multiArray: featureVol),
            genSourceName: MLFeatureValue(multiArray: srcArr),
            genTargetName: MLFeatureValue(multiArray: dstArr)
        ]),
              let gRes = try? gMod.prediction(from: gProv),
              let outArr = gRes.featureValue(for: genOutName)?.multiArrayValue else {
            return nil
        }

        let raw = MLUtil.readFloats(outArr)
        let dims = outArr.shape.map { $0.intValue }
        let outSide: Int
        let isCHW: Bool
        if dims.count == 4 {
            if dims[1] == 3 {
                outSide = dims[2]
                isCHW = true
            } else {
                outSide = dims[1]
                isCHW = false
            }
        } else {
            outSide = 512
            isCHW = true
        }

        let plane = outSide * outSide
        guard raw.count >= plane * 3 else { return nil }

        var planar = [Float](repeating: 0, count: plane * 3)
        if isCHW {
            for i in 0..<(plane * 3) {
                let v = raw[i]
                planar[i] = v.isFinite ? max(0, min(1, v)) : 0
            }
        } else {
            for i in 0..<plane {
                for c in 0..<3 {
                    let v = raw[i * 3 + c]
                    planar[c * plane + i] = v.isFinite ? max(0, min(1, v)) : 0
                }
            }
        }

        return (outSide == size) ? planar : Self.resizePlanar(planar, from: outSide, to: size)
    }

    private func extractMotion(_ model: BackgroundSafeMLModel, arr: MLMultiArray, planar256: [Float]) -> MotionBundle? {
        MLUtil.fill(arr, with: planar256)
        guard let prov = try? MLDictionaryFeatureProvider(dictionary: [motionInName: MLFeatureValue(multiArray: arr)]),
              let res = try? model.prediction(from: prov) else {
            return nil
        }

        // Map outputs by name or canonical ONNX order:
        // pitch(1), yaw(1), roll(1), scale(1), translation(3), expression(63), motion_points(63)
        var scalars: [(String, Float)] = []
        var trans: [Float]?
        var expr: [Float]?
        var kp: [Float]?

        for name in motionOutNames {
            guard let ma = res.featureValue(for: name)?.multiArrayValue else { continue }
            let vals = MLUtil.readFloats(ma)
            let low = name.lowercased()
            if vals.count == 1 {
                scalars.append((low, vals[0]))
            } else if vals.count == 3 {
                trans = vals
            } else if vals.count == 63 {
                if low.contains("exp") {
                    expr = vals
                } else if low.contains("kp") || low.contains("motion") || low.contains("point") {
                    kp = vals
                } else if expr == nil {
                    expr = vals
                } else {
                    kp = vals
                }
            }
        }

        guard scalars.count >= 4, let t = trans, let e = expr, let k = kp else { return nil }

        func pickScalar(_ key: String, fallbackIdx: Int) -> Float {
            if let found = scalars.first(where: { $0.0.contains(key) }) { return found.1 }
            return scalars[min(fallbackIdx, scalars.count - 1)].1
        }

        return MotionBundle(
            pitch: pickScalar("pitch", fallbackIdx: 0),
            yaw: pickScalar("yaw", fallbackIdx: 1),
            roll: pickScalar("roll", fallbackIdx: 2),
            scale: pickScalar("scale", fallbackIdx: 3),
            translation: (t[0], t[1], t[2]),
            expression: e,
            motionPoints: k
        )
    }

    /// Exact extrinsic Euler 'xyz' rotation matrix: Rz(roll) * Ry(yaw) * Rx(pitch), matching scipy.spatial.transform.Rotation.
    private static func createRotation(pitchDeg: Float, yawDeg: Float, rollDeg: Float) -> [Float] {
        let deg2rad = Float.pi / 180.0
        let px = pitchDeg * deg2rad
        let py = yawDeg * deg2rad
        let pz = rollDeg * deg2rad

        let cx = cos(px), sx = sin(px)
        let cy = cos(py), sy = sin(py)
        let cz = cos(pz), sz = sin(pz)

        // R = Rz * Ry * Rx (row-major 3x3)
        return [
            cz * cy,  cz * sy * sx - sz * cx,  cz * sy * cx + sz * sx,
            sz * cy,  sz * sy * sx + cz * cx,  sz * sy * cx - cz * sx,
            -sy,      cy * sx,                 cy * cx
        ]
    }

    // MARK: - Lightweight Fallback (High-Frequency Micro-Expression Luminance Transfer)

    private func fallbackExpressionTransfer(orig: [Float],
                                            swapped: [Float],
                                            size: Int,
                                            factor: Float,
                                            upperFace: Bool,
                                            lowerFace: Bool) -> [Float] {
        let plane = size * size
        guard orig.count >= plane * 3, swapped.count >= plane * 3 else { return swapped }

        var origLuma = [Float](repeating: 0, count: plane)
        var swapLuma = [Float](repeating: 0, count: plane)
        for i in 0..<plane {
            origLuma[i] = 0.299 * orig[i] + 0.587 * orig[plane + i] + 0.114 * orig[2 * plane + i]
            swapLuma[i] = 0.299 * swapped[i] + 0.587 * swapped[plane + i] + 0.114 * swapped[2 * plane + i]
        }

        // v10.8 Dual-Scale Continuous Omnidirectional FACS Expression Field:
        // Fine scale (radFine) captures crisp micro-creases (eyelids, crow's-feet, philtrum, lip lines);
        // Mid scale (radMid) captures compound expression topology (puffed cheeks AU34, dimples AU14,
        // asymmetric smirks AU12, jaw clench AU31, forehead waves AU1/2) continuously across the ENTIRE face!
        let radFine = max(2, size / 85)
        let radMid  = max(4, size / 42)
        let origFineBg = FaceFusionMasker.boxBlurMask(origLuma, size: size, radius: radFine)
        let swapFineBg = FaceFusionMasker.boxBlurMask(swapLuma, size: size, radius: radFine)
        let origMidBg  = FaceFusionMasker.boxBlurMask(origLuma, size: size, radius: radMid)
        let swapMidBg  = FaceFusionMasker.boxBlurMask(swapLuma, size: size, radius: radMid)

        var out = swapped
        let invS = 1.0 / Float(size)
        for y in 2..<(size - 2) {
            let yn = Float(y) * invS
            let row = y * size
            for x in 2..<(size - 2) {
                let xn = Float(x) * invS
                if xn < 0.13 || xn > 0.87 || yn < 0.12 || yn > 0.92 { continue }

                // [v22.2] Strict Anti-Double-Eyebrow, Anti-Double-Lip & Anti-Double-Nostril Exclusion:
                // Never emboss original video's eyebrows, nostrils, or lip contour over swapped face!
                let inBrowL = hypot((xn - 0.33) / 0.135, (yn - 0.30) / 0.055) < 1.0
                let inBrowR = hypot((xn - 0.67) / 0.135, (yn - 0.30) / 0.055) < 1.0
                let inLipBox = (yn >= 0.65 && yn <= 0.85 && xn >= 0.28 && xn <= 0.72)
                let inNostrilBox = (yn >= 0.54 && yn <= 0.66 && xn >= 0.38 && xn <= 0.62)
                if inBrowL || inBrowR || inLipBox || inNostrilBox { continue }

                // Continuous full-face anatomical envelope (zero dead zones for compound/asymmetric expressions!)
                let dFace = hypot((xn - 0.50) / 0.37, (yn - 0.52) / 0.40)
                if dFace >= 1.0 { continue }
                let faceEnv = pow(1.0 - dFace * dFace, 1.15)
                var baseW: Float = 0.0
                if upperFace && yn <= 0.56 { baseW = max(baseW, faceEnv * 0.42) }
                if lowerFace && yn >= 0.46 { baseW = max(baseW, faceEnv * 0.48) }

                // High-priority FACS anatomical focal boosters
                var zoneW = baseW
                if upperFace {
                    let dFore = hypot((xn - 0.50) / 0.27, (yn - 0.185) / 0.060)
                    let dGlab = hypot((xn - 0.50) / 0.068, (yn - 0.31) / 0.052)
                    let dEyeL = hypot((xn - 0.335) / 0.145, (yn - 0.41) / 0.062)
                    let dEyeR = hypot((xn - 0.665) / 0.145, (yn - 0.41) / 0.062)
                    let dNose = hypot((xn - 0.50) / 0.115, (yn - 0.53) / 0.078)
                    let minU = min(min(dFore, dNose), min(dGlab, min(dEyeL, dEyeR)))
                    if minU < 1.0 {
                        let t = 1.0 - minU * minU
                        let cap: Float = (dFore < 1.0 && dFore == minU) ? 0.76 : 0.94
                        zoneW = max(zoneW, t * t * cap)
                    }
                }
                if lowerFace {
                    let dPhil  = hypot((xn - 0.50) / 0.10, (yn - 0.645) / 0.065)
                    let dNasoL = hypot((xn - 0.32) / 0.13, (yn - 0.625) / 0.125)
                    let dNasoR = hypot((xn - 0.68) / 0.13, (yn - 0.625) / 0.125)
                    let dLip   = hypot((xn - 0.50) / 0.255, (yn - 0.765) / 0.130)
                    let minL = min(min(dPhil, dLip), min(dNasoL, dNasoR))
                    if minL < 1.0 {
                        let t = 1.0 - minL * minL
                        zoneW = max(zoneW, t * t * 1.0)
                    }
                }

                let w = factor * zoneW
                if w <= 0.004 { continue }

                let idx = row + x
                let fineDelta = (origLuma[idx] - origFineBg[idx]) - (swapLuma[idx] - swapFineBg[idx])
                let midDelta  = (origFineBg[idx] - origMidBg[idx]) - (swapFineBg[idx] - swapMidBg[idx])
                // Fuse 68% fine micro-creases + 32% medium muscle topology (cheeks/jaw/dimples)
                let delta = min(max((fineDelta * 0.68 + midDelta * 0.32) * w, -0.17), 0.17)

                out[idx]             = max(0, min(1, out[idx]             + delta))
                out[plane + idx]     = max(0, min(1, out[plane + idx]     + delta))
                out[2 * plane + idx] = max(0, min(1, out[2 * plane + idx] + delta))
            }
        }
        return out
    }

    private static func resizePlanar(_ src: [Float], from s: Int, to d: Int) -> [Float] {
        let sPlane = s * s
        let dPlane = d * d
        var out = [Float](repeating: 0, count: dPlane * 3)
        let scale = Float(s) / Float(d)
        for y in 0..<d {
            let fy = max(0, min(Float(s - 1), (Float(y) + 0.5) * scale - 0.5))
            let y0 = Int(fy), y1 = min(s - 1, y0 + 1), wy = fy - Float(y0)
            for x in 0..<d {
                let fx = max(0, min(Float(s - 1), (Float(x) + 0.5) * scale - 0.5))
                let x0 = Int(fx), x1 = min(s - 1, x0 + 1), wx = fx - Float(x0)
                let i00 = y0 * s + x0, i10 = y0 * s + x1, i01 = y1 * s + x0, i11 = y1 * s + x1
                let dst = y * d + x
                for c in 0..<3 {
                    let off = c * sPlane
                    let top = src[off + i00] * (1 - wx) + src[off + i10] * wx
                    let bot = src[off + i01] * (1 - wx) + src[off + i11] * wx
                    out[c * dPlane + dst] = top * (1 - wy) + bot * wy
                }
            }
        }
        return out
    }
}
