import Foundation
import CoreML
import CoreGraphics

/// [v25.0] LivePortrait 2.3x Wide-Crop Source-Mouth Retargeting Engine (Offline Core ML FP16 for iOS A15+).
/// - Solves HyperSwap's limitation in `useVideoMouth == false` mode:
///   Synthesizes 100% PURE source-photo lips driven ONLY by the video's mouth expression keypoints
///   (ZERO original video lip pixels, ZERO black video-lip line bleed!).
/// - Uses LivePortrait's native 2.3x wide head crop (eliminating pinched/blurry edges from 1.0x ArcFace crops),
///   loads `lp_appearance` ONCE across all targets then immediately unloads it to stay RAM-safe on 4GB iPhone 13 mini,
///   and composites ONLY the lip + tight ~5px perioral zone onto HyperSwap's face right before 1080p teeth cutout.
final class LivePortraitMouthEngine {

    private struct MotionInfo {
        let kp: [Float]      // 63 (21x3 canonical keypoints)
        let exp: [Float]     // 63 (21x3 expression deltas)
        let pitchDeg: Float
        let yawDeg: Float
        let rollDeg: Float
        let scale: Float
        let tx: Float
        let ty: Float
        let tz: Float
        let hasPose: Bool
    }

    private struct TargetSourceState {
        let feature3D: MLMultiArray
        let info: MotionInfo
        let transformedKP: [Float] // 63 (source 3D transformed keypoints)
    }

    private var motionModel: MLModel?
    private var stitchingModel: MLModel?
    private var warpingSpadeModel: MLModel?
    private var sourceStates: [Int: TargetSourceState] = [:]

    // LivePortrait 21-keypoint mouth & lower-jaw indices (leaves eyes/brows untouched)
    private static let mouthPrimaryIndices: [Int] = [6, 12, 14, 17, 19, 20]
    private static let mouthCheekSupportIndices: [Int] = [11, 13, 15, 16]

    var isAvailable: Bool {
        motionModel != nil && warpingSpadeModel != nil
    }

    func isReady(for targetIndex: Int) -> Bool {
        isAvailable && sourceStates[targetIndex] != nil
    }

    init() {
        loadRuntimeModels()
    }

    // MARK: - Model Discovery (Bundle or Documents/Models/LivePortrait)

    private static func findModelURL(baseName: String) -> URL? {
        let fm = FileManager.default
        if let u = Bundle.main.url(forResource: baseName, withExtension: "mlmodelc") { return u }
        if let u = Bundle.main.url(forResource: baseName, withExtension: "mlpackage") { return u }
        if let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first {
            let lpDir = docs.appendingPathComponent("Models/LivePortrait", isDirectory: true)
            for ext in ["mlmodelc", "mlpackage"] {
                let candidate = lpDir.appendingPathComponent("\(baseName).\(ext)")
                if fm.fileExists(atPath: candidate.path) { return candidate }
            }
        }
        return nil
    }

    private static func loadMLModel(baseName: String, computeUnits: MLComputeUnits) -> MLModel? {
        guard let url = findModelURL(baseName: baseName) else { return nil }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = computeUnits
        if url.pathExtension == "mlpackage" {
            guard let compiled = try? MLModel.compileModel(at: url) else { return nil }
            return try? MLModel(contentsOf: compiled, configuration: cfg)
        }
        return try? MLModel(contentsOf: url, configuration: cfg)
    }

    private func loadRuntimeModels() {
        motionModel = Self.loadMLModel(baseName: "lp_motion", computeUnits: .all)
        stitchingModel = Self.loadMLModel(baseName: "lp_stitching", computeUnits: .cpuAndNeuralEngine)
        // 5D trilinear gather in warping_spade runs cleanest & fastest on Metal GPU
        warpingSpadeModel = Self.loadMLModel(baseName: "lp_warping_spade", computeUnits: .cpuAndGPU)
    }

    func releaseAll() {
        motionModel = nil
        stitchingModel = nil
        warpingSpadeModel = nil
        sourceStates.removeAll(keepingCapacity: false)
    }

    // MARK: - Step 1: One-Time Source Photo Prep (loads lp_appearance ONCE then frees it immediately!)

    /// Extracts 3D appearance feature volumes & canonical keypoints for all targets with valid 2.3x wide source crops.
    /// `lp_appearance` is deallocated immediately when this function returns to protect 4GB iPhone 13 mini RAM.
    @discardableResult
    func prepareSources(targetWideCrops: [Int: [Float]]) -> Int {
        guard isAvailable, !targetWideCrops.isEmpty,
              let motModel = motionModel,
              let appModel = Self.loadMLModel(baseName: "lp_appearance", computeUnits: .all) else {
            return 0
        }
        let appInName = appModel.modelDescription.inputDescriptionsByName.keys.first ?? "img"
        var preparedCount = 0

        for (targetIdx, wide256) in targetWideCrops {
            guard wide256.count == 256 * 256 * 3,
                  let inArr = Self.makeImageArray(planarRGB256: wide256),
                  let appProvider = try? MLDictionaryFeatureProvider(dictionary: [appInName: inArr]),
                  let appOut = try? appModel.prediction(from: appProvider),
                  let featName = appOut.featureNames.first,
                  let featArr = appOut.featureValue(for: featName)?.multiArrayValue,
                  let info = runMotion(model: motModel, imgArr: inArr) else {
                continue
            }
            let kpS = Self.transformKeypoints(kp: info.kp, exp: info.exp, info: info)
            sourceStates[targetIdx] = TargetSourceState(feature3D: featArr, info: info, transformedKP: kpS)
            preparedCount += 1
        }
        // `appModel` goes out of scope here -> immediately freed from RAM!
        return preparedCount
    }

    // MARK: - Step 2: Per-Frame 2.3x Wide-Crop Mouth Retargeting & Seamless Composite

    /// Retargets ONLY the pure source-photo lips to match the driving video frame's exact mouth expression,
    /// then blends ONLY the lip + tight ~5px perioral zone onto `face` (HyperSwap output).
    /// Returns `true` if LivePortrait composited pure source lips, or `false` to let caller fall back cleanly.
    @discardableResult
    func retargetMouthToFace(targetIndex: Int,
                             framePtr: UnsafePointer<UInt8>,
                             frameW: Int,
                             frameH: Int,
                             frameBPR: Int,
                             faceBox: CGRect,
                             toFace: Similarity,
                             face: inout [Float],
                             outSize: Int,
                             outerLipPolygon: [CGPoint],
                             innerLipPolygon: [CGPoint]) -> Bool {
        guard isAvailable,
              let state = sourceStates[targetIndex],
              let motModel = motionModel,
              let warpModel = warpingSpadeModel,
              outerLipPolygon.count >= 8 else { return false }

        // 1. Extract 2.3x wide head crop directly from the 1080p video frame (LivePortrait's native training domain!)
        let (wideCrop256, frameToWide) = Self.extractWideCrop256(
            ptr: framePtr, width: frameW, height: frameH, bpr: frameBPR, faceBox: faceBox, scaleFactor: 2.3
        )
        guard let drvArr = Self.makeImageArray(planarRGB256: wideCrop256),
              let drvInfo = runMotion(model: motModel, imgArr: drvArr) else { return false }

        // 2. Build hybrid driving expression: source identity canonical KP + driving pose + driving mouth/jaw expression
        var hybridExp = state.info.exp
        for idx in Self.mouthPrimaryIndices {
            let base = idx * 3
            if base + 2 < 63 {
                hybridExp[base]     = drvInfo.exp[base]
                hybridExp[base + 1] = drvInfo.exp[base + 1]
                hybridExp[base + 2] = drvInfo.exp[base + 2]
            }
        }
        for idx in Self.mouthCheekSupportIndices {
            let base = idx * 3
            if base + 2 < 63 {
                hybridExp[base]     = state.info.exp[base]     * 0.65 + drvInfo.exp[base]     * 0.35
                hybridExp[base + 1] = state.info.exp[base + 1] * 0.65 + drvInfo.exp[base + 1] * 0.35
                hybridExp[base + 2] = state.info.exp[base + 2] * 0.65 + drvInfo.exp[base + 2] * 0.35
            }
        }

        var targetKP = Self.transformKeypoints(kp: state.info.kp, exp: hybridExp, info: drvInfo)

        // Optional stitching refinement
        if let stModel = stitchingModel,
           let stitched = runStitching(model: stModel, kpSource: state.transformedKP, kpDriving: targetKP) {
            targetKP = stitched
        }

        // 3. Run warping_spade -> 256x256 RGB planar [0..1] pure source-lip frame
        guard let kpSrcArr = Self.makeKPArray(state.transformedKP),
              let kpDrvArr = Self.makeKPArray(targetKP) else { return false }

        let inNames = Array(warpModel.modelDescription.inputDescriptionsByName.keys)
        var feed: [String: Any] = [:]
        for name in inNames {
            let low = name.lowercased()
            if low.contains("feat") || low.contains("3d") { feed[name] = state.feature3D }
            else if low.contains("driv") || low.contains("target") { feed[name] = kpDrvArr }
            else { feed[name] = kpSrcArr }
        }
        guard feed.count == 3,
              let provider = try? MLDictionaryFeatureProvider(dictionary: feed),
              let out = try? warpModel.prediction(from: provider),
              let outName = out.featureNames.first,
              let outArr = out.featureValue(for: outName)?.multiArrayValue else { return false }

        let lpRGB256 = Self.extractPlanarRGB256(from: outArr)

        // 4. Composite ONLY the lip + tight ~5px perioral zone from `lpRGB256` into `face` (`outSize x outSize`)
        //    with automatic local perioral skin-tone matching so zero seam appears around the mouth!
        let faceToFrame = toFace.inverse()
        Self.compositeLipOnly(
            lpWide256: lpRGB256,
            faceToFrame: faceToFrame,
            frameToWide: frameToWide,
            face: &face,
            outSize: outSize,
            outerLipPolygon: outerLipPolygon,
            innerLipPolygon: innerLipPolygon
        )
        return true
    }

    // MARK: - Helpers (2.3x Wide Crop, 3D Keypoint Transform, Core ML Tensor I/O & Lip-Only Composite)

    static func extractWideCrop256(ptr: UnsafePointer<UInt8>,
                                   width: Int,
                                   height: Int,
                                   bpr: Int,
                                   faceBox: CGRect,
                                   scaleFactor: CGFloat = 2.3) -> ([Float], CGAffineTransform) {
        let side = max(faceBox.width, faceBox.height) * scaleFactor
        let cx = faceBox.midX
        let cy = faceBox.midY - faceBox.height * 0.08
        let x0 = cx - side * 0.5
        let y0 = cy - side * 0.5
        let scale = 256.0 / max(1.0, side)

        var out = [Float](repeating: 0, count: 256 * 256 * 3)
        let plane = 256 * 256
        let inv255: Float = 1.0 / 255.0
        let invScale = Float(side / 256.0)

        for y in 0..<256 {
            let sy = Float(y0) + (Float(y) + 0.5) * invScale
            let iy = min(max(Int(sy.rounded()), 0), height - 1)
            let row = iy * bpr
            let dRow = y * 256
            for x in 0..<256 {
                let sx = Float(x0) + (Float(x) + 0.5) * invScale
                let ix = min(max(Int(sx.rounded()), 0), width - 1)
                let off = row + ix * 4
                let di = dRow + x
                out[di]             = Float(ptr[off + 2]) * inv255
                out[plane + di]     = Float(ptr[off + 1]) * inv255
                out[2 * plane + di] = Float(ptr[off])     * inv255
            }
        }
        let frameToWide = CGAffineTransform(translationX: -x0, y: -y0)
            .concatenating(CGAffineTransform(scaleX: scale, y: scale))
        return (out, frameToWide)
    }

    private static func transformKeypoints(kp: [Float], exp: [Float], info: MotionInfo) -> [Float] {
        guard kp.count == 63, exp.count == 63 else { return kp }
        if !info.hasPose {
            var out = [Float](repeating: 0, count: 63)
            for i in 0..<63 { out[i] = kp[i] + exp[i] }
            return out
        }
        let deg2rad: Float = .pi / 180.0
        let p = info.pitchDeg * deg2rad
        let y = info.yawDeg * deg2rad
        let r = info.rollDeg * deg2rad
        let cp = cos(p), sp = sin(p)
        let cy = cos(y), sy = sin(y)
        let cr = cos(r), sr = sin(r)

        // LivePortrait standard rotation matrix R = Rz(roll) * Ry(yaw) * Rx(pitch)
        let r00 = cy * cr
        let r01 = -cy * sr
        let r02 = sy
        let r10 = sp * sy * cr + cp * sr
        let r11 = -sp * sy * sr + cp * cr
        let r12 = -sp * cy
        let r20 = -cp * sy * cr + sp * sr
        let r21 = cp * sy * sr + sp * cr
        let r22 = cp * cy

        var out = [Float](repeating: 0, count: 63)
        let s = info.scale
        for k in 0..<21 {
            let b = k * 3
            let x0 = kp[b]     + exp[b]
            let y0 = kp[b + 1] + exp[b + 1]
            let z0 = kp[b + 2] + exp[b + 2]
            // LivePortrait applies x @ R^T + t (row-vector convention)
            let rx = x0 * r00 + y0 * r10 + z0 * r20
            let ry = x0 * r01 + y0 * r11 + z0 * r21
            let rz = x0 * r02 + y0 * r12 + z0 * r22
            out[b]     = s * rx + info.tx
            out[b + 1] = s * ry + info.ty
            out[b + 2] = s * rz + info.tz
        }
        return out
    }

    private static func compositeLipOnly(lpWide256: [Float],
                                         faceToFrame: Similarity,
                                         frameToWide: CGAffineTransform,
                                         face: inout [Float],
                                         outSize: Int,
                                         outerLipPolygon: [CGPoint],
                                         innerLipPolygon: [CGPoint]) {
        let plane = outSize * outSize
        let lpPlane = 256 * 256
        guard face.count == plane * 3, lpWide256.count == lpPlane * 3 else { return }
        _ = innerLipPolygon

        var minX = Float.greatestFiniteMagnitude, maxX = -Float.greatestFiniteMagnitude
        var minY = Float.greatestFiniteMagnitude, maxY = -Float.greatestFiniteMagnitude
        for p in outerLipPolygon {
            let px = Float(p.x), py = Float(p.y)
            if px < minX { minX = px }; if px > maxX { maxX = px }
            if py < minY { minY = py }; if py > maxY { maxY = py }
        }
        let feather = max(4.0, Float(outSize) * 0.011)
        let bx0 = max(2, Int(minX - feather - 2))
        let bx1 = min(outSize - 3, Int(maxX + feather + 2))
        let by0 = max(2, Int(minY - feather - 2))
        let by1 = min(outSize - 3, Int(maxY + feather + 2))

        @inline(__always)
        func sampleBilinear(_ fx: Float, _ fy: Float) -> (Float, Float, Float) {
            let cx = min(max(fx, 0.0), 254.999)
            let cy = min(max(fy, 0.0), 254.999)
            let x0 = Int(cx), y0 = Int(cy)
            let dx = cx - Float(x0), dy = cy - Float(y0)
            let w00 = (1 - dx) * (1 - dy), w10 = dx * (1 - dy)
            let w01 = (1 - dx) * dy,       w11 = dx * dy
            let i00 = y0 * 256 + x0, i10 = i00 + 1, i01 = i00 + 256, i11 = i01 + 1
            let r = lpWide256[i00] * w00 + lpWide256[i10] * w10 + lpWide256[i01] * w01 + lpWide256[i11] * w11
            let g = lpWide256[lpPlane + i00] * w00 + lpWide256[lpPlane + i10] * w10 + lpWide256[lpPlane + i01] * w01 + lpWide256[lpPlane + i11] * w11
            let b = lpWide256[2 * lpPlane + i00] * w00 + lpWide256[2 * lpPlane + i10] * w10 + lpWide256[2 * lpPlane + i01] * w01 + lpWide256[2 * lpPlane + i11] * w11
            return (r, g, b)
        }

        func pointInPoly(_ px: Float, _ py: Float, _ poly: [CGPoint]) -> Bool {
            var inside = false
            var j = poly.count - 1
            for i in 0..<poly.count {
                let xi = Float(poly[i].x), yi = Float(poly[i].y)
                let xj = Float(poly[j].x), yj = Float(poly[j].y)
                if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-6) + xi) {
                    inside.toggle()
                }
                j = i
            }
            return inside
        }

        func minDistToPoly(_ px: Float, _ py: Float, _ poly: [CGPoint]) -> Float {
            var best2: Float = Float.greatestFiniteMagnitude
            let n = poly.count
            for k in 0..<n {
                let a = poly[k], b = poly[(k + 1) % n]
                let ax = Float(a.x), ay = Float(a.y), bx = Float(b.x), by = Float(b.y)
                let vx = bx - ax, vy = by - ay
                let len2 = vx * vx + vy * vy
                let t = len2 > 1e-4 ? min(max(((px - ax) * vx + (py - ay) * vy) / len2, 0.0), 1.0) : 0.0
                let dx = px - (ax + t * vx), dy = py - (ay + t * vy)
                let d2 = dx * dx + dy * dy
                if d2 < best2 { best2 = d2 }
            }
            return sqrt(best2)
        }

        // Measure perioral skin ring offset so LivePortrait lip border melts seamlessly into HyperSwap skin
        var dR: Float = 0, dG: Float = 0, dB: Float = 0, cnt: Float = 0
        for y in stride(from: by0, through: by1, by: 2) {
            let py = Float(y) + 0.5
            let row = y * outSize
            for x in stride(from: bx0, through: bx1, by: 2) {
                let px = Float(x) + 0.5
                if pointInPoly(px, py, outerLipPolygon) { continue }
                let d = minDistToPoly(px, py, outerLipPolygon)
                if d < feather * 0.5 || d > feather * 1.4 { continue }
                let fp = faceToFrame.apply(CGPoint(x: CGFloat(px), y: CGFloat(py)))
                let wp = fp.applying(frameToWide)
                let lp = sampleBilinear(Float(wp.x), Float(wp.y))
                let idx = row + x
                dR += face[idx] - lp.0
                dG += face[plane + idx] - lp.1
                dB += face[2 * plane + idx] - lp.2
                cnt += 1
            }
        }
        let sR: Float = cnt > 6 ? min(max(dR / cnt, -0.10), 0.10) : 0
        let sG: Float = cnt > 6 ? min(max(dG / cnt, -0.10), 0.10) : 0
        let sB: Float = cnt > 6 ? min(max(dB / cnt, -0.10), 0.10) : 0

        for y in by0...by1 {
            let py = Float(y) + 0.5
            let row = y * outSize
            for x in bx0...bx1 {
                let px = Float(x) + 0.5
                let inside = pointInPoly(px, py, outerLipPolygon)
                let dOut: Float = inside ? 0.0 : minDistToPoly(px, py, outerLipPolygon)
                if dOut >= feather { continue }
                let t = inside ? Float(1.0) : (1.0 - dOut / feather)
                let w = t * t * (3.0 - 2.0 * t)

                let fp = faceToFrame.apply(CGPoint(x: CGFloat(px), y: CGFloat(py)))
                let wp = fp.applying(frameToWide)
                let lp = sampleBilinear(Float(wp.x), Float(wp.y))
                let shiftW: Float = inside ? 0.30 : 1.0
                let nr = min(max(lp.0 + sR * shiftW, 0.0), 1.0)
                let ng = min(max(lp.1 + sG * shiftW, 0.0), 1.0)
                let nb = min(max(lp.2 + sB * shiftW, 0.0), 1.0)

                let idx = row + x
                let invW = 1.0 - w
                face[idx]             = face[idx]             * invW + nr * w
                face[plane + idx]     = face[plane + idx]     * invW + ng * w
                face[2 * plane + idx] = face[2 * plane + idx] * invW + nb * w
            }
        }

        // [v25.1] Gentle micro-clarity lift strictly inside the LivePortrait lip/teeth interior
        // so 256->512 upsampled lips & teeth stay crisp without sharpening outer skin seams
        let snap = face
        for y in max(by0 + 1, 2)...min(by1 - 1, outSize - 3) {
            let py = Float(y) + 0.5
            let row = y * outSize
            for x in max(bx0 + 1, 2)...min(bx1 - 1, outSize - 3) {
                let px = Float(x) + 0.5
                if !pointInPoly(px, py, outerLipPolygon) { continue }
                let idx = row + x
                let r = snap[idx], g = snap[plane + idx], b = snap[2 * plane + idx]
                let lum = 0.299 * r + 0.587 * g + 0.114 * b
                let avg = 0.25 * (
                    (0.299 * snap[idx - 1] + 0.587 * snap[plane + idx - 1] + 0.114 * snap[2 * plane + idx - 1]) +
                    (0.299 * snap[idx + 1] + 0.587 * snap[plane + idx + 1] + 0.114 * snap[2 * plane + idx + 1]) +
                    (0.299 * snap[idx - outSize] + 0.587 * snap[plane + idx - outSize] + 0.114 * snap[2 * plane + idx - outSize]) +
                    (0.299 * snap[idx + outSize] + 0.587 * snap[plane + idx + outSize] + 0.114 * snap[2 * plane + idx + outSize])
                )
                let detail = min(max((lum - avg) * 0.55, -0.045), 0.065)
                face[idx]             = min(max(r + detail, 0.0), 1.0)
                face[plane + idx]     = min(max(g + detail, 0.0), 1.0)
                face[2 * plane + idx] = min(max(b + detail, 0.0), 1.0)
            }
        }
    }

    private static func decodeEulerDegrees(_ arr: MLMultiArray) -> Float {
        let vals = readFloats(arr)
        if vals.count == 1 { return vals[0] }
        if vals.count == 66 {
            let maxV = vals.max() ?? 0
            var exps = [Float](repeating: 0, count: 66)
            var sumE: Float = 0
            for i in 0..<66 {
                let e = exp(vals[i] - maxV)
                exps[i] = e
                sumE += e
            }
            var deg: Float = 0
            let invS = 1.0 / max(sumE, 1e-6)
            for i in 0..<66 {
                deg += (exps[i] * invS) * (Float(i) * 3.0 - 97.5)
            }
            return deg
        }
        return vals.first ?? 0
    }

    private func runMotion(model: MLModel, imgArr: MLMultiArray) -> MotionInfo? {
        let inName = model.modelDescription.inputDescriptionsByName.keys.first ?? "img"
        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [inName: imgArr]),
              let out = try? model.prediction(from: provider) else { return nil }
        var kp: [Float] = []
        var exp: [Float] = []
        var pitch: Float = 0, yaw: Float = 0, roll: Float = 0
        var hasPitch = false, hasYaw = false, hasRoll = false
        var scale: Float = 1.0
        var tx: Float = 0, ty: Float = 0, tz: Float = 0
        var hasScale = false, hasT = false

        // Collect unmatched outputs for shape+energy fallback (coremltools renames traced outputs to var_*)
        var unnamed63: [[Float]] = []
        var unnamed66: [(String, MLMultiArray)] = []
        var unnamed1: [MLMultiArray] = []
        var unnamed3: [MLMultiArray] = []

        let sortedNames = out.featureNames.sorted { $0.localizedStandardCompare($1) == .orderedAscending }
        for name in sortedNames {
            guard let arr = out.featureValue(for: name)?.multiArrayValue else { continue }
            let low = name.lowercased()
            if arr.count == 63 {
                let vals = Self.readFloats(arr)
                if low.contains("exp") { exp = vals }
                else if low == "kp" || low.contains("keypoint") { kp = vals }
                else { unnamed63.append(vals) }
            } else if arr.count == 66 {
                if low.contains("pitch") { pitch = Self.decodeEulerDegrees(arr); hasPitch = true }
                else if low.contains("yaw") { yaw = Self.decodeEulerDegrees(arr); hasYaw = true }
                else if low.contains("roll") { roll = Self.decodeEulerDegrees(arr); hasRoll = true }
                else { unnamed66.append((name, arr)) }
            } else if arr.count == 1 {
                if low.contains("scale") { scale = arr[0].floatValue; hasScale = true }
                else { unnamed1.append(arr) }
            } else if arr.count == 3 {
                if low == "t" || low.contains("trans") {
                    tx = arr[0].floatValue; ty = arr[1].floatValue; tz = arr[2].floatValue
                    hasT = true
                } else {
                    unnamed3.append(arr)
                }
            }
        }

        // Fallback 1: Distinguishing canonical `kp` vs tiny expression delta `exp` by L2 energy
        // (canonical kp spans [-0.6..0.6] with ~100x larger L2 energy than expression deltas!)
        if (kp.isEmpty || exp.isEmpty) && !unnamed63.isEmpty {
            let ranked = unnamed63.sorted { a, b in
                let ea = a.reduce(Float(0)) { $0 + $1 * $1 }
                let eb = b.reduce(Float(0)) { $0 + $1 * $1 }
                return ea > eb
            }
            if kp.isEmpty, let first = ranked.first { kp = first }
            if exp.isEmpty, ranked.count >= 2 { exp = ranked[1] }
            else if exp.isEmpty, ranked.count == 1, !kp.isEmpty { exp = ranked[0] }
        }
        // Fallback 2: scale (count==1), translation t (count==3), and pitch/yaw/roll (3x count==66)
        if !hasScale, let sArr = unnamed1.first {
            scale = sArr[0].floatValue
            hasScale = true
        }
        if !hasT, let tArr = unnamed3.first {
            tx = tArr[0].floatValue; ty = tArr[1].floatValue; tz = tArr[2].floatValue
            hasT = true
        }
        if !(hasPitch && hasYaw && hasRoll) && unnamed66.count >= 3 {
            if !hasPitch { pitch = Self.decodeEulerDegrees(unnamed66[0].1); hasPitch = true }
            if !hasYaw   { yaw   = Self.decodeEulerDegrees(unnamed66[1].1); hasYaw   = true }
            if !hasRoll  { roll  = Self.decodeEulerDegrees(unnamed66[2].1); hasRoll  = true }
        }

        guard kp.count == 63 else { return nil }
        if exp.isEmpty { exp = [Float](repeating: 0, count: 63) }
        return MotionInfo(kp: kp, exp: exp, pitchDeg: pitch, yawDeg: yaw, rollDeg: roll,
                          scale: scale, tx: tx, ty: ty, tz: tz, hasPose: hasScale && hasT)
    }

    private func runStitching(model: MLModel, kpSource: [Float], kpDriving: [Float]) -> [Float]? {
        guard let arr = try? MLMultiArray(shape: [1, 126], dataType: .float32) else { return nil }
        let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: 126)
        for i in 0..<63 {
            ptr[i] = kpSource[i]
            ptr[63 + i] = kpDriving[i]
        }
        let inName = model.modelDescription.inputDescriptionsByName.keys.first ?? "input"
        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [inName: arr]),
              let out = try? model.prediction(from: provider),
              let outName = out.featureNames.first,
              let deltaArr = out.featureValue(for: outName)?.multiArrayValue,
              deltaArr.count >= 63 else { return nil }
        let delta = Self.readFloats(deltaArr)
        var res = kpDriving
        for i in 0..<63 { res[i] += delta[i] }
        return res
    }

    private static func makeImageArray(planarRGB256: [Float]) -> MLMultiArray? {
        guard let arr = try? MLMultiArray(shape: [1, 3, 256, 256], dataType: .float32) else { return nil }
        let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: 3 * 256 * 256)
        planarRGB256.withUnsafeBufferPointer { src in
            if let base = src.baseAddress { ptr.update(from: base, count: 3 * 256 * 256) }
        }
        return arr
    }

    private static func makeKPArray(_ vals: [Float]) -> MLMultiArray? {
        guard vals.count == 63, let arr = try? MLMultiArray(shape: [1, 21, 3], dataType: .float32) else { return nil }
        let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: 63)
        vals.withUnsafeBufferPointer { src in
            if let base = src.baseAddress { ptr.update(from: base, count: 63) }
        }
        return arr
    }

    private static func readFloats(_ arr: MLMultiArray) -> [Float] {
        var res = [Float](repeating: 0, count: arr.count)
        for i in 0..<arr.count { res[i] = arr[i].floatValue }
        return res
    }

    private static func extractPlanarRGB256(from arr: MLMultiArray) -> [Float] {
        let total = 3 * 256 * 256
        var out = [Float](repeating: 0, count: total)
        let n = min(total, arr.count)
        for i in 0..<n {
            out[i] = min(max(arr[i].floatValue, 0.0), 1.0)
        }
        return out
    }
}
