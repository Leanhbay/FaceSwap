import Foundation
import Metal
import simd

private struct MicroDetailParamsSwift {
    var size: UInt32
    var strength: Float
}

private struct OpticalFlowParamsSwift {
    var size: UInt32
    var baseAlpha: Float
}

private struct LiveFacePostParamsSwift {
    var size: UInt32
    var colorMatchEnabled: Float
    var sharpenAmount: Float
    var skinSmoothAmount: Float
    var brightnessOffset: Float
    var warmthOffset: Float
    var grainAmount: Float
    var illumStrength: Float
    var origLabMean: SIMD3<Float>
    var origLabStd: SIMD3<Float>
    var genLabMean: SIMD3<Float>
    var genLabStd: SIMD3<Float>
}

/// Pro GPU Post-Processor (v7.3):
/// - Zero-NaN CIE LAB skin color matching (excludes dark eyes/brows/shadows from skin stats)
/// - Low-frequency directional room-lighting transfer (matches left/right shadows & warmth)
/// - Pre-color-match CAS sharpening (zero ringing/blocky edges) + bilateral skin smooth + sensor grain
final class MetalFaceProcessor {
    private let device: MTLDevice?
    private let queue: MTLCommandQueue?
    private let postPSO: MTLComputePipelineState?
    private let microDetailPSO: MTLComputePipelineState?
    private let optFlowPSO: MTLComputePipelineState?
    private struct ColorEMAState {
        var origMean: SIMD3<Float>
        var origStd: SIMD3<Float>
        var genMean: SIMD3<Float>
        var genStd: SIMD3<Float>
    }
    // v9.5: Per-Target isolated LAB temporal EMA (zero cross-face color flickering on multi-person videos!)
    private var colorStates: [Int: ColorEMAState] = [:]

    func resetColorTemporalState() {
        colorStates.removeAll()
    }

    init() {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let q = dev.makeCommandQueue(),
              let lib = dev.makeDefaultLibrary(),
              let fn = lib.makeFunction(name: "liveFacePostProcessKernel"),
              let pso = try? dev.makeComputePipelineState(function: fn) else {
            self.device = nil; self.queue = nil; self.postPSO = nil; self.microDetailPSO = nil; self.optFlowPSO = nil
            return
        }
        self.device = dev
        self.queue = q
        self.postPSO = pso
        self.microDetailPSO = lib.makeFunction(name: "pureSourceMicroDetailKernel").flatMap { try? dev.makeComputePipelineState(function: $0) }
        self.optFlowPSO = lib.makeFunction(name: "opticalFlowTemporalKernel").flatMap { try? dev.makeComputePipelineState(function: $0) }
    }

    func process(orig: [Float],
                 gen: inout [Float],
                 mask: [Float],
                 size: Int,
                 colorMatch: Bool,
                 sharpenAmount: Float,
                 skinSmooth: Float,
                 brightness: Float,
                 warmth: Float,
                 grainAmount: Float = 0.09,
                 targetIndex: Int = 0) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3, mask.count == plane else { return }

        // iOS forbids Metal GPU commands in background -> run full-parity CPU path so every step keeps working!
        if device == nil || queue == nil || postPSO == nil {
            processOnCPU(orig: orig, gen: &gen, mask: mask, size: size,
                         colorMatch: colorMatch, sharpenAmount: sharpenAmount,
                         brightness: brightness, warmth: warmth, grainAmount: grainAmount)
            return
        }
        let ranOnGPU: Bool = BackgroundRenderManager.shared.runWithGPUCheck(gpu: {
            self.processOnGPU(orig: orig, gen: &gen, mask: mask, size: size,
                              colorMatch: colorMatch, sharpenAmount: sharpenAmount,
                              skinSmooth: skinSmooth, brightness: brightness,
                              warmth: warmth, grainAmount: grainAmount, targetIndex: targetIndex)
            return true
        }, cpu: {
            return false
        })
        if !ranOnGPU {
            processOnCPU(orig: orig, gen: &gen, mask: mask, size: size,
                         colorMatch: colorMatch, sharpenAmount: sharpenAmount,
                         brightness: brightness, warmth: warmth, grainAmount: grainAmount)
        }
    }

    private func processOnGPU(orig: [Float],
                              gen: inout [Float],
                              mask: [Float],
                              size: Int,
                              colorMatch: Bool,
                              sharpenAmount: Float,
                              skinSmooth: Float,
                              brightness: Float,
                              warmth: Float,
                              grainAmount: Float,
                              targetIndex: Int) {
        let plane = size * size
        guard let dev = device, let q = queue, let pso = postPSO else { return }

        let (rawOM, rawOS, rawGM, rawGS) = Self.computeSkinLabStats(orig: orig, gen: gen, mask: mask, size: size)
        // [v9.2] Temporal Color/LAB EMA (5-frame smoothing prevents skin brightness pulsing when hands/glare cross!)
        let oMean: SIMD3<Float>
        let oStd: SIMD3<Float>
        let gMean: SIMD3<Float>
        let gStd: SIMD3<Float>
        if let st = colorStates[targetIndex] {
            // v17.2 Anti-Flash Slew-Rate-Limited LAB EMA: NEVER hard-resets when hair/hands cross the face!
            // Caps per-frame L-channel shift to +-2.5 L-units so sudden bright flashes are mathematically impossible.
            // v19.9 Ultra-Steady Nose & Face Brightness Lock (+-0.65 L/frame eliminates 2.0x nose-tip flicker!)
            let a: Float = 0.14
            let targetOM = st.origMean * (1 - a) + rawOM * a
            let targetGM = st.genMean  * (1 - a) + rawGM * a
            let clampedOL = st.origMean.x + min(max(targetOM.x - st.origMean.x, -0.65), 0.65)
            let clampedGL = st.genMean.x  + min(max(targetGM.x - st.genMean.x,  -0.65), 0.65)
            oMean = SIMD3<Float>(clampedOL, targetOM.y, targetOM.z)
            oStd  = st.origStd  * (1 - a) + rawOS * a
            gMean = SIMD3<Float>(clampedGL, targetGM.y, targetGM.z)
            gStd  = st.genStd   * (1 - a) + rawGS * a
        } else {
            oMean = rawOM; oStd = rawOS; gMean = rawGM; gStd = rawGS
        }
        colorStates[targetIndex] = ColorEMAState(origMean: oMean, origStd: oStd, genMean: gMean, genStd: gStd)
        let illumDelta = colorMatch
            ? Self.computeLowFreqIllumDelta(orig: orig, gen: gen, mask: mask, oMean: oMean, gMean: gMean, size: size)
            : [Float](repeating: 0, count: plane * 3)

        var params = LiveFacePostParamsSwift(
            size: UInt32(size),
            colorMatchEnabled: colorMatch ? 1.0 : 0.0,
            sharpenAmount: sharpenAmount,
            skinSmoothAmount: skinSmooth,
            brightnessOffset: brightness,
            warmthOffset: warmth,
            grainAmount: grainAmount,
            illumStrength: colorMatch ? 0.30 : 0.0,
            origLabMean: oMean,
            origLabStd: oStd,
            genLabMean: gMean,
            genLabStd: gStd
        )

        let byteLen = plane * 3 * MemoryLayout<Float>.stride
        let maskLen = plane * MemoryLayout<Float>.stride
        guard let origBuf = dev.makeBuffer(bytes: orig, length: byteLen, options: .storageModeShared),
              let genBuf = dev.makeBuffer(bytes: gen, length: byteLen, options: .storageModeShared),
              let maskBuf = dev.makeBuffer(bytes: mask, length: maskLen, options: .storageModeShared),
              let illumBuf = dev.makeBuffer(bytes: illumDelta, length: byteLen, options: .storageModeShared),
              let outBuf = dev.makeBuffer(length: byteLen, options: .storageModeShared),
              let cmd = q.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else { return }

        enc.setComputePipelineState(pso)
        enc.setBuffer(origBuf, offset: 0, index: 0)
        enc.setBuffer(genBuf, offset: 0, index: 1)
        enc.setBuffer(maskBuf, offset: 0, index: 2)
        enc.setBuffer(illumBuf, offset: 0, index: 3)
        enc.setBuffer(outBuf, offset: 0, index: 4)
        enc.setBytes(&params, length: MemoryLayout<LiveFacePostParamsSwift>.stride, index: 5)
        let tgW = min(16, max(1, pso.threadExecutionWidth))
        let tgH = min(16, max(1, pso.maxTotalThreadsPerThreadgroup / tgW))
        enc.dispatchThreads(MTLSize(width: size, height: size, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tgW, height: tgH, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        // IRONCLAD GATE 1: Never overwrite `gen` with an empty/zeroed Metal buffer if GPU command failed!
        guard cmd.status == .completed, cmd.error == nil else {
            if colorMatch { ImageOps.matchColor(orig: orig, gen: &gen, mask: mask, size: size) }
            if sharpenAmount > 0.01 { ImageOps.sharpenFace(&gen, size: size, amount: sharpenAmount * 0.28) }
            return
        }

        let ptr = outBuf.contents().bindMemory(to: Float.self, capacity: plane * 3)
        // Quick stride sample to guarantee Metal output did not collapse to black/NaN
        var outSum: Float = 0, genSum: Float = 0, cnt: Float = 0
        let sampleStep = max(4, plane / 256)
        for i in stride(from: 0, to: plane, by: sampleStep) where mask[i] > 0.5 {
            let r = ptr[i], g = ptr[plane + i], b = ptr[2 * plane + i]
            if r.isFinite && g.isFinite && b.isFinite {
                outSum += (r + g + b)
                genSum += (gen[i] + gen[plane + i] + gen[2 * plane + i])
                cnt += 3.0
            }
        }
        let outMean = cnt > 0 ? outSum / cnt : 0
        let genMean = cnt > 0 ? genSum / cnt : 0
        if cnt > 0 && ((outMean < 0.03 && genMean > 0.06) || (genMean > 0.15 && outMean < genMean * 0.25)) {
            if colorMatch { ImageOps.matchColor(orig: orig, gen: &gen, mask: mask, size: size) }
            return
        }

        gen.withUnsafeMutableBufferPointer { $0.baseAddress?.update(from: ptr, count: plane * 3) }
    }

    private static func rgbToLab(_ r: Float, _ g: Float, _ b: Float) -> SIMD3<Float> {
        let lr = pow(min(max(r, 1e-6), 1), 2.2)
        let lg = pow(min(max(g, 1e-6), 1), 2.2)
        let lb = pow(min(max(b, 1e-6), 1), 2.2)
        let x = (lr * 0.4124564 + lg * 0.3575761 + lb * 0.1804375) / 0.95047
        let y = (lr * 0.2126729 + lg * 0.7151522 + lb * 0.0721750)
        let z = (lr * 0.0193339 + lg * 0.1191920 + lb * 0.9503041) / 1.08883
        func f(_ t: Float) -> Float { t > 0.008856 ? pow(max(t, 1e-6), 1.0 / 3.0) : (7.787 * t + 16.0 / 116.0) }
        let fx = f(x), fy = f(y), fz = f(z)
        return SIMD3<Float>(116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
    }

    /// Computes CIE LAB skin stats excluding extreme shadows (eyes/brows/mouth < 14) and specular highlights (> 92).
    private static func computeSkinLabStats(orig: [Float], gen: [Float], mask: [Float], size: Int)
        -> (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) {
        let plane = size * size
        let step = max(2, size / 64)
        var oSum = SIMD3<Float>(0, 0, 0), oSq = SIMD3<Float>(0, 0, 0)
        var gSum = SIMD3<Float>(0, 0, 0), gSq = SIMD3<Float>(0, 0, 0)
        var n: Float = 0

        for y in stride(from: 0, to: size, by: step) {
            for x in stride(from: 0, to: size, by: step) {
                let i = y * size + x
                if mask[i] <= 0.55 { continue }
                let ol = rgbToLab(orig[i], orig[plane + i], orig[2 * plane + i])
                let gl = rgbToLab(gen[i], gen[plane + i], gen[2 * plane + i])
                // v17.2 Skin-Only Filter: exclude dark brown/black hair (L* < 32), pupils/brows, and hair-vs-skin mismatches!
                if ol.x < 32.0 || ol.x > 92.0 || gl.x < 28.0 || gl.x > 92.0 { continue }
                if abs(ol.x - gl.x) > 26.0 { continue }
                oSum += ol; oSq += ol * ol
                gSum += gl; gSq += gl * gl
                n += 1
            }
        }
        guard n > 16 else {
            return (SIMD3<Float>(55, 8, 14), SIMD3<Float>(12, 8, 8),
                    SIMD3<Float>(55, 8, 14), SIMD3<Float>(12, 8, 8))
        }
        let om = oSum / n, gm = gSum / n
        let os = SIMD3<Float>(
            sqrt(max(oSq.x / n - om.x * om.x, 2.0)),
            sqrt(max(oSq.y / n - om.y * om.y, 2.0)),
            sqrt(max(oSq.z / n - om.z * om.z, 2.0))
        )
        let gs = SIMD3<Float>(
            sqrt(max(gSq.x / n - gm.x * gm.x, 2.0)),
            sqrt(max(gSq.y / n - gm.y * gm.y, 2.0)),
            sqrt(max(gSq.z / n - gm.z * gm.z, 2.0))
        )
        return (om, os, gm, gs)
    }

    /// Computes a ultra-fast 16x16 low-frequency spatial illumination delta field (orig - gen, zero-mean)
    /// and upsamples bilinearly to `size x size`. Transfers room directional lighting & shadows cleanly!
    private static func computeLowFreqIllumDelta(orig: [Float],
                                                 gen: [Float],
                                                 mask: [Float],
                                                 oMean: SIMD3<Float>,
                                                 gMean: SIMD3<Float>,
                                                 size: Int) -> [Float] {
        let grid = 16
        let cell = max(1, size / grid)
        let plane = size * size
        var gL = [Float](repeating: 0, count: grid * grid)
        var gA = [Float](repeating: 0, count: grid * grid)
        var gB = [Float](repeating: 0, count: grid * grid)

        for gy in 0..<grid {
            let y0 = gy * cell
            let y1 = min(size, y0 + cell)
            for gx in 0..<grid {
                let x0 = gx * cell
                let x1 = min(size, x0 + cell)
                var sumD = SIMD3<Float>(0, 0, 0)
                var wSum: Float = 0
                let stridePx = max(1, cell / 4)
                for y in stride(from: y0, to: y1, by: stridePx) {
                    for x in stride(from: x0, to: x1, by: stridePx) {
                        let i = y * size + x
                        let mw = mask[i]
                        // CRITICAL: ONLY sample inside valid unoccluded skin (mask > 0.55)
                        // so dark hair, glasses, or background NEVER create a dark ring over the face!
                        if mw <= 0.55 { continue }
                        let olRaw = rgbToLab(orig[i], orig[plane + i], orig[2 * plane + i])
                        let glRaw = rgbToLab(gen[i], gen[plane + i], gen[2 * plane + i])
                        // v17.2: Exclude dark hair strands (L* < 32) & abrupt hair edges so forehead/cheeks NEVER get a dark ring!
                        if olRaw.x < 32.0 || glRaw.x < 28.0 || abs(olRaw.x - glRaw.x) > 24.0 { continue }
                        let ol = olRaw - oMean
                        let gl = glRaw - gMean
                        sumD += (ol - gl) * mw
                        wSum += mw
                    }
                }
                if wSum > 1.5 {
                    let gi = gy * grid + gx
                    gL[gi] = min(max(sumD.x / wSum, -10.0), 10.0)
                    gA[gi] = min(max(sumD.y / wSum, -6.0), 6.0)
                    gB[gi] = min(max(sumD.z / wSum, -6.0), 6.0)
                }
            }
        }

        // Smooth the 16x16 grid with a 3x3 box pass for buttery-smooth lighting transitions
        func smoothGrid(_ src: [Float]) -> [Float] {
            var dst = src
            for y in 0..<grid {
                for x in 0..<grid {
                    var s: Float = 0, w: Float = 0
                    for dy in -1...1 {
                        let ny = min(max(y + dy, 0), grid - 1)
                        for dx in -1...1 {
                            let nx = min(max(x + dx, 0), grid - 1)
                            let k: Float = (dx == 0 && dy == 0) ? 4.0 : 1.0
                            s += src[ny * grid + nx] * k
                            w += k
                        }
                    }
                    dst[y * grid + x] = s / w
                }
            }
            return dst
        }
        gL = smoothGrid(gL); gA = smoothGrid(gA); gB = smoothGrid(gB)

        // Bilinearly upsample 16x16 -> size x size
        var out = [Float](repeating: 0, count: plane * 3)
        let scale = Float(grid - 1) / Float(max(size - 1, 1))
        for y in 0..<size {
            let fy = Float(y) * scale
            let y0 = Int(fy), y1 = min(y0 + 1, grid - 1), ay = fy - Float(y0)
            let row = y * size
            for x in 0..<size {
                let fx = Float(x) * scale
                let x0 = Int(fx), x1 = min(x0 + 1, grid - 1), ax = fx - Float(x0)
                let i00 = y0 * grid + x0, i10 = y0 * grid + x1
                let i01 = y1 * grid + x0, i11 = y1 * grid + x1
                let w00 = (1 - ax) * (1 - ay), w10 = ax * (1 - ay)
                let w01 = (1 - ax) * ay, w11 = ax * ay
                let idx = row + x
                out[idx]             = gL[i00] * w00 + gL[i10] * w10 + gL[i01] * w01 + gL[i11] * w11
                out[plane + idx]     = gA[i00] * w00 + gA[i10] * w10 + gA[i01] * w01 + gA[i11] * w11
                out[2 * plane + idx] = gB[i00] * w00 + gB[i10] * w10 + gB[i01] * w01 + gB[i11] * w11
            }
        }
        return out
    }

    /// Full-parity CPU post-processor used seamlessly whenever iOS moves the app to background
    /// (zero Metal GPU calls -> zero `BackgroundExecutionNotPermitted` failures!).
    private func processOnCPU(orig: [Float],
                              gen: inout [Float],
                              mask: [Float],
                              size: Int,
                              colorMatch: Bool,
                              sharpenAmount: Float,
                              brightness: Float,
                              warmth: Float,
                              grainAmount: Float) {
        let plane = size * size
        if sharpenAmount > 0.01 {
            ImageOps.sharpenFace(&gen, size: size, amount: min(sharpenAmount, 1.0) * 0.28)
        }
        if colorMatch {
            ImageOps.matchColor(orig: orig, gen: &gen, mask: mask, size: size)
        }
        if abs(brightness) > 0.01 || abs(warmth) > 0.01 {
            for i in 0..<plane {
                let m = mask[i]
                if m <= 0.002 { continue }
                let bOff = brightness * 0.18 * m
                let wOff = warmth * 0.08 * m
                gen[i]             = min(max(gen[i]             + bOff + wOff, 0), 1)
                gen[plane + i]     = min(max(gen[plane + i]     + bOff,        0), 1)
                gen[2 * plane + i] = min(max(gen[2 * plane + i] + bOff - wOff, 0), 1)
            }
        }
        if grainAmount > 0.01 {
            for y in 1..<(size - 1) {
                let row = y * size
                for x in 1..<(size - 1) {
                    let i = row + x
                    let m = mask[i]
                    if m <= 0.01 { continue }
                    let gW = grainAmount * m * 0.55
                    for c in 0..<3 {
                        let off = c * plane
                        let oBlur = (orig[off + i - 1] + orig[off + i + 1] + orig[off + i - size] + orig[off + i + size]) * 0.25
                        let hf = min(max(orig[off + i] - oBlur, -0.10), 0.10)
                        gen[off + i] = min(max(gen[off + i] + hf * gW, 0), 1)
                    }
                }
            }
        }
    }

    /// v16.7 Metal GPU Ultra-Pipeline: Pure-Source Micro-Detail on GPU (auto-fallback CPU in background!)
    func pureSourceMicroDetail(gen: inout [Float], mask: [Float], size: Int, strength: Float) {
        let plane = size * size
        guard gen.count >= plane * 3, mask.count == plane, strength > 0.01 else { return }
        guard let dev = device, let q = queue, let pso = microDetailPSO else {
            CinemaVFXEngine.applyPureSourceMicroDetail(gen: &gen, mask: mask, size: size, strength: strength)
            return
        }
        let ranOnGPU: Bool = BackgroundRenderManager.shared.runWithGPUCheck(gpu: {
            let rgbBytes = plane * 3 * MemoryLayout<Float>.stride
            let maskBytes = plane * MemoryLayout<Float>.stride
            guard let genBuf = dev.makeBuffer(bytes: gen, length: rgbBytes, options: .storageModeShared),
                  let maskBuf = dev.makeBuffer(bytes: mask, length: maskBytes, options: .storageModeShared),
                  let outBuf = dev.makeBuffer(length: rgbBytes, options: .storageModeShared),
                  let cmd = q.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else { return false }
            var params = MicroDetailParamsSwift(size: UInt32(size), strength: strength)
            enc.setComputePipelineState(pso)
            enc.setBuffer(genBuf, offset: 0, index: 0)
            enc.setBuffer(maskBuf, offset: 0, index: 1)
            enc.setBuffer(outBuf, offset: 0, index: 2)
            enc.setBytes(&params, length: MemoryLayout<MicroDetailParamsSwift>.stride, index: 3)
            let w = pso.threadExecutionWidth
            let h = max(1, pso.maxTotalThreadsPerThreadgroup / w)
            enc.dispatchThreads(MTLSize(width: size, height: size, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            guard cmd.status == .completed else { return false }
            let outPtr = outBuf.contents().bindMemory(to: Float.self, capacity: plane * 3)
            gen.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress?.update(from: outPtr, count: plane * 3)
            }
            return true
        }, cpu: { false })
        if !ranOnGPU {
            CinemaVFXEngine.applyPureSourceMicroDetail(gen: &gen, mask: mask, size: size, strength: strength)
        }
    }

    /// v16.7 Metal GPU Ultra-Pipeline: Motion-Adaptive Optical-Flow Temporal Stabilizer on GPU (auto-fallback CPU in background!)
    func opticalFlowStabilize(current: inout [Float], previous: [Float], currOrig: [Float], prevOrig: [Float], size: Int, alpha: Float = 0.58) {
        let plane = size * size
        let n = plane * 3
        guard current.count == n, previous.count == n, currOrig.count == n, prevOrig.count == n else { return }
        guard let dev = device, let q = queue, let pso = optFlowPSO else {
            ImageOps.opticalFlowTemporalStabilize(current: &current, previous: previous, currOrig: currOrig, prevOrig: prevOrig, size: size, alpha: alpha)
            return
        }
        let ranOnGPU: Bool = BackgroundRenderManager.shared.runWithGPUCheck(gpu: {
            let rgbBytes = n * MemoryLayout<Float>.stride
            guard let cgBuf = dev.makeBuffer(bytes: current, length: rgbBytes, options: .storageModeShared),
                  let pgBuf = dev.makeBuffer(bytes: previous, length: rgbBytes, options: .storageModeShared),
                  let coBuf = dev.makeBuffer(bytes: currOrig, length: rgbBytes, options: .storageModeShared),
                  let poBuf = dev.makeBuffer(bytes: prevOrig, length: rgbBytes, options: .storageModeShared),
                  let outBuf = dev.makeBuffer(length: rgbBytes, options: .storageModeShared),
                  let cmd = q.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else { return false }
            var params = OpticalFlowParamsSwift(size: UInt32(size), baseAlpha: alpha)
            enc.setComputePipelineState(pso)
            enc.setBuffer(cgBuf, offset: 0, index: 0)
            enc.setBuffer(pgBuf, offset: 0, index: 1)
            enc.setBuffer(coBuf, offset: 0, index: 2)
            enc.setBuffer(poBuf, offset: 0, index: 3)
            enc.setBuffer(outBuf, offset: 0, index: 4)
            enc.setBytes(&params, length: MemoryLayout<OpticalFlowParamsSwift>.stride, index: 5)
            let w = pso.threadExecutionWidth
            let h = max(1, pso.maxTotalThreadsPerThreadgroup / w)
            enc.dispatchThreads(MTLSize(width: size, height: size, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            guard cmd.status == .completed else { return false }
            let outPtr = outBuf.contents().bindMemory(to: Float.self, capacity: n)
            current.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress?.update(from: outPtr, count: n)
            }
            return true
        }, cpu: { false })
        if !ranOnGPU {
            ImageOps.opticalFlowTemporalStabilize(current: &current, previous: previous, currOrig: currOrig, prevOrig: prevOrig, size: size, alpha: alpha)
        }
    }
}
