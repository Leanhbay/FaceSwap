import Foundation
import Metal
import simd

private struct FacePostParamsSwift {
    var size: UInt32
    var sharpenAmount: Float
    var grainAmount: Float
    var colorMatchEnabled: Float
    var hairProtectEnabled: Float
    var occlusionEnabled: Float
    var shadingMatchAmount: Float
    var expressionReliefEnabled: Float
    var smileIntensity: Float
    var mouthOpenRatio: Float
    var eyeOpenRatio: Float
    var browLift: Float
    var motionBlurX: Float
    var motionBlurY: Float
    var vfxRealismEnabled: Float
    var yawNorm: Float
    var leftBrowDeltaY: Float
    var rightBrowDeltaY: Float
    var faceWidthScale: Float
    var faceHeightScale: Float
    var origLabMean: SIMD3<Float>
    var origLabStd: SIMD3<Float>
    var genLabMean: SIMD3<Float>
    var genLabStd: SIMD3<Float>
    var skinYCbCrMean: SIMD3<Float>
}

/// Runs the 3-stage Metal GPU Compute Pipeline from FaceSwapKernels.metal:
/// 1) Per-Pixel Occlusion Scanner (glasses, masks, scarves, hands, hair, objects)
/// 2) Edge-Preserving Joint-Bilateral Mask Refinement
/// 3) Occlusion-Safe CIE LAB Color + Directional Shading + CAS Sharpen + Film Grain
final class MetalFaceProcessor {
    private let device: MTLDevice?
    private let queue: MTLCommandQueue?
    private let warpPSO: MTLComputePipelineState?
    private let occlusionPSO: MTLComputePipelineState?
    private let smoothMaskPSO: MTLComputePipelineState?
    private let postPSO: MTLComputePipelineState?

    init() {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let q = dev.makeCommandQueue(),
              let lib = dev.makeDefaultLibrary(),
              let postFn = lib.makeFunction(name: "facePostProcessKernel"),
              let postPipeline = try? dev.makeComputePipelineState(function: postFn) else {
            self.device = nil
            self.queue = nil
            self.warpPSO = nil
            self.occlusionPSO = nil
            self.smoothMaskPSO = nil
            self.postPSO = nil
            return
        }
        self.device = dev
        self.queue = q
        self.postPSO = postPipeline
        if let wFn = lib.makeFunction(name: "warpFaceGeometryKernel") {
            self.warpPSO = try? dev.makeComputePipelineState(function: wFn)
        } else {
            self.warpPSO = nil
        }
        if let occFn = lib.makeFunction(name: "occlusionDetectKernel") {
            self.occlusionPSO = try? dev.makeComputePipelineState(function: occFn)
        } else {
            self.occlusionPSO = nil
        }
        if let smFn = lib.makeFunction(name: "smoothOcclusionMaskKernel") {
            self.smoothMaskPSO = try? dev.makeComputePipelineState(function: smFn)
        } else {
            self.smoothMaskPSO = nil
        }
    }

    /// Processes dense per-pixel face buffer and outputs the refined occlusion-aware visibility mask.
    func processDense(orig: [Float],
                      gen: inout [Float],
                      baseMask: [Float],
                      outMask: inout [Float],
                      size: Int,
                      colorMatch: Bool,
                      sharpenAmount: Float,
                      grainAmount: Float,
                      hairProtect: Bool,
                      occlusionShield: Bool,
                      expressionRelief: Bool = true,
                      expression: FaceExpressionMetrics = .neutral,
                      motionBlur: SIMD2<Float> = .zero,
                      vfxRealism: Bool = true,
                      faceWidthScale: Float = 1.0,
                      faceHeightScale: Float = 1.0,
                      yawDeg: Double = 0.0) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3, baseMask.count == plane else { return }
        if outMask.count != plane { outMask = baseMask }

        guard let dev = device, let q = queue, let postPipeline = postPSO else {
            // Safe CPU fallback (Simulator or no Metal)
            outMask = baseMask
            if colorMatch {
                ImageOps.matchColor(orig: orig, gen: &gen, mask: baseMask, size: size)
            }
            if sharpenAmount > 0.01 {
                ImageOps.sharpenFace(&gen, size: size, amount: sharpenAmount * 0.5)
            }
            return
        }

        let (oMean, oStd, gMean, gStd, yccMean) = Self.computeRobustSkinStats(
            orig: orig, gen: gen, mask: baseMask, size: size
        )
        var params = FacePostParamsSwift(
            size: UInt32(size),
            sharpenAmount: sharpenAmount,
            grainAmount: grainAmount,
            colorMatchEnabled: colorMatch ? 1.0 : 0.0,
            hairProtectEnabled: hairProtect ? 1.0 : 0.0,
            occlusionEnabled: occlusionShield ? 1.0 : 0.0,
            shadingMatchAmount: 0.24,
            expressionReliefEnabled: expressionRelief ? 1.0 : 0.0,
            smileIntensity: expression.smileIntensity,
            mouthOpenRatio: expression.mouthOpenRatio,
            eyeOpenRatio: expression.eyeOpenRatio,
            browLift: expression.browLift,
            motionBlurX: motionBlur.x,
            motionBlurY: motionBlur.y,
            vfxRealismEnabled: vfxRealism ? 1.0 : 0.0,
            yawNorm: Float(min(max(yawDeg / 60.0, -1.35), 1.35)),
            leftBrowDeltaY: expression.leftBrowDeltaY,
            rightBrowDeltaY: expression.rightBrowDeltaY,
            faceWidthScale: faceWidthScale,
            faceHeightScale: faceHeightScale,
            origLabMean: oMean,
            origLabStd: oStd,
            genLabMean: gMean,
            genLabStd: gStd,
            skinYCbCrMean: yccMean
        )

        let byteLen = plane * 3 * MemoryLayout<Float>.stride
        let maskLen = plane * MemoryLayout<Float>.stride

        guard let origBuf = dev.makeBuffer(bytes: orig, length: byteLen, options: .storageModeShared),
              let genBuf = dev.makeBuffer(bytes: gen, length: byteLen, options: .storageModeShared),
              let warpedGenBuf = dev.makeBuffer(length: byteLen, options: .storageModeShared),
              let baseMaskBuf = dev.makeBuffer(bytes: baseMask, length: maskLen, options: .storageModeShared),
              let rawVisBuf = dev.makeBuffer(length: maskLen, options: .storageModeShared),
              let smoothVisBuf = dev.makeBuffer(length: maskLen, options: .storageModeShared),
              let outBuf = dev.makeBuffer(length: byteLen, options: .storageModeShared),
              let cmd = q.makeCommandBuffer() else {
            outMask = baseMask
            return
        }

        let grid = MTLSize(width: size, height: size, depth: 1)

        // Stage 1: Per-Pixel Occlusion Scanner
        var activeMaskBuf: MTLBuffer = baseMaskBuf
        if let occPipeline = occlusionPSO, let enc = cmd.makeComputeCommandEncoder() {
            enc.setComputePipelineState(occPipeline)
            enc.setBuffer(origBuf, offset: 0, index: 0)
            enc.setBuffer(genBuf, offset: 0, index: 1)
            enc.setBuffer(baseMaskBuf, offset: 0, index: 2)
            enc.setBuffer(rawVisBuf, offset: 0, index: 3)
            enc.setBytes(&params, length: MemoryLayout<FacePostParamsSwift>.stride, index: 4)
            let w = occPipeline.threadExecutionWidth
            let h = max(1, occPipeline.maxTotalThreadsPerThreadgroup / w)
            enc.dispatchThreads(grid, threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
            enc.endEncoding()
            activeMaskBuf = rawVisBuf
        }

        // Stage 2: Edge-Preserving Joint-Bilateral Mask Smoothing
        if let smPipeline = smoothMaskPSO, let enc = cmd.makeComputeCommandEncoder() {
            enc.setComputePipelineState(smPipeline)
            enc.setBuffer(origBuf, offset: 0, index: 0)
            enc.setBuffer(activeMaskBuf, offset: 0, index: 1)
            enc.setBuffer(smoothVisBuf, offset: 0, index: 2)
            enc.setBytes(&params, length: MemoryLayout<FacePostParamsSwift>.stride, index: 3)
            let w = smPipeline.threadExecutionWidth
            let h = max(1, smPipeline.maxTotalThreadsPerThreadgroup / w)
            enc.dispatchThreads(grid, threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
            enc.endEncoding()
            activeMaskBuf = smoothVisBuf
        }

        // Stage 2.5: Coordinate-Aligned Pre-Warp (Width/Height Proportion + Eyebrow Lock) before Denoise/CAS
        var postInputGenBuf: MTLBuffer = genBuf
        if let wPipeline = warpPSO, let enc = cmd.makeComputeCommandEncoder() {
            enc.setComputePipelineState(wPipeline)
            enc.setBuffer(genBuf, offset: 0, index: 0)
            enc.setBuffer(activeMaskBuf, offset: 0, index: 1)
            enc.setBuffer(warpedGenBuf, offset: 0, index: 2)
            enc.setBytes(&params, length: MemoryLayout<FacePostParamsSwift>.stride, index: 3)
            let w = wPipeline.threadExecutionWidth
            let h = max(1, wPipeline.maxTotalThreadsPerThreadgroup / w)
            enc.dispatchThreads(grid, threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
            enc.endEncoding()
            postInputGenBuf = warpedGenBuf
        }

        // Stage 3: CIE LAB Color + Directional Shading + CAS Sharpen + Film Grain (100% aligned taps!)
        if let enc = cmd.makeComputeCommandEncoder() {
            enc.setComputePipelineState(postPipeline)
            enc.setBuffer(origBuf, offset: 0, index: 0)
            enc.setBuffer(postInputGenBuf, offset: 0, index: 1)
            enc.setBuffer(activeMaskBuf, offset: 0, index: 2)
            enc.setBuffer(outBuf, offset: 0, index: 3)
            enc.setBytes(&params, length: MemoryLayout<FacePostParamsSwift>.stride, index: 4)
            let w = postPipeline.threadExecutionWidth
            let h = max(1, postPipeline.maxTotalThreadsPerThreadgroup / w)
            enc.dispatchThreads(grid, threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
            enc.endEncoding()
        }

        cmd.commit()
        cmd.waitUntilCompleted()

        let outPtr = outBuf.contents().bindMemory(to: Float.self, capacity: plane * 3)
        gen.withUnsafeMutableBufferPointer { dst in
            dst.baseAddress?.update(from: outPtr, count: plane * 3)
        }
        let maskPtr = activeMaskBuf.contents().bindMemory(to: Float.self, capacity: plane)
        outMask.withUnsafeMutableBufferPointer { dst in
            dst.baseAddress?.update(from: maskPtr, count: plane)
        }
    }

    private static func rgbToLab(_ r: Float, _ g: Float, _ b: Float) -> SIMD3<Float> {
        let lr = pow(min(max(r, 0), 1), 2.2)
        let lg = pow(min(max(g, 0), 1), 2.2)
        let lb = pow(min(max(b, 0), 1), 2.2)
        let x = (lr * 0.4124564 + lg * 0.3575761 + lb * 0.1804375) / 0.95047
        let y = (lr * 0.2126729 + lg * 0.7151522 + lb * 0.0721750)
        let z = (lr * 0.0193339 + lg * 0.1191920 + lb * 0.9503041) / 1.08883
        func f(_ t: Float) -> Float { t > 0.008856 ? pow(t, 1.0 / 3.0) : (7.787 * t + 16.0 / 116.0) }
        let fx = f(x), fy = f(y), fz = f(z)
        return SIMD3<Float>(116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
    }

    private static func rgbToYCbCr(_ r: Float, _ g: Float, _ b: Float) -> SIMD3<Float> {
        let y  =  0.299 * r + 0.587 * g + 0.114 * b
        let cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
        let cr =  0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
        return SIMD3<Float>(y, cb, cr)
    }

    /// Computes robust skin color stats by filtering out obvious non-skin pixels (masks, sunglasses, hair)
    /// so color matching stays true to the exposed skin even when half the face is occluded.
    private static func computeRobustSkinStats(orig: [Float], gen: [Float], mask: [Float], size: Int)
        -> (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) {
        let plane = size * size
        let step = max(2, size / 64)
        var oSum = SIMD3<Float>(0, 0, 0), oSq = SIMD3<Float>(0, 0, 0)
        var gSum = SIMD3<Float>(0, 0, 0), gSq = SIMD3<Float>(0, 0, 0)
        var yccSum = SIMD3<Float>(0, 0, 0)
        var n: Float = 0

        // Pass 1: filter to plausible human skin chrominance (universal across all skin tones)
        for y in stride(from: 0, to: size, by: step) {
            for x in stride(from: 0, to: size, by: step) {
                let i = y * size + x
                if mask[i] <= 0.72 { continue }
                let r = orig[i], g = orig[plane + i], b = orig[2 * plane + i]
                let ycc = rgbToYCbCr(r, g, b)
                // Broad skin-tone range in YCbCr [0..1]: excludes blue/green/white/black masks & dark lenses
                guard ycc.x > 0.14 && ycc.x < 0.94 &&
                      ycc.y > 0.28 && ycc.y < 0.53 &&
                      ycc.z > 0.51 && ycc.z < 0.72 else { continue }
                let ol = rgbToLab(r, g, b)
                let gl = rgbToLab(gen[i], gen[plane + i], gen[2 * plane + i])
                oSum += ol; oSq += ol * ol
                gSum += gl; gSq += gl * gl
                yccSum += ycc
                n += 1
            }
        }

        // Fallback if extreme lighting shifts skin outside YCbCr bounds
        if n < 24 {
            oSum = .zero; oSq = .zero; gSum = .zero; gSq = .zero; yccSum = .zero; n = 0
            for y in stride(from: 0, to: size, by: step) {
                for x in stride(from: 0, to: size, by: step) {
                    let i = y * size + x
                    if mask[i] <= 0.72 { continue }
                    let r = orig[i], g = orig[plane + i], b = orig[2 * plane + i]
                    let ol = rgbToLab(r, g, b)
                    let gl = rgbToLab(gen[i], gen[plane + i], gen[2 * plane + i])
                    oSum += ol; oSq += ol * ol
                    gSum += gl; gSq += gl * gl
                    yccSum += rgbToYCbCr(r, g, b)
                    n += 1
                }
            }
        }

        guard n > 12 else {
            return (SIMD3<Float>(55, 8, 14), SIMD3<Float>(12, 8, 8),
                    SIMD3<Float>(55, 8, 14), SIMD3<Float>(12, 8, 8),
                    SIMD3<Float>(0.55, 0.44, 0.58))
        }
        let om = oSum / n
        let gm = gSum / n
        let yccm = yccSum / n
        let os = SIMD3<Float>(
            sqrt(max(oSq.x / n - om.x * om.x, 1e-4)),
            sqrt(max(oSq.y / n - om.y * om.y, 1e-4)),
            sqrt(max(oSq.z / n - om.z * om.z, 1e-4))
        )
        let gs = SIMD3<Float>(
            sqrt(max(gSq.x / n - gm.x * gm.x, 1e-4)),
            sqrt(max(gSq.y / n - gm.y * gm.y, 1e-4)),
            sqrt(max(gSq.z / n - gm.z * gm.z, 1e-4))
        )
        return (om, os, gm, gs, yccm)
    }
}
