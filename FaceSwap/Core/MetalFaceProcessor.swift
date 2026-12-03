import Foundation
import Metal
import simd

private struct FacePostParamsSwift {
    var size: UInt32
    var sharpenAmount: Float
    var grainAmount: Float
    var colorMatchEnabled: Float
    var hairProtectEnabled: Float
    var origLabMean: SIMD3<Float>
    var origLabStd: SIMD3<Float>
    var genLabMean: SIMD3<Float>
    var genLabStd: SIMD3<Float>
}

/// Runs GPU Compute Shaders from FaceSwapKernels.metal (CIE LAB color match, CAS sharpen, grain, hair protection).
final class MetalFaceProcessor {
    private let device: MTLDevice?
    private let queue: MTLCommandQueue?
    private let pipeline: MTLComputePipelineState?

    init() {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let q = dev.makeCommandQueue(),
              let lib = dev.makeDefaultLibrary(),
              let fn = lib.makeFunction(name: "facePostProcessKernel"),
              let pso = try? dev.makeComputePipelineState(function: fn) else {
            self.device = nil
            self.queue = nil
            self.pipeline = nil
            return
        }
        self.device = dev
        self.queue = q
        self.pipeline = pso
    }

    func process(orig: [Float],
                 gen: inout [Float],
                 mask: [Float],
                 size: Int,
                 colorMatch: Bool,
                 sharpenAmount: Float,
                 grainAmount: Float,
                 hairProtect: Bool) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3, mask.count == plane else { return }

        guard let dev = device, let q = queue, let pso = pipeline else {
            // Safe CPU fallback (Simulator or no Metal)
            if colorMatch {
                ImageOps.matchColor(orig: orig, gen: &gen, mask: mask, size: size)
            }
            if sharpenAmount > 0.01 {
                ImageOps.sharpenFace(&gen, size: size, amount: sharpenAmount * 0.5)
            }
            return
        }

        let (oMean, oStd, gMean, gStd) = Self.computeLabStats(orig: orig, gen: gen, mask: mask, size: size)
        var params = FacePostParamsSwift(
            size: UInt32(size),
            sharpenAmount: sharpenAmount,
            grainAmount: grainAmount,
            colorMatchEnabled: colorMatch ? 1.0 : 0.0,
            hairProtectEnabled: hairProtect ? 1.0 : 0.0,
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
              let outBuf = dev.makeBuffer(length: byteLen, options: .storageModeShared),
              let cmd = q.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            return
        }

        enc.setComputePipelineState(pso)
        enc.setBuffer(origBuf, offset: 0, index: 0)
        enc.setBuffer(genBuf, offset: 0, index: 1)
        enc.setBuffer(maskBuf, offset: 0, index: 2)
        enc.setBuffer(outBuf, offset: 0, index: 3)
        enc.setBytes(&params, length: MemoryLayout<FacePostParamsSwift>.stride, index: 4)

        let w = pso.threadExecutionWidth
        let h = max(1, pso.maxTotalThreadsPerThreadgroup / w)
        let tg = MTLSize(width: w, height: h, depth: 1)
        let grid = MTLSize(width: size, height: size, depth: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let ptr = outBuf.contents().bindMemory(to: Float.self, capacity: plane * 3)
        gen.withUnsafeMutableBufferPointer { dst in
            dst.baseAddress?.update(from: ptr, count: plane * 3)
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

    private static func computeLabStats(orig: [Float], gen: [Float], mask: [Float], size: Int)
        -> (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) {
        let plane = size * size
        var oSum = SIMD3<Float>(0, 0, 0), oSq = SIMD3<Float>(0, 0, 0)
        var gSum = SIMD3<Float>(0, 0, 0), gSq = SIMD3<Float>(0, 0, 0)
        var n: Float = 0
        // Stride by 2 for ultra-fast stats
        for y in stride(from: 0, to: size, by: 2) {
            for x in stride(from: 0, to: size, by: 2) {
                let i = y * size + x
                if mask[i] <= 0.55 { continue }
                let ol = rgbToLab(orig[i], orig[plane + i], orig[2 * plane + i])
                let gl = rgbToLab(gen[i], gen[plane + i], gen[2 * plane + i])
                oSum += ol; oSq += ol * ol
                gSum += gl; gSq += gl * gl
                n += 1
            }
        }
        guard n > 16 else {
            return (SIMD3<Float>(50, 0, 0), SIMD3<Float>(10, 10, 10), SIMD3<Float>(50, 0, 0), SIMD3<Float>(10, 10, 10))
        }
        let om = oSum / n
        let gm = gSum / n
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
        return (om, os, gm, gs)
    }
}
