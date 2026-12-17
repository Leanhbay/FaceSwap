import Foundation
import CoreGraphics

/// Full Native iOS Cinema VFX Compositing Engine (v9.0):
/// Implements optical physics, covariance color transfer, specular relighting, gaze alignment,
/// glasses reflection recovery, layered makeup, per-part grading, and differencing mask — 0 MB extra models!
enum CinemaVFXEngine {

    // MARK: - [04] DeepFaceLab MKL 3x3 Covariance Color Transfer (Monge-Kantorovich Linearization)

    /// Matches the FULL 3x3 RGB covariance matrix between `orig` and `gen` inside unoccluded skin (`mask > 0.55`).
    /// Dramatically outperforms independent-channel CIE LAB under neon, sunset, or colored stage lighting!
    static func applyMKLColorTransfer(orig: [Float], gen: inout [Float], mask: [Float], size: Int, blend: Float = 0.85) {
        let plane = size * size
        guard blend > 0.01, orig.count == plane * 3, gen.count == plane * 3, mask.count == plane else { return }

        var oMean = [Double](repeating: 0, count: 3)
        var gMean = [Double](repeating: 0, count: 3)
        var n = 0.0
        let step = max(2, size / 64)

        for y in stride(from: 0, to: size, by: step) {
            let row = y * size
            for x in stride(from: 0, to: size, by: step) {
                let i = row + x
                if mask[i] <= 0.55 { continue }
                let or0 = Double(orig[i]), og0 = Double(orig[plane + i]), ob0 = Double(orig[2 * plane + i])
                let gr0 = Double(gen[i]),  gg0 = Double(gen[plane + i]),  gb0 = Double(gen[2 * plane + i])
                let ol = 0.299 * or0 + 0.587 * og0 + 0.114 * ob0
                let gl = 0.299 * gr0 + 0.587 * gg0 + 0.114 * gb0
                if ol < 0.08 || ol > 0.94 || gl < 0.08 || gl > 0.94 { continue }
                oMean[0] += or0; oMean[1] += og0; oMean[2] += ob0
                gMean[0] += gr0; gMean[1] += gg0; gMean[2] += gb0
                n += 1.0
            }
        }
        guard n > 20 else { return }
        for c in 0..<3 { oMean[c] /= n; gMean[c] /= n }

        // Compute 3x3 covariance matrices covA (gen) and covB (orig)
        var covA = [[Double]](repeating: [Double](repeating: 0, count: 3), count: 3)
        var covB = [[Double]](repeating: [Double](repeating: 0, count: 3), count: 3)
        for y in stride(from: 0, to: size, by: step) {
            let row = y * size
            for x in stride(from: 0, to: size, by: step) {
                let i = row + x
                if mask[i] <= 0.55 { continue }
                let or0 = Double(orig[i]), og0 = Double(orig[plane + i]), ob0 = Double(orig[2 * plane + i])
                let gr0 = Double(gen[i]),  gg0 = Double(gen[plane + i]),  gb0 = Double(gen[2 * plane + i])
                let ol = 0.299 * or0 + 0.587 * og0 + 0.114 * ob0
                let gl = 0.299 * gr0 + 0.587 * gg0 + 0.114 * gb0
                if ol < 0.08 || ol > 0.94 || gl < 0.08 || gl > 0.94 { continue }
                let o = [or0 - oMean[0], og0 - oMean[1], ob0 - oMean[2]]
                let g = [gr0 - gMean[0], gg0 - gMean[1], gb0 - gMean[2]]
                for r in 0..<3 {
                    for c in 0..<3 {
                        covA[r][c] += g[r] * g[c]
                        covB[r][c] += o[r] * o[c]
                    }
                }
            }
        }
        // v10.3: Proper Tikhonov regularization (8e-3) prevents collinear skin RGB from exploding into neon magenta/yellow/blue!
        let eps = 8e-3
        for r in 0..<3 {
            for c in 0..<3 {
                covA[r][c] = covA[r][c] / n + (r == c ? eps : 0)
                covB[r][c] = covB[r][c] / n + (r == c ? eps : 0)
            }
        }

        // MKL linear transform T = A^(-1/2) * (A^(1/2) * B * A^(1/2))^(1/2) * A^(-1/2)
        let (aSqrt, aInvSqrt) = sym3x3SqrtAndInvSqrt(covA)
        let mid = mul3x3(mul3x3(aSqrt, covB), aSqrt)
        let (midSqrt, _) = sym3x3SqrtAndInvSqrt(mid)
        var T = mul3x3(mul3x3(aInvSqrt, midSqrt), aInvSqrt)

        // Hard safety clamp on T so cross-channel color bleed is mathematically impossible
        for r in 0..<3 {
            for c in 0..<3 {
                if !T[r][c].isFinite { T[r][c] = (r == c) ? 1.0 : 0.0 }
                else if r == c { T[r][c] = min(max(T[r][c], 0.72), 1.32) }
                else { T[r][c] = min(max(T[r][c], -0.22), 0.22) }
            }
        }

        // v19.2 Max-Speed: Multi-core apply with gentle per-channel shift cap (+-0.14)
        let w = Double(min(max(blend, 0), 1))
        let t00 = T[0][0], t01 = T[0][1], t02 = T[0][2]
        let t10 = T[1][0], t11 = T[1][1], t12 = T[1][2]
        let t20 = T[2][0], t21 = T[2][1], t22 = T[2][2]
        let gm0 = gMean[0], gm1 = gMean[1], gm2 = gMean[2]
        let om0 = oMean[0], om1 = oMean[1], om2 = oMean[2]
        mask.withUnsafeBufferPointer { mBuf in
            gen.withUnsafeMutableBufferPointer { gBuf in
                guard let mp = mBuf.baseAddress, let gp = gBuf.baseAddress else { return }
                DispatchQueue.concurrentPerform(iterations: size) { y in
                    let row = y * size
                    for x in 0..<size {
                        let i = row + x
                        let m = Double(mp[i])
                        if m <= 0.004 { continue }
                        let effW = w * m
                        let curR = Double(gp[i]), curG = Double(gp[plane + i]), curB = Double(gp[2 * plane + i])
                        let g0 = curR - gm0, g1 = curG - gm1, g2 = curB - gm2
                        let nr = t00 * g0 + t01 * g1 + t02 * g2 + om0
                        let ng = t10 * g0 + t11 * g1 + t12 * g2 + om1
                        let nb = t20 * g0 + t21 * g1 + t22 * g2 + om2
                        if nr.isFinite && ng.isFinite && nb.isFinite {
                            let dR = min(max((nr - curR) * effW, -0.14), 0.14)
                            let dG = min(max((ng - curG) * effW, -0.14), 0.14)
                            let dB = min(max((nb - curB) * effW, -0.14), 0.14)
                            gp[i]             = Float(min(max(curR + dR, 0), 1))
                            gp[plane + i]     = Float(min(max(curG + dG, 0), 1))
                            gp[2 * plane + i] = Float(min(max(curB + dB, 0), 1))
                        }
                    }
                }
            }
        }
    }

    // MARK: - [06] Physics-Guided 2.5D Relighting & Hard Cast-Shadow / Specular Transfer

    /// Transfers directional cast shadows (nose/hair shadows) and Cook-Torrance specular oil highlights
    /// from the real target face onto the swapped face.
    /// v9.9 SwitchLight / OLAT Physics-Driven Relighting:
    /// Decomposes lighting via a 3D facial hemisphere normal map `(nx, ny, nz)` + Order-2 Spherical Harmonics
    /// (directional key/fill/rim light transfer) + local cast-shadow ratio + Cook-Torrance specular oil highlights!
    static func applyPhysicsRelighting(orig: [Float], gen: inout [Float], mask: [Float], size: Int, strength: Float = 0.45) {
        let plane = size * size
        guard strength > 0.01, orig.count == plane * 3, gen.count == plane * 3 else { return }

        var oLuma = [Float](repeating: 0, count: plane)
        var gLuma = [Float](repeating: 0, count: plane)
        for i in 0..<plane {
            oLuma[i] = 0.299 * orig[i] + 0.587 * orig[plane + i] + 0.114 * orig[2 * plane + i]
            gLuma[i] = 0.299 * gen[i]  + 0.587 * gen[plane + i]  + 0.114 * gen[2 * plane + i]
        }

        let rad = max(4, size / 24)
        var oSmooth = [Float]()
        var gSmooth = [Float]()
        DispatchQueue.concurrentPerform(iterations: 2) { idx in
            if idx == 0 {
                oSmooth = FaceFusionMasker.boxBlurMask(oLuma, size: size, radius: rad)
            } else {
                gSmooth = FaceFusionMasker.boxBlurMask(gLuma, size: size, radius: rad)
            }
        }

        // Fit 4-basis Spherical Harmonics (ambient + X/Y/Z directional light) over 3D facial hemisphere normals
        var shO = [Float](repeating: 0, count: 4)
        var shG = [Float](repeating: 0, count: 4)
        var shNorm = [Float](repeating: 1e-4, count: 4)
        let invS = 1.0 / Float(size)
        for y in stride(from: 8, to: size - 8, by: 2) {
            let yn = (Float(y) * invS - 0.50) * 2.0
            let row = y * size
            for x in stride(from: 8, to: size - 8, by: 2) {
                let i = row + x
                let w = mask[i]
                if w < 0.35 { continue }
                let xn = (Float(x) * invS - 0.50) * 2.0
                let r2 = min(0.95, xn * xn + yn * yn)
                let nz = sqrt(max(0.05, 1.0 - r2))
                let basis: [Float] = [1.0, xn, yn, nz]
                let ol = oSmooth[i], gl = gSmooth[i]
                for b in 0..<4 {
                    let bw = basis[b] * w
                    shO[b] += ol * bw
                    shG[b] += gl * bw
                    shNorm[b] += basis[b] * bw
                }
            }
        }
        var shDiff = [Float](repeating: 0, count: 4)
        for b in 0..<4 {
            shDiff[b] = min(max((shO[b] - shG[b]) / shNorm[b], -0.22), 0.22)
        }

        let sd0 = shDiff[0] * 0.25, sd1 = shDiff[1], sd2 = shDiff[2], sd3 = shDiff[3]
        let str55 = strength * 0.55, str60 = strength * 0.60
        mask.withUnsafeBufferPointer { mBuf in
            oSmooth.withUnsafeBufferPointer { osBuf in
                gSmooth.withUnsafeBufferPointer { gsBuf in
                    oLuma.withUnsafeBufferPointer { olBuf in
                        gen.withUnsafeMutableBufferPointer { gBuf in
                            guard let mp = mBuf.baseAddress, let osp = osBuf.baseAddress,
                                  let gsp = gsBuf.baseAddress, let olp = olBuf.baseAddress,
                                  let gp = gBuf.baseAddress else { return }
                            DispatchQueue.concurrentPerform(iterations: size) { y in
                                let yFrac = Float(y) * invS
                                let yn = (yFrac - 0.50) * 2.0
                                let inEyeLidBand = (yFrac >= 0.27 && yFrac <= 0.50)
                                let row = y * size
                                for x in 0..<size {
                                    let i = row + x
                                    let m = mp[i]
                                    if m <= 0.18 { continue }
                                    let xn = (Float(x) * invS - 0.50) * 2.0
                                    let r2 = min(0.95, xn * xn + yn * yn)
                                    let nz = sqrt(max(0.05, 1.0 - r2))

                                    let xFrac = Float(x) * invS
                                    let inNoseZone = (yFrac >= 0.48 && yFrac <= 0.68 && xFrac >= 0.37 && xFrac <= 0.63)
                                    let shDelta = (sd0 + sd1 * xn + sd2 * yn + sd3 * (nz - 0.65)) * (str55 * m)
                                    // v19.6 Anti-Nose-Flicker: tighten ratio & damp specular highlight on nose bridge so nose NEVER flashes white!
                                    // [v22.1] Anti-Hair-Halo Guard: oSmooth blurs dark hair 21px inward across temple/cheek/jaw!
                                    // Fade shadeGain strictly inside solid skin (m > 0.80) and clamp darkening >= 0.92 so it NEVER paints a dark rim!
                                    let rimSafe = min(1.0, max(0.0, (m - 0.55) / 0.35))
                                    let rawRatio = (osp[i] + 0.08) / (gsp[i] + 0.08)
                                    let safeMin: Float = (olp[i] > 0.34) ? 0.92 : 0.86
                                    let ratio = inNoseZone ? min(max(rawRatio, 0.90), 1.14) : min(max(rawRatio, safeMin), 1.18)
                                    let shadeGain = 1.0 + (ratio - 1.0) * ((inNoseZone ? str60 * 0.45 : str60) * m * rimSafe)

                                    let oSpec: Float
                                    let specScale: Float
                                    if inEyeLidBand {
                                        oSpec = 0.0; specScale = 0.0
                                    } else if inNoseZone {
                                        oSpec = min(0.05, max(0.0, olp[i] - osp[i] - 0.12))
                                        specScale = str60 * 0.22
                                    } else {
                                        oSpec = max(0.0, olp[i] - osp[i] - 0.09)
                                        specScale = str60
                                    }
                                    let oneMinusNz = max(0.0, 1.0 - nz)
                                    let fresnel = (oneMinusNz * oneMinusNz) * 0.25 + 0.75
                                    let specAdd = oSpec * fresnel * (specScale * m)
                                    let add = shDelta + specAdd

                                    gp[i]             = min(max(gp[i]             * shadeGain + add, 0), 1)
                                    gp[plane + i]     = min(max(gp[plane + i]     * shadeGain + add, 0), 1)
                                    gp[2 * plane + i] = min(max(gp[2 * plane + i] * shadeGain + add, 0), 1)
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - [v9.9] GaussianAvatars-Inspired 3D Micro-Feature Lock (Eye Catchlights + Teeth + 3D Nose Bridge)

    /// Preserves 3D reflective eye catchlights, crisp upper/lower teeth structure when smiling/talking,
    /// and 3D nose-bridge depth shading proportional to head yaw so features never look flat at side angles!
    static func apply3DMicroFeatureLock(orig: [Float],
                                        gen: inout [Float],
                                        mask: [Float],
                                        size: Int,
                                        yawDeg: Double,
                                        eyeOpenRatio: Float,
                                        mouthOpenRatio: Float) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3, mask.count == plane else { return }
        let invS = 1.0 / Float(size)

        // 1. 3D Dual-Eye Specular Catchlight Preservation (only when eyes are open)
        if eyeOpenRatio > 0.35 {
            let eyeGate = min(1.0, (eyeOpenRatio - 0.35) / 0.25)
            let y0 = Int(Float(size) * 0.34), y1 = min(size, Int(Float(size) * 0.46))
            let x0 = Int(Float(size) * 0.24), x1 = min(size, Int(Float(size) * 0.76))
            for y in y0..<y1 {
                let yn = Float(y) * invS
                let row = y * size
                for x in x0..<x1 {
                    let xn = Float(x) * invS
                    let dLE = hypot((xn - 0.362) / 0.075, (yn - 0.404) / 0.042)
                    let dRE = hypot((xn - 0.637) / 0.075, (yn - 0.402) / 0.042)
                    if dLE >= 1.0 && dRE >= 1.0 { continue }
                    let i = row + x
                    let r = orig[i], g = orig[plane + i], b = orig[2 * plane + i]
                    let oLuma = 0.299 * r + 0.587 * g + 0.114 * b
                    let gLuma = 0.299 * gen[i] + 0.587 * gen[plane + i] + 0.114 * gen[2 * plane + i]
                    // Sharp bright cornea reflection
                    if oLuma > 0.76 && oLuma > gLuma + 0.06 {
                        let w = min(0.88, (oLuma - 0.74) / 0.22) * eyeGate
                        gen[i]             = gen[i]             * (1 - w) + r * w
                        gen[plane + i]     = gen[plane + i]     * (1 - w) + g * w
                        gen[2 * plane + i] = gen[2 * plane + i] * (1 - w) + b * w
                    }
                }
            }
        }

        // 2. [v21.9] Teeth restoration is handled strictly by inner-lip-polygon-gated restoreNaturalMouthInterior;
        // skipping raw orig luma bleed here prevents lip-edge blur & noise.
        if false && mouthOpenRatio > 0.16 {
            let mGate = min(1.0, (mouthOpenRatio - 0.16) / 0.25)
            let y0 = Int(Float(size) * 0.68), y1 = min(size, Int(Float(size) * 0.84))
            let x0 = Int(Float(size) * 0.34), x1 = min(size, Int(Float(size) * 0.66))
            for y in y0..<y1 {
                let row = y * size
                for x in x0..<x1 {
                    let i = row + x
                    let r = orig[i], g = orig[plane + i], b = orig[2 * plane + i]
                    let luma = 0.299 * r + 0.587 * g + 0.114 * b
                    let maxC = max(r, max(g, b)), minC = min(r, min(g, b))
                    let sat = maxC > 1e-4 ? (maxC - minC) / maxC : 0
                    if luma > 0.42 && sat < 0.26 {
                        let w = min(0.65, (luma - 0.40) / 0.30) * mGate * mask[i]
                        gen[i]             = gen[i]             * (1 - w) + r * w
                        gen[plane + i]     = gen[plane + i]     * (1 - w) + g * w
                        gen[2 * plane + i] = gen[2 * plane + i] * (1 - w) + b * w
                    }
                }
            }
        }

        // 3. 3D Nose-Bridge Depth Shading proportional to head yaw (prevents flat 2D nose on 30-60 deg turns!)
        let absYaw = abs(yawDeg)
        if absYaw > 16.0 {
            let yawW = Float(min(1.0, (absYaw - 16.0) / 34.0)) * 0.22
            let y0 = Int(Float(size) * 0.38), y1 = min(size, Int(Float(size) * 0.63))
            let x0 = Int(Float(size) * 0.40), x1 = min(size, Int(Float(size) * 0.60))
            for y in y0..<y1 {
                let yn = Float(y) * invS
                let vy = 1.0 - abs(yn - 0.505) / 0.125
                if vy <= 0 { continue }
                let row = y * size
                for x in x0..<x1 {
                    let xn = Float(x) * invS
                    let vx = 1.0 - abs(xn - 0.50) / 0.10
                    if vx <= 0 { continue }
                    let i = row + x
                    let oL = 0.299 * orig[i] + 0.587 * orig[plane + i] + 0.114 * orig[2 * plane + i]
                    let gL = 0.299 * gen[i]  + 0.587 * gen[plane + i]  + 0.114 * gen[2 * plane + i]
                    let delta = min(max((oL - gL) * yawW * vx * vy * mask[i], -0.07), 0.07)
                    gen[i]             = min(max(gen[i]             + delta, 0), 1)
                    gen[plane + i]     = min(max(gen[plane + i]     + delta, 0), 1)
                    gen[2 * plane + i] = min(max(gen[2 * plane + i] + delta, 0), 1)
                }
            }
        }
    }

    // MARK: - [01] Optical Shutter Motion Blur Matching

    /// Applies directional motion blur along the actor's head velocity `(vx, vy)` (in aligned face pixels/frame)
    /// so fast head turns NEVER look unnaturally frozen compared to motion-blurred hair & neck!
    static func applyMotionBlurMatch(gen: inout [Float], size: Int, vx: Float, vy: Float, strength: Float = 0.70) {
        let speed = hypot(vx, vy)
        guard speed > 1.8, strength > 0.01, gen.count == size * size * 3 else { return }
        let blurLen = min(9.0, speed * 0.45 * strength)
        let taps = max(3, min(9, Int(blurLen.rounded()) | 1))
        let half = taps / 2
        let dx = (vx / speed) * (blurLen / Float(taps))
        let dy = (vy / speed) * (blurLen / Float(taps))
        let plane = size * size
        let src = gen
        let invTaps = 1.0 / Float(taps)

        // [v24.11] Exempt crisp eye/eyelash band (yn 0.29..0.49, xn 0.18..0.82) from directional shutter blur
        // so individual eyelashes stay 100% razor-sharp during head motion & blinks!
        let invS = 1.0 / Float(size)
        for y in 0..<size {
            let yn = Float(y) * invS
            let eyeY = (yn >= 0.27 && yn <= 0.51)
                ? min(min((yn - 0.27) / 0.03, (0.51 - yn) / 0.03), 1.0)
                : 0.0
            let row = y * size
            for x in 0..<size {
                let di = row + x
                var blurW: Float = 1.0
                if eyeY > 0.0 {
                    let xn = Float(x) * invS
                    if xn >= 0.16 && xn <= 0.84 {
                        let eyeX = min(min((xn - 0.16) / 0.03, (0.84 - xn) / 0.03), 1.0)
                        blurW = 1.0 - min(eyeY, eyeX)
                    }
                }
                if blurW <= 0.01 { continue }
                var sr: Float = 0, sg: Float = 0, sb: Float = 0
                for k in -half...half {
                    let sx = min(max(Int((Float(x) + dx * Float(k)).rounded()), 0), size - 1)
                    let sy = min(max(Int((Float(y) + dy * Float(k)).rounded()), 0), size - 1)
                    let si = sy * size + sx
                    sr += src[si]; sg += src[plane + si]; sb += src[2 * plane + si]
                }
                let invB = 1.0 - blurW
                gen[di]             = src[di]             * invB + (sr * invTaps) * blurW
                gen[plane + di]     = src[plane + di]     * invB + (sg * invTaps) * blurW
                gen[2 * plane + di] = src[2 * plane + di] * invB + (sb * invTaps) * blurW
            }
        }
    }

    // MARK: - [02] Lens Defocus / Depth-of-Field Sharpness Matching

    /// Measures Laplacian sharpness variance on `orig` vs `gen` inside `mask > 0.5`.
    /// When the real footage is slightly soft/out-of-focus, softens `gen` to match exact optical depth-of-field!
    static func applyDefocusMatch(orig: [Float], gen: inout [Float], mask: [Float], size: Int) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3 else { return }

        func laplacianEnergy(_ buf: [Float]) -> Float {
            var sum: Float = 0, cnt: Float = 0
            let step = max(2, size / 48)
            for y in stride(from: 2, to: size - 2, by: step) {
                let row = y * size
                for x in stride(from: 2, to: size - 2, by: step) {
                    let i = row + x
                    if mask[i] <= 0.60 { continue }
                    let c = buf[plane + i]
                    let lap = abs(4 * c - buf[plane + i - 1] - buf[plane + i + 1] - buf[plane + i - size] - buf[plane + i + size])
                    sum += lap; cnt += 1
                }
            }
            return cnt > 10 ? sum / cnt : 0
        }

        let eOrig = laplacianEnergy(orig)
        let eGen = laplacianEnergy(gen)
        guard eOrig > 1e-4, eGen > eOrig * 1.45 else { return }

        let excess = min(1.0, (eGen / eOrig - 1.45) / 1.8)
        let rad = excess > 0.55 ? 2 : 1
        let blend = min(0.75, excess * 0.85)
        for c in 0..<3 {
            let off = c * plane
            let ch = Array(gen[off..<(off + plane)])
            let blurred = FaceFusionMasker.boxBlurMask(ch, size: size, radius: rad)
            for i in 0..<plane {
                gen[off + i] = ch[i] * (1 - blend) + blurred[i] * blend
            }
        }
    }

    // MARK: - [03] Reality-Referenced Spectral Re-Graining (Measured from Non-Face Neck/Background Ring)

    /// Measures real camera ISO noise sigma from the non-face border (`mask < 0.15`) and applies matching
    /// per-channel sensor grain onto the swapped face to eliminate the "beauty filter" look!
    static func applySpectralReGrain(orig: [Float], gen: inout [Float], mask: [Float], size: Int, frameSeed: Int, strength: Float = 0.65) {
        let plane = size * size
        guard strength > 0.01, orig.count == plane * 3, gen.count == plane * 3 else { return }

        var noiseSum: Float = 0, cnt: Float = 0
        let step = max(2, size / 48)
        for y in stride(from: 1, to: size - 1, by: step) {
            let row = y * size
            for x in stride(from: 1, to: size - 1, by: step) {
                let i = row + x
                if mask[i] > 0.18 { continue }
                let g = orig[plane + i]
                let avg = (orig[plane + i - 1] + orig[plane + i + 1] + orig[plane + i - size] + orig[plane + i + size]) * 0.25
                noiseSum += abs(g - avg)
                cnt += 1
            }
        }
        let sigma = cnt > 12 ? min(0.032, (noiseSum / cnt) * 1.35 * strength) : 0.005 * strength
        guard sigma > 0.0015 else { return }

        var rng = UInt64(bitPattern: Int64(frameSeed &* 2654435761)) ^ 0x9E3779B97F4A7C15
        @inline(__always)
        func nextSignedFloat() -> Float {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            let u = Float((rng >> 33) & 0x7FFFFFFF) / Float(0x7FFFFFFF)
            return (u * 2.0 - 1.0)
        }

        let invS = 1.0 / Float(size)
        for y in 0..<size {
            let yn = Float(y) * invS
            let inNoseLip = (yn >= 0.46 && yn <= 0.84)
            let row = y * size
            for x in 0..<size {
                let i = row + x
                let m = mask[i]
                if m <= 0.05 { continue }
                let xn = Float(x) * invS
                // [v21.9] Keep nose bridge, nostrils, philtrum & lips 85% cleaner so sharpen NEVER amplifies grain
                let featureAtten: Float = (inNoseLip && xn >= 0.30 && xn <= 0.70) ? 0.15 : 1.0
                let w = m * featureAtten
                let nLuma = nextSignedFloat() * sigma * w
                let nChroma = nextSignedFloat() * (sigma * 0.35 * w)
                gen[i]             = min(max(gen[i]             + nLuma + nChroma, 0), 1)
                gen[plane + i]     = min(max(gen[plane + i]     + nLuma,           0), 1)
                gen[2 * plane + i] = min(max(gen[2 * plane + i] + nLuma - nChroma, 0), 1)
            }
        }
    }

    // MARK: - [07] Eyeglasses Specular Reflection Layer Preservation

    /// Preserves bright specular reflections on transparent eyeglass lenses over the eye band (`y: 0.28..0.52`).
    static func preserveGlassesReflection(orig: [Float], gen: inout [Float], size: Int) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3 else { return }
        let y0 = Int(Float(size) * 0.26), y1 = Int(Float(size) * 0.54)
        let x0 = Int(Float(size) * 0.14), x1 = Int(Float(size) * 0.86)
        for y in y0..<y1 {
            let row = y * size
            for x in x0..<x1 {
                let i = row + x
                let r = orig[i], g = orig[plane + i], b = orig[2 * plane + i]
                let luma = 0.299 * r + 0.587 * g + 0.114 * b
                let maxC = max(r, max(g, b)), minC = min(r, min(g, b))
                let sat = maxC > 1e-4 ? (maxC - minC) / maxC : 0
                // Bright cool/neutral glass glare reflection
                if luma > 0.80 && sat < 0.20 {
                    let w = min(0.85, (luma - 0.80) / 0.18)
                    gen[i]             = gen[i]             * (1 - w) + r * w
                    gen[plane + i]     = gen[plane + i]     * (1 - w) + g * w
                    gen[2 * plane + i] = gen[2 * plane + i] * (1 - w) + b * w
                }
            }
        }
    }

    // MARK: - [08] & [09] Per-Part Color Grading (Lips/Brows) + Layered Makeup Preservation

    /// Independently adjusts lip vibrancy/warmth & optionally transfers real lip/eyelid makeup chromaticity from `orig`.
    static func applyPerPartAndMakeup(orig: [Float],
                                      gen: inout [Float],
                                      size: Int,
                                      lipSaturationBoost: Float,
                                      makeupTransfer: Float) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3 else { return }
        guard abs(lipSaturationBoost) > 0.01 || makeupTransfer > 0.01 else { return }

        let invS = 1.0 / Float(size)
        // Lip region ROI (x: 0.30..0.70, y: 0.65..0.85)
        for y in Int(Float(size) * 0.65)..<Int(Float(size) * 0.85) {
            let yn = Float(y) * invS
            let dy = (yn - 0.745) / 0.095
            let row = y * size
            for x in Int(Float(size) * 0.30)..<Int(Float(size) * 0.70) {
                let xn = Float(x) * invS
                let dx = (xn - 0.50) / 0.185
                let r2 = dx * dx + dy * dy
                if r2 >= 1.0 { continue }
                let i = row + x
                let r = gen[i], g = gen[plane + i], b = gen[2 * plane + i]
                let or0 = orig[i], og0 = orig[plane + i], ob0 = orig[2 * plane + i]
                // Lip chromaticity detector
                let isLip = min(1.0, max(0.0, ((r / max(g, 0.02)) - 1.12) / 0.25)) * pow(1.0 - r2, 1.2)
                if isLip <= 0.02 { continue }

                var nr = r, ng = g, nb = b
                // [08] Per-part lip saturation grading
                if abs(lipSaturationBoost) > 0.01 {
                    let luma = 0.299 * nr + 0.587 * ng + 0.114 * nb
                    let sGain = 1.0 + lipSaturationBoost * isLip
                    nr = luma + (nr - luma) * sGain
                    ng = luma + (ng - luma) * sGain
                    nb = luma + (nb - luma) * sGain
                }
                // [09] Layered makeup chromaticity transfer (preserves lipstick hue from target video!)
                if makeupTransfer > 0.01 {
                    let oLuma = 0.299 * or0 + 0.587 * og0 + 0.114 * ob0
                    let gLuma = 0.299 * nr  + 0.587 * ng  + 0.114 * nb
                    let mw = makeupTransfer * isLip * 0.70
                    let targetR = gLuma + (or0 - oLuma)
                    let targetG = gLuma + (og0 - oLuma)
                    let targetB = gLuma + (ob0 - oLuma)
                    nr = nr * (1 - mw) + targetR * mw
                    ng = ng * (1 - mw) + targetG * mw
                    nb = nb * (1 - mw) + targetB * mw
                }
                gen[i]             = min(max(nr, 0), 1)
                gen[plane + i]     = min(max(ng, 0), 1)
                gen[2 * plane + i] = min(max(nb, 0), 1)
            }
        }
    }

    // MARK: - [10] 3D-Aware Eye Gaze Alignment

    /// Aligns the dark pupil center inside each eye ellipse of `gen` toward the real actor's pupil in `orig`
    /// using a smooth radial sub-pixel warp (eliminates subtle gaze drift / crossed-eye feel!).
    static func applyGazeAlignment(orig: [Float], gen: inout [Float], size: Int, strength: Float = 0.60, eyeOpenRatio: Float = 1.0, leftIris: [CGPoint] = [], rightIris: [CGPoint] = [], meshLeftEye: [CGPoint] = [], meshRightEye: [CGPoint] = [], visionLeftEye: [CGPoint] = [], visionRightEye: [CGPoint] = []) {
        // [v22.1] Zero-Blink-Jump Iris Lock:
        // HyperSwap 1A Pure FP16 already preserves exact target gaze with zero cross-eye.
        // Turning gaze warp on when open and off during blink caused a 1.5-2px sideways iris snap on blink start!
        return
        let plane = size * size
        // [v21.9] Independent per-eye wink gate: if ONE eye winks/blinks, freeze gaze warp ONLY on that winking eye!
        func perEyeOpenGate(meshPts: [CGPoint], visionPts: [CGPoint]) -> Float {
            var earScore: Float? = nil
            if meshPts.count >= 16 {
                let w = Float(hypot(meshPts[8].x - meshPts[0].x, meshPts[8].y - meshPts[0].y))
                if w > Float(size) * 0.03 {
                    let d1 = Float(hypot(meshPts[12].x - meshPts[4].x, meshPts[12].y - meshPts[4].y))
                    let d2 = Float(hypot(meshPts[11].x - meshPts[5].x, meshPts[11].y - meshPts[5].y))
                    let d3 = Float(hypot(meshPts[13].x - meshPts[3].x, meshPts[13].y - meshPts[3].y))
                    let ear = (d1 + d2 + d3) / (3.0 * w)
                    // [v22.0] Early wink/blink freeze: drop gaze warp to 0 the moment eye begins closing!
                    earScore = min(1.0, max(0.0, (ear - 0.195) / 0.070))
                }
            }
            if earScore == nil && visionPts.count >= 4 {
                var minX = Float.greatestFiniteMagnitude, maxX = -Float.greatestFiniteMagnitude
                var minY = Float.greatestFiniteMagnitude, maxY = -Float.greatestFiniteMagnitude
                for p in visionPts {
                    let x = Float(p.x), y = Float(p.y)
                    if x < minX { minX = x }; if x > maxX { maxX = x }
                    if y < minY { minY = y }; if y > maxY { maxY = y }
                }
                let w = maxX - minX
                if w > Float(size) * 0.03 {
                    let earV = (maxY - minY) / w
                    earScore = min(1.0, max(0.0, (earV - 0.215) / 0.075))
                }
            }
            let globalGate = min(1.0, max(0.0, (eyeOpenRatio - 0.35) / 0.25))
            return earScore != nil ? min(globalGate, earScore!) : globalGate
        }
        let gateL = perEyeOpenGate(meshPts: meshLeftEye, visionPts: visionLeftEye)
        let gateR = perEyeOpenGate(meshPts: meshRightEye, visionPts: visionRightEye)
        guard max(gateL, gateR) * strength > 0.01, orig.count == plane * 3, gen.count == plane * 3 else { return }
        let src = gen
        let eyeCenters: [(Float, Float, CGPoint?, Float)] = [
            (0.362 * Float(size), 0.404 * Float(size), leftIris.first,  strength * gateL),
            (0.637 * Float(size), 0.402 * Float(size), rightIris.first, strength * gateR)
        ]
        let rx = Float(size) * 0.072, ry = Float(size) * 0.038

        for (ecx, ecy, irisPt, effStrength) in eyeCenters {
            if effStrength <= 0.02 { continue }
            let x0 = max(1, Int(ecx - rx)), x1 = min(size - 2, Int(ecx + rx))
            let y0 = max(1, Int(ecy - ry)), y1 = min(size - 2, Int(ecy + ry))
            guard x1 > x0, y1 > y0 else { continue }

            func darkCentroid(_ buf: [Float]) -> (Float, Float) {
                var sx: Float = 0, sy: Float = 0, sw: Float = 0
                for y in y0...y1 {
                    for x in x0...x1 {
                        let i = y * size + x
                        let luma = 0.299 * buf[i] + 0.587 * buf[plane + i] + 0.114 * buf[2 * plane + i]
                        let w = max(0, 0.35 - luma)
                        sx += Float(x) * w; sy += Float(y) * w; sw += w
                    }
                }
                return sw > 1e-3 ? (sx / sw, sy / sw) : (ecx, ecy)
            }

            // [v21.2] Spatial sanity guard: only accept irisPt if it actually lies inside THIS eye socket
            let validIris = (irisPt != nil && abs(Float(irisPt!.x) - ecx) < rx * 0.95 && abs(Float(irisPt!.y) - ecy) < ry * 1.15)
            let (ox, oy) = validIris ? (Float(irisPt!.x), Float(irisPt!.y)) : darkCentroid(orig)
            let (gx, gy) = darkCentroid(src)
            let shiftX = min(max((ox - gx) * effStrength * 0.45, -rx * 0.08), rx * 0.08)
            let shiftY = min(max((oy - gy) * effStrength * 0.45, -ry * 0.08), ry * 0.08)
            if hypot(shiftX, shiftY) < 0.35 { continue }

            for y in y0...y1 {
                let dy = (Float(y) - ecy) / ry
                for x in x0...x1 {
                    let dx = (Float(x) - ecx) / rx
                    let r2 = dx * dx + dy * dy
                    if r2 >= 1.0 { continue }
                    let falloff = pow(1.0 - r2, 1.5)
                    let sx = min(max(Float(x) - shiftX * falloff, 0), Float(size - 1))
                    let sy = min(max(Float(y) - shiftY * falloff, 0), Float(size - 1))
                    let ix0 = Int(sx), iy0 = Int(sy)
                    let ix1 = min(ix0 + 1, size - 1), iy1 = min(iy0 + 1, size - 1)
                    let ax = sx - Float(ix0), ay = sy - Float(iy0)
                    let i00 = iy0 * size + ix0, i10 = iy0 * size + ix1
                    let i01 = iy1 * size + ix0, i11 = iy1 * size + ix1
                    let di = y * size + x
                    for c in 0..<3 {
                        let off = c * plane
                        let top = src[off + i00] * (1 - ax) + src[off + i10] * ax
                        let bot = src[off + i01] * (1 - ax) + src[off + i11] * ax
                        gen[off + di] = top * (1 - ay) + bot * ay
                    }
                }
            }
        }
    }

    // MARK: - [11] VisoMaster Differencing Mask

    /// Attenuates swap mask wherever `orig` and `gen` diverge sharply near outer contours/accessories
    /// (preserves thin hair strands, nose piercings, and fine shadows missed by XSeg).
    static func applyDifferencingMask(orig: [Float], gen: [Float], mask: inout [Float], size: Int, threshold: Float = 0.42, shieldMask: [Float]? = nil) {
        let plane = size * size
        guard threshold > 0.05, orig.count == plane * 3, gen.count == plane * 3, mask.count == plane else { return }
        let shield: [Float]? = {
            guard let sm = shieldMask, !sm.isEmpty else { return nil }
            if sm.count == plane { return sm }
            let smSize = Int(sqrt(Double(sm.count)))
            return smSize * smSize == sm.count ? FaceFusionMasker.resizeMask(sm, fromSize: smSize, toSize: size) : nil
        }()
        var diffMap = [Float](repeating: 1.0, count: plane)
        let lo = threshold * 0.65
        let hi = min(0.95, threshold * 1.45)
        for i in 0..<plane {
            let sh = shield != nil ? shield![i] : 0.0
            if sh > 0.35 { continue }
            let d = (abs(orig[i] - gen[i]) + abs(orig[plane + i] - gen[plane + i]) + abs(orig[2 * plane + i] - gen[2 * plane + i])) / 3.0
            if d > lo {
                let t = min(1.0, (d - lo) / max(0.05, hi - lo))
                diffMap[i] = 1.0 - t * 0.65 * (1.0 - sh)
            }
        }
        let smooth = FaceFusionMasker.boxBlurMask(diffMap, size: size, radius: max(2, size / 80))
        for i in 0..<plane {
            mask[i] *= smooth[i]
        }
    }


    // MARK: - [v9.2] Thin-Frame Eyewear Edge Lock (Prevents thin metal glasses rims & nose bridge from fading!)

    /// Detects thin dark or metallic wire eyeglass rims and nose-bridge pads inside the eye/bridge band
    /// (excluding the eye pupils themselves) and locks `mask` down along the wire so glasses NEVER fade or break!
    static func applyThinEyewearEdgeLock(orig: [Float], gen: [Float], mask: inout [Float], size: Int) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3, mask.count == plane else { return }

        var oLuma = [Float](repeating: 0, count: plane)
        for i in 0..<plane {
            oLuma[i] = 0.299 * orig[i] + 0.587 * orig[plane + i] + 0.114 * orig[2 * plane + i]
        }

        // Local 5x5 average to isolate thin 1-3px wire rims & metallic highlights
        let rad = max(2, size / 85)
        let localBg = FaceFusionMasker.boxBlurMask(oLuma, size: size, radius: rad)

        // v9.3: Strictly exclude eyebrows (y < 0.295) & inner eye zones, and require genuine
        // eyewear-bridge/rim ridge evidence before attenuating mask so faces WITHOUT glasses NEVER flicker!
        var wireMask = [Float](repeating: 0.0, count: plane)
        let invS = 1.0 / Float(size)
        let y0 = Int(Float(size) * 0.295), y1 = min(size - 1, Int(Float(size) * 0.575))
        let x0 = Int(Float(size) * 0.08), x1 = min(size - 1, Int(Float(size) * 0.92))

        var bridgeRimHits = 0
        var bridgeRimTotal = 0

        for y in y0..<y1 {
            let yn = Float(y) * invS
            let row = y * size
            for x in x0..<x1 {
                let xn = Float(x) * invS
                // Exclude inner eye/eyelash ellipses so eyelashes & eyelids stay 100% crisp
                let dLE = hypot((xn - 0.362) / 0.092, (yn - 0.404) / 0.052)
                let dRE = hypot((xn - 0.637) / 0.092, (yn - 0.402) / 0.052)
                if dLE < 1.0 || dRE < 1.0 { continue }

                let i = row + x
                let ridge = abs(oLuma[i] - localBg[i])
                let diffOG = (abs(orig[i] - gen[i]) + abs(orig[plane + i] - gen[plane + i]) + abs(orig[2 * plane + i] - gen[2 * plane + i])) / 3.0

                // Check nose-bridge + lower-rim ring zone for real glasses frame evidence
                let inBridgeOrRim = (xn > 0.43 && xn < 0.57 && yn > 0.34 && yn < 0.47) ||
                                    (yn > 0.46 && yn < 0.56 && ((xn > 0.16 && xn < 0.46) || (xn > 0.54 && xn < 0.84)))
                if inBridgeOrRim {
                    bridgeRimTotal += 1
                    if ridge > 0.068 && diffOG > 0.060 { bridgeRimHits += 1 }
                }

                if ridge > 0.068 && diffOG > 0.060 {
                    let rW = min(1.0, (ridge - 0.062) / 0.085)
                    let dW = min(1.0, (diffOG - 0.055) / 0.095)
                    wireMask[i] = min(1.0, rW * 0.65 + dW * 0.55)
                }
            }
        }

        // Only apply eyewear lock when actual glasses rim/bridge evidence exceeds 1.8% of the rim zone
        let evidenceRatio = Float(bridgeRimHits) / Float(max(1, bridgeRimTotal))
        guard evidenceRatio >= 0.018 else { return }

        let smoothWire = FaceFusionMasker.boxBlurMask(wireMask, size: size, radius: 1)
        for y in y0..<y1 {
            let row = y * size
            for x in x0..<x1 {
                let i = row + x
                let w = min(1.0, smoothWire[i] * 1.35)
                if w > 0.06 {
                    mask[i] *= (1.0 - w * 0.90)
                }
            }
        }
    }

    // MARK: - [v9.2] Multi-Scale Tiny / Blurry Face Pre-Enhancement (Meet-in-the-Middle Super-Res Prep)

    /// When a face in the video is small (< 115 px) or soft/blurry, gently lifts micro-contrast & edges
    /// BEFORE feeding the crop into HyperSwap 256 so the AI receives crisp facial geometry instead of mushy blur!
    static func preEnhanceTinyBlurryCrop(_ crop: inout [Float], size: Int, faceBoxWidth: CGFloat) {
        guard faceBoxWidth < 120.0, crop.count == size * size * 3 else { return }
        let smallFactor = Float(min(1.0, max(0.0, (120.0 - Double(faceBoxWidth)) / 80.0)))
        let amount = 0.22 + smallFactor * 0.30
        ImageOps.sharpenFace(&crop, size: size, amount: amount)
    }

    // MARK: - Linear Algebra Helpers (3x3 Symmetric Jacobi Eigensolver for MKL)

    private static func mul3x3(_ a: [[Double]], _ b: [[Double]]) -> [[Double]] {
        var r = [[Double]](repeating: [Double](repeating: 0, count: 3), count: 3)
        for i in 0..<3 {
            for j in 0..<3 {
                r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]
            }
        }
        return r
    }

    private static func sym3x3SqrtAndInvSqrt(_ mat: [[Double]]) -> ([[Double]], [[Double]]) {
        var A = mat
        var V: [[Double]] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        for _ in 0..<18 {
            var p = 0, q = 1
            var maxVal = abs(A[0][1])
            if abs(A[0][2]) > maxVal { maxVal = abs(A[0][2]); p = 0; q = 2 }
            if abs(A[1][2]) > maxVal { maxVal = abs(A[1][2]); p = 1; q = 2 }
            if maxVal < 1e-10 { break }
            // v10.3: Fixed Jacobi rotation angle sign (A' = R^T A R with R = [[c, -s], [s, c]])
            let phi = 0.5 * atan2(2.0 * A[p][q], A[p][p] - A[q][q])
            let c = cos(phi), s = sin(phi)
            let app = A[p][p], aqq = A[q][q], apq = A[p][q]
            A[p][p] = c * c * app + 2 * s * c * apq + s * s * aqq
            A[q][q] = s * s * app - 2 * s * c * apq + c * c * aqq
            A[p][q] = 0; A[q][p] = 0
            for k in 0..<3 where k != p && k != q {
                let akp = A[k][p], akq = A[k][q]
                A[k][p] = c * akp + s * akq; A[p][k] = A[k][p]
                A[k][q] = -s * akp + c * akq; A[q][k] = A[k][q]
            }
            for k in 0..<3 {
                let vkp = V[k][p], vkq = V[k][q]
                V[k][p] = c * vkp + s * vkq
                V[k][q] = -s * vkp + c * vkq
            }
        }
        var dSqrt = [Double](repeating: 1, count: 3)
        var dInv = [Double](repeating: 1, count: 3)
        for i in 0..<3 {
            let ev = max(A[i][i], 1e-5)
            dSqrt[i] = sqrt(ev)
            dInv[i] = 1.0 / dSqrt[i]
        }
        var mSqrt = [[Double]](repeating: [Double](repeating: 0, count: 3), count: 3)
        var mInv = [[Double]](repeating: [Double](repeating: 0, count: 3), count: 3)
        for i in 0..<3 {
            for j in 0..<3 {
                var s1 = 0.0, s2 = 0.0
                for k in 0..<3 {
                    s1 += V[i][k] * dSqrt[k] * V[j][k]
                    s2 += V[i][k] * dInv[k] * V[j][k]
                }
                mSqrt[i][j] = s1
                mInv[i][j] = s2
            }
        }
        return (mSqrt, mInv)
    }

    // MARK: - [v9.4] 3D Pose-Aware Jaw & Cheek Silhouette Adaptation (Zero 2D stretching!)

    /// Dynamically refines outer cheek/jaw/chin mask feathering based on real 3D head yaw & pitch
    /// so turned heads NEVER spill swapped pixels past the 3D silhouette onto ears, hair, or neck!
    static func applyPoseAwareJawContour(mask: inout [Float],
                                         size: Int,
                                         yawDeg: Double,
                                         pitchDeg: Double) {
        let plane = size * size
        guard mask.count == plane else { return }
        let absYaw = abs(yawDeg)
        let invS = 1.0 / Float(size)
        let yawStrength = Float(min(1.0, max(0.0, (absYaw - 8.0) / 36.0)))
        // v17.3: Always keep a subtle baseline chin-edge hug (0.28) even at 0..10 deg pitch so chin NEVER forms a double-edge seam!
        let pitchDown = max(0.28, Float(min(1.0, max(0.0, (-pitchDeg - 5.0) / 26.0))))
        let pitchUp = max(0.28, Float(min(1.0, max(0.0, (pitchDeg - 5.0) / 26.0))))

        for y in 0..<size {
            let yn = Float(y) * invS
            let row = y * size
            for x in 0..<size {
                let xn = Float(x) * invS
                var atten: Float = 1.0

                // Tighten the occluded/far cheek silhouette during head turns
                if yawStrength > 0.01 && yn > 0.22 && yn < 0.92 {
                    let farEdgeDist: Float = yawDeg > 0 ? (1.0 - xn) : xn
                    let margin = 0.14 + 0.12 * yawStrength
                    if farEdgeDist < margin {
                        let t = max(0.0, farEdgeDist / max(0.01, margin))
                        let smooth = t * t * (3.0 - 2.0 * t)
                        atten *= (1.0 - yawStrength * 0.65 * (1.0 - smooth))
                    }
                }

                // Soften chin/under-jaw seam when looking down or up (eliminates double-chin edge!)
                if (pitchDown > 0.01 || pitchUp > 0.01) && yn > 0.80 {
                    let chinStrength = max(pitchDown, pitchUp * 0.75)
                    let t = max(0.0, min(1.0, (0.96 - yn) / 0.16))
                    let smooth = t * t * (3.0 - 2.0 * t)
                    atten *= (1.0 - chinStrength * 0.55 * (1.0 - smooth))
                }

                if atten < 0.999 {
                    mask[row + x] *= atten
                }
            }
        }
    }

    // MARK: - [v9.5] Mutual Inter-Face Occlusion Exclusion (#5)

    /// Excludes any closer/foreground person's expanded head & hair ellipse from the background person's swap mask
    /// so a person standing behind NEVER bleeds over the hair, ear, or cheek of the person in front!
    static func applyMutualFaceExclusion(mask: inout [Float],
                                         toFace: Similarity,
                                         frontHeadBoxes: [CGRect],
                                         size: Int) {
        let plane = size * size
        guard !frontHeadBoxes.isEmpty, mask.count == plane else { return }

        for fb in frontHeadBoxes {
            // Project foreground head center & expanded hair/ear ellipse into background face's aligned crop space
            let centerInCrop = toFace.apply(CGPoint(x: fb.midX, y: fb.midY - fb.height * 0.08))
            let rx = max(6.0, Float(fb.width * toFace.scale) * 0.64)
            let ry = max(8.0, Float(fb.height * toFace.scale) * 0.74)
            let cx = Float(centerInCrop.x)
            let cy = Float(centerInCrop.y)

            let x0 = max(0, Int(floor(cx - rx * 1.15)))
            let x1 = min(size - 1, Int(ceil(cx + rx * 1.15)))
            let y0 = max(0, Int(floor(cy - ry * 1.15)))
            let y1 = min(size - 1, Int(ceil(cy + ry * 1.15)))
            guard x1 > x0, y1 > y0 else { continue }

            for y in y0...y1 {
                let dy = (Float(y) - cy) / ry
                let row = y * size
                for x in x0...x1 {
                    let dx = (Float(x) - cx) / rx
                    let d = sqrt(dx * dx + dy * dy)
                    if d < 1.12 {
                        let t = max(0.0, min(1.0, (d - 0.88) / 0.24))
                        let smooth = t * t * (3.0 - 2.0 * t)
                        mask[row + x] *= smooth
                    }
                }
            }
        }
    }

    // MARK: - [v9.5] Optical Chroma 4:2:0 Subsampling & Lens Chromatic Aberration Match (#7)

    /// Matches real phone/camera H.264/HEVC 4:2:0 chroma softness and subtle radial R/B lens chromatic aberration
    /// (FreqBlender / Deepfake Forensic principles) so swapped faces share identical optical/codec signatures with the scene!
    static func applyOpticalChromaAndAberrationMatch(orig: [Float],
                                                     gen: inout [Float],
                                                     mask: [Float],
                                                     size: Int,
                                                     frameNormX: Float,
                                                     frameNormY: Float) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3, mask.count == plane else { return }

        // 1. Convert gen to YCbCr, softly low-pass Cb/Cr (radius 1) to match H.264 4:2:0 chroma bandwidth while keeping Y razor-sharp!
        var yBuf = [Float](repeating: 0, count: plane)
        var cbBuf = [Float](repeating: 0, count: plane)
        var crBuf = [Float](repeating: 0, count: plane)
        for i in 0..<plane {
            let r = gen[i], g = gen[plane + i], b = gen[2 * plane + i]
            let y  =  0.299 * r + 0.587 * g + 0.114 * b
            yBuf[i]  = y
            cbBuf[i] = -0.168736 * r - 0.331264 * g + 0.500000 * b
            crBuf[i] =  0.500000 * r - 0.418688 * g - 0.081312 * b
        }
        let cbSoft = FaceFusionMasker.boxBlurMask(cbBuf, size: size, radius: 1)
        let crSoft = FaceFusionMasker.boxBlurMask(crBuf, size: size, radius: 1)

        // Blend 45% of 4:2:0-matched chroma on skin while protecting iris/eye catchlights (75% attenuation in eyes!)
        let invS = 1.0 / Float(size)
        for yIdx in 0..<size {
            let yn = Float(yIdx) * invS
            let row = yIdx * size
            for xIdx in 0..<size {
                let i = row + xIdx
                var w = mask[i] * 0.22
                if w <= 0.01 { continue }
                let xn = Float(xIdx) * invS
                let dLE = hypot((xn - 0.362) / 0.085, (yn - 0.404) / 0.048)
                let dRE = hypot((xn - 0.637) / 0.085, (yn - 0.402) / 0.048)
                if dLE < 1.0 || dRE < 1.0 { w *= 0.25 }
                let y  = yBuf[i]
                let cb = cbBuf[i] * (1 - w) + cbSoft[i] * w
                let cr = crBuf[i] * (1 - w) + crSoft[i] * w
                gen[i]             = min(max(y + 1.402 * cr, 0), 1)
                gen[plane + i]     = min(max(y - 0.344136 * cb - 0.714136 * cr, 0), 1)
                gen[2 * plane + i] = min(max(y + 1.772 * cb, 0), 1)
            }
        }

        // 2. Subtle radial lens Chromatic Aberration (sub-pixel R/B shift when face is off-center in lens FOV)
        let rxOff = (frameNormX - 0.5) * 1.15
        let ryOff = (frameNormY - 0.5) * 1.15
        let caMag = hypot(rxOff, ryOff)
        guard caMag > 0.14 else { return }

        let shiftR_x = min(max(rxOff * 0.30, -0.40), 0.40)
        let shiftR_y = min(max(ryOff * 0.30, -0.40), 0.40)
        let shiftB_x = -shiftR_x
        let shiftB_y = -shiftR_y

        let srcR = Array(gen[0..<plane])
        let srcB = Array(gen[(2 * plane)..<(3 * plane)])

        func sampleChan(_ ch: [Float], fx: Float, fy: Float) -> Float {
            let cx = min(max(fx, 0), Float(size - 1))
            let cy = min(max(fy, 0), Float(size - 1))
            let x0 = Int(cx), y0 = Int(cy)
            let x1 = min(x0 + 1, size - 1), y1 = min(y0 + 1, size - 1)
            let ax = cx - Float(x0), ay = cy - Float(y0)
            let top = ch[y0 * size + x0] * (1 - ax) + ch[y0 * size + x1] * ax
            let bot = ch[y1 * size + x0] * (1 - ax) + ch[y1 * size + x1] * ax
            return top * (1 - ay) + bot * ay
        }

        for y in 1..<(size - 1) {
            let row = y * size
            for x in 1..<(size - 1) {
                let i = row + x
                let m = mask[i]
                if m < 0.05 { continue }
                let nr = sampleChan(srcR, fx: Float(x) + shiftR_x, fy: Float(y) + shiftR_y)
                let nb = sampleChan(srcB, fx: Float(x) + shiftB_x, fy: Float(y) + shiftB_y)
                gen[i]             = gen[i] * (1 - m * 0.55) + nr * (m * 0.55)
                gen[2 * plane + i] = gen[2 * plane + i] * (1 - m * 0.55) + nb * (m * 0.55)
            }
        }
    }

    // MARK: - [v9.5] Disney EGSR 2020 Local Contrast Normalization Before Multi-Band Blending (#8)

    /// Gently matches local 9x9 luminance contrast of `gen` to `orig` inside `mask` right before Laplacian blending
    /// so nose shadows, eye sockets, and cheek highlights sit in the exact same dynamic range as the real footage!
    static func applyLocalContrastNorm(orig: [Float], gen: inout [Float], mask: [Float], size: Int, strength: Float = 0.35) {
        let plane = size * size
        guard strength > 0.01, orig.count == plane * 3, gen.count == plane * 3, mask.count == plane else { return }

        var oL = [Float](repeating: 0, count: plane)
        var gL = [Float](repeating: 0, count: plane)
        for i in 0..<plane {
            oL[i] = 0.299 * orig[i] + 0.587 * orig[plane + i] + 0.114 * orig[2 * plane + i]
            gL[i] = 0.299 * gen[i]  + 0.587 * gen[plane + i]  + 0.114 * gen[2 * plane + i]
        }
        let rad = max(3, size / 48)
        let oMean = FaceFusionMasker.boxBlurMask(oL, size: size, radius: rad)
        let gMean = FaceFusionMasker.boxBlurMask(gL, size: size, radius: rad)

        var oDev = [Float](repeating: 0, count: plane)
        var gDev = [Float](repeating: 0, count: plane)
        for i in 0..<plane {
            oDev[i] = abs(oL[i] - oMean[i])
            gDev[i] = abs(gL[i] - gMean[i])
        }
        let oStd = FaceFusionMasker.boxBlurMask(oDev, size: size, radius: rad)
        let gStd = FaceFusionMasker.boxBlurMask(gDev, size: size, radius: rad)

        for i in 0..<plane {
            let w = mask[i] * strength
            if w <= 0.01 { continue }
            let ratio = min(max((oStd[i] + 0.018) / (gStd[i] + 0.018), 0.78), 1.28)
            let gain = 1.0 + (ratio - 1.0) * w
            let gm = gMean[i]
            for c in 0..<3 {
                let off = c * plane + i
                let v = gm + (gen[off] - gm) * gain
                gen[off] = min(max(v, 0.0), 1.0)
            }
        }
    }

    // MARK: - [v10.6] Final-Stage Skin-Pore Transfer & Adaptive Crisp Finish (Eliminates Soft/Floaty Swap!)

    /// Runs AFTER temporal & optical passes (right before Laplacian PasteBack) to lock real skin micro-pores
    /// from `orig` onto `gen` (excluding eyes & inner mouth) and apply adaptive sharpening matched to `orig`!
    static func applyFinalSkinPoreAndCrispFinish(orig: [Float],
                                                 gen: inout [Float],
                                                 mask: [Float],
                                                 size: Int,
                                                 poreStrength: Float = 0.26,
                                                 crispAmount: Float = 0.24) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3, mask.count == plane else { return }

        // 1. Adaptive crisp finish on gen (recovers micro-sharpness lost during temporal EMA & chroma passes)
        if crispAmount > 0.01 {
            ImageOps.sharpenFace(&gen, size: size, amount: crispAmount)
        }
        guard poreStrength > 0.01 else { return }

        // 2. High-frequency skin pore & natural grain transfer from orig (radius 2 local luminance detail)
        var oLuma = [Float](repeating: 0, count: plane)
        var gLuma = [Float](repeating: 0, count: plane)
        for i in 0..<plane {
            oLuma[i] = 0.299 * orig[i] + 0.587 * orig[plane + i] + 0.114 * orig[2 * plane + i]
            gLuma[i] = 0.299 * gen[i]  + 0.587 * gen[plane + i]  + 0.114 * gen[2 * plane + i]
        }
        let oLow = FaceFusionMasker.boxBlurMask(oLuma, size: size, radius: 2)
        let gLow = FaceFusionMasker.boxBlurMask(gLuma, size: size, radius: 2)

        let invS = 1.0 / Float(size)
        for y in 2..<(size - 2) {
            let yn = Float(y) * invS
            let row = y * size
            for x in 2..<(size - 2) {
                let i = row + x
                let m = mask[i]
                if m < 0.12 { continue }
                let xn = Float(x) * invS
                // Exclude eyes, eyebrows & inner mouth so pores ONLY enrich skin (cheeks, forehead, chin, nose)!
                if hypot((xn - 0.362) / 0.10, (yn - 0.404) / 0.065) < 1.0 { continue }
                if hypot((xn - 0.637) / 0.10, (yn - 0.402) / 0.065) < 1.0 { continue }
                if hypot((xn - 0.50) / 0.18, (yn - 0.76) / 0.085) < 1.0 { continue }

                let oHF = oLuma[i] - oLow[i]
                let gHF = gLuma[i] - gLow[i]
                // Gentle clamped micro-pore delta (never creates harsh halo or double features!)
                let delta = min(max((oHF - gHF * 0.45) * poreStrength * m, -0.055), 0.055)
                gen[i]             = min(max(gen[i]             + delta, 0), 1)
                gen[plane + i]     = min(max(gen[plane + i]     + delta, 0), 1)
                gen[2 * plane + i] = min(max(gen[2 * plane + i] + delta, 0), 1)
            }
        }
    }
}

// MARK: - [v9.4] Sliding-Window Temporal Lighting & Local-Contrast Lock

final class TemporalLightingStabilizer {
    private struct State {
        var meanLuma: Float
        var gradX: Float
        var gradY: Float
        var contrast: Float
    }
    private var states: [Int: State] = [:]

    func reset() { states.removeAll() }

    /// Stabilizes frame-to-frame face exposure and directional shading using a 5-frame EMA
    /// so swapped faces NEVER pulse brighter/darker during subtle camera auto-exposure shifts!
    func stabilize(targetIndex: Int, orig: [Float], gen: inout [Float], mask: [Float], size: Int) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3, mask.count == plane else { return }

        var sumL: Float = 0, sumL2: Float = 0, sumGX: Float = 0, sumGY: Float = 0, sumW: Float = 0
        let invS = 1.0 / Float(size)
        for y in stride(from: 4, to: size - 4, by: 2) {
            let yn = Float(y) * invS - 0.5
            let row = y * size
            for x in stride(from: 4, to: size - 4, by: 2) {
                let i = row + x
                let w = mask[i]
                if w < 0.35 { continue }
                let l = 0.299 * orig[i] + 0.587 * orig[plane + i] + 0.114 * orig[2 * plane + i]
                let xn = Float(x) * invS - 0.5
                sumL += l * w
                sumL2 += l * l * w
                sumGX += l * xn * w
                sumGY += l * yn * w
                sumW += w
            }
        }
        guard sumW > 20.0 else { return }

        let curMean = sumL / sumW
        let curStd = sqrt(max(1e-5, (sumL2 / sumW) - curMean * curMean))
        let curGX = sumGX / sumW
        let curGY = sumGY / sumW

        let smoothed: State
        if let prev = states[targetIndex] {
            // v13.5 Strobe/Flash-Sync: snap instantly (alpha=0.90) on sudden stage/flash jumps > 10% luma,
            // while keeping silky 5-frame EMA (0.35) on normal auto-exposure drift!
            let alpha: Float = abs(curMean - prev.meanLuma) > 0.10 ? 0.90 : 0.35
            smoothed = State(
                meanLuma: prev.meanLuma * (1 - alpha) + curMean * alpha,
                gradX:    prev.gradX    * (1 - alpha) + curGX   * alpha,
                gradY:    prev.gradY    * (1 - alpha) + curGY   * alpha,
                contrast: prev.contrast * (1 - alpha) + curStd  * alpha
            )
        } else {
            smoothed = State(meanLuma: curMean, gradX: curGX, gradY: curGY, contrast: curStd)
        }
        states[targetIndex] = smoothed

        let dMean = min(max((smoothed.meanLuma - curMean) * 0.45, -0.055), 0.055)
        let dGX   = min(max((smoothed.gradX - curGX) * 1.20, -0.06), 0.06)
        let dGY   = min(max((smoothed.gradY - curGY) * 1.20, -0.06), 0.06)
        let cRatio = min(max(smoothed.contrast / max(curStd, 0.04), 0.90), 1.10)
        let cGain: Float = 1.0 + (cRatio - 1.0) * 0.35

        guard abs(dMean) > 0.002 || abs(dGX) > 0.002 || abs(dGY) > 0.002 || abs(cGain - 1.0) > 0.005 else { return }

        for y in 0..<size {
            let yn = Float(y) * invS - 0.5
            let row = y * size
            for x in 0..<size {
                let i = row + x
                let w = mask[i]
                if w < 0.04 { continue }
                let xn = Float(x) * invS - 0.5
                let delta = (dMean + dGX * xn + dGY * yn) * w
                let cg = 1.0 + (cGain - 1.0) * w
                for c in 0..<3 {
                    let off = c * plane + i
                    let v = (gen[off] - curMean) * cg + curMean + delta
                    gen[off] = min(max(v, 0.0), 1.0)
                }
            }
        }
    }
}

extension CinemaVFXEngine {
    /// v14.4 Boundary-Anchored Forehead & Jaw Seamless Skin Blend (~1.2ms, 0 MB RAM):
    /// 1) Samples real skin tone right on the outer transition ring across 4 zones (forehead, left temple, right temple, chin)
    ///    and smoothly anchors low-frequency skin color/luma toward the boundary so forehead/jaw seams vanish completely.
    /// 2) Applies an asymmetric cosine-smooth forehead & temple feather well above the eyebrows (yn < 0.26)
    ///    while keeping core facial features (eyes, brows, nose, lips, expressions) 100% sharp and untouched.
    static func applyBoundarySeamlessSkinBlend(orig: [Float],
                                               gen: inout [Float],
                                               mask: inout [Float],
                                               size: Int) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3, mask.count == plane, size >= 64 else { return }

        let invS = 1.0 / Float(size)
        // 4 boundary zones: 0=Forehead, 1=Left, 2=Right, 3=Chin
        var sumR = [Float](repeating: 0, count: 4)
        var sumG = [Float](repeating: 0, count: 4)
        var sumB = [Float](repeating: 0, count: 4)
        var wSum = [Float](repeating: 0, count: 4)
        let step = max(1, size / 128)

        for y in stride(from: 0, to: size, by: step) {
            let yn = Float(y) * invS
            let row = y * size
            for x in stride(from: 0, to: size, by: step) {
                let i = row + x
                let m = mask[i]
                // Sample strictly on the skin transition ring (excludes background & core features)
                if m < 0.08 || m > 0.68 { continue }
                let or = orig[i], og = orig[plane + i], ob = orig[2 * plane + i]
                let oLuma = 0.299 * or + 0.587 * og + 0.114 * ob
                // v17.2 Anti-Dark-Ring Guard: strictly exclude dark brown/black hair (oLuma < 0.32), non-skin cool tones, and huge hair-vs-skin jumps!
                if oLuma < 0.32 || oLuma > 0.94 { continue }
                if or < ob * 1.01 { continue }
                let gr = gen[i], gg = gen[plane + i], gb = gen[2 * plane + i]
                let gLuma = 0.299 * gr + 0.587 * gg + 0.114 * gb
                if gLuma < 0.22 || gLuma > 0.95 { continue }
                if abs(oLuma - gLuma) > 0.18 { continue }

                let dr = or - gr, dg = og - gg, db = ob - gb
                let xn = Float(x) * invS
                let w = 1.0 - abs(m - 0.35)

                if yn < 0.32 {
                    sumR[0] += dr * w; sumG[0] += dg * w; sumB[0] += db * w; wSum[0] += w
                }
                if xn < 0.42 && yn >= 0.24 && yn <= 0.78 {
                    sumR[1] += dr * w; sumG[1] += dg * w; sumB[1] += db * w; wSum[1] += w
                }
                if xn > 0.58 && yn >= 0.24 && yn <= 0.78 {
                    sumR[2] += dr * w; sumG[2] += dg * w; sumB[2] += db * w; wSum[2] += w
                }
                if yn > 0.70 {
                    sumR[3] += dr * w; sumG[3] += dg * w; sumB[3] += db * w; wSum[3] += w
                }
            }
        }

        var dR = [Float](repeating: 0, count: 4)
        var dG = [Float](repeating: 0, count: 4)
        var dB = [Float](repeating: 0, count: 4)
        var hasAny = false
        for z in 0..<4 where wSum[z] >= 8.0 {
            let invW = 1.0 / wSum[z]
            // Tight +-0.065 clamp ensures invisible skin continuity without ever painting a dark halo!
            dR[z] = min(max(sumR[z] * invW, -0.065), 0.065)
            dG[z] = min(max(sumG[z] * invW, -0.065), 0.065)
            dB[z] = min(max(sumB[z] * invW, -0.065), 0.065)
            hasAny = true
        }

        // [v23.2] Spatially-Smoothed Low-Frequency Skin Delta Field (Poisson-style Airbrush Harmonization):
        // Smooths (orig - gen) strictly over valid skin pixels (excluding dark hair oLum < 0.24) with a wide ~26px
        // Gaussian-like blur so outer cheeks, blush, jawline & temples blend smoothly with ZERO per-pixel blotchiness!
        // [v23.8] Compute horizontal mask centroid & effective half-width to auto-track sideways head yaw!
        var mSumX: Float = 0, mSumW: Float = 0, mMinX: Float = 1.0, mMaxX: Float = 0.0
        for y in stride(from: size / 4, to: (size * 3) / 4, by: max(2, size / 64)) {
            let row = y * size
            for x in stride(from: 0, to: size, by: max(2, size / 64)) {
                let mv = mask[row + x]
                if mv > 0.35 {
                    let xf = Float(x) * invS
                    mSumX += xf * mv; mSumW += mv
                    if xf < mMinX { mMinX = xf }
                    if xf > mMaxX { mMaxX = xf }
                }
            }
        }
        let dynCX: Float = mSumW > 4.0 ? min(max(mSumX / mSumW, 0.38), 0.62) : 0.50
        let dynRX: Float = (mMaxX > mMinX + 0.25) ? min(max((mMaxX - mMinX) * 0.46, 0.24), 0.36) : 0.34

        // [v24.11] Ultra-wide 51px low-frequency Poisson skin-delta field for zero-seam cheek/jaw/chin tone melting
        let lfRad = max(16, size / 10)
        var rawDR = [Float](repeating: 0, count: plane)
        var rawDG = [Float](repeating: 0, count: plane)
        var rawDB = [Float](repeating: 0, count: plane)
        var skinW = [Float](repeating: 0, count: plane)
        for i in 0..<plane {
            let m = mask[i]
            if m < 0.04 { continue }
            let oR = orig[i], oG = orig[plane + i], oB = orig[2 * plane + i]
            let oLum = 0.299 * oR + 0.587 * oG + 0.114 * oB
            // [v23.4] Strictly exclude dark hair/shadow pixels (oLum < 0.30) so cheek color field NEVER turns grayish!
            if oLum < 0.30 || oLum > 0.96 || oR < oB * 0.98 { continue }
            let gR = gen[i], gG = gen[plane + i], gB = gen[2 * plane + i]
            let gLum = 0.299 * gR + 0.587 * gG + 0.114 * gB
            if gLum < 0.20 || gLum > 0.97 { continue }
            let sw: Float = min(1.0, (oLum - 0.28) / 0.16)
            rawDR[i] = min(max(oR - gR, -0.24), 0.26) * sw
            rawDG[i] = min(max(oG - gG, -0.24), 0.26) * sw
            rawDB[i] = min(max(oB - gB, -0.24), 0.26) * sw
            skinW[i] = sw
        }
        var smDR = [Float](), smDG = [Float](), smDB = [Float](), smSW = [Float]()
        DispatchQueue.concurrentPerform(iterations: 4) { ch in
            switch ch {
            case 0: smDR = FaceFusionMasker.boxBlurMask(FaceFusionMasker.boxBlurMask(rawDR, size: size, radius: lfRad), size: size, radius: max(3, lfRad / 2))
            case 1: smDG = FaceFusionMasker.boxBlurMask(FaceFusionMasker.boxBlurMask(rawDG, size: size, radius: lfRad), size: size, radius: max(3, lfRad / 2))
            case 2: smDB = FaceFusionMasker.boxBlurMask(FaceFusionMasker.boxBlurMask(rawDB, size: size, radius: lfRad), size: size, radius: max(3, lfRad / 2))
            default: smSW = FaceFusionMasker.boxBlurMask(FaceFusionMasker.boxBlurMask(skinW, size: size, radius: lfRad), size: size, radius: max(3, lfRad / 2))
            }
        }

        // v19.2 Max-Speed: Multi-core 4-zone boundary color anchoring + asymmetric forehead/temple feathering
        let dr0 = dR[0], dr1 = dR[1], dr2 = dR[2], dr3 = dR[3]
        let dg0 = dG[0], dg1 = dG[1], dg2 = dG[2], dg3 = dG[3]
        let db0 = dB[0], db1 = dB[1], db2 = dB[2], db3 = dB[3]
        mask.withUnsafeMutableBufferPointer { mBuf in
            gen.withUnsafeMutableBufferPointer { gBuf in
                guard let mp = mBuf.baseAddress, let gp = gBuf.baseAddress else { return }
                DispatchQueue.concurrentPerform(iterations: size) { y in
                    let yn = Float(y) * invS
                    let row = y * size
                    // [v23.4] Forehead Hairline Feather strictly above eyebrows (yn < 0.20) so eyebrow tails never fade on head tilt!
                    let foreheadRamp: Float
                    if yn < 0.20 {
                        let t = min(max((yn - 0.04) / 0.16, 0.0), 1.0)
                        foreheadRamp = t * t * (3.0 - 2.0 * t)
                    } else {
                        foreheadRamp = 1.0
                    }

                    let wTop = max(0.0, 1.0 - yn / 0.48)
                    let wBot = max(0.0, (yn - 0.52) / 0.48)

                    for x in 0..<size {
                        let i = row + x
                        let m = mp[i]
                        if m <= 0.005 { continue }

                        let xn = Float(x) * invS
                        if yn < 0.20 {
                            mp[i] = m * foreheadRamp
                        }
                        // [v22.8] Clean Outer-Temple Feather strictly outside eyebrows (xn < 0.15 or > 0.85):
                        // Protects 100% of eyebrow tails while smoothly melting outer temple into hairline!
                        if yn < 0.44 && (xn < 0.15 || xn > 0.85) {
                            let edgeDist = min(xn, 1.0 - xn)
                            let tt = min(max((edgeDist - 0.03) / 0.12, 0.0), 1.0)
                            mp[i] *= (tt * tt * (3.0 - 2.0 * tt))
                        }

                        // [v22.9] Always run Anti-Dark-Rim Guard even when 4-zone color stats are sparse
                        let effHasAny = hasAny
                        let edgeW = (m < 0.94) ? pow(1.0 - m, 0.72) * 0.82 : 0.0
                        let foreW = (yn < 0.22) ? (1.0 - yn / 0.22) * 0.42 : 0.0
                        let blendW: Float = effHasAny ? min(0.88, max(edgeW, foreW)) : 0.0

                        let wL = max(0.0, 1.0 - xn / 0.50)
                        let wR = max(0.0, (xn - 0.50) / 0.50)
                        let invTot = 1.0 / (wTop + wBot + wL + wR + 1e-5)
                        let dr = (dr0 * wTop + dr1 * wL + dr2 * wR + dr3 * wBot) * invTot
                        let dg = (dg0 * wTop + dg1 * wL + dg2 * wR + dg3 * wBot) * invTot
                        let db = (db0 * wTop + db1 * wL + db2 * wR + db3 * wBot) * invTot

                        var nr = min(max(gp[i]             + dr * blendW, 0.0), 1.0)
                        var ng = min(max(gp[plane + i]     + dg * blendW, 0.0), 1.0)
                        var nb = min(max(gp[2 * plane + i] + db * blendW, 0.0), 1.0)

                        // [v23.1] Zero-Dark-Rim + Clean Temple Guard (tight eyebrow ellipses free the temple skin while protecting 100% of brows!):
                        var coreProt: Float = 0.0
                        // Tight left & right eyebrow ellipses (preserves full eyebrow arch & tail, leaves temple skin above/outside cleanable!)
                        if yn >= 0.25 && yn <= 0.345 {
                            let blx = (xn - 0.350) / 0.118, bly = (yn - 0.295) / 0.042
                            let brx = (xn - 0.650) / 0.118, bry = (yn - 0.295) / 0.042
                            let br2 = min(blx * blx + bly * bly, brx * brx + bry * bry)
                            if br2 < 1.0 {
                                let bt = min(max((1.0 - br2) / 0.45, 0.0), 1.0)
                                coreProt = max(coreProt, bt * bt * (3.0 - 2.0 * bt))
                            }
                        }
                        // Eyes protection
                        if xn >= 0.22 && xn <= 0.78 && yn >= 0.345 && yn <= 0.49 {
                            let fx = min(min((xn - 0.22) / 0.04, (0.78 - xn) / 0.04), 1.0)
                            let fy = min(min((yn - 0.345) / 0.03, (0.49 - yn) / 0.03), 1.0)
                            coreProt = max(coreProt, min(fx, fy))
                        }
                        // [v24.9] Nose & lips protection (ends cleanly at yn <= 0.81 with 6% soft fade so lower chin & both jaw sides harmonize seamlessly!)
                        if xn >= 0.31 && xn <= 0.69 && yn >= 0.47 && yn <= 0.81 {
                            let fx = min(min((xn - 0.31) / 0.055, (0.69 - xn) / 0.055), 1.0)
                            let fy = min(min((yn - 0.47) / 0.045, (0.81 - yn) / 0.055), 1.0)
                            coreProt = max(coreProt, min(fx, fy))
                        }
                        let rimAllowed = 1.0 - min(max(coreProt, 0.0), 1.0)

                        if rimAllowed > 0.01 {
                            let oR = orig[i], oG = orig[plane + i], oB = orig[2 * plane + i]
                            let oLum = 0.299 * oR + 0.587 * oG + 0.114 * oB
                            let gLum = 0.299 * nr + 0.587 * ng + 0.114 * nb

                            // [v24.9] Wide Continuous Jaw/Chin & Cheek Airbrush Ring:
                            // Starts earlier on lower cheeks & both sides of the chin (radR 0.62..0.94) and reaches 1.00 on outer rim
                            // so warm-to-cool skin tone transitions around both sides of the chin melt 100% invisibly!
                            let mt = min(max((0.98 - m) / 0.90, 0.0), 1.0)
                            let rimBand = mt * mt * (3.0 - 2.0 * mt)
                            let dxR = (xn - dynCX) / dynRX
                            let dyR = (yn - 0.50) / 0.38
                            let radR = sqrt(dxR * dxR + dyR * dyR)
                            // [v24.12] Continuous C2 Skin-Gate + Wide Silky Cheek/Jaw/Chin Harmonization:
                            // Eliminates every binary oLum threshold jump along chin shadows -> ZERO noisy gray fringe!
                            let jawStart: Float = (yn > 0.46) ? 0.40 : 0.60
                            let pt = min(max((radR - jawStart) / 0.42, 0.0), 1.0)
                            let perimRing = pt * pt * (3.0 - 2.0 * pt)
                            let effRim = max(rimBand, perimRing * 1.00) * rimAllowed

                            // Continuous skin gate: 0.0 on dark hair (oLum <= 0.24), smoothly ramps to 1.0 on skin (oLum >= 0.42)
                            let slT = min(max((oLum - 0.24) / 0.18, 0.0), 1.0)
                            let swT = min(max((oR / max(oB, 0.01) - 0.94) / 0.08, 0.0), 1.0)
                            let skinGate = (slT * slT * (3.0 - 2.0 * slT)) * (swT * swT * (3.0 - 2.0 * swT))

                            // 1) Apply the 51px spatially-smoothed skin delta (matches outer cheek blush, jaw & chin seamlessly!)
                            let wDen = smSW[i]
                            if wDen > 0.05 && effRim > 0.01 {
                                let invDen = 1.0 / wDen
                                let lfR = min(max(smDR[i] * invDen, -0.24), 0.26)
                                let lfG = min(max(smDG[i] * invDen, -0.24), 0.26)
                                let lfB = min(max(smDB[i] * invDen, -0.24), 0.26)
                                let airW = min(1.0, effRim * (yn > 0.48 ? 1.00 : 0.94))
                                nr = min(max(nr + lfR * airW, 0.0), 1.0)
                                ng = min(max(ng + lfG * airW, 0.0), 1.0)
                                nb = min(max(nb + lfB * airW, 0.0), 1.0)
                            }
                            // 2) [v24.12] Continuous Anti-Dark-Rim Guard on Cheeks, Jaw & Chin (zero binary jump!)
                            let postLum = 0.299 * nr + 0.587 * ng + 0.114 * nb
                            let streakDrop = oLum - postLum
                            if skinGate > 0.01 && streakDrop > 0.010 && effRim > 0.02 {
                                let dt = min(max((streakDrop - 0.010) / 0.045, 0.0), 1.0)
                                let streakW = (dt * dt * (3.0 - 2.0 * dt)) * min(1.0, effRim * 1.25) * 0.96 * skinGate
                                nr = nr * (1.0 - streakW) + oR * streakW
                                ng = ng * (1.0 - streakW) + oG * streakW
                                nb = nb * (1.0 - streakW) + oB * streakW
                            }
                            // 3) [v24.12] Continuous Zero-Noise Cheek-to-Chin Melt (uses smooth skinGate — ZERO gray outline!)
                            let chinT = min(max((yn - 0.44) / 0.22, 0.0), 1.0)
                            let chinSmooth = chinT * chinT * (3.0 - 2.0 * chinT)
                            let meltCap: Float = 0.68 + 0.26 * chinSmooth
                            if skinGate > 0.01 && m < meltCap {
                                let st = min(max((meltCap - m) / max(0.46, meltCap - 0.04), 0.0), 1.0)
                                let sCurve = st * st * (3.0 - 2.0 * st)
                                let meltW = (st * 0.42 + sCurve * 0.58) * 0.94 * rimAllowed * skinGate
                                nr = nr * (1.0 - meltW) + oR * meltW
                                ng = ng * (1.0 - meltW) + oG * meltW
                                nb = nb * (1.0 - meltW) + oB * meltW
                            }
                        }

                        gp[i]             = nr
                        gp[plane + i]     = ng
                        gp[2 * plane + i] = nb
                    }
                }
            }
        }
    }

    /// v16.6 Ultra-Detail Pure-Source Micro-Contrast & Feature Clarity:
    /// Enhances iris catchlights, eyelashes, brow hairs, lip micro-texture, and natural skin pores
    /// strictly from the SWAPPED SOURCE FACE (`gen`) with halo-clamped local contrast — ZERO target-person pixel ghosting!

    // MARK: - [v20.2] Independent Left/Right Upper & Lower Eyelid Closure Shading Sync

    private static let eyelidStateLock = NSLock()
    private static var prevEyelidClosure: [Int: Float] = [:]

    private static var prevSHCoeffs: (c0: Float, c1x: Float, c1y: Float)? = nil

    static func resetEyelidClosureState() {
        eyelidStateLock.lock()
        prevEyelidClosure.removeAll()
        prevSHCoeffs = nil
        eyelidStateLock.unlock()
    }

    private static func smoothEyelidClosureState(targetIndex: Int, eyeIndex: Int, raw: Float) -> Float {
        eyelidStateLock.lock()
        defer { eyelidStateLock.unlock() }
        let key = (targetIndex << 2) | (eyeIndex & 3)
        let prev = prevEyelidClosure[key] ?? raw
        // [v24.11] Zero-lag 1:1 eyelid & eyelash blink sweep: only damp tiny static jitter (<= 0.10),
        // track real mid-blink closing/opening immediately on the exact frame!
        // [v26.10] Smooth 2-frame blink glide: prevents abrupt 1-frame eyelid pop while staying 1:1 on fast blinks
        let smoothed = (abs(raw - prev) > 0.22) ? (raw * 0.85 + prev * 0.15) : (raw * 0.78 + prev * 0.22)
        prevEyelidClosure[key] = smoothed
        return smoothed
    }

    /// [v20.5] Dual-Model Geometric EAR + Skin-Tone-Adapted Independent Eyelid Closure (~0.20ms/frame).
    /// Driven by BOTH `face_mesh_478` (16-pt 3D eyelid contour) AND Apple Vision 76-pt (`leftEyePoints`/`rightEyePoints`):
    /// - Geometric Eye Aspect Ratio (EAR) measures actual upper-to-lower eyelid distance per eye
    ///   (100% immune to dark eyeliner, mascara, or pale skin that fooled pixel-only heuristics).
    /// - Uses the exact model-detected eye center & bounds (rx, ry) instead of static coordinates.
    /// - Open eye: 0% touch -> 100% pure ReSwapper iris & gaze.
    /// - Closing/Closed eye (wink/blink): transfers horizontally-smoothed closed eyelid geometry
    ///   from `orig` with periorbital skin-tone adaptation -> 100% sealed, soft eyelid with zero peeking iris.
    /// [v26.7] Zone-Aware Anti-Lag Restore after strong Optical-Flow skin lock (alpha=0.54):
    /// Keeps cheeks, forehead, nose, and jaw rock-steady (zero skin twitching/jerking) while restoring
    /// crisp current-frame responsiveness (effective alpha ~0.81) exclusively on eyes & mouth!
    static func restoreEyesMouthSharpnessAfterFlow(raw: [Float],
                                                   stabilized: inout [Float],
                                                   size: Int,
                                                   eyeBrowMask: [Float]? = nil,
                                                   currOrig: [Float]? = nil,
                                                   prevOrig: [Float]? = nil) {
        let plane = size * size
        guard size >= 128, raw.count == plane * 3, stabilized.count == plane * 3 else { return }
        let invS = 1.0 / Float(size)
        let hasOrigDelta = (currOrig?.count == plane * 3 && prevOrig?.count == plane * 3)
        // [v27.4] Motion-Adaptive Eye-Velocity Flow Bypass:
        // - Steady open or steady closed eyes (origDelta < 0.024): keep temporal flow stabilization (w = 0.28)
        //   so 1-frame HyperSwap lighting/eyelid flicker is completely eliminated!
        // - Actively blinking/moving eyelids (origDelta 0.024..0.085): smoothly ramp up to w = 0.94
        //   so blinks never ghost or smear open eyes onto closed eyelids!
        let yEye0 = Int(Float(size) * 0.30), yEye1 = min(size - 1, Int(Float(size) * 0.49))
        let xEye0 = Int(Float(size) * 0.20), xEye1 = min(size - 1, Int(Float(size) * 0.80))
        for y in yEye0...yEye1 {
            let yn = Float(y) * invS
            let dy = (yn - 0.395) / 0.095
            let dy2 = dy * dy
            let row = y * size
            for x in xEye0...xEye1 {
                let xn = Float(x) * invS
                let dL = (xn - 0.355) / 0.155
                let dR = (xn - 0.645) / 0.155
                let r2 = min(dL * dL + dy2, dR * dR + dy2)
                if r2 >= 1.0 { continue }
                let t = min(max((1.0 - r2) / 0.42, 0.0), 1.0)
                let env = t * t * (3.0 - 2.0 * t)
                let idx = row + x
                var motionBoost: Float = 0.72
                if hasOrigDelta, let co = currOrig, let po = prevOrig {
                    let cL = 0.299 * co[idx] + 0.587 * co[plane + idx] + 0.114 * co[2 * plane + idx]
                    let pL = 0.299 * po[idx] + 0.587 * po[plane + idx] + 0.114 * po[2 * plane + idx]
                    let dO = abs(cL - pL)
                    // [v28.0] Razor-sharp eyes (floor 0.78 on steady eyes, 0.96 on blinks) -> ZERO blurry eyes!
                    let mt = min(max((dO - 0.018) / 0.045, 0.0), 1.0)
                    let ms = mt * mt * (3.0 - 2.0 * mt)
                    motionBoost = 0.78 + 0.18 * ms
                }
                let w = env * motionBoost
                if w <= 0.01 { continue }
                let invW = 1.0 - w
                stabilized[idx]             = stabilized[idx]             * invW + raw[idx]             * w
                stabilized[plane + idx]     = stabilized[plane + idx]     * invW + raw[plane + idx]     * w
                stabilized[2 * plane + idx] = stabilized[2 * plane + idx] * invW + raw[2 * plane + idx] * w
            }
        }
        // 2. [v31.1] Motion-Adaptive Mouth Band (y: 0.62..0.82, x: 0.30..0.70):
        // Keeps inner lip seam crisp during fast talking & head turns (0.68 -> 0.94) while staying smooth when still!
        let yM0 = Int(Float(size) * 0.62), yM1 = min(size - 1, Int(Float(size) * 0.82))
        let xM0 = Int(Float(size) * 0.30), xM1 = min(size - 1, Int(Float(size) * 0.70))
        for y in yM0...yM1 {
            let dy = (Float(y) * invS - 0.72) / 0.10
            let dy2 = dy * dy
            let row = y * size
            for x in xM0...xM1 {
                let dx = (Float(x) * invS - 0.50) / 0.20
                let r2 = dx * dx + dy2
                if r2 >= 1.0 { continue }
                let tM = min(max((1.0 - r2) / 0.45, 0.0), 1.0)
                let envM = tM * tM * (3.0 - 2.0 * tM)
                let idx = row + x
                var mouthBoost: Float = 0.68
                if hasOrigDelta, let co = currOrig, let po = prevOrig {
                    let cL = 0.299 * co[idx] + 0.587 * co[plane + idx] + 0.114 * co[2 * plane + idx]
                    let pL = 0.299 * po[idx] + 0.587 * po[plane + idx] + 0.114 * po[2 * plane + idx]
                    let dO = abs(cL - pL)
                    let mt = min(max((dO - 0.014) / 0.032, 0.0), 1.0)
                    let ms = mt * mt * (3.0 - 2.0 * mt)
                    mouthBoost = 0.68 + 0.26 * ms
                }
                let w = envM * mouthBoost
                let invW = 1.0 - w
                stabilized[idx]             = stabilized[idx]             * invW + raw[idx]             * w
                stabilized[plane + idx]     = stabilized[plane + idx]     * invW + raw[plane + idx]     * w
                stabilized[2 * plane + idx] = stabilized[2 * plane + idx] * invW + raw[2 * plane + idx] * w
            }
        }
        _ = eyeBrowMask
    }

    /// [v26.9] Post-Temporal Full-Density Curled Eyelash & Lashline Preservation:
    /// Tracks the exact 16-pt 3D upper eyelid contour from `face_mesh_478`, detects EVERY curled vertical lash spike
    /// via a 7px horizontal eyelid-skin envelope (`localHorizMax - oL`) plus solid upper-lashline darkness,
    /// and composites crisp 512px dark lash pixels directly onto `gen` AFTER optical flow & sharpening
    /// (strictly above `upperLidY + 0.055*eyeW` so source iris/pupil stays 100% untouched!).
    static func applyEyelashPreservation(orig: [Float],
                                         gen: inout [Float],
                                         mask: [Float],
                                         size: Int,
                                         meshLeftEye: [CGPoint] = [],
                                         meshRightEye: [CGPoint] = [],
                                         visionLeftEye: [CGPoint] = [],
                                         visionRightEye: [CGPoint] = []) {
        let plane = size * size
        guard size >= 128, orig.count == plane * 3, gen.count == plane * 3, mask.count == plane else { return }
        let fSize = Float(size)

        func smoothstep(_ edge0: Float, _ edge1: Float, _ x: Float) -> Float {
            let t = min(max((x - edge0) / max(1e-5, edge1 - edge0), 0.0), 1.0)
            return t * t * (3.0 - 2.0 * t)
        }

        @inline(__always) func origLuma(_ idx: Int) -> Float {
            return 0.299 * orig[idx] + 0.587 * orig[plane + idx] + 0.114 * orig[2 * plane + idx]
        }

        func processEye(meshPts: [CGPoint], visionPts: [CGPoint], fallbackCX: Float, fallbackCY: Float) {
            var cx = fallbackCX * fSize, cy = fallbackCY * fSize
            var eyeW: Float = 0.165 * fSize
            var openRatio: Float = 0.28
            var upperArc: [(x: Float, y: Float)] = []

            if meshPts.count >= 16 {
                let p0 = meshPts[0], p8 = meshPts[8]
                let w = Float(hypot(p8.x - p0.x, p8.y - p0.y))
                if w > fSize * 0.03 {
                    let d1 = Float(hypot(meshPts[12].x - meshPts[4].x, meshPts[12].y - meshPts[4].y))
                    let d2 = Float(hypot(meshPts[11].x - meshPts[5].x, meshPts[11].y - meshPts[5].y))
                    let d3 = Float(hypot(meshPts[13].x - meshPts[3].x, meshPts[13].y - meshPts[3].y))
                    openRatio = (d1 + d2 + d3) / (3.0 * w)
                    cx = Float(p0.x + p8.x) * 0.5
                    cy = Float(p0.y + p8.y) * 0.5
                    eyeW = w
                    var yA: Float = 0, yB: Float = 0
                    for k in 1...7 { yA += Float(meshPts[k].y) }
                    for k in 9...15 { yB += Float(meshPts[k].y) }
                    let indices = (yA <= yB) ? [0, 1, 2, 3, 4, 5, 6, 7, 8] : [0, 9, 10, 11, 12, 13, 14, 15, 8]
                    upperArc = indices.map { (Float(meshPts[$0].x), Float(meshPts[$0].y)) }.sorted { $0.x < $1.x }
                }
            } else if visionPts.count >= 4 {
                var minX = Float.greatestFiniteMagnitude, maxX = -Float.greatestFiniteMagnitude
                var minY = Float.greatestFiniteMagnitude, maxY = -Float.greatestFiniteMagnitude
                for p in visionPts {
                    let x = Float(p.x), y = Float(p.y)
                    if x < minX { minX = x }; if x > maxX { maxX = x }
                    if y < minY { minY = y }; if y > maxY { maxY = y }
                }
                let w = maxX - minX, h = maxY - minY
                if w > fSize * 0.03 {
                    openRatio = h / w
                    cx = (minX + maxX) * 0.5
                    cy = (minY + maxY) * 0.5
                    eyeW = w
                    let topPts = visionPts.filter { Float($0.y) <= cy + h * 0.15 }
                    if topPts.count >= 3 {
                        upperArc = topPts.map { (Float($0.x), Float($0.y)) }.sorted { $0.x < $1.x }
                    }
                }
            }

            // Active for open AND half-open/blinking eyes (seamless handoff with applyEyelidClosureSync)
            let openW = smoothstep(0.06, 0.15, openRatio)
            if openW <= 0.04 { return }

            let halfW = eyeW * 0.66
            let x0 = max(4, Int(floor(cx - halfW)))
            let x1 = min(size - 5, Int(ceil(cx + halfW)))
            guard x1 > x0 + 4 else { return }

            func upperLidY(at fx: Float) -> Float {
                if upperArc.count >= 3 {
                    if fx <= upperArc[0].x {
                        let dx = (upperArc[0].x - fx) / max(eyeW, 4.0)
                        return upperArc[0].y + dx * eyeW * 0.10
                    }
                    if fx >= upperArc[upperArc.count - 1].x {
                        let dx = (fx - upperArc[upperArc.count - 1].x) / max(eyeW, 4.0)
                        return upperArc[upperArc.count - 1].y + dx * eyeW * 0.10
                    }
                    for k in 0..<(upperArc.count - 1) {
                        let a = upperArc[k], b = upperArc[k + 1]
                        if fx >= a.x && fx <= b.x {
                            let t = (fx - a.x) / max(1e-4, b.x - a.x)
                            return a.y + (b.y - a.y) * t
                        }
                    }
                }
                let u = min(max((fx - cx) / max(halfW, 4.0), -1.0), 1.0)
                return cy - eyeW * 0.22 * (1.0 - u * u * 0.85)
            }

            // Full curled-lash reach above upper lid (0.44 * eyeW) & lash-root rim (0.065 * eyeW)
            let lashReachUp = max(5.0, eyeW * 0.44)
            let lashRootDown = max(1.5, eyeW * 0.065)
            let horizSpan = max(2, size / 128) // 4px at 512px -> bridges 1-3px curled vertical lashes cleanly!

            // Sample upper-eyelid skin luminance just above lash tips
            var skinSum: Float = 0, skinCnt: Float = 0
            let step = max(1, size / 256)
            for x in stride(from: x0, to: x1, by: step) {
                let lidY = upperLidY(at: Float(x))
                let refY0 = max(2, Int(lidY - lashReachUp * 1.15))
                let refY1 = max(refY0 + 1, min(size - 3, Int(lidY - lashReachUp * 0.80)))
                for y in refY0..<refY1 {
                    skinSum += origLuma(y * size + x)
                    skinCnt += 1
                }
            }
            guard skinCnt >= 4 else { return }
            let skinL = max(0.18, skinSum / skinCnt)

            for x in x0...x1 {
                let fx = Float(x)
                let ux = (fx - cx) / max(halfW, 4.0)
                let ux2 = ux * ux
                if ux2 >= 1.0 { continue }
                let cornerEnv = smoothstep(0.0, 0.18, 1.0 - ux2)
                let lidY = upperLidY(at: fx)
                let yTop = max(2, Int(floor(lidY - lashReachUp)))
                let yBot = min(size - 3, Int(ceil(lidY + lashRootDown)))
                if yBot <= yTop { continue }

                for y in yTop...yBot {
                    let dy = Float(y) - lidY
                    let bandEnv: Float = dy >= 0.0
                        ? max(0.0, 1.0 - dy / lashRootDown)
                        : max(0.0, 1.0 - (-dy) / lashReachUp)
                    if bandEnv <= 0.02 { continue }

                    let idx = y * size + x
                    let m = mask[idx]
                    if m < 0.20 { continue }

                    let oR = orig[idx], oG = orig[plane + idx], oB = orig[2 * plane + idx]
                    let gR = gen[idx],  gG = gen[plane + idx],  gB = gen[2 * plane + idx]
                    let oL = 0.299 * oR + 0.587 * oG + 0.114 * oB
                    let gL = 0.299 * gR + 0.587 * gG + 0.114 * gB

                    // Never lighten an already-darker swapped lash pixel
                    if oL > gL + 0.015 { continue }

                    // Cue 1: 7px horizontal local-skin envelope catches EVERY thin vertical/curled lash spike!
                    let row = y * size
                    var horizSkinL: Float = oL
                    for dx in stride(from: -horizSpan, through: horizSpan, by: max(1, horizSpan / 2)) {
                        let nx = min(max(x + dx, 0), size - 1)
                        let nl = origLuma(row + nx)
                        if nl > horizSkinL { horizSkinL = nl }
                    }
                    let strandContrast = max(0.0, horizSkinL - oL)
                    let spikeCue = smoothstep(0.045, 0.19, strandContrast)

                    // Cue 2: Solid upper-lashline darkness near the lid rim (dy in [-0.14*eyeW .. +0.065*eyeW])
                    let rootZone = (dy >= -eyeW * 0.15) ? 1.0 : smoothstep(-eyeW * 0.26, -eyeW * 0.14, dy)
                    let relDark = (skinL * 0.92 - oL) / max(skinL, 0.16)
                    let rootCue = smoothstep(0.10, 0.36, relDark) * rootZone

                    let lashScore = max(spikeCue, rootCue)
                    if lashScore <= 0.03 { continue }

                    // Gentle gain when orig is darker than gen (no harsh cutoff that erased curled tips!)
                    let darkGate = smoothstep(-0.015, 0.055, gL - oL)
                    let envBoost = min(1.0, bandEnv * 1.45)
                    let w = min(0.94, lashScore * darkGate * envBoost * cornerEnv * openW * m * 0.95)
                    if w <= 0.02 { continue }

                    // Direct crisp dark-lash transfer preserving exact 512px strand sharpness & neutral dark contrast
                    let crispBoost = max(0.76, 1.0 - strandContrast * 0.35)
                    let tr = min(max(oR * crispBoost, 0.0), 1.0)
                    let tg = min(max(oG * crispBoost, 0.0), 1.0)
                    let tb = min(max(oB * crispBoost, 0.0), 1.0)
                    let invW = 1.0 - w
                    gen[idx]             = gR * invW + tr * w
                    gen[plane + idx]     = gG * invW + tg * w
                    gen[2 * plane + idx] = gB * invW + tb * w
                }
            }
        }

        processEye(meshPts: meshLeftEye,  visionPts: visionLeftEye,  fallbackCX: 0.362, fallbackCY: 0.404)
        processEye(meshPts: meshRightEye, visionPts: visionRightEye, fallbackCX: 0.637, fallbackCY: 0.402)
    }

    static func applyEyelidClosureSync(orig: [Float],
                                       gen: inout [Float],
                                       mask: [Float],
                                       size: Int,
                                       meshLeftEye: [CGPoint] = [],
                                       meshRightEye: [CGPoint] = [],
                                       visionLeftEye: [CGPoint] = [],
                                       visionRightEye: [CGPoint] = [],
                                       targetIndex: Int = 0) {
        let plane = size * size
        guard size >= 128, orig.count == plane * 3, gen.count == plane * 3, mask.count == plane else { return }

        let invS = 1.0 / Float(size)
        let hRad = max(2, size / 110)

        struct EyeSpec {
            let cx: Float
            let cy: Float
            let rx: Float
            let ry: Float
            let earClosure: Float?
        }

        func analyzeEye(meshPts: [CGPoint], visionPts: [CGPoint], fallbackCX: Float, fallbackCY: Float) -> EyeSpec {
            var cx = fallbackCX
            var cy = fallbackCY
            var rx: Float = 0.108
            var ry: Float = 0.058

            var meshClosure: Float? = nil
            // DenseFaceLandmarker.mpLeftEye / mpRightEye have 16 points:
            // corners: [0] outer, [8] inner; upper/lower pairs: (12,4), (11,5), (13,3)
            if meshPts.count >= 16 {
                let p0 = meshPts[0], p8 = meshPts[8]
                let w = Float(hypot(p8.x - p0.x, p8.y - p0.y))
                if w > Float(size) * 0.03 {
                    let d1 = Float(hypot(meshPts[12].x - meshPts[4].x, meshPts[12].y - meshPts[4].y))
                    let d2 = Float(hypot(meshPts[11].x - meshPts[5].x, meshPts[11].y - meshPts[5].y))
                    let d3 = Float(hypot(meshPts[13].x - meshPts[3].x, meshPts[13].y - meshPts[3].y))
                    let ear = (d1 + d2 + d3) / (3.0 * w)
                    meshClosure = min(1.0, max(0.0, (0.205 - ear) / 0.115))
                    cx = min(max(Float(p0.x + p8.x) * 0.5 * invS, 0.18), 0.82)
                    cy = min(max(Float(p0.y + p8.y) * 0.5 * invS, 0.22), 0.62)
                    // [v27.2] Tight lash-slit envelope: only cover upper lashline & slit, never upper lid eyeshadow/skin!
                    rx = min(max(w * invS * 0.64, 0.075), 0.132)
                    ry = min(max(w * invS * 0.28, 0.032), 0.052)
                }
            }

            var visClosure: Float? = nil
            if visionPts.count >= 4 {
                var minX = Float.greatestFiniteMagnitude, maxX = -Float.greatestFiniteMagnitude
                var minY = Float.greatestFiniteMagnitude, maxY = -Float.greatestFiniteMagnitude
                for p in visionPts {
                    let x = Float(p.x), y = Float(p.y)
                    if x < minX { minX = x }; if x > maxX { maxX = x }
                    if y < minY { minY = y }; if y > maxY { maxY = y }
                }
                let w = maxX - minX
                let h = maxY - minY
                if w > Float(size) * 0.03 {
                    let earV = h / w
                    visClosure = min(1.0, max(0.0, (0.235 - earV) / 0.125))
                    if meshClosure == nil {
                        cx = min(max((minX + maxX) * 0.5 * invS, 0.18), 0.82)
                        cy = min(max((minY + maxY) * 0.5 * invS, 0.22), 0.62)
                        rx = min(max(w * invS * 0.62, 0.075), 0.130)
                        ry = min(max(w * invS * 0.30, 0.032), 0.052)
                    }
                }
            }

            let combined: Float? = {
                switch (meshClosure, visClosure) {
                case let (.some(mc), .some(vc)): return mc * 0.68 + vc * 0.32
                case let (.some(mc), .none):     return mc
                case let (.none, .some(vc)):     return vc
                case (.none, .none):             return nil
                }
            }()
            return EyeSpec(cx: cx, cy: cy, rx: rx, ry: ry, earClosure: combined)
        }

        let eyes = [
            analyzeEye(meshPts: meshLeftEye,  visionPts: visionLeftEye,  fallbackCX: 0.362, fallbackCY: 0.404),
            analyzeEye(meshPts: meshRightEye, visionPts: visionRightEye, fallbackCX: 0.637, fallbackCY: 0.402)
        ]

        orig.withUnsafeBufferPointer { oBuf in
            mask.withUnsafeBufferPointer { mBuf in
                gen.withUnsafeMutableBufferPointer { gBuf in
                    guard let op = oBuf.baseAddress, let mp = mBuf.baseAddress, let gp = gBuf.baseAddress else { return }
                    let step = max(1, size / 256)

                    for (eyeIdx, eye) in eyes.enumerated() {
                        // 1. Sample periorbital skin ring around this eye
                        let ringX0 = max(2, Int((eye.cx - eye.rx * 1.38) * Float(size)))
                        let ringX1 = min(size - 3, Int((eye.cx + eye.rx * 1.38) * Float(size)))
                        let ringY0 = max(2, Int((eye.cy - 0.030) * Float(size)))
                        let ringY1 = min(size - 3, Int((eye.cy + eye.ry * 1.45) * Float(size)))
                        var oRingR: Float = 0, oRingG: Float = 0, oRingB: Float = 0
                        var gRingR: Float = 0, gRingG: Float = 0, gRingB: Float = 0
                        var ringCnt: Float = 0

                        for y in stride(from: ringY0, to: ringY1, by: step) {
                            let yn = Float(y) * invS
                            let dy = (yn - eye.cy) / eye.ry
                            let dy2 = dy * dy
                            let row = y * size
                            for x in stride(from: ringX0, to: ringX1, by: step) {
                                let xn = Float(x) * invS
                                let dx = (xn - eye.cx) / eye.rx
                                let r2 = dx * dx + dy2
                                if r2 < 0.96 || r2 > 1.95 { continue }
                                let i = row + x
                                if mp[i] < 0.30 { continue }
                                oRingR += op[i]; oRingG += op[plane + i]; oRingB += op[2 * plane + i]
                                gRingR += gp[i]; gRingG += gp[plane + i]; gRingB += gp[2 * plane + i]
                                ringCnt += 1
                            }
                        }
                        guard ringCnt >= 8 else { continue }
                        oRingR /= ringCnt; oRingG /= ringCnt; oRingB /= ringCnt
                        gRingR /= ringCnt; gRingG /= ringCnt; gRingB /= ringCnt
                        let ringL = max(0.12, 0.299 * oRingR + 0.587 * oRingG + 0.114 * oRingB)

                        // 2. Pixel dark-iris check (secondary safety confirmation)
                        let coreX0 = max(2, Int((eye.cx - 0.056) * Float(size)))
                        let coreX1 = min(size - 3, Int((eye.cx + 0.056) * Float(size)))
                        let coreY0 = max(2, Int((eye.cy - 0.028) * Float(size)))
                        let coreY1 = min(size - 3, Int((eye.cy + 0.028) * Float(size)))
                        let darkThresh = ringL * 0.52
                        var darkCnt: Float = 0
                        var totalCnt: Float = 0

                        for y in stride(from: coreY0, to: coreY1, by: step) {
                            let row = y * size
                            for x in stride(from: coreX0, to: coreX1, by: step) {
                                let i = row + x
                                let l = 0.299 * op[i] + 0.587 * op[plane + i] + 0.114 * op[2 * plane + i]
                                if l < darkThresh { darkCnt += 1 }
                                totalCnt += 1
                            }
                        }
                        guard totalCnt > 4 else { continue }
                        let darkRel = darkCnt / totalCnt
                        let pixelClose = min(1.0, max(0.0, (0.135 - darkRel) / 0.105))

                        // Dual-model geometric EAR leads (0.85) so eyeliner/mascara NEVER blocks closure
                        let rawClose: Float = eye.earClosure != nil
                            ? min(1.0, eye.earClosure! * 0.85 + pixelClose * 0.15)
                            : pixelClose
                        var closureW = rawClose * rawClose * (3.0 - 2.0 * rawClose)
                        // [v20.7] Temporal closure smoothing prevents 1-frame eyelid threshold flicker
                        closureW = Self.smoothEyelidClosureState(targetIndex: targetIndex, eyeIndex: eyeIdx, raw: closureW)
                        // [v27.2] Only sync closed lashes when eye is genuinely closing/closed (>0.32), avoiding half-blink identity flash!
                        if closureW <= 0.32 { continue }
                        let effClosure = (closureW - 0.32) / 0.68

                        // 3. [v23.5] Gentle bounded additive skin-tone match (NEVER 1.38x multiplicative boost that flashes under-eye bags!)
                        let shiftR = min(max(gRingR - oRingR, -0.075), 0.075)
                        let shiftG = min(max(gRingG - oRingG, -0.075), 0.075)
                        let shiftB = min(max(gRingB - oRingB, -0.075), 0.075)

                        // 4. [v23.6] Razor-Sharp Closed-Eyelash & Upper-Eyelid Sync (ZERO 9px horizontal lash blur!):
                        // Samples exact crisp orig pixels directly so individual eyelashes & eyeliner stay 100% sharp during
                        // blinks/winks, protects dark lash contrast from skin-tone washout, and shields lower under-eye bag (dy > 0.52)!
                        _ = hRad
                        let x0 = max(1, Int((eye.cx - eye.rx) * Float(size)))
                        let x1 = min(size - 2, Int((eye.cx + eye.rx) * Float(size)))
                        let y0 = max(1, Int((eye.cy - eye.ry) * Float(size)))
                        let y1 = min(size - 2, Int((eye.cy + eye.ry * 0.54) * Float(size)))

                        for y in y0...y1 {
                            let yn = Float(y) * invS
                            let dy = (yn - eye.cy) / eye.ry
                            let dy2 = dy * dy
                            // Seal full lash line cleanly (dy <= 0.26) then fade smoothly to 0.0 before lower under-eye bag (dy = 0.52)
                            let lowerT = min(max((0.52 - dy) / 0.26, 0.0), 1.0)
                            let lowerBagProtect = lowerT * lowerT * (3.0 - 2.0 * lowerT)
                            if lowerBagProtect <= 0.01 { continue }
                            let row = y * size
                            for x in x0...x1 {
                                let xn = Float(x) * invS
                                let dx = (xn - eye.cx) / eye.rx
                                let r2 = dx * dx + dy2
                                if r2 >= 1.0 { continue }
                                let idx = row + x
                                let m = mp[idx]
                                if m <= 0.15 { continue }

                                // Direct crisp 1:1 orig pixel (no horizontal smear across vertical eyelashes!)
                                let baseR = op[idx], baseG = op[plane + idx], baseB = op[2 * plane + idx]
                                let oLuma = 0.299 * baseR + 0.587 * baseG + 0.114 * baseB
                                // Protect dark eyelashes & eyeliner from being washed out by skin-tone shift!
                                let skinToneW = min(max((oLuma - ringL * 0.42) / max(ringL * 0.34, 0.08), 0.0), 1.0)
                                var tr = min(max(baseR + shiftR * skinToneW, 0.0), 1.0)
                                var tg = min(max(baseG + shiftG * skinToneW, 0.0), 1.0)
                                var tb = min(max(baseB + shiftB * skinToneW, 0.0), 1.0)

                                // Anti-flash luminance ceiling on eyelid skin (never flashes brighter than gen's local ceiling + 0.03)
                                let gLum = 0.299 * gp[idx] + 0.587 * gp[plane + idx] + 0.114 * gp[2 * plane + idx]
                                let tLum = 0.299 * tr + 0.587 * tg + 0.114 * tb
                                let maxAllowedLum = max(gLum, 0.299 * gRingR + 0.587 * gRingG + 0.114 * gRingB) + 0.030
                                if tLum > maxAllowedLum && tLum > 0.05 {
                                    let sc = maxAllowedLum / tLum
                                    tr *= sc; tg *= sc; tb *= sc
                                }

                                let env = min(1.0, max(0.0, (1.0 - r2) / 0.50))
                                let smoothEnv = env * env * (3.0 - 2.0 * env) * lowerBagProtect
                                // [v27.3] Lash-Root-Only Closure Sync: ZERO original eyelid skin flash (max 0.06 on skin, up to 0.48 on dark closed lashes!)
                                let lashDarkness = 1.0 - skinToneW
                                let targetCap: Float = 0.06 + 0.42 * lashDarkness * lashDarkness
                                let alpha = min(targetCap, effClosure * smoothEnv * m * targetCap)
                                let invA = 1.0 - alpha

                                gp[idx]             = gp[idx]             * invA + tr * alpha
                                gp[plane + idx]     = gp[plane + idx]     * invA + tg * alpha
                                gp[2 * plane + idx] = gp[2 * plane + idx] * invA + tb * alpha
                            }
                        }
                    }
                }
            }
        }
    }

    static func applyPureSourceMicroDetail(gen: inout [Float], mask: [Float], size: Int, strength: Float = 0.42) {
        let plane = size * size
        guard gen.count >= plane * 3, mask.count == plane, strength > 0.01 else { return }

        // Compute luma channel of swapped face
        var luma = [Float](repeating: 0, count: plane)
        for i in 0..<plane {
            luma[i] = 0.299 * gen[i] + 0.587 * gen[plane + i] + 0.114 * gen[2 * plane + i]
        }

        // Fast 3x3 fine blur (radius 1) for micro-pores & lash/lip edges
        var blurFine = [Float](repeating: 0, count: plane)
        for y in 0..<size {
            let ym = max(0, y - 1) * size
            let y0 = y * size
            let yp = min(size - 1, y + 1) * size
            for x in 0..<size {
                let xm = max(0, x - 1)
                let xp = min(size - 1, x + 1)
                let s = luma[ym + xm] + luma[ym + x] + luma[ym + xp]
                      + luma[y0 + xm] + luma[y0 + x] + luma[y0 + xp]
                      + luma[yp + xm] + luma[yp + x] + luma[yp + xp]
                blurFine[y0 + x] = s * (1.0 / 9.0)
            }
        }

        // Second pass over blurFine approximates radius-2 medium local contrast (eye/brow/lip definition)
        var blurMed = [Float](repeating: 0, count: plane)
        for y in 0..<size {
            let ym = max(0, y - 1) * size
            let y0 = y * size
            let yp = min(size - 1, y + 1) * size
            for x in 0..<size {
                let xm = max(0, x - 1)
                let xp = min(size - 1, x + 1)
                let s = blurFine[ym + xm] + blurFine[ym + x] + blurFine[ym + xp]
                      + blurFine[y0 + xm] + blurFine[y0 + x] + blurFine[y0 + xp]
                      + blurFine[yp + xm] + blurFine[yp + x] + blurFine[yp + xp]
                blurMed[y0 + x] = s * (1.0 / 9.0)
            }
        }

        let invS = 1.0 / Float(size)
        for y in 0..<size {
            let yn = Float(y) * invS
            let isEyeBrowBand = (yn >= 0.26 && yn <= 0.48)
            let isLipBand = (yn >= 0.62 && yn <= 0.80)
            let row = y * size
            for x in 0..<size {
                let i = row + x
                let m = mask[i]
                if m <= 0.08 { continue }
                let xn = Float(x) * invS
                let inCenter = (xn >= 0.18 && xn <= 0.82)
                // Boost extra clarity on eyes/brows & lips while keeping cheeks smooth & natural
                let regionBoost: Float = (inCenter && isEyeBrowBand) ? 1.38 : ((inCenter && isLipBand) ? 1.22 : 0.85)
                let fineDetail = luma[i] - blurFine[i]
                let medDetail = blurFine[i] - blurMed[i]
                // Coring threshold suppresses sensor noise (< 0.004) while sharpening real eyelashes/pores/lips
                let fineCored: Float = abs(fineDetail) > 0.004 ? fineDetail : 0.0
                let rawDelta = (fineCored * 0.72 + medDetail * 0.36) * strength * regionBoost * m
                // Strict halo clamp (+-0.085) prevents any ringing around eyelashes or specular catchlights
                let delta = min(max(rawDelta, -0.085), 0.085)
                gen[i]             = min(max(gen[i]             + delta, 0.0), 1.0)
                gen[plane + i]     = min(max(gen[plane + i]     + delta, 0.0), 1.0)
                gen[2 * plane + i] = min(max(gen[2 * plane + i] + delta, 0.0), 1.0)
            }
        }
    }
    // MARK: - [v21.0] 3D Hybrid Mesh Normal + Spherical Harmonics Relighting & Likeness Sculpting

    /// Computes a 3D surface normal & depth-sculpting pass from `face_mesh_478` (points + zDepths)
    /// and fits first-order Spherical Harmonics [L0, L1x, L1y, L1z] between `orig` and `gen`
    /// so the swapped face's nose bridge, cheekbones, eye sockets, and jawline catch the EXACT
    /// 3D directional lighting and volume of the video (~0.35ms/frame, zero AI overhead).
    static func apply3DSphericalHarmonicsRelight(orig: [Float],
                                                 gen: inout [Float],
                                                 mask: [Float],
                                                 meshPoints: [CGPoint],
                                                 zDepths: [Float],
                                                 size: Int,
                                                 meshScale: CGFloat = 1.0,
                                                 strength: Float = 0.55) {
        let plane = size * size
        guard size >= 128,
              orig.count == plane * 3,
              gen.count == plane * 3,
              mask.count == plane,
              meshPoints.count >= 468,
              zDepths.count >= 468,
              strength > 0.01 else { return }

        // Key 3D MediaPipe vertices for facial surface orientation:
        // Nose tip (4), Left cheek (234), Right cheek (454), Forehead (10), Chin (152)
        let pNose = meshPoints[4], pL = meshPoints[234], pR = meshPoints[454], pTop = meshPoints[10], pBot = meshPoints[152]
        let zNose = zDepths[4], zL = zDepths[234], zR = zDepths[454], zTop = zDepths[10], zBot = zDepths[152]

        let faceCX = Float((pL.x + pR.x) * 0.5 * meshScale) / Float(size)
        let faceCY = Float((pTop.y + pBot.y) * 0.5 * meshScale) / Float(size)
        let faceW = max(0.25, Float(hypot(pR.x - pL.x, pR.y - pL.y) * meshScale) / Float(size))
        let faceH = max(0.30, Float(hypot(pBot.x - pTop.x, pBot.y - pTop.y) * meshScale) / Float(size))

        // Global 3D head tilt from 478-mesh zDepths
        let yawBias = min(max((zR - zL) * 4.5, -0.55), 0.55)
        let pitchBias = min(max((zBot - zTop) * 3.5, -0.45), 0.45)
        let noseCX = Float(pNose.x * meshScale) / Float(size)
        let noseCY = Float(pNose.y * meshScale) / Float(size)
        let noseZBoost = min(max((zL + zR) * 0.5 - zNose, 0.0) * 6.0, 0.35)

        // Fit 4-basis Spherical Harmonics irradiance [1, nx, ny, nz] over masked skin pixels
        let step = max(2, size / 64)
        var s00: Float = 0, s11: Float = 0, s22: Float = 0, s33: Float = 0
        var r0: Float = 0, r1: Float = 0, r2: Float = 0, r3: Float = 0
        let invS = 1.0 / Float(size)

        for y in stride(from: 8, to: size - 8, by: step) {
            let yn = Float(y) * invS
            let nyBase = ((yn - faceCY) / (faceH * 0.52)) + pitchBias * 0.35
            let row = y * size
            for x in stride(from: 8, to: size - 8, by: step) {
                let i = row + x
                let m = mask[i]
                if m < 0.45 { continue }
                let xn = Float(x) * invS
                let nxBase = ((xn - faceCX) / (faceW * 0.52)) + yawBias * 0.45
                // Add 3D nasal ridge normal perturbation near nose bridge
                let dNoseX = (xn - noseCX) / 0.085
                let dNoseY = (yn - (noseCY - 0.06)) / 0.14
                let noseEnv = exp(-(dNoseX * dNoseX + dNoseY * dNoseY))
                let nx = min(max(nxBase + dNoseX * noseEnv * 0.45, -0.95), 0.95)
                let ny = min(max(nyBase + dNoseY * noseEnv * 0.15, -0.95), 0.95)
                let nz = sqrt(max(0.05, 1.0 - min(0.95, nx * nx + ny * ny)))

                let oL = 0.299 * orig[i] + 0.587 * orig[plane + i] + 0.114 * orig[2 * plane + i]
                let gL = 0.299 * gen[i]  + 0.587 * gen[plane + i]  + 0.114 * gen[2 * plane + i]
                let diff = oL - gL

                s00 += m; s11 += m * nx * nx; s22 += m * ny * ny; s33 += m * nz * nz
                r0 += m * diff; r1 += m * diff * nx; r2 += m * diff * ny; r3 += m * diff * nz
            }
        }
        guard s00 > 12.0 else { return }

        // Directional SH coefficients (L1x horizontal light, L1y vertical light, gentle ambient)
        let rawC1x = min(max((r1 / max(s11, 1.0)) * strength, -0.14), 0.14)
        let rawC1y = min(max((r2 / max(s22, 1.0)) * strength * 0.85, -0.12), 0.12)
        let rawC0  = min(max((r0 / s00) * strength * 0.24, -0.04), 0.04)
        // [v21.2] Temporal EMA damping on SH lighting -> eliminates subtle whole-face brightness flicker!
        eyelidStateLock.lock()
        let prevSH = prevSHCoeffs
        let c0  = prevSH != nil ? (prevSH!.c0  * 0.78 + rawC0  * 0.22) : rawC0
        let c1x = prevSH != nil ? (prevSH!.c1x * 0.78 + rawC1x * 0.22) : rawC1x
        let c1y = prevSH != nil ? (prevSH!.c1y * 0.78 + rawC1y * 0.22) : rawC1y
        prevSHCoeffs = (c0, c1x, c1y)
        eyelidStateLock.unlock()

        // Apply smooth 3D SH shading + subtle 3D nose/cheekbone volume sculpting
        orig.withUnsafeBufferPointer { _ in
            mask.withUnsafeBufferPointer { mBuf in
                gen.withUnsafeMutableBufferPointer { gBuf in
                    guard let mp = mBuf.baseAddress, let gp = gBuf.baseAddress else { return }
                    for y in 0..<size {
                        let yn = Float(y) * invS
                        let nyBase = ((yn - faceCY) / (faceH * 0.52)) + pitchBias * 0.35
                        let row = y * size
                        for x in 0..<size {
                            let i = row + x
                            let m = mp[i]
                            if m <= 0.02 { continue }
                            let xn = Float(x) * invS
                            let nxBase = ((xn - faceCX) / (faceW * 0.52)) + yawBias * 0.45
                            let dNoseX = (xn - noseCX) / 0.085
                            let dNoseY = (yn - (noseCY - 0.06)) / 0.14
                            let noseEnv = exp(-(dNoseX * dNoseX + dNoseY * dNoseY))
                            let nx = min(max(nxBase + dNoseX * noseEnv * 0.45, -0.95), 0.95)
                            let ny = min(max(nyBase + dNoseY * noseEnv * 0.15, -0.95), 0.95)

                            // [v24.0] Center-Focused 3D SH Shading (ZERO outer-cheek gray darkening!):
                            // Fades directional darkening smoothly to 0.0 on outer cheeks (|nx| > 0.50) and floors gain >= 0.96.
                            let cheekFade = 1.0 - min(max((abs(nx) - 0.48) / 0.35, 0.0), 1.0)
                            let shDelta = (c0 + c1x * nx * cheekFade + c1y * ny * cheekFade) * m
                            let ridgeSculpt = noseZBoost * 0.045 * noseEnv * max(0.0, 1.0 - abs(dNoseX) * 1.4) * m
                            let gain = min(max(1.0 + max(shDelta, -0.04) + ridgeSculpt, 0.96), 1.14)

                            gp[i]             = min(max(gp[i]             * gain, 0.0), 1.0)
                            gp[plane + i]     = min(max(gp[plane + i]     * gain, 0.0), 1.0)
                            gp[2 * plane + i] = min(max(gp[2 * plane + i] * gain, 0.0), 1.0)
                        }
                    }
                }
            }
        }
    }

    /// [v21.1] Estimates true 3D head yaw & pitch (in degrees) from `face_mesh_478` 3D vertices & zDepths.
    static func estimate3DPoseDegrees(meshPoints: [CGPoint],
                                      zDepths: [Float],
                                      size: Int,
                                      meshScale: CGFloat = 1.0) -> (yawDeg: Double, pitchDeg: Double)? {
        guard meshPoints.count >= 468, zDepths.count >= 468, size >= 128 else { return nil }
        let pL = meshPoints[234], pR = meshPoints[454], pTop = meshPoints[10], pBot = meshPoints[152]
        let zL = zDepths[234], zR = zDepths[454], zTop = zDepths[10], zBot = zDepths[152]
        let faceW = max(16.0, Float(hypot(pR.x - pL.x, pR.y - pL.y) * meshScale))
        let faceH = max(20.0, Float(hypot(pBot.x - pTop.x, pBot.y - pTop.y) * meshScale))
        // zDepths in MediaPipe are normalized in face-width units (~ -0.35..+0.35)
        let yawRad = atan2((zR - zL) * Float(size) * 0.42, faceW)
        let pitchRad = atan2((zBot - zTop) * Float(size) * 0.42, faceH)
        let yawDeg = min(max(Double(yawRad) * 180.0 / .pi, -75.0), 75.0)
        let pitchDeg = min(max(Double(pitchRad) * 180.0 / .pi, -55.0), 55.0)
        return (yawDeg, pitchDeg)
    }

    /// [v21.1] Boundary-Anchored 3D Cheek/Jaw Bone Sculpting (~0.3ms/frame):
    /// Gently adapts outer cheekbone/jawline volume toward the source person's 3D bone proportions
    /// (`jawWidthRatio`, `faceLengthRatio`) while keeping the central eye/nose/mouth core 100% locked
    /// (zero 2D feature stretching!) and anchoring the outer mask boundary to 0 (zero background warp!).
    static func apply3DBoneSculpting(gen: inout [Float],
                                     mask: [Float],
                                     size: Int,
                                     sourceGeo: FaceGeometryMetrics,
                                     targetGeo: FaceGeometryMetrics) {
        let plane = size * size
        guard size >= 128, gen.count == plane * 3, mask.count == plane else { return }

        // Compute bounded, gentle bone-width & chin-length deltas (clamped +-3.5% so zero rubber artifacts)
        // [v21.3] Multi-region 478-point 3D bone delta (cheeks, jaw, forehead, chin) — strictly bounded & zero background warp!
        let srcCheek = sourceGeo.hasMesh3D ? (sourceGeo.cheekWidthRatio * 0.5 + sourceGeo.jawWidthRatio * 0.5) : sourceGeo.jawWidthRatio
        let tgtCheek = targetGeo.hasMesh3D ? (targetGeo.cheekWidthRatio * 0.5 + targetGeo.jawWidthRatio * 0.5) : targetGeo.jawWidthRatio
        let rawJawRatio = (srcCheek - tgtCheek) / max(1.5, tgtCheek)
        let rawLenRatio = (sourceGeo.faceLengthRatio - targetGeo.faceLengthRatio) / max(1.4, targetGeo.faceLengthRatio)
        let jawDelta = min(max(rawJawRatio * 0.48, -0.035), 0.035)
        let lenDelta = min(max(rawLenRatio * 0.42, -0.032), 0.032)
        if abs(jawDelta) < 0.004 && abs(lenDelta) < 0.004 { return }

        let src = gen
        let invS = 1.0 / Float(size)
        let fSize = Float(size)

        for y in 0..<size {
            let yn = Float(y) * invS
            // Vertical envelope: 0 above eye-line (0.44), peaks along cheeks/jaw (0.58..0.88), 0 at outer edge
            let vEnv = min(1.0, max(0.0, (yn - 0.44) / 0.16)) * min(1.0, max(0.0, (0.96 - yn) / 0.10))
            if vEnv <= 0.01 { continue }
            let row = y * size
            for x in 0..<size {
                let idx = row + x
                let m = mask[idx]
                // Anchor strictly to 0 outside face mask & keep central nose/lips core (|xn-0.5| < 0.16) untouched!
                if m <= 0.10 { continue }
                let xn = Float(x) * invS
                let dx = xn - 0.5
                let absDx = abs(dx)
                let coreGuard = min(1.0, max(0.0, (absDx - 0.15) / 0.14))
                let edgeAnchor = m * m
                let wX = jawDelta * vEnv * coreGuard * edgeAnchor
                let wY = lenDelta * vEnv * edgeAnchor * max(0.0, (yn - 0.62) / 0.30)

                if abs(wX) < 1e-4 && abs(wY) < 1e-4 { continue }

                // Inverse sample inside `src`
                let sx = min(max(Float(x) - dx * wX * fSize, 0.0), fSize - 1.0)
                let sy = min(max(Float(y) - (yn - 0.62) * wY * fSize, 0.0), fSize - 1.0)
                let ix0 = Int(sx), iy0 = Int(sy)
                let ix1 = min(ix0 + 1, size - 1), iy1 = min(iy0 + 1, size - 1)
                let ax = sx - Float(ix0), ay = sy - Float(iy0)
                let i00 = iy0 * size + ix0, i10 = iy0 * size + ix1
                let i01 = iy1 * size + ix0, i11 = iy1 * size + ix1

                for c in 0..<3 {
                    let off = c * plane
                    let top = src[off + i00] * (1.0 - ax) + src[off + i10] * ax
                    let bot = src[off + i01] * (1.0 - ax) + src[off + i11] * ax
                    gen[off + idx] = top * (1.0 - ay) + bot * ay
                }
            }
        }
    }

    /// [v21.1] Lightweight 3D Spherical Harmonics Relighting for Live Camera (uses Vision yaw/pitch when 478-mesh is skipped for 30fps)
    static func applyLiveCamera3DSHRelight(orig: [Float],
                                           gen: inout [Float],
                                           mask: [Float],
                                           size: Int,
                                           yawDeg: Double,
                                           pitchDeg: Double,
                                           strength: Float = 0.45) {
        let plane = size * size
        guard size >= 128, orig.count == plane * 3, gen.count == plane * 3, mask.count == plane, strength > 0.01 else { return }
        let invS = 1.0 / Float(size)
        let yawBias = min(max(Float(yawDeg) / 55.0, -0.55), 0.55)
        let pitchBias = min(max(Float(pitchDeg) / 45.0, -0.45), 0.45)
        let step = max(2, size / 48)
        var s00: Float = 0, s11: Float = 0, s22: Float = 0
        var r0: Float = 0, r1: Float = 0, r2: Float = 0
        for y in stride(from: 8, to: size - 8, by: step) {
            let yn = Float(y) * invS
            let ny = min(max((yn - 0.52) / 0.38 + pitchBias * 0.35, -0.95), 0.95)
            let row = y * size
            for x in stride(from: 8, to: size - 8, by: step) {
                let i = row + x
                let m = mask[i]
                if m < 0.45 { continue }
                let xn = Float(x) * invS
                let nx = min(max((xn - 0.50) / 0.36 + yawBias * 0.45, -0.95), 0.95)
                let oL = 0.299 * orig[i] + 0.587 * orig[plane + i] + 0.114 * orig[2 * plane + i]
                let gL = 0.299 * gen[i]  + 0.587 * gen[plane + i]  + 0.114 * gen[2 * plane + i]
                let diff = oL - gL
                s00 += m; s11 += m * nx * nx; s22 += m * ny * ny
                r0 += m * diff; r1 += m * diff * nx; r2 += m * diff * ny
            }
        }
        guard s00 > 10.0 else { return }
        let c1x = min(max((r1 / max(s11, 1.0)) * strength, -0.15), 0.15)
        let c1y = min(max((r2 / max(s22, 1.0)) * strength * 0.85, -0.13), 0.13)
        let c0  = min(max((r0 / s00) * strength * 0.25, -0.04), 0.04)
        for y in 0..<size {
            let yn = Float(y) * invS
            let ny = min(max((yn - 0.52) / 0.38 + pitchBias * 0.35, -0.95), 0.95)
            let row = y * size
            for x in 0..<size {
                let i = row + x
                let m = mask[i]
                if m <= 0.02 { continue }
                let xn = Float(x) * invS
                let nx = min(max((xn - 0.50) / 0.36 + yawBias * 0.45, -0.95), 0.95)
                let gain = min(max(1.0 + (c0 + c1x * nx + c1y * ny) * m, 0.84), 1.20)
                gen[i]             = min(max(gen[i]             * gain, 0.0), 1.0)
                gen[plane + i]     = min(max(gen[plane + i]     * gain, 0.0), 1.0)
                gen[2 * plane + i] = min(max(gen[2 * plane + i] * gain, 0.0), 1.0)
            }
        }
    }

    /// [v21.4] Automatic Cross-Eye & Gaze Drift Correction (ALWAYS-ON, ~0.2ms/frame, ZERO double pupils):
    /// Fixes ReSwapper/ArcFace inward eye-pull (cross-eye) by comparing `orig`'s exact 3D iris center
    /// (from `face_mesh_478`) against `gen`'s true darkest pupil core inside the inner eyeball slit
    /// (excluding upper eyelashes so eyeliner NEVER fools the centroid!).
    static func applyAutoStraightIrisLock(orig: [Float],
                                          gen: inout [Float],
                                          size: Int,
                                          leftEye: [CGPoint] = [],
                                          rightEye: [CGPoint] = [],
                                          leftIris: [CGPoint] = [],
                                          rightIris: [CGPoint] = []) {
        let plane = size * size
        guard size >= 128, orig.count == plane * 3, gen.count == plane * 3 else { return }
        let fSize = Float(size)

        struct EyeBox {
            let cx: Float, cy: Float, rx: Float, ry: Float
            let origIris: CGPoint?
        }

        func makeBox(_ pts: [CGPoint], _ irisPts: [CGPoint], _ fcx: Float, _ fcy: Float) -> EyeBox {
            var cx = fcx * fSize, cy = fcy * fSize
            var rx = 0.088 * fSize, ry = 0.044 * fSize
            if pts.count >= 4 {
                var mnX = Float.greatestFiniteMagnitude, mxX = -Float.greatestFiniteMagnitude
                var mnY = Float.greatestFiniteMagnitude, mxY = -Float.greatestFiniteMagnitude
                for p in pts {
                    let x = Float(p.x), y = Float(p.y)
                    if x < mnX { mnX = x }; if x > mxX { mxX = x }
                    if y < mnY { mnY = y }; if y > mxY { mxY = y }
                }
                let w = mxX - mnX
                let h = mxY - mnY
                if w > fSize * 0.03 {
                    // If eye is closed/winking (EAR < 0.16), skip iris warp completely!
                    if (h / w) < 0.16 {
                        return EyeBox(cx: cx, cy: cy, rx: 0, ry: 0, origIris: nil)
                    }
                    cx = (mnX + mxX) * 0.5
                    cy = (mnY + mxY) * 0.5
                    rx = max(fSize * 0.062, w * 0.62)
                    ry = max(fSize * 0.032, h * 0.85)
                }
            }
            // Pick spatially valid iris center inside this eye box
            var validIris: CGPoint? = nil
            if let ip = irisPts.first, abs(Float(ip.x) - cx) < rx * 0.90 && abs(Float(ip.y) - cy) < ry * 1.15 {
                validIris = ip
            }
            return EyeBox(cx: cx, cy: cy, rx: rx, ry: ry, origIris: validIris)
        }

        let boxes = [
            makeBox(leftEye,  leftIris,  0.362, 0.404),
            makeBox(rightEye, rightIris, 0.637, 0.402)
        ]

        for b in boxes {
            guard b.rx > 4.0 && b.ry > 3.0 else { continue }
            let x0 = max(2, Int(floor(b.cx - b.rx)))
            let x1 = min(size - 3, Int(ceil(b.cx + b.rx)))
            let y0 = max(2, Int(floor(b.cy - b.ry)))
            let y1 = min(size - 3, Int(ceil(b.cy + b.ry)))
            guard x1 > x0 + 4, y1 > y0 + 4 else { continue }

            // Search strictly inside inner eyeball slit (y: cy - 0.20*ry .. cy + 0.55*ry) to exclude upper eyelashes!
            let sy0 = max(y0 + 1, Int(floor(b.cy - b.ry * 0.20)))
            let sy1 = min(y1 - 1, Int(ceil(b.cy + b.ry * 0.55)))
            let sx0 = max(x0 + 2, Int(floor(b.cx - b.rx * 0.72)))
            let sx1 = min(x1 - 2, Int(ceil(b.cx + b.rx * 0.72)))
            guard sx1 > sx0 + 2, sy1 > sy0 + 2 else { continue }

            func findPupilCenter(_ buf: [Float]) -> (Float, Float)? {
                var bestL: Float = 1e9
                var bx = b.cx, by = b.cy
                var minL: Float = 1.0, maxL: Float = 0.0
                for y in sy0...sy1 {
                    let row = y * size
                    for x in sx0...sx1 {
                        // 3x3 average luma finds the solid round pupil center (ignores 1px thin lashes!)
                        var sL: Float = 0
                        for oy in -1...1 {
                            let nr = (y + oy) * size
                            for ox in -1...1 {
                                let i = nr + x + ox
                                sL += 0.299 * buf[i] + 0.587 * buf[plane + i] + 0.114 * buf[2 * plane + i]
                            }
                        }
                        let avgL = sL * (1.0 / 9.0)
                        if avgL < minL { minL = avgL }
                        if avgL > maxL { maxL = avgL }
                        if avgL < bestL {
                            bestL = avgL
                            bx = Float(x)
                            by = Float(y)
                        }
                    }
                }
                // Require genuine dark pupil contrast (skip closed/flat eyes)
                guard (maxL - minL) > 0.16 && bestL < 0.42 else { return nil }
                return (bx, by)
            }

            guard let (gx, gy) = findPupilCenter(gen) else { continue }
            let ox: Float
            let oy: Float
            if let ip = b.origIris {
                ox = Float(ip.x); oy = Float(ip.y)
            } else if let (pox, poy) = findPupilCenter(orig) {
                ox = pox; oy = poy
            } else {
                continue
            }

            let errX = ox - gx
            let errY = oy - gy
            // Only engage when genuine gaze drift / cross-eye exists (> 1.5px)
            if hypot(errX, errY) < 1.5 { continue }

            // Strong enough (up to +-42% of rx) to pull back severe cross-eye cleanly back to target gaze!
            let shiftX = min(max(errX * 0.82, -b.rx * 0.42), b.rx * 0.42)
            let shiftY = min(max(errY * 0.55, -b.ry * 0.28), b.ry * 0.28)

            let pw = x1 - x0 + 1
            let ph = y1 - y0 + 1
            let pPlane = pw * ph
            var patch = [Float](repeating: 0, count: pPlane * 3)
            for py in 0..<ph {
                let sRow = (y0 + py) * size + x0
                for px in 0..<pw {
                    let pi = py * pw + px
                    patch[pi]              = gen[sRow + px]
                    patch[pPlane + pi]     = gen[plane + sRow + px]
                    patch[2 * pPlane + pi] = gen[2 * plane + sRow + px]
                }
            }

            for y in y0...y1 {
                let dy = (Float(y) - b.cy) / b.ry
                let dy2 = dy * dy
                let row = y * size
                for x in x0...x1 {
                    let dx = (Float(x) - b.cx) / b.rx
                    let r2 = dx * dx + dy2
                    if r2 >= 1.0 { continue }
                    // Smooth C2 falloff: full shift on eyeball core, zero at socket rim
                    let env = 1.0 - r2
                    let falloff = env * env * (3.0 - 2.0 * env)
                    let sx = min(max(Float(x - x0) - shiftX * falloff, 0), Float(pw - 1))
                    let sy = min(max(Float(y - y0) - shiftY * falloff, 0), Float(ph - 1))
                    let ix0 = Int(sx), iy0 = Int(sy)
                    let ix1 = min(ix0 + 1, pw - 1), iy1 = min(iy0 + 1, ph - 1)
                    let ax = sx - Float(ix0), ay = sy - Float(iy0)
                    let i00 = iy0 * pw + ix0, i10 = iy0 * pw + ix1
                    let i01 = iy1 * pw + ix0, i11 = iy1 * pw + ix1
                    let di = row + x
                    for c in 0..<3 {
                        let po = c * pPlane
                        let top = patch[po + i00] * (1.0 - ax) + patch[po + i10] * ax
                        let bot = patch[po + i01] * (1.0 - ax) + patch[po + i11] * ax
                        gen[c * plane + di] = top * (1.0 - ay) + bot * ay
                    }
                }
            }
        }
    }

    /// [v21.8] Smoothly feathers out the outer 4% edge of the aligned face mask so HyperSwap's
    /// outer boundary pixels never create a dark outline around the cheeks or jawline.
    static func cleanOuterMaskBorder(_ mask: inout [Float], size: Int) {
        guard size >= 64, mask.count == size * size else { return }
        let border = max(4, size / 24) // ~10px at 256, ~21px at 512
        let invB = 1.0 / Float(border)
        for y in 0..<size {
            let dy = Float(min(y, size - 1 - y))
            let wy = dy < Float(border) ? (dy * invB) : 1.0
            let row = y * size
            for x in 0..<size {
                let dx = Float(min(x, size - 1 - x))
                let wx = dx < Float(border) ? (dx * invB) : 1.0
                let w = min(wx, wy)
                if w < 1.0 {
                    let smoothW = w * w * (3.0 - 2.0 * w)
                    mask[row + x] *= smoothW
                }
            }
        }
    }

}
