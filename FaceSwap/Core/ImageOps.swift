import Foundation
import UIKit
import CoreGraphics

/// Pixel-level helpers. Everything works on BGRA8 buffers with a top-left origin,
/// which is exactly what CVPixelBuffer gives us for kCVPixelFormatType_32BGRA.
enum ImageOps {

    // MARK: - Bilinear sampling

    @inline(__always)
    static func sampleBGRA(_ base: UnsafePointer<UInt8>,
                           _ width: Int, _ height: Int, _ bpr: Int,
                           _ x: Double, _ y: Double,
                           into out: inout (Double, Double, Double)) {
        var fx = x
        var fy = y
        if fx < 0 { fx = 0 }
        if fy < 0 { fy = 0 }
        if fx > Double(width - 1) { fx = Double(width - 1) }
        if fy > Double(height - 1) { fy = Double(height - 1) }

        let x0 = Int(fx)
        let y0 = Int(fy)
        let x1 = min(x0 + 1, width - 1)
        let y1 = min(y0 + 1, height - 1)
        let ax = fx - Double(x0)
        let ay = fy - Double(y0)

        let p00 = y0 * bpr + x0 * 4
        let p10 = y0 * bpr + x1 * 4
        let p01 = y1 * bpr + x0 * 4
        let p11 = y1 * bpr + x1 * 4

        let w00 = (1 - ax) * (1 - ay)
        let w10 = ax * (1 - ay)
        let w01 = (1 - ax) * ay
        let w11 = ax * ay

        let b = Double(base[p00]) * w00 + Double(base[p10]) * w10 + Double(base[p01]) * w01 + Double(base[p11]) * w11
        let g = Double(base[p00 + 1]) * w00 + Double(base[p10 + 1]) * w10 + Double(base[p01 + 1]) * w01 + Double(base[p11 + 1]) * w11
        let r = Double(base[p00 + 2]) * w00 + Double(base[p10 + 2]) * w10 + Double(base[p01 + 2]) * w01 + Double(base[p11 + 2]) * w11
        out = (r, g, b)
    }

    // MARK: - Warp frame -> aligned face

    /// `dstToSrc` maps a destination pixel (in the size x size face crop) to a source pixel
    /// in the frame. Output is planar RGB in 0...1, layout [R plane][G plane][B plane].
    static func warpToFace(base: UnsafePointer<UInt8>,
                           srcWidth: Int, srcHeight: Int, srcBPR: Int,
                           dstToSrc m: Similarity,
                           size: Int,
                           out: inout [Float]) {
        let plane = size * size
        if out.count != plane * 3 { out = [Float](repeating: 0, count: plane * 3) }

        var rgb = (0.0, 0.0, 0.0)
        out.withUnsafeMutableBufferPointer { dst in
            for y in 0..<size {
                let fy = Double(y)
                for x in 0..<size {
                    let fx = Double(x)
                    let (sx, sy) = m.apply(fx, fy)
                    sampleBGRA(base, srcWidth, srcHeight, srcBPR, sx, sy, into: &rgb)
                    let i = y * size + x
                    dst[i] = Float(rgb.0 / 255.0)
                    dst[plane + i] = Float(rgb.1 / 255.0)
                    dst[plane * 2 + i] = Float(rgb.2 / 255.0)
                }
            }
        }
    }

    // MARK: - Catmull-Rom Bicubic Upscaling (128 -> 256 dense grid)

    @inline(__always)
    private static func cubicWeight(_ t: Float) -> Float {
        let a = abs(t)
        if a <= 1.0 {
            return (1.5 * a - 2.5) * a * a + 1.0
        } else if a < 2.0 {
            return ((-0.5 * a + 2.5) * a - 4.0) * a + 2.0
        }
        return 0.0
    }

    static func upscaleBicubic(src: [Float], fromSize sSize: Int, toSize dSize: Int, out: inout [Float]) {
        let sPlane = sSize * sSize
        let dPlane = dSize * dSize
        guard src.count == sPlane * 3 else { return }
        if out.count != dPlane * 3 { out = [Float](repeating: 0, count: dPlane * 3) }
        if sSize == dSize {
            out = src
            return
        }

        let scale = Float(sSize) / Float(dSize)
        var xIdx = [Int](repeating: 0, count: dSize * 4)
        var xWts = [Float](repeating: 0, count: dSize * 4)
        for x in 0..<dSize {
            let sx = (Float(x) + 0.5) * scale - 0.5
            let ix = Int(floor(sx))
            let fx = sx - Float(ix)
            var sum: Float = 0
            for k in -1...2 {
                let cx = min(max(ix + k, 0), sSize - 1)
                let w = cubicWeight(Float(k) - fx)
                xIdx[x * 4 + (k + 1)] = cx
                xWts[x * 4 + (k + 1)] = w
                sum += w
            }
            if abs(sum) > 1e-6 {
                for j in 0..<4 { xWts[x * 4 + j] /= sum }
            }
        }

        for c in 0..<3 {
            let sOff = c * sPlane
            let dOff = c * dPlane
            for y in 0..<dSize {
                let sy = (Float(y) + 0.5) * scale - 0.5
                let iy = Int(floor(sy))
                let fy = sy - Float(iy)
                var yIdx = (0, 0, 0, 0)
                var yWt = (Float(0), Float(0), Float(0), Float(0))
                let cy0 = min(max(iy - 1, 0), sSize - 1)
                let cy1 = min(max(iy, 0), sSize - 1)
                let cy2 = min(max(iy + 1, 0), sSize - 1)
                let cy3 = min(max(iy + 2, 0), sSize - 1)
                yIdx = (cy0 * sSize + sOff, cy1 * sSize + sOff, cy2 * sSize + sOff, cy3 * sSize + sOff)
                let wy0 = cubicWeight(-1.0 - fy)
                let wy1 = cubicWeight(0.0 - fy)
                let wy2 = cubicWeight(1.0 - fy)
                let wy3 = cubicWeight(2.0 - fy)
                let wSum = max(wy0 + wy1 + wy2 + wy3, 1e-6)
                yWt = (wy0 / wSum, wy1 / wSum, wy2 / wSum, wy3 / wSum)

                let dstRow = dOff + y * dSize
                for x in 0..<dSize {
                    let b = x * 4
                    let ix0 = xIdx[b], ix1 = xIdx[b + 1], ix2 = xIdx[b + 2], ix3 = xIdx[b + 3]
                    let wx0 = xWts[b], wx1 = xWts[b + 1], wx2 = xWts[b + 2], wx3 = xWts[b + 3]

                    let r0 = src[yIdx.0 + ix0] * wx0 + src[yIdx.0 + ix1] * wx1 + src[yIdx.0 + ix2] * wx2 + src[yIdx.0 + ix3] * wx3
                    let r1 = src[yIdx.1 + ix0] * wx0 + src[yIdx.1 + ix1] * wx1 + src[yIdx.1 + ix2] * wx2 + src[yIdx.1 + ix3] * wx3
                    let r2 = src[yIdx.2 + ix0] * wx0 + src[yIdx.2 + ix1] * wx1 + src[yIdx.2 + ix2] * wx2 + src[yIdx.2 + ix3] * wx3
                    let r3 = src[yIdx.3 + ix0] * wx0 + src[yIdx.3 + ix1] * wx1 + src[yIdx.3 + ix2] * wx2 + src[yIdx.3 + ix3] * wx3

                    let v = r0 * yWt.0 + r1 * yWt.1 + r2 * yWt.2 + r3 * yWt.3
                    out[dstRow + x] = min(max(v, 0.0), 1.0)
                }
            }
        }
    }

    // MARK: - Masks (Elliptical + Dense 76-point Vision Contour)

    /// Soft elliptical face mask in the aligned face space.
    static func faceMask(size: Int) -> [Float] {
        var mask = [Float](repeating: 0, count: size * size)
        let s = Double(size) / 128.0
        // Aligned strictly to InsightFace 128-template (zero jawline/neck color bleed)
        let cx = 64.0 * s
        let cy = 62.0 * s
        let rx = 44.0 * s
        let ry = 54.0 * s
        let inner = 0.74
        let outer = 0.98
        for y in 0..<size {
            for x in 0..<size {
                let dx = (Double(x) - cx) / rx
                let dy = (Double(y) - cy) / ry
                let d = (dx * dx + dy * dy).squareRoot()
                var v: Double
                if d <= inner {
                    v = 1.0
                } else if d >= outer {
                    v = 0.0
                } else {
                    let t = (d - inner) / (outer - inner)
                    v = 1.0 - (t * t * (3 - 2 * t))
                }
                mask[y * size + x] = Float(v)
            }
        }
        return mask
    }

    /// Rasterizes the exact Vision facial contour polygon (jawline + cheeks + forehead) into aligned face space
    /// and combines it smoothly with the base elliptical mask for zero cheek/jaw spillover at any angle.
    static func denseFaceMask(size: Int,
                              baseMask: [Float],
                              contourInFrame: [CGPoint],
                              frameToFace: Similarity) -> [Float] {
        guard contourInFrame.count >= 6, baseMask.count == size * size else {
            return baseMask
        }

        // Transform contour polygon into aligned face coordinates
        var poly: [CGPoint] = []
        poly.reserveCapacity(contourInFrame.count)
        for p in contourInFrame {
            let (fx, fy) = frameToFace.apply(Double(p.x), Double(p.y))
            poly.append(CGPoint(x: fx, y: fy))
        }

        // Rasterize polygon into a grayscale bitmap via CoreGraphics (anti-aliased, ultra fast)
        var raw = [UInt8](repeating: 0, count: size * size)
        let cs = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(data: &raw,
                                  width: size,
                                  height: size,
                                  bitsPerComponent: 8,
                                  bytesPerRow: size,
                                  space: cs,
                                  bitmapInfo: CGImageAlphaInfo.none.rawValue) else {
            return baseMask
        }
        ctx.setFillColor(gray: 0.0, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: size, height: size))

        // Flip Y so CGContext matches top-left origin of our pixel buffers
        ctx.translateBy(x: 0, y: CGFloat(size))
        ctx.scaleBy(x: 1, y: -1)
        ctx.setFillColor(gray: 1.0, alpha: 1.0)
        ctx.beginPath()
        ctx.move(to: poly[0])
        for i in 1..<poly.count {
            ctx.addLine(to: poly[i])
        }
        ctx.closePath()
        ctx.fillPath()

        // Coverage guard: if heavy occlusion collapsed the Vision contour (< 20% area), fall back safely to baseMask
        var litCount = 0
        for v in raw where v > 127 { litCount += 1 }
        if Double(litCount) / Double(size * size) < 0.20 {
            return baseMask
        }

        // Fast separable box feather (radius scales with size: ~5px at 256)
        let radius = max(3, size / 48)
        var tmp = [Float](repeating: 0, count: size * size)
        var out = [Float](repeating: 0, count: size * size)
        let invW = 1.0 / Float(radius * 2 + 1)

        // Horizontal pass
        for y in 0..<size {
            let row = y * size
            var sum: Float = 0
            for dx in -radius...radius {
                let cx = min(max(dx, 0), size - 1)
                sum += Float(raw[row + cx]) / 255.0
            }
            for x in 0..<size {
                tmp[row + x] = sum * invW
                let addX = min(x + radius + 1, size - 1)
                let remX = max(x - radius, 0)
                sum += (Float(raw[row + addX]) - Float(raw[row + remX])) / 255.0
            }
        }
        // Vertical pass + multiply with baseMask
        for x in 0..<size {
            var sum: Float = 0
            for dy in -radius...radius {
                let cy = min(max(dy, 0), size - 1)
                sum += tmp[cy * size + x]
            }
            for y in 0..<size {
                let v = sum * invW
                out[y * size + x] = min(baseMask[y * size + x], v)
                let addY = min(y + radius + 1, size - 1)
                let remY = max(y - radius, 0)
                sum += tmp[addY * size + x] - tmp[remY * size + x]
            }
        }
        return out
    }


    /// Carves out the open inner mouth cavity (teeth, tongue, inner lips) from the swap mask
    /// so talking, laughing, and smiling keep 100% authentic teeth and lip-sync from the original video.
    static func applyInnerMouthPreservation(mask: inout [Float],
                                            size: Int,
                                            innerMouthInFrame: [CGPoint],
                                            frameToFace: Similarity) {
        guard innerMouthInFrame.count >= 4, mask.count == size * size else { return }

        var poly: [CGPoint] = []
        poly.reserveCapacity(innerMouthInFrame.count)
        var minY = Double.greatestFiniteMagnitude
        var maxY = -Double.greatestFiniteMagnitude
        for p in innerMouthInFrame {
            let (fx, fy) = frameToFace.apply(Double(p.x), Double(p.y))
            poly.append(CGPoint(x: fx, y: fy))
            minY = min(minY, fy); maxY = max(maxY, fy)
        }
        // Only activate when mouth is noticeably open (talking/smiling/showing teeth)
        let openHeight = maxY - minY
        let minOpenPx = Double(size) * 0.014
        guard openHeight > minOpenPx else { return }

        var raw = [UInt8](repeating: 0, count: size * size)
        let cs = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(data: &raw,
                                  width: size, height: size,
                                  bitsPerComponent: 8, bytesPerRow: size,
                                  space: cs,
                                  bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return }
        ctx.setFillColor(gray: 0.0, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: size, height: size))
        ctx.translateBy(x: 0, y: CGFloat(size))
        ctx.scaleBy(x: 1, y: -1)
        ctx.setFillColor(gray: 1.0, alpha: 1.0)
        ctx.beginPath()
        ctx.move(to: poly[0])
        for i in 1..<poly.count { ctx.addLine(to: poly[i]) }
        ctx.closePath()
        ctx.fillPath()

        // Smooth 2px feather around teeth/inner-lip boundary for seamless transition
        let r = max(2, size / 96)
        let invW = 1.0 / Float(r * 2 + 1)
        var tmp = [Float](repeating: 0, count: size * size)
        for y in 0..<size {
            let row = y * size
            var sum: Float = 0
            for dx in -r...r { sum += Float(raw[row + min(max(dx, 0), size - 1)]) / 255.0 }
            for x in 0..<size {
                tmp[row + x] = sum * invW
                sum += (Float(raw[row + min(x + r + 1, size - 1)]) - Float(raw[row + max(x - r, 0)])) / 255.0
            }
        }
        let strength = Float(min(max((openHeight - minOpenPx) / (Double(size) * 0.025), 0.35), 0.94))
        for x in 0..<size {
            var sum: Float = 0
            for dy in -r...r { sum += tmp[min(max(dy, 0), size - 1) * size + x] }
            for y in 0..<size {
                let innerV = sum * invW
                if innerV > 0.01 {
                    mask[y * size + x] *= (1.0 - innerV * strength)
                }
                sum += tmp[min(y + r + 1, size - 1) * size + x] - tmp[max(y - r, 0) * size + x]
            }
        }
    }


    /// De-lighting illumination normalization for source face crops (Phần 2.4 & 3.1):
    /// Gently balances uneven side-shadows so ArcFace extracts a pure, lighting-invariant identity vector.
    static func delightFaceCrop(_ buf: inout [Float], size: Int, strength: Float = 0.35) {
        let plane = size * size
        guard buf.count == plane * 3 else { return }
        var leftSum: Float = 0, leftN: Float = 0
        var rightSum: Float = 0, rightN: Float = 0
        let midX = size / 2
        let y0 = size / 5, y1 = (size * 4) / 5
        for y in y0..<y1 {
            let row = y * size
            for x in (size / 6)..<(size * 5 / 6) {
                let i = row + x
                let luma = 0.299 * buf[i] + 0.587 * buf[plane + i] + 0.114 * buf[2 * plane + i]
                if x < midX { leftSum += luma; leftN += 1 } else { rightSum += luma; rightN += 1 }
            }
        }
        guard leftN > 16, rightN > 16 else { return }
        let mL = max(leftSum / leftN, 0.05)
        let mR = max(rightSum / rightN, 0.05)
        let target = (mL + mR) * 0.5
        // Only apply when noticeable side-shadow imbalance exists (> 8%)
        if abs(mL - mR) / max(target, 0.05) < 0.08 { return }

        let gainL = min(max(1.0 + (target / mL - 1.0) * strength, 0.80), 1.25)
        let gainR = min(max(1.0 + (target / mR - 1.0) * strength, 0.80), 1.25)
        for y in 0..<size {
            let row = y * size
            for x in 0..<size {
                let t = Float(x) / Float(max(1, size - 1))
                let g = gainL * (1.0 - t) + gainR * t
                let i = row + x
                buf[i] = min(max(buf[i] * g, 0.0), 1.0)
                buf[plane + i] = min(max(buf[plane + i] * g, 0.0), 1.0)
                buf[2 * plane + i] = min(max(buf[2 * plane + i] * g, 0.0), 1.0)
            }
        }
    }

    // MARK: - Anti-Noise Sanitize & Motion-Adaptive Temporal Stabilization

    /// Removes any NaN/Inf outliers from CoreML output and clamps strictly to [0, 1].
    static func sanitizePlanar(_ buf: inout [Float]) {
        for i in 0..<buf.count {
            let v = buf[i]
            if !v.isFinite {
                buf[i] = 0.0
            } else if v < 0.0 {
                buf[i] = 0.0
            } else if v > 1.0 {
                buf[i] = 1.0
            }
        }
    }

    /// Blends current face frame with previous frame ONLY on low-motion pixels (|diff| < 0.075)
    /// to eliminate temporal flicker/noise without any ghosting on blinks or fast head turns.
    static func temporalStabilize(current: inout [Float], previous: [Float], alpha: Float = 0.72) {
        guard current.count == previous.count else { return }
        let invA = 1.0 - alpha
        for i in 0..<current.count {
            let c = current[i]
            let p = previous[i]
            if !c.isFinite || !p.isFinite { continue }
            let diff = abs(c - p)
            if diff < 0.085 {
                let t = 1.0 - (diff / 0.085)
                let smoothT = t * t * (3.0 - 2.0 * t)
                let blend = 1.0 - invA * smoothT
                current[i] = c * blend + p * (1.0 - blend)
            }
        }
    }

    /// VisoMaster-Fusion style "Parse at Pipeline End" natural mouth/teeth/tongue protector:
    /// Blends back the REAL original teeth, tongue, and open mouth interior (using either BiSeNet class 11
    /// mask when available, or adaptive luminance/chroma mouth-cavity detection inside the aligned mouth ROI)
    /// so lips, teeth, and tongue look 100% real and never smeared/fake!

    /// [v20.4] Zero-Double-Pupil Natural Eyes & Soft-Closure Restoration:
    /// Fixes the classic double-pupil ghosting bug caused by alpha-blending `orig` iris over `gen` iris!
    /// - When an eye is OPEN: NEVER alpha-blends target dark iris onto swapped iris (0% double pupils!).
    ///   Instead, shifts `gen`'s single iris cleanly toward `orig`'s gaze centroid + transfers only
    ///   corneal specular catchlights (`oLuma > 0.76`).
    /// - When an eye is CLOSING / CLOSED (wink/blink): transfers skin-tone-adapted, horizontally-smoothed
    ///   closed eyelid skin from `orig` so the eyelid shuts 100% smoothly with zero peeking iris.
    static func restoreNaturalEyes(orig: [Float],
                                   gen: inout [Float],
                                   leftEyePoints: [CGPoint],
                                   rightEyePoints: [CGPoint],
                                   toFace: Similarity,
                                   size: Int,
                                   blend: Float,
                                   leftIris: [CGPoint] = [],
                                   rightIris: [CGPoint] = []) {
        let strength = min(max(blend, 0.0), 0.85)
        let plane = size * size
        guard strength > 0.01, orig.count == plane * 3, gen.count == plane * 3 else { return }

        func eyeEllipse(points: [CGPoint], fallbackCX: Float, fallbackCY: Float) -> (cx: Float, cy: Float, rx: Float, ry: Float) {
            if points.count >= 4 {
                let mapped = points.map { toFace.apply($0) }
                var minX = Float.greatestFiniteMagnitude, maxX = -Float.greatestFiniteMagnitude
                var minY = Float.greatestFiniteMagnitude, maxY = -Float.greatestFiniteMagnitude
                for p in mapped {
                    let x = Float(p.x), y = Float(p.y)
                    if x < minX { minX = x }; if x > maxX { maxX = x }
                    if y < minY { minY = y }; if y > maxY { maxY = y }
                }
                let cx = (minX + maxX) * 0.5
                let cy = (minY + maxY) * 0.5
                let rx = max(Float(size) * 0.055, (maxX - minX) * 0.72)
                let ry = max(Float(size) * 0.032, (maxY - minY) * 0.85)
                return (cx, cy, rx, ry)
            }
            return (fallbackCX * Float(size), fallbackCY * Float(size), Float(size) * 0.095, Float(size) * 0.052)
        }

        let eyes: [(e: (cx: Float, cy: Float, rx: Float, ry: Float), iris: CGPoint?)] = [
            (eyeEllipse(points: leftEyePoints, fallbackCX: 0.362, fallbackCY: 0.404), leftIris.first.map { toFace.apply($0) }),
            (eyeEllipse(points: rightEyePoints, fallbackCX: 0.637, fallbackCY: 0.402), rightIris.first.map { toFace.apply($0) })
        ]
        let hRad = max(2, size / 110)
        let invSpan = 1.0 / Float(hRad * 2 + 1)
        let step = max(1, size / 256)

        for (e, irisCenter) in eyes {
            let x0 = max(hRad, Int(floor(e.cx - e.rx)))
            let x1 = min(size - 1 - hRad, Int(ceil(e.cx + e.rx)))
            let y0 = max(1, Int(floor(e.cy - e.ry)))
            let y1 = min(size - 2, Int(ceil(e.cy + e.ry)))
            guard x1 > x0, y1 > y0 else { continue }

            // 1. Sample periorbital skin ring around this eye for relative-luminance closure detection & skin color match
            let rx0 = max(2, Int(floor(e.cx - e.rx * 1.40)))
            let rx1 = min(size - 3, Int(ceil(e.cx + e.rx * 1.40)))
            let ry0 = max(2, Int(floor(e.cy - e.ry * 0.55)))
            let ry1 = min(size - 3, Int(ceil(e.cy + e.ry * 1.50)))
            var oRingR: Float = 0, oRingG: Float = 0, oRingB: Float = 0
            var gRingR: Float = 0, gRingG: Float = 0, gRingB: Float = 0
            var ringCnt: Float = 0
            for y in stride(from: ry0, to: ry1, by: step) {
                let dy = (Float(y) - e.cy) / e.ry
                let dy2 = dy * dy
                let row = y * size
                for x in stride(from: rx0, to: rx1, by: step) {
                    let dx = (Float(x) - e.cx) / e.rx
                    let r2 = dx * dx + dy2
                    if r2 < 0.96 || r2 > 2.05 { continue }
                    let i = row + x
                    oRingR += orig[i]; oRingG += orig[plane + i]; oRingB += orig[2 * plane + i]
                    gRingR += gen[i];  gRingG += gen[plane + i];  gRingB += gen[2 * plane + i]
                    ringCnt += 1
                }
            }
            guard ringCnt >= 6 else { continue }
            oRingR /= ringCnt; oRingG /= ringCnt; oRingB /= ringCnt
            gRingR /= ringCnt; gRingG /= ringCnt; gRingB /= ringCnt
            let ringL = max(0.12, 0.299 * oRingR + 0.587 * oRingG + 0.114 * oRingB)

            // 2. Detect independent eye openness via relative dark-iris ratio inside inner core
            let cx0 = max(2, Int(floor(e.cx - e.rx * 0.58)))
            let cx1 = min(size - 3, Int(ceil(e.cx + e.rx * 0.58)))
            let cy0 = max(2, Int(floor(e.cy - e.ry * 0.55)))
            let cy1 = min(size - 3, Int(ceil(e.cy + e.ry * 0.55)))
            let darkThresh = ringL * 0.52
            var darkCnt: Float = 0, totalCnt: Float = 0
            var oIrisX: Float = 0, oIrisY: Float = 0, oIrisW: Float = 0
            var gIrisX: Float = 0, gIrisY: Float = 0, gIrisW: Float = 0
            for y in stride(from: cy0, to: cy1, by: step) {
                let row = y * size
                for x in stride(from: cx0, to: cx1, by: step) {
                    let i = row + x
                    let oL = 0.299 * orig[i] + 0.587 * orig[plane + i] + 0.114 * orig[2 * plane + i]
                    let gL = 0.299 * gen[i]  + 0.587 * gen[plane + i]  + 0.114 * gen[2 * plane + i]
                    if oL < darkThresh {
                        darkCnt += 1
                        let w = darkThresh - oL
                        oIrisX += Float(x) * w; oIrisY += Float(y) * w; oIrisW += w
                    }
                    if gL < darkThresh {
                        let w = darkThresh - gL
                        gIrisX += Float(x) * w; gIrisY += Float(y) * w; gIrisW += w
                    }
                    totalCnt += 1
                }
            }
            guard totalCnt > 4 else { continue }
            let darkRel = darkCnt / totalCnt
            let rawClose = min(1.0, max(0.0, (0.135 - darkRel) / 0.105))
            let closureW = rawClose * rawClose * (3.0 - 2.0 * rawClose)

            if closureW < 0.25 {
                // [v22.0] CASE A — EYE IS OPEN: Specular Corneal Catchlight ONLY!
                // Removed redundant dark-centroid gaze warp that twitched the iris sideways when lashes dropped during blink/wink.
                _ = (irisCenter, oIrisX, oIrisY, oIrisW, gIrisX, gIrisY, gIrisW)
                // Add crisp corneal specular catchlight only (bright white glints > 0.76, never dark iris!)
                for y in y0...y1 {
                    let dy = (Float(y) - e.cy) / e.ry
                    let row = y * size
                    for x in x0...x1 {
                        let dx = (Float(x) - e.cx) / e.rx
                        let r2 = dx * dx + dy * dy
                        if r2 >= 1.0 { continue }
                        let i = row + x
                        let oL = 0.299 * orig[i] + 0.587 * orig[plane + i] + 0.114 * orig[2 * plane + i]
                        let gL = 0.299 * gen[i]  + 0.587 * gen[plane + i]  + 0.114 * gen[2 * plane + i]
                        if oL > 0.76 && oL > gL + 0.08 {
                            let t = 1.0 - r2
                            let cw = min(0.82, (oL - 0.74) / 0.22) * (t * t * (3.0 - 2.0 * t)) * min(1.0, strength * 1.4)
                            gen[i]             = gen[i]             * (1 - cw) + orig[i]             * cw
                            gen[plane + i]     = gen[plane + i]     * (1 - cw) + orig[plane + i]     * cw
                            gen[2 * plane + i] = gen[2 * plane + i] * (1 - cw) + orig[2 * plane + i] * cw
                        }
                    }
                }
            } else {
                // CASE B — EYE IS CLOSING / CLOSED: Skin-Tone-Adapted Soft Eyelid Closure Transfer
                let gainR = min(max(gRingR / max(oRingR, 0.05), 0.72), 1.38)
                let gainG = min(max(gRingG / max(oRingG, 0.05), 0.72), 1.38)
                let gainB = min(max(gRingB / max(oRingB, 0.05), 0.72), 1.38)
                let closePeak = max(strength, 0.88)
                for y in y0...y1 {
                    let dy = (Float(y) - e.cy) / e.ry
                    let dy2 = dy * dy
                    let row = y * size
                    for x in x0...x1 {
                        let dx = (Float(x) - e.cx) / e.rx
                        let r2 = dx * dx + dy2
                        if r2 >= 1.0 { continue }
                        let i = row + x
                        var sr: Float = 0, sg: Float = 0, sb: Float = 0
                        for ox in -hRad...hRad {
                            let ni = row + x + ox
                            sr += orig[ni]; sg += orig[plane + ni]; sb += orig[2 * plane + ni]
                        }
                        let tr = min(max(sr * invSpan * gainR, 0.0), 1.0)
                        let tg = min(max(sg * invSpan * gainG, 0.0), 1.0)
                        let tb = min(max(sb * invSpan * gainB, 0.0), 1.0)
                        let env = min(1.0, max(0.0, (1.0 - r2) / 0.55))
                        let smoothEnv = env * env * (3.0 - 2.0 * env)
                        let a = min(0.94, closureW * smoothEnv * closePeak)
                        let invA = 1.0 - a
                        gen[i]             = gen[i]             * invA + tr * a
                        gen[plane + i]     = gen[plane + i]     * invA + tg * a
                        gen[2 * plane + i] = gen[2 * plane + i] * invA + tb * a
                    }
                }
            }
        }
    }


    /// [v24.2] Zero-Double-Lip Solid Video-Mouth + Source-Lip Tint Harmonization:
    /// Uses 100% SOLID (alpha = 1.0) single-layer target lips, corners, teeth & gloss inside `outerLipPolygon`
    /// (mathematically impossible to double-layer lip borders or corners!), gently harmonizes lip color toward
    /// the swapped face's lip tone, and feathers strictly on smooth perioral skin 4-6px OUTSIDE the lip border!
    static func alignLipContourAndCorners(orig: [Float],
                                          gen: inout [Float],
                                          size: Int,
                                          outerLipPolygon: [CGPoint],
                                          innerLipPolygon: [CGPoint]) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3, outerLipPolygon.count >= 8 else { return }
        let hasInner = innerLipPolygon.count >= 6

        var minX = Float.greatestFiniteMagnitude, maxX = -Float.greatestFiniteMagnitude
        var minY = Float.greatestFiniteMagnitude, maxY = -Float.greatestFiniteMagnitude
        for p in outerLipPolygon {
            let px = Float(p.x), py = Float(p.y)
            if px < minX { minX = px }; if px > maxX { maxX = px }
            if py < minY { minY = py }; if py > maxY { maxY = py }
        }
        let mouthW = max(12.0, maxX - minX)
        let mouthH = max(6.0, maxY - minY)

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
                let ax = Float(a.x), ay = Float(a.y)
                let bx = Float(b.x), by = Float(b.y)
                let vx = bx - ax, vy = by - ay
                let len2 = vx * vx + vy * vy
                let t = len2 > 1e-4 ? min(max(((px - ax) * vx + (py - ay) * vy) / len2, 0.0), 1.0) : 0.0
                let dx = px - (ax + t * vx), dy = py - (ay + t * vy)
                let d2 = dx * dx + dy * dy
                if d2 < best2 { best2 = d2 }
            }
            return sqrt(best2)
        }

        // 1. [v27.4] Zero-Double-Lip Perioral Eraser + Silky Lip Border:
        //    Expands search box vertically (up to max(11px, 0.42*mouthH)) so any fuller/taller swapped source lip
        //    overhanging outside outerLipPolygon is cleanly erased back to tone-matched perioral skin!
        let featherRad = max(3.8, min(6.2, Float(size) * 0.0105))
        let overhangRad = max(13.0, min(24.0, mouthH * 0.48))
        let expandCorner = max(12.0, mouthW * 0.26)
        let bx0 = max(2, Int(minX - expandCorner - featherRad - 2))
        let bx1 = min(size - 3, Int(maxX + expandCorner + featherRad + 2))
        let by0 = max(2, Int(minY - overhangRad - 3))
        let by1 = min(size - 3, Int(maxY + overhangRad + 3))

        var oSkinR: Float = 0, oSkinG: Float = 0, oSkinB: Float = 0
        var gSkinR: Float = 0, gSkinG: Float = 0, gSkinB: Float = 0
        var skinCnt: Float = 0

        var oLipR: Float = 0, oLipG: Float = 0, oLipB: Float = 0
        var gLipR: Float = 0, gLipG: Float = 0, gLipB: Float = 0
        var lipCnt: Float = 0

        for y in stride(from: by0, through: by1, by: 2) {
            let py = Float(y) + 0.5
            let row = y * size
            for x in stride(from: bx0, through: bx1, by: 2) {
                let px = Float(x) + 0.5
                let i = row + x
                let inside = pointInPoly(px, py, outerLipPolygon)
                if inside {
                    let or = orig[i], og = orig[plane + i], ob = orig[2 * plane + i]
                    let oL = 0.299 * or + 0.587 * og + 0.114 * ob
                    // Sample genuine pink/red lip tissue (exclude white teeth & dark mouth cavity)
                    if oL > 0.22 && oL < 0.82 && or > ob * 1.05 {
                        oLipR += or; oLipG += og; oLipB += ob
                        gLipR += gen[i]; gLipG += gen[plane + i]; gLipB += gen[2 * plane + i]
                        lipCnt += 1
                    }
                } else {
                    let d = minDistToPoly(px, py, outerLipPolygon)
                    if d >= featherRad * 0.65 && d <= featherRad * 1.65 {
                        oSkinR += orig[i]; oSkinG += orig[plane + i]; oSkinB += orig[2 * plane + i]
                        gSkinR += gen[i];  gSkinG += gen[plane + i];  gSkinB += gen[2 * plane + i]
                        skinCnt += 1
                    }
                }
            }
        }

        let skinShiftR: Float = skinCnt > 6 ? min(max((gSkinR - oSkinR) / skinCnt, -0.09), 0.09) : 0.0
        let skinShiftG: Float = skinCnt > 6 ? min(max((gSkinG - oSkinG) / skinCnt, -0.09), 0.09) : 0.0
        let skinShiftB: Float = skinCnt > 6 ? min(max((gSkinB - oSkinB) / skinCnt, -0.09), 0.09) : 0.0

        // [v27.4] Keep native video lip color 1:1 (0% swap lipShift) so carveNativeInnerMouthMask & border match with ZERO green/pink seam!
        let lipShiftR: Float = 0.0
        let lipShiftG: Float = 0.0
        let lipShiftB: Float = 0.0

        let oSkinL: Float = skinCnt > 6 ? (0.299 * oSkinR + 0.587 * oSkinG + 0.114 * oSkinB) / skinCnt : 0.55

        // Find exact left & right corners to add an extra +3.8px corner-dot clear zone (erases stray HyperSwap dark corner dots!)
        var lcX = minX, lcY = (minY + maxY) * 0.5
        var rcX = maxX, rcY = (minY + maxY) * 0.5
        for p in outerLipPolygon {
            let px = Float(p.x), py = Float(p.y)
            if abs(px - minX) < 1.5 { lcY = py }
            if abs(px - maxX) < 1.5 { rcY = py }
        }
        // [v24.10] Wide Perioral Corner-Dot Eraser (covers wider source mouth corners up to ~20px past video lip corners!):
        let cornerClearRx = max(14.5, mouthW * 0.28)
        let cornerClearRy = max(9.5, mouthW * 0.18)

        // 2. [v24.12] Zero-Gray-Halo Lip Composite + Surgical Dark-Corner-Dot Eraser:
        //    - Inside lips: crisp video lips with subtle tint that fades to 0 near innerLipPolygon (zero teeth-edge noise!).
        //    - Outside lips: tight 0.8px border + 4.5px silky feather with anti-dark-halo lift (NEVER darkens gen's clean skin!).
        //    - Outside corners (dc < 1.0): ONLY replaces genuine dark HyperSwap corner dots (gLum < adaptedLum - 0.012)
        //      instead of stamping a wide gray orig skin patch around the mouth!
        let solidMargin = max(0.8, Float(size) * 0.0018)
        let innerFadeBand = max(3.5, Float(size) * 0.008)
        for y in by0...by1 {
            let py = Float(y) + 0.5
            let row = y * size
            for x in bx0...bx1 {
                let px = Float(x) + 0.5
                let inside = pointInPoly(px, py, outerLipPolygon)
                let distOut: Float = inside ? 0.0 : minDistToPoly(px, py, outerLipPolygon)
                let dLC = hypot((px - (lcX - cornerClearRx * 0.22)) / cornerClearRx, (py - lcY) / cornerClearRy)
                let dRC = hypot((px - (rcX + cornerClearRx * 0.22)) / cornerClearRx, (py - rcY) / cornerClearRy)
                let dc = min(dLC, dRC)
                let inLipFeather = (distOut < solidMargin + featherRad)
                let inOverhangZone = (!inside && distOut < overhangRad)
                let inCornerZone = (!inside && dc < 1.0)
                if !inLipFeather && !inOverhangZone && !inCornerZone { continue }

                let idx = row + x
                let or = orig[idx], og = orig[plane + idx], ob = orig[2 * plane + idx]
                let gr = gen[idx],  gg = gen[plane + idx],  gb = gen[2 * plane + idx]
                let oLum = 0.299 * or + 0.587 * og + 0.114 * ob
                let gLum = 0.299 * gr + 0.587 * gg + 0.114 * gb

                var tr: Float, tg: Float, tb: Float
                var w: Float = 0.0

                if inside {
                    w = 1.0
                    let dIn: Float = hasInner ? (pointInPoly(px, py, innerLipPolygon) ? 0.0 : minDistToPoly(px, py, innerLipPolygon)) : innerFadeBand
                    let innerMute = min(max((dIn - 1.2) / innerFadeBand, 0.0), 1.0)
                    let lipToneW = min(max((oLum - 0.18) / 0.25, 0.0), 1.0) * min(max((0.86 - oLum) / 0.14, 0.0), 1.0) * innerMute
                    tr = min(max(or + lipShiftR * lipToneW, 0.0), 1.0)
                    tg = min(max(og + lipShiftG * lipToneW, 0.0), 1.0)
                    tb = min(max(ob + lipShiftB * lipToneW, 0.0), 1.0)
                } else {
                    // Adapted skin color matching gen's clean perioral skin tone (never darker/grayer than gen!)
                    let skinW = min(max((oLum - oSkinL * 0.35) / max(oSkinL * 0.30, 0.08), 0.0), 1.0)
                    tr = min(max(or + skinShiftR * skinW, 0.0), 1.0)
                    tg = min(max(og + skinShiftG * skinW, 0.0), 1.0)
                    tb = min(max(ob + skinShiftB * skinW, 0.0), 1.0)
                    let tLum = 0.299 * tr + 0.587 * tg + 0.114 * tb

                    if inLipFeather {
                        if distOut <= solidMargin {
                            w = 1.0
                        } else {
                            let t = 1.0 - (distOut - solidMargin) / featherRad
                            w = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
                        }
                        // Anti-Gray-Halo Guard on outer perioral skin: never let orig's lip-border shadow darken gen's clean skin!
                        if distOut > solidMargin && tLum < gLum && tLum > 0.12 {
                            let lift = min(1.08, gLum / tLum)
                            let liftBlend = min(1.0, (distOut - solidMargin) / max(1.5, featherRad * 0.55))
                            let effLift = 1.0 + (lift - 1.0) * liftBlend
                            tr = min(1.0, tr * effLift)
                            tg = min(1.0, tg * effLift)
                            tb = min(1.0, tb * effLift)
                        }
                    }

                    // [v27.4] Outer Source-Lip Overhang Eraser: wipes 100% of fuller swapped source lip rim
                    // sticking out above upper lip or below lower lip (eliminates double-lip overlap completely!)
                    if inOverhangZone {
                        let gRed = gr - (gg * 0.55 + gb * 0.45)
                        let tRed = tr - (tg * 0.55 + tb * 0.45)
                        let redExcess = gRed - tRed
                        let lumDrop = tLum - gLum
                        // [v28.10] Asymmetric upper/lower lip overhang thresholds: preserves natural upper Cupid's bow richness
                        // while wiping 100% of any lower-lip or corner overhang!
                        let isUpperRim = py < (minY + maxY) * 0.5
                        let redThresh: Float = isUpperRim ? 0.015 : 0.008
                        let lumThresh: Float = isUpperRim ? 0.018 : 0.012
                        if redExcess > redThresh || lumDrop > lumThresh {
                            let rt = min(max((redExcess - redThresh) / 0.028, 0.0), 1.0)
                            let lt = min(max((lumDrop - lumThresh) / 0.032, 0.0), 1.0)
                            let st = max(rt, lt)
                            let envT = 1.0 - min(max((distOut - solidMargin) / max(2.0, overhangRad - solidMargin), 0.0), 1.0)
                            let envS = envT * envT * (3.0 - 2.0 * envT)
                            let overW = (st * st * (3.0 - 2.0 * st)) * envS
                            w = max(w, overW)
                        }
                    }

                    // [v24.13] Precision Corner-Speck Eraser (wipes 100% of even faint 3px dark/pink corner specks with ZERO gray halo!):
                    if inCornerZone {
                        let dotDrop = tLum - gLum
                        let lipTailExcess = (gr - gg) - (tr - tg)
                        if dotDrop > 0.003 || lipTailExcess > 0.012 {
                            let dtL = min(max((dotDrop - 0.003) / 0.016, 0.0), 1.0)
                            let dtR = min(max((lipTailExcess - 0.012) / 0.032, 0.0), 1.0)
                            let dt = max(dtL, dtR)
                            // Flat 1.0 core inside dc <= 0.62, silky smoothstep fade 0.62..1.0
                            let ct = 1.0 - min(max((dc - 0.62) / 0.38, 0.0), 1.0)
                            let cEnv = ct * ct * (3.0 - 2.0 * ct)
                            let dotW = min(1.0, (dt * 0.65 + dt * dt * (3.0 - 2.0 * dt) * 0.35) * cEnv)
                            w = max(w, dotW)
                        }
                    }
                }

                if w > 0.004 {
                    let invW = 1.0 - w
                    gen[idx]             = gr * invW + tr * w
                    gen[plane + idx]     = gg * invW + tg * w
                    gen[2 * plane + idx] = gb * invW + tb * w
                }
            }
        }
    }

    /// [v24.7] Pre-Swap Pose & Expression-Invariant Lip-Crease & Corner-Liner Neutralizer:
    /// Runs ONLY on `swapInput256` BEFORE `HyperSwap 1A` (never modifies `orig256`).
    /// Uses wider perpendicular sampling (+-3.0px / +-4.5px) + 96% flattening so the old higher lip-parting line
    /// & black corner tips from the original video NEVER leave a static upper ghost ridge above the source lip seam!
    /// [v25.6] Roll-Invariant Pre-Swap Lip-Proportion & Cavity-Shift Warp (runs ONLY on `swapInput256` when `!useVideoMouth`):
    /// Instead of painting a flat matte pillow (which erased lip gloss & teeth/mouth cavity in v25.5),
    /// this performs a pure bilinear vertical geometric remap strictly inside `outerLipPolygon`:
    /// - When the original video has a very thin/high upper lip (`origUpperRatio < 0.40`), it smoothly stretches
    ///   the upper lip downward toward a balanced anatomical ratio (~0.42), translates the ENTIRE mouth cavity &
    ///   real white teeth 1:1 rigidly downward (100% preserving teeth & dark cavity!), and gently compresses the
    ///   lower lip while keeping 100% of real 3D lip gloss, specular reflections, and outer mouth corners intact!
    /// - Result: `HyperSwap 256` + `RestoreFormer++ 512` receive matching upper-lip height & mouth-opening geometry,
    ///   synthesizing ONE unbroken glossy source upper lip, ONE crisp open mouth cavity with teeth, and ONE lower lip!
    static func neutralizePreSwapLipCrease(_ img: inout [Float],
                                           size: Int,
                                           outerLipPolygon: [CGPoint],
                                           innerLipPolygon: [CGPoint]) {
        let plane = size * size
        guard img.count == plane * 3, outerLipPolygon.count >= 8, innerLipPolygon.count >= 8 else { return }

        // Find left & right outer mouth corners for roll-invariant local coordinate frame (u along mouth, v downward)
        var lcX = Float.greatestFiniteMagnitude, lcY: Float = 0
        var rcX = -Float.greatestFiniteMagnitude, rcY: Float = 0
        var tMinX = Float.greatestFiniteMagnitude, tMaxX = -Float.greatestFiniteMagnitude
        var tMinY = Float.greatestFiniteMagnitude, tMaxY = -Float.greatestFiniteMagnitude
        for p in outerLipPolygon {
            let px = Float(p.x), py = Float(p.y)
            if px < lcX { lcX = px; lcY = py }
            if px > rcX { rcX = px; rcY = py }
            if px < tMinX { tMinX = px }; if px > tMaxX { tMaxX = px }
            if py < tMinY { tMinY = py }; if py > tMaxY { tMaxY = py }
        }
        let mdx = rcX - lcX, mdy = rcY - lcY
        let mLen = max(12.0, hypot(mdx, mdy))
        let ux = mdx / mLen, uy = mdy / mLen
        let vx = -uy, vy = ux // downward perpendicular unit vector

        // Convert outer & inner lip polygons to local (u, v) coordinates
        var outUV: [(Float, Float)] = []
        outUV.reserveCapacity(outerLipPolygon.count)
        for p in outerLipPolygon {
            let dx = Float(p.x) - lcX, dy = Float(p.y) - lcY
            outUV.append((dx * ux + dy * uy, dx * vx + dy * vy))
        }
        var inUV: [(Float, Float)] = []
        inUV.reserveCapacity(innerLipPolygon.count)
        for p in innerLipPolygon {
            let dx = Float(p.x) - lcX, dy = Float(p.y) - lcY
            inUV.append((dx * ux + dy * uy, dx * vx + dy * vy))
        }

        // Helper: find min/max v of a closed polygon at horizontal coordinate `u`
        func verticalBounds(at u: Float, poly: [(Float, Float)]) -> (Float, Float)? {
            var vMin = Float.greatestFiniteMagnitude
            var vMax = -Float.greatestFiniteMagnitude
            var hits = 0
            let n = poly.count
            for i in 0..<n {
                let a = poly[i], b = poly[(i + 1) % n]
                let u0 = a.0, u1 = b.0
                if (u0 <= u && u1 >= u) || (u1 <= u && u0 >= u) {
                    let du = u1 - u0
                    if abs(du) < 1e-4 { continue }
                    let t = (u - u0) / du
                    if t >= 0.0 && t <= 1.0 {
                        let v = a.1 + t * (b.1 - a.1)
                        if v < vMin { vMin = v }
                        if v > vMax { vMax = v }
                        hits += 1
                    }
                }
            }
            return hits >= 2 ? (vMin, vMax) : nil
        }

        // Build fast 1D lookup table along u in [0 .. mLen] (1-pixel bins)
        let bins = max(16, Int(ceil(mLen)) + 2)
        var vTopArr   = [Float](repeating: 0, count: bins)
        var vBotArr   = [Float](repeating: 0, count: bins)
        var vInTopArr = [Float](repeating: 0, count: bins)
        var vInBotArr = [Float](repeating: 0, count: bins)
        var validArr  = [Bool](repeating: false, count: bins)

        var ratioSum: Float = 0, ratioCnt: Float = 0
        for b in 0..<bins {
            let u = Float(b)
            guard let (ot, ob) = verticalBounds(at: u, poly: outUV), ob - ot > 2.0 else { continue }
            vTopArr[b] = ot
            vBotArr[b] = ob
            if let (it, ib) = verticalBounds(at: u, poly: inUV) {
                vInTopArr[b] = min(max(it, ot + 0.5), ob - 0.5)
                vInBotArr[b] = min(max(ib, vInTopArr[b]), ob - 0.5)
            } else {
                let mid = 0.5 * (ot + ob)
                vInTopArr[b] = mid
                vInBotArr[b] = mid
            }
            validArr[b] = true
            let uNorm = u / mLen
            if uNorm >= 0.30 && uNorm <= 0.70 {
                let h = ob - ot
                ratioSum += (vInTopArr[b] - ot) / h
                ratioCnt += 1.0
            }
        }
        guard ratioCnt >= 3.0 else { return }
        let origUpperRatio = ratioSum / ratioCnt
        // Only warp downward when original video's upper lip is thinner/higher than balanced source proportion (~0.42)
        let targetUpperRatio: Float = 0.42
        let deltaRatio = min(0.18, max(0.0, targetUpperRatio - origUpperRatio))
        guard deltaRatio > 0.015 else { return }

        let pad = 4
        let bx0 = max(1, Int(floor(tMinX)) - pad)
        let bx1 = min(size - 2, Int(ceil(tMaxX)) + pad)
        let by0 = max(1, Int(floor(tMinY)) - pad)
        let by1 = min(size - 2, Int(ceil(tMaxY)) + pad)
        guard bx1 > bx0 && by1 > by0 else { return }

        let src = img
        @inline(__always)
        func sampleBilinear(_ fx: Float, _ fy: Float) -> (Float, Float, Float) {
            let cx = min(max(fx, 0.0), Float(size - 1) - 1e-3)
            let cy = min(max(fy, 0.0), Float(size - 1) - 1e-3)
            let x0 = Int(cx), y0 = Int(cy)
            let x1 = min(x0 + 1, size - 1), y1 = min(y0 + 1, size - 1)
            let ax = cx - Float(x0), ay = cy - Float(y0)
            let w00 = (1.0 - ax) * (1.0 - ay)
            let w10 = ax * (1.0 - ay)
            let w01 = (1.0 - ax) * ay
            let w11 = ax * ay
            let i00 = y0 * size + x0, i10 = y0 * size + x1
            let i01 = y1 * size + x0, i11 = y1 * size + x1
            let r = src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11
            let g = src[plane + i00] * w00 + src[plane + i10] * w10 + src[plane + i01] * w01 + src[plane + i11] * w11
            let b = src[2 * plane + i00] * w00 + src[2 * plane + i10] * w10 + src[2 * plane + i01] * w01 + src[2 * plane + i11] * w11
            return (r, g, b)
        }

        for y in by0...by1 {
            let py = Float(y) + 0.5
            let row = y * size
            for x in bx0...bx1 {
                let px = Float(x) + 0.5
                let dx = px - lcX, dy = py - lcY
                let u = dx * ux + dy * uy
                let v = dx * vx + dy * vy
                let bi = Int(u.rounded())
                guard bi >= 1 && bi < bins - 1 && validArr[bi] else { continue }

                let vTop = vTopArr[bi], vBot = vBotArr[bi]
                guard v > vTop && v < vBot else { continue }

                let vInT = vInTopArr[bi], vInB = vInBotArr[bi]
                let mouthH = vBot - vTop
                let uNorm = min(max(u / mLen, 0.0), 1.0)
                let horizEnv = pow(sin(Float.pi * uNorm), 0.78)
                var sh = deltaRatio * mouthH * horizEnv
                // Keep lower lip at least 24% of total mouth height so it stays plump & glossy
                let maxSh = max(0.0, (vBot - 0.24 * mouthH) - vInB)
                sh = min(sh, maxSh)
                if sh < 0.15 { continue }

                let dstInT = vInT + sh
                let dstInB = vInB + sh
                let vSrc: Float
                if v < dstInT {
                    // Upper lip: smoothly stretched downward from [vTop .. vInT] -> [vTop .. dstInT]
                    vSrc = vTop + (v - vTop) * (vInT - vTop) / max(0.5, dstInT - vTop)
                } else if v <= dstInB {
                    // Inner mouth cavity & teeth: 1:1 rigid downward translation (100% crisp teeth & dark cavity!)
                    vSrc = v - sh
                } else {
                    // Lower lip: smoothly compressed into [dstInB .. vBot]
                    vSrc = vInB + (v - dstInB) * (vBot - vInB) / max(0.5, vBot - dstInB)
                }

                let sx = lcX + u * ux + vSrc * vx - 0.5
                let sy = lcY + u * uy + vSrc * vy - 0.5
                let (nr, ng, nb) = sampleBilinear(sx, sy)
                let idx = row + x
                img[idx]             = nr
                img[plane + idx]     = ng
                img[2 * plane + idx] = nb
            }
        }
    }

    /// [v24.7] Pre-Swap Open-Eye Floating Fake-Eyelash Neutralizer:
    /// Runs ONLY on `swapInput256` when eyes are clearly OPEN (`eyeOpenRatio > 0.45`; 100% bypassed when blinking/closed!).
    /// Softens tall dark false-eyelash tips sitting 1.5..6.0px ABOVE the upper eyelid arch toward local upper-eyelid skin,
    /// so `HyperSwap 1A` generates ONE cohesive lashline rooted directly on the source person's eyelid (ZERO floating gap!).
    static func neutralizeFloatingFakeLashes(_ img: inout [Float],
                                             size: Int,
                                             leftEye: [CGPoint],
                                             rightEye: [CGPoint],
                                             eyeOpenRatio: Float) {
        let plane = size * size
        guard eyeOpenRatio > 0.45, img.count == plane * 3 else { return }
        let openGate = min(1.0, max(0.0, (eyeOpenRatio - 0.45) / 0.18))
        let scale = Float(size) / 256.0
        let src = img

        for eyePoly in [leftEye, rightEye] {
            guard eyePoly.count >= 8 else { continue }
            var minX = Float.greatestFiniteMagnitude, maxX = -Float.greatestFiniteMagnitude
            var minY = Float.greatestFiniteMagnitude, maxY = -Float.greatestFiniteMagnitude
            for p in eyePoly {
                let px = Float(p.x), py = Float(p.y)
                if px < minX { minX = px }; if px > maxX { maxX = px }
                if py < minY { minY = py }; if py > maxY { maxY = py }
            }
            let ew = max(8.0, maxX - minX)
            let eh = max(2.0, maxY - minY)
            // Only act when this individual eye is genuinely open (protects winking eye!)
            if (eh / ew) < 0.22 { continue }

            let bandMin = max(1.4, 1.6 * scale)
            let bandMax = max(4.2, 5.8 * scale)
            let skinOff1 = max(5.5, 6.8 * scale)
            let skinOff2 = max(7.5, 9.2 * scale)

            let x0 = max(3, Int(minX - ew * 0.14))
            let x1 = min(size - 4, Int(maxX + ew * 0.14))
            guard x1 > x0 else { continue }

            // Compute upper-eyelid arch Y(x) by finding the minimum Y among polygon points nearest x
            for x in x0...x1 {
                let px = Float(x) + 0.5
                var upperY = Float.greatestFiniteMagnitude
                let n = eyePoly.count
                for k in 0..<n {
                    let a = eyePoly[k], b = eyePoly[(k + 1) % n]
                    let ax = Float(a.x), ay = Float(a.y), bx = Float(b.x), by = Float(b.y)
                    let lo = min(ax, bx), hi = max(ax, bx)
                    if px >= lo - 0.5 && px <= hi + 0.5 {
                        let span = abs(bx - ax)
                        let t = span > 1e-3 ? min(max((px - ax) / (bx - ax), 0.0), 1.0) : 0.5
                        let iy = ay + t * (by - ay)
                        if iy < upperY { upperY = iy }
                    }
                }
                // Extend softly to outer lash wing beyond eye corner
                if upperY > Float(size) {
                    let cY = (px < minX) ? minY + eh * 0.35 : minY + eh * 0.35
                    upperY = cY
                }

                // Sample clean upper-eyelid skin right above the lash tips (strictly below eyebrow!)
                let sy1 = max(2, Int((upperY - skinOff1).rounded()))
                let sy2 = max(2, Int((upperY - skinOff2).rounded()))
                let i1 = sy1 * size + x
                let i2 = sy2 * size + x
                let skR = 0.5 * (src[i1] + src[i2])
                let skG = 0.5 * (src[plane + i1] + src[plane + i2])
                let skB = 0.5 * (src[2 * plane + i1] + src[2 * plane + i2])
                let skL = 0.299 * skR + 0.587 * skG + 0.114 * skB
                // Skip if sampled upper reference is dark hair/eyebrow
                if skL < 0.36 { continue }

                // Horizontal edge taper at inner/outer eye bounds
                let u = (px - (minX - ew * 0.14)) / max(1.0, ew * 1.28)
                let hEdge = min(min(u / 0.15, (1.0 - u) / 0.15), 1.0)
                let hSmooth = hEdge * hEdge * (3.0 - 2.0 * hEdge)

                let yStart = max(2, Int(floor(upperY - bandMax)))
                let yEnd = min(size - 3, Int(ceil(upperY - bandMin)))
                if yEnd < yStart { continue }

                for y in yStart...yEnd {
                    let py = Float(y) + 0.5
                    let above = upperY - py
                    if above < bandMin || above > bandMax { continue }
                    let idx = y * size + x
                    let r = src[idx], g = src[plane + idx], b = src[2 * plane + idx]
                    let lum = 0.299 * r + 0.587 * g + 0.114 * b
                    let darkDrop = skL - lum
                    if darkDrop <= 0.065 { continue }

                    let dt = min(max((darkDrop - 0.065) / 0.16, 0.0), 1.0)
                    let darkS = dt * dt * (3.0 - 2.0 * dt)
                    // Smooth vertical ramp: 0 at lash root (bandMin), peaks in floating lash-tip zone, fades to 0 at bandMax
                    let vIn = min(max((above - bandMin) / max(0.8, 1.4 * scale), 0.0), 1.0)
                    let vOut = 1.0 - min(max((above - bandMax * 0.65) / max(0.8, bandMax * 0.35), 0.0), 1.0)
                    let vEnv = vIn * vOut
                    let w = min(0.80, darkS * vEnv * hSmooth * openGate * 0.85)
                    let invW = 1.0 - w
                    img[idx]             = r * invW + skR * w
                    img[plane + idx]     = g * invW + skG * w
                    img[2 * plane + idx] = b * invW + skB * w
                }
            }
        }
    }

    /// [v24.7] Zero-Blur Crisp 512px Source-Lip Polish (useVideoMouth == false):
    /// 1) Removes v24.5's 3x3 box-blur completely so lips stay 100% crisp & single-layer (zero misty haze!).
    /// 2) Applies a subtle positive-only 512px lip-body & gloss micro-clarity lift strictly inside the lips.
    /// 3) Gently warms any tiny remaining dark seam pixel without ever blurring or creating an outer halo.
    static func warpSourceLipsToVideoContour(orig: [Float],
                                             gen: inout [Float],
                                             size: Int,
                                             outerLipPolygon: [CGPoint],
                                             innerLipPolygon: [CGPoint] = []) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3, outerLipPolygon.count >= 8 else { return }

        var tMinX = Float.greatestFiniteMagnitude, tMaxX = -Float.greatestFiniteMagnitude
        var tMinY = Float.greatestFiniteMagnitude, tMaxY = -Float.greatestFiniteMagnitude
        for p in outerLipPolygon {
            let px = Float(p.x), py = Float(p.y)
            if px < tMinX { tMinX = px }; if px > tMaxX { tMaxX = px }
            if py < tMinY { tMinY = py }; if py > tMaxY { tMaxY = py }
        }
        let cy = (tMinY + tMaxY) * 0.5

        let hasInner = innerLipPolygon.count >= 6
        var inMinY = Float.greatestFiniteMagnitude, inMaxY = -Float.greatestFiniteMagnitude
        if hasInner {
            for p in innerLipPolygon {
                let py = Float(p.y)
                if py < inMinY { inMinY = py }; if py > inMaxY { inMaxY = py }
            }
        }
        let innerH = hasInner ? max(0.0, inMaxY - inMinY) : 0.0
        let wideOpen = hasInner && (innerH > Float(size) * 0.048)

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

        let scale = Float(size) / 512.0
        let bx0 = max(2, Int(tMinX) - 4)
        let bx1 = min(size - 3, Int(tMaxX) + 4)
        let by0 = max(2, Int(tMinY) - 4)
        let by1 = min(size - 3, Int(tMaxY) + 4)
        guard bx1 > bx0 && by1 > by0 else { return }

        var lipR: Float = 0, lipG: Float = 0, lipB: Float = 0, lipC: Float = 0
        for y in stride(from: by0, through: by1, by: 2) {
            let py = Float(y) + 0.5
            let row = y * size
            for x in stride(from: bx0, through: bx1, by: 2) {
                let px = Float(x) + 0.5
                if !pointInPoly(px, py, outerLipPolygon) { continue }
                if hasInner && innerH > Float(size) * 0.015 && pointInPoly(px, py, innerLipPolygon) { continue }
                let i = row + x
                let r = gen[i], g = gen[plane + i], b = gen[2 * plane + i]
                let lum = 0.299 * r + 0.587 * g + 0.114 * b
                let redness = r - (g * 0.58 + b * 0.42)
                if lum > 0.30 && lum < 0.84 && redness > 0.075 {
                    lipR += r; lipG += g; lipB += b; lipC += 1
                }
            }
        }
        guard lipC >= 8 else { return }
        let pureLipR = lipR / lipC, pureLipG = lipG / lipC, pureLipB = lipB / lipC
        let pureLipL = 0.299 * pureLipR + 0.587 * pureLipG + 0.114 * pureLipB

        let srcCopy = gen
        let seamBand = max(2.0, 3.2 * scale)

        for y in by0...by1 {
            let py = Float(y) + 0.5
            let row = y * size
            for x in bx0...bx1 {
                let px = Float(x) + 0.5
                if !pointInPoly(px, py, outerLipPolygon) { continue }
                let idx = row + x
                let gr = srcCopy[idx], gg = srcCopy[plane + idx], gb = srcCopy[2 * plane + idx]
                let gL = 0.299 * gr + 0.587 * gg + 0.114 * gb

                // Protect white/ivory teeth 100%
                let maxC = max(gr, max(gg, gb)), minC = min(gr, min(gg, gb))
                let sat = maxC > 1e-4 ? (maxC - minC) / maxC : 0.0
                if gL > 0.42 && sat < 0.22 { continue }

                let distSeam = hasInner ? minDistToPoly(px, py, innerLipPolygon) : abs(py - cy)
                if wideOpen && pointInPoly(px, py, innerLipPolygon) && distSeam > max(1.5, 2.2 * scale) {
                    continue
                }

                // [v24.16] True 1D Vertical-Interpolation Black/Brown Lip-Line Eraser (512px, runs AFTER optical flow & sharpen):
                // Completely erases ANY residual dark/black/brown horizontal video-lip line along `innerLipPolygon`
                // by interpolating from `gen`'s OWN clean rosy upper & lower lip pixels 5..8px directly above & below!
                let oR = orig[idx], oG = orig[plane + idx], oB = orig[2 * plane + idx]
                let oRedness = oR - (oG * 0.55 + oB * 0.45)
                let isRealTeethZone = hasInner && innerH > Float(size) * 0.015 && pointInPoly(px, py, innerLipPolygon) && oRedness < 0.055
                // [v25.6] Pre-swap vertical proportion warp aligns the seam & teeth cleanly before HyperSwap,
                // so skip erasing along orig's old higher innerLipPolygon (which would soften the upper lip!).
                let eraseBand = max(2.4, 3.2 * scale)
                if false && !wideOpen && !isRealTeethZone && distSeam <= eraseBand {
                    let offA = max(3, Int((4.0 * scale).rounded()))
                    let offB = max(5, Int((6.0 * scale).rounded()))
                    let yU1 = max(0, y - offA), yU2 = max(0, y - offB)
                    let yD1 = min(size - 1, y + offA), yD2 = min(size - 1, y + offB)
                    let iU1 = yU1 * size + x, iU2 = yU2 * size + x
                    let iD1 = yD1 * size + x, iD2 = yD2 * size + x
                    let upR = 0.5 * (srcCopy[iU1] + srcCopy[iU2])
                    let upG = 0.5 * (srcCopy[plane + iU1] + srcCopy[plane + iU2])
                    let upB = 0.5 * (srcCopy[2 * plane + iU1] + srcCopy[2 * plane + iU2])
                    let dnR = 0.5 * (srcCopy[iD1] + srcCopy[iD2])
                    let dnG = 0.5 * (srcCopy[plane + iD1] + srcCopy[plane + iD2])
                    let dnB = 0.5 * (srcCopy[2 * plane + iD1] + srcCopy[2 * plane + iD2])
                    let surrR = 0.5 * (upR + dnR)
                    let surrG = 0.5 * (upG + dnG)
                    let surrB = 0.5 * (upB + dnB)
                    let surrL = 0.299 * surrR + 0.587 * surrG + 0.114 * surrB
                    let darkDrop = surrL - gL
                    if darkDrop > 0.022 && surrL > 0.26 {
                        let dt = min(max((darkDrop - 0.010) / 0.072, 0.0), 1.0)
                        let dSmooth = dt * dt * (3.0 - 2.0 * dt)
                        let sT = 1.0 - min(max(distSeam / eraseBand, 0.0), 1.0)
                        let sEnv = sT * sT * (3.0 - 2.0 * sT)
                        let rosyR = min(1.0, surrR * 0.985)
                        let rosyG = min(1.0, surrG * 0.945)
                        let rosyB = min(1.0, surrB * 0.945)
                        let w = min(0.98, (dSmooth * 0.72 + dt * 0.28) * sEnv)
                        let invW = 1.0 - w
                        gen[idx]             = gr * invW + rosyR * w
                        gen[plane + idx]     = gg * invW + rosyG * w
                        gen[2 * plane + idx] = gb * invW + rosyB * w
                        continue
                    }
                }
                // 2) Crisp 512px source-lip body, gloss & inner-edge clarity (keeps both lips sharp right to their parting line!)
                if gL > 0.22 {
                    let dOut = minDistToPoly(px, py, outerLipPolygon)
                    if dOut > max(1.2, 1.5 * scale) {
                        let lAvg = 0.25 * (
                            (0.299 * srcCopy[idx - 1] + 0.587 * srcCopy[plane + idx - 1] + 0.114 * srcCopy[2 * plane + idx - 1]) +
                            (0.299 * srcCopy[idx + 1] + 0.587 * srcCopy[plane + idx + 1] + 0.114 * srcCopy[2 * plane + idx + 1]) +
                            (0.299 * srcCopy[idx - size] + 0.587 * srcCopy[plane + idx - size] + 0.114 * srcCopy[2 * plane + idx - size]) +
                            (0.299 * srcCopy[idx + size] + 0.587 * srcCopy[plane + idx + size] + 0.114 * srcCopy[2 * plane + idx + size])
                        )
                        let detail = gL - lAvg
                        let boost: Float = detail > 0.002 ? min(0.062, detail * 0.65) : max(-0.024, detail * 0.30)
                        gen[idx]             = min(max(gr + boost, 0.0), 1.0)
                        gen[plane + idx]     = min(max(gg + boost, 0.0), 1.0)
                        gen[2 * plane + idx] = min(max(gb + boost, 0.0), 1.0)
                    }
                }
            }
        }
    }


    /// [v25.3] 40-Landmark Piecewise-Affine Source-Lip Retargeting (0 MB extra AI RAM, < 1.5ms/frame):
    /// Warps the ACTUAL source photo's upper & lower lip rings (`srcOuterLips` <-> `srcInnerLips` from `srcCrop256`)
    /// directly onto the video frame's exact 40 `face_mesh_478` lip landmarks (`dstOuterLips` <-> `dstInnerLips`).
    /// - Upper lip is 1 single unbroken piece of the source photo's upper lip (ZERO original-video lip cut or 3-lip artifact!).
    /// - Lower lip is 1 single unbroken piece of the source photo's lower lip.
    /// - Inner mouth opening (`dstInnerLips`) stays strictly between the two warped lips for crisp 1080p teeth.
    /// - Perioral outer feather skirt (`dstOuter` -> `dstOuterPad`) matches exposure/color seamlessly to `gen`'s skin.
    @discardableResult
    static func retargetSourceLips40Pt(srcCrop256: [Float],
                                       srcOuterLips: [CGPoint],
                                       srcInnerLips: [CGPoint],
                                       orig: [Float],
                                       gen: inout [Float],
                                       size: Int,
                                       dstOuterLips: [CGPoint],
                                       dstInnerLips: [CGPoint]) -> Bool {
        let srcSize = 256
        let srcPlane = srcSize * srcSize
        let plane = size * size
        let n = dstOuterLips.count
        guard srcCrop256.count == srcPlane * 3,
              orig.count == plane * 3,
              gen.count == plane * 3,
              n >= 12,
              srcOuterLips.count == n,
              srcInnerLips.count == n,
              dstInnerLips.count == n else { return false }

        // Compute mouth centers & outer feather rings (expanded radially outward along lip normal)
        var sCx: Float = 0, sCy: Float = 0, dCx: Float = 0, dCy: Float = 0
        var dMinX = Float.greatestFiniteMagnitude, dMaxX = -Float.greatestFiniteMagnitude
        var dMinY = Float.greatestFiniteMagnitude, dMaxY = -Float.greatestFiniteMagnitude
        for i in 0..<n {
            sCx += Float(srcOuterLips[i].x); sCy += Float(srcOuterLips[i].y)
            let dx = Float(dstOuterLips[i].x), dy = Float(dstOuterLips[i].y)
            dCx += dx; dCy += dy
            if dx < dMinX { dMinX = dx }; if dx > dMaxX { dMaxX = dx }
            if dy < dMinY { dMinY = dy }; if dy > dMaxY { dMaxY = dy }
        }
        sCx /= Float(n); sCy /= Float(n)
        dCx /= Float(n); dCy /= Float(n)
        let dMouthW = max(12.0, dMaxX - dMinX)
        let dMouthH = max(6.0, dMaxY - dMinY)
        guard dMouthW > 8.0 && dMouthH > 4.0 else { return false }

        let scale = Float(size) / 512.0
        let dstPadPx = max(3.6, min(6.2, 4.6 * scale))
        let srcPadPx: Float = 2.4

        func expandRing(_ poly: [CGPoint], cx: Float, cy: Float, pad: Float) -> [CGPoint] {
            var out = [CGPoint]()
            out.reserveCapacity(poly.count)
            for p in poly {
                let vx = Float(p.x) - cx
                let vy = Float(p.y) - cy
                let len = max(1.0, hypot(vx, vy))
                out.append(CGPoint(x: CGFloat(Float(p.x) + (vx / len) * pad),
                                   y: CGFloat(Float(p.y) + (vy / len) * pad)))
            }
            return out
        }

        let srcPadLips = expandRing(srcOuterLips, cx: sCx, cy: sCy, pad: srcPadPx)
        let dstPadLips = expandRing(dstOuterLips, cx: dCx, cy: dCy, pad: dstPadPx)

        @inline(__always)
        func sampleSrcBilinear(_ fx: Float, _ fy: Float) -> (Float, Float, Float) {
            let cx = min(max(fx, 0.0), Float(srcSize - 1) - 0.001)
            let cy = min(max(fy, 0.0), Float(srcSize - 1) - 0.001)
            let x0 = Int(cx), y0 = Int(cy)
            let dx = cx - Float(x0), dy = cy - Float(y0)
            let w00 = (1.0 - dx) * (1.0 - dy), w10 = dx * (1.0 - dy)
            let w01 = (1.0 - dx) * dy,         w11 = dx * dy
            let i00 = y0 * srcSize + x0, i10 = i00 + 1, i01 = i00 + srcSize, i11 = i01 + 1
            let r = srcCrop256[i00] * w00 + srcCrop256[i10] * w10 + srcCrop256[i01] * w01 + srcCrop256[i11] * w11
            let g = srcCrop256[srcPlane + i00] * w00 + srcCrop256[srcPlane + i10] * w10 + srcCrop256[srcPlane + i01] * w01 + srcCrop256[srcPlane + i11] * w11
            let b = srcCrop256[2 * srcPlane + i00] * w00 + srcCrop256[2 * srcPlane + i10] * w10 + srcCrop256[2 * srcPlane + i01] * w01 + srcCrop256[2 * srcPlane + i11] * w11
            return (r, g, b)
        }

        // Measure perioral skin lighting gain (source photo vs current swapped face) so lip brightness & tint melt seamlessly
        var sSkinR: Float = 0, sSkinG: Float = 0, sSkinB: Float = 0, sSkinC: Float = 0
        var dSkinR: Float = 0, dSkinG: Float = 0, dSkinB: Float = 0, dSkinC: Float = 0
        for i in 0..<n {
            let sp = srcPadLips[i]
            let sc = sampleSrcBilinear(Float(sp.x), Float(sp.y))
            sSkinR += sc.0; sSkinG += sc.1; sSkinB += sc.2; sSkinC += 1
            let dp = dstPadLips[i]
            let dx = min(max(Int(Float(dp.x).rounded()), 0), size - 1)
            let dy = min(max(Int(Float(dp.y).rounded()), 0), size - 1)
            let idx = dy * size + dx
            dSkinR += gen[idx]; dSkinG += gen[plane + idx]; dSkinB += gen[2 * plane + idx]; dSkinC += 1
        }
        let gainR: Float = (sSkinC > 4 && dSkinC > 4) ? min(max((dSkinR / dSkinC) / max(sSkinR / sSkinC, 0.08), 0.72), 1.38) : 1.0
        let gainG: Float = (sSkinC > 4 && dSkinC > 4) ? min(max((dSkinG / dSkinC) / max(sSkinG / sSkinC, 0.08), 0.72), 1.38) : 1.0
        let gainB: Float = (sSkinC > 4 && dSkinC > 4) ? min(max((dSkinB / dSkinC) / max(sSkinB / sSkinC, 0.08), 0.72), 1.38) : 1.0

        // Blend lighting gain at 72% inside lip tissue (keeps true source lip color while matching video exposure)
        // and 100% in the perioral outer skirt (zero halo!).
        let lipGainR: Float = 1.0 + (gainR - 1.0) * 0.72
        let lipGainG: Float = 1.0 + (gainG - 1.0) * 0.72
        let lipGainB: Float = 1.0 + (gainB - 1.0) * 0.72

        // Bounding box in destination face coordinates
        let bx0 = max(2, Int(floor(dMinX - dstPadPx - 2.0)))
        let bx1 = min(size - 3, Int(ceil(dMaxX + dstPadPx + 2.0)))
        let by0 = max(2, Int(floor(dMinY - dstPadPx - 2.0)))
        let by1 = min(size - 3, Int(ceil(dMaxY + dstPadPx + 2.0)))
        let bw = bx1 - bx0 + 1
        let bh = by1 - by0 + 1
        guard bw > 2 && bh > 2 else { return false }

        var accR = [Float](repeating: 0, count: bw * bh)
        var accG = [Float](repeating: 0, count: bw * bh)
        var accB = [Float](repeating: 0, count: bw * bh)
        var accA = [Float](repeating: 0, count: bw * bh)
        var accW = [Float](repeating: 0, count: bw * bh)

        // Rasterize one destination triangle (d0, d1, d2) sampling source triangle (s0, s1, s2) with vertex alphas (a0, a1, a2)
        func rasterizeTri(_ d0: CGPoint, _ d1: CGPoint, _ d2: CGPoint,
                          _ s0: CGPoint, _ s1: CGPoint, _ s2: CGPoint,
                          _ a0: Float, _ a1: Float, _ a2: Float,
                          isSkirt: Bool) {
            let x0 = Float(d0.x), y0 = Float(d0.y)
            let x1 = Float(d1.x), y1 = Float(d1.y)
            let x2 = Float(d2.x), y2 = Float(d2.y)
            let det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            guard abs(det) > 0.08 else { return }
            let invDet = 1.0 / det

            let minX = max(bx0, Int(floor(min(x0, min(x1, x2)))))
            let maxX = min(bx1, Int(ceil(max(x0, max(x1, x2)))))
            let minY = max(by0, Int(floor(min(y0, min(y1, y2)))))
            let maxY = min(by1, Int(ceil(max(y0, max(y1, y2)))))
            guard maxX >= minX && maxY >= minY else { return }

            let sx0 = Float(s0.x), sy0 = Float(s0.y)
            let sx1 = Float(s1.x), sy1 = Float(s1.y)
            let sx2 = Float(s2.x), sy2 = Float(s2.y)
            let gR = isSkirt ? gainR : lipGainR
            let gG = isSkirt ? gainG : lipGainG
            let gB = isSkirt ? gainB : lipGainB

            for y in minY...maxY {
                let py = Float(y) + 0.5
                let ly = (y - by0) * bw
                for x in minX...maxX {
                    let px = Float(x) + 0.5
                    let l0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) * invDet
                    if l0 < -0.002 { continue }
                    let l1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) * invDet
                    if l1 < -0.002 { continue }
                    let l2 = 1.0 - l0 - l1
                    if l2 < -0.002 { continue }

                    let u = min(max(l0, 0.0), 1.0)
                    let v = min(max(l1, 0.0), 1.0)
                    let w = max(0.0, 1.0 - u - v)
                    let rawA = u * a0 + v * a1 + w * a2
                    let alpha = isSkirt ? (rawA * rawA * (3.0 - 2.0 * rawA)) : rawA
                    if alpha <= 0.004 { continue }

                    let fx = u * sx0 + v * sx1 + w * sx2
                    let fy = u * sy0 + v * sy1 + w * sy2
                    let sc = sampleSrcBilinear(fx, fy)
                    let li = ly + (x - bx0)
                    // Keep highest-priority lip interior over outer skirt
                    let prio: Float = isSkirt ? 0.5 : 2.0
                    accR[li] += min(max(sc.0 * gR, 0.0), 1.0) * prio
                    accG[li] += min(max(sc.1 * gG, 0.0), 1.0) * prio
                    accB[li] += min(max(sc.2 * gB, 0.0), 1.0) * prio
                    accA[li] = max(accA[li], alpha)
                    accW[li] += prio
                }
            }
        }

        // 1) Outer perioral feather skirt: dstPad (alpha=0) <-> dstOuter (alpha=1)
        for k in 0..<n {
            let kn = (k + 1) % n
            rasterizeTri(dstPadLips[k], dstPadLips[kn], dstOuterLips[kn],
                         srcPadLips[k], srcPadLips[kn], srcOuterLips[kn],
                         0.0, 0.0, 1.0, isSkirt: true)
            rasterizeTri(dstPadLips[k], dstOuterLips[kn], dstOuterLips[k],
                         srcPadLips[k], srcOuterLips[kn], srcOuterLips[k],
                         0.0, 1.0, 1.0, isSkirt: true)
        }

        // 2) Solid 100% pure source lip body (upper lip + lower lip): dstOuter (alpha=1) <-> dstInner (alpha=1)
        for k in 0..<n {
            let kn = (k + 1) % n
            rasterizeTri(dstOuterLips[k], dstOuterLips[kn], dstInnerLips[kn],
                         srcOuterLips[k], srcOuterLips[kn], srcInnerLips[kn],
                         1.0, 1.0, 1.0, isSkirt: false)
            rasterizeTri(dstOuterLips[k], dstInnerLips[kn], dstInnerLips[k],
                         srcOuterLips[k], srcInnerLips[kn], srcInnerLips[k],
                         1.0, 1.0, 1.0, isSkirt: false)
        }

        // Composite warped source lips onto `gen`
        var painted = 0
        for ly in 0..<bh {
            let y = by0 + ly
            let row = y * size
            let lRow = ly * bw
            for lx in 0..<bw {
                let li = lRow + lx
                let wt = accW[li]
                let a = accA[li]
                if wt <= 0.001 || a <= 0.004 { continue }
                let invWt = 1.0 / wt
                let sr = accR[li] * invWt
                let sg = accG[li] * invWt
                let sb = accB[li] * invWt
                let idx = row + (bx0 + lx)
                let invA = 1.0 - a
                gen[idx]             = gen[idx]             * invA + sr * a
                gen[plane + idx]     = gen[plane + idx]     * invA + sg * a
                gen[2 * plane + idx] = gen[2 * plane + idx] * invA + sb * a
                painted += 1
            }
        }
        guard painted > 24 else { return false }

        // Crisp micro-clarity pass strictly inside solid lip body (a > 0.85) so 256->512 warped lips stay razor-sharp & glossy!
        let snap = gen
        for ly in 1..<(bh - 1) {
            let y = by0 + ly
            let row = y * size
            let lRow = ly * bw
            for lx in 1..<(bw - 1) {
                if accA[lRow + lx] < 0.85 { continue }
                let idx = row + (bx0 + lx)
                let r = snap[idx], g = snap[plane + idx], b = snap[2 * plane + idx]
                let lum = 0.299 * r + 0.587 * g + 0.114 * b
                let avg = 0.25 * (
                    (0.299 * snap[idx - 1] + 0.587 * snap[plane + idx - 1] + 0.114 * snap[2 * plane + idx - 1]) +
                    (0.299 * snap[idx + 1] + 0.587 * snap[plane + idx + 1] + 0.114 * snap[2 * plane + idx + 1]) +
                    (0.299 * snap[idx - size] + 0.587 * snap[plane + idx - size] + 0.114 * snap[2 * plane + idx - size]) +
                    (0.299 * snap[idx + size] + 0.587 * snap[plane + idx + size] + 0.114 * snap[2 * plane + idx + size])
                )
                let detail = min(max((lum - avg) * 0.50, -0.035), 0.055)
                gen[idx]             = min(max(r + detail, 0.0), 1.0)
                gen[plane + idx]     = min(max(g + detail, 0.0), 1.0)
                gen[2 * plane + idx] = min(max(b + detail, 0.0), 1.0)
            }
        }
        return true
    }

    /// [v24.11] True Zero-Resample Native 1080p Teeth & Inner-Lip Passthrough Cutout:
    /// Carves `mask -> 0.0` strictly inside the parted inner-mouth window right before `pasteBack` so
    /// the raw 1080p original video teeth & inner wet-lip edges pass through untouched (ZERO 512px resampling blur,
    /// ZERO temporal optical-flow blur!), while keeping both mouth corners at `mask = 1.0` so the corner-dot eraser holds 100%!
    static func carveNativeInnerMouthMask(orig: [Float],
                                          gen: [Float]? = nil,
                                          mask: inout [Float],
                                          size: Int,
                                          outerLipPolygon: [CGPoint],
                                          innerLipPolygon: [CGPoint],
                                          useVideoMouth: Bool,
                                          livePortraitActive: Bool = false,
                                          sourceLipRetargeted: Bool = false) {
        let plane = size * size
        guard orig.count == plane * 3, mask.count == plane,
              outerLipPolygon.count >= 6, innerLipPolygon.count >= 6 else { return }

        var outMinX = Float.greatestFiniteMagnitude, outMaxX = -Float.greatestFiniteMagnitude
        for p in outerLipPolygon {
            let px = Float(p.x)
            if px < outMinX { outMinX = px }
            if px > outMaxX { outMaxX = px }
        }
        let mouthW = max(14.0, outMaxX - outMinX)

        var outMinY = Float.greatestFiniteMagnitude, outMaxY = -Float.greatestFiniteMagnitude
        for p in outerLipPolygon {
            let py = Float(p.y)
            if py < outMinY { outMinY = py }
            if py > outMaxY { outMaxY = py }
        }
        var inMinX = Float.greatestFiniteMagnitude, inMaxX = -Float.greatestFiniteMagnitude
        var inMinY = Float.greatestFiniteMagnitude, inMaxY = -Float.greatestFiniteMagnitude
        for p in innerLipPolygon {
            let px = Float(p.x), py = Float(p.y)
            if px < inMinX { inMinX = px }; if px > inMaxX { inMaxX = px }
            if py < inMinY { inMinY = py }; if py > inMaxY { inMaxY = py }
        }
        let innerH = max(0.0, inMaxY - inMinY)
        // [v31.2] In ON mode (`useVideoMouth == true`), carve the entire outerLipPolygon at native 1080p.
        // In OFF mode (`!useVideoMouth`), carve ONLY the true inner mouth cavity & teeth strictly inside
        // `innerLipPolygon` (with upper/lower source-lip edge shields + orig-lip redness exclusion) so the
        // inner mouth is razor-sharp 1080p instead of blurry 256px HyperSwap smudge!
        if !useVideoMouth && innerH <= Float(size) * 0.010 { return }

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

        let scale = Float(size) / 512.0
        let pad = Int(ceil((useVideoMouth ? 14.0 : 5.5) * scale))
        let bx0 = max(2, Int(useVideoMouth ? outMinX : inMinX) - pad)
        let bx1 = min(size - 3, Int(useVideoMouth ? outMaxX : inMaxX) + pad)
        let by0 = max(2, Int(useVideoMouth ? outMinY : inMinY) - pad)
        let by1 = min(size - 3, Int(useVideoMouth ? outMaxY : inMaxY) + pad)
        let bw = bx1 - bx0 + 1
        let bh = by1 - by0 + 1
        guard bw > 2 && bh > 2 else { return }

        var rawCarve = [Float](repeating: 0, count: bw * bh)
        let wideOpen = innerH > Float(size) * 0.036

        for y in by0...by1 {
            let py = Float(y) + 0.5
            let ly = y - by0
            let row = y * size
            for x in bx0...bx1 {
                let px = Float(x) + 0.5
                let lx = x - bx0

                // [v27.4] Only apply cornerGuard to inner-mouth teeth carving (!useVideoMouth);
                // in useVideoMouth == true, carve the FULL outerLipPolygon smoothly including both mouth corners
                // (eliminates the discontinuous step jump at u=0.15 / u=0.85!).
                let u = min(max((px - outMinX) / mouthW, 0.0), 1.0)
                let cL = min(max((u - 0.08) / 0.08, 0.0), 1.0)
                let cR = min(max((0.92 - u) / 0.08, 0.0), 1.0)
                let cornerGuard = useVideoMouth ? Float(1.0) : min(cL * cL * (3.0 - 2.0 * cL), cR * cR * (3.0 - 2.0 * cR))
                if cornerGuard <= 0.01 { continue }

                let insideIn = pointInPoly(px, py, innerLipPolygon)
                let dEdge = minDistToPoly(px, py, innerLipPolygon)

                if useVideoMouth {
                    // [v24.16] ON mode: 100% NATIVE 1080p ORIGINAL VIDEO LIPS & TEETH!
                    // Carves mask -> 0.0 across the entire outerLipPolygon (with silky 2.8px border feather)
                    // while keeping the outer mouth corners (outside outerLipPolygon) at mask = 1.0 so the
                    // corner-dot eraser in `alignLipContourAndCorners` holds 100% with ZERO source-lip bleed!
                    // [v28.0] 100% Zero-Double-Lip Native Video Mouth Cutout:
                    // Carves mask -> 0.0 across outerLipPolygon + 2.5px solid margin, then feathers smoothly over 9.0px
                    // to +11.5px outside outerLipPolygon! Mathematically impossible for a fuller swapped lip to form a 2nd layer!
                    let insideOut = pointInPoly(px, py, outerLipPolygon)
                    let dOut = minDistToPoly(px, py, outerLipPolygon)
                    let sd: Float = insideOut ? -dOut : dOut
                    // [v28.8] Crisp 1.4..5.6px lip border (paired with v28.8 overhang eraser + temporally smoothed outerLipPolygon -> ZERO double-lip halo!)
                    let solidR: Float =  1.4 * scale
                    let fadeR: Float  =  5.6 * scale
                    if sd <= fadeR {
                        let t = 1.0 - min(max((sd - solidR) / max(1.0, fadeR - solidR), 0.0), 1.0)
                        let s = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
                        rawCarve[ly * bw + lx] = s
                    }
                } else if sourceLipRetargeted {
                    // [v25.3] 40-Landmark Source-Lip Retargeting active:
                    // Warped source upper & lower lips stop cleanly at `innerLipPolygon`, so carve strictly INSIDE
                    // `innerLipPolygon` (inset 0.6px) when parted (innerH > 1.1%) for razor-sharp 1080p teeth & cavity
                    // with ZERO chance of cutting across the source upper lip!
                    if !insideIn { continue }
                    guard innerH > Float(size) * 0.011 else { continue }
                    let inset = max(0.5, 0.7 * scale)
                    if dEdge < inset * 0.4 { continue }
                    let edgeRamp = min(1.0, max(0.0, (dEdge - inset * 0.4) / max(0.9, 1.3 * scale)))
                    let openRamp = min(1.0, (innerH / Float(size) - 0.011) / 0.010)
                    rawCarve[ly * bw + lx] = (edgeRamp * edgeRamp * (3.0 - 2.0 * edgeRamp)) * openRamp * cornerGuard
                } else {
                    // [v25.1] 2-Tier Zero-Split Source-Lip Protection (useVideoMouth == false):
                    // Tier 1 (closed or gently parted mouth): 0% carve -> mathematically impossible to slice the source upper lip
                    //        horizontally into 2 layers or stick its lower half onto the lower lip!
                    // Tier 2 (wide-open mouth showing full teeth): only carve strictly BELOW the source upper lip with a 100%
                    //        pink-lip shield across the upper 75% of the inner window so crisp 1080p teeth show cleanly with ZERO split!
                    if !insideIn { continue }
                    // [v31.2] Crisp 1080p Inner-Mouth Cavity & Teeth Passthrough for Source-Lip Mode (`!useVideoMouth`):
                    // Triggers even on slender parted lips (innerH > 1.0% of crop), lets BOTH dark mouth cavity
                    // (`oLum < 0.28`) and crisp white/ivory teeth (`oRedness < 0.055`) pass through cleanly,
                    // while shielding ONLY the top/bottom swapped source lip borders (never blocking center cavity smudges).
                    let minOpenFrac: Float = 0.010
                    guard innerH > Float(size) * minOpenFrac else { continue }
                    let topProtect = min(innerH * (livePortraitActive ? 0.22 : 0.16), 2.5 * scale)
                    let topFade = max(1.0, 1.4 * scale)
                    let topGate = min(max((py - (inMinY + topProtect - topFade * 0.5)) / topFade, 0.0), 1.0)
                    let topSmooth = topGate * topGate * (3.0 - 2.0 * topGate)
                    if topSmooth <= 0.01 { continue }

                    let idx = row + x
                    let oR = orig[idx], oG = orig[plane + idx], oB = orig[2 * plane + idx]
                    let oLum = 0.299 * oR + 0.587 * oG + 0.114 * oB
                    let oRedness = oR - (oG * 0.55 + oB * 0.45)
                    // Dark cavity shadows (oLum < 0.28) bypass redness exclusion; bright pink orig lips stay excluded
                    let darkCavityW = 1.0 - min(max((oLum - 0.18) / 0.14, 0.0), 1.0)
                    let teethNonLipW = 1.0 - min(max((oRedness - 0.050) / 0.038, 0.0), 1.0)
                    let nonLipW = max(darkCavityW, teethNonLipW)
                    if nonLipW <= 0.01 { continue }

                    // Shield swapped source upper/lower lip borders ONLY (upper 28% / lower 20%),
                    // leaving the center cavity 100% open to overwrite blurry HyperSwap coral smudges with crisp 1080p cavity/teeth!
                    var srcLipShield: Float = 1.0
                    let inRelY = (py - inMinY) / max(1.0, innerH)
                    if let gBuf = gen, gBuf.count == plane * 3, (inRelY < 0.28 || inRelY > 0.80) {
                        let gR = gBuf[idx], gG = gBuf[plane + idx], gB = gBuf[2 * plane + idx]
                        let gLum = 0.299 * gR + 0.587 * gG + 0.114 * gB
                        let gRed = gR - (gG * 0.55 + gB * 0.45)
                        if gLum > 0.28 && gRed > 0.095 {
                            let sT = min(max((gRed - 0.095) / 0.055, 0.0), 1.0)
                            let borderFade: Float = inRelY < 0.28
                                ? (1.0 - min(max(inRelY / 0.28, 0.0), 1.0))
                                : min(max((inRelY - 0.80) / 0.20, 0.0), 1.0)
                            srcLipShield = 1.0 - (sT * sT * (3.0 - 2.0 * sT)) * borderFade
                        }
                    }
                    if srcLipShield <= 0.01 { continue }

                    let openRamp = min(1.0, (innerH / Float(size) - minOpenFrac) / 0.008)
                    let edgeRamp = min(1.0, dEdge / max(0.8, 1.2 * scale))
                    rawCarve[ly * bw + lx] = nonLipW * topSmooth * srcLipShield * edgeRamp * cornerGuard * openRamp
                }
            }
        }

        // 1px clean anti-alias pass on the local cutout so teeth/inner-lip transitions are silky-crisp
        for ly in 0..<bh {
            let y = by0 + ly
            let row = y * size
            let ym = max(0, ly - 1) * bw
            let y0 = ly * bw
            let yp = min(bh - 1, ly + 1) * bw
            for lx in 0..<bw {
                let xm = max(0, lx - 1)
                let xp = min(bw - 1, lx + 1)
                let c = rawCarve[y0 + lx]
                let avg = (
                    rawCarve[ym + lx] + rawCarve[yp + lx] +
                    rawCarve[y0 + xm] + rawCarve[y0 + xp] + c * 4.0
                ) * 0.125
                let eff = max(c * 0.85, avg)
                if eff > 0.005 {
                    mask[row + (bx0 + lx)] *= (1.0 - min(1.0, eff))
                }
            }
        }
    }

    static func restoreNaturalMouthInterior(orig: [Float],
                                            gen: inout [Float],
                                            innerMouthMask: [Float]?,
                                            size: Int,
                                            innerLipPolygon: [CGPoint] = [],
                                            sourceLipMode: Bool = false) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3 else { return }

        // Build a CONTINUOUS, Gaussian-feathered tongue/teeth/inner-mouth mask so there are
        // ZERO jagged pixels, ZERO dark blotches on the tongue, and silky transitions at every angle!
        var rawMask = [Float](repeating: 0.0, count: plane)

        // v19.7 Zero-Nose/Philtrum Bleed:
        // Strictly restrict mouth-interior restoration to BiSeNet class-11 open-mouth pixels
        // strictly below y >= 0.69 (NEVER touches nose tip, nostrils, or philtrum at y=0.58..0.68!).
        let yStart = Int(Float(size) * 0.69)
        let yEnd = min(size, Int(Float(size) * 0.90))
        let xStart = Int(Float(size) * 0.28)
        let xEnd = min(size, Int(Float(size) * 0.72))

        // [v20.6] When face_mesh_478 / Vision provides >= 6 inner-lip polygon points, strictly gate
        // mouth-interior restoration inside the exact inner-lip contour (zero lip-edge / philtrum bleed!)
        let useLipPoly = innerLipPolygon.count >= 6
        var lipMinX: Float = 0, lipMaxX: Float = Float(size)
        var lipMinY: Float = Float(yStart), lipMaxY: Float = Float(yEnd)
        if useLipPoly {
            lipMinX = Float.greatestFiniteMagnitude; lipMaxX = -Float.greatestFiniteMagnitude
            lipMinY = Float.greatestFiniteMagnitude; lipMaxY = -Float.greatestFiniteMagnitude
            for p in innerLipPolygon {
                let px = Float(p.x), py = Float(p.y)
                if px < lipMinX { lipMinX = px }; if px > lipMaxX { lipMaxX = px }
                if py < lipMinY { lipMinY = py }; if py > lipMaxY { lipMaxY = py }
            }
        }
        func pointInLipPoly(_ px: Float, _ py: Float) -> Bool {
            guard px >= lipMinX - 1 && px <= lipMaxX + 1 && py >= lipMinY - 1 && py <= lipMaxY + 1 else { return false }
            var inside = false
            var j = innerLipPolygon.count - 1
            for i in 0..<innerLipPolygon.count {
                let xi = Float(innerLipPolygon[i].x), yi = Float(innerLipPolygon[i].y)
                let xj = Float(innerLipPolygon[j].x), yj = Float(innerLipPolygon[j].y)
                if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-6) + xi) {
                    inside.toggle()
                }
                j = i
            }
            return inside
        }

        if let m = innerMouthMask, m.count == plane {
            let lipW = max(8.0, lipMaxX - lipMinX)
            let lipH = max(0.0, lipMaxY - lipMinY)
            // [v22.6] Zero-Crimped-Lip-Ring Mouth Cavity Restoration:
            // Restores the full inner mouth opening (teeth + cavity) cleanly inside innerLipPolygon
            // WITHOUT leaving a 2px dark HyperSwap mouth-cavity ring around the teeth!
            // [v24.0 Option 2] Inward-Inset Teeth-Only Restoration (lipH > 2.2%):
            // Pulls innerLipPolygon strictly inward by ~2px vertically (vInset) AND 22%..36% horizontally at lip corners
            // so original crisp white teeth show cleanly inside the mouth gap while NEVER touching or double-layering the lip border!
            // [v24.9] Crisp White-Teeth Restoration even on slight parting (lipH > 2.2%):
            // Restores ONLY bright white/ivory teeth cleanly inside innerLipPolygon (zero dark cavity/lip-border bleed!)
            // so teeth stay razor-sharp when slightly parted without ever cutting into the source upper lip!
            let mouthParted = useLipPoly && (lipH > Float(size) * 0.022)
            let cornerTrim = useLipPoly ? (lipW * (sourceLipMode ? 0.24 : 0.22)) : 0.0
            let safeMinX = lipMinX + cornerTrim
            let safeMaxX = lipMaxX - cornerTrim
            let taperSpan = max(4.0, lipW * 0.14)
            let vInsetTop = min(lipH * (sourceLipMode ? 0.22 : 0.24), max(1.4, Float(size) * 0.0040))
            let vInsetBot = min(lipH * 0.22, max(1.4, Float(size) * 0.0040))
            let safeMinY = lipMinY + vInsetTop
            let safeMaxY = lipMaxY - vInsetBot
            let vTaper = max(1.5, lipH * 0.18)
            if mouthParted && safeMaxY > safeMinY {
                for y in yStart..<yEnd {
                    let py = Float(y) + 0.5
                    guard py >= safeMinY && py <= safeMaxY else { continue }
                    let distV = min(py - safeMinY, safeMaxY - py)
                    let vt = min(max(distV / vTaper, 0.0), 1.0)
                    let vSmooth = vt * vt * (3.0 - 2.0 * vt)
                    if vSmooth <= 0.02 { continue }
                    let row = y * size
                    for x in xStart..<xEnd {
                        let i = row + x
                        let px = Float(x) + 0.5
                        guard px >= safeMinX && px <= safeMaxX && pointInLipPoly(px, py) else { continue }
                        let distCorner = min(px - safeMinX, safeMaxX - px)
                        let ct = min(max(distCorner / taperSpan, 0.0), 1.0)
                        let cornerSmooth = ct * ct * (3.0 - 2.0 * ct)
                        if cornerSmooth <= 0.02 { continue }
                        let w = max(min(max(m[i], 0.0), 1.0), 0.80) * cornerSmooth * vSmooth
                        let r = orig[i], g = orig[plane + i], b = orig[2 * plane + i]
                        let oL = 0.299 * r + 0.587 * g + 0.114 * b
                        let maxC = max(r, max(g, b)), minC = min(r, min(g, b))
                        let sat = maxC > 1e-4 ? (maxC - minC) / maxC : 0
                        // 1) Crisp white/ivory teeth strictly inside inner lip polygon (never pink lip border!)
                        let teethW: Float = (oL > 0.40 && sat < 0.23) ? min(1.0, (oL - 0.36) / 0.16) : 0.0
                        // 2) Wide-open tongue/cavity ONLY when mouth is clearly open (> 5.5%)
                        let tongueW: Float = (lipH > Float(size) * 0.055 && r > g * 1.24 && r > b * 1.22 && oL > 0.18 && oL < 0.62) ? 0.72 : 0.0
                        rawMask[i] = max(rawMask[i], max(teethW, tongueW) * w)
                    }
                }
            }
        }

        // Morphological Closing (1px Dilate -> 1px Erode, PMC4258337) to fill tiny saliva glare holes & tongue creases
        // before soft Gaussian-like feathering so the entire tongue restores as ONE solid, silky surface!
        var dilated = rawMask
        for y in max(1, yStart)..<min(size - 1, yEnd) {
            let row = y * size
            for x in max(1, xStart)..<min(size - 1, xEnd) {
                let i = row + x
                var m = rawMask[i]
                let n1 = rawMask[i - 1], n2 = rawMask[i + 1], n3 = rawMask[i - size], n4 = rawMask[i + size]
                if n1 > m { m = n1 }; if n2 > m { m = n2 }; if n3 > m { m = n3 }; if n4 > m { m = n4 }
                dilated[i] = m
            }
        }
        var closed = dilated
        for y in max(1, yStart)..<min(size - 1, yEnd) {
            let row = y * size
            for x in max(1, xStart)..<min(size - 1, xEnd) {
                let i = row + x
                var m = dilated[i]
                let n1 = dilated[i - 1], n2 = dilated[i + 1], n3 = dilated[i - size], n4 = dilated[i + size]
                if n1 < m { m = n1 }; if n2 < m { m = n2 }; if n3 < m { m = n3 }; if n4 < m { m = n4 }
                closed[i] = m
            }
        }
        // [v24.4] 1px AA-only feather + strict innerLipPolygon clip (stops 4px dark mouth-cavity bleed onto inner lip rim!)
        let smoothMask = FaceFusionMasker.boxBlurMask(closed, size: size, radius: 1)

        for y in yStart..<yEnd {
            let py = Float(y) + 0.5
            let row = y * size
            for x in xStart..<xEnd {
                let i = row + x
                if useLipPoly && !pointInLipPoly(Float(x) + 0.5, py) { continue }
                let rawW = min(max(smoothMask[i], 0.0), 1.0)
                if rawW > 0.015 {
                    let w = rawW * rawW * (3.0 - 2.0 * rawW)
                    gen[i]             = gen[i]             * (1.0 - w) + orig[i]             * w
                    gen[plane + i]     = gen[plane + i]     * (1.0 - w) + orig[plane + i]     * w
                    gen[2 * plane + i] = gen[2 * plane + i] * (1.0 - w) + orig[2 * plane + i] * w
                }
                // [v22.1] Soft warm-lip parting lift: prevents harsh black outline along slightly parted lip line
                let gr = gen[i], gg = gen[plane + i], gb = gen[2 * plane + i]
                let gLuma = 0.299 * gr + 0.587 * gg + 0.114 * gb
                if gLuma < 0.18 && rawW > 0.05 {
                    let lift = (0.18 - gLuma) * min(1.0, rawW * 1.35) * 0.45
                    gen[i]             = min(1.0, gr + lift * 1.28)
                    gen[plane + i]     = min(1.0, gg + lift * 0.80)
                    gen[2 * plane + i] = min(1.0, gb + lift * 0.78)
                }
            }
        }
    }

    // MARK: - Color transfer

    static func matchColor(orig: [Float], gen: inout [Float], mask: [Float], size: Int) {
        let plane = size * size
        guard gen.count == plane * 3 else { return }

        var oSum = [Double](repeating: 0, count: 3)
        var gSum = [Double](repeating: 0, count: 3)
        var oSq = [Double](repeating: 0, count: 3)
        var gSq = [Double](repeating: 0, count: 3)
        var n = 0.0

        for i in 0..<plane where mask[i] > 0.5 {
            n += 1
            for c in 0..<3 {
                let o = Double(orig[c * plane + i])
                let g = Double(gen[c * plane + i])
                oSum[c] += o; oSq[c] += o * o
                gSum[c] += g; gSq[c] += g * g
            }
        }
        guard n > 32 else { return }

        for c in 0..<3 {
            let oM = oSum[c] / n
            let gM = gSum[c] / n
            let oV = max(oSq[c] / n - oM * oM, 1e-8)
            let gV = max(gSq[c] / n - gM * gM, 1e-8)
            let ratio = (oV / gV).squareRoot()
            let gain = Float(min(max(ratio, 0.7), 1.4))
            let offset = Float(oM) - Float(gM) * gain
            for i in 0..<plane where mask[i] > 0.0 {
                gen[c * plane + i] = gen[c * plane + i] * gain + offset
            }
        }
    }

    // MARK: - Paste back

    static func sharpenFace(_ face: inout [Float], size: Int, amount: Float = 0.28) {
        guard amount > 0.01, face.count == size * size * 3 else { return }
        let plane = size * size
        let src = face
        for c in 0..<3 {
            let off = c * plane
            for y in 1..<(size - 1) {
                let row = off + y * size
                for x in 1..<(size - 1) {
                    let i = row + x
                    let blur = (src[i - size] + src[i + size] + src[i - 1] + src[i + 1] + src[i] * 2.0) / 6.0
                    let sharp = src[i] + (src[i] - blur) * amount
                    face[i] = min(max(sharp, 0.0), 1.0)
                }
            }
        }
    }

    static func pasteBack(frame base: UnsafeMutablePointer<UInt8>,
                          width: Int, height: Int, bpr: Int,
                          faceToFrame m: Similarity,
                          face: [Float],
                          size: Int,
                          mask: [Float],
                          strength: Double = 1.0,
                          fastLiveMode: Bool = false) {
        guard face.count == size * size * 3 else { return }
        let plane = size * size
        let inv = m.inverse()

        var minX = Double.greatestFiniteMagnitude, minY = Double.greatestFiniteMagnitude
        var maxX = -Double.greatestFiniteMagnitude, maxY = -Double.greatestFiniteMagnitude
        let corners = [(0.0, 0.0), (Double(size), 0.0), (0.0, Double(size)), (Double(size), Double(size))]
        for c in corners {
            let (fx, fy) = m.apply(c.0, c.1)
            minX = min(minX, fx); maxX = max(maxX, fx)
            minY = min(minY, fy); maxY = max(maxY, fy)
        }
        let x0 = max(0, Int(floor(minX)))
        let y0 = max(0, Int(floor(minY)))
        let x1 = min(width - 1, Int(ceil(maxX)))
        let y1 = min(height - 1, Int(ceil(maxY)))
        guard x1 > x0, y1 > y0 else { return }

        // IRONCLAD GATE 4 (ANTI-BLACK-CIRCLE KILL SWITCH):
        // Verify swapped face RGB is NOT collapsed black/NaN before modifying a single frame pixel!
        var fSum: Float = 0, fCnt: Float = 0
        let fStep = max(4, size / 24)
        for sy in stride(from: 0, to: size, by: fStep) {
            let row = sy * size
            for sx in stride(from: 0, to: size, by: fStep) {
                let i = row + sx
                if mask[i] > 0.5 {
                    let r = face[i], g = face[plane + i], b = face[2 * plane + i]
                    if r.isFinite && g.isFinite && b.isFinite {
                        fSum += (r + g + b)
                        fCnt += 3.0
                    }
                }
            }
        }
        let faceMean = fCnt > 0 ? (fSum / fCnt) : 0
        if fCnt > 0 && faceMean < 0.015 {
            // Sample original target frame brightness inside face box to confirm frame is actually lit
            var oSum: Double = 0, oCnt: Double = 0
            let oxStep = max(2, (x1 - x0) / 12)
            let oyStep = max(2, (y1 - y0) / 12)
            for oy in stride(from: y0, through: y1, by: oyStep) {
                let row = oy * bpr
                for ox in stride(from: x0, through: x1, by: oxStep) {
                    let p = row + ox * 4
                    oSum += (Double(base[p]) + Double(base[p + 1]) + Double(base[p + 2])) / 255.0
                    oCnt += 3.0
                }
            }
            let origMean = oCnt > 0 ? Float(oSum / oCnt) : 0
            if origMean > 0.08 {
                // Reject corrupted/black face buffer instead of painting a black circle over the face!
                return
            }
        }

        // [v30.0] Native 1080p Trimap Edge Matting (O(1) 5x5 Guided Filter on true 1080p luma strictly inside
        // the 4-8px unknown transition band 0.04 < rawMask < 0.96 -> razor-sharp 1-2px hair strands & fingers!)
        let rw = x1 - x0 + 1
        let rh = y1 - y0 + 1
        var refined1080Mask: [Float]? = nil
        if !fastLiveMode && rw >= 12 && rh >= 12 && (rw * rh) <= 1_600_000 {
            let rn = rw * rh
            var roiM = [Float](repeating: 0, count: rn)
            var roiI = [Float](repeating: 0, count: rn)
            var unknownCount = 0
            let inv255: Float = 1.0 / 255.0
            for ry in 0..<rh {
                let fy = y0 + ry
                let rowBase = fy * bpr
                let rRow = ry * rw
                for rx in 0..<rw {
                    let fx = x0 + rx
                    let p = rowBase + fx * 4
                    let oB = Float(base[p]) * inv255
                    let oG = Float(base[p + 1]) * inv255
                    let oR = Float(base[p + 2]) * inv255
                    roiI[rRow + rx] = 0.299 * oR + 0.587 * oG + 0.114 * oB

                    let (ux, uy) = inv.apply(Double(fx), Double(fy))
                    let gx = ux - 0.5, gy = uy - 0.5
                    let gx0 = Int(floor(gx)), gy0 = Int(floor(gy))
                    if gx0 >= 0 && gy0 >= 0 && gx0 + 1 < size && gy0 + 1 < size {
                        let ax = gx - Double(gx0), ay = gy - Double(gy0)
                        let i00 = gy0 * size + gx0
                        let mVal = Double(mask[i00]) * (1 - ax) * (1 - ay)
                                 + Double(mask[i00 + 1]) * ax * (1 - ay)
                                 + Double(mask[i00 + size]) * (1 - ax) * ay
                                 + Double(mask[i00 + size + 1]) * ax * ay
                        let cm = mVal.isFinite ? Float(min(max(mVal, 0.0), 1.0)) : 0.0
                        roiM[rRow + rx] = cm
                        if cm > 0.04 && cm < 0.96 { unknownCount += 1 }
                    }
                }
            }
            if unknownCount > 32 {
                let r = 2 // 5x5 native 1080p guided window
                // [v30.1] Exact separable 2-pass box filter (zero Float32 SAT catastrophic cancellation on large 1080p close-ups!)
                func boxMeanROI(_ src: [Float]) -> [Float] {
                    var tmp = [Float](repeating: 0, count: rn)
                    for y in 0..<rh {
                        let row = y * rw
                        for x in 0..<rw {
                            let x0b = max(0, x - r), x1b = min(rw - 1, x + r)
                            var s: Float = 0
                            for kx in x0b...x1b { s += src[row + kx] }
                            tmp[row + x] = s / Float(x1b - x0b + 1)
                        }
                    }
                    var out = [Float](repeating: 0, count: rn)
                    for y in 0..<rh {
                        let y0b = max(0, y - r), y1b = min(rh - 1, y + r)
                        let invH = 1.0 / Float(y1b - y0b + 1)
                        let oRow = y * rw
                        for x in 0..<rw {
                            var s: Float = 0
                            for ky in y0b...y1b { s += tmp[ky * rw + x] }
                            out[oRow + x] = s * invH
                        }
                    }
                    return out
                }
                var ii = [Float](repeating: 0, count: rn)
                var ip = [Float](repeating: 0, count: rn)
                for k in 0..<rn {
                    ii[k] = roiI[k] * roiI[k]
                    ip[k] = roiI[k] * roiM[k]
                }
                let meanI = boxMeanROI(roiI)
                let meanP = boxMeanROI(roiM)
                let meanII = boxMeanROI(ii)
                let meanIP = boxMeanROI(ip)
                var aB = [Float](repeating: 0, count: rn)
                var bB = [Float](repeating: 0, count: rn)
                let eps: Float = 0.0016
                for k in 0..<rn {
                    let varI = max(0.0, meanII[k] - meanI[k] * meanI[k])
                    let covIP = meanIP[k] - meanI[k] * meanP[k]
                    let av = covIP / (varI + eps)
                    aB[k] = av
                    bB[k] = meanP[k] - av * meanI[k]
                }
                let meanA = boxMeanROI(aB)
                let meanB = boxMeanROI(bB)
                var outM = roiM
                for k in 0..<rn {
                    let cm = roiM[k]
                    // [v30.1] Trimap Unknown Band only (0.04 .. 0.92): solid face core & cheeks remain 100% untouched!
                    if cm > 0.04 && cm < 0.92 {
                        let q = min(max(meanA[k] * roiI[k] + meanB[k], 0.0), 1.0)
                        // Blend 65% native 1080p edge-guided matte + 35% smooth prior for crisp & flicker-free edges
                        outM[k] = 0.65 * q + 0.35 * cm
                    }
                }
                refined1080Mask = outM
            }
        }

        for fy in y0...y1 {
            let rowBase = fy * bpr
            let rRow = (fy - y0) * rw
            for fx in x0...x1 {
                let (ux, uy) = inv.apply(Double(fx), Double(fy))
                let gx = ux - 0.5
                let gy = uy - 0.5
                let gx0 = Int(floor(gx)), gy0 = Int(floor(gy))
                let gx1 = gx0 + 1, gy1 = gy0 + 1
                guard gx0 >= 0, gy0 >= 0, gx1 < size, gy1 < size else { continue }
                let ax = gx - Double(gx0), ay = gy - Double(gy0)

                let i00 = gy0 * size + gx0
                let i10 = gy0 * size + gx1
                let i01 = gy1 * size + gx0
                let i11 = gy1 * size + gx1
                let w00 = (1 - ax) * (1 - ay)
                let w10 = ax * (1 - ay)
                let w01 = (1 - ax) * ay
                let w11 = ax * ay

                let rawMask: Double
                if let rm = refined1080Mask {
                    rawMask = Double(rm[rRow + (fx - x0)])
                } else {
                    rawMask = Double(mask[i00]) * w00 + Double(mask[i10]) * w10 + Double(mask[i01]) * w01 + Double(mask[i11]) * w11
                }
                if !rawMask.isFinite || rawMask <= 0.003 { continue }
                let clampedM = min(max(rawMask, 0.0), 1.0)
                let a = min(max(clampedM * strength, 0.0), 1.0)
                let p = rowBase + fx * 4

                let useBicubic = !fastLiveMode && (clampedM >= 0.94) && (gx0 >= 1 && gy0 >= 1 && gx0 + 2 < size && gy0 + 2 < size)
                let fax = Float(ax), fay = Float(ay)
                let wx0 = useBicubic ? cubicWeight(fax + 1) : 0
                let wx1 = useBicubic ? cubicWeight(fax)     : 0
                let wx2 = useBicubic ? cubicWeight(1 - fax) : 0
                let wx3 = useBicubic ? cubicWeight(2 - fax) : 0
                let wy0 = useBicubic ? cubicWeight(fay + 1) : 0
                let wy1 = useBicubic ? cubicWeight(fay)     : 0
                let wy2 = useBicubic ? cubicWeight(1 - fay) : 0
                let wy3 = useBicubic ? cubicWeight(2 - fay) : 0

                for c in 0..<3 {
                    let off = c * plane
                    let vNorm: Double
                    if useBicubic {
                        let r0 = (gy0 - 1) * size + (gx0 - 1)
                        let r1 = gy0       * size + (gx0 - 1)
                        let r2 = (gy0 + 1) * size + (gx0 - 1)
                        let r3 = (gy0 + 2) * size + (gx0 - 1)
                        let s0 = face[off + r0] * wx0 + face[off + r0 + 1] * wx1 + face[off + r0 + 2] * wx2 + face[off + r0 + 3] * wx3
                        let s1 = face[off + r1] * wx0 + face[off + r1 + 1] * wx1 + face[off + r1 + 2] * wx2 + face[off + r1 + 3] * wx3
                        let s2 = face[off + r2] * wx0 + face[off + r2 + 1] * wx1 + face[off + r2 + 2] * wx2 + face[off + r2 + 3] * wx3
                        let s3 = face[off + r3] * wx0 + face[off + r3 + 1] * wx1 + face[off + r3 + 2] * wx2 + face[off + r3 + 3] * wx3
                        vNorm = Double(s0 * wy0 + s1 * wy1 + s2 * wy2 + s3 * wy3)
                    } else {
                        vNorm = Double(face[off + i00]) * w00
                            + Double(face[off + i10]) * w10
                            + Double(face[off + i01]) * w01
                            + Double(face[off + i11]) * w11
                    }
                    if !vNorm.isFinite { continue }
                    let v255 = min(max(vNorm, 0.0), 1.0) * 255.0
                    let idx: Int
                    switch c {
                    case 0: idx = p + 2      // R
                    case 1: idx = p + 1      // G
                    default: idx = p         // B
                    }
                    let orig = Double(base[idx])
                    // [v30.0] Foreground Color Unmixing along the thin Trimap rim (0.08 < a < 0.88):
                    // Prevents dark hair / finger edges from leaving a pale skin-mixed halo when composited over swapped skin.
                    var effA = a
                    if !fastLiveMode && a > 0.08 && a < 0.88 {
                        let diffC = abs(v255 - orig)
                        if diffC > 28.0 && orig < v255 {
                            // Dark foreground occluder (hair/lash/dark rim) on lighter face: tighten occluder edge cleanly
                            let tU = min(max((diffC - 28.0) / 70.0, 0.0), 1.0)
                            effA = max(0.0, a - 0.14 * tU * (1.0 - a))
                        }
                    }
                    let blended = orig * (1.0 - effA) + v255 * effA
                    base[idx] = UInt8(min(max(blended, 0.0), 255.0).rounded())
                }
            }
        }
    }

    /// Motion-Compensated Optical-Flow Temporal Stabilizer:
    /// Estimates 2D block motion between `prevOrig` and `currOrig` on a 16x16 grid, warps `prevFace`
    /// along the motion field, and blends adaptively -> ZERO skin flicker AND ZERO fast-motion ghosting!

    /// [v9.2] Per-Part Temporal Alpha Stabilizer:
    /// Forehead, cheeks, and nose bridge use strong smoothing (alpha = 0.60 -> zero skin flicker),
    /// while eyes and mouth/tongue use fast responsive alpha = 0.88 -> razor-sharp blinks & tongue-out!
    static func perPartTemporalStabilize(current: inout [Float], previous: [Float], size: Int) {
        let plane = size * size
        guard current.count == plane * 3, previous.count == plane * 3 else {
            temporalStabilize(current: &current, previous: previous, alpha: 0.72)
            return
        }
        let invS = 1.0 / Float(size)
        for y in 0..<size {
            let yn = Float(y) * invS
            let row = y * size
            for x in 0..<size {
                let xn = Float(x) * invS
                let lex = (xn - 0.34) * 9.0909, ley = (yn - 0.40) * 14.2857
                let rex = (xn - 0.66) * 9.0909, rey = ley
                let mox = (xn - 0.50) * 4.5455, moy = (yn - 0.76) * 7.1429
                let minD2 = min(min(lex * lex + ley * ley, rex * rex + rey * rey), mox * mox + moy * moy)
                let minD = minD2.squareRoot()
                // Smooth transition: 0.88 inside dynamic eyes/mouth, 0.60 on static skin
                let skinFactor = min(1.0, max(0.0, (minD - 0.75) / 0.55))
                let localAlpha: Float = 0.88 - 0.28 * skinFactor
                let invA = 1.0 - localAlpha
                let i = row + x
                for c in 0..<3 {
                    let off = c * plane
                    let cv = current[off + i], pv = previous[off + i]
                    if !cv.isFinite || !pv.isFinite { continue }
                    let diff = abs(cv - pv)
                    if diff < 0.09 {
                        let t = 1.0 - (diff / 0.09)
                        let st = t * t * (3.0 - 2.0 * t)
                        let blend = 1.0 - invA * st
                        current[off + i] = cv * blend + pv * (1.0 - blend)
                    }
                }
            }
        }
    }

    static func opticalFlowTemporalStabilize(current: inout [Float],
                                             previous: [Float],
                                             currOrig: [Float],
                                             prevOrig: [Float],
                                             size: Int,
                                             alpha: Float = 0.72) {
        let plane = size * size
        guard current.count == plane * 3, previous.count == plane * 3,
              currOrig.count == plane * 3, prevOrig.count == plane * 3 else {
            temporalStabilize(current: &current, previous: previous, alpha: alpha)
            return
        }

        let grid = 16
        let cell = max(4, size / grid)
        var flowX = [Float](repeating: 0, count: grid * grid)
        var flowY = [Float](repeating: 0, count: grid * grid)

        // Coarse block-matching search (+-3 px) on luminance inside each 16x16 cell
        for gy in 1..<(grid - 1) {
            let cy = gy * cell + cell / 2
            for gx in 1..<(grid - 1) {
                let cx = gx * cell + cell / 2
                var bestSAD: Float = 1e9
                var bdx = 0, bdy = 0
                for dy in -3...3 {
                    for dx in -3...3 {
                        var sad: Float = 0
                        for sy in stride(from: -cell / 3, through: cell / 3, by: 2) {
                            let y1 = min(max(cy + sy, 0), size - 1)
                            let y0 = min(max(cy + sy - dy, 0), size - 1)
                            for sx in stride(from: -cell / 3, through: cell / 3, by: 2) {
                                let x1 = min(max(cx + sx, 0), size - 1)
                                let x0 = min(max(cx + sx - dx, 0), size - 1)
                                let i1 = y1 * size + x1, i0 = y0 * size + x0
                                sad += abs(currOrig[i1] - prevOrig[i0]) + abs(currOrig[plane + i1] - prevOrig[plane + i0])
                            }
                        }
                        if sad < bestSAD { bestSAD = sad; bdx = dx; bdy = dy }
                    }
                }
                flowX[gy * grid + gx] = Float(bdx)
                flowY[gy * grid + gx] = Float(bdy)
            }
        }

        // v9.3: Unified Optical-Flow + Per-Part Adaptive Alpha (single pass, ZERO double-lag!):
        // Eyes & mouth use high alpha (0.90) for instant crisp blinks/lip-sync; static skin uses `alpha` (0.68) for silky anti-flicker.
        let gScale = Float(grid - 1) / Float(max(size - 1, 1))
        let invS = 1.0 / Float(size)
        for y in 0..<size {
            let gy = min(grid - 1, Int(Float(y) * gScale))
            let yn = Float(y) * invS
            let row = y * size
            for x in 0..<size {
                let gx = min(grid - 1, Int(Float(x) * gScale))
                let xn = Float(x) * invS
                let dLE = hypot((xn - 0.34) / 0.11, (yn - 0.40) / 0.07)
                let dRE = hypot((xn - 0.66) / 0.11, (yn - 0.40) / 0.07)
                let dMO = hypot((xn - 0.50) / 0.22, (yn - 0.76) / 0.14)
                let minD = min(min(dLE, dRE), dMO)
                let skinFactor = min(1.0, max(0.0, (minD - 0.72) / 0.52))
                let localAlpha = 0.90 - (0.90 - min(alpha, 0.72)) * skinFactor
                let invA = 1.0 - localAlpha

                let gi = gy * grid + gx
                let sx = min(max(x - Int(flowX[gi].rounded()), 0), size - 1)
                let sy = min(max(y - Int(flowY[gi].rounded()), 0), size - 1)
                let srcI = sy * size + sx
                let dstI = row + x
                // v16.1 High-Motion Guard: if original video pixel changed rapidly (fast blink/laugh/shake),
                // release temporal hold immediately (alpha -> 0.94) so rapid expressions NEVER ghost!
                let origDeltaR: Float = abs(currOrig[dstI] - prevOrig[srcI])
                let origDeltaG: Float = abs(currOrig[plane + dstI] - prevOrig[plane + srcI])
                let origMove: Float = (origDeltaR + origDeltaG) * 0.5
                let effInvA: Float = origMove > 0.055 ? 0.06 : invA
                for c in 0..<3 {
                    let off = c * plane
                    let cv = current[off + dstI]
                    let pv = previous[off + srcI]
                    if !cv.isFinite || !pv.isFinite { continue }
                    let diff = abs(cv - pv)
                    if diff < 0.085 {
                        let t = 1.0 - (diff / 0.085)
                        let smoothT = t * t * (3.0 - 2.0 * t)
                        let blend = 1.0 - effInvA * smoothT
                        current[off + dstI] = cv * blend + pv * (1.0 - blend)
                    }
                }
            }
        }
    }

    /// True 3-Level Laplacian Pyramid Multi-Band Blending inside the face ROI:
    /// Blends low-frequency illumination with a wide soft mask, mid-frequency contours with medium mask,
    /// and fine skin pores/eyelashes with sharp interior mask -> completely invisible cinema seams!
    static func laplacianPasteBack(frame base: UnsafeMutablePointer<UInt8>,
                                   width: Int, height: Int, bpr: Int,
                                   faceToFrame m: Similarity,
                                   face: [Float],
                                   size: Int,
                                   mask: [Float],
                                   strength: Double = 1.0) {
        guard face.count == size * size * 3 else { return }
        let plane = size * size
        let inv = m.inverse()

        // Anti-black-circle kill switch
        var fSum: Float = 0, fCnt: Float = 0
        let fStep = max(4, size / 24)
        for sy in stride(from: 0, to: size, by: fStep) {
            let row = sy * size
            for sx in stride(from: 0, to: size, by: fStep) {
                let i = row + sx
                if mask[i] > 0.5 {
                    let r = face[i], g = face[plane + i], b = face[2 * plane + i]
                    if r.isFinite && g.isFinite && b.isFinite { fSum += (r + g + b); fCnt += 3.0 }
                }
            }
        }
        if fCnt > 0 && (fSum / fCnt) < 0.015 { return }

        var minX = Double.greatestFiniteMagnitude, minY = Double.greatestFiniteMagnitude
        var maxX = -Double.greatestFiniteMagnitude, maxY = -Double.greatestFiniteMagnitude
        for c in [(0.0, 0.0), (Double(size), 0.0), (0.0, Double(size)), (Double(size), Double(size))] {
            let (fx, fy) = m.apply(c.0, c.1)
            minX = min(minX, fx); maxX = max(maxX, fx)
            minY = min(minY, fy); maxY = max(maxY, fy)
        }
        let x0 = max(0, Int(floor(minX)))
        let y0 = max(0, Int(floor(minY)))
        let x1 = min(width - 1, Int(ceil(maxX)))
        let y1 = min(height - 1, Int(ceil(maxY)))
        let rw = x1 - x0 + 1, rh = y1 - y0 + 1
        guard rw > 8, rh > 8, rw * rh <= 1800 * 1800 else {
            pasteBack(frame: base, width: width, height: height, bpr: bpr, faceToFrame: m, face: face, size: size, mask: mask, strength: strength)
            return
        }

        // Extract ROI buffers: origRGB, warpedFaceRGB, and mask0 (3 channels planar in [0..1])
        let n = rw * rh
        var origROI = [Float](repeating: 0, count: n * 3)
        var faceROI = [Float](repeating: 0, count: n * 3)
        var m0 = [Float](repeating: 0, count: n)

        // v19.1 Turbo Multi-Core: Parallelize Bicubic ROI warp across all iPhone CPU cores with zero bounds checks
        let inv255: Float = 1.0 / 255.0
        let fStrength = Float(strength)
        face.withUnsafeBufferPointer { fBuf in
            mask.withUnsafeBufferPointer { mBuf in
                origROI.withUnsafeMutableBufferPointer { oROIBuf in
                    faceROI.withUnsafeMutableBufferPointer { fROIBuf in
                        m0.withUnsafeMutableBufferPointer { m0Buf in
                            guard let fp = fBuf.baseAddress, let mp = mBuf.baseAddress,
                                  let op = oROIBuf.baseAddress, let frp = fROIBuf.baseAddress,
                                  let m0p = m0Buf.baseAddress else { return }
                            DispatchQueue.concurrentPerform(iterations: rh) { ry in
                                let fy = y0 + ry
                                let rowBase = fy * bpr
                                let rOff = ry * rw
                                for rx in 0..<rw {
                                    let fx = x0 + rx
                                    let p = rowBase + fx * 4
                                    let idx = rOff + rx
                                    let oR = Float(base[p + 2]) * inv255
                                    let oG = Float(base[p + 1]) * inv255
                                    let oB = Float(base[p + 0]) * inv255
                                    op[idx] = oR; op[n + idx] = oG; op[2 * n + idx] = oB

                                    let (ux, uy) = inv.apply(Double(fx), Double(fy))
                                    let gx = ux - 0.5, gy = uy - 0.5
                                    let gx0 = Int(floor(gx)), gy0 = Int(floor(gy))
                                    let gx1 = gx0 + 1, gy1 = gy0 + 1
                                    if gx0 >= 0 && gy0 >= 0 && gx1 < size && gy1 < size {
                                        let ax = gx - Double(gx0), ay = gy - Double(gy0)
                                        let i00 = gy0 * size + gx0, i10 = gy0 * size + gx1
                                        let i01 = gy1 * size + gx0, i11 = gy1 * size + gx1
                                        let w00 = (1 - ax) * (1 - ay), w10 = ax * (1 - ay), w01 = (1 - ax) * ay, w11 = ax * ay
                                        let mv = Float(Double(mp[i00]) * w00 + Double(mp[i10]) * w10 + Double(mp[i01]) * w01 + Double(mp[i11]) * w11)
                                        let cm = min(max(mv, 0.0), 1.0)
                                        m0p[idx] = min(max(cm * cm * (3.0 - 2.0 * cm) * fStrength, 0.0), 1.0)

                                        let useBicubic = (gx0 >= 1 && gy0 >= 1 && gx0 + 2 < size && gy0 + 2 < size)
                                        let fax = Float(ax), fay = Float(ay)
                                        let wx0 = useBicubic ? cubicWeight(fax + 1) : 0
                                        let wx1 = useBicubic ? cubicWeight(fax)     : 0
                                        let wx2 = useBicubic ? cubicWeight(1 - fax) : 0
                                        let wx3 = useBicubic ? cubicWeight(2 - fax) : 0
                                        let wy0 = useBicubic ? cubicWeight(fay + 1) : 0
                                        let wy1 = useBicubic ? cubicWeight(fay)     : 0
                                        let wy2 = useBicubic ? cubicWeight(1 - fay) : 0
                                        let wy3 = useBicubic ? cubicWeight(2 - fay) : 0

                                        for c in 0..<3 {
                                            let off = c * plane
                                            let v: Float
                                            if useBicubic {
                                                let r0 = (gy0 - 1) * size + (gx0 - 1), r1 = gy0 * size + (gx0 - 1)
                                                let r2 = (gy0 + 1) * size + (gx0 - 1), r3 = (gy0 + 2) * size + (gx0 - 1)
                                                let s0 = fp[off + r0] * wx0 + fp[off + r0 + 1] * wx1 + fp[off + r0 + 2] * wx2 + fp[off + r0 + 3] * wx3
                                                let s1 = fp[off + r1] * wx0 + fp[off + r1 + 1] * wx1 + fp[off + r1 + 2] * wx2 + fp[off + r1 + 3] * wx3
                                                let s2 = fp[off + r2] * wx0 + fp[off + r2 + 1] * wx1 + fp[off + r2 + 2] * wx2 + fp[off + r2 + 3] * wx3
                                                let s3 = fp[off + r3] * wx0 + fp[off + r3 + 1] * wx1 + fp[off + r3 + 2] * wx2 + fp[off + r3 + 3] * wx3
                                                v = s0 * wy0 + s1 * wy1 + s2 * wy2 + s3 * wy3
                                            } else {
                                                v = Float(Double(fp[off + i00]) * w00 + Double(fp[off + i10]) * w10 + Double(fp[off + i01]) * w01 + Double(fp[off + i11]) * w11)
                                            }
                                            frp[c * n + idx] = v.isFinite ? min(max(v, 0.0), 1.0) : op[c * n + idx]
                                        }
                                    } else {
                                        frp[idx] = oR; frp[n + idx] = oG; frp[2 * n + idx] = oB
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Fast separable box blur on rectangular ROI (rw x rh) with raw pointers
        func blurRectPtr(_ sp: UnsafePointer<Float>, radius: Int) -> [Float] {
            var dst = [Float](repeating: 0, count: n)
            guard radius > 0 else {
                dst.withUnsafeMutableBufferPointer { dBuf in
                    dBuf.baseAddress?.update(from: sp, count: n)
                }
                return dst
            }
            let inv = 1.0 / Float(radius * 2 + 1)
            let lastX = rw - 1, lastY = rh - 1
            var tmp = [Float](repeating: 0, count: n)
            tmp.withUnsafeMutableBufferPointer { tBuf in
                guard let tp = tBuf.baseAddress else { return }
                for y in 0..<rh {
                    let row = y * rw
                    var s: Float = 0
                    for dx in -radius...radius { s += sp[row + min(max(dx, 0), lastX)] }
                    for x in 0..<rw {
                        tp[row + x] = s * inv
                        s += sp[row + min(x + radius + 1, lastX)] - sp[row + max(x - radius, 0)]
                    }
                }
            }
            tmp.withUnsafeBufferPointer { tBuf in
                dst.withUnsafeMutableBufferPointer { dBuf in
                    guard let tp = tBuf.baseAddress, let dp = dBuf.baseAddress else { return }
                    for x in 0..<rw {
                        var s: Float = 0
                        for dy in -radius...radius { s += tp[min(max(dy, 0), lastY) * rw + x] }
                        for y in 0..<rh {
                            dp[y * rw + x] = s * inv
                            s += tp[min(y + radius + 1, lastY) * rw + x] - tp[max(y - radius, 0) * rw + x]
                        }
                    }
                }
            }
            return dst
        }

        // v17.4 Seamless Zero-Crease Laplacian PasteBack (v19.1: 3 RGB channels computed in parallel!)
        let rMed = min(4, max(2, min(rw, rh) / 64))
        let rLow = min(8, max(3, min(rw, rh) / 40))
        let m1 = m0.withUnsafeBufferPointer { blurRectPtr($0.baseAddress!, radius: rMed) }
        let m2 = m1.withUnsafeBufferPointer { blurRectPtr($0.baseAddress!, radius: rLow) }

        var outROI = [Float](repeating: 0, count: n * 3)
        origROI.withUnsafeBufferPointer { oBuf in
            faceROI.withUnsafeBufferPointer { fBuf in
                m0.withUnsafeBufferPointer { m0Buf in
                    m1.withUnsafeBufferPointer { m1Buf in
                        m2.withUnsafeBufferPointer { m2Buf in
                            outROI.withUnsafeMutableBufferPointer { outBuf in
                                guard let op = oBuf.baseAddress, let fp = fBuf.baseAddress,
                                      let m0p = m0Buf.baseAddress, let m1p = m1Buf.baseAddress,
                                      let m2p = m2Buf.baseAddress, let outp = outBuf.baseAddress else { return }
                                DispatchQueue.concurrentPerform(iterations: 3) { c in
                                    let off = c * n
                                    let oC = op + off
                                    let fC = fp + off
                                    let oG1 = blurRectPtr(oC, radius: rMed)
                                    let fG1 = blurRectPtr(fC, radius: rMed)
                                    let oG2 = oG1.withUnsafeBufferPointer { blurRectPtr($0.baseAddress!, radius: rLow) }
                                    let fG2 = fG1.withUnsafeBufferPointer { blurRectPtr($0.baseAddress!, radius: rLow) }
                                    oG1.withUnsafeBufferPointer { oG1b in
                                        fG1.withUnsafeBufferPointer { fG1b in
                                            oG2.withUnsafeBufferPointer { oG2b in
                                                fG2.withUnsafeBufferPointer { fG2b in
                                                    guard let og1p = oG1b.baseAddress, let fg1p = fG1b.baseAddress,
                                                          let og2p = oG2b.baseAddress, let fg2p = fG2b.baseAddress else { return }
                                                    let dstC = outp + off
                                                    for i in 0..<n {
                                                        let mm0 = m0p[i]
                                                        if mm0 <= 0.001 {
                                                            dstC[i] = oC[i]
                                                            continue
                                                        }
                                                        let direct = oC[i] * (1 - mm0) + fC[i] * mm0
                                                        let oL0 = oC[i] - og1p[i], fL0 = fC[i] - fg1p[i]
                                                        let oL1 = og1p[i] - og2p[i], fL1 = fg1p[i] - fg2p[i]
                                                        let b0 = oL0 * (1 - mm0) + fL0 * mm0
                                                        let b1 = oL1 * (1 - m1p[i]) + fL1 * m1p[i]
                                                        let b2 = og2p[i] * (1 - m2p[i]) + fg2p[i] * m2p[i]
                                                        let lap = b0 + b1 + b2
                                                        // [v22.0] Strict Zero-Dark-Rim Guard along Cheeks, Jawline & Chin:
                                                        // On outer skin-to-hair/neck transition (mm0 < 0.55) or high contrast edges,
                                                        // transition smoothly to direct alpha blend so Laplacian wide-blur NEVER rings dark!
                                                        let bgDiff = abs(og2p[i] - fg2p[i])
                                                        let edgeContrast = abs(oC[i] - og2p[i]) + abs(og1p[i] - og2p[i])
                                                        let diffW = min(max((bgDiff - 0.07) / 0.10, 0.0), 1.0)
                                                        let edgeW = min(max((edgeContrast - 0.03) / 0.06, 0.0), 1.0)
                                                        let rimW = (mm0 < 0.55) ? (1.0 - mm0 / 0.55) : 0.0
                                                        let directW = min(1.0, max(diffW, max(edgeW, rimW)))
                                                        var blended = lap * (1.0 - directW) + direct * directW
                                                        if mm0 < 0.65 {
                                                            let floorVal = min(oC[i], fC[i])
                                                            if blended < floorVal { blended = floorVal }
                                                        }
                                                        dstC[i] = min(max(blended, 0.0), 1.0)
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Write seamlessly blended ROI back to BGRA frame in parallel across rows
        outROI.withUnsafeBufferPointer { outBuf in
            m0.withUnsafeBufferPointer { m0Buf in
                m2.withUnsafeBufferPointer { m2Buf in
                    guard let outp = outBuf.baseAddress, let m0p = m0Buf.baseAddress, let m2p = m2Buf.baseAddress else { return }
                    DispatchQueue.concurrentPerform(iterations: rh) { ry in
                        let fy = y0 + ry
                        let rowBase = fy * bpr
                        let rOff = ry * rw
                        for rx in 0..<rw {
                            let idx = rOff + rx
                            if m2p[idx] <= 0.003 && m0p[idx] <= 0.003 { continue }
                            let p = rowBase + (x0 + rx) * 4
                            base[p + 2] = UInt8(min(max(outp[idx] * 255.0, 0), 255).rounded())
                            base[p + 1] = UInt8(min(max(outp[n + idx] * 255.0, 0), 255).rounded())
                            base[p + 0] = UInt8(min(max(outp[2 * n + idx] * 255.0, 0), 255).rounded())
                        }
                    }
                }
            }
        }
    }

    // MARK: - [v29.1] 7-Layer Independent Feature Compositing (Skin / 3D-Brow / Eyelid-Lash / EyeSocket-Iris / Nose / Lip / 7x7-Guided-Hair)

    /// Computes Eye Aspect Ratio (height / width) from a FaceMesh or Vision eye contour polygon.
    static func computeEyeAspectRatio(points: [CGPoint]) -> Float {
        guard points.count >= 4 else { return 0.30 }
        var minX = CGFloat.greatestFiniteMagnitude, maxX = -CGFloat.greatestFiniteMagnitude
        var minY = CGFloat.greatestFiniteMagnitude, maxY = -CGFloat.greatestFiniteMagnitude
        for p in points {
            if p.x < minX { minX = p.x }
            if p.x > maxX { maxX = p.x }
            if p.y < minY { minY = p.y }
            if p.y > maxY { maxY = p.y }
        }
        let w = max(1.0, Float(maxX - minX))
        let h = max(0.0, Float(maxY - minY))
        return h / w
    }

    /// Layer 2 — Unified Forehead & Eyebrow Temporal Lock (v29.4):
    /// Stabilizes swapped eyebrows AND the upper forehead band (y: 12%..27%) together as one solid unit
    /// BEFORE micro-sharpening so blinks & head turns never cause forehead flicker or brow softening.
    static func applyLayer2EyebrowTemporalLock(
        orig: [Float],
        prevOrig: [Float]?,
        gen: inout [Float],
        prevGen: [Float]?,
        browMask: [Float]?,
        foreheadMask: [Float]? = nil,
        size: Int
    ) {
        let plane = size * size
        guard let pg = prevGen, pg.count == plane * 3,
              gen.count == plane * 3 else { return }
        let hasBrow = (browMask != nil && browMask!.count == plane)
        let hasFh = (foreheadMask != nil && foreheadMask!.count == plane)
        guard hasBrow || hasFh else { return }
        let hasPrevOrig = (prevOrig != nil && prevOrig!.count == plane * 3 && orig.count == plane * 3)
        // [v30.3] Wide vertical smoothstep feather on forehead band (y: 10%..35%) -> ZERO horizontal seam above eyebrows during blinks!
        let fSize = Float(size)
        let y0 = Int(fSize * 0.10)
        let y1 = min(size, Int(fSize * 0.42))
        for y in y0..<y1 {
            let yn = (Float(y) + 0.5) / fSize
            // Smooth vertical envelope: ramps in 0.10->0.15, holds 0.15->0.20, feathers smoothly out 0.20->0.35
            let fhVertW: Float
            if yn < 0.15 {
                let t = min(max((yn - 0.10) / 0.05, 0.0), 1.0)
                fhVertW = t * t * (3.0 - 2.0 * t)
            } else if yn <= 0.20 {
                fhVertW = 1.0
            } else if yn < 0.35 {
                let t = 1.0 - min(max((yn - 0.20) / 0.15, 0.0), 1.0)
                fhVertW = t * t * (3.0 - 2.0 * t)
            } else {
                fhVertW = 0.0
            }
            let row = y * size
            for x in 0..<size {
                let i = row + x
                let bw: Float = hasBrow ? browMask![i] : 0.0
                let fw: Float = (fhVertW > 0.005 && hasFh) ? foreheadMask![i] : 0.0
                let isBrow = (bw > 0.10)
                let isFh = (fw > 0.22 && fhVertW > 0.005)
                if !isBrow && !isFh { continue }
                var pDelta: Float = 0.0
                if hasPrevOrig, let po = prevOrig {
                    pDelta = (abs(orig[i] - po[i]) +
                              abs(orig[plane + i] - po[plane + i]) +
                              abs(orig[2 * plane + i] - po[2 * plane + i])) * 0.3333
                }
                // [v30.3] Smooth decoupled brow vs feathered forehead temporal response (no brightness lag band!)
                let curAlpha: Float
                if isBrow {
                    let mtB = min(max((pDelta - 0.006) / 0.022, 0.0), 1.0)
                    let mwB = mtB * mtB * (3.0 - 2.0 * mtB)
                    curAlpha = 0.62 + 0.36 * mwB
                } else {
                    let mtF = min(max((pDelta - 0.012) / 0.040, 0.0), 1.0)
                    let mwF = mtF * mtF * (3.0 - 2.0 * mtF)
                    curAlpha = 0.50 + 0.48 * mwF
                }
                let zoneW: Float = isBrow ? min(1.0, (bw - 0.10) / 0.28) : min(1.0, (fw - 0.22) / 0.36) * fhVertW * 0.80
                let effAlpha = 1.0 - (1.0 - curAlpha) * zoneW
                let invA = 1.0 - effAlpha
                gen[i]             = effAlpha * gen[i]             + invA * pg[i]
                gen[plane + i]     = effAlpha * gen[plane + i]     + invA * pg[plane + i]
                gen[2 * plane + i] = effAlpha * gen[2 * plane + i] + invA * pg[2 * plane + i]
            }
        }
    }

    /// Layer 3A — Blink-Aware Eyelid Crease & Upper-Lash Ring Layer (decoupled from inner iris):
    /// - Expanded blink range (EAR 0.285 -> 0.135) keeps half-open / transitional blink frames (e.g. f113)
    ///   100% crisp with native 1080p curled eyelashes & smooth eyelid fold.
    /// - Protects open-eye upper lash-line crispness during glances while preserving 100% of swapped iris & sclera.
    static func applyLayer3BlinkAndLashLayer(
        orig: [Float],
        gen: [Float],
        finalMask: inout [Float],
        size: Int,
        leftEye: [CGPoint],
        rightEye: [CGPoint]
    ) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3, finalMask.count == plane else { return }
        let scale = Float(size) / 512.0

        func computeEyeEAR(_ eye: [CGPoint]) -> Float? {
            guard eye.count >= 4 else { return nil }
            if eye.count >= 16 {
                let d1 = Float(hypot(eye[12].x - eye[4].x, eye[12].y - eye[4].y))
                let d2 = Float(hypot(eye[11].x - eye[5].x, eye[11].y - eye[5].y))
                let d3 = Float(hypot(eye[13].x - eye[3].x, eye[13].y - eye[3].y))
                let ew = max(6.0, Float(hypot(eye[8].x - eye[0].x, eye[8].y - eye[0].y)))
                return (d1 + d2 + d3) / (3.0 * ew)
            }
            var minX = CGFloat.greatestFiniteMagnitude, maxX = -CGFloat.greatestFiniteMagnitude
            var minY = CGFloat.greatestFiniteMagnitude, maxY = -CGFloat.greatestFiniteMagnitude
            for p in eye {
                if p.x < minX { minX = p.x }; if p.x > maxX { maxX = p.x }
                if p.y < minY { minY = p.y }; if p.y > maxY { maxY = p.y }
            }
            return max(1.5, Float(maxY - minY)) / max(6.0, Float(maxX - minX))
        }
        // [v31.1] Bilateral blink-sync: gently couple L/R EAR when both eyes are closing together
        // (eliminates 1-frame asymmetric half-blink lag while preserving intentional winks!).
        let rawEarL = computeEyeEAR(leftEye)
        let rawEarR = computeEyeEAR(rightEye)
        let syncedPair: Bool = {
            guard let l = rawEarL, let r = rawEarR else { return false }
            return max(l, r) < 0.235 && abs(l - r) < 0.065
        }()
        let minPairEar: Float = min(rawEarL ?? 1.0, rawEarR ?? 1.0)

        for (eyeIdx, eye) in [leftEye, rightEye].enumerated() {
            guard eye.count >= 4, let ownEar = (eyeIdx == 0 ? rawEarL : rawEarR) else { continue }
            var minX = CGFloat.greatestFiniteMagnitude, maxX = -CGFloat.greatestFiniteMagnitude
            var minY = CGFloat.greatestFiniteMagnitude, maxY = -CGFloat.greatestFiniteMagnitude
            for p in eye {
                if p.x < minX { minX = p.x }
                if p.x > maxX { maxX = p.x }
                if p.y < minY { minY = p.y }
                if p.y > maxY { maxY = p.y }
            }
            let w = max(6.0, Float(maxX - minX))
            let h = max(1.5, Float(maxY - minY))
            let ear: Float = syncedPair ? (0.65 * ownEar + 0.35 * minPairEar) : ownEar
            let cx = Float(minX + maxX) * 0.5
            let cy = Float(minY + maxY) * 0.5
            let rx = max(5.0 * scale, w * 0.64)
            let ryBlink = max(5.0 * scale, max(h * 0.88, w * 0.22))

            // [v30.2] Crisp True-Blink Eyelid Passthrough (ear 0.195 -> 0.110 ramps blinkW 0 -> 1.0 decisively)
            // Eliminates muddy 50/50 double-eyelid crease during downcast/blinking frames!
            let bt = min(max((0.195 - ear) / 0.085, 0.0), 1.0)
            let blinkW: Float = min(1.0, (bt * bt * (3.0 - 2.0 * bt)) * 1.08)

            let padX = Int(ceil(rx * 1.18))
            let padUp = Int(ceil(ryBlink * 1.12 + 2.2 * scale))
            let padDn = Int(ceil(ryBlink * 1.05))
            let x0 = max(0, Int(floor(cx)) - padX)
            let x1 = min(size - 1, Int(ceil(cx)) + padX)
            let y0 = max(0, Int(floor(cy)) - padUp)
            let y1 = min(size - 1, Int(ceil(cy)) + padDn)
            if x0 > x1 || y0 > y1 { continue }

            let upperLashY0 = Float(minY) - 2.6 * scale
            let upperLashY1 = cy - h * 0.06

            for y in y0...y1 {
                let row = y * size
                let fy = Float(y) + 0.5
                let dyNorm = (fy - cy) / ryBlink
                for x in x0...x1 {
                    let i = row + x
                    let fx = Float(x) + 0.5
                    let dxNorm = (fx - cx) / rx
                    let r2 = dxNorm * dxNorm + dyNorm * dyNorm

                    var carve: Float = 0.0
                    if blinkW > 0.01 && r2 < 1.38 {
                        let ew = 1.0 - min(max((sqrt(r2) - 0.50) / 0.67, 0.0), 1.0)
                        let eSmooth = ew * ew * (3.0 - 2.0 * ew)
                        carve = max(carve, blinkW * eSmooth)
                    }

                    // 3A-2: Open/glancing upper lash-line & eyeliner ring crispness protection (dark lashes only)
                    if fy >= upperLashY0 && fy <= upperLashY1 && abs(dxNorm) <= 1.08 {
                        let oLum = 0.299 * orig[i] + 0.587 * orig[plane + i] + 0.114 * orig[2 * plane + i]
                        let gLum = 0.299 * gen[i]  + 0.587 * gen[plane + i]  + 0.114 * gen[2 * plane + i]
                        let darkExcess = gLum - oLum
                        if oLum < 0.34 && darkExcess > 0.042 {
                            let lt = min(max((darkExcess - 0.042) / 0.13, 0.0), 1.0)
                            let xFade = 1.0 - min(max((abs(dxNorm) - 0.76) / 0.32, 0.0), 1.0)
                            let yMid = (upperLashY0 + upperLashY1) * 0.5
                            let yHalf = max(1.6, (upperLashY1 - upperLashY0) * 0.5)
                            let yFade = 1.0 - min(max((abs(fy - yMid) / yHalf - 0.38) / 0.62, 0.0), 1.0)
                            let lashCarve = (lt * lt * (3.0 - 2.0 * lt)) * xFade * yFade * 0.62
                            carve = max(carve, lashCarve)
                        }
                    }

                    if carve > 0.005 {
                        finalMask[i] *= (1.0 - min(0.94, carve))
                    }
                }
            }
        }
    }

    /// Layer 3B — Dedicated Eye-Socket Temporal Lock + Pupil-Rim Anti-Polygon Smooth:
    /// Reduces frame-to-frame eye jitter down to native video stability without blink ghosting
    /// (motion-gated on orig) and gently rounds jagged oblique-angle pupil rims while keeping catchlights crisp.
    static func applyLayer3BEyeSocketAndIrisStabilizer(
        orig: [Float],
        prevOrig: [Float]?,
        gen: inout [Float],
        prevGen: [Float]?,
        size: Int,
        leftEye: [CGPoint],
        rightEye: [CGPoint]
    ) {
        let plane = size * size
        guard orig.count == plane * 3, gen.count == plane * 3 else { return }
        let hasTemporal = (prevGen != nil && prevGen!.count == plane * 3 && prevOrig != nil && prevOrig!.count == plane * 3)
        let scale = Float(size) / 512.0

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
                let ax = Float(a.x), ay = Float(a.y)
                let bx = Float(b.x), by = Float(b.y)
                let vx = bx - ax, vy = by - ay
                let len2 = vx * vx + vy * vy
                let t = len2 > 1e-4 ? min(max(((px - ax) * vx + (py - ay) * vy) / len2, 0.0), 1.0) : 0.0
                let dx = px - (ax + t * vx), dy = py - (ay + t * vy)
                let d2 = dx * dx + dy * dy
                if d2 < best2 { best2 = d2 }
            }
            return sqrt(best2)
        }

        for eye in [leftEye, rightEye] {
            guard eye.count >= 4 else { continue }
            var minX = CGFloat.greatestFiniteMagnitude, maxX = -CGFloat.greatestFiniteMagnitude
            var minY = CGFloat.greatestFiniteMagnitude, maxY = -CGFloat.greatestFiniteMagnitude
            for p in eye {
                if p.x < minX { minX = p.x }
                if p.x > maxX { maxX = p.x }
                if p.y < minY { minY = p.y }
                if p.y > maxY { maxY = p.y }
            }
            let w = max(6.0, Float(maxX - minX))
            let h = max(1.5, Float(maxY - minY))
            let ear = h / w
            let cx = Float(minX + maxX) * 0.5
            let cy = Float(minY + maxY) * 0.5
            let rx = max(6.0 * scale, w * 0.78)
            let ry = max(5.5 * scale, max(h * 1.15, w * 0.34))

            let x0 = max(1, Int(floor(cx - rx * 1.2)))
            let x1 = min(size - 2, Int(ceil(cx + rx * 1.2)))
            let y0 = max(1, Int(floor(cy - ry * 1.2)))
            let y1 = min(size - 2, Int(ceil(cy + ry * 1.2)))
            if x0 > x1 || y0 > y1 { continue }

            // [v30.2] 3B-1: Skip temporal blend during blinks/downcast eyes (ear < 0.21) so open lids NEVER ghost onto closing lids!
            if ear >= 0.21, hasTemporal, let pg = prevGen, let po = prevOrig {
                for y in y0...y1 {
                    let row = y * size
                    let dy = (Float(y) + 0.5 - cy) / ry
                    for x in x0...x1 {
                        let dx = (Float(x) + 0.5 - cx) / rx
                        let r2 = dx * dx + dy * dy
                        if r2 >= 1.35 { continue }
                        let i = row + x
                        let pDelta = (abs(orig[i] - po[i]) +
                                      abs(orig[plane + i] - po[plane + i]) +
                                      abs(orig[2 * plane + i] - po[2 * plane + i])) * 0.3333
                        // Instant release on any eyelid crease motion or saccade -> 100% razor-sharp lids & lashes
                        let mt = min(max((pDelta - 0.006) / 0.020, 0.0), 1.0)
                        let mw = mt * mt * (3.0 - 2.0 * mt)
                        let ew = 1.0 - min(max((sqrt(r2) - 0.55) / 0.60, 0.0), 1.0)
                        let socketW = ew * ew * (3.0 - 2.0 * ew)
                        let curA: Float = 0.62 + 0.36 * mw
                        let effA = 1.0 - (1.0 - curA) * socketW
                        let invA = 1.0 - effA
                        gen[i]             = effA * gen[i]             + invA * pg[i]
                        gen[plane + i]     = effA * gen[plane + i]     + invA * pg[plane + i]
                        gen[2 * plane + i] = effA * gen[2 * plane + i] + invA * pg[2 * plane + i]
                    }
                }
            }

            // 3B-2: Gentle anti-polygon pupil-rim anti-aliasing on open eyes (protects bright catchlights!)
            if ear >= 0.21 {
                let irx = max(3.0, w * 0.42)
                let iry = max(2.5, h * 0.56)
                let ix0 = max(1, Int(floor(cx - irx)))
                let ix1 = min(size - 2, Int(ceil(cx + irx)))
                let iy0 = max(1, Int(floor(cy - iry)))
                let iy1 = min(size - 2, Int(ceil(cy + iry)))
                if ix0 <= ix1 && iy0 <= iy1 {
                    let bw = ix1 - ix0 + 1
                    let bh = iy1 - iy0 + 1
                    var tmpR = [Float](repeating: 0, count: bw * bh)
                    var tmpG = [Float](repeating: 0, count: bw * bh)
                    var tmpB = [Float](repeating: 0, count: bw * bh)
                    for ly in 0..<bh {
                        let y = iy0 + ly
                        let ym = (y - 1) * size, yRow = y * size, yp = (y + 1) * size
                        for lx in 0..<bw {
                            let x = ix0 + lx
                            let idx = yRow + x
                            let cR = gen[idx], cG = gen[plane + idx], cB = gen[2 * plane + idx]
                            let lum = 0.299 * cR + 0.587 * cG + 0.114 * cB
                            // Never soften bright white specular catchlights (lum > 0.55)
                            if lum > 0.55 {
                                tmpR[ly * bw + lx] = cR; tmpG[ly * bw + lx] = cG; tmpB[ly * bw + lx] = cB
                                continue
                            }
                            let avgR = (gen[ym + x] + gen[yp + x] + gen[yRow + x - 1] + gen[yRow + x + 1] + cR * 4.0) * 0.125
                            let avgG = (gen[plane + ym + x] + gen[plane + yp + x] + gen[plane + yRow + x - 1] + gen[plane + yRow + x + 1] + cG * 4.0) * 0.125
                            let avgB = (gen[2 * plane + ym + x] + gen[2 * plane + yp + x] + gen[2 * plane + yRow + x - 1] + gen[2 * plane + yRow + x + 1] + cB * 4.0) * 0.125
                            let wAA: Float = 0.24
                            tmpR[ly * bw + lx] = cR * (1.0 - wAA) + avgR * wAA
                            tmpG[ly * bw + lx] = cG * (1.0 - wAA) + avgG * wAA
                            tmpB[ly * bw + lx] = cB * (1.0 - wAA) + avgB * wAA
                        }
                    }
                    for ly in 0..<bh {
                        let row = (iy0 + ly) * size
                        for lx in 0..<bw {
                            let idx = row + ix0 + lx
                            gen[idx]             = tmpR[ly * bw + lx]
                            gen[plane + idx]     = tmpG[ly * bw + lx]
                            gen[2 * plane + idx] = tmpB[ly * bw + lx]
                        }
                    }
                }

                // [v31.1] 3B-3: Lower-Sclera Lens-Ghost Cleanup + Lower Waterline Crispness
                // Removes the dark-grey arc left on exposed lower sclera when target video wears big circle lenses
                // while source face has smaller natural irises (strictly inside eye polygon, zero iris/skin impact).
                if eye.count >= 8 {
                    let sx0 = max(1, Int(floor(Float(minX))))
                    let sx1 = min(size - 2, Int(ceil(Float(maxX))))
                    let sy0 = max(1, Int(floor(Float(minY))))
                    let sy1 = min(size - 2, Int(ceil(Float(maxY))))
                    if sx0 <= sx1 && sy0 <= sy1 {
                        // Estimate clean sclera luminance from brightest low-saturation sclera pixels in this eye
                        var maxScleraLum: Float = 0.62
                        for y in sy0...sy1 {
                            let row = y * size
                            let fy = Float(y) + 0.5
                            for x in sx0...sx1 {
                                let fx = Float(x) + 0.5
                                if !pointInPoly(fx, fy, eye) { continue }
                                let idx = row + x
                                let r = gen[idx], g = gen[plane + idx], b = gen[2 * plane + idx]
                                let mx = max(r, max(g, b)), mn = min(r, min(g, b))
                                let sat = mx - mn
                                let lum = 0.299 * r + 0.587 * g + 0.114 * b
                                if sat < 0.14 && lum > maxScleraLum && lum < 0.84 {
                                    maxScleraLum = lum
                                }
                            }
                        }
                        let scleraTarget = min(max(maxScleraLum * 0.96, 0.62), 0.76)

                        // Lift muddy grey lens-ghost pixels strictly in lower half of sclera where orig was dark lens
                        let lowerStartY = cy + h * 0.04
                        for y in sy0...sy1 {
                            let fy = Float(y) + 0.5
                            if fy < lowerStartY { continue }
                            let row = y * size
                            let yRamp = min(max((fy - lowerStartY) / max(1.5, h * 0.18), 0.0), 1.0)
                            for x in sx0...sx1 {
                                let fx = Float(x) + 0.5
                                if !pointInPoly(fx, fy, eye) { continue }
                                let idx = row + x
                                let oLum = 0.299 * orig[idx] + 0.587 * orig[plane + idx] + 0.114 * orig[2 * plane + idx]
                                if oLum > 0.34 { continue } // Only act where original video had dark lens/shadow
                                let gR = gen[idx], gG = gen[plane + idx], gB = gen[2 * plane + idx]
                                let gLum = 0.299 * gR + 0.587 * gG + 0.114 * gB
                                let gSat = max(gR, max(gG, gB)) - min(gR, min(gG, gB))
                                // Skip true dark iris/pupil (< 0.25) and warm pinkish skin/waterline (sat >= 0.18)
                                if gLum <= 0.25 || gLum >= scleraTarget - 0.02 || gSat >= 0.18 { continue }
                                let irisGuard = min(max((gLum - 0.25) / 0.14, 0.0), 1.0)
                                let satGuard = 1.0 - min(max((gSat - 0.10) / 0.08, 0.0), 1.0)
                                let lensDarkW = min(max((0.34 - oLum) / 0.18, 0.0), 1.0)
                                let dEdge = minDistToPoly(fx, fy, eye)
                                let edgeGuard = min(max((dEdge - 0.4 * scale) / max(1.0, 1.6 * scale), 0.0), 1.0)
                                let cleanW = min(0.62, yRamp * irisGuard * satGuard * lensDarkW * edgeGuard * 0.62)
                                if cleanW <= 0.01 { continue }
                                let tR = scleraTarget
                                let tG = scleraTarget * 0.985
                                let tB = scleraTarget * 0.975
                                gen[idx]             = gR * (1.0 - cleanW) + tR * cleanW
                                gen[plane + idx]     = gG * (1.0 - cleanW) + tG * cleanW
                                gen[2 * plane + idx] = gB * (1.0 - cleanW) + tB * cleanW
                            }
                        }

                        // Subtle 1-tap vertical waterline definition right along lower eyelid edge
                        let wlY0 = max(1, Int(floor(Float(maxY) - 1.4 * scale)))
                        let wlY1 = min(size - 2, Int(ceil(Float(maxY) + 1.8 * scale)))
                        if wlY0 <= wlY1 {
                            for y in wlY0...wlY1 {
                                let row = y * size
                                let ym = (y - 1) * size
                                let yp = (y + 1) * size
                                for x in sx0...sx1 {
                                    let dxN = abs((Float(x) + 0.5 - cx) / max(4.0, w * 0.5))
                                    if dxN > 0.85 { continue }
                                    let xFade = 1.0 - min(max((dxN - 0.55) / 0.30, 0.0), 1.0)
                                    let k: Float = 0.20 * xFade
                                    let idx = row + x
                                    for c in 0..<3 {
                                        let off = c * plane
                                        let cur = gen[off + idx]
                                        let blurV = 0.5 * (gen[off + ym + x] + gen[off + yp + x])
                                        gen[off + idx] = min(max(cur + (cur - blurV) * k, 0.0), 1.0)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Layer 6 — Multi-Scale 7x7 (r=3) Integral-Image Guided Foreground Hair Over-Compositing:
    /// Uses O(1) prefix-sum box filters so a full 7x7 guided window runs even faster than 3x3 while
    /// snapping both thick bangs and fine 2px wispy hair strands razor-tight onto real strand edges.
    static func applyLayer5GuidedHairOverComposite(
        orig: [Float],
        fgKeep: inout [Float],
        browProt: [Float],
        size: Int
    ) {
        let plane = size * size
        guard orig.count == plane * 3, fgKeep.count == plane, browProt.count == plane else { return }
        let bandH = min(size, Int(Float(size) * 0.46))
        guard bandH > 10 else { return }

        let w = size
        let h = bandH
        let n = w * h
        var guide = [Float](repeating: 0, count: n)
        var hairAlpha = [Float](repeating: 0, count: n)
        for i in 0..<n {
            guide[i] = 0.299 * orig[i] + 0.587 * orig[plane + i] + 0.114 * orig[2 * plane + i]
            hairAlpha[i] = 1.0 - fgKeep[i]
        }

        // [v30.2] Exact separable 3x3 (r = 1) Guided Filter: razor-sharp on 2-3px eyebrow tail + fine hair strands,
        // ZERO 7x7 smudge and ZERO Float32 SAT cancellation error!
        let r = 1
        func boxMean(_ src: [Float]) -> [Float] {
            var tmp = [Float](repeating: 0, count: n)
            for y in 0..<h {
                let row = y * w
                for x in 0..<w {
                    let x0 = max(0, x - r), x1 = min(w - 1, x + r)
                    var s: Float = 0
                    for kx in x0...x1 { s += src[row + kx] }
                    tmp[row + x] = s / Float(x1 - x0 + 1)
                }
            }
            var out = [Float](repeating: 0, count: n)
            for y in 0..<h {
                let y0 = max(0, y - r), y1 = min(h - 1, y + r)
                let invH = 1.0 / Float(y1 - y0 + 1)
                let outRow = y * w
                for x in 0..<w {
                    var s: Float = 0
                    for ky in y0...y1 { s += tmp[ky * w + x] }
                    out[outRow + x] = s * invH
                }
            }
            return out
        }

        var ii = [Float](repeating: 0, count: n)
        var ip = [Float](repeating: 0, count: n)
        for i in 0..<n {
            ii[i] = guide[i] * guide[i]
            ip[i] = guide[i] * hairAlpha[i]
        }
        let meanI = boxMean(guide)
        let meanP = boxMean(hairAlpha)
        let meanII = boxMean(ii)
        let meanIP = boxMean(ip)

        let eps: Float = 0.0009
        var aBuf = [Float](repeating: 0, count: n)
        var bBuf = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let varI = max(0.0, meanII[i] - meanI[i] * meanI[i])
            let covIP = meanIP[i] - meanI[i] * meanP[i]
            let a = covIP / (varI + eps)
            aBuf[i] = a
            bBuf[i] = meanP[i] - a * meanI[i]
        }
        let meanA = boxMean(aBuf)
        let meanB = boxMean(bBuf)

        for i in 0..<n {
            let curP = hairAlpha[i]
            if curP <= 0.015 || curP >= 0.985 { continue }
            var q = min(max(meanA[i] * guide[i] + meanB[i], 0.0), 1.0)
            // [v30.2] Decisive foreground hair snap inside brow-hair zone: keeps eyebrow tail + hair strand razor-sharp!
            if browProt[i] > 0.04 {
                if q > 0.68 {
                    q = 1.0
                } else if q < 0.22 {
                    q = 0.0
                } else {
                    let s = min(max((q - 0.22) / 0.46, 0.0), 1.0)
                    q = s * s * (3.0 - 2.0 * s)
                }
            }
            fgKeep[i] = 1.0 - q
        }
    }

    // MARK: - [v30.0] Optical-Flow Warped Mask Stabilization (Zero Edge Boiling + Zero Ghost Trail)

    /// Estimates a dense 16x16 block optical-flow field from `currOrig` back to `prevOrig`,
    /// bilinearly warps `prevMask` onto the exact new position of moving hair strands & occluders,
    /// and blends with warped-photometric residual gating -> eliminates edge boiling WITHOUT ghost lag!
    static func applyOpticalFlowWarpedMaskLock(
        currOrig: [Float],
        prevOrig: [Float],
        currMask: inout [Float],
        prevMask: [Float],
        browProt: [Float]?,
        size: Int
    ) {
        let plane = size * size
        guard currOrig.count == plane * 3, prevOrig.count == plane * 3,
              currMask.count == plane, prevMask.count == plane, size >= 64 else { return }

        let grid = 16
        let cell = size / grid
        var flowX = [Float](repeating: 0, count: grid * grid)
        var flowY = [Float](repeating: 0, count: grid * grid)

        // Coarse-to-fine 2D block matching (-6..+6 px) on luma (only upper 80% where hair/face/hands sit)
        for gy in 0..<grid {
            let cy0 = gy * cell + cell / 4
            let cy1 = min(size - 1, gy * cell + (cell * 3) / 4)
            for gx in 0..<grid {
                let cx0 = gx * cell + cell / 4
                let cx1 = min(size - 1, gx * cell + (cell * 3) / 4)
                var bestDx = 0, bestDy = 0
                var bestSad: Float = 1e9

                // Coarse search (step 2, range -6..+6)
                for dy in stride(from: -6, through: 6, by: 2) {
                    for dx in stride(from: -6, through: 6, by: 2) {
                        var sad: Float = 0
                        var cnt = 0
                        for y in stride(from: cy0, to: cy1, by: 4) {
                            let py = y + dy
                            if py < 0 || py >= size { continue }
                            let rC = y * size, rP = py * size
                            for x in stride(from: cx0, to: cx1, by: 4) {
                                let px = x + dx
                                if px < 0 || px >= size { continue }
                                let iC = rC + x, iP = rP + px
                                let lC = 0.299 * currOrig[iC] + 0.587 * currOrig[plane + iC] + 0.114 * currOrig[2 * plane + iC]
                                let lP = 0.299 * prevOrig[iP] + 0.587 * prevOrig[plane + iP] + 0.114 * prevOrig[2 * plane + iP]
                                sad += abs(lC - lP)
                                cnt += 1
                            }
                        }
                        if cnt > 0 {
                            // [v30.1] Tiny zero-motion prior prevents flat forehead/hair regions from drifting to (-6, -6)!
                            let score = (sad / Float(cnt)) + 0.0008 * Float(abs(dx) + abs(dy))
                            if score < bestSad { bestSad = score; bestDx = dx; bestDy = dy }
                        }
                    }
                }
                // Fine 1px refinement around best coarse match
                let cDx = bestDx, cDy = bestDy
                for dy in (cDy - 1)...(cDy + 1) {
                    for dx in (cDx - 1)...(cDx + 1) {
                        if dx == cDx && dy == cDy { continue }
                        var sad: Float = 0
                        var cnt = 0
                        for y in stride(from: cy0, to: cy1, by: 4) {
                            let py = y + dy
                            if py < 0 || py >= size { continue }
                            let rC = y * size, rP = py * size
                            for x in stride(from: cx0, to: cx1, by: 4) {
                                let px = x + dx
                                if px < 0 || px >= size { continue }
                                let iC = rC + x, iP = rP + px
                                let lC = 0.299 * currOrig[iC] + 0.587 * currOrig[plane + iC] + 0.114 * currOrig[2 * plane + iC]
                                let lP = 0.299 * prevOrig[iP] + 0.587 * prevOrig[plane + iP] + 0.114 * prevOrig[2 * plane + iP]
                                sad += abs(lC - lP)
                                cnt += 1
                            }
                        }
                        if cnt > 0 {
                            let score = (sad / Float(cnt)) + 0.0008 * Float(abs(dx) + abs(dy))
                            if score < bestSad { bestSad = score; bestDx = dx; bestDy = dy }
                        }
                    }
                }
                flowX[gy * grid + gx] = Float(bestDx)
                flowY[gy * grid + gx] = Float(bestDy)
            }
        }

        // Smooth flow field 3x3 so block boundaries never tear
        var sFlowX = flowX, sFlowY = flowY
        for gy in 0..<grid {
            for gx in 0..<grid {
                var sx: Float = 0, sy: Float = 0, cnt: Float = 0
                for oy in max(0, gy - 1)...min(grid - 1, gy + 1) {
                    for ox in max(0, gx - 1)...min(grid - 1, gx + 1) {
                        sx += flowX[oy * grid + ox]
                        sy += flowY[oy * grid + ox]
                        cnt += 1
                    }
                }
                sFlowX[gy * grid + gx] = sx / cnt
                sFlowY[gy * grid + gx] = sy / cnt
            }
        }

        // Warp prevMask along smooth flow field and blend adaptively across the upper-face + occluder rim
        let hasBrow = (browProt != nil && browProt!.count == plane)
        let invCell = 1.0 / Float(cell)
        let maxF = Float(size - 2)
        for y in 0..<size {
            let fyG = min(Float(grid - 1) - 1e-4, max(0.0, (Float(y) + 0.5) * invCell - 0.5))
            let gy0 = Int(fyG), gy1 = min(grid - 1, gy0 + 1)
            let wy = fyG - Float(gy0)
            let row = y * size
            let inUpperHalf = (y < Int(Float(size) * 0.45))
            for x in 0..<size {
                let i = row + x
                let curM = currMask[i]
                // Focus strictly on upper hair/brow zone OR occluder transition rims (0.01..0.99)
                if !inUpperHalf && (curM <= 0.01 || curM >= 0.99) { continue }

                let fxG = min(Float(grid - 1) - 1e-4, max(0.0, (Float(x) + 0.5) * invCell - 0.5))
                let gx0 = Int(fxG), gx1 = min(grid - 1, gx0 + 1)
                let wx = fxG - Float(gx0)

                let k00 = gy0 * grid + gx0, k10 = gy0 * grid + gx1
                let k01 = gy1 * grid + gx0, k11 = gy1 * grid + gx1
                let w00 = (1 - wx) * (1 - wy), w10 = wx * (1 - wy), w01 = (1 - wx) * wy, w11 = wx * wy
                let vx = sFlowX[k00] * w00 + sFlowX[k10] * w10 + sFlowX[k01] * w01 + sFlowX[k11] * w11
                let vy = sFlowY[k00] * w00 + sFlowY[k10] * w10 + sFlowY[k01] * w01 + sFlowY[k11] * w11

                let sx = min(max(Float(x) + vx, 0.0), maxF)
                let sy = min(max(Float(y) + vy, 0.0), maxF)
                let ix0 = Int(sx), iy0 = Int(sy)
                let ax = sx - Float(ix0), ay = sy - Float(iy0)
                let p00 = iy0 * size + ix0
                let warpedPrevM = prevMask[p00] * (1 - ax) * (1 - ay)
                                + prevMask[p00 + 1] * ax * (1 - ay)
                                + prevMask[p00 + size] * (1 - ax) * ay
                                + prevMask[p00 + size + 1] * ax * ay

                // Warped photometric residual: small when hair/hand moved smoothly along flow, large if new occluder appeared
                let pR = prevOrig[p00] * (1 - ax) * (1 - ay) + prevOrig[p00 + 1] * ax * (1 - ay) + prevOrig[p00 + size] * (1 - ax) * ay + prevOrig[p00 + size + 1] * ax * ay
                let pG = prevOrig[plane + p00] * (1 - ax) * (1 - ay) + prevOrig[plane + p00 + 1] * ax * (1 - ay) + prevOrig[plane + p00 + size] * (1 - ax) * ay + prevOrig[plane + p00 + size + 1] * ax * ay
                let pB = prevOrig[2 * plane + p00] * (1 - ax) * (1 - ay) + prevOrig[2 * plane + p00 + 1] * ax * (1 - ay) + prevOrig[2 * plane + p00 + size] * (1 - ax) * ay + prevOrig[2 * plane + p00 + size + 1] * ax * ay
                let warpedDelta = (abs(currOrig[i] - pR) + abs(currOrig[plane + i] - pG) + abs(currOrig[2 * plane + i] - pB)) * 0.3333

                let mt = min(max((warpedDelta - 0.018) / 0.048, 0.0), 1.0)
                let mw = mt * mt * (3.0 - 2.0 * mt)
                let isBrow = hasBrow && (browProt![i] > 0.08)
                let alpha: Float = isBrow ? (0.28 + 0.66 * mw) : (0.36 + 0.58 * mw)
                currMask[i] = alpha * curM + (1.0 - alpha) * warpedPrevM
            }
        }
    }

}
