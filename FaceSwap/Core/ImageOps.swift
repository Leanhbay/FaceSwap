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

    // MARK: - Mask

    /// Soft elliptical face mask in the aligned 128 space.
    static func faceMask(size: Int) -> [Float] {
        var mask = [Float](repeating: 0, count: size * size)
        let s = Double(size) / 128.0
        let cx = 64.0 * s
        let cy = 68.0 * s
        let rx = 47.0 * s
        let ry = 59.0 * s
        let inner = 0.80
        let outer = 1.02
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

    // MARK: - Color transfer

    /// Make `gen` (generated face) match the colour statistics of `orig` (the real pixels
    /// underneath it), measured only inside the mask.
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

    /// Blend the swapped 128x128 face back into the frame.
    /// `faceToFrame` maps a face-crop pixel -> frame pixel.
    /// Mild unsharp mask in planar RGB [0...1] to restore crisp eye/lip edges after 128x128 inference.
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
                          strength: Double = 1.0) {
        guard face.count == size * size * 3 else { return }
        let plane = size * size
        let inv = m.inverse()

        // Bounding box in frame space (from the four corners of the face crop).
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

        for fy in y0...y1 {
            let rowBase = fy * bpr
            for fx in x0...x1 {
                let (ux, uy) = inv.apply(Double(fx), Double(fy))
                let mx = Int(ux.rounded())
                let my = Int(uy.rounded())
                guard mx >= 0, my >= 0, mx < size, my < size else { continue }
                let maskV = mask[my * size + mx]
                if maskV <= 0.004 { continue }

                let gx = ux - 0.5
                let gy = uy - 0.5
                let gx0 = Int(floor(gx)), gy0 = Int(floor(gy))
                let ax = gx - Double(gx0), ay = gy - Double(gy0)
                let gx1 = gx0 + 1, gy1 = gy0 + 1
                guard gx0 >= 0, gy0 >= 0, gx1 < size, gy1 < size else { continue }

                let i00 = gy0 * size + gx0
                let i10 = gy0 * size + gx1
                let i01 = gy1 * size + gx0
                let i11 = gy1 * size + gx1
                let w00 = (1 - ax) * (1 - ay)
                let w10 = ax * (1 - ay)
                let w01 = (1 - ax) * ay
                let w11 = ax * ay

                let a = min(max(Double(maskV) * strength, 0.0), 1.0)
                let p = rowBase + fx * 4

                for c in 0..<3 {
                    let vNorm = Double(face[c * plane + i00]) * w00
                        + Double(face[c * plane + i10]) * w10
                        + Double(face[c * plane + i01]) * w01
                        + Double(face[c * plane + i11]) * w11
                    let v255 = min(max(vNorm, 0.0), 1.0) * 255.0
                    let idx: Int
                    switch c {
                    case 0: idx = p + 2      // R
                    case 1: idx = p + 1      // G
                    default: idx = p         // B
                    }
                    let orig = Double(base[idx])
                    let blended = orig * (1.0 - a) + v255 * a
                    base[idx] = UInt8(min(max(blended, 0.0), 255.0).rounded())
                }
            }
        }
    }
}
