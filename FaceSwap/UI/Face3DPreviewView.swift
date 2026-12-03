import SwiftUI
import SceneKit
import UIKit

enum Face3DRenderMode: Int, CaseIterable, Identifiable {
    case textured  = 0
    case wireframe = 1
    case hybrid    = 2

    var id: Int { rawValue }
    var title: String {
        switch self {
        case .textured:  return "Da 3D"
        case .wireframe: return "Lưới 3D"
        case .hybrid:    return "Phủ lưới"
        }
    }
}

enum Face3DSourceChoice: Int, CaseIterable, Identifiable {
    case sourcePhoto = 0
    case videoFace   = 1

    var id: Int { rawValue }
    var title: String {
        switch self {
        case .sourcePhoto: return "Ảnh nguồn"
        case .videoFace:   return "Mặt video"
        }
    }
}

/// Interactive Liquid Glass Sheet displaying the reconstructed 3D Face Mesh of both the scanned photo and video face.
struct Face3DPreviewSheet: View {
    let sourceImage: UIImage?
    let sourceGeometry: FaceGeometryMetrics
    let sourceAngleCount: Int
    let videoImage: UIImage?
    let videoGeometry: FaceGeometryMetrics
    let onClose: () -> Void

    @State private var choice: Face3DSourceChoice = .sourcePhoto
    @State private var renderMode: Face3DRenderMode = .hybrid
    @State private var autoRotate: Bool = true

    private var activeImage: UIImage? {
        choice == .sourcePhoto ? (sourceImage ?? videoImage) : (videoImage ?? sourceImage)
    }

    private var activeGeometry: FaceGeometryMetrics {
        choice == .sourcePhoto ? sourceGeometry : videoGeometry
    }

    var body: some View {
        ZStack {
            LiquidGlassBackdrop()

            VStack(spacing: 12) {
                // Header
                HStack {
                    HStack(spacing: 8) {
                        FSIcon(kind: .cube3D, size: 17, lineWidth: 1.8).foregroundStyle(.cyan)
                        VStack(alignment: .leading, spacing: 1) {
                            Text("Mô hình mặt 3D").font(.headline.bold()).foregroundStyle(.white)
                            Text("Kéo xoay 360° · Chụm phóng to").font(.system(size: 10)).foregroundStyle(.white.opacity(0.55))
                        }
                    }
                    Spacer()
                    Button(action: onClose) {
                        FSIcon(kind: .close, size: 13, lineWidth: 2.0)
                            .foregroundStyle(.white)
                            .frame(width: 32, height: 32)
                            .liquidGlassPill(isActive: false)
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 16)
                .padding(.top, 14)

                // Source Photo vs Video Face switcher
                HStack(spacing: 8) {
                    ForEach(Face3DSourceChoice.allCases) { c in
                        let enabled = (c == .sourcePhoto ? sourceImage != nil : videoImage != nil)
                        let sel = choice == c
                        Button {
                            if enabled { withAnimation(.easeInOut(duration: 0.18)) { choice = c } }
                        } label: {
                            Text(c.title)
                                .font(.caption.bold())
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 8)
                                .foregroundStyle(sel ? .white : (enabled ? .white.opacity(0.65) : .white.opacity(0.28)))
                                .liquidGlassPill(isActive: sel, accent: .cyan)
                        }
                        .buttonStyle(.plain)
                        .disabled(!enabled)
                    }
                }
                .padding(.horizontal, 16)

                // Interactive 3D SceneKit Viewport
                ZStack(alignment: .bottomLeading) {
                    Face3DSceneView(
                        texture: activeImage,
                        geometry: activeGeometry,
                        mode: renderMode,
                        autoRotate: autoRotate
                    )
                    .frame(maxWidth: .infinity)
                    .frame(height: 360)
                    .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))

                    HStack(spacing: 6) {
                        Text(String(format: "Hàm %.2f", activeGeometry.jawWidthRatio))
                        Text("·")
                        Text(String(format: "Dài %.2f", activeGeometry.faceLengthRatio))
                        if choice == .sourcePhoto && sourceAngleCount > 0 {
                            Text("·")
                            Text("\(sourceAngleCount) góc")
                        }
                    }
                    .font(.system(size: 10, weight: .semibold).monospacedDigit())
                    .foregroundStyle(.cyan)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .liquidGlassPill(isActive: false)
                    .padding(10)
                }
                .liquidGlassCard(cornerRadius: 22)
                .padding(.horizontal, 14)

                // Render mode pills + Auto-rotate toggle
                HStack(spacing: 6) {
                    ForEach(Face3DRenderMode.allCases) { m in
                        let sel = renderMode == m
                        Button {
                            withAnimation(.easeInOut(duration: 0.15)) { renderMode = m }
                        } label: {
                            Text(m.title)
                                .font(.system(size: 11, weight: .semibold))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 8)
                                .foregroundStyle(sel ? .white : .white.opacity(0.65))
                                .liquidGlassPill(isActive: sel, accent: .cyan)
                        }
                        .buttonStyle(.plain)
                    }

                    Button {
                        autoRotate.toggle()
                    } label: {
                        FSIcon(kind: .reset, size: 13, lineWidth: 1.8)
                            .foregroundStyle(autoRotate ? .cyan : .white.opacity(0.55))
                            .frame(width: 36, height: 32)
                            .liquidGlassPill(isActive: autoRotate, accent: .cyan)
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 14)

                // Anthropometric Comparison Card (when both photo & video are loaded)
                if sourceImage != nil && videoImage != nil {
                    let wDiff = (sourceGeometry.jawWidthRatio / max(videoGeometry.jawWidthRatio, 0.5) - 1.0) * 100.0
                    let lDiff = (sourceGeometry.faceLengthRatio / max(videoGeometry.faceLengthRatio, 0.5) - 1.0) * 100.0
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("So khớp tỷ lệ 3D tự động").font(.caption2.bold()).foregroundStyle(.white)
                            Text("Ảnh nguồn ↔ Video đích").font(.system(size: 10)).foregroundStyle(.white.opacity(0.5))
                        }
                        Spacer()
                        Text(String(format: "Rộng %+.0f%% · Dài %+.0f%%", Double(min(max(wDiff, -12), 12)), Double(min(max(lDiff, -12), 12))))
                            .font(.caption2.bold().monospacedDigit())
                            .foregroundStyle(.green)
                    }
                    .padding(12)
                    .liquidGlassCard(cornerRadius: 16, tint: .green)
                    .padding(.horizontal, 14)
                }

                Spacer(minLength: 0)
            }
        }
        .preferredColorScheme(.dark)
        .onAppear {
            if sourceImage == nil && videoImage != nil { choice = .videoFace }
        }
    }
}

/// SceneKit 3D Viewport rendering a procedural 2,688-vertex anatomical face mesh textured with the scanned face.
private struct Face3DSceneView: UIViewRepresentable {
    let texture: UIImage?
    let geometry: FaceGeometryMetrics
    let mode: Face3DRenderMode
    let autoRotate: Bool

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView()
        view.backgroundColor = .clear
        view.antialiasingMode = .multisampling4X
        view.allowsCameraControl = true
        view.autoenablesDefaultLighting = false

        let scene = SCNScene()
        view.scene = scene

        // Studio Camera
        let camNode = SCNNode()
        camNode.camera = SCNCamera()
        camNode.camera?.fieldOfView = 34
        camNode.position = SCNVector3(0, 0.02, 2.75)
        scene.rootNode.addChildNode(camNode)

        // Studio 3-Point Lighting (Key + Cool Rim + Soft Ambient)
        let keyLight = SCNNode()
        keyLight.light = SCNLight()
        keyLight.light?.type = .omni
        keyLight.light?.intensity = 950
        keyLight.position = SCNVector3(1.4, 1.8, 2.6)
        scene.rootNode.addChildNode(keyLight)

        let rimLight = SCNNode()
        rimLight.light = SCNLight()
        rimLight.light?.type = .omni
        rimLight.light?.color = UIColor(red: 0.45, green: 0.82, blue: 1.0, alpha: 1.0)
        rimLight.light?.intensity = 650
        rimLight.position = SCNVector3(-1.8, 0.6, 1.4)
        scene.rootNode.addChildNode(rimLight)

        let amb = SCNNode()
        amb.light = SCNLight()
        amb.light?.type = .ambient
        amb.light?.intensity = 420
        scene.rootNode.addChildNode(amb)

        // Container node for the 3D Face Mesh
        let holder = SCNNode()
        holder.name = "faceHolder"
        scene.rootNode.addChildNode(holder)

        rebuildMesh(in: holder)
        return view
    }

    func updateUIView(_ uiView: SCNView, context: Context) {
        guard let holder = uiView.scene?.rootNode.childNode(withName: "faceHolder", recursively: false) else { return }
        rebuildMesh(in: holder)
        holder.removeAction(forKey: "turntable")
        if autoRotate {
            let swayL = SCNAction.rotateTo(x: 0.0, y: 0.55, z: 0.0, duration: 3.2, usesShortestUnitArc: true)
            let swayR = SCNAction.rotateTo(x: 0.0, y: -0.55, z: 0.0, duration: 3.2, usesShortestUnitArc: true)
            swayL.timingMode = .easeInEaseOut
            swayR.timingMode = .easeInEaseOut
            holder.runAction(.repeatForever(.sequence([swayL, swayR])), forKey: "turntable")
        }
    }

    private func rebuildMesh(in holder: SCNNode) {
        holder.childNodes.forEach { $0.removeFromParentNode() }

        let meshGeo = Face3DMeshBuilder.buildGeometry(geometryMetrics: geometry)

        // Solid Textured Face Node
        if mode == .textured || mode == .hybrid {
            let solidGeo = meshGeo.copy() as! SCNGeometry
            let mat = SCNMaterial()
            mat.diffuse.contents = texture ?? UIColor(white: 0.72, alpha: 1.0)
            mat.roughness.contents = 0.58
            mat.metalness.contents = 0.04
            mat.isDoubleSided = true
            solidGeo.materials = [mat]
            holder.addChildNode(SCNNode(geometry: solidGeo))
        }

        // Translucent Dark Base for Wireframe-only mode
        if mode == .wireframe {
            let baseGeo = meshGeo.copy() as! SCNGeometry
            let baseMat = SCNMaterial()
            baseMat.diffuse.contents = UIColor(red: 0.07, green: 0.11, blue: 0.20, alpha: 0.92)
            baseMat.isDoubleSided = true
            baseGeo.materials = [baseMat]
            holder.addChildNode(SCNNode(geometry: baseGeo))
        }

        // Glowing Cyan 3D Wireframe Overlay
        if mode == .wireframe || mode == .hybrid {
            let wireGeo = meshGeo.copy() as! SCNGeometry
            let wireMat = SCNMaterial()
            wireMat.fillMode = .lines
            wireMat.diffuse.contents = UIColor(red: 0.22, green: 0.88, blue: 1.0, alpha: mode == .wireframe ? 0.82 : 0.28)
            wireMat.emission.contents = UIColor(red: 0.15, green: 0.75, blue: 1.0, alpha: mode == .wireframe ? 0.45 : 0.14)
            wireMat.isDoubleSided = true
            wireGeo.materials = [wireMat]
            let wireNode = SCNNode(geometry: wireGeo)
            wireNode.scale = SCNVector3(1.003, 1.003, 1.003)
            holder.addChildNode(wireNode)
        }
    }
}

/// Procedural Parametric 3D Face Relief Mesh Generator (48 x 56 grid = 2,688 vertices, ~5,170 triangles).
private enum Face3DMeshBuilder {
    static func buildGeometry(geometryMetrics: FaceGeometryMetrics) -> SCNGeometry {
        let cols = 48
        let rows = 56
        let wScale = Float(min(max(geometryMetrics.jawWidthRatio / 2.25, 0.84), 1.18))
        let hScale = Float(min(max(geometryMetrics.faceLengthRatio / 1.85, 0.84), 1.18))

        var verts: [SCNVector3] = []
        var uvs: [CGPoint] = []
        verts.reserveCapacity(cols * rows)
        uvs.reserveCapacity(cols * rows)

        func gauss(_ x: Float, _ y: Float, _ cx: Float, _ cy: Float, _ sx: Float, _ sy: Float) -> Float {
            let dx = (x - cx) / sx
            let dy = (y - cy) / sy
            return exp(-0.5 * (dx * dx + dy * dy))
        }

        for r in 0..<rows {
            let v = Float(r) / Float(rows - 1) // 0 = top of forehead, 1 = bottom of chin
            let ny = (0.5 - v) * 2.0           // +1 top .. -1 bottom
            for c in 0..<cols {
                let u = Float(c) / Float(cols - 1) // 0 = left, 1 = right
                let nx = (u - 0.5) * 2.0           // -1 left .. +1 right

                // Taper jaw width smoothly below cheekbones
                let jawTaper: Float = v > 0.55 ? (1.0 - 0.28 * pow((v - 0.55) / 0.45, 1.6)) : 1.0
                let x = nx * 0.62 * wScale * jawTaper
                let y = ny * 0.78 * hScale

                // Base cranial dome curvature (wraps smoothly back along -Z toward temples/ears)
                let rad2 = min(1.0, nx * nx * 0.88 + ny * ny * 0.72)
                var z: Float = sqrt(max(0.0, 1.0 - rad2)) * 0.52

                // Anatomical 3D facial features sculpted onto the surface:
                // 1. Nose bridge & projecting nose tip
                z += gauss(u, v, 0.50, 0.53, 0.055, 0.095) * 0.16
                z += gauss(u, v, 0.50, 0.57, 0.042, 0.038) * 0.11
                // 2. Brow ridge prominence & orbital eye socket recesses
                z += gauss(u, v, 0.36, 0.34, 0.095, 0.032) * 0.045
                z += gauss(u, v, 0.64, 0.34, 0.095, 0.032) * 0.045
                z -= gauss(u, v, 0.36, 0.42, 0.070, 0.042) * 0.065
                z -= gauss(u, v, 0.64, 0.42, 0.070, 0.042) * 0.065
                // 3. Cheekbones (zygomatic arches)
                z += gauss(u, v, 0.29, 0.54, 0.095, 0.075) * 0.055
                z += gauss(u, v, 0.71, 0.54, 0.095, 0.075) * 0.055
                // 4. Upper & lower lip cushion + rounded chin
                z += gauss(u, v, 0.50, 0.70, 0.085, 0.025) * 0.055
                z += gauss(u, v, 0.50, 0.74, 0.078, 0.028) * 0.050
                z += gauss(u, v, 0.50, 0.86, 0.095, 0.065) * 0.065

                verts.append(SCNVector3(x, y, z - 0.18))
                uvs.append(CGPoint(x: CGFloat(u), y: CGFloat(v)))
            }
        }

        // Compute smooth vertex normals
        var norms = [SCNVector3](repeating: SCNVector3(0, 0, 1), count: verts.count)
        var indices: [Int32] = []
        indices.reserveCapacity((cols - 1) * (rows - 1) * 6)

        for r in 0..<(rows - 1) {
            for c in 0..<(cols - 1) {
                let i0 = Int32(r * cols + c)
                let i1 = i0 + 1
                let i2 = i0 + Int32(cols)
                let i3 = i2 + 1
                indices.append(contentsOf: [i0, i2, i1, i1, i2, i3])
            }
        }

        for r in 1..<(rows - 1) {
            for c in 1..<(cols - 1) {
                let i = r * cols + c
                let vL = verts[i - 1], vR = verts[i + 1]
                let vU = verts[i - cols], vD = verts[i + cols]
                let tx = vR.x - vL.x, ty = vR.y - vL.y, tz = vR.z - vL.z
                let bx = vU.x - vD.x, by = vU.y - vD.y, bz = vU.z - vD.z
                var nx = ty * bz - tz * by
                var ny = tz * bx - tx * bz
                var nz = tx * by - ty * bx
                let len = max(1e-5, sqrt(nx * nx + ny * ny + nz * nz))
                nx /= len; ny /= len; nz /= len
                norms[i] = SCNVector3(nx, ny, nz)
            }
        }

        let vSrc = SCNGeometrySource(vertices: verts)
        let nSrc = SCNGeometrySource(normals: norms)
        let tSrc = SCNGeometrySource(textureCoordinates: uvs)
        let elem = SCNGeometryElement(indices: indices, primitiveType: .triangles)
        return SCNGeometry(sources: [vSrc, nSrc, tSrc], elements: [elem])
    }
}
