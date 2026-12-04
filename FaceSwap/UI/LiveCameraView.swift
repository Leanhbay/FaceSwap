import SwiftUI

/// Liquid Glass Real-Time Camera Face Swap Studio (Tab `Cam`).
struct LiveCameraTabView: View {
    @ObservedObject var vm: SwapViewModel
    @StateObject private var cam = LiveCameraSwapEngine()

    private var activePoses: [PoseReferenceFace] {
        var list: [PoseReferenceFace] = []
        for slot in SourceAngleSlot.allCases {
            if let st = vm.slots[slot], st.isValid, let emb = st.embedding {
                list.append(PoseReferenceFace(yawDeg: st.detectedYaw, pitchDeg: st.detectedPitch, embedding: emb, geometry: st.geometry))
            }
        }
        return list
    }

    var body: some View {
        VStack(spacing: 10) {
            ZStack {
                if let frame = cam.previewImage {
                    Image(uiImage: frame)
                        .resizable()
                        .scaledToFill()
                        .frame(maxWidth: .infinity)
                        .frame(height: 410)
                        .clipped()
                } else {
                    VStack(spacing: 10) {
                        FSIcon(kind: .camera, size: 32, lineWidth: 1.7).foregroundStyle(.cyan)
                        Text("Camera trực tiếp")
                            .font(.subheadline.bold()).foregroundStyle(.white)
                        Text(activePoses.isEmpty ? "Chọn ảnh mặt nguồn ở mục Tạo trước khi bật Live" : "Bấm Bật Live để hoán đổi mặt thời gian thực")
                            .font(.caption).foregroundStyle(.white.opacity(0.6)).multilineTextAlignment(.center)
                    }
                    .frame(maxWidth: .infinity)
                    .frame(height: 410)
                    .background(Color.white.opacity(0.03))
                }

                // Top floating Liquid Glass HUD
                VStack {
                    HStack(spacing: 8) {
                        HStack(spacing: 5) {
                            Circle()
                                .fill(cam.isRunning ? Color.green : Color.white.opacity(0.35))
                                .frame(width: 7, height: 7)
                            Text(cam.isRunning ? "\(cam.fps) FPS" : "OFF")
                                .font(.system(size: 11, weight: .bold).monospacedDigit())
                                .foregroundStyle(.white)
                        }
                        .padding(.horizontal, 10).padding(.vertical, 6)
                        .liquidGlassPill(isActive: cam.isRunning, accent: .green)

                        if cam.isRecording {
                            HStack(spacing: 5) {
                                Circle().fill(Color.red).frame(width: 7, height: 7)
                                Text(String(format: "REC %02d:%02d", cam.recordSeconds / 60, cam.recordSeconds % 60))
                                    .font(.system(size: 11, weight: .bold).monospacedDigit())
                                    .foregroundStyle(.white)
                            }
                            .padding(.horizontal, 10).padding(.vertical, 6)
                            .liquidGlassPill(isActive: true, accent: .red)
                        }

                        Spacer()

                        Button { cam.swapEnabled.toggle() } label: {
                            Text(cam.swapEnabled ? "Đang đổi" : "Cam gốc")
                                .font(.system(size: 11, weight: .semibold))
                                .padding(.horizontal, 10).padding(.vertical, 6)
                                .foregroundStyle(cam.swapEnabled ? .white : .white.opacity(0.7))
                                .liquidGlassPill(isActive: cam.swapEnabled, accent: .cyan)
                        }
                        .buttonStyle(.plain)

                        Button { cam.flipCamera() } label: {
                            FSIcon(kind: .reset, size: 13, lineWidth: 1.8)
                                .foregroundStyle(.white)
                                .frame(width: 32, height: 32)
                                .liquidGlassPill(isActive: false)
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(10)

                    Spacer()

                    // Bottom Live Controls
                    HStack(spacing: 8) {
                        Button {
                            if cam.isRunning {
                                cam.stop()
                            } else {
                                cam.start(poses: activePoses, options: vm.options)
                            }
                        } label: {
                            HStack(spacing: 6) {
                                FSIcon(kind: cam.isRunning ? .stop : .play, size: 13, lineWidth: 1.8)
                                Text(cam.isRunning ? "Dừng" : "Bật Live")
                                    .font(.caption.bold())
                            }
                            .frame(maxWidth: .infinity).padding(.vertical, 10)
                            .foregroundStyle(.white)
                            .liquidGlassPill(isActive: true, accent: cam.isRunning ? .red : .cyan)
                        }
                        .buttonStyle(.plain)
                        .disabled(!cam.isRunning && activePoses.isEmpty)

                        if cam.isRunning {
                            Button { cam.toggleRecording() } label: {
                                HStack(spacing: 6) {
                                    Circle()
                                        .fill(cam.isRecording ? Color.white : Color.red)
                                        .frame(width: 9, height: 9)
                                    Text(cam.isRecording ? "Dừng quay" : "Quay").font(.caption.bold())
                                }
                                .padding(.horizontal, 14).padding(.vertical, 10)
                                .foregroundStyle(cam.isRecording ? .white : .red)
                                .liquidGlassPill(isActive: true, accent: .red)
                            }
                            .buttonStyle(.plain)

                            Button { cam.saveSnapshotToPhotos() } label: {
                                HStack(spacing: 6) {
                                    FSIcon(kind: .save, size: 13, lineWidth: 1.8)
                                    Text("Chụp").font(.caption.bold())
                                }
                                .padding(.horizontal, 14).padding(.vertical, 10)
                                .foregroundStyle(.green)
                                .liquidGlassPill(isActive: true, accent: .green)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(10)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
            .liquidGlassCard(cornerRadius: 22)

            // Instant Saved Face Switcher while Live Camera is running!
            if !vm.savedFaces.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(vm.savedFaces) { profile in
                            Button {
                                vm.applySavedFace(profile)
                                cam.updateSource(poses: activePoses, options: vm.options)
                            } label: {
                                HStack(spacing: 6) {
                                    if let img = LocalVaultStore.shared.faceThumb(fileName: profile.primaryThumbFileName) {
                                        Image(uiImage: img).resizable().scaledToFill()
                                            .frame(width: 28, height: 28).clipShape(Circle())
                                    }
                                    Text(profile.name).font(.system(size: 11, weight: .semibold)).foregroundStyle(.white)
                                }
                                .padding(.horizontal, 9).padding(.vertical, 6)
                                .liquidGlassPill(isActive: false)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }

            Text(cam.statusMessage)
                .font(.system(size: 11)).foregroundStyle(.white.opacity(0.65))
        }
        .onDisappear { cam.stop() }
        .onChange(of: vm.validAngleCount) { _ in
            if cam.isRunning { cam.updateSource(poses: activePoses, options: vm.options) }
        }
    }
}
