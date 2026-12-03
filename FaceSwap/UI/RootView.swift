import SwiftUI
import UIKit
import AVKit

struct RootView: View {
    @StateObject private var vm = SwapViewModel()
    @State private var showVideoPicker = false
    @State private var showImagePicker = false
    @State private var showCustomFacePicker = false
    @State private var showShare = false
    @State private var splitRatio: CGFloat = 0.5
    @State private var showOriginalPreview = false

    var body: some View {
        ZStack {
            LinearGradient(colors: [Color(red: 0.05, green: 0.06, blue: 0.10),
                                    Color(red: 0.09, green: 0.08, blue: 0.15)],
                           startPoint: .top, endPoint: .bottom)
                .ignoresSafeArea()

            ScrollView {
                VStack(spacing: 16) {
                    header
                    if !vm.modelsReady { modelWarning }
                    stepMultiAngleSource
                    stepVideoAndTrimmer
                    if !vm.candidates.isEmpty { stepFaces }
                    stepQuickTuning
                    actionButton
                    if vm.phase == .processing { progressCard }
                    if let out = vm.outputURL { resultCard(out) }
                    if !vm.hint.isEmpty { hintRow }
                    footer
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 40)
            }
        }
        .preferredColorScheme(.dark)
        .sheet(isPresented: $showVideoPicker) {
            VideoPicker { url in vm.loadVideo(url) }.ignoresSafeArea()
        }
        .sheet(isPresented: $showImagePicker) {
            ImagePicker { img in vm.loadSource(img, for: vm.activePickerSlot) }.ignoresSafeArea()
        }
        .sheet(isPresented: $showCustomFacePicker) {
            ImagePicker { img in
                if let tid = vm.activeTargetFaceID {
                    vm.loadCustomSource(img, for: tid)
                }
            }.ignoresSafeArea()
        }
        .sheet(isPresented: $showShare) {
            if let url = vm.outputURL { ShareSheet(items: [url]) }
        }
    }

    private var header: some View {
        VStack(spacing: 6) {
            Text("FaceSwap Pro")
                .font(.system(size: 28, weight: .heavy, design: .rounded))
                .foregroundStyle(LinearGradient(colors: [.white, Color(red: 0.55, green: 0.78, blue: 1.0)],
                                                startPoint: .topLeading, endPoint: .bottomTrailing))
            Text("Core ML + Metal GPU + C++ One-Euro · 100% Offline")
                .font(.caption)
                .foregroundStyle(.white.opacity(0.55))
        }
        .padding(.top, 10)
    }

    private var modelWarning: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Chưa có model Core ML trong app")
                .font(.subheadline.bold())
                .foregroundStyle(.orange)
            Text("Thiếu: \(vm.missingModels.joined(separator: ", "))")
                .font(.caption)
                .foregroundStyle(.white.opacity(0.75))
            Text("Đẩy code lên GitHub và chạy workflow Build FaceSwap Pro Unsigned IPA để tự tải & chuyển model.")
                .font(.caption2)
                .foregroundStyle(.white.opacity(0.55))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .background(Color.orange.opacity(0.12))
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
    }

    // MARK: - Section 1: 5-Angle Source Face Picker + 3D Accuracy Meter

    private var stepMultiAngleSource: some View {
        card(index: "1", title: "Ảnh mặt nguồn đa góc (5 ô)", subtitle: "Càng nhiều góc, đổi mặt khi quay đầu càng giống thật") {
            VStack(spacing: 12) {
                HStack {
                    Text("Độ chính xác 3D:")
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.65))
                    ProgressView(value: Double(vm.accuracyPercent), total: 100)
                        .tint(vm.accuracyPercent >= 88 ? .green : .cyan)
                    Text("\(vm.accuracyPercent)%")
                        .font(.caption.bold().monospacedDigit())
                        .foregroundStyle(vm.accuracyPercent >= 88 ? .green : .cyan)
                }

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 10) {
                        ForEach(SourceAngleSlot.allCases) { slot in
                            let st = vm.slots[slot]
                            Button {
                                vm.activePickerSlot = slot
                                showImagePicker = true
                            } label: {
                                VStack(spacing: 5) {
                                    ZStack(alignment: .topTrailing) {
                                        if let img = st?.thumb {
                                            Image(uiImage: img)
                                                .resizable()
                                                .scaledToFill()
                                                .frame(width: 78, height: 78)
                                                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                                        } else {
                                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                                .fill(Color.white.opacity(0.07))
                                                .frame(width: 78, height: 78)
                                                .overlay(
                                                    VStack(spacing: 3) {
                                                        Image(systemName: slot.isRequired ? "person.crop.circle.badge.plus" : "plus.circle")
                                                            .font(.system(size: 22))
                                                            .foregroundStyle(slot.isRequired ? .cyan : .white.opacity(0.5))
                                                        Text(slot.guideLabel)
                                                            .font(.system(size: 9))
                                                            .foregroundStyle(.white.opacity(0.5))
                                                    }
                                                )
                                        }
                                        if st?.isValid == true {
                                            Image(systemName: "checkmark.circle.fill")
                                                .font(.system(size: 16))
                                                .foregroundStyle(.green)
                                                .background(Circle().fill(.black.opacity(0.6)))
                                                .padding(4)
                                        }
                                    }
                                    Text(slot.rawValue)
                                        .font(.caption2.bold())
                                        .foregroundStyle(.white.opacity(0.9))
                                    if let note = st?.statusText, !note.isEmpty {
                                        Text(note)
                                            .font(.system(size: 9))
                                            .foregroundStyle(st?.isValid == true ? .green : .orange)
                                            .lineLimit(1)
                                    }
                                }
                                .frame(width: 82)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }
        }
    }

    // MARK: - Section 2: Target Video + Trimmer

    private var stepVideoAndTrimmer: some View {
        card(index: "2", title: "Video đích & Cắt đoạn", subtitle: vm.videoMetaSummary.isEmpty ? "Hỗ trợ tối đa 5 phút (300s), giữ nguyên âm thanh gốc" : vm.videoMetaSummary) {
            VStack(spacing: 10) {
                Button {
                    showVideoPicker = true
                } label: {
                    Label(vm.videoURL == nil ? "Chọn video từ thư viện" : "Đổi video khác (\(vm.videoName))",
                          systemImage: "film.stack")
                        .font(.subheadline.bold())
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 11)
                        .background(Color.white.opacity(0.08))
                        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                }
                .foregroundStyle(.white)

                if vm.phase == .scanning {
                    HStack(spacing: 8) {
                        ProgressView().tint(.white)
                        Text("Đang quét khuôn mặt trong video…").font(.caption).foregroundStyle(.white.opacity(0.7))
                    }
                }

                if vm.videoDuration > 1.0 {
                    VStack(spacing: 6) {
                        HStack {
                            Text("Đoạn xuất:")
                                .font(.caption)
                                .foregroundStyle(.white.opacity(0.65))
                            Spacer()
                            Text(String(format: "%.1fs → %.1fs (%.1fs)",
                                        vm.options.trimStartSeconds,
                                        vm.options.trimEndSeconds,
                                        max(0, vm.options.trimEndSeconds - vm.options.trimStartSeconds)))
                                .font(.caption.monospacedDigit().bold())
                                .foregroundStyle(.cyan)
                        }
                        HStack(spacing: 10) {
                            Text("Đầu").font(.caption2).foregroundStyle(.white.opacity(0.5))
                            Slider(value: $vm.options.trimStartSeconds, in: 0...max(0.5, vm.options.trimEndSeconds - 0.5))
                        }
                        HStack(spacing: 10) {
                            Text("Cuối").font(.caption2).foregroundStyle(.white.opacity(0.5))
                            Slider(value: $vm.options.trimEndSeconds, in: min(vm.videoDuration, vm.options.trimStartSeconds + 0.5)...min(vm.videoDuration, vm.options.trimStartSeconds + 300.0))
                        }
                    }
                    .padding(10)
                    .background(Color.white.opacity(0.04))
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                }
            }
        }
    }

    // MARK: - Section 3: Multi-Face Target Picker

    private var stepFaces: some View {
        card(index: "3",
             title: "Khuôn mặt trong video (\(vm.candidates.count) người)",
             subtitle: "Bấm chọn từng người · có thể gắn ảnh mặt khác nhau cho mỗi người") {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 12) {
                    ForEach(Array(vm.candidates.enumerated()), id: \.element.id) { idx, face in
                        let on = vm.selectedIDs.contains(face.id)
                        let custom = vm.customSources[face.id]
                        VStack(spacing: 6) {
                            Button {
                                vm.toggle(face.id)
                            } label: {
                                ZStack(alignment: .topTrailing) {
                                    Image(uiImage: face.image)
                                        .resizable()
                                        .scaledToFill()
                                        .frame(width: 86, height: 86)
                                        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                                .stroke(on ? Color.cyan : .white.opacity(0.12), lineWidth: on ? 3 : 1)
                                        )
                                    if on {
                                        Image(systemName: "checkmark.circle.fill")
                                            .font(.system(size: 18))
                                            .foregroundStyle(.cyan)
                                            .background(Circle().fill(.black.opacity(0.6)))
                                            .padding(4)
                                    }
                                    if let cImg = custom?.thumb {
                                        Image(uiImage: cImg)
                                            .resizable()
                                            .scaledToFill()
                                            .frame(width: 30, height: 30)
                                            .clipShape(Circle())
                                            .overlay(Circle().stroke(Color.green, lineWidth: 1.5))
                                            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomLeading)
                                            .padding(4)
                                    }
                                }
                                .frame(width: 86, height: 86)
                            }
                            .buttonStyle(.plain)

                            Text("Người #\(idx + 1)")
                                .font(.caption2.bold())
                                .foregroundStyle(.white.opacity(0.9))

                            HStack(spacing: 4) {
                                Button {
                                    vm.activeTargetFaceID = face.id
                                    showCustomFacePicker = true
                                } label: {
                                    Label(custom?.isValid == true ? "Đổi ảnh" : "+ Ảnh riêng",
                                          systemImage: "person.crop.circle.badge.plus")
                                        .font(.system(size: 10, weight: .semibold))
                                        .padding(.horizontal, 7)
                                        .padding(.vertical, 4)
                                        .background(custom?.isValid == true ? Color.green.opacity(0.25) : Color.cyan.opacity(0.20))
                                        .foregroundStyle(custom?.isValid == true ? .green : .cyan)
                                        .clipShape(Capsule())
                                }
                                .buttonStyle(.plain)

                                if custom?.isValid == true {
                                    Button {
                                        vm.clearCustomSource(for: face.id)
                                    } label: {
                                        Image(systemName: "xmark.circle.fill")
                                            .font(.system(size: 14))
                                            .foregroundStyle(.white.opacity(0.6))
                                    }
                                    .buttonStyle(.plain)
                                }
                            }
                        }
                        .padding(6)
                        .background(Color.white.opacity(on ? 0.06 : 0.02))
                        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                    }
                }
            }
        }
    }

    // MARK: - Section 4: Quick Tuning Sliders

    private var stepQuickTuning: some View {
        card(index: "4", title: "Tinh chỉnh siêu nét (Metal GPU)", subtitle: vm.hasEnhancer ? "GFPGAN 512x512 • Ghép từng bộ phận GPU" : "Ghép từng bộ phận • Rãnh cười L* • Chống vật cản") {
            VStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 3) {
                    HStack {
                        Text("Độ giống khuôn mặt (Identity)").font(.caption)
                        Spacer()
                        Text("\(Int(vm.options.blendStrength * 100))%").font(.caption.monospacedDigit())
                    }
                    Slider(value: $vm.options.blendStrength, in: 0.65...1.0)
                }
                VStack(alignment: .leading, spacing: 3) {
                    HStack {
                        Text(vm.hasEnhancer ? "Độ nét Enhancer (GFPGAN)" : "Độ sắc nét (CAS Sharpen)").font(.caption)
                        Spacer()
                        Text("\(Int((vm.hasEnhancer ? vm.options.enhancerBlend : vm.options.sharpenStrength) * 100))%").font(.caption.monospacedDigit())
                    }
                    if vm.hasEnhancer {
                        Slider(value: $vm.options.enhancerBlend, in: 0.0...1.0)
                    } else {
                        Slider(value: $vm.options.sharpenStrength, in: 0.0...1.0)
                    }
                }
                Toggle("Cân màu da CIE LAB theo ánh sáng video", isOn: $vm.options.colorMatch)
                    .font(.caption)
                Toggle("Tự quét vật cản (kính, khẩu trang, khăn, tay)", isOn: $vm.options.occlusionShield)
                    .font(.caption)
                Toggle("Giữ rãnh cười, nếp trán & vi biểu cảm (L* Relief)", isOn: $vm.options.expressionRelief)
                    .font(.caption)
                Toggle("3D VFX (Ánh mắt, SSS da, Motion Blur quay đầu)", isOn: $vm.options.vfxRealism)
                    .font(.caption)
                Toggle("Bảo vệ tóc mái & tóc che hai bên mặt", isOn: $vm.options.hairProtection)
                    .font(.caption)
                Picker("Chất lượng xuất", selection: $vm.options.maxDimension) {
                    Text("720p").tag(CGFloat(1280))
                    Text("1080p").tag(CGFloat(1920))
                    Text("Gốc (4K)").tag(CGFloat(0))
                }
                .pickerStyle(.segmented)
            }
        }
    }

    private var actionButton: some View {
        Button {
            if vm.phase == .processing { vm.cancel() } else { vm.start() }
        } label: {
            HStack(spacing: 10) {
                Image(systemName: vm.phase == .processing ? "stop.fill" : "wand.and.stars")
                Text(vm.phase == .processing ? "Huỷ an toàn" : "Bắt đầu hoán đổi mặt")
                    .font(.headline)
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 15)
            .background(
                LinearGradient(colors: vm.canStart || vm.phase == .processing
                               ? [Color(red: 0.25, green: 0.48, blue: 1.0), Color(red: 0.56, green: 0.32, blue: 0.96)]
                               : [Color.white.opacity(0.08), Color.white.opacity(0.08)],
                               startPoint: .leading, endPoint: .trailing)
            )
            .clipShape(RoundedRectangle(cornerRadius: 15, style: .continuous))
            .foregroundStyle(vm.canStart || vm.phase == .processing ? .white : .white.opacity(0.35))
        }
        .disabled(!vm.canStart && vm.phase != .processing)
    }

    private var progressCard: some View {
        card(index: nil, title: "Đang xử lý trên máy", subtitle: vm.thermalWarning ? "Máy hơi nóng — đang tự điều tiết tốc độ" : "Màn hình được giữ sáng tự động") {
            ProgressView(value: vm.progress)
                .tint(.cyan)
            HStack {
                Text(vm.progressDetail.isEmpty ? "Đang nạp Core ML…" : vm.progressDetail)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.white.opacity(0.7))
                Spacer()
                Text("\(Int(vm.progress * 100))%")
                    .font(.caption.bold().monospacedDigit())
                    .foregroundStyle(.white)
            }
        }
    }

    private func resultCard(_ url: URL) -> some View {
        card(index: nil, title: "Kết quả đã xác thực", subtitle: "Chuyển qua lại Trước / Sau để kiểm tra độ nét") {
            VStack(spacing: 10) {
                Picker("Xem", selection: $showOriginalPreview) {
                    Text("Sau khi đổi mặt").tag(false)
                    Text("Video gốc").tag(true)
                }
                .pickerStyle(.segmented)

                VideoPreview(url: (showOriginalPreview ? (vm.videoURL ?? url) : url))
                    .id(showOriginalPreview ? "orig" : "out")
                    .frame(height: 240)
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))

                HStack(spacing: 10) {
                    Button {
                        vm.saveToPhotos()
                    } label: {
                        Label("Lưu vào Ảnh", systemImage: "square.and.arrow.down")
                            .font(.subheadline.bold())
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 12)
                            .background(Color.green.opacity(0.22))
                            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                    }
                    .foregroundStyle(.green)

                    Button {
                        showShare = true
                    } label: {
                        Label("Chia sẻ / Tệp", systemImage: "square.and.arrow.up")
                            .font(.subheadline.bold())
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 12)
                            .background(Color.white.opacity(0.10))
                            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                    }
                    .foregroundStyle(.white)
                }
            }
        }
    }

    private var hintRow: some View {
        HStack(spacing: 8) {
            Image(systemName: vm.phase == .done ? "checkmark.seal.fill" : (vm.phase == .idle ? "info.circle" : "sparkles"))
                .foregroundStyle(vm.phase == .done ? .green : .cyan)
            Text(vm.hint)
                .font(.caption)
                .foregroundStyle(.white.opacity(0.75))
            Spacer()
        }
        .padding(.horizontal, 4)
    }

    private var footer: some View {
        VStack(spacing: 6) {
            Text("Xử lý 100% offline · Không gửi ảnh/video lên máy chủ")
                .font(.caption2)
                .foregroundStyle(.white.opacity(0.35))
            Button("Làm lại từ đầu") { vm.reset() }
                .font(.caption2)
                .foregroundStyle(.white.opacity(0.55))
        }
        .padding(.top, 8)
    }

    @ViewBuilder
    private func card<Content: View>(index: String?, title: String, subtitle: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 11) {
            HStack(spacing: 10) {
                if let index = index {
                    Text(index)
                        .font(.caption.bold())
                        .frame(width: 22, height: 22)
                        .background(Color.white.opacity(0.12))
                        .clipShape(Circle())
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).font(.subheadline.bold()).foregroundStyle(.white)
                    Text(subtitle).font(.caption).foregroundStyle(.white.opacity(0.48))
                }
                Spacer()
            }
            content()
        }
        .padding(15)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white.opacity(0.05))
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .stroke(Color.white.opacity(0.06), lineWidth: 1)
        )
    }
}

struct VideoPreview: UIViewControllerRepresentable {
    let url: URL
    func makeUIViewController(context: Context) -> AVPlayerViewController {
        let vc = AVPlayerViewController()
        let player = AVPlayer(url: url)
        vc.player = player
        vc.showsPlaybackControls = true
        vc.videoGravity = .resizeAspect
        player.play()
        return vc
    }
    func updateUIViewController(_ uiViewController: AVPlayerViewController, context: Context) {}
}

struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}
