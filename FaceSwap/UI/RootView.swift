import SwiftUI
import UIKit
import AVKit

private enum StudioTab: Int, CaseIterable, Identifiable {
    case setup = 0
    case faces = 1
    case tuning = 2
    case result = 3

    var id: Int { rawValue }
    var title: String {
        switch self {
        case .setup:  return "Nguồn"
        case .faces:  return "Mặt"
        case .tuning: return "AI GPU"
        case .result: return "Kết quả"
        }
    }
    var icon: String {
        switch self {
        case .setup:  return "film.stack"
        case .faces:  return "person.2.crop.square.stack"
        case .tuning: return "slider.horizontal.3"
        case .result: return "sparkles.tv"
        }
    }
}

struct RootView: View {
    @StateObject private var vm = SwapViewModel()
    @State private var activeTab: StudioTab = .setup
    @State private var showVideoPicker = false
    @State private var showImagePicker = false
    @State private var showCustomFacePicker = false
    @State private var showShare = false
    @State private var showOriginalPreview = false

    private var visibleTabs: [StudioTab] {
        vm.outputURL != nil ? [.setup, .faces, .tuning, .result] : [.setup, .faces, .tuning]
    }

    var body: some View {
        ZStack {
            LinearGradient(colors: [Color(red: 0.05, green: 0.06, blue: 0.10),
                                    Color(red: 0.08, green: 0.08, blue: 0.14)],
                           startPoint: .top, endPoint: .bottom)
                .ignoresSafeArea()

            VStack(spacing: 10) {
                compactHeader
                if !vm.modelsReady { modelWarning }
                tabBar

                ScrollView(showsIndicators: false) {
                    VStack(spacing: 12) {
                        switch activeTab {
                        case .setup:
                            sourceSection
                            videoSection
                        case .faces:
                            facesSection
                        case .tuning:
                            tuningSection
                        case .result:
                            if let out = vm.outputURL {
                                resultSection(out)
                            } else {
                                emptyCard(icon: "sparkles.tv", title: "Chưa có video kết quả", subtitle: "Chọn ảnh nguồn & video rồi bấm Hoán đổi mặt.")
                            }
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.top, 2)
                    .padding(.bottom, 16)
                }
            }
        }
        .safeAreaInset(edge: .bottom) {
            stickyBottomBar
        }
        .preferredColorScheme(.dark)
        .onChange(of: vm.outputURL) { newURL in
            if newURL != nil {
                withAnimation(.easeInOut(duration: 0.2)) { activeTab = .result }
            }
        }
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

    // MARK: - Top Compact Header & Tab Bar

    private var compactHeader: some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text("FaceSwap Pro")
                    .font(.system(size: 21, weight: .heavy, design: .rounded))
                    .foregroundStyle(LinearGradient(colors: [.white, Color(red: 0.55, green: 0.80, blue: 1.0)],
                                                    startPoint: .leading, endPoint: .trailing))
                Text("3D VFX · Metal GPU · 100% Offline")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(.white.opacity(0.5))
            }
            Spacer()
            Button {
                vm.reset()
                activeTab = .setup
            } label: {
                Image(systemName: "arrow.counterclockwise")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.75))
                    .frame(width: 32, height: 32)
                    .background(Color.white.opacity(0.08))
                    .clipShape(Circle())
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 16)
        .padding(.top, 6)
    }

    private var tabBar: some View {
        HStack(spacing: 6) {
            ForEach(visibleTabs) { tab in
                let isSelected = activeTab == tab
                Button {
                    withAnimation(.easeInOut(duration: 0.16)) { activeTab = tab }
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: tab.icon)
                            .font(.system(size: 11, weight: .semibold))
                        Text(tab == .faces && !vm.candidates.isEmpty ? "Mặt (\(vm.candidates.count))" : tab.title)
                            .font(.system(size: 12, weight: .semibold))
                            .lineLimit(1)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 8)
                    .background(isSelected ? Color.cyan.opacity(0.22) : Color.white.opacity(0.05))
                    .foregroundStyle(isSelected ? .cyan : .white.opacity(0.68))
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .stroke(isSelected ? Color.cyan.opacity(0.55) : Color.white.opacity(0.06), lineWidth: 1)
                    )
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 14)
    }

    private var modelWarning: some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            Text("Thiếu model: \(vm.missingModels.joined(separator: ", "))")
                .font(.caption2).foregroundStyle(.orange)
            Spacer()
        }
        .padding(10)
        .background(Color.orange.opacity(0.12))
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        .padding(.horizontal, 14)
    }

    // MARK: - Tab 1: Compact 5-Angle Source + Video Trimmer

    private var sourceSection: some View {
        compactCard(title: "Ảnh mặt nguồn (5 góc)", trailing: "3D: \(vm.accuracyPercent)%", trailingColor: vm.accuracyPercent >= 88 ? .green : .cyan) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(SourceAngleSlot.allCases) { slot in
                        let st = vm.slots[slot]
                        Button {
                            vm.activePickerSlot = slot
                            showImagePicker = true
                        } label: {
                            VStack(spacing: 4) {
                                ZStack(alignment: .topTrailing) {
                                    if let img = st?.thumb {
                                        Image(uiImage: img)
                                            .resizable().scaledToFill()
                                            .frame(width: 62, height: 62)
                                            .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                                    } else {
                                        RoundedRectangle(cornerRadius: 11, style: .continuous)
                                            .fill(Color.white.opacity(0.07))
                                            .frame(width: 62, height: 62)
                                            .overlay(
                                                VStack(spacing: 2) {
                                                    Image(systemName: slot.isRequired ? "person.crop.circle.badge.plus" : "plus")
                                                        .font(.system(size: 16))
                                                        .foregroundStyle(slot.isRequired ? .cyan : .white.opacity(0.45))
                                                    Text(slot.guideLabel)
                                                        .font(.system(size: 8))
                                                        .foregroundStyle(.white.opacity(0.45))
                                                }
                                            )
                                    }
                                    if st?.isValid == true {
                                        Image(systemName: "checkmark.circle.fill")
                                            .font(.system(size: 13))
                                            .foregroundStyle(.green)
                                            .background(Circle().fill(.black.opacity(0.65)))
                                            .padding(3)
                                    }
                                }
                                Text(slot.rawValue)
                                    .font(.system(size: 10, weight: .semibold))
                                    .foregroundStyle(.white.opacity(0.85))
                                    .lineLimit(1)
                            }
                            .frame(width: 66)
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
    }

    private var videoSection: some View {
        compactCard(title: "Video đích (tối đa 5p)", trailing: vm.videoMetaSummary.isEmpty ? "Giữ âm thanh" : vm.videoMetaSummary, trailingColor: .white.opacity(0.55)) {
            VStack(spacing: 8) {
                HStack(spacing: 8) {
                    Button {
                        showVideoPicker = true
                    } label: {
                        Label(vm.videoURL == nil ? "Chọn video" : "Đổi video", systemImage: "film")
                            .font(.caption.bold())
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 9)
                            .background(Color.cyan.opacity(0.18))
                            .foregroundStyle(.cyan)
                            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    }
                    .buttonStyle(.plain)

                    if !vm.candidates.isEmpty {
                        Button {
                            withAnimation { activeTab = .faces }
                        } label: {
                            Label("Chọn \(vm.selectedIDs.count)/\(vm.candidates.count) mặt", systemImage: "person.2.fill")
                                .font(.caption.bold())
                                .padding(.horizontal, 12)
                                .padding(.vertical, 9)
                                .background(Color.green.opacity(0.18))
                                .foregroundStyle(.green)
                                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                        }
                        .buttonStyle(.plain)
                    }
                }

                if vm.phase == .scanning {
                    HStack(spacing: 6) {
                        ProgressView().scaleEffect(0.8).tint(.cyan)
                        Text("Đang quét đa lượt khuôn mặt trong video…")
                            .font(.caption2).foregroundStyle(.white.opacity(0.7))
                        Spacer()
                    }
                }

                if vm.videoDuration > 1.0 {
                    VStack(spacing: 4) {
                        HStack {
                            Text("Cắt đoạn:")
                                .font(.caption2).foregroundStyle(.white.opacity(0.6))
                            Spacer()
                            Text("\(formatTime(vm.options.trimStartSeconds)) → \(formatTime(vm.options.trimEndSeconds)) (\(formatTime(max(0, vm.options.trimEndSeconds - vm.options.trimStartSeconds))))")
                                .font(.caption2.monospacedDigit().bold())
                                .foregroundStyle(.cyan)
                        }
                        HStack(spacing: 8) {
                            Text("Đầu").font(.system(size: 10)).foregroundStyle(.white.opacity(0.5)).frame(width: 26, alignment: .leading)
                            Slider(value: $vm.options.trimStartSeconds, in: 0...max(0.5, vm.options.trimEndSeconds - 0.5))
                        }
                        HStack(spacing: 8) {
                            Text("Cuối").font(.system(size: 10)).foregroundStyle(.white.opacity(0.5)).frame(width: 26, alignment: .leading)
                            Slider(value: $vm.options.trimEndSeconds, in: min(vm.videoDuration, vm.options.trimStartSeconds + 0.5)...min(vm.videoDuration, vm.options.trimStartSeconds + 300.0))
                        }
                    }
                    .padding(9)
                    .background(Color.white.opacity(0.04))
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                }
            }
        }
    }

    // MARK: - Tab 2: Multi-Face Grid & Per-Person Custom Photo Assignment

    private var facesSection: some View {
        Group {
            if vm.candidates.isEmpty {
                emptyCard(icon: "person.crop.rectangle.stack",
                          title: "Chưa có khuôn mặt nào",
                          subtitle: "Hãy chọn video ở mục Nguồn để app tự quét và liệt kê toàn bộ người trong video.") {
                    Button {
                        showVideoPicker = true
                    } label: {
                        Label("Chọn video ngay", systemImage: "film")
                            .font(.caption.bold())
                            .padding(.horizontal, 14).padding(.vertical, 8)
                            .background(Color.cyan.opacity(0.22)).foregroundStyle(.cyan)
                            .clipShape(Capsule())
                    }
                    .buttonStyle(.plain)
                }
            } else {
                compactCard(title: "Khuôn mặt trong video (\(vm.candidates.count))",
                            trailing: "Đã chọn \(vm.selectedIDs.count)",
                            trailingColor: .cyan) {
                    let cols = [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)]
                    LazyVGrid(columns: cols, spacing: 10) {
                        ForEach(Array(vm.candidates.enumerated()), id: \.element.id) { idx, face in
                            let on = vm.selectedIDs.contains(face.id)
                            let custom = vm.customSources[face.id]
                            VStack(spacing: 6) {
                                Button {
                                    vm.toggle(face.id)
                                } label: {
                                    HStack(spacing: 8) {
                                        ZStack(alignment: .bottomTrailing) {
                                            Image(uiImage: face.image)
                                                .resizable().scaledToFill()
                                                .frame(width: 54, height: 54)
                                                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                                            if let cImg = custom?.thumb {
                                                Image(uiImage: cImg)
                                                    .resizable().scaledToFill()
                                                    .frame(width: 24, height: 24)
                                                    .clipShape(Circle())
                                                    .overlay(Circle().stroke(Color.green, lineWidth: 1.5))
                                                    .offset(x: 4, y: 4)
                                            }
                                        }
                                        VStack(alignment: .leading, spacing: 2) {
                                            Text("Người #\(idx + 1)")
                                                .font(.caption.bold()).foregroundStyle(.white)
                                            Text(custom?.isValid == true ? "Ảnh riêng ✔" : (on ? "Dùng ảnh chính" : "Bỏ qua"))
                                                .font(.system(size: 10))
                                                .foregroundStyle(custom?.isValid == true ? .green : (on ? .cyan : .white.opacity(0.45)))
                                        }
                                        Spacer()
                                        Image(systemName: on ? "checkmark.circle.fill" : "circle")
                                            .foregroundStyle(on ? .cyan : .white.opacity(0.3))
                                    }
                                }
                                .buttonStyle(.plain)

                                HStack(spacing: 6) {
                                    Button {
                                        vm.activeTargetFaceID = face.id
                                        showCustomFacePicker = true
                                    } label: {
                                        Label(custom?.isValid == true ? "Đổi ảnh" : "+ Ảnh riêng", systemImage: "photo.badge.plus")
                                            .font(.system(size: 10, weight: .semibold))
                                            .frame(maxWidth: .infinity)
                                            .padding(.vertical, 5)
                                            .background(custom?.isValid == true ? Color.green.opacity(0.20) : Color.cyan.opacity(0.16))
                                            .foregroundStyle(custom?.isValid == true ? .green : .cyan)
                                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                                    }
                                    .buttonStyle(.plain)

                                    if custom?.isValid == true {
                                        Button {
                                            vm.clearCustomSource(for: face.id)
                                        } label: {
                                            Image(systemName: "xmark")
                                                .font(.system(size: 10, weight: .bold))
                                                .foregroundStyle(.white.opacity(0.7))
                                                .frame(width: 24, height: 24)
                                                .background(Color.white.opacity(0.10))
                                                .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                                        }
                                        .buttonStyle(.plain)
                                    }
                                }
                            }
                            .padding(8)
                            .background(Color.white.opacity(on ? 0.08 : 0.03))
                            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .stroke(on ? Color.cyan.opacity(0.5) : Color.white.opacity(0.06), lineWidth: 1)
                            )
                        }
                    }
                }
            }
        }
    }

    // MARK: - Tab 3: Compact AI & Metal GPU Tuning (2-Col Toggle Chips — Zero Long Scrolling)

    private var tuningSection: some View {
        compactCard(title: "Tinh chỉnh AI & 3D VFX",
                    trailing: vm.hasEnhancer ? "GFPGAN 512" : "Metal 256",
                    trailingColor: .cyan) {
            VStack(spacing: 10) {
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Text("Độ giống").font(.caption2).foregroundStyle(.white.opacity(0.75))
                            Spacer()
                            Text("\(Int(vm.options.blendStrength * 100))%").font(.caption2.monospacedDigit().bold())
                        }
                        Slider(value: $vm.options.blendStrength, in: 0.65...1.0)
                    }
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Text(vm.hasEnhancer ? "GFPGAN" : "Độ nét").font(.caption2).foregroundStyle(.white.opacity(0.75))
                            Spacer()
                            Text("\(Int((vm.hasEnhancer ? vm.options.enhancerBlend : vm.options.sharpenStrength) * 100))%").font(.caption2.monospacedDigit().bold())
                        }
                        if vm.hasEnhancer {
                            Slider(value: $vm.options.enhancerBlend, in: 0.0...1.0)
                        } else {
                            Slider(value: $vm.options.sharpenStrength, in: 0.0...1.0)
                        }
                    }
                }

                // 2-column compact feature toggle chips
                let cols = [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)]
                LazyVGrid(columns: cols, spacing: 8) {
                    toggleChip("Cân màu CIE LAB", icon: "paintpalette", isOn: $vm.options.colorMatch)
                    toggleChip("Chống vật cản", icon: "eyeglasses", isOn: $vm.options.occlusionShield)
                    toggleChip("Rãnh cười L*", icon: "face.smiling", isOn: $vm.options.expressionRelief)
                    toggleChip("3D VFX & Mắt", icon: "sparkles", isOn: $vm.options.vfxRealism)
                    toggleChip("Bảo vệ tóc", icon: "wind", isOn: $vm.options.hairProtection)
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text("Độ phân giải xuất").font(.caption2).foregroundStyle(.white.opacity(0.6))
                    Picker("Chất lượng xuất", selection: $vm.options.maxDimension) {
                        Text("720p").tag(CGFloat(1280))
                        Text("1080p").tag(CGFloat(1920))
                        Text("Gốc 4K").tag(CGFloat(0))
                    }
                    .pickerStyle(.segmented)
                }
            }
        }
    }

    // MARK: - Tab 4: Result Before / After & Save

    private func resultSection(_ url: URL) -> some View {
        compactCard(title: "Video kết quả", trailing: "Đã xác thực ✔", trailingColor: .green) {
            VStack(spacing: 10) {
                Picker("Xem", selection: $showOriginalPreview) {
                    Text("Sau hoán đổi").tag(false)
                    Text("Video gốc").tag(true)
                }
                .pickerStyle(.segmented)

                VideoPreview(url: showOriginalPreview ? (vm.videoURL ?? url) : url)
                    .id(showOriginalPreview ? "orig" : "out")
                    .frame(height: 230)
                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

                HStack(spacing: 8) {
                    Button {
                        vm.saveToPhotos()
                    } label: {
                        Label("Lưu vào Ảnh", systemImage: "square.and.arrow.down")
                            .font(.caption.bold())
                            .frame(maxWidth: .infinity).padding(.vertical, 10)
                            .background(Color.green.opacity(0.22)).foregroundStyle(.green)
                            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    }
                    .buttonStyle(.plain)

                    Button {
                        showShare = true
                    } label: {
                        Label("Chia sẻ / Tệp", systemImage: "square.and.arrow.up")
                            .font(.caption.bold())
                            .frame(maxWidth: .infinity).padding(.vertical, 10)
                            .background(Color.white.opacity(0.10)).foregroundStyle(.white)
                            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    // MARK: - Sticky Bottom Action Dock (Always Reachable, Zero Scrolling!)

    private var stickyBottomBar: some View {
        VStack(spacing: 6) {
            if vm.phase == .processing {
                VStack(spacing: 4) {
                    ProgressView(value: vm.progress).tint(.cyan)
                    HStack {
                        Text(vm.thermalWarning ? "Máy hơi nóng — đang tự điều tiết…" : (vm.progressDetail.isEmpty ? "Đang nạp Core ML…" : vm.progressDetail))
                            .font(.system(size: 11)).monospacedDigit()
                            .foregroundStyle(vm.thermalWarning ? .orange : .white.opacity(0.72))
                        Spacer()
                        Text("\(Int(vm.progress * 100))%")
                            .font(.system(size: 11, weight: .bold)).monospacedDigit()
                            .foregroundStyle(.cyan)
                    }
                }
            } else if !vm.hint.isEmpty {
                HStack(spacing: 6) {
                    Image(systemName: vm.phase == .done ? "checkmark.seal.fill" : "info.circle")
                        .font(.system(size: 11))
                        .foregroundStyle(vm.phase == .done ? .green : .cyan)
                    Text(vm.hint)
                        .font(.system(size: 11))
                        .foregroundStyle(.white.opacity(0.75))
                        .lineLimit(1)
                    Spacer()
                }
            }

            Button {
                if vm.phase == .processing { vm.cancel() } else { vm.start() }
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: vm.phase == .processing ? "stop.fill" : "wand.and.stars")
                        .font(.system(size: 14, weight: .bold))
                    Text(vm.phase == .processing ? "Huỷ xử lý" : "Hoán đổi khuôn mặt")
                        .font(.subheadline.bold())
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 12)
                .background(
                    LinearGradient(colors: vm.canStart || vm.phase == .processing
                                   ? [Color(red: 0.22, green: 0.48, blue: 1.0), Color(red: 0.54, green: 0.30, blue: 0.96)]
                                   : [Color.white.opacity(0.08), Color.white.opacity(0.08)],
                                   startPoint: .leading, endPoint: .trailing)
                )
                .clipShape(RoundedRectangle(cornerRadius: 13, style: .continuous))
                .foregroundStyle(vm.canStart || vm.phase == .processing ? .white : .white.opacity(0.35))
            }
            .disabled(!vm.canStart && vm.phase != .processing)
        }
        .padding(.horizontal, 14)
        .padding(.top, 8)
        .padding(.bottom, 10)
        .background(.ultraThinMaterial)
        .overlay(Divider().background(Color.white.opacity(0.08)), alignment: .top)
    }

    // MARK: - Reusable Compact UI Builders

    private func toggleChip(_ title: String, icon: String, isOn: Binding<Bool>) -> some View {
        Button {
            isOn.wrappedValue.toggle()
        } label: {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.system(size: 11, weight: .semibold))
                Text(title)
                    .font(.system(size: 11, weight: .semibold))
                    .lineLimit(1)
                Spacer(minLength: 0)
                Circle()
                    .fill(isOn.wrappedValue ? Color.cyan : Color.white.opacity(0.2))
                    .frame(width: 7, height: 7)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(isOn.wrappedValue ? Color.cyan.opacity(0.16) : Color.white.opacity(0.04))
            .foregroundStyle(isOn.wrappedValue ? .white : .white.opacity(0.55))
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .stroke(isOn.wrappedValue ? Color.cyan.opacity(0.45) : Color.white.opacity(0.06), lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
    }

    @ViewBuilder
    private func compactCard<Content: View>(title: String,
                                            trailing: String,
                                            trailingColor: Color,
                                            @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                Text(title).font(.caption.bold()).foregroundStyle(.white)
                Spacer()
                Text(trailing).font(.system(size: 10, weight: .semibold)).foregroundStyle(trailingColor).lineLimit(1)
            }
            content()
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white.opacity(0.05))
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(Color.white.opacity(0.07), lineWidth: 1)
        )
    }

    @ViewBuilder
    private func emptyCard<Action: View>(icon: String,
                                         title: String,
                                         subtitle: String,
                                         @ViewBuilder action: () -> Action = { EmptyView() }) -> some View {
        VStack(spacing: 8) {
            Image(systemName: icon).font(.system(size: 28)).foregroundStyle(.cyan.opacity(0.75))
            Text(title).font(.subheadline.bold()).foregroundStyle(.white)
            Text(subtitle).font(.caption).foregroundStyle(.white.opacity(0.55)).multilineTextAlignment(.center)
            action()
        }
        .frame(maxWidth: .infinity)
        .padding(22)
        .background(Color.white.opacity(0.04))
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
    }

    private func formatTime(_ seconds: Double) -> String {
        let total = max(0, Int(seconds.rounded()))
        return String(format: "%02d:%02d", total / 60, total % 60)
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
