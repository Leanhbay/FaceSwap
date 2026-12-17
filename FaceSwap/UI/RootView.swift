import SwiftUI
import UIKit
import AVKit
import AVFoundation

private enum GlassTab: Int, CaseIterable, Identifiable {
    case create = 0
    case faces  = 1
    case tune   = 2
    case vault  = 3

    var id: Int { rawValue }
    var title: String {
        switch self {
        case .create: return "Tạo"
        case .faces:  return "Mặt"
        case .tune:   return "Chỉnh"
        case .vault:  return "Kho"
        }
    }
    var icon: FSIconKind {
        switch self {
        case .create: return .create
        case .faces:  return .faces
        case .tune:   return .tune
        case .vault:  return .vault
        }
    }
}

struct RootView: View {
    @StateObject private var vm = SwapViewModel()
    @State private var activeTab: GlassTab = .create
    @State private var showVideoPicker = false
    @State private var showImagePicker = false
    @State private var showSourceVideoPicker = false
    @State private var showMultiSourcePhotoPicker = false
    @State private var showFileImagePicker = false
    @State private var showAddAngleSourceMenu = false
    @State private var showCustomFacePicker = false
    @State private var shareURL: URL? = nil
    @State private var previewURL: URL? = nil
    @State private var showOriginalPreview = false
    @State private var showTargetPhotoPicker = false
    @State private var mappingTargetID: UUID? = nil
    @State private var showAdvancedTuning = false

    var body: some View {
        ZStack {
            LiquidGlassBackdrop()

            VStack(spacing: 10) {
                glassHeader
                if !vm.modelsReady { modelBanner }
                glassTabBar

                ScrollView(showsIndicators: false) {
                    VStack(spacing: 12) {
                        switch activeTab {
                        case .create:
                            quickReadinessStrip
                            sourceAnglesCard
                            if !vm.savedFaces.isEmpty { quickSavedFacesStrip }
                            videoCard
                        case .faces:
                            detectedFacesSection
                        case .tune:
                            tuningCard
                        case .vault:
                            vaultSection
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.top, 2)
                    .padding(.bottom, 16)
                }
            }
        }
        .safeAreaInset(edge: .bottom) {
            floatingGlassDock
        }
        .preferredColorScheme(.dark)
        .onChange(of: vm.outputURL) { newURL in
            if let url = newURL {
                previewURL = url
                showOriginalPreview = false
                withAnimation(.easeInOut(duration: 0.2)) { activeTab = .vault }
            }
        }
        .sheet(isPresented: $showVideoPicker) {
            VideoPicker { url in vm.loadVideo(url) }.ignoresSafeArea()
        }
        .sheet(isPresented: $showImagePicker) {
            ImagePicker { img in vm.loadPhotoForMapping(img, targetFaceID: nil, slot: vm.activePickerSlot) }.ignoresSafeArea()
        }
        .sheet(isPresented: $showSourceVideoPicker) {
            VideoPicker { url in vm.loadSourceFromVideo(url) }.ignoresSafeArea()
        }
        .sheet(isPresented: $showMultiSourcePhotoPicker) {
            MultiImagePicker(maxSelection: max(1, 40 - vm.sourcePhotoBank.count)) { providers in
                vm.addSourcePhotosFromLibrary(providers)
            }.ignoresSafeArea()
        }
        .sheet(isPresented: $showFileImagePicker) {
            FileImagePicker { urls in
                vm.addSourcePhotosFromFiles(urls)
            }.ignoresSafeArea()
        }
        .sheet(isPresented: $showCustomFacePicker) {
            ImagePicker { img in
                if let tid = vm.activeTargetFaceID {
                    vm.loadPhotoForMapping(img, targetFaceID: tid, slot: nil)
                }
            }.ignoresSafeArea()
        }
        .sheet(isPresented: Binding(get: { shareURL != nil }, set: { if !$0 { shareURL = nil } })) {
            if let url = shareURL { ShareSheet(items: [url]) }
        }
        .sheet(isPresented: Binding(get: { mappingTargetID != nil }, set: { if !$0 { mappingTargetID = nil } })) {
            if let tid = mappingTargetID {
                mappingSheetView(tid: tid)
            }
        }
        .sheet(isPresented: Binding(get: { !vm.pendingPhotoFaces.isEmpty }, set: { if !$0 { vm.pendingPhotoFaces = [] } })) {
            photoFacePickerSheetView
        }
        .sheet(isPresented: $showTargetPhotoPicker) {
            ImagePicker { img in vm.loadTargetPhoto(img) }.ignoresSafeArea()
        }
        .sheet(isPresented: $showAdvancedTuning) {
            advancedTuningSheetView
        }
    }

    // MARK: - Extracted Modal Sheets (Fast SwiftUI Type-Checking)

    @ViewBuilder
    private func mappingSheetView(tid: UUID) -> some View {
        if let idx = vm.candidates.firstIndex(where: { $0.id == tid }) {
            let targetFace = vm.candidates[idx]
            ZStack {
                LiquidGlassBackdrop()
                VStack(spacing: 14) {
                    HStack {
                        Text("Ghép mặt vào Người #\(idx + 1)")
                            .font(.headline.bold()).foregroundStyle(.white)
                        Spacer()
                        Button { mappingTargetID = nil } label: {
                            FSIcon(kind: .close, size: 13, lineWidth: 2.0)
                                .foregroundStyle(.white)
                                .frame(width: 32, height: 32)
                                .liquidGlassPill(isActive: false)
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(.horizontal, 16).padding(.top, 16)

                    HStack(spacing: 12) {
                        Image(uiImage: targetFace.image).resizable().scaledToFill()
                            .frame(width: 56, height: 56)
                            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                        FSIcon(kind: .swap, size: 18).foregroundStyle(.cyan)
                        if let cImg = vm.customSources[tid]?.thumb ?? vm.slots[.front]?.thumb {
                            Image(uiImage: cImg).resizable().scaledToFill()
                                .frame(width: 56, height: 56)
                                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                        } else {
                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                .fill(Color.white.opacity(0.08))
                                .frame(width: 56, height: 56)
                                .overlay(FSIcon(kind: .facePlus, size: 20).foregroundStyle(.white.opacity(0.4)))
                        }
                    }
                    .padding(12)
                    .liquidGlassCard(cornerRadius: 18)

                    HStack(spacing: 8) {
                        Button {
                            vm.activeTargetFaceID = tid
                            mappingTargetID = nil
                            showCustomFacePicker = true
                        } label: {
                            HStack(spacing: 6) {
                                FSIcon(kind: .facePlus, size: 14)
                                Text("Tải ảnh mới").font(.caption.bold())
                            }
                            .frame(maxWidth: .infinity).padding(.vertical, 10)
                            .foregroundStyle(.white)
                            .liquidGlassPill(isActive: true, accent: .cyan)
                        }
                        .buttonStyle(.plain)

                        Button {
                            vm.clearCustomSource(for: tid)
                            vm.selectedIDs.insert(tid)
                            mappingTargetID = nil
                        } label: {
                            Text("Dùng mặt chính")
                                .font(.caption.bold())
                                .frame(maxWidth: .infinity).padding(.vertical, 10)
                                .foregroundStyle(.white.opacity(0.85))
                                .liquidGlassPill(isActive: false)
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(.horizontal, 16)

                    if !vm.savedFaces.isEmpty {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Hoặc chọn nhanh từ Mặt đã lưu:")
                                .font(.caption.bold()).foregroundStyle(.white.opacity(0.75))
                            ScrollView {
                                let cols = [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)]
                                LazyVGrid(columns: cols, spacing: 10) {
                                    ForEach(vm.savedFaces) { prof in
                                        Button {
                                            vm.assignSavedFace(prof, to: tid)
                                            mappingTargetID = nil
                                        } label: {
                                            VStack(spacing: 5) {
                                                if let img = LocalVaultStore.shared.faceThumb(fileName: prof.primaryThumbFileName) {
                                                    Image(uiImage: img).resizable().scaledToFill()
                                                        .frame(width: 66, height: 66)
                                                        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                                                }
                                                Text(prof.name)
                                                    .font(.system(size: 10, weight: .semibold))
                                                    .foregroundStyle(.white).lineLimit(1)
                                            }
                                            .padding(8)
                                            .frame(maxWidth: .infinity)
                                            .liquidGlassCard(cornerRadius: 16)
                                        }
                                        .buttonStyle(.plain)
                                    }
                                }
                            }
                        }
                        .padding(.horizontal, 16)
                    }
                    Spacer(minLength: 0)
                }
            }
            .preferredColorScheme(.dark)
        }
    }

    private var photoFacePickerSheetView: some View {
        ZStack {
            LiquidGlassBackdrop()
            VStack(spacing: 14) {
                HStack {
                    Text("Chọn 1 khuôn mặt trong ảnh")
                        .font(.headline.bold()).foregroundStyle(.white)
                    Spacer()
                    Button { vm.pendingPhotoFaces = [] } label: {
                        FSIcon(kind: .close, size: 13, lineWidth: 2.0)
                            .foregroundStyle(.white)
                            .frame(width: 32, height: 32)
                            .liquidGlassPill(isActive: false)
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 16).padding(.top, 16)

                let cols = [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)]
                LazyVGrid(columns: cols, spacing: 12) {
                    ForEach(Array(vm.pendingPhotoFaces.enumerated()), id: \.element.id) { idx, pf in
                        Button {
                            vm.applyExtractedPhotoFace(pf, targetFaceID: vm.pendingAssignmentTargetID, slot: vm.pendingAssignmentSlot)
                        } label: {
                            VStack(spacing: 6) {
                                Image(uiImage: pf.thumb).resizable().scaledToFill()
                                    .frame(width: 96, height: 96)
                                    .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                                Text("Mặt #\(idx + 1)")
                                    .font(.caption.bold()).foregroundStyle(.white)
                            }
                            .padding(10)
                            .frame(maxWidth: .infinity)
                            .liquidGlassCard(cornerRadius: 20, tint: .cyan)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 16)
                Spacer(minLength: 0)
            }
        }
        .preferredColorScheme(.dark)
    }

    // MARK: - Header & Floating Glass Tab Bar

    private var glassHeader: some View {
        HStack(spacing: 10) {
            HStack(spacing: 9) {
                ZStack {
                    RoundedRectangle(cornerRadius: 11, style: .continuous)
                        .fill(LinearGradient(colors: [Color.cyan.opacity(0.60), Color.blue.opacity(0.45)], startPoint: .topLeading, endPoint: .bottomTrailing))
                        .frame(width: 34, height: 34)
                        .overlay(
                            RoundedRectangle(cornerRadius: 11, style: .continuous)
                                .stroke(Color.white.opacity(0.42), lineWidth: 0.8)
                        )
                    FSIcon(kind: .spark, size: 16, lineWidth: 1.9)
                        .foregroundStyle(.white)
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text("FaceSwap Pro")
                        .font(.system(size: 18, weight: .bold, design: .rounded))
                        .foregroundStyle(.white)
                    HStack(spacing: 5) {
                        Circle()
                            .fill(vm.phase == .processing ? Color.cyan : (vm.modelsReady ? Color.green : Color.orange))
                            .frame(width: 6, height: 6)
                        Text(vm.phase == .processing ? "Đang xử lý \(Int(vm.progress * 100))%" : (vm.modelsReady ? "Offline AI · Sẵn sàng" : "Thiếu model AI"))
                            .font(.system(size: 10, weight: .medium))
                            .foregroundStyle(.white.opacity(0.65))
                    }
                }
            }
            Spacer()
            Button {
                vm.reset()
                withAnimation(.spring(response: 0.28, dampingFraction: 0.82)) { activeTab = .create }
            } label: {
                HStack(spacing: 5) {
                    FSIcon(kind: .reset, size: 12, lineWidth: 1.8)
                    Text("Làm mới")
                        .font(.system(size: 11, weight: .semibold))
                }
                .foregroundStyle(.white.opacity(0.86))
                .padding(.horizontal, 11)
                .padding(.vertical, 7)
                .liquidGlassPill(isActive: false)
            }
            .buttonStyle(LiquidGlassPressStyle())
        }
        .padding(.horizontal, 16)
        .padding(.top, 6)
    }

    /// v14.3 Compact 3-step readiness strip: shows progress at a glance and lets you jump directly to any step.
    private var quickReadinessStrip: some View {
        let step1Done = vm.validAngleCount > 0 || !vm.customSources.values.filter({ $0.isValid }).isEmpty
        let step2Done = vm.isPhotoMode ? (vm.targetPhoto != nil) : (vm.videoURL != nil)
        let step3Done = vm.isPhotoMode ? (vm.targetPhoto != nil) : !vm.selectedIDs.isEmpty

        return HStack(spacing: 6) {
            readinessChip(step: "1", title: "Mặt nguồn", done: step1Done) {
                vm.activePickerSlot = .front
                showImagePicker = true
            }
            readinessChip(step: "2", title: vm.isPhotoMode ? "Ảnh đích" : "Video đích", done: step2Done) {
                if vm.isPhotoMode { showTargetPhotoPicker = true } else { showVideoPicker = true }
            }
            readinessChip(step: "3", title: "Chọn người", done: step3Done) {
                withAnimation(.spring(response: 0.28, dampingFraction: 0.82)) { activeTab = .faces }
            }
        }
    }

    private func readinessChip(step: String, title: String, done: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 5) {
                ZStack {
                    Circle()
                        .fill(done ? Color.cyan : Color.white.opacity(0.14))
                        .frame(width: 16, height: 16)
                    if done {
                        FSIcon(kind: .check, size: 9, lineWidth: 2.2)
                            .foregroundStyle(.black)
                    } else {
                        Text(step)
                            .font(.system(size: 9, weight: .bold))
                            .foregroundStyle(.white.opacity(0.8))
                    }
                }
                Text(title)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(done ? .white : .white.opacity(0.68))
                    .lineLimit(1)
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 8)
            .padding(.horizontal, 6)
            .liquidGlassPill(isActive: done, accent: .cyan)
        }
        .buttonStyle(LiquidGlassPressStyle())
    }

    private var glassTabBar: some View {
        HStack(spacing: 6) {
            ForEach(GlassTab.allCases) { tab in
                let selected = activeTab == tab
                Button {
                    withAnimation(.spring(response: 0.28, dampingFraction: 0.80)) { activeTab = tab }
                } label: {
                    HStack(spacing: 6) {
                        FSIcon(kind: tab.icon, size: 14, lineWidth: selected ? 2.0 : 1.65)
                        Text(tabBadgeTitle(tab))
                            .font(.system(size: 13, weight: selected ? .bold : .semibold, design: .rounded))
                            .lineLimit(1)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 10)
                    .foregroundStyle(selected ? .white : .white.opacity(0.68))
                    .liquidGlassPill(isActive: selected, accent: .cyan)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(5)
        .liquidGlassCard(cornerRadius: 20, tint: .cyan.opacity(0.45))
        .padding(.horizontal, 14)
    }

    private func tabBadgeTitle(_ tab: GlassTab) -> String {
        switch tab {
        case .faces where !vm.candidates.isEmpty: return "Mặt \(vm.candidates.count)"
        case .vault where !vm.savedVideos.isEmpty: return "Kho \(vm.savedVideos.count)"
        default: return tab.title
        }
    }

    private var modelBanner: some View {
        HStack(spacing: 8) {
            FSIcon(kind: .shield, size: 14)
                .foregroundStyle(.orange)
            Text("Thiếu model: \(vm.missingModels.joined(separator: ", "))")
                .font(.caption2).foregroundStyle(.orange)
            Spacer()
        }
        .padding(10)
        .liquidGlassCard(cornerRadius: 14, tint: .orange)
        .padding(.horizontal, 14)
    }

    // MARK: - Tab 1: Tạo (5-Angle Source + Saved Faces Strip + Video)

    private var sourceAnglesCard: some View {
        let totalCount = max(vm.sourcePhotoBank.count, vm.slots.count)
        return glassSection(
            title: vm.isSourceBankLocked ? "🔒 Ảnh mặt cố định (\(totalCount)/40)" : "Ảnh mặt đa góc (\(totalCount)/40)",
            badge: vm.isSourceBankLocked ? "ĐÃ KHOÁ · 3D \(vm.accuracyPercent)%" : "3D \(vm.accuracyPercent)%",
            badgeColor: vm.isSourceBankLocked ? .orange : (vm.accuracyPercent >= 88 ? .green : .cyan)
        ) {
            // [v28.5] Unified 40-Angle Photo Strip: 5 primary anchor slots + up to 40 uploaded angles + inline "+ Thêm" tile!
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(SourceAngleSlot.allCases) { slot in
                        let st = vm.slots[slot]
                        Button {
                            guard !vm.isSourceBankLocked else { return }
                            vm.activePickerSlot = slot
                            showImagePicker = true
                        } label: {
                            VStack(spacing: 4) {
                                ZStack(alignment: .topTrailing) {
                                    if let img = st?.thumb {
                                        Image(uiImage: img)
                                            .resizable().scaledToFill()
                                            .frame(width: 60, height: 60)
                                            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                                    } else {
                                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                                            .fill(Color.white.opacity(0.06))
                                            .frame(width: 60, height: 60)
                                            .overlay(
                                                VStack(spacing: 3) {
                                                    FSIcon(kind: .facePlus, size: 17, lineWidth: 1.6)
                                                        .foregroundStyle(slot.isRequired ? .cyan : .white.opacity(0.5))
                                                    Text(slot.guideLabel)
                                                        .font(.system(size: 8))
                                                        .foregroundStyle(.white.opacity(0.45))
                                                }
                                            )
                                    }
                                    if st?.isValid == true {
                                        ZStack {
                                            Circle().fill(Color.green).frame(width: 16, height: 16)
                                            FSIcon(kind: .check, size: 9, lineWidth: 2.0).foregroundStyle(.white)
                                        }
                                        .padding(3)
                                    }
                                }
                                Text(shortAngleLabel(slot))
                                    .font(.system(size: 10, weight: .semibold))
                                    .foregroundStyle(.white.opacity(0.85))
                            }
                            .frame(width: 64)
                        }
                        .buttonStyle(.plain)
                    }

                    // Additional uploaded angles (up to 40 total) shown inline right next to the 5 main slots
                    ForEach(Array(vm.sourcePhotoBank.enumerated()), id: \.element.id) { idx, item in
                        VStack(spacing: 4) {
                            ZStack(alignment: .topTrailing) {
                                Image(uiImage: item.thumb)
                                    .resizable().scaledToFill()
                                    .frame(width: 60, height: 60)
                                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                                if !vm.isSourceBankLocked {
                                    Button {
                                        vm.removeSourcePhotoFromBank(id: item.id)
                                    } label: {
                                        ZStack {
                                            Circle().fill(Color.black.opacity(0.75)).frame(width: 18, height: 18)
                                            FSIcon(kind: .close, size: 9, lineWidth: 2.0).foregroundStyle(.white)
                                        }
                                        .padding(2)
                                    }
                                    .buttonStyle(.plain)
                                }
                            }
                            Text(String(format: "#%d %+.0f°", idx + 1, item.yawDeg))
                                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                                .foregroundStyle(.cyan.opacity(0.9))
                                .lineLimit(1)
                        }
                        .frame(width: 64)
                    }

                    // Inline "+ Thêm" tile to add 1 or many photos (up to 40) from Photos or Files
                    if !vm.isSourceBankLocked && vm.sourcePhotoBank.count < 40 {
                        Button {
                            showAddAngleSourceMenu = true
                        } label: {
                            VStack(spacing: 4) {
                                RoundedRectangle(cornerRadius: 14, style: .continuous)
                                    .fill(Color.purple.opacity(0.14))
                                    .frame(width: 60, height: 60)
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                                            .stroke(Color.purple.opacity(0.45), style: StrokeStyle(lineWidth: 1, dash: [4, 3]))
                                    )
                                    .overlay(
                                        VStack(spacing: 2) {
                                            FSIcon(kind: .facePlus, size: 17, lineWidth: 1.7)
                                                .foregroundStyle(.purple)
                                            Text("\(vm.sourcePhotoBank.count)/40")
                                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                                .foregroundStyle(.white.opacity(0.8))
                                        }
                                    )
                                Text("Thêm ảnh")
                                    .font(.system(size: 10, weight: .semibold))
                                    .foregroundStyle(.purple.opacity(0.95))
                            }
                            .frame(width: 64)
                        }
                        .buttonStyle(.plain)
                        .disabled(vm.isHarvestingSourceVideo)
                    }
                }
            }
            .confirmationDialog("Thêm ảnh mặt (tối đa 40 ảnh)", isPresented: $showAddAngleSourceMenu, titleVisibility: .visible) {
                Button("Chọn từ Thư viện ảnh") { showMultiSourcePhotoPicker = true }
                Button("Chọn từ Tệp / File ảnh") { showFileImagePicker = true }
                Button("Hủy", role: .cancel) {}
            }

            // [v31.0] Lock/Unlock fixed 40-photo bank bar
            if totalCount > 0 {
                HStack(spacing: 8) {
                    Image(systemName: vm.isSourceBankLocked ? "lock.fill" : "lock.open")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(vm.isSourceBankLocked ? .orange : .cyan)
                    Text(vm.isSourceBankLocked
                         ? "Đang giữ cố định \(totalCount)/40 ảnh · Tự nạp khi mở app"
                         : "Khoá cố định để giữ nguyên \(totalCount)/40 ảnh không bị xoá nhầm")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(.white.opacity(0.85))
                        .lineLimit(1)
                    Spacer()
                    Button {
                        vm.toggleSourceBankLock()
                    } label: {
                        Text(vm.isSourceBankLocked ? "Mở khoá" : "Khoá 40 ảnh")
                            .font(.system(size: 10.5, weight: .bold))
                            .foregroundStyle(vm.isSourceBankLocked ? .orange : .cyan)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(
                                Capsule()
                                    .fill((vm.isSourceBankLocked ? Color.orange : Color.cyan).opacity(0.16))
                                    .overlay(
                                        Capsule().stroke((vm.isSourceBankLocked ? Color.orange : Color.cyan).opacity(0.45), lineWidth: 1)
                                    )
                            )
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill((vm.isSourceBankLocked ? Color.orange : Color.white).opacity(vm.isSourceBankLocked ? 0.10 : 0.04))
                        .overlay(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .stroke((vm.isSourceBankLocked ? Color.orange : Color.white).opacity(vm.isSourceBankLocked ? 0.35 : 0.10), lineWidth: 1)
                        )
                )
            }

            if !vm.isSourceBankLocked {
            // Quick batch / 1-by-1 upload buttons (Photos Library + Files App) + Clear All
            HStack(spacing: 8) {
                Button {
                    showMultiSourcePhotoPicker = true
                } label: {
                    HStack(spacing: 6) {
                        FSIcon(kind: .spark, size: 13, lineWidth: 1.7)
                            .foregroundStyle(.purple)
                        Text("Thư viện (\(vm.sourcePhotoBank.count)/40)")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(.white.opacity(0.92))
                            .lineLimit(1)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 9)
                    .background(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .fill(Color.purple.opacity(0.14))
                            .overlay(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .stroke(Color.purple.opacity(0.35), lineWidth: 1)
                            )
                    )
                }
                .buttonStyle(.plain)
                .disabled(vm.isHarvestingSourceVideo || vm.sourcePhotoBank.count >= 40)

                Button {
                    showFileImagePicker = true
                } label: {
                    HStack(spacing: 6) {
                        FSIcon(kind: .facePlus, size: 13, lineWidth: 1.7)
                            .foregroundStyle(.mint)
                        Text("Tệp / File ảnh")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(.white.opacity(0.92))
                            .lineLimit(1)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 9)
                    .background(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .fill(Color.mint.opacity(0.12))
                            .overlay(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .stroke(Color.mint.opacity(0.32), lineWidth: 1)
                            )
                    )
                }
                .buttonStyle(.plain)
                .disabled(vm.isHarvestingSourceVideo || vm.sourcePhotoBank.count >= 40)

                if !vm.sourcePhotoBank.isEmpty {
                    Button {
                        vm.clearSourcePhotoBank()
                    } label: {
                        FSIcon(kind: .trash, size: 13, lineWidth: 1.7)
                            .foregroundStyle(.red.opacity(0.9))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 9)
                            .background(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .fill(Color.red.opacity(0.12))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                                            .stroke(Color.red.opacity(0.32), lineWidth: 1)
                                    )
                            )
                    }
                    .buttonStyle(.plain)
                }
            }

            // Source-Video 3D Multi-Angle Harvester button (up to 40 3D angles)
            Button {
                showSourceVideoPicker = true
            } label: {
                HStack(spacing: 8) {
                    if vm.isHarvestingSourceVideo {
                        ProgressView().tint(.cyan).scaleEffect(0.8)
                    } else {
                        FSIcon(kind: .video, size: 14, lineWidth: 1.7)
                            .foregroundStyle(.cyan)
                    }
                    Text(vm.isHarvestingSourceVideo
                         ? "Đang quét đa góc 3D…"
                         : (vm.harvestedExtraPoses.isEmpty
                            ? "Quét khuôn mặt đa góc từ Video (3D 40 góc)"
                            : "Quét lại từ Video (đã có \(vm.harvestedExtraPoses.count) góc 3D)"))
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.white.opacity(0.92))
                    Spacer()
                    FSIcon(kind: .spark, size: 13, lineWidth: 1.6)
                        .foregroundStyle(.cyan.opacity(0.85))
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 9)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(Color.cyan.opacity(0.10))
                        .overlay(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .stroke(Color.cyan.opacity(0.28), lineWidth: 1)
                        )
                )
            }
            .buttonStyle(.plain)
            .disabled(vm.isHarvestingSourceVideo)
            }
        }
    }

    private var quickSavedFacesStrip: some View {
        glassSection(title: "Mặt đã quét", badge: "\(vm.savedFaces.count) mẫu", badgeColor: .white.opacity(0.65)) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(vm.savedFaces) { profile in
                        Button {
                            vm.applySavedFace(profile)
                        } label: {
                            HStack(spacing: 6) {
                                if let img = LocalVaultStore.shared.faceThumb(fileName: profile.primaryThumbFileName) {
                                    Image(uiImage: img)
                                        .resizable().scaledToFill()
                                        .frame(width: 30, height: 30)
                                        .clipShape(Circle())
                                }
                                VStack(alignment: .leading, spacing: 1) {
                                    Text(profile.name)
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundStyle(.white)
                                    Text("\(profile.angleCount) góc")
                                        .font(.system(size: 9))
                                        .foregroundStyle(.cyan)
                                }
                            }
                            .padding(.horizontal, 9)
                            .padding(.vertical, 6)
                            .liquidGlassPill(isActive: false)
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
    }

    private var videoCard: some View {
        glassSection(title: vm.isPhotoMode ? "Ảnh đích (Ảnh → Ảnh)" : "Video đích (tối đa 5p)",
                     badge: vm.isPhotoMode ? "FaceFusion" : (vm.videoMetaSummary.isEmpty ? "Gốc" : vm.videoMetaSummary),
                     badgeColor: .white.opacity(0.6)) {
            Picker("Chế độ", selection: $vm.isPhotoMode) {
                Text("Video").tag(false)
                Text("Ảnh").tag(true)
            }
            .pickerStyle(.segmented)

            if vm.isPhotoMode {
                VStack(spacing: 8) {
                    Button { showTargetPhotoPicker = true } label: {
                        HStack(spacing: 6) {
                            FSIcon(kind: .facePlus, size: 14, lineWidth: 1.7)
                            Text(vm.targetPhoto == nil ? "Chọn ảnh cần ghép" : "Đổi ảnh đích").font(.caption.bold())
                        }
                        .frame(maxWidth: .infinity).padding(.vertical, 10)
                        .foregroundStyle(.white)
                        .liquidGlassPill(isActive: true, accent: .cyan)
                    }
                    .buttonStyle(.plain)

                    if let img = vm.outputPhoto ?? vm.targetPhoto {
                        Image(uiImage: img)
                            .resizable().scaledToFit()
                            .frame(maxHeight: 200)
                            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                    }
                    if let outImg = vm.outputPhoto {
                        Button { vm.savePhotoToLibrary(outImg) } label: {
                            HStack(spacing: 6) {
                                FSIcon(kind: .save, size: 13)
                                Text("Lưu ảnh kết quả").font(.caption.bold())
                            }
                            .frame(maxWidth: .infinity).padding(.vertical, 9)
                            .foregroundStyle(.green)
                            .liquidGlassPill(isActive: true, accent: .green)
                        }
                        .buttonStyle(.plain)
                    }
                }
            } else {
            VStack(spacing: 8) {
                HStack(spacing: 8) {
                    Button {
                        showVideoPicker = true
                    } label: {
                        HStack(spacing: 6) {
                            FSIcon(kind: .video, size: 14, lineWidth: 1.7)
                            Text(vm.videoURL == nil ? "Chọn video" : "Đổi video")
                                .font(.caption.bold())
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 10)
                        .foregroundStyle(.white)
                        .liquidGlassPill(isActive: true, accent: .cyan)
                    }
                    .buttonStyle(.plain)

                    if !vm.candidates.isEmpty {
                        Button {
                            withAnimation { activeTab = .faces }
                        } label: {
                            HStack(spacing: 5) {
                                FSIcon(kind: .faces, size: 13, lineWidth: 1.7)
                                Text("\(vm.selectedIDs.count)/\(vm.candidates.count)")
                                    .font(.caption.bold())
                            }
                            .padding(.horizontal, 14)
                            .padding(.vertical, 10)
                            .foregroundStyle(.green)
                            .liquidGlassPill(isActive: true, accent: .green)
                        }
                        .buttonStyle(.plain)
                    }
                }

                if vm.phase == .scanning {
                    HStack(spacing: 6) {
                        ProgressView().scaleEffect(0.8).tint(.cyan)
                        Text("Đang quét khuôn mặt…").font(.caption2).foregroundStyle(.white.opacity(0.75))
                        Spacer()
                    }
                }

                if vm.videoDuration > 1.0 {
                    VStack(spacing: 4) {
                        HStack {
                            Text("Đoạn").font(.caption2).foregroundStyle(.white.opacity(0.6))
                            Spacer()
                            Text("\(formatTime(vm.options.trimStartSeconds)) → \(formatTime(vm.options.trimEndSeconds))")
                                .font(.caption2.monospacedDigit().bold())
                                .foregroundStyle(.cyan)
                        }
                        HStack(spacing: 8) {
                            Text("Đầu").font(.system(size: 10)).foregroundStyle(.white.opacity(0.5)).frame(width: 24, alignment: .leading)
                            Slider(value: $vm.options.trimStartSeconds, in: 0...max(0.5, vm.options.trimEndSeconds - 0.5))
                                .tint(.cyan)
                        }
                        HStack(spacing: 8) {
                            Text("Cuối").font(.system(size: 10)).foregroundStyle(.white.opacity(0.5)).frame(width: 24, alignment: .leading)
                            Slider(value: $vm.options.trimEndSeconds, in: min(vm.videoDuration, vm.options.trimStartSeconds + 0.5)...min(vm.videoDuration, vm.options.trimStartSeconds + 300.0))
                                .tint(.cyan)
                        }
                    }
                    .padding(10)
                    .background(Color.white.opacity(0.04))
                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                }
            }
            }
        }
    }

    // MARK: - Tab 2: Mặt (Detected Faces in Video + Per-Person Photo / Saved Face)

    private var detectedFacesSection: some View {
        Group {
            if vm.candidates.isEmpty {
                glassEmpty(icon: .faces, title: "Chưa quét video", subtitle: "Chọn video để liệt kê từng người trong khung hình.") {
                    Button { showVideoPicker = true } label: {
                        HStack(spacing: 6) {
                            FSIcon(kind: .video, size: 13)
                            Text("Chọn video").font(.caption.bold())
                        }
                        .padding(.horizontal, 16).padding(.vertical, 9)
                        .foregroundStyle(.white)
                        .liquidGlassPill(isActive: true, accent: .cyan)
                    }
                    .buttonStyle(.plain)
                }
            } else {
                glassSection(title: "Người trong video", badge: "Chọn \(vm.selectedIDs.count)/\(vm.candidates.count)", badgeColor: .cyan) {
                    let rowCount = (vm.candidates.count + 1) / 2
                    VStack(spacing: 10) {
                        ForEach(0..<rowCount, id: \.self) { row in
                            HStack(spacing: 10) {
                                ForEach(0..<2, id: \.self) { col in
                                    let idx = row * 2 + col
                                    if idx < vm.candidates.count {
                                        let face = vm.candidates[idx]
                            let on = vm.selectedIDs.contains(face.id)
                            let custom = vm.customSources[face.id]
                            VStack(spacing: 7) {
                                Button {
                                    vm.toggle(face.id)
                                } label: {
                                    HStack(spacing: 8) {
                                        ZStack(alignment: .bottomTrailing) {
                                            Image(uiImage: face.image)
                                                .resizable().scaledToFill()
                                                .frame(width: 50, height: 50)
                                                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                                            if let cImg = custom?.thumb {
                                                Image(uiImage: cImg)
                                                    .resizable().scaledToFill()
                                                    .frame(width: 22, height: 22)
                                                    .clipShape(Circle())
                                                    .overlay(Circle().stroke(Color.green, lineWidth: 1.5))
                                                    .offset(x: 4, y: 4)
                                            }
                                        }
                                        VStack(alignment: .leading, spacing: 2) {
                                            Text("Người #\(idx + 1)")
                                                .font(.caption.bold()).foregroundStyle(.white)
                                            Text(custom?.isValid == true ? "Ảnh riêng" : (on ? "Mặt chính" : "Tắt"))
                                                .font(.system(size: 10))
                                                .foregroundStyle(custom?.isValid == true ? .green : (on ? .cyan : .white.opacity(0.45)))
                                        }
                                        Spacer()
                                        ZStack {
                                            Circle()
                                                .fill(on ? Color.cyan : Color.white.opacity(0.10))
                                                .frame(width: 18, height: 18)
                                            if on {
                                                FSIcon(kind: .check, size: 10, lineWidth: 2.0).foregroundStyle(.black)
                                            }
                                        }
                                    }
                                }
                                .buttonStyle(.plain)

                                HStack(spacing: 5) {
                                    Button {
                                        mappingTargetID = face.id
                                    } label: {
                                        HStack(spacing: 4) {
                                            FSIcon(kind: .swap, size: 11, lineWidth: 1.6)
                                            Text(custom?.isValid == true ? "Đổi mặt" : "Chỉ định")
                                                .font(.system(size: 10, weight: .semibold))
                                        }
                                        .frame(maxWidth: .infinity)
                                        .padding(.vertical, 6)
                                        .foregroundStyle(custom?.isValid == true ? .green : .cyan)
                                        .liquidGlassPill(isActive: custom?.isValid == true, accent: .green)
                                    }
                                    .buttonStyle(.plain)

                                    if custom?.isValid == true {
                                        Button { vm.clearCustomSource(for: face.id) } label: {
                                            FSIcon(kind: .close, size: 10, lineWidth: 2.0)
                                                .foregroundStyle(.white.opacity(0.8))
                                                .frame(width: 24, height: 24)
                                                .liquidGlassPill(isActive: false)
                                        }
                                        .buttonStyle(.plain)
                                    }
                                }
                            }
                            .padding(9)
                            .liquidGlassCard(cornerRadius: 16, tint: on ? .cyan : .white)
                                    } else {
                                        Color.clear.frame(maxWidth: .infinity)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Tab 3: Chỉnh (Minimalist Liquid Glass Chips)

    private var tuningCard: some View {
        glassSection(title: "LiveFaceCam AI",
                     badge: vm.activeSwapperName,
                     badgeColor: .cyan) {
            VStack(spacing: 11) {
                // v10.9: AI Auto-Calibration Bar (automatically measures video face size, sharpness, lighting & eyewear!)
                HStack(spacing: 8) {
                    FSIcon(kind: .spark, size: 14, lineWidth: 1.7)
                        .foregroundStyle(vm.autoAITuning ? .cyan : .white.opacity(0.45))
                    VStack(alignment: .leading, spacing: 2) {
                        Text("AI Tự động chỉnh thông số chuẩn")
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(.white.opacity(0.92))
                        Text(vm.autoTuneSummary)
                            .font(.system(size: 10))
                            .foregroundStyle(.cyan.opacity(0.85))
                            .lineLimit(1)
                    }
                    Spacer()
                    Toggle("", isOn: $vm.autoAITuning)
                        .labelsHidden()
                        .tint(.cyan)
                        .onChange(of: vm.autoAITuning) { on in
                            if on { vm.runAutoAICalibration() }
                        }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 8)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(Color.cyan.opacity(vm.autoAITuning ? 0.10 : 0.04))
                        .overlay(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .stroke(Color.cyan.opacity(vm.autoAITuning ? 0.28 : 0.10), lineWidth: 1)
                        )
                )

                // [v31.0] Dual HyperSwap 1A / 1C Selector (loads only 1 model in RAM per swap)
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Model ghép mặt (HyperSwap)")
                            .font(.caption2)
                            .foregroundStyle(.white.opacity(0.75))
                        Spacer()
                        Text(vm.hasDualHyperSwap ? "2 bản · Nạp 1/lần" : vm.activeSwapperName)
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundStyle(.cyan.opacity(0.85))
                    }
                    Picker("Model ghép mặt", selection: $vm.options.hyperSwapVariant) {
                        ForEach(HyperSwapVariant.allCases) { variant in
                            Text(variant.shortTitle).tag(variant)
                        }
                    }
                    .pickerStyle(.segmented)
                    Text(vm.options.hyperSwapVariant.subtitle)
                        .font(.system(size: 10))
                        .foregroundStyle(.white.opacity(0.62))
                }

                // v16.4: 3-Level Render Speed Selector (Siêu tốc 3.5× · Cân bằng 2× · Siêu nét 512)
                VStack(alignment: .leading, spacing: 4) {
                    Text("Tốc độ ghép video").font(.caption2).foregroundStyle(.white.opacity(0.75))
                    Picker("Tốc độ", selection: $vm.options.speedMode) {
                        ForEach(RenderSpeedMode.allCases) { mode in
                            Text(mode.shortTitle).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                }

                // v16.3: Static 2x2 VStack/HStack (zero LazyVGrid inside ScrollView/glassCard!)
                VStack(spacing: 6) {
                    HStack(spacing: 6) {
                        presetChip(.ultraMax)
                        presetChip(.realistic)
                    }
                    HStack(spacing: 6) {
                        presetChip(.closeUp512)
                        presetChip(.glassesHair)
                    }
                }

                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Text("Giống mặt").font(.caption2).foregroundStyle(.white.opacity(0.75))
                            Spacer()
                            Text("\(Int(vm.options.blendStrength * 100))%").font(.caption2.monospacedDigit().bold())
                        }
                        Slider(value: $vm.options.blendStrength, in: 0.65...1.0).tint(.cyan)
                    }
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Text(FaceModels.hasRestoreFormerPP ? "RestoreFormer++" : (FaceModels.hasGPEN512 ? "GPEN 512" : (vm.hasEnhancer ? "GPEN 256" : "Độ nét"))).font(.caption2).foregroundStyle(.white.opacity(0.75))
                            Spacer()
                            Text("\(Int((vm.hasEnhancer ? vm.options.enhancerBlend : vm.options.sharpenStrength) * 100))%").font(.caption2.monospacedDigit().bold())
                        }
                        if vm.hasEnhancer {
                            Slider(value: $vm.options.enhancerBlend, in: 0.0...1.0).tint(.cyan)
                        } else {
                            Slider(value: $vm.options.sharpenStrength, in: 0.0...1.0).tint(.cyan)
                        }
                    }
                }

                // LiveFaceCam Face Editing Sliders (Skin Smooth · Brightness · Warmth)
                VStack(spacing: 6) {
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack {
                                Text("Mịn da").font(.caption2).foregroundStyle(.white.opacity(0.7))
                                Spacer()
                                Text("\(Int(vm.options.skinSmoothing * 100))%").font(.caption2.monospacedDigit()).foregroundStyle(.cyan)
                            }
                            Slider(value: $vm.options.skinSmoothing, in: 0.0...1.0).tint(.cyan)
                        }
                        VStack(alignment: .leading, spacing: 2) {
                            HStack {
                                Text("Độ sáng").font(.caption2).foregroundStyle(.white.opacity(0.7))
                                Spacer()
                                Text(String(format: "%+.0f", vm.options.faceBrightness * 100)).font(.caption2.monospacedDigit()).foregroundStyle(.cyan)
                            }
                            Slider(value: $vm.options.faceBrightness, in: -0.4...0.4).tint(.cyan)
                        }
                    }
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Text("Độ ấm da").font(.caption2).foregroundStyle(.white.opacity(0.7))
                            Spacer()
                            Text(String(format: "%+.0f", vm.options.faceWarmth * 100)).font(.caption2.monospacedDigit()).foregroundStyle(.cyan)
                        }
                        Slider(value: $vm.options.faceWarmth, in: -0.4...0.4).tint(.cyan)
                    }
                }
                .padding(10)
                .background(Color.white.opacity(0.04))
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

                // v16.3 Anti-Crash: Opens dedicated modal sheet (eliminates giant .ultraThinMaterial + .shadow offscreen crash)
                Button {
                    showAdvancedTuning = true
                } label: {
                    HStack(spacing: 8) {
                        FSIcon(kind: .tune, size: 13, lineWidth: 1.8)
                            .foregroundStyle(.cyan)
                        Text("Tùy chỉnh chuyên sâu (AI & VFX)")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(.white.opacity(0.92))
                        Spacer()
                        Text("Mở bảng")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundStyle(.cyan)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 3)
                            .background(Capsule().fill(Color.cyan.opacity(0.16)))
                    }
                    .padding(.horizontal, 11)
                    .padding(.vertical, 9)
                    .background(
                        Capsule()
                            .fill(Color.white.opacity(0.07))
                            .overlay(Capsule().stroke(Color.cyan.opacity(0.32), lineWidth: 0.8))
                    )
                }
                .buttonStyle(.plain)

                Picker("Xuất", selection: $vm.options.maxDimension) {
                    Text("720p").tag(CGFloat(1280))
                    Text("1080p").tag(CGFloat(1920))
                    Text("Gốc 4K").tag(CGFloat(0))
                }
                .pickerStyle(.segmented)
            }
        }
    }

    private func presetChip(_ preset: SwapViewModel.CinemaPreset) -> some View {
        let isSel = (vm.activePreset == preset)
        let isMax = (preset == .ultraMax)
        return Button {
            vm.applyCinemaPreset(preset)
        } label: {
            HStack(spacing: 4) {
                FSIcon(kind: (isMax || preset == .closeUp512) ? .spark : (preset == .glassesHair ? .shield : .check), size: 11, lineWidth: 1.7)
                Text(preset.rawValue)
                    .font(.system(size: 11, weight: .semibold))
                    .lineLimit(1)
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 7)
            .foregroundStyle(isSel ? .black : (isMax ? Color.cyan : .white.opacity(0.86)))
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(isSel ? Color.cyan : (isMax ? Color.cyan.opacity(0.14) : Color.white.opacity(0.08)))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .stroke(isMax && !isSel ? Color.cyan.opacity(0.45) : Color.clear, lineWidth: 1)
                    )
            )
        }
        .buttonStyle(.plain)
    }

    /// v16.3: Dedicated modal sheet for Advanced AI & VFX tuning (zero offscreen glass shadow explosion!)
    private var advancedTuningSheetView: some View {
        ZStack {
            Color(red: 0.04, green: 0.055, blue: 0.11).ignoresSafeArea()
            VStack(spacing: 0) {
                HStack {
                    HStack(spacing: 8) {
                        FSIcon(kind: .tune, size: 15, lineWidth: 1.9)
                            .foregroundStyle(.cyan)
                        Text("Tùy chỉnh chuyên sâu (AI & VFX)")
                            .font(.system(size: 15, weight: .bold, design: .rounded))
                            .foregroundStyle(.white)
                    }
                    Spacer()
                    Button {
                        showAdvancedTuning = false
                    } label: {
                        Text("Xong")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundStyle(.black)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 6)
                            .background(Capsule().fill(Color.cyan))
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 14)
                .background(Color.white.opacity(0.04))

                ScrollView(showsIndicators: false) {
                    advancedTuningSection
                        .padding(.horizontal, 14)
                        .padding(.top, 12)
                        .padding(.bottom, 28)
                }
            }
        }
        .preferredColorScheme(.dark)
    }

    /// v14.6: Extracted from `tuningCard` so SwiftUI type-checks instantaneously on Xcode 16/26!
    private var advancedTuningSection: some View {
        VStack(spacing: 10) {
            Group {
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text("Mờ viền mặt nạ").font(.caption2).foregroundStyle(.white.opacity(0.7))
                        Spacer()
                        Text("\(Int(vm.options.maskBlur * 100))%").font(.caption2.monospacedDigit()).foregroundStyle(.cyan)
                    }
                    Slider(value: $vm.options.maskBlur, in: 0.05...0.65).tint(.cyan)
                }

                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text("Vân da thật").font(.caption2).foregroundStyle(.white.opacity(0.7))
                        Spacer()
                        Text("\(Int(vm.options.textureTransfer * 100))%").font(.caption2.monospacedDigit()).foregroundStyle(.cyan)
                    }
                    Slider(value: $vm.options.textureTransfer, in: 0.0...0.85).tint(.cyan)
                }

                // v28.3: Lean Core 2-column VStack (removed 11 unused/identity-drifting toggles & dead sliders!)
                VStack(spacing: 7) {
                    Group {
                        HStack(spacing: 8) {
                            glassToggle("XSeg Vật cản", icon: .shield, isOn: $vm.options.xsegOcclusion)
                            glassToggle("Lưới 478 điểm 3D", icon: .faces, isOn: $vm.options.dense68Landmarks)
                        }
                        HStack(spacing: 8) {
                            glassToggle(vm.options.useVideoMouth ? "Môi Video gốc" : "Nắn môi ảnh nguồn", icon: .smile, isOn: $vm.options.useVideoMouth)
                            glassToggle(vm.options.keepOriginalEyebrows ? "Giữ lông mày gốc" : "Lông mày ảnh nguồn", icon: .spark, isOn: $vm.options.keepOriginalEyebrows)
                        }
                        HStack(spacing: 8) {
                            glassToggle("Giữ răng/miệng", icon: .smile, isOn: $vm.options.preserveInnerMouth)
                            glassToggle("Hòa trộn 3 tầng", icon: .spark, isOn: $vm.options.laplacianBlend)
                        }
                        HStack(spacing: 8) {
                            glassToggle("Optical Flow", icon: .tune, isOn: $vm.options.opticalFlowSmooth)
                            glassToggle("Chống rung", icon: .tune, isOn: $vm.options.temporalSmooth)
                        }
                        HStack(spacing: 8) {
                            glassToggle("Màu da", icon: .color, isOn: $vm.options.colorMatch)
                            glassToggle("Chuyển màu MKL", icon: .color, isOn: $vm.options.mklColorTransfer)
                        }
                    }
                    Group {
                        HStack(spacing: 8) {
                            glassToggle("Ánh sáng 3D", icon: .spark, isOn: $vm.options.physicsRelighting)
                            glassToggle("Nhiễu ISO thật", icon: .spark, isOn: $vm.options.spectralReGrain)
                        }
                        HStack(spacing: 8) {
                            glassToggle("HDR Display P3", icon: .color, isOn: $vm.options.hdrWideGamut)
                            glassToggle("Motion Blur", icon: .tune, isOn: $vm.options.motionBlurMatch)
                        }
                        HStack(spacing: 8) {
                            glassToggle("Khớp Defocus", icon: .camera, isOn: $vm.options.defocusMatch)
                            glassToggle("Phản chiếu kính", icon: .shield, isOn: $vm.options.glassesReflection)
                        }
                        HStack(spacing: 8) {
                            glassToggle("Tự xoay 90-180°", icon: .reset, isOn: $vm.options.autoRotation)
                            glassToggle("Nét toàn khung", icon: .spark, isOn: $vm.options.frameEnhancer)
                        }
                        HStack(spacing: 8) {
                            glassToggle("Chạy nền", icon: .background, isOn: $vm.backgroundEnabled)
                            Color.clear.frame(maxWidth: .infinity, maxHeight: 1)
                        }
                    }
                }
            }
            Group {
                if vm.options.frameEnhancer {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text(vm.hasFrameEnhancer ? "Độ nét toàn khung (SPAN 4x)" : "Độ nét toàn khung").font(.caption2).foregroundStyle(.white.opacity(0.75))
                            Spacer()
                            Text("\(Int(vm.options.frameEnhancerBlend * 100))%").font(.caption2.monospacedDigit()).foregroundStyle(.cyan)
                        }
                        Slider(value: $vm.options.frameEnhancerBlend, in: 0.0...1.0).tint(.cyan)
                        Text("Nhanh trên Ảnh; Video sẽ xử lý lâu hơn và tốn pin hơn.")
                            .font(.caption2)
                            .foregroundStyle(.white.opacity(0.5))
                    }
                }

                // [17] Live 1-Frame Preview & [18] Scene Markers + Issue Scanner
                if vm.videoURL != nil && vm.videoDuration > 0.2 {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("Xem thử 1 khung (\(String(format: "%.1fs", vm.previewTimeSeconds)))")
                                .font(.caption2.bold()).foregroundStyle(.white.opacity(0.85))
                            Spacer()
                            Button { vm.renderLivePreviewFrame() } label: {
                                Text(vm.isRenderingPreview ? "Đang thử…" : "Xem thử ngay")
                                    .font(.system(size: 11, weight: .bold))
                                    .padding(.horizontal, 10).padding(.vertical, 5)
                                    .foregroundStyle(.white)
                                    .liquidGlassPill(isActive: true, accent: .cyan)
                            }
                            .buttonStyle(.plain)
                            .disabled(vm.isRenderingPreview)
                        }
                        Slider(
                            value: Binding(
                                get: { min(max(0, vm.previewTimeSeconds), max(0.2, vm.videoDuration - 0.1)) },
                                set: { vm.previewTimeSeconds = $0 }
                            ),
                            in: 0...max(0.2, vm.videoDuration - 0.1)
                        ).tint(.cyan)
                        if let img = vm.livePreviewImage {
                            Image(uiImage: img).resizable().scaledToFit()
                                .frame(maxHeight: 200)
                                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                        }
                        HStack(spacing: 8) {
                            Button { vm.addSceneMarkerAtCurrentTime() } label: {
                                Text("+ Đánh dấu cảnh (\(vm.options.sceneMarkers.count))")
                                    .font(.system(size: 11, weight: .semibold))
                                    .padding(.horizontal, 10).padding(.vertical, 6)
                                    .foregroundStyle(.white)
                                    .liquidGlassPill(isActive: false)
                            }
                            .buttonStyle(.plain)

                            Button { vm.scanVideoForIssues() } label: {
                                Text(vm.isScanningIssues ? "Đang quét…" : "Quét lỗi trước")
                                    .font(.system(size: 11, weight: .semibold))
                                    .padding(.horizontal, 10).padding(.vertical, 6)
                                    .foregroundStyle(.cyan)
                                    .liquidGlassPill(isActive: false)
                            }
                            .buttonStyle(.plain)
                        }
                        if let rep = vm.issueReport {
                            Text(rep.summary).font(.system(size: 10)).foregroundStyle(.white.opacity(0.75))
                        }
                    }
                    .padding(10)
                    .background(Color.white.opacity(0.04))
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                }
            }
        }
    }

    // MARK: - Tab 4: Kho (Saved Videos + Saved Scanned Faces Library)

    private var vaultSection: some View {
        VStack(spacing: 12) {
            if let currentURL = previewURL ?? vm.outputURL {
                glassSection(title: "Xem nhanh", badge: "MP4", badgeColor: .green) {
                    VStack(spacing: 9) {
                        if vm.videoURL != nil && currentURL == vm.outputURL {
                            Picker("Xem", selection: $showOriginalPreview) {
                                Text("Sau đổi").tag(false)
                                Text("Bản gốc").tag(true)
                            }
                            .pickerStyle(.segmented)
                        }
                        let playURL = (showOriginalPreview && currentURL == vm.outputURL) ? (vm.videoURL ?? currentURL) : currentURL
                        VideoPreview(url: playURL)
                            .id(playURL.absoluteString + (showOriginalPreview ? "_orig" : "_out"))
                            .frame(height: 210)
                            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))

                        HStack(spacing: 8) {
                            Button { vm.saveVideoToPhotos(currentURL) } label: {
                                HStack(spacing: 6) {
                                    FSIcon(kind: .save, size: 13)
                                    Text("Lưu ảnh").font(.caption.bold())
                                }
                                .frame(maxWidth: .infinity).padding(.vertical, 9)
                                .foregroundStyle(.green)
                                .liquidGlassPill(isActive: true, accent: .green)
                            }
                            .buttonStyle(.plain)

                            Button { shareURL = currentURL } label: {
                                HStack(spacing: 6) {
                                    FSIcon(kind: .share, size: 13)
                                    Text("Chia sẻ").font(.caption.bold())
                                }
                                .frame(maxWidth: .infinity).padding(.vertical, 9)
                                .foregroundStyle(.white)
                                .liquidGlassPill(isActive: false)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }

            // Saved Swapped Videos List
            glassSection(title: "Video đã lưu", badge: "\(vm.savedVideos.count)", badgeColor: .cyan) {
                if vm.savedVideos.isEmpty {
                    Text("Chưa có video nào trong kho.")
                        .font(.caption).foregroundStyle(.white.opacity(0.5))
                        .frame(maxWidth: .infinity, alignment: .leading)
                } else {
                    VStack(spacing: 8) {
                        ForEach(vm.savedVideos) { item in
                            let itemURL = LocalVaultStore.shared.videoURL(for: item)
                            HStack(spacing: 10) {
                                Button {
                                    previewURL = itemURL
                                    showOriginalPreview = false
                                } label: {
                                    ZStack {
                                        if let img = LocalVaultStore.shared.videoThumb(for: item) {
                                            Image(uiImage: img).resizable().scaledToFill()
                                        } else {
                                            Color.white.opacity(0.08)
                                        }
                                        FSIcon(kind: .play, size: 14, lineWidth: 1.8)
                                            .foregroundStyle(.white)
                                            .padding(6)
                                            .background(Circle().fill(Color.black.opacity(0.45)))
                                    }
                                    .frame(width: 52, height: 52)
                                    .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                                }
                                .buttonStyle(.plain)

                                VStack(alignment: .leading, spacing: 2) {
                                    Text(item.title)
                                        .font(.caption.bold()).foregroundStyle(.white).lineLimit(1)
                                    Text(String(format: "%@ · %.1f MB", formatTime(item.durationSec), item.fileSizeMB))
                                        .font(.system(size: 10)).foregroundStyle(.white.opacity(0.55))
                                }
                                Spacer()
                                Button { vm.saveVideoToPhotos(itemURL) } label: {
                                    FSIcon(kind: .save, size: 13).foregroundStyle(.green)
                                        .frame(width: 30, height: 30).liquidGlassPill(isActive: false)
                                }.buttonStyle(.plain)

                                Button { vm.deleteSavedVideo(item) } label: {
                                    FSIcon(kind: .trash, size: 13).foregroundStyle(.red.opacity(0.85))
                                        .frame(width: 30, height: 30).liquidGlassPill(isActive: false)
                                }.buttonStyle(.plain)
                            }
                        }
                    }
                }
            }

            // Saved Scanned Face Profiles List
            glassSection(title: "Khuôn mặt đã lưu", badge: "\(vm.savedFaces.count)", badgeColor: .cyan) {
                if vm.savedFaces.isEmpty {
                    Text("Ảnh khuôn mặt sau khi quét sẽ tự lưu tại đây để dùng lại ngay.")
                        .font(.caption).foregroundStyle(.white.opacity(0.5))
                        .frame(maxWidth: .infinity, alignment: .leading)
                } else {
                    VStack(spacing: 8) {
                        ForEach(vm.savedFaces) { profile in
                            HStack(spacing: 10) {
                                if let img = LocalVaultStore.shared.faceThumb(fileName: profile.primaryThumbFileName) {
                                    Image(uiImage: img).resizable().scaledToFill()
                                        .frame(width: 44, height: 44)
                                        .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                                }
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(profile.name).font(.caption.bold()).foregroundStyle(.white)
                                    Text("\(profile.angleCount) góc quét 512-d").font(.system(size: 10)).foregroundStyle(.cyan)
                                }
                                Spacer()
                                Button {
                                    vm.applySavedFace(profile)
                                    activeTab = .create
                                } label: {
                                    Text("Dùng")
                                        .font(.system(size: 11, weight: .semibold))
                                        .padding(.horizontal, 12).padding(.vertical, 6)
                                        .foregroundStyle(.white)
                                        .liquidGlassPill(isActive: true, accent: .cyan)
                                }.buttonStyle(.plain)

                                Button { vm.deleteSavedFace(profile) } label: {
                                    FSIcon(kind: .trash, size: 13).foregroundStyle(.red.opacity(0.85))
                                        .frame(width: 28, height: 28).liquidGlassPill(isActive: false)
                                }.buttonStyle(.plain)
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Floating Liquid Glass Bottom Dock

    private var floatingGlassDock: some View {
        VStack(spacing: 8) {
            if vm.phase == .processing || vm.isScanningVideo {
                VStack(spacing: 6) {
                    HStack(spacing: 6) {
                        Text(vm.thermalWarning ? "Điều tiết nhiệt" : (vm.stageLabel.isEmpty ? "Đang xử lý AI" : vm.stageLabel))
                            .font(.system(size: 11, weight: .bold, design: .rounded))
                            .foregroundStyle(vm.thermalWarning ? .orange : .cyan)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background((vm.thermalWarning ? Color.orange : Color.cyan).opacity(0.16), in: Capsule())
                        if !vm.progressDetail.isEmpty && !vm.isScanningVideo {
                            Text(vm.progressDetail)
                                .font(.system(size: 11, weight: .medium).monospacedDigit())
                                .foregroundStyle(.white.opacity(0.78))
                                .lineLimit(1)
                        }
                        Spacer()
                        if !vm.etaCountdownText.isEmpty {
                            Text(vm.etaCountdownText)
                                .font(.system(size: 11.5, weight: .bold, design: .rounded).monospacedDigit())
                                .foregroundStyle(.white)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(Color.white.opacity(0.12), in: Capsule())
                        }
                        if !vm.isScanningVideo {
                            Text("\(Int(vm.progress * 100))%")
                                .font(.system(size: 11.5, weight: .bold).monospacedDigit())
                                .foregroundStyle(.cyan)
                        }
                    }
                    GlassProgressBar(value: vm.isScanningVideo ? 0.55 : vm.progress, accent: vm.thermalWarning ? .orange : .cyan)
                }
                .padding(.horizontal, 6)
                .padding(.vertical, 4)
            } else if !vm.hint.isEmpty {
                Text(vm.hint)
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(.white.opacity(0.74))
                    .lineLimit(1)
            }

            HStack(spacing: 8) {
                Button {
                    if vm.phase == .processing { vm.cancel() } else { vm.start() }
                } label: {
                    HStack(spacing: 8) {
                        FSIcon(kind: vm.phase == .processing ? .stop : .swap, size: 15, lineWidth: 2.0)
                        Text(vm.phase == .processing ? "Dừng xử lý" : (vm.isPhotoMode ? "Hoán đổi ảnh" : "Hoán đổi video"))
                            .font(.system(size: 14, weight: .bold, design: .rounded))
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 12)
                    .foregroundStyle(vm.canStart || vm.phase == .processing ? .white : .white.opacity(0.35))
                    .liquidGlassPill(
                        isActive: vm.canStart || vm.phase == .processing,
                        accent: vm.phase == .processing ? .red : .cyan
                    )
                }
                .buttonStyle(LiquidGlassPressStyle())
                .disabled(!vm.canStart && vm.phase != .processing)

                if vm.phase == .done, let doneURL = vm.outputURL, !vm.isPhotoMode {
                    Button {
                        previewURL = doneURL
                        withAnimation(.spring(response: 0.28, dampingFraction: 0.82)) { activeTab = .vault }
                    } label: {
                        HStack(spacing: 5) {
                            FSIcon(kind: .play, size: 13, lineWidth: 1.9)
                            Text("Xem")
                                .font(.system(size: 13, weight: .bold))
                        }
                        .foregroundStyle(.black)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 12)
                        .background(Capsule().fill(Color.cyan))
                    }
                    .buttonStyle(LiquidGlassPressStyle())
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .liquidGlassCard(cornerRadius: 24, tint: .white)
        .padding(.horizontal, 12)
        .padding(.bottom, 6)
    }

    // MARK: - Reusable Glass Components

    private func glassToggle(_ title: String, icon: FSIconKind, isOn: Binding<Bool>) -> some View {
        Button {
            withAnimation(.easeInOut(duration: 0.14)) { isOn.wrappedValue.toggle() }
        } label: {
            HStack(spacing: 7) {
                FSIcon(kind: icon, size: 13, lineWidth: 1.7)
                    .foregroundStyle(isOn.wrappedValue ? .cyan : .white.opacity(0.5))
                Text(title)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(isOn.wrappedValue ? .white : .white.opacity(0.55))
                    .lineLimit(1)
                Spacer(minLength: 0)
                Circle()
                    .fill(isOn.wrappedValue ? Color.cyan : Color.white.opacity(0.2))
                    .frame(width: 7, height: 7)
            }
            .frame(maxWidth: .infinity)
            .padding(.horizontal, 10)
            .padding(.vertical, 9)
            .background(
                Capsule()
                    .fill(isOn.wrappedValue ? Color.cyan.opacity(0.22) : Color.white.opacity(0.06))
                    .overlay(
                        Capsule()
                            .stroke(isOn.wrappedValue ? Color.cyan.opacity(0.55) : Color.white.opacity(0.14), lineWidth: 0.8)
                    )
            )
        }
        .buttonStyle(.plain)
    }

    @ViewBuilder
    private func glassSection<Content: View>(title: String,
                                             badge: String,
                                             badgeColor: Color,
                                             @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text(title)
                    .font(.system(size: 12.5, weight: .bold, design: .rounded))
                    .foregroundStyle(.white.opacity(0.96))
                Spacer()
                Text(badge)
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(badgeColor)
                    .lineLimit(1)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Capsule().fill(badgeColor.opacity(0.14)))
            }
            content()
        }
        .padding(13)
        .frame(maxWidth: .infinity, alignment: .leading)
        .liquidGlassCard(cornerRadius: 20)
    }

    @ViewBuilder
    private func glassEmpty<Action: View>(icon: FSIconKind,
                                          title: String,
                                          subtitle: String,
                                          @ViewBuilder action: () -> Action) -> some View {
        VStack(spacing: 8) {
            FSIcon(kind: icon, size: 26, lineWidth: 1.6).foregroundStyle(.cyan.opacity(0.85))
            Text(title).font(.subheadline.bold()).foregroundStyle(.white)
            Text(subtitle).font(.caption).foregroundStyle(.white.opacity(0.55)).multilineTextAlignment(.center)
            action()
        }
        .frame(maxWidth: .infinity)
        .padding(22)
        .liquidGlassCard(cornerRadius: 20)
    }

    private func shortAngleLabel(_ slot: SourceAngleSlot) -> String {
        switch slot {
        case .front: return "Thẳng"
        case .left:  return "Trái"
        case .right: return "Phải"
        case .up:    return "Ngước"
        case .down:  return "Cúi"
        }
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
    func updateUIViewController(_ uiViewController: AVPlayerViewController, context: Context) {
        if let curURL = (uiViewController.player?.currentItem?.asset as? AVURLAsset)?.url, curURL == url {
            return
        }
        uiViewController.player?.pause()
        let player = AVPlayer(url: url)
        uiViewController.player = player
        player.play()
    }
    static func dismantleUIViewController(_ uiViewController: AVPlayerViewController, coordinator: ()) {
        uiViewController.player?.pause()
        uiViewController.player?.replaceCurrentItem(with: nil)
        uiViewController.player = nil
    }
}

struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}
