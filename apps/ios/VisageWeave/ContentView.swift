import AVFoundation
import AVKit
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers
import WebRTC

struct MovieTransferable: Transferable {
    let url: URL

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(contentType: .movie) { movie in
            SentTransferredFile(movie.url)
        } importing: { received in
            let ext = received.file.pathExtension.isEmpty ? "mp4" : received.file.pathExtension
            let dest = FileManager.default.temporaryDirectory
                .appendingPathComponent("vw_target_\(UUID().uuidString).\(ext)")
            try? FileManager.default.removeItem(at: dest)
            try FileManager.default.copyItem(at: received.file, to: dest)
            return Self(url: dest)
        }
    }
}

// MARK: - Native Video Preview Wrappers

final class CameraPreviewContainerView: UIView {
    var onInterfaceOrientationChanged: ((UIInterfaceOrientation) -> Void)?

    override class var layerClass: AnyClass {
        AVCaptureVideoPreviewLayer.self
    }

    var previewLayer: AVCaptureVideoPreviewLayer {
        // swiftlint:disable:next force_cast
        layer as! AVCaptureVideoPreviewLayer
    }

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .black
        clipsToBounds = true
        previewLayer.videoGravity = .resizeAspectFill
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        if let iface = window?.windowScene?.interfaceOrientation {
            onInterfaceOrientationChanged?(iface)
            if let conn = previewLayer.connection, conn.isVideoOrientationSupported {
                let desired: AVCaptureVideoOrientation
                switch iface {
                case .landscapeLeft:
                    desired = .landscapeLeft
                case .landscapeRight:
                    desired = .landscapeRight
                case .portraitUpsideDown:
                    desired = .portraitUpsideDown
                default:
                    desired = .portrait
                }
                if conn.videoOrientation != desired {
                    conn.videoOrientation = desired
                }
            }
        }
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }
}

struct CameraPreviewRepresentable: UIViewRepresentable {
    let session: AVCaptureSession
    let containerSize: CGSize
    var onOrientationChange: ((UIInterfaceOrientation) -> Void)? = nil

    func makeUIView(context: Context) -> CameraPreviewContainerView {
        let view = CameraPreviewContainerView()
        view.previewLayer.session = session
        view.onInterfaceOrientationChanged = onOrientationChange
        return view
    }

    func updateUIView(_ uiView: CameraPreviewContainerView, context: Context) {
        if uiView.previewLayer.session !== session {
            uiView.previewLayer.session = session
        }
        uiView.onInterfaceOrientationChanged = onOrientationChange
        uiView.setNeedsLayout()
    }
}

struct RemoteVideoRepresentable: UIViewRepresentable {
    let view: RTCMTLVideoView
    let containerSize: CGSize

    func makeUIView(context: Context) -> RTCMTLVideoView {
        view.videoContentMode = .scaleAspectFill
        view.clipsToBounds = true
        return view
    }

    func updateUIView(_ uiView: RTCMTLVideoView, context: Context) {
        uiView.videoContentMode = .scaleAspectFill
        uiView.setNeedsLayout()
        uiView.layoutIfNeeded()
    }
}

struct LocalOutputRepresentable: UIViewRepresentable {
    let view: LocalOutputLayerView
    let containerSize: CGSize

    func makeUIView(context: Context) -> LocalOutputLayerView {
        view
    }

    func updateUIView(_ uiView: LocalOutputLayerView, context: Context) {
        uiView.setNeedsLayout()
    }
}

// MARK: - Main Studio View

struct ContentView: View {
    @StateObject private var controller = WebRTCController()
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass

    @AppStorage("vw_server_url") private var serverURL = "http://127.0.0.1:8010"
    @AppStorage("vw_api_token") private var apiToken = "dev-local-token-change-me"
    @AppStorage("vw_rights_ack") private var rightsAck = false
    @AppStorage("vw_consent_ack") private var consentAck = false
    @AppStorage("vw_lang") private var appLang = "zh-Hans"
    @AppStorage("vw_mouth_mask") private var mouthMask = false
    @AppStorage("vw_many_faces") private var manyFaces = false
    @AppStorage("vw_live_engine") private var liveEngine = "cloud"

    @State private var showSettings = false
    @State private var showConsentAlert = false
    @State private var activeMode = "live" // live | image | video
    @State private var isRemoteBig = true
    @State private var fillImageStage = false

    @State private var selectedItems: [PhotosPickerItem] = []
    @State private var sourceImages: [UIImage] = []
    private var sourceImage: UIImage? { sourceImages.first }
    @State private var targetItem: PhotosPickerItem? = nil
    @State private var targetData: Data? = nil
    @State private var targetVideoURL: URL? = nil
    @State private var targetVideoPlayer: AVPlayer? = nil
    @State private var jobStatusText: String = ""
    @State private var outputFileURL: URL? = nil
    @State private var outputPlayer: AVPlayer? = nil
    @State private var activeJobId: String? = nil
    @State private var jobEpoch: Int = 0
    @State private var activeJobTask: Task<Void, Never>? = nil
    @State private var presetSources: [String] = ["source_02.webp"]
    @State private var presetTargets: [String] = ["target_01.webp"]
    @State private var presetThumbnails: [String: UIImage] = [:]
    @State private var showSourcePickerSheet = false

    private let studioBg = Color(red: 0.05, green: 0.06, blue: 0.08)
    private let dockSurface = Color(red: 0.09, green: 0.10, blue: 0.14)
    private let cardSurface = Color(red: 0.14, green: 0.16, blue: 0.21)

    var body: some View {
        GeometryReader { geo in
            let isSideBySide = (geo.size.width > geo.size.height && geo.size.width >= 560)
                || (horizontalSizeClass == .regular && geo.size.width >= 700)
            let isCompactPhone = geo.size.width < 380
            let isShortHeight = geo.size.height < 430
            let sidebarWidth = min(max(geo.size.width * 0.34, 290), 380)
            let rootLayout = isSideBySide
                ? AnyLayout(HStackLayout(spacing: isShortHeight ? 10 : 14))
                : AnyLayout(VStackLayout(spacing: isCompactPhone ? 8 : 12))

            ZStack {
                studioBg.ignoresSafeArea()

                // Keep stageContainer at a stable structural slot across portrait <-> landscape
                // so RTCMTLVideoView and AVCaptureVideoPreviewLayer are never torn down/re-parented.
                rootLayout {
                    if !isSideBySide {
                        VStack(spacing: isCompactPhone ? 8 : 12) {
                            topHeaderBar
                                .padding(.horizontal, 16)
                                .padding(.top, 4)
                            modeSegmentedPill
                                .padding(.horizontal, 16)
                        }
                    }

                    stageContainer
                        .padding(.horizontal, isSideBySide ? 0 : 12)
                        .padding(.leading, isSideBySide ? 12 : 0)
                        .padding(.vertical, isSideBySide ? (isShortHeight ? 6 : 10) : 0)

                    if isSideBySide {
                        landscapeSidebar(
                            isCompact: isCompactPhone,
                            sidebarWidth: sidebarWidth,
                            isShortHeight: isShortHeight
                        )
                    } else {
                        portraitDock(isCompact: isCompactPhone)
                    }
                }
            }
        }
        .sheet(isPresented: $showSettings) {
            SettingsView(
                serverURL: $serverURL,
                apiToken: $apiToken,
                rightsAck: $rightsAck,
                consentAck: $consentAck,
                onLoadDemo: loadPresetDemo,
                onClearLocalModels: { controller.unloadLocalEngine() }
            )
        }
        .sheet(isPresented: $showSourcePickerSheet) {
            sourcePickerSheet
        }
        .alert(L10n.tr("consent_title", lang: appLang), isPresented: $showConsentAlert) {
            Button(L10n.tr("agree_start", lang: appLang)) {
                rightsAck = true
                consentAck = true
                executePrimary()
            }
            Button(L10n.tr("cancel", lang: appLang), role: .cancel) {}
        } message: {
            Text(L10n.fmt("consent_body", serverURL, lang: appLang))
        }
        .onAppear {
            if activeMode == "live" { controller.requestCameraAndStart() }
            loadDefaultPresetsIfNeeded()
        }
        .onChange(of: serverURL) { _ in
            loadDefaultPresetsIfNeeded(force: false)
        }
        .onChange(of: showSourcePickerSheet) { isPresented in
            if isPresented && presetSources.count <= 1 {
                loadDefaultPresetsIfNeeded(force: false)
            }
        }
        .onChange(of: showSettings) { isPresented in
            if !isPresented {
                controller.refreshIdleStatusLocalization()
                if activeMode == "live" {
                    if controller.isRunning, let wasLocal = controller.lastEngineWasLocal,
                       wasLocal != controller.wantsLocalEngine {
                        controller.startSession(serverURL: serverURL, token: apiToken, sourceImages: sourceImages)
                    } else {
                        controller.syncLiveSettings()
                    }
                }
            }
        }
        .onChange(of: activeMode) { mode in
            cancelFileJob()
            outputPlayer?.pause()
            outputPlayer = nil
            if let oldOut = outputFileURL {
                try? FileManager.default.removeItem(at: oldOut)
                outputFileURL = nil
            }
            jobStatusText = ""
            if mode == "video" {
                targetData = nil
            } else {
                targetVideoPlayer?.pause()
                targetVideoPlayer = nil
                if let oldVid = targetVideoURL {
                    try? FileManager.default.removeItem(at: oldVid)
                    targetVideoURL = nil
                }
            }
            if mode == "live" { controller.requestCameraAndStart() } else { controller.handleBackground() }
        }
        .onChange(of: selectedItems) { items in
            guard !items.isEmpty else { return }
            Task {
                var loaded: [UIImage] = []
                for item in items.prefix(6) {
                    if let data = try? await item.loadTransferable(type: Data.self),
                       let rawImg = UIImage(data: data),
                       let compactData = rawImg.resizedJpegData(maxDimension: 1280, compressionQuality: 0.88),
                       let compactImg = UIImage(data: compactData) {
                        loaded.append(compactImg)
                    }
                }
                if !loaded.isEmpty {
                    sourceImages = loaded
                    if let oldOut = outputFileURL {
                        try? FileManager.default.removeItem(at: oldOut)
                        outputFileURL = nil
                    }
                    jobStatusText = ""
                    if activeMode == "live" { controller.hotSwapSources(loaded) }
                }
            }
        }
        .onChange(of: targetItem) { item in
            let modeSnapshot = activeMode
            Task {
                guard let item else { return }
                if modeSnapshot == "video" {
                    if let movie = try? await item.loadTransferable(type: MovieTransferable.self) {
                        guard activeMode == modeSnapshot else {
                            try? FileManager.default.removeItem(at: movie.url)
                            return
                        }
                        targetVideoPlayer?.pause()
                        if let oldVid = targetVideoURL, oldVid != movie.url {
                            try? FileManager.default.removeItem(at: oldVid)
                        }
                        targetVideoURL = movie.url
                        targetVideoPlayer = AVPlayer(url: movie.url)
                        targetData = nil
                        outputPlayer?.pause()
                        outputPlayer = nil
                        if let oldOut = outputFileURL {
                            try? FileManager.default.removeItem(at: oldOut)
                            outputFileURL = nil
                        }
                        jobStatusText = ""
                    } else if activeMode == modeSnapshot {
                        jobStatusText = L10n.fmt("error_fmt", L10n.tr("video_load_failed", lang: appLang), lang: appLang)
                    }
                } else {
                    if let data = try? await item.loadTransferable(type: Data.self) {
                        guard activeMode == modeSnapshot else { return }
                        // Convert HEIC/RAW photos to JPEG so server cv2.imread always succeeds
                        let normalized = UIImage(data: data)?.resizedJpegData(maxDimension: 2048, compressionQuality: 0.92) ?? data
                        targetData = normalized
                        targetVideoPlayer?.pause()
                        targetVideoPlayer = nil
                        targetVideoURL = nil
                        outputFileURL = nil
                        jobStatusText = ""
                    }
                }
            }
        }
        .onChange(of: scenePhase) { phase in
            if phase == .background {
                controller.handleBackground()
            } else if phase == .active && activeMode == "live" {
                controller.requestCameraAndStart()
            }
        }
    }

    // MARK: - Responsive Layouts

    private func landscapeSidebar(isCompact: Bool, sidebarWidth: CGFloat, isShortHeight: Bool) -> some View {
        VStack(spacing: isShortHeight ? 8 : 14) {
            topHeaderBar
            modeSegmentedPill
            ScrollView(showsIndicators: false) {
                VStack(spacing: isShortHeight ? 8 : 12) {
                    mediaSelectionRow(isCompact: isCompact, showFileContext: false)
                    if activeMode == "live" {
                        liveSecondaryControls
                    } else {
                        fileSecondaryControls
                    }
                }
            }
            Spacer(minLength: 0)
            primaryActionButton
        }
        .padding(isShortHeight ? 12 : 16)
        .frame(width: sidebarWidth)
        .background(
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .fill(dockSurface)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .stroke(Color.white.opacity(0.08), lineWidth: 1)
        )
        .padding(.trailing, 12)
        .padding(.vertical, isShortHeight ? 6 : 10)
    }

    // MARK: - Top Header & Mode Switcher

    private var topHeaderBar: some View {
        HStack(spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "sparkles")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundColor(.white)
                    .frame(width: 28, height: 28)
                    .background(
                        LinearGradient(
                            colors: [Color(red: 0.25, green: 0.52, blue: 1.0), Color(red: 0.45, green: 0.32, blue: 0.96)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))

                Text(L10n.tr("brand", lang: appLang))
                    .font(.headline.weight(.semibold))
                    .foregroundColor(.white)
                    .lineLimit(1)

                Circle()
                    .fill(statusDotColor)
                    .frame(width: 7, height: 7)
            }

            Spacer(minLength: 8)

            Button {
                showSettings = true
            } label: {
                Image(systemName: "gearshape.fill")
                    .font(.system(size: 16, weight: .medium))
                    .foregroundColor(.white.opacity(0.9))
                    .frame(width: 38, height: 38)
                    .background(cardSurface)
                    .clipShape(Circle())
                    .overlay(Circle().stroke(Color.white.opacity(0.08), lineWidth: 1))
            }
            .accessibilityLabel(L10n.tr("settings", lang: appLang))
        }
    }

    private var modeSegmentedPill: some View {
        HStack(spacing: 4) {
            modePillItem(id: "live", icon: "video.fill", title: L10n.tr("mode_live", lang: appLang))
            modePillItem(id: "image", icon: "photo.fill", title: L10n.tr("mode_image", lang: appLang))
            modePillItem(id: "video", icon: "film.fill", title: L10n.tr("mode_video", lang: appLang))
        }
        .padding(4)
        .background(dockSurface)
        .clipShape(Capsule())
        .overlay(Capsule().stroke(Color.white.opacity(0.08), lineWidth: 1))
    }

    private func modePillItem(id: String, icon: String, title: String) -> some View {
        let selected = activeMode == id
        return Button {
            withAnimation(.easeInOut(duration: 0.18)) {
                activeMode = id
            }
        } label: {
            HStack(spacing: 5) {
                Image(systemName: icon)
                    .font(.system(size: 12, weight: .semibold))
                Text(title)
                    .font(.subheadline.weight(selected ? .semibold : .medium))
                    .lineLimit(1)
            }
            .foregroundColor(selected ? .white : .white.opacity(0.6))
            .frame(maxWidth: .infinity)
            .padding(.vertical, 8)
            .background(
                Capsule()
                    .fill(selected ? Color(red: 0.23, green: 0.48, blue: 0.98) : Color.clear)
            )
        }
        .buttonStyle(.plain)
    }

    // MARK: - Hero Stage

    private var stageContainer: some View {
        GeometryReader { stageGeo in
            let pipW = min(max(stageGeo.size.width * 0.25, 86), 132)
            let pipH = min(pipW * 4.0 / 3.0, stageGeo.size.height * 0.34)

            ZStack {
                Color.black

                if activeMode == "live" {
                    liveStageContent(pipW: pipW, pipH: pipH, stageSize: stageGeo.size)
                } else {
                    fileStageContent
                }

                // Floating Status Pill (always above video layers)
                HStack(spacing: 6) {
                    Circle()
                        .fill(statusDotColor)
                        .frame(width: 6, height: 6)
                    Text(currentStatusText)
                        .font(.caption.weight(.medium))
                        .foregroundColor(.white)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(.ultraThinMaterial)
                .clipShape(Capsule())
                .overlay(Capsule().stroke(Color.white.opacity(0.14), lineWidth: 0.8))
                .frame(maxWidth: stageGeo.size.width - 28, maxHeight: .infinity, alignment: .bottom)
                .padding(.bottom, 12)
                .zIndex(6)
            }
            .frame(width: stageGeo.size.width, height: stageGeo.size.height)
            .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 20, style: .continuous)
                    .stroke(Color.white.opacity(0.10), lineWidth: 1)
            )
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    @ViewBuilder
    private func liveStageContent(pipW: CGFloat, pipH: CGFloat, stageSize: CGSize) -> some View {
        ZStack {
            RemoteVideoRepresentable(view: controller.remoteVideoView, containerSize: stageSize)
                .opacity(controller.isLocalModeActive ? 0 : 1)
            LocalOutputRepresentable(view: controller.localOutputView, containerSize: stageSize)
                .opacity(controller.isLocalModeActive ? 1 : 0)
        }
            .frame(
                width: isRemoteBig ? nil : pipW,
                height: isRemoteBig ? nil : pipH
            )
            .frame(
                maxWidth: isRemoteBig ? .infinity : nil,
                maxHeight: isRemoteBig ? .infinity : nil
            )
            .clipShape(RoundedRectangle(cornerRadius: isRemoteBig ? 0 : 14, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .stroke(isRemoteBig ? Color.clear : Color.white.opacity(0.45), lineWidth: 1.5)
            )
            .shadow(color: isRemoteBig ? .clear : .black.opacity(0.45), radius: 8, y: 4)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: isRemoteBig ? .center : .topTrailing)
            .padding(isRemoteBig ? 0 : 12)
            .zIndex(isRemoteBig ? 1 : 3)
            .onTapGesture {
                if !isRemoteBig {
                    withAnimation(.easeInOut(duration: 0.2)) { isRemoteBig = true }
                }
            }

        if !controller.isRunning && isRemoteBig {
            emptyStateCard(
                icon: "video.badge.waveform",
                message: L10n.tr("live_empty", lang: appLang)
            )
            .zIndex(2)
        }

        CameraPreviewRepresentable(
            session: controller.cameraBridge.session,
            containerSize: stageSize,
            onOrientationChange: { [weak controller] iface in
                controller?.cameraBridge.updateInterfaceOrientation(iface)
            }
        )
            .frame(
                width: isRemoteBig ? pipW : nil,
                height: isRemoteBig ? pipH : nil
            )
            .frame(
                maxWidth: isRemoteBig ? nil : .infinity,
                maxHeight: isRemoteBig ? nil : .infinity
            )
            .clipShape(RoundedRectangle(cornerRadius: isRemoteBig ? 14 : 0, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .stroke(isRemoteBig ? Color.white.opacity(0.45) : Color.clear, lineWidth: 1.5)
            )
            .shadow(color: isRemoteBig ? .black.opacity(0.45) : .clear, radius: 8, y: 4)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: isRemoteBig ? .topTrailing : .center)
            .padding(isRemoteBig ? 12 : 0)
            .zIndex(isRemoteBig ? 3 : 1)
            .onTapGesture {
                if isRemoteBig {
                    withAnimation(.easeInOut(duration: 0.2)) { isRemoteBig = false }
                }
            }

        // Top-leading floating controls: Flip camera + REC badge
        HStack(spacing: 8) {
            Button {
                controller.cameraBridge.flipCamera()
            } label: {
                Image(systemName: "arrow.triangle.2.circlepath.camera.fill")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundColor(.white)
                    .frame(width: 40, height: 40)
                    .background(.ultraThinMaterial)
                    .clipShape(Circle())
                    .overlay(Circle().stroke(Color.white.opacity(0.18), lineWidth: 1))
            }
            .accessibilityLabel(L10n.tr("flip_cam", lang: appLang))

            if controller.isRecording {
                HStack(spacing: 5) {
                    Circle()
                        .fill(Color.red)
                        .frame(width: 8, height: 8)
                    Text("REC")
                        .font(.caption2.weight(.bold))
                        .foregroundColor(.white)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(Color.black.opacity(0.6))
                .clipShape(Capsule())
                .overlay(Capsule().stroke(Color.red.opacity(0.6), lineWidth: 1))
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(12)
        .zIndex(5)
    }

    @ViewBuilder
    private var fileStageContent: some View {
        if let outURL = outputFileURL, activeMode == "image",
           let uiImg = UIImage(contentsOfFile: outURL.path) {
            imageStageView(uiImg: uiImg)
        } else if let player = outputPlayer, activeMode == "video" {
            VideoPlayer(player: player)
        } else if activeMode == "video", let tPlayer = targetVideoPlayer {
            VideoPlayer(player: tPlayer)
        } else if activeMode == "image", let tData = targetData,
                  let tImg = UIImage(data: tData) {
            imageStageView(uiImg: tImg)
        } else {
            emptyStateCard(
                icon: activeMode == "image" ? "photo.stack" : "film.stack",
                message: jobStatusText.isEmpty ? L10n.tr("file_empty", lang: appLang) : jobStatusText
            )
        }
    }

    private func imageStageView(uiImg: UIImage) -> some View {
        GeometryReader { geo in
            ZStack {
                if !fillImageStage {
                    Image(uiImage: uiImg)
                        .resizable()
                        .scaledToFill()
                        .frame(width: geo.size.width, height: geo.size.height)
                        .blur(radius: 26)
                        .opacity(0.45)
                        .clipped()
                }
                Image(uiImage: uiImg)
                    .resizable()
                    .aspectRatio(contentMode: fillImageStage ? .fill : .fit)
                    .frame(width: geo.size.width, height: geo.size.height)
                    .clipped()
            }
            .overlay(alignment: .topTrailing) {
                Button {
                    withAnimation(.easeInOut(duration: 0.18)) {
                        fillImageStage.toggle()
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: fillImageStage ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right")
                            .font(.system(size: 11, weight: .semibold))
                        Text(L10n.tr(fillImageStage ? "fit_mode" : "fill_mode", lang: appLang))
                            .font(.caption2.weight(.semibold))
                    }
                    .foregroundColor(.white)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(Color.black.opacity(0.55))
                    .clipShape(Capsule())
                    .overlay(Capsule().stroke(Color.white.opacity(0.18), lineWidth: 1))
                }
                .padding(12)
            }
        }
    }

    private func emptyStateCard(icon: String, message: String) -> some View {
        VStack(spacing: 10) {
            Image(systemName: icon)
                .font(.system(size: 28, weight: .light))
                .foregroundColor(.white.opacity(0.75))
            Text(message)
                .font(.subheadline)
                .foregroundColor(.white.opacity(0.8))
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.horizontal, 22)
        .padding(.vertical, 18)
        .background(.ultraThinMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .stroke(Color.white.opacity(0.12), lineWidth: 1)
        )
        .padding(.horizontal, 28)
    }

    // MARK: - Portrait Studio Dock (2-Tier, Multi-Device Safe)

    private func portraitDock(isCompact: Bool) -> some View {
        VStack(spacing: isCompact ? 8 : 12) {
            mediaSelectionRow(isCompact: isCompact, showFileContext: false)

            if activeMode == "live" && (controller.isRunning || controller.recordedURL != nil) {
                liveSecondaryControls
            } else if activeMode != "live" {
                fileSecondaryControls
            }

            quickOptionsRow

            primaryActionButton
        }
        .padding(.horizontal, 16)
        .padding(.top, 14)
        .padding(.bottom, 10)
        .background(
            dockSurface
                .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
                .ignoresSafeArea(edges: .bottom)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 24, style: .continuous)
                .stroke(Color.white.opacity(0.07), lineWidth: 1)
                .ignoresSafeArea(edges: .bottom)
        )
    }

    private func mediaSelectionRow(isCompact: Bool, showFileContext: Bool = true) -> some View {
        HStack(spacing: isCompact ? 8 : 10) {
            // Source Portrait Picker (supports 1-6 multi-source fusion)
            PhotosPicker(selection: $selectedItems, maxSelectionCount: 6, matching: .images) {
                HStack(spacing: 8) {
                    if let img = sourceImage {
                        Image(uiImage: img)
                            .resizable()
                            .scaledToFill()
                            .frame(width: 32, height: 32)
                            .clipShape(Circle())
                            .overlay(Circle().stroke(Color.blue.opacity(0.8), lineWidth: 1.5))
                    } else {
                        Image(systemName: "person.crop.circle.badge.plus")
                            .font(.system(size: 20))
                            .foregroundColor(.blue)
                            .frame(width: 32, height: 32)
                    }
                    Text(
                        sourceImages.count > 1
                            ? "\(L10n.tr("source_portrait", lang: appLang)) (\(sourceImages.count)x)"
                            : L10n.tr("source_portrait", lang: appLang)
                    )
                        .font(.subheadline.weight(.medium))
                        .foregroundColor(.white)
                        .lineLimit(1)
                        .minimumScaleFactor(0.85)
                }
                .padding(.horizontal, 10)
                .frame(height: 44)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(cardSurface)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .stroke(Color.white.opacity(0.08), lineWidth: 1)
                )
            }

            // Presets Gallery Button
            Button {
                showSourcePickerSheet = true
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "photo.on.rectangle.angled")
                        .font(.system(size: 14, weight: .semibold))
                    Text(L10n.tr("presets_btn", lang: appLang))
                        .font(.subheadline.weight(.medium))
                        .lineLimit(1)
                        .minimumScaleFactor(0.85)
                }
                .foregroundColor(.white.opacity(0.92))
                .padding(.horizontal, 12)
                .frame(height: 44)
                .background(cardSurface)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .stroke(Color.white.opacity(0.08), lineWidth: 1)
                )
            }

            // Target Picker / Share in File Modes (inline on portrait, compact)
            if showFileContext && activeMode != "live" {
                fileContextActionButton
            }
        }
    }

    @ViewBuilder
    private var fileContextActionButton: some View {
        HStack(spacing: 8) {
            let hasTarget = activeMode == "video" ? (targetVideoURL != nil) : (targetData != nil)
            PhotosPicker(
                selection: $targetItem,
                matching: activeMode == "image" ? .images : .videos
            ) {
                HStack(spacing: 5) {
                    Image(systemName: hasTarget ? "checkmark.circle.fill" : "plus.square.on.square")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundColor(hasTarget ? .green : .white.opacity(0.9))
                    Text(L10n.tr("pick_target", lang: appLang))
                        .font(.subheadline.weight(.medium))
                        .foregroundColor(.white.opacity(0.92))
                        .lineLimit(1)
                        .minimumScaleFactor(0.85)
                }
                .padding(.horizontal, 10)
                .frame(height: 44)
                .background(cardSurface)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .stroke(Color.white.opacity(0.08), lineWidth: 1)
                )
            }

            if let outURL = outputFileURL {
                ShareLink(item: outURL) {
                    HStack(spacing: 5) {
                        Image(systemName: "square.and.arrow.up")
                            .font(.system(size: 14, weight: .semibold))
                        Text(L10n.tr("share", lang: appLang))
                            .font(.subheadline.weight(.medium))
                            .lineLimit(1)
                    }
                    .foregroundColor(.white)
                    .padding(.horizontal, 10)
                    .frame(height: 44)
                    .background(Color.green.opacity(0.28))
                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .stroke(Color.green.opacity(0.55), lineWidth: 1)
                    )
                }
            }
        }
    }

    private var fileSecondaryControls: some View {
        fileContextActionButton
            .frame(maxWidth: .infinity)
    }

    private var liveSecondaryControls: some View {
        HStack(spacing: 10) {
            if controller.isRunning {
                Button {
                    controller.togglePause()
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: controller.isPaused ? "play.fill" : "pause.fill")
                            .font(.system(size: 13, weight: .semibold))
                        Text(L10n.tr(controller.isPaused ? "resume" : "pause", lang: appLang))
                            .font(.subheadline.weight(.medium))
                            .lineLimit(1)
                    }
                    .foregroundColor(.white)
                    .frame(maxWidth: .infinity)
                    .frame(height: 40)
                    .background(cardSurface)
                    .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                }

                Button {
                    if controller.isRecording { controller.stopRecording() } else { controller.startRecording() }
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: controller.isRecording ? "stop.circle.fill" : "record.circle")
                            .font(.system(size: 14, weight: .semibold))
                        Text(L10n.tr(controller.isRecording ? "stop_rec" : "record", lang: appLang))
                            .font(.subheadline.weight(.medium))
                            .lineLimit(1)
                    }
                    .foregroundColor(controller.isRecording ? .red : .white)
                    .frame(maxWidth: .infinity)
                    .frame(height: 40)
                    .background(controller.isRecording ? Color.red.opacity(0.18) : cardSurface)
                    .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 11, style: .continuous)
                            .stroke(controller.isRecording ? Color.red.opacity(0.5) : Color.clear, lineWidth: 1)
                    )
                }
            }

            if let recURL = controller.recordedURL {
                ShareLink(item: recURL) {
                    HStack(spacing: 6) {
                        Image(systemName: "square.and.arrow.up")
                            .font(.system(size: 13, weight: .semibold))
                        Text(L10n.tr("share", lang: appLang))
                            .font(.subheadline.weight(.medium))
                            .lineLimit(1)
                    }
                    .foregroundColor(.white)
                    .frame(maxWidth: .infinity)
                    .frame(height: 40)
                    .background(Color.green.opacity(0.25))
                    .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                }
            }
        }
    }

    private var quickOptionsRow: some View {
        let isLocalSelected = LocalModelManager.supportsOnDeviceSwap && liveEngine == "local"
        return HStack(spacing: 8) {
            Button {
                mouthMask.toggle()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: mouthMask ? "checkmark.circle.fill" : "circle")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundColor(mouthMask ? .blue : .white.opacity(0.5))
                    Text(L10n.tr("mouth_mask", lang: appLang))
                        .font(.caption.weight(.medium))
                        .foregroundColor(.white.opacity(0.92))
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                }
                .padding(.horizontal, 10)
                .frame(maxWidth: .infinity, minHeight: 34)
                .background(mouthMask ? Color.blue.opacity(0.18) : cardSurface)
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(mouthMask ? Color.blue.opacity(0.55) : Color.white.opacity(0.08), lineWidth: 1)
                )
            }

            Button {
                manyFaces.toggle()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: manyFaces ? "checkmark.circle.fill" : "circle")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundColor(manyFaces ? .blue : .white.opacity(0.5))
                    Text(L10n.tr("many_faces", lang: appLang))
                        .font(.caption.weight(.medium))
                        .foregroundColor(.white.opacity(isLocalSelected ? 0.45 : 0.92))
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                }
                .padding(.horizontal, 10)
                .frame(maxWidth: .infinity, minHeight: 34)
                .background(manyFaces ? Color.blue.opacity(0.18) : cardSurface)
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(manyFaces ? Color.blue.opacity(0.55) : Color.white.opacity(0.08), lineWidth: 1)
                )
            }
            .disabled(isLocalSelected)
        }
    }

    private var primaryActionButton: some View {
        let isStop = (activeMode == "live" && (controller.isRunning || controller.isNegotiating))
            || (activeMode != "live" && (activeJobTask != nil || activeJobId != nil))
        let iconName = isStop ? "stop.fill" : (activeMode == "live" ? "play.fill" : "wand.and.stars")
        return Button {
            handlePrimaryTap()
        } label: {
            HStack(spacing: 8) {
                Image(systemName: iconName)
                    .font(.system(size: 15, weight: .bold))
                Text(primaryButtonTitle)
                    .font(.headline.weight(.semibold))
                    .lineLimit(1)
            }
            .foregroundColor(.white)
            .frame(maxWidth: .infinity)
            .frame(height: 50)
            .background(
                Group {
                    if isStop {
                        Color.red
                    } else {
                        LinearGradient(
                            colors: [Color(red: 0.22, green: 0.49, blue: 1.0), Color(red: 0.36, green: 0.35, blue: 0.96)],
                            startPoint: .leading,
                            endPoint: .trailing
                        )
                    }
                }
            )
            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            .shadow(color: (isStop ? Color.red : Color.blue).opacity(0.32), radius: 10, y: 4)
        }
        .buttonStyle(.plain)
    }

    // MARK: - Helpers & Business Logic

    private var currentStatusText: String {
        if activeMode == "live" {
            return controller.statusText
        }
        return jobStatusText.isEmpty ? L10n.tr("ready", lang: appLang) : jobStatusText
    }

    private var statusDotColor: Color {
        if activeMode == "live" {
            if controller.isRunning {
                return controller.isPaused ? .orange : .green
            }
            return .gray
        }
        if outputFileURL != nil { return .green }
        if !jobStatusText.isEmpty { return .orange }
        return .gray
    }

    private var primaryButtonTitle: String {
        if activeMode == "live" {
            return L10n.tr((controller.isRunning || controller.isNegotiating) ? "stop" : "start_swap", lang: appLang)
        }
        if activeJobTask != nil || activeJobId != nil {
            return L10n.tr("cancel", lang: appLang)
        }
        return L10n.tr("start_generate", lang: appLang)
    }

    private func handlePrimaryTap() {
        if activeMode == "live" && (controller.isRunning || controller.isNegotiating) {
            controller.stopSession()
            return
        }
        if activeMode != "live" && (activeJobTask != nil || activeJobId != nil) {
            cancelFileJob()
            return
        }
        if rightsAck && consentAck {
            executePrimary()
        } else {
            showConsentAlert = true
        }
    }

    private func executePrimary() {
        if activeMode == "live" {
            if !sourceImages.isEmpty {
                controller.startSession(serverURL: serverURL, token: apiToken, sourceImages: sourceImages)
            }
        } else {
            runFileJob()
        }
    }

    private func loadPresetDemo() {
        loadDefaultPresetsIfNeeded(force: true)
    }

    private func loadDefaultPresetsIfNeeded(force: Bool = false) {
        let base = serverURL.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        Task {
            if let listURL = URL(string: "\(base)/v1/presets"),
               let (listData, _) = try? await URLSession.shared.data(from: listURL),
               let obj = try? JSONSerialization.jsonObject(with: listData) as? [String: Any] {
                let pool = (obj["presets"] as? [[String: Any]]) ?? (obj["sources"] as? [[String: Any]]) ?? []
                let names = pool.compactMap { $0["name"] as? String }
                if !names.isEmpty {
                    presetSources = names
                    presetTargets = names
                }
                var thumbs = presetThumbnails
                for item in pool {
                    guard let name = item["name"] as? String,
                          thumbs[name] == nil,
                          let thumbStr = item["thumb"] as? String,
                          let range = thumbStr.range(of: "base64,") else { continue }
                    let b64 = String(thumbStr[range.upperBound...])
                    if let raw = Data(base64Encoded: b64), let img = UIImage(data: raw) {
                        thumbs[name] = img
                    }
                }
                presetThumbnails = thumbs
                if let defSrc = (obj["default_source"] as? [String: Any])?["name"] as? String {
                    presetSources = [defSrc] + presetSources.filter { $0 != defSrc }
                }
                if let defTgt = (obj["default_target"] as? [String: Any])?["name"] as? String {
                    presetTargets = [defTgt] + presetTargets.filter { $0 != defTgt }
                }
            }
            if (force || sourceImages.isEmpty), let sName = presetSources.first,
               let sURL = URL(string: "\(base)/v1/presets/\(sName)"),
               let (sData, _) = try? await URLSession.shared.data(from: sURL),
               let img = UIImage(data: sData) {
                selectedItems = []
                sourceImages = [img]
                if force && controller.isRunning {
                    controller.hotSwapSources([img])
                }
            }
            if activeMode != "video" && (force || targetData == nil), let tName = presetTargets.first,
               let tURL = URL(string: "\(base)/v1/presets/\(tName)"),
               let (tData, _) = try? await URLSession.shared.data(from: tURL) {
                targetData = tData
            }
        }
    }

    private func cancelFileJob() {
        let wasActive = activeJobTask != nil || activeJobId != nil
        jobEpoch += 1
        activeJobTask?.cancel()
        activeJobTask = nil
        if let jid = activeJobId, let url = URL(string: serverURL) {
            activeJobId = nil
            let api = ApiClient(baseURL: url, apiToken: apiToken)
            Task { await api.cancelJob(jobId: jid) }
        }
        if wasActive {
            jobStatusText = L10n.tr("cancel", lang: appLang)
        }
    }

    private func runFileJob() {
        guard activeJobTask == nil else { return }
        jobEpoch += 1
        let epoch = jobEpoch
        guard let url = URL(string: serverURL) else {
            jobStatusText = L10n.fmt("error_fmt", L10n.tr("invalid_url", lang: appLang), lang: appLang)
            return
        }
        let srcJpegs = sourceImages.prefix(6).compactMap {
            $0.resizedJpegData(maxDimension: 1280, compressionQuality: 0.88)
        }
        guard !srcJpegs.isEmpty else {
            jobStatusText = L10n.tr("source_portrait", lang: appLang)
            return
        }
        let isVideo = activeMode == "video"
        let uploadData: Data?
        let uploadFileURL: URL?
        let uploadFilename: String
        let uploadMime: String
        if isVideo {
            guard let vURL = targetVideoURL else {
                jobStatusText = L10n.tr("pick_target", lang: appLang)
                return
            }
            let ext = vURL.pathExtension.lowercased()
            uploadData = nil
            uploadFileURL = vURL
            uploadFilename = ext.isEmpty ? "target.mp4" : "target.\(ext)"
            uploadMime = ext == "mov" ? "video/quicktime" : "video/mp4"
        } else {
            guard let tgtData = targetData else {
                jobStatusText = L10n.tr("pick_target", lang: appLang)
                return
            }
            uploadData = tgtData
            uploadFileURL = nil
            uploadFilename = "target.jpg"
            uploadMime = "image/jpeg"
        }
        let api = ApiClient(baseURL: url, apiToken: apiToken)
        outputPlayer?.pause()
        outputPlayer = nil
        if let oldOut = outputFileURL {
            try? FileManager.default.removeItem(at: oldOut)
            outputFileURL = nil
        }
        jobStatusText = L10n.tr("uploading", lang: appLang)
        activeJobTask = Task {
            defer {
                if epoch == jobEpoch {
                    activeJobTask = nil
                    activeJobId = nil
                }
            }
            do {
                let src = try await api.uploadSources(jpegList: srcJpegs)
                try Task.checkCancellation()
                let tgt: TargetAssetResponse
                if let fileURL = uploadFileURL {
                    tgt = try await api.uploadTarget(
                        fileURL: fileURL,
                        filename: uploadFilename,
                        mimeType: uploadMime
                    )
                } else {
                    tgt = try await api.uploadTarget(
                        data: uploadData!,
                        filename: uploadFilename,
                        mimeType: uploadMime
                    )
                }
                try Task.checkCancellation()
                var job = try await api.createJob(sourceAssetId: src.asset_id, targetAssetId: tgt.target_asset_id)
                if Task.isCancelled || epoch != jobEpoch {
                    await api.cancelJob(jobId: job.job_id)
                    return
                }
                activeJobId = job.job_id
                while job.state == "QUEUED" || job.state == "PROCESSING" {
                    try Task.checkCancellation()
                    jobStatusText = L10n.fmt("processing_pct", Int(job.progress * 100), lang: appLang)
                    try await Task.sleep(nanoseconds: 500_000_000)
                    job = try await api.getJob(jobId: job.job_id)
                }
                if job.state == "COMPLETED" {
                    let ext = isVideo ? "mp4" : "png"
                    let df = DateFormatter()
                    df.locale = Locale(identifier: "en_US_POSIX")
                    df.calendar = Calendar(identifier: .gregorian)
                    df.dateFormat = "yyyyMMdd_HHmmss"
                    let ts = df.string(from: Date())
                    let outURL = FileManager.default.temporaryDirectory.appendingPathComponent("visageweave_\(ts)_\(job.job_id.prefix(6)).\(ext)")
                    try await api.downloadJobOutput(jobId: job.job_id, to: outURL)
                    guard epoch == jobEpoch else {
                        try? FileManager.default.removeItem(at: outURL)
                        return
                    }
                    outputFileURL = outURL
                    if isVideo {
                        outputPlayer = AVPlayer(url: outURL)
                    }
                    jobStatusText = L10n.tr("completed", lang: appLang)
                } else if epoch == jobEpoch {
                    jobStatusText = L10n.fmt("failed_fmt", job.error_message ?? job.state, lang: appLang)
                }
            } catch is CancellationError {
                if epoch == jobEpoch {
                    jobStatusText = L10n.tr("cancel", lang: appLang)
                }
            } catch {
                if epoch == jobEpoch {
                    jobStatusText = L10n.fmt("error_fmt", error.localizedDescription, lang: appLang)
                }
            }
        }
    }

    // MARK: - Preset Source Picker Sheet

    private var sourcePickerSheet: some View {
        let base = serverURL.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let columns = [GridItem(.adaptive(minimum: 92), spacing: 12)]
        return NavigationStack {
            ScrollView {
                LazyVGrid(columns: columns, spacing: 12) {
                    ForEach(presetSources, id: \.self) { name in
                        presetSourceButton(name: name, base: base)
                    }
                }
                .padding()
            }
            .background(studioBg)
            .navigationTitle(L10n.tr("presets_btn", lang: appLang))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button(L10n.tr("done", lang: appLang)) { showSourcePickerSheet = false }
                }
            }
        }
        .preferredColorScheme(.dark)
    }

    private func presetSourceButton(name: String, base: String) -> some View {
        let presetURL = URL(string: "\(base)/v1/presets/\(name)")
        return Button {
            selectPresetSource(url: presetURL)
        } label: {
            Group {
                if let thumbImg = presetThumbnails[name] {
                    Image(uiImage: thumbImg)
                        .resizable()
                        .scaledToFill()
                } else {
                    cardSurface
                        .overlay(
                            Image(systemName: "person.fill")
                                .foregroundColor(.white.opacity(0.25))
                        )
                }
            }
            .frame(height: 96)
            .frame(maxWidth: .infinity)
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .stroke(Color.white.opacity(0.1), lineWidth: 1)
            )
        }
    }

    private func selectPresetSource(url: URL?) {
        Task {
            if let url,
               let (data, _) = try? await URLSession.shared.data(from: url),
               let img = UIImage(data: data) {
                selectedItems = []
                sourceImages = [img]
                if let oldOut = outputFileURL {
                    try? FileManager.default.removeItem(at: oldOut)
                    outputFileURL = nil
                }
                jobStatusText = ""
                if activeMode == "live" { controller.hotSwapSources([img]) }
            }
            showSourcePickerSheet = false
        }
    }
}
