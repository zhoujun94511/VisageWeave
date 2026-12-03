import AVFoundation
import Foundation
import SwiftUI
import UIKit
import WebRTC

extension UIImage {
    func resizedJpegData(maxDimension: CGFloat = 1280, compressionQuality: CGFloat = 0.88) -> Data? {
        let w = size.width
        let h = size.height
        let maxSide = max(w, h)
        if maxSide <= maxDimension || maxSide <= 0 {
            return jpegData(compressionQuality: compressionQuality)
        }
        let scale = maxDimension / maxSide
        let targetSize = CGSize(width: floor(w * scale), height: floor(h * scale))
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: targetSize, format: format)
        let scaled = renderer.image { _ in
            draw(in: CGRect(origin: .zero, size: targetSize))
        }
        return scaled.jpegData(compressionQuality: compressionQuality)
    }
}

final class LocalOutputLayerView: UIView {
    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .black
        clipsToBounds = true
        layer.contentsGravity = .resizeAspectFill
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    func render(_ cgImage: CGImage?) {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        layer.contents = cgImage
        CATransaction.commit()
    }
}

@MainActor
final class WebRTCController: NSObject, ObservableObject {
    @Published var statusText: String = L10n.tr("status_idle")
    @Published var errorText: String? = nil
    @Published var isRunning: Bool = false
    @Published var isNegotiating: Bool = false
    @Published var isPaused: Bool = false
    @Published var isRecording: Bool = false
    @Published var recordedURL: URL? = nil
    @Published var isLocalModeActive: Bool = false

    let cameraBridge = CameraCaptureBridge()
    let remoteVideoView = RTCMTLVideoView()
    let localOutputView = LocalOutputLayerView()

    private let factory: RTCPeerConnectionFactory
    private let localEngine = LocalCoreMLSwapEngine()
    private let localInferQueue = DispatchQueue(label: "org.visageweave.ios.coreml.infer", qos: .userInteractive)
    private let localBusyLock = NSLock()
    private var localFrameBusy = false
    private var localPausedFlag = false
    private var localRecorderRef: IOSMp4VideoRecorder?
    private var peerConnection: RTCPeerConnection?
    private var localVideoSource: RTCVideoSource?
    private var localCapturer: RTCVideoCapturer?
    private var localVideoTrack: RTCVideoTrack?
    private var remoteTrack: RTCVideoTrack?
    private var apiClient: ApiClient?
    private var sessionId: String?
    private var sessionToken: String?
    private var startTask: Task<Void, Never>?
    private var sessionEpoch: Int = 0
    private var mp4Recorder: IOSMp4VideoRecorder?

    override init() {
        RTCInitializeSSL()
        let encoderFactory = RTCDefaultVideoEncoderFactory()
        let decoderFactory = RTCDefaultVideoDecoderFactory()
        self.factory = RTCPeerConnectionFactory(encoderFactory: encoderFactory, decoderFactory: decoderFactory)
        super.init()
        remoteVideoView.videoContentMode = .scaleAspectFill
        remoteVideoView.clipsToBounds = true
    }

    func requestCameraAndStart() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            cameraBridge.start()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                Task { @MainActor in
                    if granted {
                        self?.cameraBridge.start()
                    } else {
                        self?.errorText = L10n.tr("cam_denied")
                    }
                }
            }
        default:
            errorText = L10n.tr("cam_denied_settings")
        }
    }

    func startSession(serverURL: String, token: String, sourceImage: UIImage) {
        startSession(serverURL: serverURL, token: token, sourceImages: [sourceImage])
    }

    func startSession(serverURL: String, token: String, sourceImages: [UIImage]) {
        let jpegs = sourceImages.prefix(6).compactMap {
            $0.resizedJpegData(maxDimension: 1280, compressionQuality: 0.88)
        }
        guard let url = URL(string: serverURL), !jpegs.isEmpty else {
            errorText = L10n.tr("invalid_url_or_src")
            statusText = errorText ?? L10n.tr("status_stopped")
            return
        }
        // Clean up any prior in-flight or active session so we never leak server slots (429)
        if sessionId != nil || peerConnection != nil || isNegotiating || isRunning {
            stopSession(keepStatus: true)
        }
        if LocalModelManager.supportsOnDeviceSwap && UserDefaults.standard.string(forKey: "vw_live_engine") == "local" {
            lastEngineWasLocal = true
            startLocalCoreMLSession(url: url, token: token, jpegs: jpegs)
            return
        }
        lastEngineWasLocal = false
        errorText = nil
        isNegotiating = true
        statusText = L10n.tr("status_negotiating")
        let api = ApiClient(baseURL: url, apiToken: token)
        self.apiClient = api

        sessionEpoch += 1
        let epoch = sessionEpoch
        startTask?.cancel()
        startTask = Task {
            do {
                let up = try await api.uploadSources(jpegList: jpegs)
                if Task.isCancelled || epoch != self.sessionEpoch { return }
                let ses = try await api.createSession(assetId: up.asset_id)
                if Task.isCancelled || epoch != self.sessionEpoch {
                    await api.deleteSession(sessionId: ses.session_id, sessionToken: ses.session_token)
                    return
                }
                self.sessionId = ses.session_id
                self.sessionToken = ses.session_token

                let config = RTCConfiguration()
                let host = url.host ?? ""
                let isLocalLAN = host == "localhost"
                    || host.hasPrefix("127.")
                    || host.hasPrefix("192.168.")
                    || host.hasPrefix("10.")
                    || host.hasPrefix("172.")
                config.iceServers = isLocalLAN ? [] : [RTCIceServer(urlStrings: ["stun:stun.l.google.com:19302"])]
                let constraints = RTCMediaConstraints(mandatoryConstraints: nil, optionalConstraints: nil)
                guard let pc = factory.peerConnection(with: config, constraints: constraints, delegate: self) else {
                    throw NSError(domain: "VisageWeave", code: 10, userInfo: [NSLocalizedDescriptionKey: "Failed to create PeerConnection"])
                }
                self.peerConnection = pc

                let videoSource = factory.videoSource()
                let capturer = RTCVideoCapturer(delegate: videoSource)
                self.localVideoSource = videoSource
                self.localCapturer = capturer
                cameraBridge.attach(videoSource: videoSource, capturer: capturer)
                let localTrack = factory.videoTrack(with: videoSource, trackId: "vw-ios-cam")
                self.localVideoTrack = localTrack
                pc.add(localTrack, streamIds: ["vw-stream"])

                let offer = try await pc.offer(for: RTCMediaConstraints(mandatoryConstraints: ["OfferToReceiveVideo": "true"], optionalConstraints: nil))
                try await pc.setLocalDescription(offer)
                let ans = try await api.sendOffer(sessionId: ses.session_id, sessionToken: ses.session_token, sdp: offer.sdp)
                if Task.isCancelled || epoch != self.sessionEpoch { return }
                try await pc.setRemoteDescription(RTCSessionDescription(type: .answer, sdp: ans.sdp))

                self.isNegotiating = false
                self.isRunning = true
                self.statusText = "\(L10n.tr("status_running")) (\(ses.active_backend))"
            } catch {
                if !Task.isCancelled && epoch == self.sessionEpoch {
                    let msg = error.localizedDescription
                    self.errorText = msg
                    self.stopSession(keepStatus: true)
                    self.statusText = L10n.fmt("error_fmt", msg)
                }
            }
        }
    }

    private func startLocalCoreMLSession(url: URL, token: String, jpegs: [Data]) {
        let mgr = LocalModelManager.shared
        mgr.refreshReadyState()
        guard mgr.modelsReady else {
            let msg = L10n.tr("local_models_missing")
            errorText = msg
            statusText = msg
            return
        }
        errorText = nil
        isNegotiating = true
        isLocalModeActive = true
        statusText = L10n.tr("local_loading")
        let api = ApiClient(baseURL: url, apiToken: token)
        self.apiClient = api
        sessionEpoch += 1
        let epoch = sessionEpoch
        let detURL = mgr.modelURL(name: LocalModelManager.detectorModelName)
        let swapURL = mgr.modelURL(name: LocalModelManager.swapperModelName)

        startTask?.cancel()
        startTask = Task {
            do {
                let up = try await api.uploadSources(jpegList: jpegs)
                if Task.isCancelled || epoch != self.sessionEpoch { return }
                let emb = try await api.fetchSourceEmbedding(assetId: up.asset_id, faceIndex: up.selected_face_index ?? 0)
                if Task.isCancelled || epoch != self.sessionEpoch { return }

                let engine = self.localEngine
                try await Task.detached(priority: .userInitiated) {
                    if !engine.isLoaded {
                        try engine.loadModels(detectorURL: detURL, swapperURL: swapURL)
                    }
                    try engine.setSourceEmbedding(emb)
                }.value
                if Task.isCancelled || epoch != self.sessionEpoch {
                    engine.unload()
                    return
                }

                self.localBusyLock.lock()
                self.localPausedFlag = false
                self.localBusyLock.unlock()
                var fpsCount = 0
                var swappedCount = 0
                var fpsT0 = CFAbsoluteTimeGetCurrent()
                self.cameraBridge.setLocalFrameHandler { [weak self] pb in
                    guard let self else { return }
                    self.localBusyLock.lock()
                    if self.localFrameBusy || self.localPausedFlag {
                        self.localBusyLock.unlock()
                        return
                    }
                    self.localFrameBusy = true
                    self.localBusyLock.unlock()

                    self.localInferQueue.async { [weak self] in
                        guard let self else { return }
                        defer {
                            self.localBusyLock.lock()
                            self.localFrameBusy = false
                            self.localBusyLock.unlock()
                        }
                        if let res = self.localEngine.processFrame(pb) {
                            self.localBusyLock.lock()
                            let rec = self.localRecorderRef
                            self.localBusyLock.unlock()
                            if let rec {
                                rec.appendCGImage(res.image, timestampNs: Int64(DispatchTime.now().uptimeNanoseconds))
                            }
                            fpsCount += 1
                            if res.swapped { swappedCount += 1 }
                            let now = CFAbsoluteTimeGetCurrent()
                            let dt = now - fpsT0
                            var statusUpdate: String? = nil
                            if dt >= 1.0 {
                                let fps = Double(fpsCount) / dt
                                let swapRate = fpsCount > 0 ? Double(swappedCount) * 100.0 / Double(fpsCount) : 0.0
                                statusUpdate = String(format: "CoreML · %.1f FPS · %.1fms", fps, res.ms)
                                print(String(format: "[VW-METRICS] platform=ios mode=local model=hyperswap_1a_256 accel=CoreML fps=%.1f swap_rate=%.1f%% infer_ms=%.1f frames=%d", fps, swapRate, res.ms, fpsCount))
                                fpsCount = 0
                                swappedCount = 0
                                fpsT0 = now
                            }
                            DispatchQueue.main.async { [weak self] in
                                guard let self, self.isLocalModeActive, self.sessionEpoch == epoch else { return }
                                self.localOutputView.render(res.image)
                                if let s = statusUpdate {
                                    self.statusText = s
                                }
                            }
                        }
                    }
                }
                self.isNegotiating = false
                self.isRunning = true
                self.statusText = L10n.tr("engine_local")
            } catch {
                if !Task.isCancelled && epoch == self.sessionEpoch {
                    let msg = error.localizedDescription
                    self.errorText = msg
                    self.stopSession(keepStatus: true)
                    self.statusText = L10n.fmt("error_fmt", msg)
                }
            }
        }
    }

    func hotSwapSource(_ image: UIImage) {
        hotSwapSources([image])
    }

    func hotSwapSources(_ images: [UIImage]) {
        guard isRunning, let api = apiClient else { return }
        let epoch = sessionEpoch
        let jpegs = images.prefix(6).compactMap {
            $0.resizedJpegData(maxDimension: 1280, compressionQuality: 0.88)
        }
        guard !jpegs.isEmpty else { return }
        if isLocalModeActive {
            Task {
                do {
                    let up = try await api.uploadSources(jpegList: jpegs)
                    if epoch != self.sessionEpoch { return }
                    let emb = try await api.fetchSourceEmbedding(assetId: up.asset_id, faceIndex: up.selected_face_index ?? 0)
                    if epoch != self.sessionEpoch { return }
                    let engine = self.localEngine
                    try await Task.detached(priority: .userInitiated) {
                        try engine.setSourceEmbedding(emb)
                    }.value
                } catch {
                    if epoch == self.sessionEpoch {
                        self.errorText = error.localizedDescription
                        self.statusText = "ERROR: \(error.localizedDescription)"
                    }
                }
            }
            return
        }
        guard let sid = sessionId, let stok = sessionToken else { return }
        Task {
            do {
                let up = try await api.uploadSources(jpegList: jpegs)
                if epoch != self.sessionEpoch { return }
                try await api.patchSourceAsset(sessionId: sid, sessionToken: stok, assetId: up.asset_id)
            } catch {
                if epoch == self.sessionEpoch {
                    self.errorText = error.localizedDescription
                    self.statusText = "ERROR: \(error.localizedDescription)"
                }
            }
        }
    }

    func syncLiveSettings() {
        cameraBridge.reconfigureQuality()
        if !isLocalModeActive, let sid = sessionId, let stok = sessionToken, let api = apiClient {
            Task { await api.patchSessionTuning(sessionId: sid, sessionToken: stok) }
        }
    }

    var wantsLocalEngine: Bool {
        LocalModelManager.supportsOnDeviceSwap && UserDefaults.standard.string(forKey: "vw_live_engine") == "local"
    }

    var lastEngineWasLocal: Bool? = nil

    func unloadLocalEngine() {
        if isLocalModeActive {
            stopSession()
        }
        localEngine.unload()
    }

    func refreshIdleStatusLocalization() {
        if !isRunning && !isNegotiating && errorText == nil {
            statusText = L10n.tr("status_idle")
        }
    }

    func togglePause() {
        if isLocalModeActive {
            isPaused.toggle()
            localBusyLock.lock()
            localPausedFlag = isPaused
            localBusyLock.unlock()
            statusText = isPaused ? L10n.tr("status_paused") : L10n.tr("status_running")
            return
        }
        guard let sid = sessionId, let stok = sessionToken, let api = apiClient else { return }
        isPaused.toggle()
        statusText = isPaused ? L10n.tr("status_paused") : L10n.tr("status_running")
        Task { await api.patchPaused(sessionId: sid, sessionToken: stok, paused: isPaused) }
    }

    func stopSession(keepStatus: Bool = false) {
        stopRecording()
        sessionEpoch += 1
        startTask?.cancel()
        startTask = nil
        cameraBridge.detach()
        isLocalModeActive = false
        localBusyLock.lock()
        localPausedFlag = false
        localBusyLock.unlock()
        localOutputView.render(nil)
        localVideoTrack?.isEnabled = false
        localVideoTrack = nil
        localCapturer = nil
        localVideoSource = nil
        remoteTrack?.remove(remoteVideoView)
        remoteTrack = nil
        remoteVideoView.renderFrame(nil)
        peerConnection?.senders.forEach { $0.track?.isEnabled = false }
        peerConnection?.close()
        peerConnection = nil
        isNegotiating = false
        isRunning = false
        isPaused = false
        if !keepStatus {
            statusText = L10n.tr("status_stopped")
        }

        if let sid = sessionId, let stok = sessionToken, let api = apiClient {
            sessionId = nil
            sessionToken = nil
            Task { await api.deleteSession(sessionId: sid, sessionToken: stok) }
        }
    }

    func handleBackground() {
        if isRunning || isNegotiating || sessionId != nil { stopSession() }
        cameraBridge.stop()
        localEngine.unload()
    }

    func startRecording() {
        guard isRunning, !isRecording else { return }
        guard isLocalModeActive || remoteTrack != nil else { return }
        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("visageweave_live_\(Int(Date().timeIntervalSince1970)).mp4")
        try? FileManager.default.removeItem(at: outURL)
        let rec = IOSMp4VideoRecorder(outputURL: outURL)
        mp4Recorder = rec
        recordedURL = nil
        if isLocalModeActive {
            localBusyLock.lock()
            localRecorderRef = rec
            localBusyLock.unlock()
        } else {
            remoteTrack?.add(rec)
        }
        isRecording = true
    }

    func stopRecording() {
        guard isRecording, let rec = mp4Recorder else { return }
        localBusyLock.lock()
        localRecorderRef = nil
        localBusyLock.unlock()
        remoteTrack?.remove(rec)
        mp4Recorder = nil
        isRecording = false
        rec.finish { [weak self] url in
            Task { @MainActor in
                self?.recordedURL = url
            }
        }
    }
}

private final class IOSMp4VideoRecorder: NSObject, RTCVideoRenderer {
    private let outputURL: URL
    private let queue = DispatchQueue(label: "org.visageweave.ios.mp4rec")
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var writerWidth: Int = 0
    private var writerHeight: Int = 0
    private var lastPts: CMTime = .invalid
    private var finished = false

    init(outputURL: URL) {
        self.outputURL = outputURL
        super.init()
    }

    func setSize(_ size: CGSize) {}

    func appendCGImage(_ cgImage: CGImage, timestampNs: Int64) {
        let w = (cgImage.width / 2) * 2
        let h = (cgImage.height / 2) * 2
        guard w >= 2, h >= 2 else { return }
        let ts = CMTime(value: timestampNs, timescale: 1_000_000_000)

        queue.async { [weak self] in
            guard let self = self, !self.finished else { return }
            if self.writer == nil {
                guard let wtr = try? AVAssetWriter(outputURL: self.outputURL, fileType: .mp4) else { return }
                let settings: [String: Any] = [
                    AVVideoCodecKey: AVVideoCodecType.h264,
                    AVVideoWidthKey: w,
                    AVVideoHeightKey: h,
                    AVVideoCompressionPropertiesKey: [
                        AVVideoAverageBitRateKey: 4_000_000,
                    ],
                ]
                let inp = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
                inp.expectsMediaDataInRealTime = true
                let adp = AVAssetWriterInputPixelBufferAdaptor(
                    assetWriterInput: inp,
                    sourcePixelBufferAttributes: [
                        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                        kCVPixelBufferWidthKey as String: w,
                        kCVPixelBufferHeightKey as String: h,
                    ]
                )
                if wtr.canAdd(inp) { wtr.add(inp) }
                guard wtr.startWriting() else { return }
                wtr.startSession(atSourceTime: ts)
                self.writer = wtr
                self.input = inp
                self.adaptor = adp
                self.writerWidth = w
                self.writerHeight = h
            }
            guard let inp = self.input, let adp = self.adaptor, inp.isReadyForMoreMediaData,
                  let pool = adp.pixelBufferPool else { return }
            if self.lastPts.isValid && ts <= self.lastPts { return }
            let dstW = self.writerWidth
            let dstH = self.writerHeight
            guard dstW >= 2, dstH >= 2 else { return }
            var outPB: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &outPB) == kCVReturnSuccess,
                  let pb = outPB else { return }
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            if let base = CVPixelBufferGetBaseAddress(pb) {
                let bytesPerRow = CVPixelBufferGetBytesPerRow(pb)
                let colorSpace = CGColorSpaceCreateDeviceRGB()
                let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
                if let ctx = CGContext(
                    data: base,
                    width: dstW,
                    height: dstH,
                    bitsPerComponent: 8,
                    bytesPerRow: bytesPerRow,
                    space: colorSpace,
                    bitmapInfo: bitmapInfo
                ) {
                    ctx.setFillColor(UIColor.black.cgColor)
                    ctx.fill(CGRect(x: 0, y: 0, width: dstW, height: dstH))
                    let scale = min(CGFloat(dstW) / CGFloat(w), CGFloat(dstH) / CGFloat(h))
                    let drawW = CGFloat(w) * scale
                    let drawH = CGFloat(h) * scale
                    let drawRect = CGRect(
                        x: (CGFloat(dstW) - drawW) * 0.5,
                        y: (CGFloat(dstH) - drawH) * 0.5,
                        width: drawW,
                        height: drawH
                    )
                    ctx.draw(cgImage, in: drawRect)
                    if adp.append(pb, withPresentationTime: ts) {
                        self.lastPts = ts
                    }
                }
            }
        }
    }

    func renderFrame(_ frame: RTCVideoFrame?) {
        guard let frame = frame else { return }
        let ts = CMTime(value: frame.timeStampNs, timescale: 1_000_000_000)
        let rotation = frame.rotation
        let rawPB = (frame.buffer as? RTCCVPixelBuffer)?.pixelBuffer
        let isNV12 = rawPB.map {
            let fmt = CVPixelBufferGetPixelFormatType($0)
            return fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                || fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        } ?? false
        let directPB: CVPixelBuffer? = isNV12 ? rawPB : nil
        let i420Buf: RTCI420BufferProtocol? = directPB == nil ? frame.buffer.toI420() : nil
        let w = directPB.map { CVPixelBufferGetWidth($0) } ?? Int(i420Buf?.width ?? 0)
        let h = directPB.map { CVPixelBufferGetHeight($0) } ?? Int(i420Buf?.height ?? 0)
        guard w >= 2, h >= 2 else { return }

        queue.async { [weak self, frame] in
            let _ = frame
            guard let self = self, !self.finished else { return }
            if self.writer == nil {
                guard let wtr = try? AVAssetWriter(outputURL: self.outputURL, fileType: .mp4) else { return }
                let settings: [String: Any] = [
                    AVVideoCodecKey: AVVideoCodecType.h264,
                    AVVideoWidthKey: w,
                    AVVideoHeightKey: h,
                ]
                let inp = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
                inp.expectsMediaDataInRealTime = true
                switch rotation {
                case ._90:
                    inp.transform = CGAffineTransform(rotationAngle: .pi / 2)
                case ._180:
                    inp.transform = CGAffineTransform(rotationAngle: .pi)
                case ._270:
                    inp.transform = CGAffineTransform(rotationAngle: -.pi / 2)
                default:
                    inp.transform = .identity
                }
                let adp = AVAssetWriterInputPixelBufferAdaptor(
                    assetWriterInput: inp,
                    sourcePixelBufferAttributes: [
                        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                        kCVPixelBufferWidthKey as String: w,
                        kCVPixelBufferHeightKey as String: h,
                    ]
                )
                if wtr.canAdd(inp) { wtr.add(inp) }
                guard wtr.startWriting() else { return }
                wtr.startSession(atSourceTime: ts)
                self.writer = wtr
                self.input = inp
                self.adaptor = adp
            }
            guard let inp = self.input, let adp = self.adaptor, inp.isReadyForMoreMediaData else { return }
            if self.lastPts.isValid && ts <= self.lastPts { return }
            if let pb = directPB {
                if adp.append(pb, withPresentationTime: ts) {
                    self.lastPts = ts
                }
            } else if let i420 = i420Buf, let pool = adp.pixelBufferPool {
                var outPB: CVPixelBuffer?
                guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &outPB) == kCVReturnSuccess,
                      let pb = outPB else { return }
                CVPixelBufferLockBaseAddress(pb, [])
                defer { CVPixelBufferUnlockBaseAddress(pb, []) }
                let dstY = CVPixelBufferGetBaseAddressOfPlane(pb, 0)?.assumingMemoryBound(to: UInt8.self)
                let dstYStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
                let dstUV = CVPixelBufferGetBaseAddressOfPlane(pb, 1)?.assumingMemoryBound(to: UInt8.self)
                let dstUVStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
                if let dstY, let dstUV {
                    let srcY = i420.dataY
                    let srcU = i420.dataU
                    let srcV = i420.dataV
                    let srcYStride = Int(i420.strideY)
                    let srcUStride = Int(i420.strideU)
                    let srcVStride = Int(i420.strideV)
                    let copyW = min(w, CVPixelBufferGetWidth(pb))
                    let copyH = min(h, CVPixelBufferGetHeight(pb))
                    for r in 0..<copyH {
                        memcpy(dstY.advanced(by: r * dstYStride), srcY.advanced(by: r * srcYStride), copyW)
                    }
                    let cW = copyW / 2
                    let cH = copyH / 2
                    for r in 0..<cH {
                        let uvRow = dstUV.advanced(by: r * dstUVStride)
                        let uRow = srcU.advanced(by: r * srcUStride)
                        let vRow = srcV.advanced(by: r * srcVStride)
                        for c in 0..<cW {
                            uvRow[c * 2] = uRow[c]
                            uvRow[c * 2 + 1] = vRow[c]
                        }
                    }
                }
                if adp.append(pb, withPresentationTime: ts) {
                    self.lastPts = ts
                }
            }
        }
    }

    func finish(completion: @escaping (URL?) -> Void) {
        queue.async { [weak self] in
            guard let self = self, !self.finished else {
                completion(nil)
                return
            }
            self.finished = true
            guard let wtr = self.writer else {
                completion(nil)
                return
            }
            self.input?.markAsFinished()
            wtr.finishWriting {
                completion(wtr.status == .completed ? self.outputURL : nil)
            }
        }
    }
}

extension WebRTCController: RTCPeerConnectionDelegate {
    nonisolated func peerConnection(_ peerConnection: RTCPeerConnection, didChange stateChanged: RTCSignalingState) {}
    nonisolated func peerConnection(_ peerConnection: RTCPeerConnection, didAdd stream: RTCMediaStream) {}
    nonisolated func peerConnection(_ peerConnection: RTCPeerConnection, didRemove stream: RTCMediaStream) {}
    nonisolated func peerConnectionShouldNegotiate(_ peerConnection: RTCPeerConnection) {}
    nonisolated func peerConnection(_ peerConnection: RTCPeerConnection, didChange newState: RTCIceConnectionState) {
        if newState == .failed || newState == .disconnected {
            Task { @MainActor in
                guard peerConnection === self.peerConnection else { return }
                self.errorText = "Network / WebRTC disconnected"
                self.statusText = "DISCONNECTED"
                if newState == .failed && (self.isRunning || self.isNegotiating) {
                    self.stopSession()
                }
            }
        }
    }
    nonisolated func peerConnection(_ peerConnection: RTCPeerConnection, didChange newState: RTCIceGatheringState) {}
    nonisolated func peerConnection(_ peerConnection: RTCPeerConnection, didGenerate candidate: RTCIceCandidate) {
        let sdp = candidate.sdp
        let mid = candidate.sdpMid
        let mline = candidate.sdpMLineIndex
        Task { @MainActor in
            guard peerConnection === self.peerConnection,
                  let sid = self.sessionId, let stok = self.sessionToken, let api = self.apiClient else { return }
            await api.sendIce(sessionId: sid, sessionToken: stok, candidate: sdp, sdpMid: mid, sdpMLineIndex: mline)
        }
    }
    nonisolated func peerConnection(_ peerConnection: RTCPeerConnection, didRemove candidates: [RTCIceCandidate]) {}
    nonisolated func peerConnection(_ peerConnection: RTCPeerConnection, didOpen dataChannel: RTCDataChannel) {}

    nonisolated func peerConnection(_ peerConnection: RTCPeerConnection, didAdd rtpReceiver: RTCRtpReceiver, streams mediaStreams: [RTCMediaStream]) {
        guard let track = rtpReceiver.track as? RTCVideoTrack else { return }
        Task { @MainActor in
            guard peerConnection === self.peerConnection else { return }
            self.remoteTrack = track
            track.add(self.remoteVideoView)
        }
    }
}
