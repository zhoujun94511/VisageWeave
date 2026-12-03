import AVFoundation
import Foundation
import UIKit
import WebRTC

/// Single-owner AVFoundation capture manager feeding both local preview and WebRTC RTCVideoSource.
/// Always drops late video frames (`alwaysDiscardsLateVideoFrames = true`) and never blocks callback on network.
final class CameraCaptureBridge: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    private let captureQueue = DispatchQueue(label: "org.visageweave.capture", qos: .userInteractive)
    private let sourceLock = NSLock()
    private var currentPosition: AVCaptureDevice.Position = .front
    private var cachedVideoOrientation: AVCaptureVideoOrientation = .portrait
    private var orientationObserver: NSObjectProtocol?
    private weak var videoSource: RTCVideoSource?
    private weak var capturer: RTCVideoCapturer?
    private var localFrameHandler: ((CVPixelBuffer) -> Void)?

    override init() {
        super.init()
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.syncFromActiveWindowScene()
            self.orientationObserver = NotificationCenter.default.addObserver(
                forName: UIDevice.orientationDidChangeNotification,
                object: nil,
                queue: .main
            ) { [weak self] _ in
                self?.syncFromActiveWindowScene()
            }
        }
    }

    deinit {
        if let observer = orientationObserver {
            NotificationCenter.default.removeObserver(observer)
        }
    }

    private func syncFromActiveWindowScene() {
        if let scene = UIApplication.shared.connectedScenes.first(where: { $0.activationState == .foregroundActive }) as? UIWindowScene {
            updateInterfaceOrientation(scene.interfaceOrientation)
            return
        }
        let dev = UIDevice.current.orientation
        switch dev {
        case .landscapeLeft:
            applyVideoOrientation(.landscapeRight)
        case .landscapeRight:
            applyVideoOrientation(.landscapeLeft)
        case .portraitUpsideDown:
            applyVideoOrientation(.portraitUpsideDown)
        case .portrait:
            applyVideoOrientation(.portrait)
        default:
            break
        }
    }

    func updateInterfaceOrientation(_ iface: UIInterfaceOrientation) {
        switch iface {
        case .landscapeLeft:
            applyVideoOrientation(.landscapeLeft)
        case .landscapeRight:
            applyVideoOrientation(.landscapeRight)
        case .portraitUpsideDown:
            applyVideoOrientation(.portraitUpsideDown)
        case .portrait:
            applyVideoOrientation(.portrait)
        default:
            break
        }
    }

    private func applyVideoOrientation(_ desired: AVCaptureVideoOrientation) {
        sourceLock.lock()
        cachedVideoOrientation = desired
        sourceLock.unlock()
        captureQueue.async { [weak self] in
            self?.updateOutputConnectionOrientation()
        }
    }

    func attach(videoSource: RTCVideoSource, capturer: RTCVideoCapturer) {
        sourceLock.lock()
        self.videoSource = videoSource
        self.capturer = capturer
        sourceLock.unlock()
    }

    func detach() {
        sourceLock.lock()
        self.videoSource = nil
        self.capturer = nil
        self.localFrameHandler = nil
        sourceLock.unlock()
    }

    func setLocalFrameHandler(_ handler: ((CVPixelBuffer) -> Void)?) {
        sourceLock.lock()
        self.localFrameHandler = handler
        sourceLock.unlock()
    }

    func start() {
        captureQueue.async { [weak self] in
            self?.configureAndStart()
        }
    }

    func reconfigureQuality() {
        captureQueue.async { [weak self] in
            guard let self, self.session.isRunning else { return }
            let quality = UserDefaults.standard.string(forKey: "vw_quality") ?? "480p30"
            let desiredPreset: AVCaptureSession.Preset = quality.hasPrefix("720p") ? .hd1280x720 : .vga640x480
            if self.session.sessionPreset != desiredPreset && self.session.canSetSessionPreset(desiredPreset) {
                self.session.beginConfiguration()
                self.session.sessionPreset = desiredPreset
                self.session.commitConfiguration()
            }
            if let devInput = self.session.inputs.first as? AVCaptureDeviceInput {
                Self.applyTargetFrameRate(to: devInput.device, quality: quality)
            }
        }
    }

    func flipCamera() {
        captureQueue.async { [weak self] in
            guard let self else { return }
            self.currentPosition = (self.currentPosition == .front) ? .back : .front
            self.session.beginConfiguration()
            for input in self.session.inputs {
                self.session.removeInput(input)
            }
            self.configureInput()
            self.updateOutputConnectionOrientation()
            self.session.commitConfiguration()
        }
    }

    func stop() {
        captureQueue.async { [weak self] in
            if self?.session.isRunning == true {
                self?.session.stopRunning()
            }
        }
    }

    private func configureAndStart() {
        guard !session.isRunning else { return }
        session.beginConfiguration()
        let quality = UserDefaults.standard.string(forKey: "vw_quality") ?? "480p30"
        let desiredPreset: AVCaptureSession.Preset = quality.hasPrefix("720p") ? .hd1280x720 : .vga640x480
        session.sessionPreset = session.canSetSessionPreset(desiredPreset) ? desiredPreset : .vga640x480
        configureInput()

        if session.outputs.isEmpty {
            let output = AVCaptureVideoDataOutput()
            output.alwaysDiscardsLateVideoFrames = true
            output.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            ]
            output.setSampleBufferDelegate(self, queue: captureQueue)
            if session.canAddOutput(output) {
                session.addOutput(output)
            }
        }
        updateOutputConnectionOrientation()
        session.commitConfiguration()
        session.startRunning()
    }

    private func updateOutputConnectionOrientation() {
        guard let output = session.outputs.first(where: { $0 is AVCaptureVideoDataOutput }) as? AVCaptureVideoDataOutput,
              let conn = output.connection(with: .video) else {
            return
        }
        sourceLock.lock()
        let desired = cachedVideoOrientation
        sourceLock.unlock()
        if conn.isVideoOrientationSupported && conn.videoOrientation != desired {
            conn.videoOrientation = desired
        }
        if conn.isVideoMirroringSupported {
            conn.isVideoMirrored = (currentPosition == .front)
        }
    }

    private func configureInput() {
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: currentPosition),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else {
            return
        }
        session.addInput(input)
        let quality = UserDefaults.standard.string(forKey: "vw_quality") ?? "480p30"
        Self.applyTargetFrameRate(to: device, quality: quality)
    }

    private static func applyTargetFrameRate(to device: AVCaptureDevice, quality: String) {
        let targetFps: Int32
        if quality.hasSuffix("60") {
            targetFps = 60
        } else if quality.hasSuffix("24") {
            targetFps = 24
        } else if quality.hasSuffix("15") {
            targetFps = 15
        } else {
            targetFps = 30
        }
        let targetW: Int32 = quality.hasPrefix("720p") ? 1280 : 640
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            if targetFps > 30 {
                // Select a format supporting 60fps at the requested width if current format caps at 30fps
                let currentSupports = device.activeFormat.videoSupportedFrameRateRanges.contains {
                    $0.maxFrameRate >= Double(targetFps)
                }
                if !currentSupports {
                    if let fmt = device.formats.first(where: { f in
                        let dims = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
                        return dims.width == targetW && f.videoSupportedFrameRateRanges.contains {
                            $0.maxFrameRate >= Double(targetFps)
                        }
                    }) {
                        device.activeFormat = fmt
                    }
                }
            }
            let supported = device.activeFormat.videoSupportedFrameRateRanges.contains {
                $0.minFrameRate <= Double(targetFps) && Double(targetFps) <= $0.maxFrameRate
            }
            if supported {
                let dur = CMTime(value: 1, timescale: targetFps)
                device.activeVideoMinFrameDuration = dur
                device.activeVideoMaxFrameDuration = dur
            }
        } catch {
            // Keep hardware default if locking fails
        }
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        sourceLock.lock()
        let localHandler = localFrameHandler
        let source = videoSource
        let cap = capturer
        sourceLock.unlock()

        if let localHandler {
            localHandler(pixelBuffer)
            return
        }
        if let source, let cap {
            let tsNs = Int64(CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sampleBuffer)) * 1_000_000_000)
            let rtcBuffer = RTCCVPixelBuffer(pixelBuffer: pixelBuffer)
            // AVFoundation hardware-rotates the sampleBuffer via connection.videoOrientation,
            // so pass rotation ._0 (aiortc does not negotiate CVO RTP header extension).
            let frame = RTCVideoFrame(buffer: rtcBuffer, rotation: ._0, timeStampNs: tsNs)
            source.capturer(cap, didCapture: frame)
        }
    }
}
