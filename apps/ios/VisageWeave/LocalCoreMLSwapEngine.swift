import CoreImage
import CoreML
import Foundation
import Metal
import UIKit

/// On-device CoreML + Metal Live Face Swap Engine (Plan C · Phase 1).
/// Runs `det_10g_fp16.mlmodelc` + `hyperswap_1a_256_fp16.mlmodelc` directly on iPhone ANE/GPU
/// with zero WebRTC compression and zero network round-trip latency.
final class LocalCoreMLSwapEngine {
    private let stateLock = NSLock()
    private var detModel: MLModel?
    private var swapModel: MLModel?
    private var sourceEmbedding: MLMultiArray?

    private let ciContext: CIContext
    private var featherMaskCI: CIImage
    private var cachedMaskKey: String = ""

    // 1-Euro landmark filter state (5x2)
    private var prevKps: [CGPoint]?
    private var prevD: [CGPoint]?
    private var prevTs: CFAbsoluteTime = 0
    private var prevFrameSize: CGSize = .zero
    private var frameCounter: Int = 0
    private let detInterval: Int = 2

    // Pre-allocated reusable buffers to eliminate per-frame heap/MLMultiArray allocations
    private let colorSpace = CGColorSpaceCreateDeviceRGB()
    private var detRGBA = [UInt8](repeating: 0, count: 640 * 640 * 4)
    private var detInputArr: MLMultiArray?
    private var swapRGBA = [UInt8](repeating: 0, count: 256 * 256 * 4)
    private var swapOutRGBA = [UInt8](repeating: 255, count: 256 * 256 * 4)
    private var swapInputArr: MLMultiArray?

    // Canonical ArcFace 128_v2 template scaled to 256x256 (diff_x = +16.0 matching backend & Android)
    private static let dstTemplate256: [CGPoint] = [
        CGPoint(x: 38.2946 * 2.0 + 16.0, y: 51.6963 * 2.0),
        CGPoint(x: 73.5318 * 2.0 + 16.0, y: 51.5014 * 2.0),
        CGPoint(x: 56.0252 * 2.0 + 16.0, y: 71.7366 * 2.0),
        CGPoint(x: 41.5493 * 2.0 + 16.0, y: 92.3655 * 2.0),
        CGPoint(x: 70.7299 * 2.0 + 16.0, y: 92.2041 * 2.0),
    ]

    init() {
        if let mtl = MTLCreateSystemDefaultDevice() {
            self.ciContext = CIContext(mtlDevice: mtl, options: [.cacheIntermediates: false])
        } else {
            self.ciContext = CIContext(options: [.cacheIntermediates: false])
        }
        self.featherMaskCI = Self.buildFeatherMask(size: 256)
    }

    var isLoaded: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return detModel != nil && swapModel != nil
    }

    private var loadEpoch: Int = 0

    func loadModels(detectorURL: URL, swapperURL: URL) throws {
        stateLock.lock()
        let startEpoch = loadEpoch
        stateLock.unlock()

        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all
        let det = try MLModel(contentsOf: detectorURL, configuration: cfg)
        let swap = try MLModel(contentsOf: swapperURL, configuration: cfg)

        stateLock.lock()
        defer { stateLock.unlock() }
        // Discard loaded models if unload() ran while MLModel(contentsOf:) was compiling
        guard loadEpoch == startEpoch else { return }
        self.detModel = det
        self.swapModel = swap
        prevKps = nil
        prevD = nil
        prevTs = 0
    }

    func unload() {
        stateLock.lock()
        loadEpoch += 1
        detModel = nil
        swapModel = nil
        sourceEmbedding = nil
        prevKps = nil
        prevD = nil
        prevTs = 0
        prevFrameSize = .zero
        frameCounter = 0
        stateLock.unlock()
    }

    func resetTracker() {
        stateLock.lock()
        prevKps = nil
        prevD = nil
        prevTs = 0
        prevFrameSize = .zero
        frameCounter = 0
        stateLock.unlock()
    }

    func setSourceEmbedding(_ vec: [Float]) throws {
        guard vec.count == 512 else {
            throw NSError(domain: "VisageWeave", code: 30, userInfo: [NSLocalizedDescriptionKey: "Expected 512-dim embedding"])
        }
        let arr = try MLMultiArray(shape: [1, 512], dataType: .float32)
        let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: 512)
        var normSq: Float = 0
        for i in 0..<512 { normSq += vec[i] * vec[i] }
        let invNorm = 1.0 / max(sqrt(normSq), 1e-6)
        for i in 0..<512 { ptr[i] = vec[i] * invNorm }
        stateLock.lock()
        self.sourceEmbedding = arr
        prevKps = nil
        prevD = nil
        prevTs = 0
        stateLock.unlock()
    }

    /// Processes one live camera pixelBuffer into a zero-compression swapped CGImage + elapsed ms.
    func processFrame(_ pixelBuffer: CVPixelBuffer) -> (image: CGImage, ms: Double, swapped: Bool)? {
        let t0 = CFAbsoluteTimeGetCurrent()
        let srcW = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let srcH = CGFloat(CVPixelBufferGetHeight(pixelBuffer))
        guard srcW >= 16, srcH >= 16 else { return nil }

        let origCI = CIImage(cvPixelBuffer: pixelBuffer)
        stateLock.lock()
        let det = detModel
        let swap = swapModel
        let srcEmb = sourceEmbedding
        stateLock.unlock()
        guard let det, let swap, let srcEmb else {
            if let cg = ciContext.createCGImage(origCI, from: origCI.extent) {
                return (cg, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0, false)
            }
            return nil
        }

        // 1. Detect primary face + 5 landmarks (run detector every detInterval frames when locked;
        // reset immediately if frame dimensions changed e.g. rotation or camera switch)
        let curSize = CGSize(width: srcW, height: srcH)
        let cachedKps: [CGPoint]?
        stateLock.lock()
        if prevFrameSize != curSize {
            prevKps = nil
            prevD = nil
            prevTs = 0
            prevFrameSize = curSize
            frameCounter = 0
        }
        frameCounter += 1
        // Lock internal algorithm parameters to verified optimal defaults (never read stale UserDefaults)
        let liveDetInterval = detInterval
        let faceScale: CGFloat = 1.0
        let maskBlur = 0.30
        let swapOpacity = 1.00
        let enhanceStrength = 0.35
        let mouthMask = UserDefaults.standard.bool(forKey: "vw_mouth_mask")

        let useCached = (frameCounter % liveDetInterval) != 0
        cachedKps = useCached ? prevKps : nil
        stateLock.unlock()

        let kps: [CGPoint]
        if let locked = cachedKps {
            kps = locked
        } else {
            guard let rawKps = detectBestFaceKps(origCI: origCI, srcW: srcW, srcH: srcH, model: det) else {
                resetTracker()
                if let cg = ciContext.createCGImage(origCI, from: origCI.extent) {
                    return (cg, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0, false)
                }
                return nil
            }
            kps = filterLandmarksOneEuro(rawKps)
        }

        // 2. Umeyama similarity transform: original (top-left) -> 256x256 (top-left) with face_scale
        let scaledDst: [CGPoint]
        if abs(faceScale - 1.0) > 0.001 {
            scaledDst = Self.dstTemplate256.map { pt in
                CGPoint(x: 128.0 + (pt.x - 128.0) * faceScale, y: 128.0 + (pt.y - 128.0) * faceScale)
            }
        } else {
            scaledDst = Self.dstTemplate256
        }
        guard let sim = estimateSimilarity2D(src: kps, dst: scaledDst) else {
            if let cg = ciContext.createCGImage(origCI, from: origCI.extent) {
                return (cg, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0, false)
            }
            return nil
        }

        // Convert top-left affine to CoreImage bottom-left coordinate space for warping
        let toTopLeft = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: srcH)
        let fromCropTopLeft = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: 256)
        let ciForward = toTopLeft.concatenating(sim).concatenating(fromCropTopLeft)

        let alignedCI = origCI
            .clampedToExtent()
            .transformed(by: ciForward)
            .cropped(to: CGRect(x: 0, y: 0, width: 256, height: 256))

        // 3. Run hyperswap_1a_256_fp16 CoreML prediction
        guard var swappedCropCI = runSwapper(alignedCI: alignedCI, sourceEmb: srcEmb, model: swap) else {
            if let cg = ciContext.createCGImage(origCI, from: origCI.extent) {
                return (cg, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0, false)
            }
            return nil
        }

        if enhanceStrength > 0.05, let sharpen = CIFilter(name: "CISharpenLuminance") {
            sharpen.setValue(swappedCropCI, forKey: kCIInputImageKey)
            sharpen.setValue(enhanceStrength * 0.55, forKey: kCIInputSharpnessKey)
            if let shOut = sharpen.outputImage?.cropped(to: CGRect(x: 0, y: 0, width: 256, height: 256)) {
                swappedCropCI = shOut
            }
        }

        let yawRatio = Self.estimateYawRatio(kps: kps, sim: sim)
        let yawQ = Int(round(yawRatio * 10.0))
        let maskKey = "\(Int(round(maskBlur * 20)))_\(Int(round(swapOpacity * 20)))_\(mouthMask ? 1 : 0)_\(yawQ)"
        if maskKey != cachedMaskKey {
            featherMaskCI = Self.buildFeatherMask(
                size: 256,
                blur: maskBlur,
                opacity: swapOpacity,
                mouthMask: mouthMask,
                yawRatio: Double(yawQ) / 10.0
            )
            cachedMaskKey = maskKey
        }

        // 4. Composite feathered swapped crop back onto full-res camera frame via Metal CIContext
        let ciInverse = ciForward.inverted()
        let warpedSwap = swappedCropCI.transformed(by: ciInverse)
        let warpedMask = featherMaskCI.transformed(by: ciInverse)

        let blend = CIFilter(name: "CIBlendWithAlphaMask")
        blend?.setValue(warpedSwap, forKey: kCIInputImageKey)
        blend?.setValue(origCI, forKey: kCIInputBackgroundImageKey)
        blend?.setValue(warpedMask, forKey: kCIInputMaskImageKey)

        let finalCI = (blend?.outputImage ?? origCI).cropped(to: origCI.extent)
        guard let cg = ciContext.createCGImage(finalCI, from: origCI.extent) else { return nil }
        let elapsed = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return (cg, elapsed, true)
    }

    // MARK: - SCRFD det_10g_fp16 Detection

    private func detectBestFaceKps(origCI: CIImage, srcW: CGFloat, srcH: CGFloat, model: MLModel) -> [CGPoint]? {
        let detSize = 640
        let scale = min(CGFloat(detSize) / srcW, CGFloat(detSize) / srcH)
        let newW = max(1, Int(round(srcW * scale)))
        let newH = max(1, Int(round(srcH * scale)))

        // Metal-accelerated resize directly into top-left of 640x640 RGBA buffer (no CPU CGContext)
        let scaledCI = origCI.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let placedCI = scaledCI.transformed(by: CGAffineTransform(translationX: 0, y: CGFloat(detSize - newH)))
        let detCanvasCI = placedCI.composited(over: CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: detSize, height: detSize)))
        ciContext.render(
            detCanvasCI,
            toBitmap: &detRGBA,
            rowBytes: detSize * 4,
            bounds: CGRect(x: 0, y: 0, width: detSize, height: detSize),
            format: .RGBA8,
            colorSpace: colorSpace
        )

        if detInputArr == nil {
            detInputArr = try? MLMultiArray(shape: [1, 3, NSNumber(value: detSize), NSNumber(value: detSize)], dataType: .float32)
        }
        guard let inputArr = detInputArr else { return nil }
        let planeSize = detSize * detSize
        let ptr = inputArr.dataPointer.bindMemory(to: Float.self, capacity: 3 * planeSize)
        let inv128: Float = 1.0 / 128.0
        detRGBA.withUnsafeBufferPointer { buf in
            guard let basePtr = buf.baseAddress else { return }
            let pG = ptr.advanced(by: planeSize)
            let pB = ptr.advanced(by: 2 * planeSize)
            for i in 0..<planeSize {
                let b = i << 2
                ptr[i] = (Float(basePtr[b]) - 127.5) * inv128
                pG[i] = (Float(basePtr[b + 1]) - 127.5) * inv128
                pB[i] = (Float(basePtr[b + 2]) - 127.5) * inv128
            }
        }

        guard let provider = try? MLDictionaryFeatureProvider(dictionary: ["input_1": MLFeatureValue(multiArray: inputArr)]),
              let out = try? model.prediction(from: provider) else {
            return nil
        }

        let strides = [8, 16, 32]
        let scoreKeys = ["s8", "s16", "s32"]
        let bboxKeys = ["b8", "b16", "b32"]
        let kpsKeys = ["k8", "k16", "k32"]

        var bestMetric: Float = -1
        var bestKps: [CGPoint]?

        for idx in 0..<3 {
            guard let sArr = out.featureValue(for: scoreKeys[idx])?.multiArrayValue,
                  let bArr = out.featureValue(for: bboxKeys[idx])?.multiArrayValue,
                  let kArr = out.featureValue(for: kpsKeys[idx])?.multiArrayValue else { continue }
            let stride = strides[idx]
            let gridW = detSize / stride
            let gridH = detSize / stride
            let total = gridW * gridH * 2
            let sRowStride = sArr.strides.first?.intValue ?? 1
            let bRowStride = bArr.strides.count >= 2 ? bArr.strides[0].intValue : 4
            let bColStride = bArr.strides.count >= 2 ? bArr.strides[1].intValue : 1
            let kRowStride = kArr.strides.count >= 2 ? kArr.strides[0].intValue : 10
            let kColStride = kArr.strides.count >= 2 ? kArr.strides[1].intValue : 1

            let sPtr = sArr.dataPointer.bindMemory(to: Float.self, capacity: max(total * sRowStride, 1))
            let bPtr = bArr.dataPointer.bindMemory(to: Float.self, capacity: max(total * bRowStride, 1))
            let kPtr = kArr.dataPointer.bindMemory(to: Float.self, capacity: max(total * kRowStride, 1))

            for i in 0..<total {
                let score = sPtr[i * sRowStride]
                if score < 0.45 { continue }
                let cell = i / 2
                let gx = Float(cell % gridW) * Float(stride)
                let gy = Float(cell / gridW) * Float(stride)
                let bBase = i * bRowStride
                let bw = (bPtr[bBase] + bPtr[bBase + 2 * bColStride]) * Float(stride)
                let bh = (bPtr[bBase + bColStride] + bPtr[bBase + 3 * bColStride]) * Float(stride)
                let metric = bw * bh * score
                if metric > bestMetric {
                    bestMetric = metric
                    let kBase = i * kRowStride
                    var pts: [CGPoint] = []
                    pts.reserveCapacity(5)
                    let invScale = 1.0 / Float(scale)
                    for p in 0..<5 {
                        let kx = (gx + kPtr[kBase + (p * 2) * kColStride] * Float(stride)) * invScale
                        let ky = (gy + kPtr[kBase + (p * 2 + 1) * kColStride] * Float(stride)) * invScale
                        pts.append(CGPoint(x: CGFloat(kx), y: CGFloat(ky)))
                    }
                    bestKps = pts
                }
            }
        }
        return bestKps
    }

    // MARK: - HyperSwap 256 Prediction

    private func runSwapper(alignedCI: CIImage, sourceEmb: MLMultiArray, model: MLModel) -> CIImage? {
        let sz = 256
        // CIContext.render(toBitmap:) already outputs top-down rows (row 0 = top of image) matching NCHW
        ciContext.render(
            alignedCI,
            toBitmap: &swapRGBA,
            rowBytes: sz * 4,
            bounds: CGRect(x: 0, y: 0, width: sz, height: sz),
            format: .RGBA8,
            colorSpace: colorSpace
        )

        if swapInputArr == nil {
            swapInputArr = try? MLMultiArray(shape: [1, 3, 256, 256], dataType: .float32)
        }
        guard let tgtArr = swapInputArr else { return nil }
        let plane = sz * sz
        let inCStride = tgtArr.strides.count >= 4 ? tgtArr.strides[1].intValue : plane
        let inYStride = tgtArr.strides.count >= 4 ? tgtArr.strides[2].intValue : sz
        let inXStride = tgtArr.strides.count >= 4 ? tgtArr.strides[3].intValue : 1
        let ptr = tgtArr.dataPointer.bindMemory(to: Float.self, capacity: max(3 * inCStride, 3 * plane))
        let scale: Float = 1.0 / 127.5
        swapRGBA.withUnsafeBufferPointer { buf in
            guard let basePtr = buf.baseAddress else { return }
            let pG = ptr.advanced(by: inCStride)
            let pB = ptr.advanced(by: 2 * inCStride)
            for y in 0..<sz {
                let rowOff = y * sz
                let dstRow = y * inYStride
                for x in 0..<sz {
                    let b = (rowOff + x) << 2
                    let dst = dstRow + x * inXStride
                    ptr[dst] = Float(basePtr[b]) * scale - 1.0
                    pG[dst] = Float(basePtr[b + 1]) * scale - 1.0
                    pB[dst] = Float(basePtr[b + 2]) * scale - 1.0
                }
            }
        }

        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [
            "source": MLFeatureValue(multiArray: sourceEmb),
            "target": MLFeatureValue(multiArray: tgtArr),
        ]),
            let pred = try? model.prediction(from: provider),
            let outArr = pred.featureValue(for: "output")?.multiArrayValue else {
            return nil
        }

        let outCStride = outArr.strides.count >= 4 ? outArr.strides[1].intValue : plane
        let outYStride = outArr.strides.count >= 4 ? outArr.strides[2].intValue : sz
        let outXStride = outArr.strides.count >= 4 ? outArr.strides[3].intValue : 1
        let outPtr = outArr.dataPointer.bindMemory(to: Float.self, capacity: max(3 * outCStride, 3 * plane))
        let outG = outPtr.advanced(by: outCStride)
        let outB = outPtr.advanced(by: 2 * outCStride)
        swapOutRGBA.withUnsafeMutableBufferPointer { dstBuf in
            guard let dstPtr = dstBuf.baseAddress else { return }
            for y in 0..<sz {
                let rowOff = y * sz
                let srcRow = y * outYStride
                for x in 0..<sz {
                    let src = srcRow + x * outXStride
                    let r = max(0, min(255, Int((outPtr[src] * 0.5 + 0.5) * 255.0)))
                    let g = max(0, min(255, Int((outG[src] * 0.5 + 0.5) * 255.0)))
                    let b = max(0, min(255, Int((outB[src] * 0.5 + 0.5) * 255.0)))
                    let dst = (rowOff + x) << 2
                    dstPtr[dst] = UInt8(r)
                    dstPtr[dst + 1] = UInt8(g)
                    dstPtr[dst + 2] = UInt8(b)
                    dstPtr[dst + 3] = 255
                }
            }
        }

        applySkinToneColorMatch(targetRGBA: swapRGBA, swappedRGBA: &swapOutRGBA, size: sz)

        let data = Data(swapOutRGBA)
        // CIImage(bitmapData:) already interprets row 0 as the top of the image
        return CIImage(
            bitmapData: data,
            bytesPerRow: sz * 4,
            size: CGSize(width: sz, height: sz),
            format: .RGBA8,
            colorSpace: colorSpace
        )
    }

    /// Fast (<0.3ms) elliptical-ROI mean/std color & luminance transfer so swapped face matches live lighting.
    private func applySkinToneColorMatch(targetRGBA: [UInt8], swappedRGBA: inout [UInt8], size: Int) {
        let cx = Float(size) * 0.5
        let cy = Float(size) * 0.52
        let invRx = 1.0 / (Float(size) * 0.34)
        let invRy = 1.0 / (Float(size) * 0.38)

        var tSum = (0.0, 0.0, 0.0)
        var tSq = (0.0, 0.0, 0.0)
        var sSum = (0.0, 0.0, 0.0)
        var sSq = (0.0, 0.0, 0.0)
        var count = 0.0

        var y = 24
        while y < size - 24 {
            let ny = (Float(y) - cy) * invRy
            let ny2 = ny * ny
            var x = 24
            while x < size - 24 {
                let nx = (Float(x) - cx) * invRx
                if nx * nx + ny2 <= 1.0 {
                    let off = (y * size + x) * 4
                    let tr = Double(targetRGBA[off]), tg = Double(targetRGBA[off + 1]), tb = Double(targetRGBA[off + 2])
                    let sr = Double(swappedRGBA[off]), sg = Double(swappedRGBA[off + 1]), sb = Double(swappedRGBA[off + 2])
                    tSum.0 += tr; tSum.1 += tg; tSum.2 += tb
                    tSq.0 += tr * tr; tSq.1 += tg * tg; tSq.2 += tb * tb
                    sSum.0 += sr; sSum.1 += sg; sSum.2 += sb
                    sSq.0 += sr * sr; sSq.1 += sg * sg; sSq.2 += sb * sb
                    count += 1.0
                }
                x += 2
            }
            y += 2
        }
        guard count > 64.0 else { return }

        let tmR = tSum.0 / count, tmG = tSum.1 / count, tmB = tSum.2 / count
        let smR = sSum.0 / count, smG = sSum.1 / count, smB = sSum.2 / count
        let tsR = sqrt(max(1.0, tSq.0 / count - tmR * tmR))
        let tsG = sqrt(max(1.0, tSq.1 / count - tmG * tmG))
        let tsB = sqrt(max(1.0, tSq.2 / count - tmB * tmB))
        let ssR = sqrt(max(1.0, sSq.0 / count - smR * smR))
        let ssG = sqrt(max(1.0, sSq.1 / count - smG * smG))
        let ssB = sqrt(max(1.0, sSq.2 / count - smB * smB))

        let gR = Float(min(1.28, max(0.78, tsR / ssR)))
        let gG = Float(min(1.28, max(0.78, tsG / ssG)))
        let gB = Float(min(1.28, max(0.78, tsB / ssB)))
        let strength: Float = 0.82
        let invStr: Float = 1.0 - strength
        let fSmR = Float(smR), fSmG = Float(smG), fSmB = Float(smB)
        let fTmR = Float(tmR), fTmG = Float(tmG), fTmB = Float(tmB)

        let plane = size * size
        for i in 0..<plane {
            let off = i * 4
            let sr = Float(swappedRGBA[off])
            let sg = Float(swappedRGBA[off + 1])
            let sb = Float(swappedRGBA[off + 2])
            let mr = (sr - fSmR) * gR + fTmR
            let mg = (sg - fSmG) * gG + fTmG
            let mb = (sb - fSmB) * gB + fTmB
            swappedRGBA[off] = UInt8(max(0, min(255, Int(sr * invStr + mr * strength))))
            swappedRGBA[off + 1] = UInt8(max(0, min(255, Int(sg * invStr + mg * strength))))
            swappedRGBA[off + 2] = UInt8(max(0, min(255, Int(sb * invStr + mb * strength))))
        }
    }

    // MARK: - 1-Euro Filter & Umeyama Similarity

    private func filterLandmarksOneEuro(_ kps: [CGPoint]) -> [CGPoint] {
        stateLock.lock()
        defer { stateLock.unlock() }
        let now = CFAbsoluteTimeGetCurrent()
        guard let prev = prevKps, let prevDx = prevD, prev.count == kps.count, prevTs > 0 else {
            prevKps = kps
            prevD = Array(repeating: .zero, count: kps.count)
            prevTs = now
            return kps
        }
        let te = max(1.0 / 120.0, min(0.25, now - prevTs))
        prevTs = now
        let eyeDist = max(16.0, hypot(kps[1].x - kps[0].x, kps[1].y - kps[0].y))
        let meanJump = zip(kps, prev).map { hypot($0.x - $1.x, $0.y - $1.y) }.reduce(0, +) / CGFloat(kps.count)
        if meanJump / eyeDist > 0.65 {
            prevKps = kps
            prevD = Array(repeating: .zero, count: kps.count)
            return kps
        }

        func alpha(_ cutoff: Double) -> Double {
            let r = 2.0 * Double.pi * cutoff * te
            return r / (r + 1.0)
        }

        let aD = alpha(3.5)
        var out: [CGPoint] = []
        var newD: [CGPoint] = []
        for i in 0..<kps.count {
            let dx = (Double(kps[i].x - prev[i].x)) / te
            let dy = (Double(kps[i].y - prev[i].y)) / te
            let dxHat = aD * dx + (1.0 - aD) * Double(prevDx[i].x)
            let dyHat = aD * dy + (1.0 - aD) * Double(prevDx[i].y)
            let speedNorm = hypot(dxHat, dyHat) / Double(eyeDist)
            let speedEff = max(0.0, speedNorm - 0.18)
            let a = alpha(1.2 + 25.0 * speedEff)
            let xHat = a * Double(kps[i].x) + (1.0 - a) * Double(prev[i].x)
            let yHat = a * Double(kps[i].y) + (1.0 - a) * Double(prev[i].y)
            out.append(CGPoint(x: xHat, y: yHat))
            newD.append(CGPoint(x: dxHat, y: dyHat))
        }
        prevKps = out
        prevD = newD
        return out
    }

    private func estimateSimilarity2D(src: [CGPoint], dst: [CGPoint]) -> CGAffineTransform? {
        guard src.count == dst.count, src.count >= 3 else { return nil }
        let n = Double(src.count)
        var sx = 0.0, sy = 0.0, dx = 0.0, dy = 0.0
        for i in 0..<src.count {
            sx += Double(src[i].x); sy += Double(src[i].y)
            dx += Double(dst[i].x); dy += Double(dst[i].y)
        }
        sx /= n; sy /= n; dx /= n; dy /= n

        var varSrc = 0.0
        var c00 = 0.0, c01 = 0.0
        for i in 0..<src.count {
            let ux = Double(src[i].x) - sx
            let uy = Double(src[i].y) - sy
            let vx = Double(dst[i].x) - dx
            let vy = Double(dst[i].y) - dy
            varSrc += ux * ux + uy * uy
            c00 += ux * vx + uy * vy
            c01 += ux * vy - uy * vx
        }
        guard varSrc > 1e-6 else { return nil }
        let a = c00 / varSrc
        let b = c01 / varSrc
        let tx = dx - (a * sx - b * sy)
        let ty = dy - (b * sx + a * sy)
        return CGAffineTransform(a: a, b: b, c: -b, d: a, tx: tx, ty: ty)
    }

    private static func estimateYawRatio(kps: [CGPoint], sim: CGAffineTransform) -> Double {
        guard kps.count >= 3 else { return 0.0 }
        let le = kps[0].applying(sim)
        let re = kps[1].applying(sim)
        let nose = kps[2].applying(sim)
        let eyeSpan = abs(Double(re.x - le.x))
        guard eyeSpan > 1.0 else { return 0.0 }
        let eyeMidX = 0.5 * Double(le.x + re.x)
        return max(-1.0, min(1.0, (Double(nose.x) - eyeMidX) / eyeSpan))
    }

    private static func buildFeatherMask(
        size: Int,
        blur: Double = 0.30,
        opacity: Double = 1.0,
        mouthMask: Bool = false,
        yawRatio: Double = 0.0
    ) -> CIImage {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        var rgba = [UInt8](repeating: 0, count: size * size * 4)
        let cx = Double(size) * 0.5
        let cy = Double(size) * 0.52
        let absYaw = abs(yawRatio)
        let shrink = absYaw > 0.12 ? min(0.15, (absYaw - 0.12) * 0.28) : 0.0
        let rxLeft = Double(size) * (0.40 - (yawRatio < -0.12 ? shrink : 0.0))
        let rxRight = Double(size) * (0.40 - (yawRatio > 0.12 ? shrink : 0.0))
        let ry = Double(size) * 0.44
        let effBlur = blur + min(0.15, max(0.0, absYaw - 0.15) * 0.25)
        let featherSpan = max(0.08, min(0.65, effBlur))
        let maxAlpha = max(0.10, min(1.0, opacity))
        let mCx = Double(size) * 0.50
        let mCy = Double(size) * 0.74
        let mRx = Double(size) * 0.14
        let mRy = Double(size) * 0.075
        for y in 0..<size {
            for x in 0..<size {
                let rx = Double(x) >= cx ? rxRight : rxLeft
                let nx = (Double(x) - cx) / rx
                let ny = (Double(y) - cy) / ry
                let dist = sqrt(nx * nx + ny * ny)
                let t = max(0.0, min(1.0, (1.0 - dist) / featherSpan))
                var smooth = (t * t * (3.0 - 2.0 * t)) * maxAlpha
                if mouthMask {
                    let mnx = (Double(x) - mCx) / mRx
                    let mny = (Double(y) - mCy) / mRy
                    let mDist = sqrt(mnx * mnx + mny * mny)
                    if mDist < 1.0 {
                        let mt = max(0.0, min(1.0, mDist))
                        let mouthKeep = 0.25 + 0.75 * (mt * mt * (3.0 - 2.0 * mt))
                        smooth *= mouthKeep
                    }
                }
                let a = UInt8(max(0, min(255, Int(smooth * 255.0))))
                let idx = (y * size + x) * 4
                rgba[idx] = a
                rgba[idx + 1] = a
                rgba[idx + 2] = a
                rgba[idx + 3] = a
            }
        }
        return CIImage(
            bitmapData: Data(rgba),
            bytesPerRow: size * 4,
            size: CGSize(width: size, height: size),
            format: .RGBA8,
            colorSpace: colorSpace
        )
    }
}
