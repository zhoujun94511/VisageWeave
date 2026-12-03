package org.visageweave.android

import android.os.Build
import android.util.Log
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RadialGradient
import android.graphics.Shader
import java.io.File
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Plan C · Phase 2: Android on-device zero-compression Live face-swap engine.
 *
 * Pipeline (all local, 0 network latency, 0 WebRTC double-compression):
 *   CameraX upright Bitmap
 *     -> SCRFD det_10g (640x640, NNAPI / CPU) + 1-Euro landmark stabilizer
 *     -> 5-pt Umeyama similarity warp (Canvas + Matrix -> 256x256)
 *     -> hyperswap_1a_256 (NNAPI / CPU) with 512-dim ArcFace source embedding
 *     -> Feathered elliptical alpha mask + inverse Matrix paste-back
 */
class LocalOnnxSwapEngine {
    data class Stats(val fps: Double, val inferMs: Double, val accelerator: String)

    private var detHandle: Long = 0L
    private var swapHandle: Long = 0L
    private var activeAccelerator: String = "MNN-CPU"

    private val lock = Any()
    @Volatile
    private var sourceEmbedding: FloatArray? = null
    @Volatile
    var colorMatchEnabled: Boolean = true
    @Volatile
    var detInterval: Int = 1
    @Volatile
    var faceScale: Float = 1.0f
    @Volatile
    var maskBlur: Float = 0.30f
    @Volatile
    var swapOpacity: Float = 1.0f
    @Volatile
    var mouthMask: Boolean = false
    @Volatile
    var enhanceStrength: Float = 0.35f
    @Volatile
    var isLoaded: Boolean = false
        private set

    // Pre-allocated buffers to avoid per-frame GC stalls (256x256 SCRFD + 256x256 HyperSwap)
    private val detSize = 256
    private val swapSize = 256
    @Volatile
    private var mfsWeights: FloatArray? = null
    private val detBmp = Bitmap.createBitmap(detSize, detSize, Bitmap.Config.ARGB_8888)
    private val detCanvas = Canvas(detBmp)
    private val detPixels = IntArray(detSize * detSize)
    private val detFloat = FloatArray(3 * detSize * detSize)

    private val cropBmp = Bitmap.createBitmap(swapSize, swapSize, Bitmap.Config.ARGB_8888)
    private val cropCanvas = Canvas(cropBmp)
    private val cropPixels = IntArray(swapSize * swapSize)
    private val swapFloat = FloatArray(3 * swapSize * swapSize)
    private val swapOutFloat = FloatArray(3 * swapSize * swapSize)

    private var lastSmoothKps: FloatArray? = null
    private var lastFrameW = 0
    private var lastFrameH = 0
    private var lastMirror = false
    private var detFrameCounter = 0

    private val swappedBmp = Bitmap.createBitmap(swapSize, swapSize, Bitmap.Config.ARGB_8888)
    private val maskedBmp = Bitmap.createBitmap(swapSize, swapSize, Bitmap.Config.ARGB_8888)
    private val maskedCanvas = Canvas(maskedBmp)
    private val swappedPixels = IntArray(swapSize * swapSize)
    private val sharpenTmp = IntArray(swapSize * swapSize)
    private var cachedMaskBlur = -1f
    private var cachedSwapOpacity = -1f
    private var cachedMouthMask = false
    private var cachedYawQ = 999
    private var featherMaskBmp: Bitmap = buildFeatheredMask(swapSize, 0.30f, 1.0f, false)

    private val filterPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
    }

    private var outBmp: Bitmap? = null
    private var outCanvas: Canvas? = null

    // 1-Euro landmark smoother (5 landmarks x 2 coords) tuned for low-lag head turns
    private val kpsFilter = OneEuroPointFilter(count = 10, minCutoff = 2.6, beta = 0.28)

    // FPS & timing telemetry
    private var frameCount = 0
    private var windowSwappedCount = 0
    private var windowMissCount = 0
    private var windowStartNs = 0L
    private var emaInferMs = 0.0
    private var lastDetMs = 0.0
    private var lastSwapMs = 0.0
    private var lastFaceSeenNs = 0L
    private var consecutiveMisses = 0

    // InsightFace ArcFace 256x256 5-point reference landmarks (scale=2.0, diff_x=+16.0)
    private val arcface256 = arrayOf(
        floatArrayOf(38.2946f * 2f + 16f, 51.6963f * 2f),
        floatArrayOf(73.5318f * 2f + 16f, 51.5014f * 2f),
        floatArrayOf(56.0252f * 2f + 16f, 71.7366f * 2f),
        floatArrayOf(41.5493f * 2f + 16f, 92.3655f * 2f),
        floatArrayOf(70.7299f * 2f + 16f, 92.2041f * 2f),
    )

    @Volatile
    private var loadEpoch: Long = 0L

    fun loadModels(detFile: File, swapFile: File): String {
        val myEpoch = synchronized(lock) {
            releaseSessionsLocked()
            isLoaded = false
            ++loadEpoch
        }
        // Build MNN sessions OUTSIDE synchronized(lock) so UI release() never ANRs
        val (dHandle, _) = createMnnSessionWithFallback(detFile, precisionMode = 1)
        val (sHandle, sAccel) = try {
            createMnnSessionWithFallback(swapFile, precisionMode = 1)
        } catch (t: Throwable) {
            MnnBridge.nativeReleaseSession(dHandle)
            throw t
        }
        synchronized(lock) {
            if (loadEpoch != myEpoch) {
                MnnBridge.nativeReleaseSession(dHandle)
                MnnBridge.nativeReleaseSession(sHandle)
                return activeAccelerator
            }
            detHandle = dHandle
            swapHandle = sHandle
            activeAccelerator = sAccel
            mfsWeights?.let { w ->
                MnnBridge.nativeSetMobileFaceSwapWeights(sHandle, w)
            }
            lastSmoothKps = null
            detFrameCounter = 0
            kpsFilter.reset()
            frameCount = 0
            windowStartNs = System.nanoTime()
            emaInferMs = 0.0
            isLoaded = true
            return activeAccelerator
        }
    }

    fun unloadSessions() {
        synchronized(lock) {
            loadEpoch++
            releaseSessionsLocked()
            isLoaded = false
            lastSmoothKps = null
        }
    }

    fun setMobileFaceSwapWeights(weights: FloatArray) {
        if (weights.isEmpty()) return
        synchronized(lock) {
            mfsWeights = weights
            if (swapHandle != 0L) {
                MnnBridge.nativeSetMobileFaceSwapWeights(swapHandle, weights)
            }
        }
    }

    fun setSourceEmbedding(embedding: FloatArray) {
        if (embedding.isEmpty()) return
        var normSq = 0.0
        for (v in embedding) normSq += (v * v).toDouble()
        val inv = if (normSq > 1e-12) (1.0 / sqrt(normSq)).toFloat() else 1f
        val norm = FloatArray(embedding.size) { embedding[it] * inv }
        sourceEmbedding = norm
    }

    fun updateTuning(
        detectInterval: Int,
        faceScale: Float,
        maskBlur: Float,
        swapOpacity: Float,
        mouthMask: Boolean,
        enhanceStrength: Float,
        colorMatch: Boolean,
    ) {
        this.detInterval = detectInterval.coerceIn(1, 4)
        this.faceScale = faceScale.coerceIn(0.92f, 1.08f)
        this.maskBlur = maskBlur.coerceIn(0.10f, 0.80f)
        this.swapOpacity = swapOpacity.coerceIn(0.10f, 1.0f)
        this.mouthMask = mouthMask
        this.enhanceStrength = enhanceStrength.coerceIn(0.0f, 1.0f)
        this.colorMatchEnabled = colorMatch
    }

    fun processFrame(
        uprightFrame: Bitmap,
        mirrorHorizontal: Boolean,
        onStats: ((Stats) -> Unit)? = null
    ): Bitmap {
        val emb = sourceEmbedding
        val hasWeights = mfsWeights != null
        if (!isLoaded || (!hasWeights && emb == null)) {
            return uprightFrame.copy(Bitmap.Config.ARGB_8888, false)
        }
        val t0 = System.nanoTime()
        var frameSwapped = false
        var frameMissed = false
        val result: Bitmap = synchronized(lock) {
            val dHandle = detHandle
            val sHandle = swapHandle
            if (dHandle == 0L || sHandle == 0L) {
                return uprightFrame.copy(Bitmap.Config.ARGB_8888, false)
            }

            val fw = uprightFrame.width
            val fh = uprightFrame.height
            ensureOutputBitmap(fw, fh)
            val canvas = outCanvas!!
            val targetOut = outBmp!!

            if (mirrorHorizontal) {
                canvas.save()
                canvas.scale(-1f, 1f, fw * 0.5f, fh * 0.5f)
                canvas.drawBitmap(uprightFrame, 0f, 0f, null)
                canvas.restore()
            } else {
                canvas.drawBitmap(uprightFrame, 0f, 0f, null)
            }

            val tDet0 = System.nanoTime()
            if (fw != lastFrameW || fh != lastFrameH || mirrorHorizontal != lastMirror) {
                kpsFilter.reset()
                lastSmoothKps = null
                detFrameCounter = 0
                consecutiveMisses = 0
                lastFaceSeenNs = 0L
                lastFrameW = fw
                lastFrameH = fh
                lastMirror = mirrorHorizontal
            }
            detFrameCounter++
            val interval = detInterval.coerceIn(1, 4)
            val smoothKps = if (lastSmoothKps != null && (detFrameCounter % interval) != 0) {
                lastSmoothKps!!
            } else {
                val kps = detectLargestFace(dHandle, targetOut)
                if (kps != null) {
                    val nowSec = System.nanoTime() * 1e-9
                    val eyeDist = max(32.0f, hypot(kps[2] - kps[0], kps[3] - kps[1]))
                    val smoothed = kpsFilter.filter(kps, nowSec, scaleNorm = eyeDist.toDouble())
                    lastSmoothKps = smoothed
                    lastFaceSeenNs = System.nanoTime()
                    consecutiveMisses = 0
                    smoothed
                } else {
                    val nowCheckNs = System.nanoTime()
                    if (lastSmoothKps != null && consecutiveMisses < 1 && (nowCheckNs - lastFaceSeenNs) <= 450_000_000L) {
                        consecutiveMisses++
                        lastSmoothKps!!
                    } else {
                        frameMissed = true
                        kpsFilter.reset()
                        lastSmoothKps = null
                        consecutiveMisses = 0
                        return@synchronized targetOut.copy(Bitmap.Config.ARGB_8888, false)
                    }
                }
            }
            val detMs = (System.nanoTime() - tDet0) / 1e6
            lastDetMs = detMs

            val affine = estimateSimilarity2x3(smoothKps, arcface256)
                ?: return@synchronized targetOut.copy(Bitmap.Config.ARGB_8888, false)
            val fwdMatrix = Matrix().apply {
                setValues(
                    floatArrayOf(
                        affine[0], affine[1], affine[2],
                        affine[3], affine[4], affine[5],
                        0f, 0f, 1f
                    )
                )
            }
            val invMatrix = Matrix()
            if (!fwdMatrix.invert(invMatrix)) return@synchronized targetOut.copy(Bitmap.Config.ARGB_8888, false)
            val curScale = faceScale
            if (abs(curScale - 1.0f) > 1e-3f) {
                invMatrix.preScale(curScale, curScale, swapSize * 0.5f, swapSize * 0.52f)
            }

            // Warp 256x256 face crop
            cropCanvas.drawColor(Color.BLACK)
            cropCanvas.drawBitmap(targetOut, fwdMatrix, filterPaint)

            // Run MobileFaceSwap
            val tSwap0 = System.nanoTime()
            if (!runSwapper(sHandle, emb ?: FloatArray(0))) {
                Log.w("VisageWeaveLocal", "runSwapper returned false!")
                return@synchronized targetOut.copy(Bitmap.Config.ARGB_8888, false)
            }
            val swapMs = (System.nanoTime() - tSwap0) / 1e6
            lastSwapMs = swapMs
            frameSwapped = true

            // Rebuild parameterized yaw-adaptive feather + oral cutout mask if tuning or head yaw changed
            val curBlur = maskBlur
            val curOpacity = swapOpacity
            val curMouth = mouthMask
            val yawRatio = estimateYawRatio(smoothKps, affine)
            val yawQ = kotlin.math.round(yawRatio * 10.0f).toInt()
            if (abs(curBlur - cachedMaskBlur) > 1e-3f ||
                abs(curOpacity - cachedSwapOpacity) > 1e-3f ||
                curMouth != cachedMouthMask ||
                yawQ != cachedYawQ
            ) {
                featherMaskBmp.recycle()
                featherMaskBmp = buildFeatheredMask(swapSize, curBlur, curOpacity, curMouth, yawQ / 10.0f)
                cachedMaskBlur = curBlur
                cachedSwapOpacity = curOpacity
                cachedMouthMask = curMouth
                cachedYawQ = yawQ
            }

            // Apply feathered elliptical alpha mask to swapped face
            maskedCanvas.drawColor(Color.TRANSPARENT, PorterDuff.Mode.CLEAR)
            maskedCanvas.drawBitmap(swappedBmp, 0f, 0f, null)
            maskedCanvas.drawBitmap(featherMaskBmp, 0f, 0f, maskPaint)

            // Paste back onto upright output frame via inverse affine Matrix
            canvas.drawBitmap(maskedBmp, invMatrix, filterPaint)
            // Return an owned copy while holding lock so concurrent release() can never recycle a live caller bitmap
            targetOut.copy(Bitmap.Config.ARGB_8888, false)
        }

        val inferMs = (System.nanoTime() - t0) / 1e6
        emaInferMs = if (emaInferMs <= 0.0) inferMs else (emaInferMs * 0.8 + inferMs * 0.2)
        frameCount++
        if (frameSwapped) windowSwappedCount++
        if (frameMissed) windowMissCount++
        val nowNs = System.nanoTime()
        if (windowStartNs == 0L) windowStartNs = nowNs
        val elapsedSec = (nowNs - windowStartNs) / 1e9
        if (elapsedSec >= 1.0) {
            val fps = frameCount / elapsedSec
            val swapRate = if (frameCount > 0) windowSwappedCount * 100.0 / frameCount else 0.0
            Log.i(
                "VisageWeaveLocal",
                String.format(
                    "[VW-METRICS] platform=android mode=local model=hyperswap_1a_256 accel=%s fps=%.1f swap_rate=%.1f%% infer_ms=%.1f det_ms=%.1f swap_ms=%.1f miss=%d frames=%d",
                    activeAccelerator,
                    fps,
                    swapRate,
                    emaInferMs,
                    lastDetMs,
                    lastSwapMs,
                    windowMissCount,
                    frameCount
                )
            )
            frameCount = 0
            windowSwappedCount = 0
            windowMissCount = 0
            windowStartNs = nowNs
            onStats?.invoke(Stats(fps = fps, inferMs = emaInferMs, accelerator = activeAccelerator))
        }
        return result
    }

    fun release() {
        synchronized(lock) {
            loadEpoch++
            releaseSessionsLocked()
            isLoaded = false
            outBmp?.recycle()
            outBmp = null
            outCanvas = null
        }
    }

    private fun releaseSessionsLocked() {
        if (detHandle != 0L) {
            try { MnnBridge.nativeReleaseSession(detHandle) } catch (_: Throwable) {}
            detHandle = 0L
        }
        if (swapHandle != 0L) {
            try { MnnBridge.nativeReleaseSession(swapHandle) } catch (_: Throwable) {}
            swapHandle = 0L
        }
    }

    private fun createMnnSessionWithFallback(modelFile: File, precisionMode: Int): Pair<Long, String> {
        if (!modelFile.isFile || modelFile.length() <= 0L) {
            throw IllegalStateException("Missing or empty model file: ${modelFile.name}")
        }
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
        Log.i("VisageWeaveMNN", "Loading ${modelFile.name} (${modelFile.length()} bytes) on SDK=${Build.VERSION.SDK_INT}")
        val backends = intArrayOf(
            MnnBridge.BACKEND_CPU,
            MnnBridge.BACKEND_VULKAN,
            MnnBridge.BACKEND_OPENCL,
        )
        for (mode in backends) {
            val handle = MnnBridge.nativeCreateSession(modelFile.absolutePath, mode, threads, precisionMode)
            if (handle != 0L) {
                val accel = MnnBridge.nativeGetBackendName(handle)
                Log.i("VisageWeaveMNN", "Loaded ${modelFile.name} on $accel")
                return handle to accel
            }
        }
        throw IllegalStateException("Failed to initialize MNN session for ${modelFile.name}")
    }

    private fun ensureOutputBitmap(w: Int, h: Int) {
        val existing = outBmp
        if (existing == null || existing.width != w || existing.height != h) {
            existing?.recycle()
            val fresh = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            outBmp = fresh
            outCanvas = Canvas(fresh)
        }
    }

    private fun detectLargestFace(handle: Long, frame: Bitmap): FloatArray? {
        val fw = frame.width.toFloat()
        val fh = frame.height.toFloat()
        val scale = min(detSize / fw, detSize / fh)
        val newW = (fw * scale).toInt().coerceAtLeast(1)
        val newH = (fh * scale).toInt().coerceAtLeast(1)

        detCanvas.drawColor(Color.BLACK)
        val m = Matrix().apply { setScale(newW / fw, newH / fh) }
        detCanvas.drawBitmap(frame, m, filterPaint)
        detBmp.getPixels(detPixels, 0, detSize, 0, 0, detSize, detSize)

        val plane = detSize * detSize
        val invStd = 1.0f / 128.0f
        for (i in 0 until plane) {
            val px = detPixels[i]
            val r = ((px shr 16) and 0xFF)
            val g = ((px shr 8) and 0xFF)
            val b = (px and 0xFF)
            detFloat[i] = (r - 127.5f) * invStd
            detFloat[plane + i] = (g - 127.5f) * invStd
            detFloat[2 * plane + i] = (b - 127.5f) * invStd
        }

        val outArrays = arrayOfNulls<FloatArray>(9)
        if (!MnnBridge.nativeRunDet(handle, detFloat, detSize, outArrays)) {
            return null
        }
        return decodeScrfdLargestFace(outArrays, scale)
    }

    private fun decodeScrfdLargestFace(outArrays: Array<FloatArray?>, scale: Float): FloatArray? {
        val strides = intArrayOf(8, 16, 32)
        val scoreThresh = 0.32f
        val invScale = 1.0f / scale
        var bestArea = -1f
        var bestKps: FloatArray? = null

        for (si in strides.indices) {
            val stride = strides[si]
            val feat = detSize / stride
            val n = feat * feat * 2
            val scores = outArrays[si] ?: continue
            val bboxes = outArrays[si + 3] ?: continue
            val kps = outArrays[si + 6] ?: continue
            if (scores.size < n || bboxes.size < n * 4 || kps.size < n * 10) continue

            for (idx in 0 until n) {
                val sc = scores[idx]
                if (sc < scoreThresh) continue
                val cell = idx / 2
                val cx = (cell % feat) * stride.toFloat()
                val cy = (cell / feat) * stride.toFloat()

                val bOff = idx * 4
                val x1 = (cx - bboxes[bOff] * stride) * invScale
                val y1 = (cy - bboxes[bOff + 1] * stride) * invScale
                val x2 = (cx + bboxes[bOff + 2] * stride) * invScale
                val y2 = (cy + bboxes[bOff + 3] * stride) * invScale
                val area = max(0f, x2 - x1) * max(0f, y2 - y1)
                if (area > bestArea) {
                    bestArea = area
                    val kOff = idx * 10
                    val pts = FloatArray(10)
                    for (p in 0 until 5) {
                        pts[p * 2] = (cx + kps[kOff + p * 2] * stride) * invScale
                        pts[p * 2 + 1] = (cy + kps[kOff + p * 2 + 1] * stride) * invScale
                    }
                    bestKps = pts
                }
            }
        }
        return bestKps
    }

    private fun runSwapper(handle: Long, emb: FloatArray): Boolean {
        cropBmp.getPixels(cropPixels, 0, swapSize, 0, 0, swapSize, swapSize)
        if (!MnnBridge.nativeRunSwapArgb(handle, emb, cropPixels, swappedPixels)) {
            return false
        }
        if (colorMatchEnabled) {
            applySkinToneColorMatch(cropPixels, swappedPixels, swapSize)
        }
        val enh = enhanceStrength
        if (enh > 0.02f) {
            applyDetailSharpen(swappedPixels, swapSize, enh)
        }
        swappedBmp.setPixels(swappedPixels, 0, swapSize, 0, 0, swapSize, swapSize)
        return true
    }

    /**
     * Fast (<0.3ms) elliptical-ROI mean/std color & luminance transfer so swapped face matches live lighting.
     */
    private fun applySkinToneColorMatch(targetPixels: IntArray, swapped: IntArray, size: Int) {
        val cx = size * 0.5f
        val cy = size * 0.52f
        val invRx = 1.0f / (size * 0.34f)
        val invRy = 1.0f / (size * 0.38f)

        var tSumR = 0.0; var tSumG = 0.0; var tSumB = 0.0
        var tSqR = 0.0; var tSqG = 0.0; var tSqB = 0.0
        var sSumR = 0.0; var sSumG = 0.0; var sSumB = 0.0
        var sSqR = 0.0; var sSqG = 0.0; var sSqB = 0.0
        var count = 0.0

        var y = 24
        while (y < size - 24) {
            val ny = (y - cy) * invRy
            val ny2 = ny * ny
            var x = 24
            while (x < size - 24) {
                val nx = (x - cx) * invRx
                if (nx * nx + ny2 <= 1.0f) {
                    val idx = y * size + x
                    val tp = targetPixels[idx]
                    val sp = swapped[idx]
                    val tr = ((tp shr 16) and 0xFF).toDouble()
                    val tg = ((tp shr 8) and 0xFF).toDouble()
                    val tb = (tp and 0xFF).toDouble()
                    val sr = ((sp shr 16) and 0xFF).toDouble()
                    val sg = ((sp shr 8) and 0xFF).toDouble()
                    val sb = (sp and 0xFF).toDouble()
                    tSumR += tr; tSumG += tg; tSumB += tb
                    tSqR += tr * tr; tSqG += tg * tg; tSqB += tb * tb
                    sSumR += sr; sSumG += sg; sSumB += sb
                    sSqR += sr * sr; sSqG += sg * sg; sSqB += sb * sb
                    count += 1.0
                }
                x += 2
            }
            y += 2
        }
        if (count < 64.0) return

        val tmR = tSumR / count; val tmG = tSumG / count; val tmB = tSumB / count
        val smR = sSumR / count; val smG = sSumG / count; val smB = sSumB / count
        val tsR = sqrt(max(1.0, tSqR / count - tmR * tmR))
        val tsG = sqrt(max(1.0, tSqG / count - tmG * tmG))
        val tsB = sqrt(max(1.0, tSqB / count - tmB * tmB))
        val ssR = sqrt(max(1.0, sSqR / count - smR * smR))
        val ssG = sqrt(max(1.0, sSqG / count - smG * smG))
        val ssB = sqrt(max(1.0, sSqB / count - smB * smB))

        val gR = (tsR / ssR).coerceIn(0.78, 1.28).toFloat()
        val gG = (tsG / ssG).coerceIn(0.78, 1.28).toFloat()
        val gB = (tsB / ssB).coerceIn(0.78, 1.28).toFloat()
        val fSmR = smR.toFloat(); val fSmG = smG.toFloat(); val fSmB = smB.toFloat()
        val fTmR = tmR.toFloat(); val fTmG = tmG.toFloat(); val fTmB = tmB.toFloat()
        val strength = 0.82f
        val invStr = 1.0f - strength

        val plane = size * size
        for (i in 0 until plane) {
            val sp = swapped[i]
            val sr = ((sp shr 16) and 0xFF).toFloat()
            val sg = ((sp shr 8) and 0xFF).toFloat()
            val sb = (sp and 0xFF).toFloat()
            val mr = (sr - fSmR) * gR + fTmR
            val mg = (sg - fSmG) * gG + fTmG
            val mb = (sb - fSmB) * gB + fTmB
            val r = (sr * invStr + mr * strength).toInt().coerceIn(0, 255)
            val g = (sg * invStr + mg * strength).toInt().coerceIn(0, 255)
            val b = (sb * invStr + mb * strength).toInt().coerceIn(0, 255)
            swapped[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
    }

    /**
     * Exact 2D similarity transform (scale + rotation + translation) via Umeyama closed-form.
     * Maps 5 source landmarks [x0, y0, ..., x4, y4] -> 5 destination landmarks.
     */
    private fun estimateSimilarity2x3(src: FloatArray, dst: Array<FloatArray>): FloatArray? {
        var meanSx = 0.0
        var meanSy = 0.0
        var meanDx = 0.0
        var meanDy = 0.0
        for (i in 0 until 5) {
            meanSx += src[i * 2]
            meanSy += src[i * 2 + 1]
            meanDx += dst[i][0]
            meanDy += dst[i][1]
        }
        meanSx /= 5.0
        meanSy /= 5.0
        meanDx /= 5.0
        meanDy /= 5.0

        var varS = 0.0
        var aSum = 0.0
        var bSum = 0.0
        for (i in 0 until 5) {
            val sx = src[i * 2] - meanSx
            val sy = src[i * 2 + 1] - meanSy
            val dx = dst[i][0] - meanDx
            val dy = dst[i][1] - meanDy
            varS += sx * sx + sy * sy
            aSum += sx * dx + sy * dy
            bSum += sx * dy - sy * dx
        }
        if (varS < 1e-6) return null
        val a = aSum / varS
        val b = bSum / varS
        val tx = meanDx - (a * meanSx - b * meanSy)
        val ty = meanDy - (b * meanSx + a * meanSy)
        return floatArrayOf(
            a.toFloat(), (-b).toFloat(), tx.toFloat(),
            b.toFloat(), a.toFloat(), ty.toFloat()
        )
    }

    private fun applyDetailSharpen(pixels: IntArray, size: Int, strength: Float) {
        val gain = (strength * 0.65f).coerceIn(0f, 0.65f)
        System.arraycopy(pixels, 0, sharpenTmp, 0, size * size)
        val margin = 20
        for (y in margin until (size - margin)) {
            val row = y * size
            for (x in margin until (size - margin)) {
                val i = row + x
                val c = sharpenTmp[i]
                val l = sharpenTmp[i - 1]
                val r = sharpenTmp[i + 1]
                val u = sharpenTmp[i - size]
                val d = sharpenTmp[i + size]
                val cr = (c shr 16) and 0xFF
                val cg = (c shr 8) and 0xFF
                val cb = c and 0xFF
                val blurR = (((l shr 16) and 0xFF) + ((r shr 16) and 0xFF) + ((u shr 16) and 0xFF) + ((d shr 16) and 0xFF)) shr 2
                val blurG = (((l shr 8) and 0xFF) + ((r shr 8) and 0xFF) + ((u shr 8) and 0xFF) + ((d shr 8) and 0xFF)) shr 2
                val blurB = ((l and 0xFF) + (r and 0xFF) + (u and 0xFF) + (d and 0xFF)) shr 2
                val nr = (cr + ((cr - blurR) * gain).toInt()).coerceIn(0, 255)
                val ng = (cg + ((cg - blurG) * gain).toInt()).coerceIn(0, 255)
                val nb = (cb + ((cb - blurB) * gain).toInt()).coerceIn(0, 255)
                pixels[i] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
            }
        }
    }

    private fun estimateYawRatio(kps: FloatArray, affine: FloatArray): Float {
        if (kps.size < 6 || affine.size < 6) return 0f
        val leX = affine[0] * kps[0] + affine[1] * kps[1] + affine[2]
        val reX = affine[0] * kps[2] + affine[1] * kps[3] + affine[2]
        val noseX = affine[0] * kps[4] + affine[1] * kps[5] + affine[2]
        val eyeSpan = abs(reX - leX)
        if (eyeSpan < 1f) return 0f
        val eyeMidX = 0.5f * (leX + reX)
        return ((noseX - eyeMidX) / eyeSpan).coerceIn(-1f, 1f)
    }

    private fun buildFeatheredMask(
        size: Int,
        blurFrac: Float,
        opacity: Float,
        preserveMouth: Boolean,
        yawRatio: Float = 0f
    ): Bitmap {
        val bmp = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(size * size)
        val cx = size * 0.5f
        val cy = size * 0.52f
        val absYaw = abs(yawRatio)
        val shrink = if (absYaw > 0.12f) min(0.15f, (absYaw - 0.12f) * 0.28f) else 0f
        val rxLeft = size * (0.40f - if (yawRatio < -0.12f) shrink else 0f)
        val rxRight = size * (0.40f - if (yawRatio > 0.12f) shrink else 0f)
        val ry = size * 0.44f
        val effBlur = blurFrac + min(0.15f, max(0f, absYaw - 0.15f) * 0.25f)
        val featherSpan = effBlur.coerceIn(0.08f, 0.65f)
        val maxAlpha = opacity.coerceIn(0.10f, 1.0f)
        val mCx = size * 0.50f
        val mCy = size * 0.74f
        val mRx = size * 0.14f
        val mRy = size * 0.075f
        for (y in 0 until size) {
            val ny = (y - cy) / ry
            val ny2 = ny * ny
            val row = y * size
            for (x in 0 until size) {
                val rx = if (x >= cx) rxRight else rxLeft
                val nx = (x - cx) / rx
                val dist = kotlin.math.sqrt(nx * nx + ny2)
                val t = ((1.0f - dist) / featherSpan).coerceIn(0.0f, 1.0f)
                var smooth = (t * t * (3.0f - 2.0f * t)) * maxAlpha
                if (preserveMouth) {
                    val mnx = (x - mCx) / mRx
                    val mny = (y - mCy) / mRy
                    val mDist = kotlin.math.sqrt(mnx * mnx + mny * mny)
                    if (mDist < 1.0f) {
                        val mt = mDist.coerceIn(0.0f, 1.0f)
                        val mouthKeep = 0.25f + 0.75f * (mt * mt * (3.0f - 2.0f * mt))
                        smooth *= mouthKeep
                    }
                }
                val a = (smooth * 255.0f).toInt().coerceIn(0, 255)
                pixels[row + x] = (a shl 24) or 0x00FFFFFF
            }
        }
        bmp.setPixels(pixels, 0, size, 0, 0, size, size)
        return bmp
    }

    private class OneEuroPointFilter(
        private val count: Int,
        private val minCutoff: Double,
        private val beta: Double,
        private val dCutoff: Double = 1.0
    ) {
        private var prevT: Double = -1.0
        private var prevX: DoubleArray? = null
        private var prevDx: DoubleArray? = null

        fun reset() {
            prevT = -1.0
            prevX = null
            prevDx = null
        }

        fun filter(values: FloatArray, tSec: Double, scaleNorm: Double = 100.0): FloatArray {
            val px = prevX
            val pdx = prevDx
            if (px == null || pdx == null || prevT < 0.0 || tSec <= prevT) {
                prevX = DoubleArray(count) { values[it].toDouble() }
                prevDx = DoubleArray(count)
                prevT = tSec
                return values.copyOf()
            }
            val dt = (tSec - prevT).coerceIn(1e-3, 0.25)
            prevT = tSec
            val norm = max(32.0, scaleNorm) / 100.0
            val out = FloatArray(count)
            val alphaD = alpha(dt, dCutoff)
            for (i in 0 until count) {
                val x = values[i].toDouble()
                val dx = ((x - px[i]) / norm) / dt
                val edx = pdx[i] + alphaD * (dx - pdx[i])
                pdx[i] = edx
                val cutoff = minCutoff + beta * abs(edx)
                val a = alpha(dt, cutoff)
                val ex = px[i] + a * (x - px[i])
                px[i] = ex
                out[i] = ex.toFloat()
            }
            return out
        }

        private fun alpha(dt: Double, cutoff: Double): Double {
            val tau = 1.0 / (2.0 * PI * cutoff)
            return 1.0 / (1.0 + tau / dt)
        }
    }
}
