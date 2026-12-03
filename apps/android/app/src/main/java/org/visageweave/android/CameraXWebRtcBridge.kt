package org.visageweave.android

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import org.webrtc.CapturerObserver
import org.webrtc.JavaI420Buffer
import org.webrtc.VideoFrame
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Single-owner CameraX manager: drives both local PreviewView and WebRTC CapturerObserver
 * from one camera session without opening the hardware twice.
 */
class CameraXWebRtcBridge(private val context: Context) {
    private var cameraProvider: ProcessCameraProvider? = null
    private var imageAnalysis: ImageAnalysis? = null
    private val analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val observerLock = Any()
    @Volatile
    private var capturerObserver: CapturerObserver? = null
    @Volatile
    private var localFrameHandler: ((Bitmap) -> Unit)? = null
    var lensFacing: Int = CameraSelector.LENS_FACING_FRONT
        private set

    fun setObserver(observer: CapturerObserver?) {
        synchronized(observerLock) {
            capturerObserver = observer
        }
    }

    fun setLocalFrameHandler(handler: ((Bitmap) -> Unit)?) {
        synchronized(observerLock) {
            localFrameHandler = handler
        }
    }

    fun start(lifecycleOwner: LifecycleOwner, previewView: PreviewView, onError: (String) -> Unit) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            try {
                val provider = future.get()
                cameraProvider = provider
                bindUseCases(provider, lifecycleOwner, previewView)
            } catch (e: Exception) {
                onError("CameraX init failed: ${e.message}")
            }
        }, ContextCompat.getMainExecutor(context))
    }

    fun flipCamera(lifecycleOwner: LifecycleOwner, previewView: PreviewView) {
        val prevFacing = lensFacing
        lensFacing = if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
            CameraSelector.LENS_FACING_BACK
        } else {
            CameraSelector.LENS_FACING_FRONT
        }
        val provider = cameraProvider ?: return
        try {
            bindUseCases(provider, lifecycleOwner, previewView)
        } catch (_: Exception) {
            lensFacing = prevFacing
            try {
                bindUseCases(provider, lifecycleOwner, previewView)
            } catch (_: Exception) { }
        }
    }

    fun updateTargetRotation(rotation: Int) {
        imageAnalysis?.targetRotation = rotation
    }

    private fun bindUseCases(
        provider: ProcessCameraProvider,
        lifecycleOwner: LifecycleOwner,
        previewView: PreviewView
    ) {
        provider.unbindAll()
        val selector = CameraSelector.Builder().requireLensFacing(lensFacing).build()
        val displayRot = previewView.display?.rotation ?: android.view.Surface.ROTATION_0
        val preview = Preview.Builder()
            .setTargetRotation(displayRot)
            .build().also {
                it.surfaceProvider = previewView.surfaceProvider
            }
        val prefs = context.getSharedPreferences("visageweave_prefs", Context.MODE_PRIVATE)
        val quality = prefs.getString("quality", "480p30") ?: "480p30"
        val targetSize = when {
            quality.startsWith("720p") -> Size(1280, 720)
            quality.startsWith("360p") -> Size(640, 360)
            else -> Size(854, 480)
        }
        val analysis = ImageAnalysis.Builder()
            .setTargetResolution(targetSize)
            .setTargetRotation(displayRot)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
            .build()
        imageAnalysis = analysis

        analysis.setAnalyzer(analysisExecutor) { image ->
            try {
                val localHandler = localFrameHandler
                if (localHandler != null) {
                    forwardToLocalEngine(image, localHandler)
                } else {
                    forwardToWebRtc(image)
                }
            } catch (_: Throwable) {
                // Never crash the app process on transient camera buffer edge cases
            } finally {
                image.close()
            }
        }
        provider.bindToLifecycle(lifecycleOwner, selector, preview, analysis)
    }

    private var ySrcCache = ByteArray(0)
    private var uSrcCache = ByteArray(0)
    private var vSrcCache = ByteArray(0)
    private var dstPlaneCache = ByteArray(0)

    private fun readPlaneBytes(buf: java.nio.ByteBuffer, cache: ByteArray): Pair<ByteArray, Int> {
        val dup = buf.duplicate()
        dup.clear()
        val len = dup.remaining()
        val arr = if (cache.size >= len) cache else ByteArray(len)
        dup.get(arr, 0, len)
        return arr to len
    }

    private fun forwardToLocalEngine(image: ImageProxy, handler: (Bitmap) -> Unit) {
        val rawBmp = image.toBitmap()
        val rot = ((image.imageInfo.rotationDegrees % 360) + 360) % 360
        if (rot == 0) {
            try {
                handler(rawBmp)
            } finally {
                rawBmp.recycle()
            }
            return
        }
        val m = Matrix().apply { postRotate(rot.toFloat()) }
        val upright = Bitmap.createBitmap(rawBmp, 0, 0, rawBmp.width, rawBmp.height, m, false)
        rawBmp.recycle()
        try {
            handler(upright)
        } finally {
            upright.recycle()
        }
    }

    private fun forwardToWebRtc(image: ImageProxy) {
        if (capturerObserver == null) return
        val w = image.width
        val h = image.height
        val rot = ((image.imageInfo.rotationDegrees % 360) + 360) % 360
        val outW = (if (rot == 90 || rot == 270) h else w) and 1.inv()
        val outH = (if (rot == 90 || rot == 270) w else h) and 1.inv()
        if (outW < 2 || outH < 2) return

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val (yArr, yLen) = readPlaneBytes(yPlane.buffer, ySrcCache)
        ySrcCache = yArr
        val (uArr, uLen) = readPlaneBytes(uPlane.buffer, uSrcCache)
        uSrcCache = uArr
        val (vArr, vLen) = readPlaneBytes(vPlane.buffer, vSrcCache)
        vSrcCache = vArr

        val i420 = JavaI420Buffer.allocate(outW, outH)
        rotatePlaneFast(
            src = yArr, srcLen = yLen,
            srcRowStride = yPlane.rowStride, srcPixStride = yPlane.pixelStride,
            srcW = w, srcH = h,
            dst = i420.dataY, dstRowStride = i420.strideY,
            dstW = outW, dstH = outH, rot = rot
        )
        rotatePlaneFast(
            src = uArr, srcLen = uLen,
            srcRowStride = uPlane.rowStride, srcPixStride = uPlane.pixelStride,
            srcW = w / 2, srcH = h / 2,
            dst = i420.dataU, dstRowStride = i420.strideU,
            dstW = outW / 2, dstH = outH / 2, rot = rot
        )
        rotatePlaneFast(
            src = vArr, srcLen = vLen,
            srcRowStride = vPlane.rowStride, srcPixStride = vPlane.pixelStride,
            srcW = w / 2, srcH = h / 2,
            dst = i420.dataV, dstRowStride = i420.strideV,
            dstW = outW / 2, dstH = outH / 2, rot = rot
        )

        // Pixels are already rotated upright into portrait/landscape matching display orientation,
        // so pass rotation = 0 (aiortc does not negotiate CVO RTP header extension).
        val frame = VideoFrame(i420, 0, image.imageInfo.timestamp)
        try {
            synchronized(observerLock) {
                capturerObserver?.onFrameCaptured(frame)
            }
        } finally {
            frame.release()
        }
    }

    private fun rotatePlaneFast(
        src: ByteArray,
        srcLen: Int,
        srcRowStride: Int,
        srcPixStride: Int,
        srcW: Int,
        srcH: Int,
        dst: java.nio.ByteBuffer,
        dstRowStride: Int,
        dstW: Int,
        dstH: Int,
        rot: Int,
    ) {
        val dstLimit = dst.capacity()
        val outSize = minOf(dstRowStride * dstH, dstLimit)
        if (outSize <= 0 || srcLen <= 0) return
        if (dstPlaneCache.size < outSize) {
            dstPlaneCache = ByteArray(outSize)
        }
        val out = dstPlaneCache
        when (rot) {
            90 -> {
                for (y in 0 until dstH) {
                    val dstRow = y * dstRowStride
                    val sx = y
                    if (sx >= srcW) continue
                    val sxOff = sx * srcPixStride
                    for (x in 0 until dstW) {
                        val sy = srcH - 1 - x
                        if (sy < 0) continue
                        val sIdx = sy * srcRowStride + sxOff
                        val dIdx = dstRow + x
                        if (sIdx in 0 until srcLen && dIdx < outSize) {
                            out[dIdx] = src[sIdx]
                        }
                    }
                }
            }
            180 -> {
                for (y in 0 until dstH) {
                    val dstRow = y * dstRowStride
                    val sy = srcH - 1 - y
                    if (sy < 0) continue
                    val srcRow = sy * srcRowStride
                    for (x in 0 until dstW) {
                        val sx = srcW - 1 - x
                        if (sx < 0) continue
                        val sIdx = srcRow + sx * srcPixStride
                        val dIdx = dstRow + x
                        if (sIdx in 0 until srcLen && dIdx < outSize) {
                            out[dIdx] = src[sIdx]
                        }
                    }
                }
            }
            270 -> {
                for (y in 0 until dstH) {
                    val dstRow = y * dstRowStride
                    val sx = srcW - 1 - y
                    if (sx < 0) continue
                    val sxOff = sx * srcPixStride
                    for (x in 0 until dstW) {
                        val sy = x
                        if (sy >= srcH) continue
                        val sIdx = sy * srcRowStride + sxOff
                        val dIdx = dstRow + x
                        if (sIdx in 0 until srcLen && dIdx < outSize) {
                            out[dIdx] = src[sIdx]
                        }
                    }
                }
            }
            else -> {
                for (y in 0 until dstH) {
                    val dstRow = y * dstRowStride
                    val srcRow = y * srcRowStride
                    if (srcPixStride == 1) {
                        val copyLen = minOf(dstW, srcLen - srcRow, outSize - dstRow)
                        if (copyLen > 0) {
                            System.arraycopy(src, srcRow, out, dstRow, copyLen)
                        }
                    } else {
                        for (x in 0 until dstW) {
                            val sIdx = srcRow + x * srcPixStride
                            val dIdx = dstRow + x
                            if (sIdx in 0 until srcLen && dIdx < outSize) {
                                out[dIdx] = src[sIdx]
                            }
                        }
                    }
                }
            }
        }
        val dstDup = dst.duplicate()
        dstDup.clear()
        dstDup.put(out, 0, outSize)
    }

    fun stop() {
        cameraProvider?.unbindAll()
    }

    fun release() {
        setObserver(null)
        stop()
        analysisExecutor.shutdownNow()
    }
}
