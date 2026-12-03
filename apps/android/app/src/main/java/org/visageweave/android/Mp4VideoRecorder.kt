package org.visageweave.android

import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import org.webrtc.VideoFrame
import org.webrtc.VideoSink
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.Executors

/**
 * Hardware-accelerated H.264 MP4 recorder implementing WebRTC VideoSink.
 * Replaces raw uncompressed .y4m VideoFileRenderer with standard .mp4 output.
 */
class Mp4VideoRecorder(private val outFile: File) : VideoSink {
    private val encoderExecutor = Executors.newSingleThreadExecutor()
    private var codec: MediaCodec? = null
    private var muxer: MediaMuxer? = null
    private var trackIndex = -1
    private var muxerStarted = false
    private var width = 0
    private var height = 0
    private var startNs = -1L
    private var lastPtsUs = -1L
    private var bitmapPixels = IntArray(0)
    private val submitLock = Any()
    @Volatile
    private var stopped = false

    override fun onFrame(frame: VideoFrame) {
        synchronized(submitLock) {
            if (stopped) return
            frame.retain()
            try {
                encoderExecutor.execute {
                    try {
                        if (!stopped) encodeFrame(frame)
                    } finally {
                        frame.release()
                    }
                }
            } catch (_: java.util.concurrent.RejectedExecutionException) {
                frame.release()
            }
        }
    }

    private val pendingBitmapFrames = java.util.concurrent.atomic.AtomicInteger(0)

    /** Record a local on-device swapped Bitmap directly into H.264 MP4 without WebRTC compression. */
    fun onBitmapFrame(bitmap: Bitmap, timestampNs: Long) {
        synchronized(submitLock) {
            if (stopped) return
            // Drop frame if encoder lags behind (>3 queued frames) to prevent unbounded Bitmap OOM
            if (pendingBitmapFrames.get() >= 3) return
            val copy = bitmap.copy(Bitmap.Config.ARGB_8888, false)
            pendingBitmapFrames.incrementAndGet()
            try {
                encoderExecutor.execute {
                    try {
                        if (!stopped) encodeBitmapFrame(copy, timestampNs)
                    } finally {
                        copy.recycle()
                        pendingBitmapFrames.decrementAndGet()
                    }
                }
            } catch (_: java.util.concurrent.RejectedExecutionException) {
                copy.recycle()
                pendingBitmapFrames.decrementAndGet()
            }
        }
    }

    private fun encodeBitmapFrame(bmp: Bitmap, timestampNs: Long) {
        ensureInitialized(bmp.width, bmp.height, 0)
        val enc = codec ?: return
        val frameW = (bmp.width and 1.inv()).coerceAtLeast(2)
        val frameH = (bmp.height and 1.inv()).coerceAtLeast(2)
        if (frameW != width || frameH != height) return
        val inIdx = enc.dequeueInputBuffer(10_000)
        if (inIdx >= 0) {
            val need = width * height
            if (bitmapPixels.size < need) bitmapPixels = IntArray(need)
            bmp.getPixels(bitmapPixels, 0, width, 0, 0, width, height)
            val img = enc.getInputImage(inIdx)
            if (img != null) {
                writeArgbToYuvImage(bitmapPixels, img)
            } else {
                val buf = enc.getInputBuffer(inIdx)
                if (buf != null) writeArgbToYuvBuffer(bitmapPixels, buf)
            }
            if (startNs < 0) startNs = timestampNs
            val rawPtsUs = ((timestampNs - startNs) / 1000L).coerceAtLeast(0L)
            val ptsUs = if (lastPtsUs >= 0 && rawPtsUs <= lastPtsUs) lastPtsUs + 1L else rawPtsUs
            lastPtsUs = ptsUs
            val size = width * height * 3 / 2
            enc.queueInputBuffer(inIdx, 0, size, ptsUs, 0)
        }
        drainEncoder(enc, endOfStream = false)
    }

    private fun writeArgbToYuvImage(argb: IntArray, dst: android.media.Image) {
        val planes = dst.planes
        val yBuf = planes[0].buffer; val yRowStride = planes[0].rowStride; val yPixStride = planes[0].pixelStride
        val uBuf = planes[1].buffer; val uRowStride = planes[1].rowStride; val uPixStride = planes[1].pixelStride
        val vBuf = planes[2].buffer; val vRowStride = planes[2].rowStride; val vPixStride = planes[2].pixelStride
        for (j in 0 until height) {
            val rowOff = j * width
            val yDstRow = j * yRowStride
            val uvRow = (j shr 1)
            for (i in 0 until width) {
                val px = argb[rowOff + i]
                val r = (px shr 16) and 0xFF
                val g = (px shr 8) and 0xFF
                val b = px and 0xFF
                val y = (((66 * r + 129 * g + 25 * b + 128) shr 8) + 16).coerceIn(0, 255)
                yBuf.put(yDstRow + i * yPixStride, y.toByte())
                if ((j and 1) == 0 && (i and 1) == 0) {
                    val u = (((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128).coerceIn(0, 255)
                    val v = (((112 * r - 94 * g - 18 * b + 128) shr 8) + 128).coerceIn(0, 255)
                    val uvCol = i shr 1
                    uBuf.put(uvRow * uRowStride + uvCol * uPixStride, u.toByte())
                    vBuf.put(uvRow * vRowStride + uvCol * vPixStride, v.toByte())
                }
            }
        }
    }

    private fun writeArgbToYuvBuffer(argb: IntArray, dst: ByteBuffer) {
        dst.clear()
        val planeSize = width * height
        val uOffset = planeSize
        val vOffset = planeSize + planeSize / 4
        for (j in 0 until height) {
            val rowOff = j * width
            for (i in 0 until width) {
                val px = argb[rowOff + i]
                val r = (px shr 16) and 0xFF
                val g = (px shr 8) and 0xFF
                val b = px and 0xFF
                val y = (((66 * r + 129 * g + 25 * b + 128) shr 8) + 16).coerceIn(0, 255)
                dst.put(rowOff + i, y.toByte())
                if ((j and 1) == 0 && (i and 1) == 0) {
                    val u = (((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128).coerceIn(0, 255)
                    val v = (((112 * r - 94 * g - 18 * b + 128) shr 8) + 128).coerceIn(0, 255)
                    val uvIdx = (j shr 1) * (width shr 1) + (i shr 1)
                    dst.put(uOffset + uvIdx, u.toByte())
                    dst.put(vOffset + uvIdx, v.toByte())
                }
            }
        }
    }

    private fun ensureInitialized(w: Int, h: Int, rotation: Int) {
        if (codec != null) return
        width = (w and 1.inv()).coerceAtLeast(2)
        height = (h and 1.inv()).coerceAtLeast(2)
        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            setInteger(MediaFormat.KEY_BIT_RATE, 2_000_000)
            setInteger(MediaFormat.KEY_FRAME_RATE, 24)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }
        val enc = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
        enc.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        enc.start()
        codec = enc
        muxer = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4).apply {
            val normalizedRot = ((rotation % 360) + 360) % 360
            if (normalizedRot in setOf(0, 90, 180, 270)) {
                setOrientationHint(normalizedRot)
            }
        }
    }

    private fun encodeFrame(frame: VideoFrame) {
        val i420 = frame.buffer.toI420() ?: return
        try {
            ensureInitialized(i420.width, i420.height, frame.rotation)
            val enc = codec ?: return
            val frameW = (i420.width and 1.inv()).coerceAtLeast(2)
            val frameH = (i420.height and 1.inv()).coerceAtLeast(2)
            if (frameW != width || frameH != height) {
                return
            }
            val inIdx = enc.dequeueInputBuffer(10_000)
            if (inIdx >= 0) {
                val img = enc.getInputImage(inIdx)
                if (img != null) {
                    copyI420ToImage(i420, img)
                } else {
                    val buf = enc.getInputBuffer(inIdx)
                    if (buf != null) fillBufferI420(i420, buf)
                }
                if (startNs < 0) startNs = frame.timestampNs
                val rawPtsUs = ((frame.timestampNs - startNs) / 1000L).coerceAtLeast(0L)
                val ptsUs = if (lastPtsUs >= 0 && rawPtsUs <= lastPtsUs) lastPtsUs + 1L else rawPtsUs
                lastPtsUs = ptsUs
                val size = width * height * 3 / 2
                enc.queueInputBuffer(inIdx, 0, size, ptsUs, 0)
            }
            drainEncoder(enc, endOfStream = false)
        } finally {
            i420.release()
        }
    }

    private fun copyI420ToImage(src: VideoFrame.I420Buffer, dst: android.media.Image) {
        val planes = dst.planes
        copyPlane(src.dataY, src.strideY, planes[0].buffer, planes[0].rowStride, planes[0].pixelStride, width, height)
        copyPlane(src.dataU, src.strideU, planes[1].buffer, planes[1].rowStride, planes[1].pixelStride, width / 2, height / 2)
        copyPlane(src.dataV, src.strideV, planes[2].buffer, planes[2].rowStride, planes[2].pixelStride, width / 2, height / 2)
    }

    private fun copyPlane(
        src: ByteBuffer, srcStride: Int,
        dst: ByteBuffer, dstRowStride: Int, dstPixStride: Int,
        w: Int, h: Int
    ) {
        for (r in 0 until h) {
            val sOff = r * srcStride
            val dOff = r * dstRowStride
            if (dstPixStride == 1) {
                for (c in 0 until w) dst.put(dOff + c, src.get(sOff + c))
            } else {
                for (c in 0 until w) dst.put(dOff + c * dstPixStride, src.get(sOff + c))
            }
        }
    }

    private fun fillBufferI420(src: VideoFrame.I420Buffer, dst: ByteBuffer) {
        dst.clear()
        for (r in 0 until height) {
            for (c in 0 until width) dst.put(src.dataY.get(r * src.strideY + c))
        }
        for (r in 0 until height / 2) {
            for (c in 0 until width / 2) dst.put(src.dataU.get(r * src.strideU + c))
        }
        for (r in 0 until height / 2) {
            for (c in 0 until width / 2) dst.put(src.dataV.get(r * src.strideV + c))
        }
    }

    private fun drainEncoder(enc: MediaCodec, endOfStream: Boolean) {
        if (endOfStream) {
            try {
                val inIdx = enc.dequeueInputBuffer(10_000)
                if (inIdx >= 0) {
                    enc.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                }
            } catch (_: Exception) { }
        }
        val info = MediaCodec.BufferInfo()
        var eosRetries = 0
        while (true) {
            val outIdx = enc.dequeueOutputBuffer(info, if (endOfStream) 10_000 else 0)
            if (outIdx == MediaCodec.INFO_TRY_AGAIN_LATER) {
                if (!endOfStream || ++eosRetries >= 30) break
            } else if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                val m = muxer ?: break
                if (!muxerStarted) {
                    trackIndex = m.addTrack(enc.outputFormat)
                    m.start()
                    muxerStarted = true
                }
            } else if (outIdx >= 0) {
                eosRetries = 0
                val encoded = enc.getOutputBuffer(outIdx)
                if (encoded != null && (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0 && info.size > 0 && muxerStarted) {
                    encoded.position(info.offset)
                    encoded.limit(info.offset + info.size)
                    muxer?.writeSampleData(trackIndex, encoded, info)
                }
                enc.releaseOutputBuffer(outIdx, false)
                if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break
            }
        }
    }

    fun stop(): Boolean {
        synchronized(submitLock) {
            if (stopped) return false
            stopped = true
        }
        var wroteVideo = false
        try {
            encoderExecutor.submit {
                try {
                    codec?.let { enc ->
                        drainEncoder(enc, endOfStream = true)
                        enc.stop()
                        enc.release()
                    }
                    if (muxerStarted) {
                        muxer?.stop()
                        wroteVideo = true
                    }
                    muxer?.release()
                } catch (_: Exception) {
                } finally {
                    codec = null
                    muxer = null
                    muxerStarted = false
                }
            }.get(2, java.util.concurrent.TimeUnit.SECONDS)
        } catch (_: Exception) {
        } finally {
            encoderExecutor.shutdownNow()
        }
        if (!wroteVideo || !outFile.isFile || outFile.length() == 0L) {
            outFile.delete()
            return false
        }
        return true
    }
}
