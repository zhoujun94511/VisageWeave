package org.visageweave.android

import android.content.Context
import okhttp3.Call
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Manages streaming download, caching, and lifecycle of on-device ONNX models
 * (`det_10g.onnx` + `hyperswap_1a_256.onnx`) for Plan C zero-compression Live swap.
 */
class LocalModelManager(private val context: Context) {
    companion object {
        val REQUIRED_MODELS = listOf("scrfd_2.5g_fp16", "hyperswap_1a_256_fp16")
        val isGlobalDownloading = AtomicBoolean(false)
        @Volatile
        private var activeCall: Call? = null
        private val downloadClient: OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(20, TimeUnit.SECONDS)
            .readTimeout(600, TimeUnit.SECONDS)
            .writeTimeout(60, TimeUnit.SECONDS)
            .build()

        fun cancelActiveDownload() {
            activeCall?.cancel()
            activeCall = null
        }
    }

    private val modelsDir: File
        get() = File(context.filesDir, "visageweave_models").apply { mkdirs() }

    fun modelFile(name: String): File = File(modelsDir, "$name.mnn")

    fun isModelsReady(): Boolean = REQUIRED_MODELS.all { name ->
        val f = modelFile(name)
        f.isFile && f.length() > 1024L
    }

    fun totalDownloadedBytes(): Long = REQUIRED_MODELS.sumOf { name ->
        val f = modelFile(name)
        if (f.isFile) f.length() else 0L
    }

    fun clearModels() {
        modelsDir.listFiles()?.forEach { it.delete() }
    }

    fun downloadAllModels(
        baseUrl: String,
        apiToken: String,
        onProgress: (fraction: Float, message: String) -> Unit
    ) {
        if (!isGlobalDownloading.compareAndSet(false, true)) {
            error("Download already in progress")
        }
        try {
            val api = ApiClient(baseUrl, apiToken)
            onProgress(0.01f, context.getString(R.string.downloading_local_models))
            val manifest = api.listMobileModels("android")
            val arr = manifest.optJSONArray("models")
                ?: error("Server did not return Android ONNX model list")

            val available = HashMap<String, Pair<String, Long>>()
            for (i in 0 until arr.length()) {
                val obj = arr.getJSONObject(i)
                val name = obj.getString("name")
                val url = obj.getString("url")
                val size = obj.optLong("size_bytes", 0L)
                available[name] = url to size
            }

            val missing = REQUIRED_MODELS.filterNot { available.containsKey(it) }
            if (missing.isNotEmpty()) {
                error("Server missing required ONNX models: ${missing.joinToString()}")
            }

            val totalBytes = REQUIRED_MODELS.sumOf { available[it]?.second ?: 0L }.coerceAtLeast(1L)
            var downloadedSoFar = 0L
            val cleanBase = baseUrl.trimEnd('/')
            val buf = ByteArray(256 * 1024)

            for (name in REQUIRED_MODELS) {
                val (relUrl, expectedBytes) = available[name]!!
                val dest = modelFile(name)
                if (dest.isFile && expectedBytes > 0L && dest.length() == expectedBytes) {
                    downloadedSoFar += expectedBytes
                    val frac = (downloadedSoFar.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f)
                    onProgress(frac, "$name ✓")
                    continue
                }

                val fullUrl = if (relUrl.startsWith("http")) relUrl else "$cleanBase$relUrl"
                val req = Request.Builder()
                    .url(fullUrl)
                    .addHeader("Authorization", "Bearer $apiToken")
                    .get()
                    .build()

                val partFile = File(modelsDir, "$name.onnx.part")
                val call = downloadClient.newCall(req)
                activeCall = call
                try {
                    call.execute().use { res ->
                        if (!res.isSuccessful) {
                            error("Download $name failed (HTTP ${res.code})")
                        }
                        val body = res.body ?: error("Empty body for $name")
                        var lastReportMs = 0L
                        body.byteStream().use { input ->
                            partFile.outputStream().use { output ->
                                while (true) {
                                    val n = input.read(buf)
                                    if (n < 0) break
                                    output.write(buf, 0, n)
                                    downloadedSoFar += n
                                    val now = System.currentTimeMillis()
                                    if (now - lastReportMs >= 120L) {
                                        lastReportMs = now
                                        val frac = (downloadedSoFar.toFloat() / totalBytes.toFloat()).coerceIn(0f, 0.99f)
                                        val mb = downloadedSoFar / (1024f * 1024f)
                                        val totalMb = totalBytes / (1024f * 1024f)
                                        onProgress(frac, String.format("%s · %.1f / %.1f MB", name, mb, totalMb))
                                    }
                                }
                            }
                        }
                    }
                    if (dest.exists()) dest.delete()
                    if (!partFile.renameTo(dest)) {
                        partFile.copyTo(dest, overwrite = true)
                        partFile.delete()
                    }
                } catch (e: Throwable) {
                    partFile.delete()
                    throw e
                } finally {
                    activeCall = null
                }
            }
            onProgress(1.0f, context.getString(R.string.local_models_ready, totalDownloadedBytes() / (1024f * 1024f)))
        } finally {
            activeCall = null
            isGlobalDownloading.set(false)
        }
    }
}
