package org.visageweave.android

import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.asRequestBody
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.File
import java.util.concurrent.TimeUnit

class ApiClient(private val baseUrl: String, private val apiToken: String) {
    companion object {
        val sharedHttp: OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(15, TimeUnit.SECONDS)
            .writeTimeout(120, TimeUnit.SECONDS)
            .readTimeout(60, TimeUnit.SECONDS)
            .build()
    }

    private val http: OkHttpClient = sharedHttp

    private val jsonMedia = "application/json; charset=utf-8".toMediaType()

    fun getCapabilities(): JSONObject {
        val builder = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/capabilities")
            .get()
        if (apiToken.isNotBlank()) {
            builder.addHeader("Authorization", "Bearer $apiToken")
        }
        http.newCall(builder.build()).execute().use { res ->
            val body = res.body?.string() ?: "{}"
            if (!res.isSuccessful) error("Capabilities failed (${res.code}): $body")
            return JSONObject(body)
        }
    }

    fun uploadSourceAsset(jpegBytes: ByteArray): JSONObject {
        val body = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart(
                "file",
                "source.jpg",
                jpegBytes.toRequestBody("image/jpeg".toMediaType())
            )
            .build()
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/source-assets")
            .addHeader("Authorization", "Bearer $apiToken")
            .post(body)
            .build()
        http.newCall(req).execute().use { res ->
            val resp = res.body?.string() ?: "{}"
            if (!res.isSuccessful) error("Upload failed (${res.code}): $resp")
            return JSONObject(resp)
        }
    }

    fun uploadSourceAssets(jpegList: List<ByteArray>): JSONObject {
        if (jpegList.size <= 1) {
            return uploadSourceAsset(jpegList.first())
        }
        val builder = MultipartBody.Builder().setType(MultipartBody.FORM)
        jpegList.take(6).forEachIndexed { idx, bytes ->
            builder.addFormDataPart(
                "files",
                "source_$idx.jpg",
                bytes.toRequestBody("image/jpeg".toMediaType())
            )
        }
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/source-assets/blend")
            .addHeader("Authorization", "Bearer $apiToken")
            .post(builder.build())
            .build()
        http.newCall(req).execute().use { res ->
            val resp = res.body?.string() ?: "{}"
            if (!res.isSuccessful) error("Blend upload failed (${res.code}): $resp")
            return JSONObject(resp)
        }
    }

    fun createSession(
        assetId: String,
        quality: String = "480p30",
        enhanceStrength: Double = 0.35,
        colorMatch: Boolean = true,
        mouthMask: Boolean = false,
        swapOpacity: Double = 1.0,
        detectInterval: Int = 1,
        colorMatchMode: String = "lab",
        maskBlur: Double = 0.30,
        faceScale: Double = 1.0,
        targetFacePolicy: String = "largest",
        useOccluder: Boolean = true,
    ): JSONObject {
        val payload = JSONObject()
            .put("client_protocol_version", "1.0.0")
            .put("asset_id", assetId)
            .put("selected_face_index", 0)
            .put("quality", quality)
            .put("consent_acknowledged", true)
            .put("enhance_strength", enhanceStrength)
            .put("color_match", colorMatch)
            .put("color_match_mode", colorMatchMode)
            .put("mouth_mask", mouthMask)
            .put("swap_opacity", swapOpacity)
            .put("detect_interval", detectInterval)
            .put("mask_blur", maskBlur)
            .put("face_scale", faceScale)
            .put("target_face_policy", targetFacePolicy)
            .put("use_occluder", useOccluder)
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/sessions")
            .addHeader("Authorization", "Bearer $apiToken")
            .post(payload.toString().toRequestBody(jsonMedia))
            .build()
        http.newCall(req).execute().use { res ->
            val resp = res.body?.string() ?: "{}"
            if (!res.isSuccessful) error("Create session failed (${res.code}): $resp")
            return JSONObject(resp)
        }
    }

    fun sendOffer(sessionId: String, sessionToken: String, sdp: String): JSONObject {
        val payload = JSONObject().put("sdp", sdp).put("type", "offer")
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/sessions/$sessionId/offer")
            .addHeader("Authorization", "Bearer $sessionToken")
            .post(payload.toString().toRequestBody(jsonMedia))
            .build()
        http.newCall(req).execute().use { res ->
            val resp = res.body?.string() ?: "{}"
            if (!res.isSuccessful) error("Offer failed (${res.code}): $resp")
            return JSONObject(resp)
        }
    }

    fun sendIce(sessionId: String, sessionToken: String, candidate: String, sdpMid: String?, mLine: Int) {
        val payload = JSONObject()
            .put("candidate", candidate)
            .put("sdpMid", sdpMid)
            .put("sdpMLineIndex", mLine)
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/sessions/$sessionId/ice")
            .addHeader("Authorization", "Bearer $sessionToken")
            .post(payload.toString().toRequestBody(jsonMedia))
            .build()
        http.newCall(req).execute().close()
    }

    fun patchSourceAsset(sessionId: String, sessionToken: String, assetId: String, faceIndex: Int = 0): JSONObject {
        val payload = JSONObject()
            .put("asset_id", assetId)
            .put("selected_face_index", faceIndex)
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/sessions/$sessionId/config")
            .addHeader("Authorization", "Bearer $sessionToken")
            .patch(payload.toString().toRequestBody(jsonMedia))
            .build()
        http.newCall(req).execute().use { res ->
            val resp = res.body?.string() ?: "{}"
            if (!res.isSuccessful) error("Hot-swap failed (${res.code}): $resp")
            return JSONObject(resp)
        }
    }

    fun patchConfig(sessionId: String, sessionToken: String, paused: Boolean): JSONObject {
        val payload = JSONObject().put("paused", paused)
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/sessions/$sessionId/config")
            .addHeader("Authorization", "Bearer $sessionToken")
            .patch(payload.toString().toRequestBody(jsonMedia))
            .build()
        http.newCall(req).execute().use { res ->
            return JSONObject(res.body?.string() ?: "{}")
        }
    }

    fun patchSessionTuning(
        sessionId: String,
        sessionToken: String,
        quality: String,
        enhanceStrength: Double,
        swapOpacity: Double,
        detectInterval: Int,
        colorMatch: Boolean,
        colorMatchMode: String,
        maskBlur: Double,
        faceScale: Double,
        mouthMask: Boolean,
        targetFacePolicy: String,
        useOccluder: Boolean,
    ): JSONObject {
        val payload = JSONObject()
            .put("quality", quality)
            .put("enhance_strength", enhanceStrength)
            .put("swap_opacity", swapOpacity)
            .put("detect_interval", detectInterval)
            .put("color_match", colorMatch)
            .put("color_match_mode", colorMatchMode)
            .put("mask_blur", maskBlur)
            .put("face_scale", faceScale)
            .put("mouth_mask", mouthMask)
            .put("target_face_policy", targetFacePolicy)
            .put("use_occluder", useOccluder)
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/sessions/$sessionId/config")
            .addHeader("Authorization", "Bearer $sessionToken")
            .patch(payload.toString().toRequestBody(jsonMedia))
            .build()
        http.newCall(req).execute().use { res ->
            val resp = res.body?.string() ?: "{}"
            if (!res.isSuccessful) error("Patch tuning failed (${res.code}): $resp")
            return JSONObject(resp)
        }
    }

    fun getStatus(sessionId: String, sessionToken: String): JSONObject {
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/sessions/$sessionId")
            .addHeader("Authorization", "Bearer $sessionToken")
            .get()
            .build()
        http.newCall(req).execute().use { res ->
            return JSONObject(res.body?.string() ?: "{}")
        }
    }

    fun deleteSession(sessionId: String, sessionToken: String) {
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/sessions/$sessionId")
            .addHeader("Authorization", "Bearer $sessionToken")
            .delete()
            .build()
        http.newCall(req).execute().close()
    }

    fun uploadTargetFile(file: File, filename: String, mimeType: String): JSONObject {
        val body = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("file", filename, file.asRequestBody(mimeType.toMediaType()))
            .build()
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/target-assets")
            .addHeader("Authorization", "Bearer $apiToken")
            .post(body)
            .build()
        http.newCall(req).execute().use { res ->
            val resp = res.body?.string() ?: "{}"
            if (!res.isSuccessful) error("Target upload failed (${res.code}): $resp")
            return JSONObject(resp)
        }
    }

    fun uploadTargetAsset(bytes: ByteArray, filename: String, mimeType: String): JSONObject {
        val body = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("file", filename, bytes.toRequestBody(mimeType.toMediaType()))
            .build()
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/target-assets")
            .addHeader("Authorization", "Bearer $apiToken")
            .post(body)
            .build()
        http.newCall(req).execute().use { res ->
            val resp = res.body?.string() ?: "{}"
            if (!res.isSuccessful) error("Target upload failed (${res.code}): $resp")
            return JSONObject(resp)
        }
    }

    fun createJob(
        sourceAssetId: String,
        targetAssetId: String,
        enhanceStrength: Double = 0.35,
        colorMatch: Boolean = true,
        mouthMask: Boolean = false,
        swapOpacity: Double = 1.0,
        detectInterval: Int = 1,
        colorMatchMode: String = "lab",
        maskBlur: Double = 0.30,
        faceScale: Double = 1.0,
        targetFacePolicy: String = "largest",
        useOccluder: Boolean = true,
    ): JSONObject {
        val payload = JSONObject()
            .put("client_protocol_version", "1.0.0")
            .put("source_asset_id", sourceAssetId)
            .put("target_asset_id", targetAssetId)
            .put("selected_face_index", 0)
            .put("consent_acknowledged", true)
            .put("enhance_strength", enhanceStrength)
            .put("color_match", colorMatch)
            .put("mouth_mask", mouthMask)
            .put("swap_opacity", swapOpacity)
            .put("detect_interval", detectInterval)
            .put("color_match_mode", colorMatchMode)
            .put("mask_blur", maskBlur)
            .put("face_scale", faceScale)
            .put("target_face_policy", targetFacePolicy)
            .put("use_occluder", useOccluder)
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/jobs")
            .addHeader("Authorization", "Bearer $apiToken")
            .post(payload.toString().toRequestBody(jsonMedia))
            .build()
        http.newCall(req).execute().use { res ->
            val resp = res.body?.string() ?: "{}"
            if (!res.isSuccessful) error("Create job failed (${res.code}): $resp")
            return JSONObject(resp)
        }
    }

    fun getJob(jobId: String): JSONObject {
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/jobs/$jobId")
            .addHeader("Authorization", "Bearer $apiToken")
            .get()
            .build()
        http.newCall(req).execute().use { res ->
            val resp = res.body?.string() ?: "{}"
            if (!res.isSuccessful) error("Get job failed (${res.code}): $resp")
            return JSONObject(resp)
        }
    }

    fun cancelJob(jobId: String) {
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/jobs/$jobId")
            .addHeader("Authorization", "Bearer $apiToken")
            .delete()
            .build()
        http.newCall(req).execute().close()
    }

    fun downloadJobOutput(jobId: String, destFile: java.io.File) {
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/jobs/$jobId/output")
            .addHeader("Authorization", "Bearer $apiToken")
            .get()
            .build()
        http.newCall(req).execute().use { res ->
            if (!res.isSuccessful) error("Download failed (${res.code})")
            res.body?.byteStream()?.use { input ->
                destFile.outputStream().use { output -> input.copyTo(output) }
            }
        }
    }

    fun fetchSourceEmbedding(assetId: String, faceIndex: Int = 0, targetModel: String = "hyperswap"): FloatArray {
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/source-assets/$assetId/embedding?face_index=$faceIndex&target_model=$targetModel")
            .addHeader("Authorization", "Bearer $apiToken")
            .get()
            .build()
        http.newCall(req).execute().use { res ->
            val resp = res.body?.string() ?: "{}"
            if (!res.isSuccessful) error("Embedding failed (${res.code}): $resp")
            val arr = JSONObject(resp).getJSONArray("embedding")
            val out = FloatArray(arr.length())
            for (i in 0 until arr.length()) {
                out[i] = arr.getDouble(i).toFloat()
            }
            return out
        }
    }

    fun fetchMobileFaceSwapWeights(jpegBytes: ByteArray, faceIndex: Int = 0): FloatArray {
        val body = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("file", "source.jpg", jpegBytes.toRequestBody("image/jpeg".toMediaType()))
            .build()
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/mobile-models/mobilefaceswap-weights?face_index=$faceIndex")
            .addHeader("Authorization", "Bearer $apiToken")
            .post(body)
            .build()
        http.newCall(req).execute().use { res ->
            if (!res.isSuccessful) {
                val msg = res.body?.string() ?: ""
                error("MobileFaceSwap weights failed (${res.code}): $msg")
            }
            val raw = res.body?.bytes() ?: error("Empty weights response")
            val fb = java.nio.ByteBuffer.wrap(raw).order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            val out = FloatArray(fb.remaining())
            fb.get(out)
            return out
        }
    }

    fun listMobileModels(platform: String = "android"): JSONObject {
        val req = Request.Builder()
            .url("${baseUrl.trimEnd('/')}/v1/mobile-models?platform=$platform")
            .addHeader("Authorization", "Bearer $apiToken")
            .get()
            .build()
        http.newCall(req).execute().use { res ->
            val resp = res.body?.string() ?: "{}"
            if (!res.isSuccessful) error("List mobile models failed (${res.code}): $resp")
            return JSONObject(resp)
        }
    }
}
