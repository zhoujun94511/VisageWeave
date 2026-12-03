package org.visageweave.android

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Outline
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.View
import android.view.ViewOutlineProvider
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import org.visageweave.android.databinding.ActivityMainBinding
import org.webrtc.DataChannel
import org.webrtc.DefaultVideoDecoderFactory
import org.webrtc.DefaultVideoEncoderFactory
import org.webrtc.EglBase
import org.webrtc.IceCandidate
import org.webrtc.MediaConstraints
import org.webrtc.MediaStream
import org.webrtc.PeerConnection
import org.webrtc.PeerConnectionFactory
import org.webrtc.RtpReceiver
import org.webrtc.SdpObserver
import org.webrtc.SessionDescription
import org.webrtc.VideoSource
import org.webrtc.VideoTrack
import java.io.ByteArrayOutputStream
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraBridge: CameraXWebRtcBridge
    private lateinit var localModelManager: LocalModelManager
    private val localOnnxEngine = LocalOnnxSwapEngine()
    private val eglBase: EglBase = EglBase.create()
    private val netExecutor = Executors.newFixedThreadPool(4)
    private val mainHandler = Handler(Looper.getMainLooper())
    private var lastDisplayedLocalBmp: Bitmap? = null
    @Volatile
    private var isLocalModeActive: Boolean = false

    private var peerFactory: PeerConnectionFactory? = null
    private var peerConnection: PeerConnection? = null
    private var videoSource: VideoSource? = null
    private var localVideoTrack: VideoTrack? = null
    @Volatile
    private var remoteVideoTrack: VideoTrack? = null
    @Volatile
    private var mp4Recorder: Mp4VideoRecorder? = null
    private var lastRecordedFile: File? = null

    private var sourceJpegList: List<ByteArray> = emptyList()
    private var targetBytes: ByteArray? = null
    private var targetFile: File? = null
    private var targetMime: String = "image/jpeg"
    private var targetFilename: String = "target.jpg"
    private var presetSourceNames: List<String> = listOf("source_02.webp")
    private var presetTargetNames: List<String> = listOf("target_01.webp")
    private val presetBitmapCache = java.util.concurrent.ConcurrentHashMap<String, android.graphics.Bitmap>()
    private var activeMode: String = "live" // live | image | video
    private var isRemoteBig: Boolean = true
    private var isImageFillMode: Boolean = false
    @Volatile
    private var activeJobId: String? = null
    @Volatile
    private var jobEpoch: Long = 0L
    @Volatile
    private var isJobStarting: Boolean = false
    @Volatile
    private var isPickingMedia: Boolean = false
    @Volatile
    private var isOpeningSettings: Boolean = false
    @Volatile
    private var isLivePaused: Boolean = false
    private var activeQualityPref: String = "480p30"
    @Volatile
    private var lastLocalAccel: String = "NNAPI"
    @Volatile
    private var sessionId: String? = null
    @Volatile
    private var sessionToken: String? = null
    @Volatile
    private var sessionEpoch: Long = 0L
    @Volatile
    private var isNegotiating: Boolean = false
    @Volatile
    private var isRecording = false

    private val permLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            cameraBridge.start(this, binding.localPreview) { err -> updateStatus(err) }
            updateStatus(getString(R.string.cam_ready))
        } else {
            updateStatus(getString(R.string.cam_denied), toast = true)
        }
    }

    private val settingsLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { res ->
        isOpeningSettings = false
        val clearedLocal = res.data?.getBooleanExtra("cleared_local_models", false) == true
        if (clearedLocal) {
            if (isLocalModeActive) {
                stopSession()
            }
            localOnnxEngine.release()
        }
        val prefs = getSharedPreferences("visageweave_prefs", Context.MODE_PRIVATE)
        binding.cbQuickMouthMask.isChecked = prefs.getBoolean("mouth_mask", false)
        binding.cbQuickManyFaces.isChecked = prefs.getBoolean("many_faces", false)
        syncActiveSessionSettings()
        if (res.resultCode == RESULT_OK && res.data?.getBooleanExtra("load_demo", false) == true) {
            loadPresetDemo()
        } else {
            loadDefaultPresetsIfNeeded()
        }
    }

    private val pickImageLauncher = registerForActivityResult(
        ActivityResultContracts.GetMultipleContents()
    ) { uris: List<Uri> ->
        isPickingMedia = false
        if (uris.isNotEmpty()) {
            val selectedUris = uris.take(6)
            netExecutor.execute {
                try {
                    val encoded = ArrayList<ByteArray>(selectedUris.size)
                    var previewBmp: Bitmap? = null
                    for (uri in selectedUris) {
                        val raw = contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: continue
                        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                        BitmapFactory.decodeByteArray(raw, 0, raw.size, bounds)
                        var sample = 1
                        val maxSide = maxOf(bounds.outWidth, bounds.outHeight)
                        while (maxSide / (sample * 2) >= 1280) {
                            sample *= 2
                        }
                        val opts = BitmapFactory.Options().apply { inSampleSize = sample }
                        val bmp = BitmapFactory.decodeByteArray(raw, 0, raw.size, opts)
                        if (bmp != null) {
                            val scale = minOf(1.0f, 1280f / maxOf(bmp.width, bmp.height))
                            val scaled = if (scale < 1.0f) {
                                Bitmap.createScaledBitmap(
                                    bmp,
                                    (bmp.width * scale).toInt().coerceAtLeast(1),
                                    (bmp.height * scale).toInt().coerceAtLeast(1),
                                    true
                                )
                            } else bmp
                            val baos = ByteArrayOutputStream()
                            scaled.compress(Bitmap.CompressFormat.JPEG, 88, baos)
                            encoded.add(baos.toByteArray())
                            if (previewBmp == null) {
                                previewBmp = scaled
                            } else if (scaled !== bmp) {
                                scaled.recycle()
                            }
                            if (bmp !== previewBmp) {
                                bmp.recycle()
                            }
                        } else {
                            encoded.add(raw)
                        }
                    }
                    if (encoded.isNotEmpty()) {
                        if (activeMode != "live" && (activeJobId != null || isJobStarting)) {
                            mainHandler.post { cancelFileJob() }
                        }
                        sourceJpegList = encoded; refreshFileStageToTarget()
                        previewBmp?.let { bmp ->
                            mainHandler.post { binding.ivSourceThumb.setImageBitmap(bmp) }
                        }
                        updateSourceLabel(encoded.size)
                        val statusMsg = if (encoded.size > 1) {
                            "${getString(R.string.source_selected)} (${encoded.size}x)"
                        } else {
                            getString(R.string.source_selected)
                        }
                        updateStatus(statusMsg, toast = true)
                        hotSwapSourceIfLive(encoded)
                    }
                } catch (e: Exception) {
                    updateStatus(getString(R.string.source_read_err, e.message ?: ""), toast = true)
                }
            }
        }
    }

    private val pickTargetLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) {
            if (activeJobId != null || isJobStarting) {
                cancelFileJob()
            }
            val modeSnapshot = activeMode
            netExecutor.execute {
                try {
                    val mime = contentResolver.getType(uri)
                        ?: if (modeSnapshot == "video") "video/mp4" else "image/jpeg"
                    val isVid = mime.startsWith("video/") || modeSnapshot == "video"
                    val ext = if (isVid) "mp4" else "jpg"
                    val dir = File(cacheDir, "uploads").apply { mkdirs() }
                    dir.listFiles()?.forEach { f ->
                        if (f.name.startsWith("target_")) f.delete()
                    }
                    val outFile = File(dir, "target_${System.currentTimeMillis()}.$ext")
                    contentResolver.openInputStream(uri)?.use { input ->
                        outFile.outputStream().use { output -> input.copyTo(output) }
                    }
                    targetFile = outFile
                    targetBytes = null
                    targetMime = mime
                    targetFilename = outFile.name
                    lastRecordedFile = null
                    if (!isVid) {
                        val bmp = BitmapFactory.decodeFile(outFile.absolutePath)
                        if (bmp != null) {
                            mainHandler.post {
                                binding.btnSecondary.text = getString(R.string.pick_target)
                                binding.vvJobResult.stopPlayback()
                                binding.vvJobResult.visibility = View.GONE
                                showJobImage(bmp)
                                binding.emptyCardWrap.visibility = View.GONE
                                binding.tvStageEmpty.visibility = View.GONE
                            }
                        }
                    } else {
                        mainHandler.post {
                            binding.btnSecondary.text = getString(R.string.pick_target)
                            hideJobImage()
                            binding.emptyCardWrap.visibility = View.GONE
                            binding.tvStageEmpty.visibility = View.GONE
                            binding.vvJobResult.visibility = View.VISIBLE
                            val mc = android.widget.MediaController(this)
                            mc.setAnchorView(binding.vvJobResult)
                            binding.vvJobResult.setMediaController(mc)
                            binding.vvJobResult.setVideoPath(outFile.absolutePath)
                            binding.vvJobResult.start()
                        }
                    }
                    updateStatus(getString(R.string.target_selected), toast = true)
                } catch (e: Exception) {
                    updateStatus(getString(R.string.job_error, e.message ?: ""), toast = true)
                }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT)
        )
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        setupEdgeToEdgeInsets()
        setupStudioVisuals()

        binding.remoteRenderer.init(eglBase.eglBaseContext, null)
        binding.remoteRenderer.setScalingType(org.webrtc.RendererCommon.ScalingType.SCALE_ASPECT_FILL)
        binding.remoteRenderer.setEnableHardwareScaler(true)
        binding.remoteRenderer.setMirror(true)
        initWebRtc()
        cameraBridge = CameraXWebRtcBridge(this)
        localModelManager = LocalModelManager(this)

        binding.btnSettings.setOnClickListener {
            isOpeningSettings = true
            settingsLauncher.launch(Intent(this, SettingsActivity::class.java))
        }
        val prefs = getSharedPreferences("visageweave_prefs", Context.MODE_PRIVATE)
        binding.cbQuickMouthMask.isChecked = prefs.getBoolean("mouth_mask", false)
        binding.cbQuickManyFaces.isChecked = prefs.getBoolean("many_faces", false)
        binding.cbQuickMouthMask.setOnCheckedChangeListener { _, checked ->
            prefs.edit().putBoolean("mouth_mask", checked).apply()
        }
        binding.cbQuickManyFaces.setOnCheckedChangeListener { _, checked ->
            prefs.edit().putBoolean("many_faces", checked).apply()
        }
        binding.btnModeLive.setOnClickListener { switchMode("live") }
        binding.btnModeImage.setOnClickListener { switchMode("image") }
        binding.btnModeVideo.setOnClickListener { switchMode("video") }
        binding.btnPickSourceWrap.setOnClickListener {
            isPickingMedia = true
            pickImageLauncher.launch("image/*")
        }
        binding.btnPresets.setOnClickListener { showSourcePickerDialog() }
        binding.btnFlipCamera.setOnClickListener {
            cameraBridge.flipCamera(this, binding.localPreview)
            binding.remoteRenderer.setMirror(cameraBridge.lensFacing == CameraSelector.LENS_FACING_FRONT)
        }
        binding.btnFitToggle.setOnClickListener {
            isImageFillMode = !isImageFillMode
            applyImageFitMode()
        }
        binding.localPreview.setOnClickListener {
            if (isRemoteBig) swapPipViews()
        }
        binding.remoteRenderer.setOnClickListener {
            if (!isRemoteBig) swapPipViews()
        }
        binding.ivLocalOutput.setOnClickListener {
            if (!isRemoteBig) swapPipViews()
        }
        binding.stageContainer.addOnLayoutChangeListener { _, l, t, r, b, ol, ot, or, ob ->
            if ((r - l) != (or - ol) || (b - t) != (ob - ot)) {
                applyPipLayout()
            }
        }
        applyResponsiveLayout()
        applyPipLayout()

        binding.btnStartWrap.setOnClickListener {
            if (activeMode == "live") {
                if (sessionId != null || isNegotiating || isLocalModeActive) stopSession() else ensureConsentThenRun { startSession() }
            } else {
                if (activeJobId != null || isJobStarting) cancelFileJob() else ensureConsentThenRun { startFileJob() }
            }
        }

        binding.btnPause.setOnClickListener {
            togglePauseLive()
        }

        binding.btnSecondary.setOnClickListener {
            if (activeMode == "live") {
                if (!isRecording && remoteVideoTrack == null && !isLocalModeActive && lastRecordedFile != null) {
                    shareRecording()
                } else {
                    toggleRecording()
                }
            } else if (lastRecordedFile != null && binding.btnSecondary.text == getString(R.string.share)) {
                val items = arrayOf(getString(R.string.share), getString(R.string.pick_target))
                AlertDialog.Builder(this)
                    .setItems(items) { _, which ->
                        if (which == 0) {
                            shareRecording()
                        } else {
                            pickTargetLauncher.launch(if (activeMode == "video") "video/*" else "image/*")
                        }
                    }
                    .show()
            } else {
                pickTargetLauncher.launch(if (activeMode == "video") "video/*" else "image/*")
            }
        }

        switchMode("live")
        loadDefaultPresetsIfNeeded()
    }

    private fun serverUrl(): String =
        getSharedPreferences("visageweave_prefs", Context.MODE_PRIVATE)
            .getString("server_url", "http://127.0.0.1:8010") ?: "http://127.0.0.1:8010"

    private fun apiToken(): String =
        getSharedPreferences("visageweave_prefs", Context.MODE_PRIVATE)
            .getString("api_token", "dev-local-token-change-me") ?: "dev-local-token-change-me"

    private fun ensureConsentThenRun(onConfirmed: () -> Unit) {
        val prefs = getSharedPreferences("visageweave_prefs", Context.MODE_PRIVATE)
        if (prefs.getBoolean("rights_ack", false) && prefs.getBoolean("consent_ack", false)) {
            onConfirmed()
            return
        }
        AlertDialog.Builder(this)
            .setTitle(getString(R.string.consent_title))
            .setMessage(getString(R.string.consent_msg, serverUrl()))
            .setPositiveButton(getString(R.string.agree_start)) { _, _ ->
                prefs.edit().putBoolean("rights_ack", true).putBoolean("consent_ack", true).apply()
                onConfirmed()
            }
            .setNegativeButton(getString(R.string.cancel), null)
            .show()
    }

    private fun switchMode(mode: String) {
        if (activeJobId != null || isJobStarting) cancelFileJob()
        activeMode = mode
        updateModePills(mode)
        val isLive = mode == "live"
        binding.localPreview.visibility = if (isLive) View.VISIBLE else View.GONE
        binding.btnFlipCamera.visibility = if (isLive) View.VISIBLE else View.GONE
        binding.remoteRenderer.visibility = if (isLive && !isLocalModeActive) View.VISIBLE else View.GONE
        binding.ivLocalOutput.visibility = if (isLive && isLocalModeActive) View.VISIBLE else View.GONE
        binding.progressBar.visibility = if (isLive) View.GONE else View.VISIBLE
        hideJobImage()
        binding.vvJobResult.stopPlayback()
        binding.vvJobResult.visibility = View.GONE
        binding.emptyCardWrap.visibility = View.VISIBLE
        binding.tvStageEmpty.visibility = View.VISIBLE
        binding.ivEmptyIcon.setImageResource(
            when (mode) {
                "image" -> R.drawable.ic_mode_image
                "video" -> R.drawable.ic_mode_video
                else -> R.drawable.ic_mode_live
            }
        )

        if (isLive) {
            val running = sessionId != null || isLocalModeActive
            binding.btnStart.text = getString(if (running) R.string.stop else R.string.start_swap)
            updatePrimaryCtaStyle(isStop = running)
            binding.btnPause.visibility = if (running) View.VISIBLE else View.GONE
            binding.btnPause.text = getString(if (isLivePaused) R.string.resume else R.string.pause)
            binding.btnSecondary.visibility = if (running || lastRecordedFile != null) View.VISIBLE else View.GONE
            binding.btnSecondary.text = getString(
                when {
                    isRecording -> R.string.stop_record
                    !running && lastRecordedFile != null -> R.string.share
                    else -> R.string.record
                }
            )
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED
            ) {
                cameraBridge.start(this, binding.localPreview) { err -> updateStatus(err) }
            } else {
                permLauncher.launch(Manifest.permission.CAMERA)
            }
            updateStatus(getString(R.string.mode_live_status))
        } else {
            if (sessionId != null || isNegotiating || isLocalModeActive) stopSession()
            cameraBridge.stop()
            lastRecordedFile = null
            binding.btnPause.visibility = View.GONE
            binding.btnStart.text = getString(R.string.start_generate)
            updatePrimaryCtaStyle(isStop = false)
            binding.btnSecondary.visibility = View.VISIBLE
            binding.btnSecondary.text = getString(R.string.pick_target)
            if (mode == "video") {
                if (targetMime.startsWith("image/")) {
                    targetBytes = null
                    targetFile = null
                }
            } else if (mode == "image") {
                if (targetMime.startsWith("video/")) {
                    targetFile = null
                }
                val bytes = targetBytes
                if (bytes != null && targetMime.startsWith("image/")) {
                    val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                    if (bmp != null) {
                        showJobImage(bmp)
                        binding.emptyCardWrap.visibility = View.GONE
                        binding.tvStageEmpty.visibility = View.GONE
                    }
                }
            }
            updateStatus(getString(if (mode == "image") R.string.mode_image_status else R.string.mode_video_status))
        }
    }

    private fun showSourcePickerDialog() {
        val d = resources.displayMetrics.density
        val pad = (12 * d).toInt()
        val root = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
        }
        var dialog: AlertDialog? = null
        val btnGallery = android.widget.Button(this).apply {
            text = getString(R.string.choose_gallery)
            setOnClickListener {
                dialog?.dismiss()
                isPickingMedia = true
                pickImageLauncher.launch("image/*")
            }
        }
        root.addView(btnGallery)

        val gridAdapter = object : android.widget.BaseAdapter() {
            override fun getCount(): Int = presetSourceNames.size
            override fun getItem(position: Int): Any = presetSourceNames[position]
            override fun getItemId(position: Int): Long = position.toLong()
            override fun getView(position: Int, convertView: View?, parent: android.view.ViewGroup?): View {
                val iv = (convertView as? android.widget.ImageView) ?: android.widget.ImageView(this@MainActivity).apply {
                    layoutParams = android.widget.AbsListView.LayoutParams(
                        android.widget.AbsListView.LayoutParams.MATCH_PARENT,
                        (96 * d).toInt()
                    )
                    scaleType = android.widget.ImageView.ScaleType.CENTER_CROP
                    setBackgroundColor(0xFF1E293B.toInt())
                }
                val name = presetSourceNames[position]
                val cached = presetBitmapCache[name]
                if (cached != null) {
                    iv.setImageBitmap(cached)
                } else {
                    iv.setImageDrawable(null)
                }
                return iv
            }
        }
        val grid = android.widget.GridView(this).apply {
            numColumns = 3
            horizontalSpacing = (8 * d).toInt()
            verticalSpacing = (8 * d).toInt()
            setPadding(0, (8 * d).toInt(), 0, 0)
            adapter = gridAdapter
            setOnItemClickListener { _, _, position, _ ->
                dialog?.dismiss()
                if (position in presetSourceNames.indices) {
                    fetchPresetIntoSource(presetSourceNames[position])
                }
            }
        }
        if (presetSourceNames.size <= 1) {
            loadDefaultPresetsIfNeeded {
                mainHandler.post { gridAdapter.notifyDataSetChanged() }
            }
        }
        val lp = android.widget.LinearLayout.LayoutParams(
            android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
            (360 * d).toInt()
        )
        root.addView(grid, lp)

        dialog = AlertDialog.Builder(this)
            .setTitle(getString(R.string.choose_source_title))
            .setView(root)
            .setNegativeButton(getString(R.string.cancel), null)
            .create()
        dialog.show()
    }

    private fun fetchPresetIntoSource(name: String) {
        val baseUrl = serverUrl().trimEnd('/')
        netExecutor.execute {
            try {
                val sBytes = ApiClient.sharedHttp.newCall(
                    okhttp3.Request.Builder().url("$baseUrl/v1/presets/$name").build()
                ).execute().use { res -> if (res.isSuccessful) res.body?.bytes() else null } ?: return@execute
                sourceJpegList = listOf(sBytes); refreshFileStageToTarget()
                val sBmp = BitmapFactory.decodeByteArray(sBytes, 0, sBytes.size)
                mainHandler.post { if (sBmp != null) binding.ivSourceThumb.setImageBitmap(sBmp) }
                updateSourceLabel(1)
                updateStatus(getString(R.string.source_selected))
                hotSwapSourceIfLive(listOf(sBytes))
            } catch (_: Exception) { }
        }
    }

    private fun hotSwapSourceIfLive(jpegList: List<ByteArray>) {
        if (jpegList.isEmpty()) return
        if (activeMode != "live") return
        if (isLocalModeActive) {
            netExecutor.execute {
                try {
                    val api = ApiClient(serverUrl(), apiToken())
                    val up = api.uploadSourceAssets(jpegList)
                    val emb = api.fetchSourceEmbedding(
                        up.getString("asset_id"),
                        up.optInt("selected_face_index", 0)
                    )
                    localOnnxEngine.setSourceEmbedding(emb)
                } catch (e: Exception) {
                    updateStatus(getString(R.string.job_error, e.message ?: ""), toast = true)
                }
            }
            return
        }
        val sid = sessionId ?: return
        val stok = sessionToken ?: return
        netExecutor.execute {
            try {
                val api = ApiClient(serverUrl(), apiToken())
                val up = api.uploadSourceAssets(jpegList)
                api.patchSourceAsset(sid, stok, up.getString("asset_id"))
                updateStatus(getString(R.string.live_running))
            } catch (e: Exception) {
                updateStatus(getString(R.string.job_error, e.message ?: ""), toast = true)
            }
        }
    }

    private fun loadDefaultPresetsIfNeeded(onUpdated: (() -> Unit)? = null) {
        val baseUrl = serverUrl().trimEnd('/')
        netExecutor.execute {
            try {
                val client = ApiClient.sharedHttp
                val listResp = client.newCall(
                    okhttp3.Request.Builder().url("$baseUrl/v1/presets").build()
                ).execute().use { res -> if (res.isSuccessful) res.body?.string() else null }
                if (listResp != null) {
                    val obj = org.json.JSONObject(listResp)
                    val pool = obj.optJSONArray("presets") ?: obj.optJSONArray("sources")
                    if (pool != null && pool.length() > 0) {
                        val allNames = ArrayList<String>(pool.length())
                        for (i in 0 until pool.length()) {
                            val item = pool.getJSONObject(i)
                            val name = item.getString("name")
                            allNames.add(name)
                            if (!presetBitmapCache.containsKey(name)) {
                                val thumb = item.optString("thumb", "")
                                val b64 = thumb.substringAfter("base64,", "")
                                if (b64.isNotEmpty()) {
                                    try {
                                        val raw = android.util.Base64.decode(b64, android.util.Base64.DEFAULT)
                                        BitmapFactory.decodeByteArray(raw, 0, raw.size)?.let {
                                            presetBitmapCache[name] = it
                                        }
                                    } catch (_: Exception) { }
                                }
                            }
                        }
                        presetSourceNames = allNames
                        presetTargetNames = allNames
                    }
                    val defSrc = obj.optJSONObject("default_source")?.optString("name")?.takeIf { it.isNotEmpty() }
                    val defTgt = obj.optJSONObject("default_target")?.optString("name")?.takeIf { it.isNotEmpty() }
                    if (defSrc != null && presetSourceNames.contains(defSrc)) {
                        presetSourceNames = listOf(defSrc) + presetSourceNames.filter { it != defSrc }
                    }
                    if (defTgt != null && presetTargetNames.contains(defTgt)) {
                        presetTargetNames = listOf(defTgt) + presetTargetNames.filter { it != defTgt }
                    }
                    onUpdated?.invoke()
                }
                if (sourceJpegList.isEmpty() && presetSourceNames.isNotEmpty()) {
                    val sBytes = client.newCall(
                        okhttp3.Request.Builder().url("$baseUrl/v1/presets/${presetSourceNames[0]}").build()
                    ).execute().use { res -> if (res.isSuccessful) res.body?.bytes() else null }
                    if (sBytes != null && sourceJpegList.isEmpty()) {
                        sourceJpegList = listOf(sBytes); refreshFileStageToTarget()
                        val sBmp = BitmapFactory.decodeByteArray(sBytes, 0, sBytes.size)
                        mainHandler.post { if (sBmp != null) binding.ivSourceThumb.setImageBitmap(sBmp) }
                        updateSourceLabel(1)
                    }
                }
                if (targetBytes == null && presetTargetNames.isNotEmpty()) {
                    val tName = presetTargetNames[0]
                    val tBytes = client.newCall(
                        okhttp3.Request.Builder().url("$baseUrl/v1/presets/$tName").build()
                    ).execute().use { res -> if (res.isSuccessful) res.body?.bytes() else null }
                    if (tBytes != null && targetBytes == null && targetFile == null) {
                        targetBytes = tBytes
                        targetMime = "image/png"
                        targetFilename = tName
                        val tBmp = BitmapFactory.decodeByteArray(tBytes, 0, tBytes.size)
                        mainHandler.post {
                            if (activeMode == "image" && tBmp != null) {
                                showJobImage(tBmp)
                                binding.emptyCardWrap.visibility = View.GONE
                                binding.tvStageEmpty.visibility = View.GONE
                            }
                        }
                    }
                }
            } catch (_: Exception) { }
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        applyResponsiveLayout(newConfig)
        val rot = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.R) {
            display?.rotation ?: android.view.Surface.ROTATION_0
        } else {
            @Suppress("DEPRECATION")
            windowManager.defaultDisplay.rotation
        }
        cameraBridge.updateTargetRotation(rot)
        ViewCompat.requestApplyInsets(binding.rootContainer)
        binding.stageContainer.post { applyPipLayout() }
    }

    private fun setupEdgeToEdgeInsets() {
        ViewCompat.setOnApplyWindowInsetsListener(binding.rootContainer) { view, insets ->
            val sysBars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            view.setPadding(sysBars.left, sysBars.top, sysBars.right, sysBars.bottom)
            insets
        }
    }

    private fun setupStudioVisuals() {
        val d = resources.displayMetrics.density
        binding.ivSourceThumb.outlineProvider = object : ViewOutlineProvider() {
            override fun getOutline(view: View, outline: Outline) {
                outline.setOval(0, 0, view.width, view.height)
            }
        }
        binding.ivSourceThumb.clipToOutline = true

        val pipRadius = 14f * d
        binding.localPreview.outlineProvider = object : ViewOutlineProvider() {
            override fun getOutline(view: View, outline: Outline) {
                if (isRemoteBig) {
                    outline.setRoundRect(0, 0, view.width, view.height, pipRadius)
                } else {
                    outline.setRect(0, 0, view.width, view.height)
                }
            }
        }
        binding.localPreview.clipToOutline = true
    }

    private fun updatePrimaryCtaStyle(isStop: Boolean) {
        binding.btnStartWrap.setBackgroundResource(if (isStop) R.drawable.bg_stop_cta else R.drawable.bg_primary_cta)
        binding.ivStartIcon.setImageResource(if (isStop) R.drawable.ic_stop else R.drawable.ic_play)
    }

    private fun updateModePills(mode: String) {
        val pairs: List<Pair<String, TextView>> = listOf(
            "live" to binding.btnModeLive,
            "image" to binding.btnModeImage,
            "video" to binding.btnModeVideo
        )
        for ((key, tv) in pairs) {
            val active = key == mode
            val tint = ColorStateList.valueOf(if (active) Color.WHITE else Color.parseColor("#94A3B8"))
            tv.compoundDrawableTintList = tint
            if (active) {
                tv.setBackgroundResource(R.drawable.bg_segment_active)
                tv.setTextColor(Color.WHITE)
                tv.setTypeface(null, Typeface.BOLD)
            } else {
                tv.background = null
                tv.setTextColor(Color.parseColor("#94A3B8"))
                tv.setTypeface(null, Typeface.NORMAL)
            }
        }
    }

    private fun applyResponsiveLayout(config: Configuration = resources.configuration) {
        val dm = resources.displayMetrics
        val d = dm.density
        val widthDp = config.screenWidthDp.takeIf { it > 0 }?.toFloat() ?: (dm.widthPixels / d)
        val heightDp = config.screenHeightDp.takeIf { it > 0 }?.toFloat() ?: (dm.heightPixels / d)
        val isSideBySide = (config.orientation == Configuration.ORIENTATION_LANDSCAPE && widthDp >= 560f)
            || (widthDp > heightDp && widthDp >= 600f)

        if (isSideBySide) {
            val dockWidthDp = (widthDp * 0.34f).coerceIn(290f, 380f)
            binding.contentBody.orientation = LinearLayout.HORIZONTAL
            binding.stageContainer.layoutParams = LinearLayout.LayoutParams(
                0,
                LinearLayout.LayoutParams.MATCH_PARENT,
                1f
            ).apply {
                setMargins((12 * d).toInt(), 0, (10 * d).toInt(), (10 * d).toInt())
            }
            binding.studioDock.layoutParams = LinearLayout.LayoutParams(
                (dockWidthDp * d).toInt(),
                LinearLayout.LayoutParams.MATCH_PARENT
            ).apply {
                setMargins(0, 0, (12 * d).toInt(), (10 * d).toInt())
            }
        } else {
            binding.contentBody.orientation = LinearLayout.VERTICAL
            binding.stageContainer.layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f
            ).apply {
                setMargins((12 * d).toInt(), 0, (12 * d).toInt(), (10 * d).toInt())
            }
            binding.studioDock.layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                setMargins(0, 0, 0, 0)
            }
        }
        binding.contentBody.requestLayout()
        binding.stageContainer.requestLayout()
        binding.studioDock.requestLayout()
    }

    private fun swapPipViews() {
        isRemoteBig = !isRemoteBig
        applyPipLayout()
    }

    private fun applyPipLayout() {
        val d = resources.displayMetrics.density
        val stageW = binding.stageContainer.width.takeIf { it > 0 } ?: resources.displayMetrics.widthPixels
        val stageH = binding.stageContainer.height.takeIf { it > 0 } ?: (resources.displayMetrics.heightPixels / 2)
        val pipW = (stageW * 0.25f).toInt().coerceIn((86 * d).toInt(), (132 * d).toInt())
        val pipH = ((pipW * 4) / 3).coerceAtMost((stageH * 0.34f).toInt().coerceAtLeast((96 * d).toInt()))
        val margin = (12 * d).toInt()
        val fullParams = android.widget.FrameLayout.LayoutParams(
            android.widget.FrameLayout.LayoutParams.MATCH_PARENT,
            android.widget.FrameLayout.LayoutParams.MATCH_PARENT
        )
        val pipParams = android.widget.FrameLayout.LayoutParams(pipW, pipH, android.view.Gravity.TOP or android.view.Gravity.END).apply {
            setMargins(margin, margin, margin, margin)
        }
        if (isRemoteBig) {
            binding.remoteRenderer.setZOrderMediaOverlay(false)
            binding.remoteRenderer.layoutParams = fullParams
            binding.ivLocalOutput.layoutParams = fullParams
            binding.localPreview.layoutParams = pipParams
            binding.localPreview.bringToFront()
        } else {
            binding.localPreview.layoutParams = fullParams
            binding.remoteRenderer.setZOrderMediaOverlay(true)
            binding.remoteRenderer.layoutParams = pipParams
            binding.ivLocalOutput.layoutParams = pipParams
            if (isLocalModeActive) {
                binding.ivLocalOutput.bringToFront()
            } else {
                binding.remoteRenderer.bringToFront()
            }
        }
        binding.localPreview.invalidateOutline()
        binding.btnFlipCamera.bringToFront()
        binding.statusPillWrap.bringToFront()
    }

    private fun loadPresetDemo() {
        val baseUrl = serverUrl().trimEnd('/')
        updateStatus(getString(R.string.loading_demo))
        netExecutor.execute {
            try {
                val client = ApiClient.sharedHttp
                val sBytes = client.newCall(
                    okhttp3.Request.Builder().url("$baseUrl/v1/presets/source_01.webp").build()
                ).execute().use { it.body?.bytes() ?: error("preset_source_failed") }
                sourceJpegList = listOf(sBytes); refreshFileStageToTarget()
                val sBmp = BitmapFactory.decodeByteArray(sBytes, 0, sBytes.size)
                mainHandler.post { if (sBmp != null) binding.ivSourceThumb.setImageBitmap(sBmp) }
                updateSourceLabel(1)
                hotSwapSourceIfLive(listOf(sBytes))

                if (activeMode == "image") {
                    val tBytes = client.newCall(
                        okhttp3.Request.Builder().url("$baseUrl/v1/presets/target_01.webp").build()
                    ).execute().use { it.body?.bytes() }
                    if (tBytes != null) {
                        targetFile = null
                        targetBytes = tBytes
                        targetMime = "image/webp"
                        targetFilename = "target_01.webp"
                        val tBmp = BitmapFactory.decodeByteArray(tBytes, 0, tBytes.size)
                        mainHandler.post {
                            if (tBmp != null) {
                                binding.vvJobResult.stopPlayback()
                                binding.vvJobResult.visibility = View.GONE
                                showJobImage(tBmp)
                                binding.emptyCardWrap.visibility = View.GONE
                                binding.tvStageEmpty.visibility = View.GONE
                            }
                        }
                    }
                }
                updateStatus(getString(R.string.demo_loaded), toast = true)
            } catch (e: Exception) {
                updateStatus(getString(R.string.demo_failed, e.message ?: ""), toast = true)
            }
        }
    }

    private fun initWebRtc() {
        PeerConnectionFactory.initialize(
            PeerConnectionFactory.InitializationOptions.builder(applicationContext)
                .createInitializationOptions()
        )
        peerFactory = PeerConnectionFactory.builder()
            .setVideoEncoderFactory(DefaultVideoEncoderFactory(eglBase.eglBaseContext, true, true))
            .setVideoDecoderFactory(DefaultVideoDecoderFactory(eglBase.eglBaseContext))
            .createPeerConnectionFactory()
    }

    private fun startFileJob() {
        val srcs = sourceJpegList
        if (srcs.isEmpty()) { updateStatus(getString(R.string.need_source), toast = true); return }
        val tgtFile = targetFile
        val tgtBytes = targetBytes
        if (tgtFile == null && tgtBytes == null) {
            updateStatus(getString(R.string.need_target), toast = true)
            return
        }
        isJobStarting = true
        val epoch = ++jobEpoch
        mainHandler.post {
            binding.progressBar.progress = 0
            binding.btnStart.text = getString(R.string.cancel)
            updatePrimaryCtaStyle(isStop = true)
        }
        updateStatus(getString(R.string.uploading))

        netExecutor.execute {
            try {
                val prefs = getSharedPreferences("visageweave_prefs", Context.MODE_PRIVATE)
                val mouthMask = prefs.getBoolean("mouth_mask", false)
                val manyFaces = prefs.getBoolean("many_faces", false)
                val api = ApiClient(serverUrl(), apiToken())
                val upSrc = api.uploadSourceAssets(srcs)
                if (epoch != jobEpoch) return@execute
                val upTgt = when {
                    tgtFile != null -> api.uploadTargetFile(tgtFile, targetFilename, targetMime)
                    tgtBytes != null -> api.uploadTargetAsset(tgtBytes, targetFilename, targetMime)
                    else -> error("Missing target media")
                }
                if (epoch != jobEpoch) return@execute
                val job = api.createJob(
                    upSrc.getString("asset_id"),
                    upTgt.getString("target_asset_id"),
                    enhanceStrength = 0.35,
                    colorMatch = true,
                    mouthMask = mouthMask,
                    swapOpacity = 1.0,
                    detectInterval = 1,
                    colorMatchMode = "lab",
                    maskBlur = 0.30,
                    faceScale = 1.0,
                    targetFacePolicy = if (manyFaces) "all" else "largest",
                    useOccluder = true,
                )
                val jid = job.getString("job_id")
                if (epoch != jobEpoch || !isJobStarting) {
                    try { api.cancelJob(jid) } catch (_: Exception) { }
                    return@execute
                }
                activeJobId = jid
                isJobStarting = false

                while (epoch == jobEpoch && activeJobId == jid) {
                    val st = api.getJob(jid)
                    if (epoch != jobEpoch) break
                    val state = st.getString("state")
                    val pct = (st.optDouble("progress", 0.0) * 100).toInt()
                    mainHandler.post {
                        if (epoch == jobEpoch && !isFinishing && !isDestroyed) {
                            binding.progressBar.progress = pct
                        }
                    }
                    updateStatus(getString(R.string.processing_pct, pct))
                    if (state == "COMPLETED") {
                        val ext = if (st.getString("media_type") == "image") "png" else "mp4"
                        val dir = File(cacheDir, "recordings").apply { mkdirs() }
                        val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                        val outFile = File(dir, "visageweave_${ts}_${jid.take(6)}.$ext")
                        api.downloadJobOutput(jid, outFile)
                        if (epoch != jobEpoch) break
                        lastRecordedFile = outFile
                        val isImg = st.getString("media_type") == "image"
                        mainHandler.post {
                            if (epoch != jobEpoch || isFinishing || isDestroyed) return@post
                            binding.btnStart.text = getString(R.string.start_generate)
                            updatePrimaryCtaStyle(isStop = false)
                            binding.btnSecondary.text = getString(R.string.share)
                            binding.emptyCardWrap.visibility = View.GONE
                            binding.tvStageEmpty.visibility = View.GONE
                            if (isImg) {
                                binding.vvJobResult.stopPlayback()
                                binding.vvJobResult.visibility = View.GONE
                                decodeSampledBitmap(outFile.absolutePath)?.let { showJobImage(it) }
                            } else {
                                hideJobImage()
                                binding.vvJobResult.visibility = View.VISIBLE
                                val mc = android.widget.MediaController(this@MainActivity)
                                mc.setAnchorView(binding.vvJobResult)
                                binding.vvJobResult.setMediaController(mc)
                                binding.vvJobResult.setVideoPath(outFile.absolutePath)
                                binding.vvJobResult.start()
                            }
                        }
                        if (epoch == jobEpoch) activeJobId = null
                        updateStatus(getString(R.string.job_completed), toast = true)
                        break
                    }
                    if (state == "FAILED" || state == "CANCELLED") {
                        activeJobId = null
                        isJobStarting = false
                        mainHandler.post {
                            binding.btnStart.text = getString(R.string.start_generate)
                            updatePrimaryCtaStyle(isStop = false)
                        }
                        updateStatus(getString(R.string.job_failed, st.optString("error_message")), toast = true)
                        break
                    }
                    Thread.sleep(500)
                }
            } catch (e: Exception) {
                if (epoch == jobEpoch) {
                    activeJobId = null
                    isJobStarting = false
                    mainHandler.post {
                        if (!isFinishing && !isDestroyed) {
                            binding.btnStart.text = getString(R.string.start_generate)
                            updatePrimaryCtaStyle(isStop = false)
                        }
                    }
                    updateStatus(getString(R.string.job_error, e.message ?: ""), toast = true)
                }
            }
        }
    }

    private fun cancelFileJob() {
        jobEpoch++
        val jid = activeJobId
        activeJobId = null
        isJobStarting = false
        mainHandler.post {
            binding.btnStart.text = getString(R.string.start_generate)
            updatePrimaryCtaStyle(isStop = false)
        }
        if (jid != null) {
            netExecutor.execute { try { ApiClient(serverUrl(), apiToken()).cancelJob(jid) } catch (_: Exception) { } }
        }
        updateStatus(getString(R.string.job_cancelled))
    }

    private fun refreshFileStageToTarget() {
        if (activeMode == "live") return
        lastRecordedFile = null
        mainHandler.post {
            binding.btnSecondary.text = getString(R.string.pick_target)
            if (activeMode == "image") {
                val bmp = targetFile?.let { decodeSampledBitmap(it.absolutePath) }
                    ?: targetBytes?.let { BitmapFactory.decodeByteArray(it, 0, it.size) }
                if (bmp != null) {
                    binding.vvJobResult.stopPlayback()
                    binding.vvJobResult.visibility = View.GONE
                    showJobImage(bmp)
                    binding.emptyCardWrap.visibility = View.GONE
                    binding.tvStageEmpty.visibility = View.GONE
                } else {
                    hideJobImage()
                    binding.emptyCardWrap.visibility = View.VISIBLE
                    binding.tvStageEmpty.visibility = View.VISIBLE
                }
            } else if (activeMode == "video") {
                val vf = targetFile
                hideJobImage()
                if (vf != null && vf.isFile) {
                    binding.emptyCardWrap.visibility = View.GONE
                    binding.tvStageEmpty.visibility = View.GONE
                    binding.vvJobResult.visibility = View.VISIBLE
                    binding.vvJobResult.setVideoPath(vf.absolutePath)
                    binding.vvJobResult.start()
                } else {
                    binding.vvJobResult.stopPlayback()
                    binding.vvJobResult.visibility = View.GONE
                    binding.emptyCardWrap.visibility = View.VISIBLE
                    binding.tvStageEmpty.visibility = View.VISIBLE
                }
            }
        }
    }

    private fun showJobImage(bmp: Bitmap) {
        binding.ivJobResult.setImageBitmap(bmp)
        binding.ivJobBackdrop.setImageBitmap(buildAmbientBackdrop(bmp))
        binding.ivJobResult.visibility = View.VISIBLE
        binding.btnFitToggle.visibility = View.VISIBLE
        applyImageFitMode()
        binding.btnFitToggle.bringToFront()
        binding.statusPillWrap.bringToFront()
    }

    private fun hideJobImage() {
        binding.ivJobResult.visibility = View.GONE
        binding.ivJobBackdrop.visibility = View.GONE
        binding.btnFitToggle.visibility = View.GONE
    }

    private fun applyImageFitMode() {
        binding.ivJobResult.scaleType = if (isImageFillMode) {
            android.widget.ImageView.ScaleType.CENTER_CROP
        } else {
            android.widget.ImageView.ScaleType.FIT_CENTER
        }
        binding.ivJobBackdrop.visibility = if (!isImageFillMode && binding.ivJobResult.visibility == View.VISIBLE) {
            View.VISIBLE
        } else {
            View.GONE
        }
        binding.btnFitToggle.text = getString(if (isImageFillMode) R.string.fit_mode else R.string.fill_mode)
    }

    private fun buildAmbientBackdrop(src: Bitmap): Bitmap {
        val tiny = Bitmap.createScaledBitmap(src, 24, 24, true)
        val soft = Bitmap.createScaledBitmap(tiny, 12, 12, true)
        tiny.recycle()
        val out = Bitmap.createScaledBitmap(soft, 96, 96, true)
        soft.recycle()
        return out
    }

    private fun decodeSampledBitmap(path: String, maxSide: Int = 2048): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, bounds)
        var sample = 1
        val side = maxOf(bounds.outWidth, bounds.outHeight)
        while (side / (sample * 2) >= maxSide) {
            sample *= 2
        }
        val opts = BitmapFactory.Options().apply { inSampleSize = sample }
        return BitmapFactory.decodeFile(path, opts)
    }

    private fun startSession() {
        val srcs = sourceJpegList
        if (srcs.isEmpty()) { updateStatus(getString(R.string.need_source), toast = true); return }
        if (sessionId != null || isNegotiating || isLocalModeActive) {
            stopSession()
        }
        val engine = getSharedPreferences("visageweave_prefs", Context.MODE_PRIVATE)
            .getString("live_engine", "cloud") ?: "cloud"
        if (DeviceCapability.supportsOnDeviceSwap(this) && engine == "local") {
            if (!localModelManager.isModelsReady()) {
                updateStatus(getString(R.string.local_need_models), toast = true)
                return
            }
            startLocalOnnxSession(srcs)
            return
        }
        isNegotiating = true
        isLivePaused = false
        val epoch = ++sessionEpoch
        mainHandler.post {
            binding.btnStart.text = getString(R.string.stop)
            updatePrimaryCtaStyle(isStop = true)
            binding.btnPause.visibility = View.VISIBLE
            binding.btnPause.text = getString(R.string.pause)
            binding.btnSecondary.visibility = View.VISIBLE
            binding.btnSecondary.text = getString(R.string.record)
        }
        updateStatus(getString(R.string.connecting))

        netExecutor.execute {
            try {
                val prefs = getSharedPreferences("visageweave_prefs", Context.MODE_PRIVATE)
                val quality = prefs.getString("quality", "480p30") ?: "480p30"
                activeQualityPref = quality
                val enhance = 0.35
                val opacity = 1.0
                val detectInterval = 1
                val colorMatchMode = "lab"
                val maskBlur = 0.30
                val faceScale = 1.0
                val colorMatch = true
                val mouthMask = prefs.getBoolean("mouth_mask", false)
                val manyFaces = prefs.getBoolean("many_faces", false)
                val useOccluder = true
                val api = ApiClient(serverUrl(), apiToken())
                val up = api.uploadSourceAssets(srcs)
                if (epoch != sessionEpoch) return@execute
                val ses = api.createSession(
                    up.getString("asset_id"),
                    quality = quality,
                    enhanceStrength = enhance,
                    colorMatch = colorMatch,
                    mouthMask = mouthMask,
                    swapOpacity = opacity,
                    detectInterval = detectInterval,
                    colorMatchMode = colorMatchMode,
                    maskBlur = maskBlur,
                    faceScale = faceScale,
                    targetFacePolicy = if (manyFaces) "all" else "largest",
                    useOccluder = useOccluder,
                )
                val sid = ses.getString("session_id")
                val stok = ses.getString("session_token")
                if (epoch != sessionEpoch) {
                    api.deleteSession(sid, stok)
                    return@execute
                }
                sessionId = sid
                sessionToken = stok
                mainHandler.post {
                    if (epoch == sessionEpoch) {
                        createPeerAndOffer(api, sid, stok, epoch)
                    } else {
                        netExecutor.execute { try { api.deleteSession(sid, stok) } catch (_: Exception) { } }
                    }
                }
            } catch (e: Exception) {
                if (epoch == sessionEpoch) {
                    isNegotiating = false
                    mainHandler.post {
                        binding.btnStart.text = getString(R.string.start_swap)
                        updatePrimaryCtaStyle(isStop = false)
                        binding.btnPause.visibility = View.GONE
                        if (activeMode == "live" && lastRecordedFile == null) {
                            binding.btnSecondary.visibility = View.GONE
                        }
                    }
                    updateStatus(getString(R.string.connect_failed, e.message ?: ""), toast = true)
                }
            }
        }
    }

    private fun createPeerAndOffer(api: ApiClient, sid: String, stok: String, epoch: Long) {
        if (epoch != sessionEpoch) return
        val factory = peerFactory ?: return
        val baseUrl = serverUrl()
        val host = android.net.Uri.parse(baseUrl).host?.lowercase().orEmpty()
        val isRfc172 = host.startsWith("172.") && (host.split(".").getOrNull(1)?.toIntOrNull() in 16..31)
        val isLocalLAN = host == "localhost"
            || host.startsWith("127.")
            || host.startsWith("192.168.")
            || host.startsWith("10.")
            || isRfc172
        val iceServers = if (isLocalLAN) {
            emptyList()
        } else {
            listOf(PeerConnection.IceServer.builder("stun:stun.l.google.com:19302").createIceServer())
        }
        val pc = factory.createPeerConnection(PeerConnection.RTCConfiguration(iceServers), object : PeerConnection.Observer {
            override fun onIceCandidate(c: IceCandidate) {
                netExecutor.execute { try { api.sendIce(sid, stok, c.sdp, c.sdpMid, c.sdpMLineIndex) } catch (_: Exception) { } }
            }
            override fun onAddTrack(receiver: RtpReceiver, streams: Array<out MediaStream>) {
                if (epoch != sessionEpoch) return
                val track = receiver.track() as? VideoTrack ?: return
                remoteVideoTrack = track
                track.addSink(binding.remoteRenderer)
                mainHandler.post {
                    if (epoch != sessionEpoch) return@post
                    binding.emptyCardWrap.visibility = View.GONE
                    binding.tvStageEmpty.visibility = View.GONE
                }
            }
            override fun onIceConnectionChange(state: PeerConnection.IceConnectionState) {
                if (epoch != sessionEpoch) return
                updateStatus(getString(R.string.live_state, state.toString()))
                if (state == PeerConnection.IceConnectionState.FAILED ||
                    state == PeerConnection.IceConnectionState.DISCONNECTED
                ) {
                    mainHandler.post {
                        if (epoch == sessionEpoch) {
                            updateStatus(getString(R.string.connect_failed, "WebRTC $state"), toast = true)
                            if (state == PeerConnection.IceConnectionState.FAILED) {
                                stopSession()
                            }
                        }
                    }
                }
            }
            override fun onSignalingChange(s: PeerConnection.SignalingState) {}
            override fun onIceConnectionReceivingChange(b: Boolean) {}
            override fun onIceGatheringChange(s: PeerConnection.IceGatheringState) {}
            override fun onIceCandidatesRemoved(c: Array<out IceCandidate>) {}
            override fun onAddStream(s: MediaStream) {}
            override fun onRemoveStream(s: MediaStream) {}
            override fun onDataChannel(d: DataChannel) {}
            override fun onRenegotiationNeeded() {}
        }) ?: return
        peerConnection = pc

        val vSource = factory.createVideoSource(false)
        videoSource = vSource
        cameraBridge.setObserver(vSource.capturerObserver)
        val vTrack = factory.createVideoTrack("vw-cam", vSource)
        localVideoTrack = vTrack
        val sender = pc.addTrack(vTrack, listOf("vw-stream"))
        val qualityPref = getSharedPreferences("visageweave_prefs", Context.MODE_PRIVATE)
            .getString("quality", "480p30") ?: "480p30"
        val targetFps = when {
            qualityPref.endsWith("60") -> 60
            qualityPref.endsWith("30") -> 30
            qualityPref.endsWith("24") -> 24
            else -> 15
        }
        val targetMaxBps = when {
            qualityPref.startsWith("720p") -> if (targetFps >= 60) 4_000_000 else 2_800_000
            qualityPref == "480p30" -> 1_800_000
            else -> 1_200_000
        }
        sender?.let {
            val params = it.parameters
            for (enc in params.encodings) {
                enc.maxBitrateBps = targetMaxBps
                enc.minBitrateBps = 400_000
                enc.maxFramerate = targetFps
            }
            it.parameters = params
        }

        pc.createOffer(object : SdpObserver {
            override fun onCreateSuccess(desc: SessionDescription) {
                pc.setLocalDescription(this, desc)
                netExecutor.execute {
                    try {
                        if (epoch != sessionEpoch) return@execute
                        val ans = api.sendOffer(sid, stok, desc.description)
                        if (epoch != sessionEpoch) return@execute
                        val answerDesc = SessionDescription(SessionDescription.Type.ANSWER, ans.getString("sdp"))
                        mainHandler.post {
                            if (epoch != sessionEpoch) return@post
                            pc.setRemoteDescription(object : SdpObserver {
                                override fun onSetSuccess() {
                                    isNegotiating = false
                                    updateStatus(getString(R.string.live_running))
                                }
                                override fun onSetFailure(err: String?) {
                                    updateStatus(getString(R.string.offer_failed, err ?: ""), toast = true)
                                    mainHandler.post { if (epoch == sessionEpoch) stopSession() }
                                }
                                override fun onCreateSuccess(p0: SessionDescription?) {}
                                override fun onCreateFailure(p0: String?) {}
                            }, answerDesc)
                        }
                    } catch (e: Exception) {
                        updateStatus(getString(R.string.offer_failed, e.message ?: ""), toast = true)
                        mainHandler.post { if (epoch == sessionEpoch) stopSession() }
                    }
                }
            }
            override fun onSetSuccess() {}
            override fun onCreateFailure(err: String?) {
                updateStatus(getString(R.string.offer_failed, err ?: ""), toast = true)
                mainHandler.post { if (epoch == sessionEpoch) stopSession() }
            }
            override fun onSetFailure(err: String?) {
                updateStatus(getString(R.string.offer_failed, err ?: ""), toast = true)
                mainHandler.post { if (epoch == sessionEpoch) stopSession() }
            }
        }, MediaConstraints())
    }

    private fun applyLocalEngineTuningFromPrefs() {
        val prefs = getSharedPreferences("visageweave_prefs", Context.MODE_PRIVATE)
        localOnnxEngine.updateTuning(
            detectInterval = 1,
            faceScale = 1.0f,
            maskBlur = 0.30f,
            swapOpacity = 1.0f,
            mouthMask = prefs.getBoolean("mouth_mask", false),
            enhanceStrength = 0.35f,
            colorMatch = true,
        )
    }

    private fun applySenderEncodingQuality(qualityPref: String) {
        val targetFps = when {
            qualityPref.endsWith("60") -> 60
            qualityPref.endsWith("30") -> 30
            qualityPref.endsWith("24") -> 24
            else -> 15
        }
        val targetMaxBps = when {
            qualityPref.startsWith("720p") -> if (targetFps >= 60) 4_000_000 else 2_800_000
            qualityPref == "480p30" -> 1_800_000
            else -> 1_200_000
        }
        peerConnection?.senders?.forEach { sender ->
            if (sender.track()?.kind() == "video") {
                val params = sender.parameters
                for (enc in params.encodings) {
                    enc.maxBitrateBps = targetMaxBps
                    enc.minBitrateBps = 400_000
                    enc.maxFramerate = targetFps
                }
                sender.parameters = params
            }
        }
    }

    private fun syncActiveSessionSettings() {
        applyLocalEngineTuningFromPrefs()
        if (activeMode != "live") return
        val prefs = getSharedPreferences("visageweave_prefs", Context.MODE_PRIVATE)
        val wantLocal = DeviceCapability.supportsOnDeviceSwap(this) &&
            (prefs.getString("live_engine", "cloud") == "local")
        val wasRunning = sessionId != null || isLocalModeActive
        if (!wasRunning) return

        if (wantLocal != isLocalModeActive) {
            stopSession()
            startSession()
            return
        }
        if (isLocalModeActive) {
            return
        }
        val sid = sessionId ?: return
        val stok = sessionToken ?: return
        val quality = prefs.getString("quality", "480p30") ?: "480p30"
        if (quality != activeQualityPref) {
            activeQualityPref = quality
            cameraBridge.start(this, binding.localPreview) { err -> updateStatus(err) }
            applySenderEncodingQuality(quality)
        }
        val enhance = 0.35
        val opacity = 1.0
        val detectInterval = 1
        val colorMatchMode = "lab"
        val maskBlur = 0.30
        val faceScale = 1.0
        val colorMatch = true
        val mouthMask = prefs.getBoolean("mouth_mask", false)
        val manyFaces = prefs.getBoolean("many_faces", false)
        val useOccluder = true
        netExecutor.execute {
            try {
                ApiClient(serverUrl(), apiToken()).patchSessionTuning(
                    sessionId = sid,
                    sessionToken = stok,
                    quality = quality,
                    enhanceStrength = enhance,
                    swapOpacity = opacity,
                    detectInterval = detectInterval,
                    colorMatch = colorMatch,
                    colorMatchMode = colorMatchMode,
                    maskBlur = maskBlur,
                    faceScale = faceScale,
                    mouthMask = mouthMask,
                    targetFacePolicy = if (manyFaces) "all" else "largest",
                    useOccluder = useOccluder,
                )
            } catch (e: Exception) {
                updateStatus(getString(R.string.job_error, e.message ?: ""), toast = false)
            }
        }
    }

    private fun togglePauseLive() {
        val running = sessionId != null || isLocalModeActive
        if (!running) return
        val nextPaused = !isLivePaused
        isLivePaused = nextPaused
        binding.btnPause.text = getString(if (nextPaused) R.string.resume else R.string.pause)
        updateStatus(getString(if (nextPaused) R.string.live_paused else R.string.live_running))
        val sid = sessionId
        val stok = sessionToken
        if (!isLocalModeActive && sid != null && stok != null) {
            netExecutor.execute {
                try {
                    ApiClient(serverUrl(), apiToken()).patchConfig(sid, stok, nextPaused)
                } catch (_: Exception) { }
            }
        }
    }

    private fun startLocalOnnxSession(srcs: List<ByteArray>) {
        isLocalModeActive = true
        isNegotiating = true
        isLivePaused = false
        val epoch = ++sessionEpoch
        mainHandler.post {
            binding.btnStart.text = getString(R.string.stop)
            updatePrimaryCtaStyle(isStop = true)
            binding.btnPause.visibility = View.VISIBLE
            binding.btnPause.text = getString(R.string.pause)
            binding.btnSecondary.visibility = View.VISIBLE
            binding.btnSecondary.text = getString(R.string.record)
            binding.remoteRenderer.visibility = View.GONE
            binding.ivLocalOutput.visibility = View.VISIBLE
            applyPipLayout()
        }
        updateStatus(getString(R.string.local_loading))

        netExecutor.execute {
            try {
                applyLocalEngineTuningFromPrefs()
                val api = ApiClient(serverUrl(), apiToken())
                val up = api.uploadSourceAssets(srcs)
                if (epoch != sessionEpoch) return@execute
                val emb = api.fetchSourceEmbedding(
                    up.getString("asset_id"),
                    up.optInt("selected_face_index", 0),
                    targetModel = "hyperswap"
                )
                if (epoch != sessionEpoch) return@execute

                val accel = if (!localOnnxEngine.isLoaded) {
                    val loadedAccel = localOnnxEngine.loadModels(
                        detFile = localModelManager.modelFile("scrfd_2.5g_fp16"),
                        swapFile = localModelManager.modelFile("hyperswap_1a_256_fp16")
                    )
                    lastLocalAccel = loadedAccel
                    loadedAccel
                } else {
                    lastLocalAccel
                }
                if (epoch != sessionEpoch) return@execute
                localOnnxEngine.setSourceEmbedding(emb)
                isNegotiating = false
                mainHandler.post {
                    if (epoch != sessionEpoch) return@post
                    binding.emptyCardWrap.visibility = View.GONE
                    binding.tvStageEmpty.visibility = View.GONE
                }
                updateStatus(getString(R.string.local_running, accel, 0.0, 0.0))

                cameraBridge.setLocalFrameHandler { uprightBmp ->
                    if (epoch != sessionEpoch || !isLocalModeActive) return@setLocalFrameHandler
                    val mirror = cameraBridge.lensFacing == CameraSelector.LENS_FACING_FRONT
                    val swapped = if (isLivePaused) {
                        if (mirror) {
                            val m = android.graphics.Matrix().apply { postScale(-1f, 1f, uprightBmp.width * 0.5f, uprightBmp.height * 0.5f) }
                            Bitmap.createBitmap(uprightBmp, 0, 0, uprightBmp.width, uprightBmp.height, m, false)
                        } else {
                            uprightBmp.copy(Bitmap.Config.ARGB_8888, false)
                        }
                    } else {
                        localOnnxEngine.processFrame(uprightBmp, mirrorHorizontal = mirror) { stats ->
                            if (!isLivePaused) {
                                updateStatus(
                                    getString(R.string.local_running, stats.accelerator, stats.fps, stats.inferMs)
                                )
                            }
                        }
                    }
                    if (isRecording) {
                        mp4Recorder?.onBitmapFrame(swapped, System.nanoTime())
                    }
                    // LocalOnnxSwapEngine.processFrame() already returns an owned copy inside synchronized(lock)
                    val snapshot = swapped
                    mainHandler.post {
                        if (epoch == sessionEpoch && isLocalModeActive) {
                            // Do not synchronously recycle previous bitmap while HWUI RenderThread may still draw it
                            binding.ivLocalOutput.setImageBitmap(snapshot)
                            lastDisplayedLocalBmp = snapshot
                        } else {
                            snapshot.recycle()
                        }
                    }
                }
            } catch (e: Exception) {
                if (epoch == sessionEpoch) {
                    isNegotiating = false
                    isLocalModeActive = false
                    cameraBridge.setLocalFrameHandler(null)
                    mainHandler.post {
                        binding.ivLocalOutput.setImageDrawable(null)
                        binding.ivLocalOutput.visibility = View.GONE
                        if (activeMode == "live") {
                            binding.remoteRenderer.visibility = View.VISIBLE
                            binding.emptyCardWrap.visibility = View.VISIBLE
                            binding.tvStageEmpty.visibility = View.VISIBLE
                            binding.btnStart.text = getString(R.string.start_swap)
                            updatePrimaryCtaStyle(isStop = false)
                            binding.btnPause.visibility = View.GONE
                        }
                    }
                    updateStatus(getString(R.string.connect_failed, e.message ?: ""), toast = true)
                }
            }
        }
    }

    private fun stopSession() {
        isNegotiating = false
        isLocalModeActive = false
        isLivePaused = false
        sessionEpoch++
        if (isRecording) stopRecording(autoShare = false)
        cameraBridge.setObserver(null)
        cameraBridge.setLocalFrameHandler(null)
        remoteVideoTrack?.removeSink(binding.remoteRenderer)
        remoteVideoTrack = null
        localVideoTrack?.setEnabled(false)
        localVideoTrack?.dispose()
        localVideoTrack = null
        peerConnection?.close()
        peerConnection?.dispose()
        peerConnection = null
        videoSource?.dispose()
        videoSource = null
        mainHandler.post {
            binding.remoteRenderer.clearImage()
            binding.ivLocalOutput.setImageDrawable(null)
            lastDisplayedLocalBmp = null
            binding.ivLocalOutput.visibility = View.GONE
            if (activeMode == "live") {
                binding.remoteRenderer.visibility = View.VISIBLE
                binding.emptyCardWrap.visibility = View.VISIBLE
                binding.tvStageEmpty.visibility = View.VISIBLE
                binding.btnStart.text = getString(R.string.start_swap)
                updatePrimaryCtaStyle(isStop = false)
                binding.btnPause.visibility = View.GONE
                binding.btnPause.text = getString(R.string.pause)
                if (lastRecordedFile == null) {
                    binding.btnSecondary.visibility = View.GONE
                } else {
                    binding.btnSecondary.visibility = View.VISIBLE
                    binding.btnSecondary.text = getString(R.string.share)
                }
            }
        }

        val sid = sessionId
        val stok = sessionToken
        sessionId = null
        sessionToken = null
        if (sid != null && stok != null) {
            netExecutor.execute { try { ApiClient(serverUrl(), apiToken()).deleteSession(sid, stok) } catch (_: Exception) { } }
        }
        updateStatus(getString(R.string.stopped))
    }

    private fun toggleRecording() {
        val track = remoteVideoTrack
        if (!isRecording) {
            if (track == null && !isLocalModeActive) {
                updateStatus(getString(R.string.need_source), toast = true)
                return
            }
            val dir = File(cacheDir, "recordings").apply { mkdirs() }
            val outFile = File(dir, "visageweave_${System.currentTimeMillis()}.mp4")
            val recorder = Mp4VideoRecorder(outFile)
            track?.addSink(recorder)
            mp4Recorder = recorder
            pendingRecordedFile = outFile
            lastRecordedFile = null
            isRecording = true
            binding.btnSecondary.text = getString(R.string.stop_record)
            updateStatus(getString(R.string.rec_started))
        } else {
            stopRecording(autoShare = true)
        }
    }

    private var pendingRecordedFile: File? = null

    private fun stopRecording(autoShare: Boolean) {
        val recorder = mp4Recorder
        val finishedFile = pendingRecordedFile
        mp4Recorder = null
        pendingRecordedFile = null
        isRecording = false
        val track = remoteVideoTrack
        if (recorder != null) {
            track?.removeSink(recorder)
        }
        mainHandler.post {
            if (activeMode == "live") {
                binding.btnSecondary.text = getString(R.string.record)
            }
        }
        if (recorder != null) {
            netExecutor.execute {
                val saved = recorder.stop()
                if (!saved) {
                    lastRecordedFile = null
                    return@execute
                }
                lastRecordedFile = finishedFile
                updateStatus(getString(R.string.rec_saved), toast = autoShare)
                mainHandler.post {
                    if (activeMode == "live" && !isLocalModeActive && sessionId == null && lastRecordedFile != null) {
                        binding.btnSecondary.visibility = View.VISIBLE
                        binding.btnSecondary.text = getString(R.string.share)
                    }
                    if (autoShare) shareRecording()
                }
            }
        }
    }

    private fun shareRecording() {
        val file = lastRecordedFile ?: return
        val uri = FileProvider.getUriForFile(this, "${packageName}.fileprovider", file)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = if (file.extension == "png") "image/*" else "video/*"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(intent, getString(R.string.share_title)))
    }

    private fun updateSourceLabel(count: Int) {
        mainHandler.post {
            binding.tvSourceLabel.text = if (count > 1) {
                "${getString(R.string.source_portrait)} (${count}x)"
            } else {
                getString(R.string.source_portrait)
            }
        }
    }

    private fun updateStatus(msg: String, toast: Boolean = false) {
        mainHandler.post {
            binding.tvStatus.text = msg
            if (toast) Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
        }
    }

    override fun onStop() {
        super.onStop()
        if (!isPickingMedia && !isOpeningSettings && !isChangingConfigurations) {
            if (sessionId != null || isNegotiating || isLocalModeActive) stopSession()
            cameraBridge.stop()
            localOnnxEngine.unloadSessions()
        }
    }

    @Suppress("DEPRECATION")
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= android.content.ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN && !isLocalModeActive) {
            localOnnxEngine.unloadSessions()
        }
    }

    override fun onResume() {
        super.onResume()
        isOpeningSettings = false
        if (activeMode == "live" &&
            !isLocalModeActive &&
            sessionId == null &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            cameraBridge.start(this, binding.localPreview) { err -> updateStatus(err) }
        }
    }

    override fun onDestroy() {
        cancelFileJob()
        stopSession()
        cameraBridge.release()
        localOnnxEngine.release()
        binding.remoteRenderer.release()
        peerFactory?.dispose()
        peerFactory = null
        eglBase.release()
        netExecutor.shutdown()
        super.onDestroy()
    }
}
