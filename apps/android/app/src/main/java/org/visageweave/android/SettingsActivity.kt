package org.visageweave.android

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.SeekBar
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.os.LocaleListCompat
import org.visageweave.android.databinding.ActivitySettingsBinding
import java.util.concurrent.Executors

class SettingsActivity : AppCompatActivity() {
    private lateinit var binding: ActivitySettingsBinding
    private lateinit var localModelManager: LocalModelManager
    private val netExecutor = Executors.newSingleThreadExecutor()
    @Volatile
    private var isDownloadingModels = false
    private var clearedLocalModels = false
    private var pendingLoadDemo = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivitySettingsBinding.inflate(layoutInflater)
        setContentView(binding.root)
        localModelManager = LocalModelManager(this)

        val prefs = getSharedPreferences("visageweave_prefs", Context.MODE_PRIVATE)
        binding.etServerUrl.setText(prefs.getString("server_url", "http://127.0.0.1:8010"))
        binding.etApiToken.setText(prefs.getString("api_token", "dev-local-token-change-me"))
        binding.cbRights.isChecked = prefs.getBoolean("rights_ack", false)
        binding.cbConsent.isChecked = prefs.getBoolean("consent_ack", false)
        // Lock non-essential internal algorithm knobs to verified optimal defaults and hide from UI
        binding.sbEnhance.progress = 35
        binding.sbOpacity.progress = 100
        binding.cbColorMatch.isChecked = true
        binding.cbMouthMask.isChecked = prefs.getBoolean("mouth_mask", false)
        binding.cbManyFaces.isChecked = prefs.getBoolean("many_faces", false)
        binding.cbUseOccluder.isChecked = true
        listOf(
            binding.tvEnhanceLabel, binding.sbEnhance,
            binding.tvOpacityLabel, binding.sbOpacity,
            binding.tvDetectIntervalLabel, binding.spDetectInterval,
            binding.tvColorModeLabel, binding.spColorMode,
            binding.tvMaskBlurLabel, binding.sbMaskBlur,
            binding.tvFaceScaleLabel, binding.sbFaceScale,
            binding.cbColorMatch, binding.cbUseOccluder
        ).forEach { it.visibility = View.GONE }

        val qualityKeys = listOf("360p15", "480p15", "480p30", "720p24", "720p30", "720p60")
        val qualityLabels = listOf(
            "360p · 15 FPS",
            "480p · 15 FPS",
            "480p · 30 FPS",
            "720p · 24 FPS",
            "720p · 30 FPS",
            "720p · 60 FPS"
        )
        binding.spQuality.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, qualityLabels)
        val savedQuality = prefs.getString("quality", "480p30") ?: "480p30"
        binding.spQuality.setSelection(qualityKeys.indexOf(savedQuality).coerceAtLeast(0))

        val intervalOptions = listOf("1", "2", "3", "4")
        binding.spDetectInterval.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, intervalOptions)
        val savedInterval = prefs.getInt("detect_interval", 1).toString()
        binding.spDetectInterval.setSelection(intervalOptions.indexOf(savedInterval).coerceAtLeast(0))

        val colorModeKeys = listOf("lab", "reinhard", "hist")
        val colorModeLabels = listOf(
            getString(R.string.color_mode_lab),
            getString(R.string.color_mode_reinhard),
            getString(R.string.color_mode_hist)
        )
        binding.spColorMode.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, colorModeLabels)
        val savedColorMode = prefs.getString("color_match_mode", "lab") ?: "lab"
        binding.spColorMode.setSelection(colorModeKeys.indexOf(savedColorMode).coerceAtLeast(0))

        binding.sbMaskBlur.progress = prefs.getInt("mask_blur_pct", 30).coerceIn(10, 80)
        binding.sbFaceScale.progress = (prefs.getInt("face_scale_pct", 100) - 92).coerceIn(0, 16)
        refreshSeekBarLabels()

        val seekListener = object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                if (fromUser) {
                    if (seekBar === binding.sbOpacity && progress < 10) {
                        binding.sbOpacity.progress = 10
                    } else if (seekBar === binding.sbMaskBlur && progress < 10) {
                        binding.sbMaskBlur.progress = 10
                    }
                }
                refreshSeekBarLabels()
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {
                savePrefs()
            }
        }
        binding.sbEnhance.setOnSeekBarChangeListener(seekListener)
        binding.sbOpacity.setOnSeekBarChangeListener(seekListener)
        binding.sbMaskBlur.setOnSeekBarChangeListener(seekListener)
        binding.sbFaceScale.setOnSeekBarChangeListener(seekListener)

        val onDeviceSupported = DeviceCapability.supportsOnDeviceSwap(this)
        val engineLabels = listOf(getString(R.string.engine_cloud), getString(R.string.engine_local))
        binding.spLiveEngine.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, engineLabels)
        val savedEngine = if (onDeviceSupported) (prefs.getString("live_engine", "cloud") ?: "cloud") else "cloud"
        binding.spLiveEngine.setSelection(if (savedEngine == "local") 1 else 0)
        applyEngineControlState(isLocal = onDeviceSupported && savedEngine == "local")
        binding.spLiveEngine.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                applyEngineControlState(isLocal = onDeviceSupported && position == 1)
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
        if (!onDeviceSupported) {
            binding.llLocalEngineSection.visibility = View.GONE
            prefs.edit().putString("live_engine", "cloud").apply()
        } else {
            binding.llLocalEngineSection.visibility = View.VISIBLE
            refreshLocalModelsUi()
        }

        binding.btnDownloadLocalModels.setOnClickListener {
            if (isDownloadingModels || LocalModelManager.isGlobalDownloading.get()) return@setOnClickListener
            savePrefs()
            val url = binding.etServerUrl.text.toString().trim()
            val token = binding.etApiToken.text.toString().trim()
            isDownloadingModels = true
            binding.btnDownloadLocalModels.isEnabled = false
            binding.btnClearLocalModels.isEnabled = false
            binding.btnDownloadLocalModels.text = getString(R.string.downloading_local_models)
            binding.pbLocalDownload.visibility = View.VISIBLE
            binding.pbLocalDownload.progress = 1
            netExecutor.execute {
                try {
                    localModelManager.downloadAllModels(url, token) { frac, msg ->
                        runOnUiThread {
                            if (isFinishing || isDestroyed) return@runOnUiThread
                            binding.pbLocalDownload.progress = (frac * 100f).toInt().coerceIn(0, 100)
                            binding.tvLocalModelsStatus.text = msg
                        }
                    }
                    runOnUiThread {
                        if (isFinishing || isDestroyed) return@runOnUiThread
                        isDownloadingModels = false
                        binding.btnDownloadLocalModels.isEnabled = true
                        binding.btnClearLocalModels.isEnabled = true
                        binding.btnDownloadLocalModels.text = getString(R.string.download_local_models)
                        binding.pbLocalDownload.visibility = View.GONE
                        refreshLocalModelsUi()
                    }
                } catch (e: Exception) {
                    runOnUiThread {
                        if (isFinishing || isDestroyed) return@runOnUiThread
                        isDownloadingModels = false
                        binding.btnDownloadLocalModels.isEnabled = true
                        binding.btnClearLocalModels.isEnabled = true
                        binding.btnDownloadLocalModels.text = getString(R.string.download_local_models)
                        binding.pbLocalDownload.visibility = View.GONE
                        binding.tvLocalModelsStatus.text = getString(R.string.conn_failed, e.message ?: "")
                    }
                }
            }
        }

        binding.btnClearLocalModels.setOnClickListener {
            if (isDownloadingModels) return@setOnClickListener
            localModelManager.clearModels()
            clearedLocalModels = true
            binding.spLiveEngine.setSelection(0)
            applyEngineControlState(isLocal = false)
            savePrefs()
            refreshLocalModelsUi()
            binding.tvLocalModelsStatus.text = getString(R.string.local_models_cleared)
        }

        binding.btnBack.setOnClickListener {
            savePrefs()
            finish()
        }

        binding.btnDone.setOnClickListener {
            savePrefs()
            finish()
        }

        binding.btnCheckServer.setOnClickListener {
            savePrefs()
            val url = binding.etServerUrl.text.toString().trim()
            val token = binding.etApiToken.text.toString().trim()
            binding.tvConnResult.text = getString(R.string.testing_conn)
            netExecutor.execute {
                try {
                    val caps = ApiClient(url, token).getCapabilities()
                    val authValid = caps.optBoolean("auth_valid", true)
                    val ready = caps.optBoolean("models_ready", false)
                    val backend = caps.optString("active_backend", "unknown")
                    runOnUiThread {
                        binding.tvConnResult.text = when {
                            token.isNotEmpty() && !authValid -> getString(R.string.conn_auth_failed)
                            ready -> getString(R.string.conn_ok_ready, backend)
                            else -> getString(R.string.conn_ok_missing)
                        }
                    }
                } catch (e: Exception) {
                    runOnUiThread {
                        binding.tvConnResult.text = getString(R.string.conn_failed, e.message ?: "")
                    }
                }
            }
        }

        binding.btnLoadDemo.setOnClickListener {
            pendingLoadDemo = true
            savePrefs()
            finish()
        }

        binding.btnSwitchLang.setOnClickListener {
            val appTags = AppCompatDelegate.getApplicationLocales().toLanguageTags()
            val current = appTags.ifEmpty {
                resources.configuration.locales[0]?.toLanguageTag() ?: "zh-CN"
            }
            val next = if (current.startsWith("en", ignoreCase = true)) "zh-CN" else "en"
            AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags(next))
        }
    }

    private fun refreshLocalModelsUi() {
        if (localModelManager.isModelsReady()) {
            val mb = localModelManager.totalDownloadedBytes() / (1024f * 1024f)
            binding.tvLocalModelsStatus.text = getString(R.string.local_models_ready, mb)
        } else {
            binding.tvLocalModelsStatus.text = getString(R.string.local_models_missing)
        }
    }

    private fun refreshSeekBarLabels() {
        val enh = binding.sbEnhance.progress.coerceIn(0, 100)
        val opa = binding.sbOpacity.progress.coerceIn(10, 100)
        val blur = binding.sbMaskBlur.progress.coerceIn(10, 80)
        val scale = (binding.sbFaceScale.progress + 92).coerceIn(92, 108)
        binding.tvEnhanceLabel.text = "${getString(R.string.enhance_label)}: $enh%"
        binding.tvOpacityLabel.text = "${getString(R.string.opacity_label)}: $opa%"
        binding.tvMaskBlurLabel.text = "${getString(R.string.mask_blur_label)}: $blur%"
        binding.tvFaceScaleLabel.text = "${getString(R.string.face_scale_label)}: $scale%"
    }

    private fun applyEngineControlState(isLocal: Boolean) {
        val alpha = if (isLocal) 0.45f else 1.0f
        binding.tvQualityLabel.alpha = alpha
        binding.spQuality.isEnabled = !isLocal
        binding.spQuality.alpha = alpha
        binding.tvColorModeLabel.alpha = alpha
        binding.spColorMode.isEnabled = !isLocal
        binding.spColorMode.alpha = alpha
        binding.cbManyFaces.isEnabled = !isLocal
        binding.cbManyFaces.alpha = alpha
        binding.cbUseOccluder.isEnabled = !isLocal
        binding.cbUseOccluder.alpha = alpha
    }

    private fun savePrefs() {
        val liveEngine = if (DeviceCapability.supportsOnDeviceSwap(this) && binding.spLiveEngine.selectedItemPosition == 1) {
            "local"
        } else {
            "cloud"
        }
        getSharedPreferences("visageweave_prefs", Context.MODE_PRIVATE).edit()
            .putString("server_url", binding.etServerUrl.text.toString().trim())
            .putString("api_token", binding.etApiToken.text.toString().trim())
            .putString("live_engine", liveEngine)
            .putBoolean("rights_ack", binding.cbRights.isChecked)
            .putBoolean("consent_ack", binding.cbConsent.isChecked)
            .putInt("enhance_pct", 35)
            .putInt("swap_opacity_pct", 100)
            .putString(
                "quality",
                listOf("360p15", "480p15", "480p30", "720p24", "720p30", "720p60")
                    .getOrElse(binding.spQuality.selectedItemPosition) { "480p30" }
            )
            .putInt("detect_interval", 1)
            .putString("color_match_mode", "lab")
            .putInt("mask_blur_pct", 30)
            .putInt("face_scale_pct", 100)
            .putBoolean("color_match", true)
            .putBoolean("mouth_mask", binding.cbMouthMask.isChecked)
            .putBoolean("many_faces", binding.cbManyFaces.isChecked)
            .putBoolean("use_occluder", true)
            .apply()
        setResult(
            RESULT_OK,
            Intent()
                .putExtra("settings_updated", true)
                .putExtra("load_demo", pendingLoadDemo)
                .putExtra("cleared_local_models", clearedLocalModels)
        )
    }

    override fun onPause() {
        savePrefs()
        super.onPause()
    }

    override fun onDestroy() {
        if (isDownloadingModels) {
            LocalModelManager.cancelActiveDownload()
        }
        netExecutor.shutdown()
        super.onDestroy()
    }
}
