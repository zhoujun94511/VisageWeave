package org.visageweave.android

import android.app.ActivityManager
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build

/**
 * Forward-compatible hardware capability gate for 256x256 on-device ONNX Live face swapping.
 *
 * Uses pure capability thresholds (no hardcoded SoC model whitelist) so all current and future
 * flagship Android devices qualify automatically:
 *   - 64-bit ARM (`arm64-v8a`)
 *   - Android 14+ (API 34+)
 *   - >= 12 GB RAM class (>= 9.5 GB usable reported by ActivityManager)
 *   - >= 8 CPU cores
 *   - Modern GPU/NPU tier: Vulkan >= 1.3 (`0x403000`) or Media Performance Class >= 34
 *
 * Devices below this threshold automatically hide on-device controls and use Cloud/Server WebRTC.
 */
object DeviceCapability {
    private const val MIN_RAM_BYTES = 9_500_000_000L
    private const val MIN_CPU_CORES = 8
    private const val VULKAN_1_3_VERSION = 0x403000 // VK_MAKE_API_VERSION(0, 1, 3, 0)

    fun supportsOnDeviceSwap(context: Context): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE) return false

        val isArm64 = Build.SUPPORTED_64_BIT_ABIS.any { it.equals("arm64-v8a", ignoreCase = true) }
        if (!isArm64) return false

        if (Runtime.getRuntime().availableProcessors() < MIN_CPU_CORES) return false

        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return false
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)
        if (memInfo.totalMem < MIN_RAM_BYTES) return false

        val hasVulkan13 = context.packageManager.hasSystemFeature(
            PackageManager.FEATURE_VULKAN_HARDWARE_VERSION,
            VULKAN_1_3_VERSION
        )
        val hasPerfClass34 = Build.VERSION.MEDIA_PERFORMANCE_CLASS >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE
        return hasVulkan13 || hasPerfClass34
    }
}
