package org.visageweave.android

object MnnBridge {
    init {
        try { System.loadLibrary("c++_shared") } catch (_: Throwable) {}
        System.loadLibrary("MNN")
        try { System.loadLibrary("MNN_Vulkan") } catch (_: Throwable) {}
        try { System.loadLibrary("MNN_CL") } catch (_: Throwable) {}
        System.loadLibrary("visageweave_mnn")
    }

    const val BACKEND_CPU = 0
    const val BACKEND_VULKAN = 1
    const val BACKEND_OPENCL = 2

    @JvmStatic
    external fun nativeCreateSession(
        modelPath: String,
        backendMode: Int,
        numThreads: Int,
        precisionMode: Int
    ): Long

    @JvmStatic
    external fun nativeGetBackendName(handle: Long): String

    @JvmStatic
    external fun nativeReleaseSession(handle: Long)

    @JvmStatic
    external fun nativeRunDet(
        handle: Long,
        inputNchw: FloatArray,
        detSize: Int,
        outArrays: Array<FloatArray?>
    ): Boolean

    @JvmStatic
    external fun nativeRunSwap(
        handle: Long,
        sourceEmb: FloatArray,
        targetNchw: FloatArray,
        outputNchw: FloatArray
    ): Boolean

    @JvmStatic
    external fun nativeRunSwapArgb(
        handle: Long,
        sourceEmb: FloatArray,
        cropArgb: IntArray,
        outArgb: IntArray
    ): Boolean

    @JvmStatic
    external fun nativeRunSwapSimSwapArgb(
        handle: Long,
        sourceEmb: FloatArray,
        swapSize: Int,
        cropArgb: IntArray,
        outArgb: IntArray
    ): Boolean

    @JvmStatic
    external fun nativeSetMobileFaceSwapWeights(
        handle: Long,
        weightsFlat: FloatArray
    ): Boolean

    @JvmStatic
    external fun nativeRunMobileFaceSwapArgb(
        handle: Long,
        swapSize: Int,
        cropArgb: IntArray,
        outArgb: IntArray
    ): Boolean
}
