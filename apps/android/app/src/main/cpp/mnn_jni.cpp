#include <jni.h>
#include <android/log.h>
#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>
#include <MNN/MNNForwardType.h>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "VisageWeaveMNN", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "VisageWeaveMNN", __VA_ARGS__)

namespace {

struct MnnSessionHolder {
    std::unique_ptr<MNN::Interpreter> interp;
    MNN::Session* session = nullptr;
    MNNForwardType backend = MNN_FORWARD_CPU;
    std::string accelName;
    std::unique_ptr<MNN::Tensor> cachedSwapOut;
    std::vector<float> mfsWeights;
};

MNNForwardType parseBackend(int mode) {
    switch (mode) {
        case 1: return MNN_FORWARD_VULKAN;
        case 2: return MNN_FORWARD_OPENCL;
        default: return MNN_FORWARD_CPU;
    }
}

const char* backendLabel(MNNForwardType t) {
    switch (t) {
        case MNN_FORWARD_VULKAN: return "MNN-Vulkan-FP16";
        case MNN_FORWARD_OPENCL: return "MNN-OpenCL-FP16";
        default: return "MNN-CPU-FP16";
    }
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_org_visageweave_android_MnnBridge_nativeCreateSession(
    JNIEnv* env,
    jclass /*clazz*/,
    jstring jModelPath,
    jint backendMode,
    jint numThreads,
    jint precisionMode
) {
    const char* rawPath = env->GetStringUTFChars(jModelPath, nullptr);
    std::string modelPath(rawPath ? rawPath : "");
    env->ReleaseStringUTFChars(jModelPath, rawPath);
    if (modelPath.empty()) return 0;

    std::unique_ptr<MNN::Interpreter> interp(MNN::Interpreter::createFromFile(modelPath.c_str()));
    if (!interp) {
        LOGW("Failed to create MNN Interpreter from %s", modelPath.c_str());
        return 0;
    }

    MNN::ScheduleConfig cfg;
    cfg.type = parseBackend(backendMode);
    cfg.numThread = numThreads > 0 ? numThreads : 4;
    if (cfg.type == MNN_FORWARD_OPENCL) {
        cfg.mode = MNN_GPU_MEMORY_IMAGE | MNN_GPU_TUNING_WIDE;
        std::string cachePath = modelPath + ".clcache";
        interp->setCacheFile(cachePath.c_str());
    } else if (cfg.type == MNN_FORWARD_VULKAN) {
        cfg.mode = MNN_GPU_TUNING_WIDE;
    }

    MNN::BackendConfig bcfg;
    bcfg.precision = (precisionMode == 0)
        ? MNN::BackendConfig::Precision_Normal
        : MNN::BackendConfig::Precision_Low;
    bcfg.power = MNN::BackendConfig::Power_High;
    bcfg.memory = MNN::BackendConfig::Memory_Normal;
    cfg.backendConfig = &bcfg;

    MNN::Session* sess = interp->createSession(cfg);
    if (!sess) {
        LOGW("createSession failed for backend=%d on %s", backendMode, modelPath.c_str());
        return 0;
    }

    auto* holder = new MnnSessionHolder();
    holder->interp = std::move(interp);
    holder->session = sess;
    holder->backend = cfg.type;
    holder->accelName = backendLabel(cfg.type);
    LOGI("Created MNN session (%s) for %s", holder->accelName.c_str(), modelPath.c_str());
    return reinterpret_cast<jlong>(holder);
}

JNIEXPORT jstring JNICALL
Java_org_visageweave_android_MnnBridge_nativeGetBackendName(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong handle
) {
    auto* holder = reinterpret_cast<MnnSessionHolder*>(handle);
    if (!holder) return env->NewStringUTF("NONE");
    return env->NewStringUTF(holder->accelName.c_str());
}

JNIEXPORT void JNICALL
Java_org_visageweave_android_MnnBridge_nativeReleaseSession(
    JNIEnv* /*env*/,
    jclass /*clazz*/,
    jlong handle
) {
    auto* holder = reinterpret_cast<MnnSessionHolder*>(handle);
    if (!holder) return;
    if (holder->interp && holder->session) {
        holder->interp->releaseSession(holder->session);
    }
    delete holder;
}

JNIEXPORT jboolean JNICALL
Java_org_visageweave_android_MnnBridge_nativeRunDet(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong handle,
    jfloatArray jInputNchw,
    jint detSize,
    jobjectArray jOutArrays
) {
    auto* holder = reinterpret_cast<MnnSessionHolder*>(handle);
    if (!holder || !holder->interp || !holder->session) return JNI_FALSE;

    MNN::Tensor* inTensor = holder->interp->getSessionInput(holder->session, "input.1");
    if (!inTensor) inTensor = holder->interp->getSessionInput(holder->session, "input");
    if (!inTensor) inTensor = holder->interp->getSessionInput(holder->session, nullptr);
    if (!inTensor) return JNI_FALSE;

    // Resize dynamic SCRFD input to [1, 3, detSize, detSize] if needed
    auto curShape = inTensor->shape();
    if (curShape.size() != 4 || curShape[2] != detSize || curShape[3] != detSize) {
        holder->interp->resizeTensor(inTensor, {1, 3, detSize, detSize});
        holder->interp->resizeSession(holder->session);
    }

    jfloat* inPtr = env->GetFloatArrayElements(jInputNchw, nullptr);
    std::unique_ptr<MNN::Tensor> hostIn(
        MNN::Tensor::create<float>({1, 3, detSize, detSize}, inPtr, MNN::Tensor::CAFFE)
    );
    inTensor->copyFromHostTensor(hostIn.get());
    env->ReleaseFloatArrayElements(jInputNchw, inPtr, JNI_ABORT);

    if (holder->interp->runSession(holder->session) != MNN::NO_ERROR) {
        LOGW("nativeRunDet: runSession failed on %s", holder->accelName.c_str());
        return JNI_FALSE;
    }

    static const char* kDetOutNames[9] = {"448", "471", "494", "451", "474", "497", "454", "477", "500"};
    static const char* kDetOutNamesAlt[9] = {"0", "1", "2", "3", "4", "5", "6", "7", "8"};
    int foundCount = 0;
    for (int i = 0; i < 9; ++i) {
        MNN::Tensor* outT = holder->interp->getSessionOutput(holder->session, kDetOutNames[i]);
        if (!outT) outT = holder->interp->getSessionOutput(holder->session, kDetOutNamesAlt[i]);
        if (!outT) continue;
        foundCount++;
        std::unique_ptr<MNN::Tensor> hostOut(new MNN::Tensor(outT, MNN::Tensor::CAFFE));
        outT->copyToHostTensor(hostOut.get());
        int count = hostOut->elementSize();
        jfloatArray jArr = env->NewFloatArray(count);
        if (jArr) {
            env->SetFloatArrayRegion(jArr, 0, count, hostOut->host<float>());
            env->SetObjectArrayElement(jOutArrays, i, jArr);
            env->DeleteLocalRef(jArr);
        }
    }
    if (foundCount < 9) {
        auto allOuts = holder->interp->getSessionOutputAll(holder->session);
        std::string names;
        for (const auto& kv : allOuts) {
            names += kv.first + " ";
        }
        LOGW("nativeRunDet: found=%d/9 outputs on %s, available=[%s]", foundCount, holder->accelName.c_str(), names.c_str());
    }
    return foundCount == 9 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_org_visageweave_android_MnnBridge_nativeRunSwap(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong handle,
    jfloatArray jSourceEmb,
    jfloatArray jTargetNchw,
    jfloatArray jOutputNchw
) {
    auto* holder = reinterpret_cast<MnnSessionHolder*>(handle);
    if (!holder || !holder->interp || !holder->session) return JNI_FALSE;

    MNN::Tensor* srcT = holder->interp->getSessionInput(holder->session, "source");
    MNN::Tensor* tgtT = holder->interp->getSessionInput(holder->session, "target");
    if (!srcT || !tgtT) return JNI_FALSE;

    jfloat* srcPtr = env->GetFloatArrayElements(jSourceEmb, nullptr);
    std::unique_ptr<MNN::Tensor> hostSrc(
        MNN::Tensor::create<float>({1, 512}, srcPtr, MNN::Tensor::CAFFE)
    );
    srcT->copyFromHostTensor(hostSrc.get());
    env->ReleaseFloatArrayElements(jSourceEmb, srcPtr, JNI_ABORT);

    jfloat* tgtPtr = env->GetFloatArrayElements(jTargetNchw, nullptr);
    std::unique_ptr<MNN::Tensor> hostTgt(
        MNN::Tensor::create<float>({1, 3, 256, 256}, tgtPtr, MNN::Tensor::CAFFE)
    );
    tgtT->copyFromHostTensor(hostTgt.get());
    env->ReleaseFloatArrayElements(jTargetNchw, tgtPtr, JNI_ABORT);

    if (holder->interp->runSession(holder->session) != MNN::NO_ERROR) {
        LOGW("nativeRunSwap: runSession failed on %s", holder->accelName.c_str());
        return JNI_FALSE;
    }

    MNN::Tensor* outT = holder->interp->getSessionOutput(holder->session, "output");
    if (!outT) outT = holder->interp->getSessionOutput(holder->session, nullptr);
    if (!outT) {
        LOGW("nativeRunSwapSimSwapArgb: outT is null on %s", holder->accelName.c_str());
        return JNI_FALSE;
    }

    if (!holder->cachedSwapOut) {
        holder->cachedSwapOut.reset(new MNN::Tensor(outT, MNN::Tensor::CAFFE));
    }
    outT->copyToHostTensor(holder->cachedSwapOut.get());
    const int expected = 3 * 256 * 256;
    const int count = std::min(expected, holder->cachedSwapOut->elementSize());
    env->SetFloatArrayRegion(jOutputNchw, 0, count, holder->cachedSwapOut->host<float>());
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_org_visageweave_android_MnnBridge_nativeRunSwapArgb(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong handle,
    jfloatArray jSourceEmb,
    jintArray jCropArgb,
    jintArray jOutArgb
) {
    auto* holder = reinterpret_cast<MnnSessionHolder*>(handle);
    if (!holder || !holder->interp || !holder->session) return JNI_FALSE;

    MNN::Tensor* srcT = holder->interp->getSessionInput(holder->session, "source");
    MNN::Tensor* tgtT = holder->interp->getSessionInput(holder->session, "target");
    if (!srcT || !tgtT) return JNI_FALSE;

    jfloat* srcPtr = env->GetFloatArrayElements(jSourceEmb, nullptr);
    std::unique_ptr<MNN::Tensor> hostSrc(
        MNN::Tensor::create<float>({1, 512}, srcPtr, MNN::Tensor::CAFFE)
    );
    srcT->copyFromHostTensor(hostSrc.get());
    env->ReleaseFloatArrayElements(jSourceEmb, srcPtr, JNI_ABORT);

    constexpr int kPlane = 256 * 256;
    std::vector<float> tgtBuf(3 * kPlane);
    jint* cropPtr = env->GetIntArrayElements(jCropArgb, nullptr);
    constexpr float kInv127 = 1.0f / 127.5f;
    float* rDst = tgtBuf.data();
    float* gDst = tgtBuf.data() + kPlane;
    float* bDst = tgtBuf.data() + 2 * kPlane;
    for (int i = 0; i < kPlane; ++i) {
        const uint32_t px = static_cast<uint32_t>(cropPtr[i]);
        rDst[i] = static_cast<float>((px >> 16) & 0xFF) * kInv127 - 1.0f;
        gDst[i] = static_cast<float>((px >> 8) & 0xFF) * kInv127 - 1.0f;
        bDst[i] = static_cast<float>(px & 0xFF) * kInv127 - 1.0f;
    }
    env->ReleaseIntArrayElements(jCropArgb, cropPtr, JNI_ABORT);

    std::unique_ptr<MNN::Tensor> hostTgt(
        MNN::Tensor::create<float>({1, 3, 256, 256}, tgtBuf.data(), MNN::Tensor::CAFFE)
    );
    tgtT->copyFromHostTensor(hostTgt.get());

    if (holder->interp->runSession(holder->session) != MNN::NO_ERROR) {
        LOGW("nativeRunSwap: runSession failed on %s", holder->accelName.c_str());
        return JNI_FALSE;
    }

    MNN::Tensor* outT = holder->interp->getSessionOutput(holder->session, "output");
    if (!outT) outT = holder->interp->getSessionOutput(holder->session, nullptr);
    if (!outT) {
        LOGW("nativeRunSwapSimSwapArgb: outT is null on %s", holder->accelName.c_str());
        return JNI_FALSE;
    }

    if (!holder->cachedSwapOut) {
        holder->cachedSwapOut.reset(new MNN::Tensor(outT, MNN::Tensor::CAFFE));
    }
    outT->copyToHostTensor(holder->cachedSwapOut.get());
    const float* outPtr = holder->cachedSwapOut->host<float>();
    const float* rSrc = outPtr;
    const float* gSrc = outPtr + kPlane;
    const float* bSrc = outPtr + 2 * kPlane;

    static int sMfsLog = 0;
    if ((++sMfsLog % 30) == 1) {
        float mn = 1e9f, mx = -1e9f;
        double sum = 0.0;
        int nans = 0;
        for (int i = 0; i < 3 * kPlane; ++i) {
            float v = outPtr[i];
            if (v != v) { nans++; continue; }
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            sum += v;
        }
        auto shp = outT->shape();
        LOGI("MFS out (%s) shape=[%d,%d,%d,%d] min=%.3f max=%.3f mean=%.3f nans=%d",
             holder->accelName.c_str(),
             shp.size() > 0 ? shp[0] : -1, shp.size() > 1 ? shp[1] : -1,
             shp.size() > 2 ? shp[2] : -1, shp.size() > 3 ? shp[3] : -1,
             mn, mx, sum / (3 * kPlane), nans);
    }

    static int sLogCounter = 0;
    if ((++sLogCounter % 30) == 1) {
        float mn = 1e9f, mx = -1e9f;
        double sum = 0.0;
        int nans = 0;
        for (int i = 0; i < 3 * kPlane; ++i) {
            float v = outPtr[i];
            if (v != v) { nans++; continue; }
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            sum += v;
        }
        LOGI("simswap out stats (%s): min=%.3f max=%.3f mean=%.3f nans=%d",
             holder->accelName.c_str(), mn, mx, sum / (3 * kPlane), nans);
    }

    jint* outArgb = env->GetIntArrayElements(jOutArgb, nullptr);
    for (int i = 0; i < kPlane; ++i) {
        float rf = rSrc[i] * 0.5f + 0.5f;
        float gf = gSrc[i] * 0.5f + 0.5f;
        float bf = bSrc[i] * 0.5f + 0.5f;
        int r = static_cast<int>((rf < 0.f ? 0.f : (rf > 1.f ? 1.f : rf)) * 255.f);
        int g = static_cast<int>((gf < 0.f ? 0.f : (gf > 1.f ? 1.f : gf)) * 255.f);
        int b = static_cast<int>((bf < 0.f ? 0.f : (bf > 1.f ? 1.f : bf)) * 255.f);
        outArgb[i] = static_cast<jint>(0xFF000000u | (r << 16) | (g << 8) | b);
    }
    env->ReleaseIntArrayElements(jOutArgb, outArgb, 0);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_org_visageweave_android_MnnBridge_nativeRunSwapSimSwapArgb(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong handle,
    jfloatArray jSourceEmb,
    jint swapSize,
    jintArray jCropArgb,
    jintArray jOutArgb
) {
    auto* holder = reinterpret_cast<MnnSessionHolder*>(handle);
    if (!holder || !holder->interp || !holder->session) return JNI_FALSE;

    MNN::Tensor* srcT = holder->interp->getSessionInput(holder->session, "source");
    MNN::Tensor* tgtT = holder->interp->getSessionInput(holder->session, "target");
    if (!srcT || !tgtT) return JNI_FALSE;

    auto curShape = tgtT->shape();
    if (curShape.size() != 4 || curShape[2] != swapSize || curShape[3] != swapSize) {
        holder->interp->resizeTensor(tgtT, {1, 3, swapSize, swapSize});
        holder->interp->resizeSession(holder->session);
        holder->cachedSwapOut.reset();
    }

    jfloat* srcPtr = env->GetFloatArrayElements(jSourceEmb, nullptr);
    std::unique_ptr<MNN::Tensor> hostSrc(
        MNN::Tensor::create<float>({1, 512}, srcPtr, MNN::Tensor::CAFFE)
    );
    srcT->copyFromHostTensor(hostSrc.get());
    env->ReleaseFloatArrayElements(jSourceEmb, srcPtr, JNI_ABORT);

    const int kPlane = swapSize * swapSize;
    std::vector<float> tgtBuf(3 * kPlane);
    jint* cropPtr = env->GetIntArrayElements(jCropArgb, nullptr);
    constexpr float kInv255 = 1.0f / 255.0f;
    constexpr float kMeanR = 0.485f, kMeanG = 0.456f, kMeanB = 0.406f;
    constexpr float kInvStdR = 1.0f / 0.229f, kInvStdG = 1.0f / 0.224f, kInvStdB = 1.0f / 0.225f;
    float* rDst = tgtBuf.data();
    float* gDst = tgtBuf.data() + kPlane;
    float* bDst = tgtBuf.data() + 2 * kPlane;
    for (int i = 0; i < kPlane; ++i) {
        const uint32_t px = static_cast<uint32_t>(cropPtr[i]);
        rDst[i] = (static_cast<float>((px >> 16) & 0xFF) * kInv255 - kMeanR) * kInvStdR;
        gDst[i] = (static_cast<float>((px >> 8) & 0xFF) * kInv255 - kMeanG) * kInvStdG;
        bDst[i] = (static_cast<float>(px & 0xFF) * kInv255 - kMeanB) * kInvStdB;
    }
    env->ReleaseIntArrayElements(jCropArgb, cropPtr, JNI_ABORT);

    std::unique_ptr<MNN::Tensor> hostTgt(
        MNN::Tensor::create<float>({1, 3, swapSize, swapSize}, tgtBuf.data(), MNN::Tensor::CAFFE)
    );
    tgtT->copyFromHostTensor(hostTgt.get());

    if (holder->interp->runSession(holder->session) != MNN::NO_ERROR) {
        LOGW("nativeRunSwap: runSession failed on %s", holder->accelName.c_str());
        return JNI_FALSE;
    }

    MNN::Tensor* outT = holder->interp->getSessionOutput(holder->session, "output");
    if (!outT) outT = holder->interp->getSessionOutput(holder->session, nullptr);
    if (!outT) {
        LOGW("nativeRunSwapSimSwapArgb: outT is null on %s", holder->accelName.c_str());
        return JNI_FALSE;
    }

    if (!holder->cachedSwapOut) {
        holder->cachedSwapOut.reset(new MNN::Tensor(outT, MNN::Tensor::CAFFE));
    }
    outT->copyToHostTensor(holder->cachedSwapOut.get());
    const float* outPtr = holder->cachedSwapOut->host<float>();
    const float* rSrc = outPtr;
    const float* gSrc = outPtr + kPlane;
    const float* bSrc = outPtr + 2 * kPlane;

    static int sMfsLog = 0;
    if ((++sMfsLog % 30) == 1) {
        float mn = 1e9f, mx = -1e9f;
        double sum = 0.0;
        int nans = 0;
        for (int i = 0; i < 3 * kPlane; ++i) {
            float v = outPtr[i];
            if (v != v) { nans++; continue; }
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            sum += v;
        }
        auto shp = outT->shape();
        LOGI("MFS out (%s) shape=[%d,%d,%d,%d] min=%.3f max=%.3f mean=%.3f nans=%d",
             holder->accelName.c_str(),
             shp.size() > 0 ? shp[0] : -1, shp.size() > 1 ? shp[1] : -1,
             shp.size() > 2 ? shp[2] : -1, shp.size() > 3 ? shp[3] : -1,
             mn, mx, sum / (3 * kPlane), nans);
    }

    static int sLogCounter = 0;
    if ((++sLogCounter % 30) == 1) {
        float mn = 1e9f, mx = -1e9f;
        double sum = 0.0;
        int nans = 0;
        for (int i = 0; i < 3 * kPlane; ++i) {
            float v = outPtr[i];
            if (v != v) { nans++; continue; }
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            sum += v;
        }
        LOGI("simswap out stats (%s): min=%.3f max=%.3f mean=%.3f nans=%d",
             holder->accelName.c_str(), mn, mx, sum / (3 * kPlane), nans);
    }

    jint* outArgb = env->GetIntArrayElements(jOutArgb, nullptr);
    for (int i = 0; i < kPlane; ++i) {
        float rf = rSrc[i];
        float gf = gSrc[i];
        float bf = bSrc[i];
        int r = static_cast<int>((rf < 0.f ? 0.f : (rf > 1.f ? 1.f : rf)) * 255.f);
        int g = static_cast<int>((gf < 0.f ? 0.f : (gf > 1.f ? 1.f : gf)) * 255.f);
        int b = static_cast<int>((bf < 0.f ? 0.f : (bf > 1.f ? 1.f : bf)) * 255.f);
        outArgb[i] = static_cast<jint>(0xFF000000u | (r << 16) | (g << 8) | b);
    }
    env->ReleaseIntArrayElements(jOutArgb, outArgb, 0);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_org_visageweave_android_MnnBridge_nativeSetMobileFaceSwapWeights(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong handle,
    jfloatArray jWeightsFlat
) {
    auto* holder = reinterpret_cast<MnnSessionHolder*>(handle);
    if (!holder || !holder->interp || !holder->session) return JNI_FALSE;

    static const char* kMfsNames[18] = {
        "w_enc_0", "w_enc_1", "w_enc_2", "w_enc_3", "w_enc_4",
        "w_dec_0", "w_dec_1", "w_dec_2", "w_dec_3",
        "mod_enc_0", "mod_enc_1", "mod_enc_2", "mod_enc_3", "mod_enc_4",
        "mod_dec_0", "mod_dec_1", "mod_dec_2", "mod_dec_3"
    };
    static const int kMfsShapes[18][4] = {
        {1, 3, 4, 4}, {1, 32, 4, 4}, {1, 64, 4, 4}, {1, 128, 4, 4}, {1, 256, 4, 4},
        {1, 512, 3, 3}, {1, 512, 3, 3}, {1, 256, 3, 3}, {1, 128, 3, 3},
        {32, 3, 1, 1}, {64, 32, 1, 1}, {128, 64, 1, 1}, {256, 128, 1, 1}, {512, 256, 1, 1},
        {256, 512, 1, 1}, {128, 512, 1, 1}, {64, 256, 1, 1}, {32, 128, 1, 1}
    };

    const jsize totalLen = env->GetArrayLength(jWeightsFlat);
    jfloat* wPtr = env->GetFloatArrayElements(jWeightsFlat, nullptr);
    holder->mfsWeights.assign(wPtr, wPtr + totalLen);
    env->ReleaseFloatArrayElements(jWeightsFlat, wPtr, JNI_ABORT);

    jsize offset = 0;
    for (int i = 0; i < 18; ++i) {
        const int n = kMfsShapes[i][0] * kMfsShapes[i][1] * kMfsShapes[i][2] * kMfsShapes[i][3];
        if (offset + n > totalLen) {
            LOGW("nativeSetMobileFaceSwapWeights: weight array too short at idx=%d (%d > %d)", i, offset + n, totalLen);
            holder->mfsWeights.clear();
            return JNI_FALSE;
        }
        offset += n;
    }
    LOGI("Cached MobileFaceSwap dynamic weights (%d floats) for %s", offset, holder->accelName.c_str());
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_org_visageweave_android_MnnBridge_nativeRunMobileFaceSwapArgb(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong handle,
    jint swapSize,
    jintArray jCropArgb,
    jintArray jOutArgb
) {
    auto* holder = reinterpret_cast<MnnSessionHolder*>(handle);
    if (!holder || !holder->interp || !holder->session || holder->mfsWeights.empty()) return JNI_FALSE;

    static const char* kMfsNames[18] = {
        "w_enc_0", "w_enc_1", "w_enc_2", "w_enc_3", "w_enc_4",
        "w_dec_0", "w_dec_1", "w_dec_2", "w_dec_3",
        "mod_enc_0", "mod_enc_1", "mod_enc_2", "mod_enc_3", "mod_enc_4",
        "mod_dec_0", "mod_dec_1", "mod_dec_2", "mod_dec_3"
    };
    static const int kMfsShapes[18][4] = {
        {1, 3, 4, 4}, {1, 32, 4, 4}, {1, 64, 4, 4}, {1, 128, 4, 4}, {1, 256, 4, 4},
        {1, 512, 3, 3}, {1, 512, 3, 3}, {1, 256, 3, 3}, {1, 128, 3, 3},
        {32, 3, 1, 1}, {64, 32, 1, 1}, {128, 64, 1, 1}, {256, 128, 1, 1}, {512, 256, 1, 1},
        {256, 512, 1, 1}, {128, 512, 1, 1}, {64, 256, 1, 1}, {32, 128, 1, 1}
    };
    size_t offset = 0;
    for (int i = 0; i < 18; ++i) {
        const int n = kMfsShapes[i][0] * kMfsShapes[i][1] * kMfsShapes[i][2] * kMfsShapes[i][3];
        MNN::Tensor* t = holder->interp->getSessionInput(holder->session, kMfsNames[i]);
        if (!t) return JNI_FALSE;
        std::vector<int> shp = {kMfsShapes[i][0], kMfsShapes[i][1], kMfsShapes[i][2], kMfsShapes[i][3]};
        std::unique_ptr<MNN::Tensor> hostW(
            MNN::Tensor::create<float>(shp, holder->mfsWeights.data() + offset, MNN::Tensor::CAFFE)
        );
        t->copyFromHostTensor(hostW.get());
        offset += static_cast<size_t>(n);
    }

    MNN::Tensor* attT = holder->interp->getSessionInput(holder->session, "att_img");
    if (!attT) return JNI_FALSE;

    const int kPlane = swapSize * swapSize;
    std::vector<float> tgtBuf(3 * kPlane);
    jint* cropPtr = env->GetIntArrayElements(jCropArgb, nullptr);
    constexpr float kInv255 = 1.0f / 255.0f;
    float* rDst = tgtBuf.data();
    float* gDst = tgtBuf.data() + kPlane;
    float* bDst = tgtBuf.data() + 2 * kPlane;
    for (int i = 0; i < kPlane; ++i) {
        const uint32_t px = static_cast<uint32_t>(cropPtr[i]);
        rDst[i] = static_cast<float>((px >> 16) & 0xFF) * kInv255;
        gDst[i] = static_cast<float>((px >> 8) & 0xFF) * kInv255;
        bDst[i] = static_cast<float>(px & 0xFF) * kInv255;
    }
    env->ReleaseIntArrayElements(jCropArgb, cropPtr, JNI_ABORT);

    std::unique_ptr<MNN::Tensor> hostAtt(
        MNN::Tensor::create<float>({1, 3, swapSize, swapSize}, tgtBuf.data(), MNN::Tensor::CAFFE)
    );
    attT->copyFromHostTensor(hostAtt.get());

    if (holder->interp->runSession(holder->session) != MNN::NO_ERROR) {
        LOGW("nativeRunMobileFaceSwapArgb: runSession failed on %s", holder->accelName.c_str());
        return JNI_FALSE;
    }

    MNN::Tensor* outT = holder->interp->getSessionOutput(holder->session, "save_infer_model/scale_0.tmp_0");
    if (!outT) outT = holder->interp->getSessionOutput(holder->session, nullptr);
    if (!outT) return JNI_FALSE;

    if (!holder->cachedSwapOut) {
        holder->cachedSwapOut.reset(new MNN::Tensor(outT, MNN::Tensor::CAFFE));
    }
    outT->copyToHostTensor(holder->cachedSwapOut.get());
    const float* outPtr = holder->cachedSwapOut->host<float>();
    const float* rSrc = outPtr;
    const float* gSrc = outPtr + kPlane;
    const float* bSrc = outPtr + 2 * kPlane;

    static int sMfsLog = 0;
    if ((++sMfsLog % 30) == 1) {
        float mn = 1e9f, mx = -1e9f;
        double sum = 0.0;
        int nans = 0;
        for (int i = 0; i < 3 * kPlane; ++i) {
            float v = outPtr[i];
            if (v != v) { nans++; continue; }
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            sum += v;
        }
        auto shp = outT->shape();
        LOGI("MFS out (%s) shape=[%d,%d,%d,%d] min=%.3f max=%.3f mean=%.3f nans=%d",
             holder->accelName.c_str(),
             shp.size() > 0 ? shp[0] : -1, shp.size() > 1 ? shp[1] : -1,
             shp.size() > 2 ? shp[2] : -1, shp.size() > 3 ? shp[3] : -1,
             mn, mx, sum / (3 * kPlane), nans);
    }

    jint* outArgb = env->GetIntArrayElements(jOutArgb, nullptr);
    for (int i = 0; i < kPlane; ++i) {
        float rf = rSrc[i];
        float gf = gSrc[i];
        float bf = bSrc[i];
        int r = static_cast<int>((rf < 0.f ? 0.f : (rf > 1.f ? 1.f : rf)) * 255.f);
        int g = static_cast<int>((gf < 0.f ? 0.f : (gf > 1.f ? 1.f : gf)) * 255.f);
        int b = static_cast<int>((bf < 0.f ? 0.f : (bf > 1.f ? 1.f : bf)) * 255.f);
        outArgb[i] = static_cast<jint>(0xFF000000u | (r << 16) | (g << 8) | b);
    }
    env->ReleaseIntArrayElements(jOutArgb, outArgb, 0);
    return JNI_TRUE;
}

} // extern "C"
