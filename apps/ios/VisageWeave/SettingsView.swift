import SwiftUI

struct SettingsView: View {
    @Environment(\.dismiss) private var dismiss
    @Binding var serverURL: String
    @Binding var apiToken: String
    @Binding var rightsAck: Bool
    @Binding var consentAck: Bool
    var onLoadDemo: () -> Void
    var onClearLocalModels: (() -> Void)? = nil

    @AppStorage("vw_lang") private var appLang = "zh-Hans"
    @AppStorage("vw_quality") private var qualityPreset: String = "480p30"
    @AppStorage("vw_enhance_strength") private var enhanceStrength: Double = 0.35
    @AppStorage("vw_swap_opacity") private var swapOpacity: Double = 1.0
    @AppStorage("vw_detect_interval") private var detectInterval: Int = 1
    @AppStorage("vw_color_match_mode") private var colorMatchMode: String = "lab"
    @AppStorage("vw_mask_blur") private var maskBlur: Double = 0.30
    @AppStorage("vw_face_scale") private var faceScale: Double = 1.00
    @AppStorage("vw_color_match") private var colorMatch: Bool = true
    @AppStorage("vw_mouth_mask") private var mouthMask: Bool = false
    @AppStorage("vw_many_faces") private var manyFaces: Bool = false
    @AppStorage("vw_use_occluder") private var useOccluder: Bool = true
    @AppStorage("vw_live_engine") private var liveEngine: String = "cloud"
    @ObservedObject private var localModels = LocalModelManager.shared
    @State private var probeStatus = ""

    var body: some View {
        NavigationStack {
            Form {
                Section(L10n.tr("server_section", lang: appLang)) {
                    TextField(L10n.tr("server_url", lang: appLang), text: $serverURL)
                        .keyboardType(.URL)
                        .autocorrectionDisabled()
                    SecureField(L10n.tr("api_token", lang: appLang), text: $apiToken)
                    Button(L10n.tr("test_conn", lang: appLang)) { checkServer() }
                    Text(probeStatus.isEmpty ? L10n.tr("not_tested", lang: appLang) : probeStatus)
                        .font(.caption)
                        .foregroundColor(.secondary)
                }

                if LocalModelManager.supportsOnDeviceSwap {
                    Section(L10n.tr("live_engine_section", lang: appLang)) {
                        Picker(L10n.tr("live_engine_mode", lang: appLang), selection: $liveEngine) {
                            Text(L10n.tr("engine_cloud", lang: appLang)).tag("cloud")
                            Text(L10n.tr("engine_local", lang: appLang)).tag("local")
                        }
                        if localModels.isDownloading {
                            VStack(alignment: .leading, spacing: 6) {
                                ProgressView(value: localModels.downloadProgress)
                                Text(localModels.statusText)
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                            }
                        } else if localModels.modelsReady {
                            Label(L10n.tr("local_models_ready", lang: appLang), systemImage: "checkmark.seal.fill")
                                .foregroundColor(.green)
                                .font(.subheadline)
                            Button(L10n.tr("clear_local_models", lang: appLang), role: .destructive) {
                                localModels.clearModels()
                                liveEngine = "cloud"
                                onClearLocalModels?()
                            }
                        } else {
                            Button(L10n.tr("download_local_models", lang: appLang)) {
                                Task {
                                    await localModels.downloadRequiredModels(serverURL: serverURL, apiToken: apiToken)
                                }
                            }
                            if !localModels.statusText.isEmpty {
                                Text(localModels.statusText)
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                            }
                        }
                    }
                }

                Section(L10n.tr("privacy_section", lang: appLang)) {
                    Toggle(L10n.tr("rights_toggle", lang: appLang), isOn: $rightsAck)
                    Toggle(L10n.tr("consent_toggle", lang: appLang), isOn: $consentAck)
                }

                Section(L10n.tr("tuning_section", lang: appLang)) {
                    Picker(L10n.tr("quality_preset", lang: appLang), selection: $qualityPreset) {
                        Text("360p · 15 FPS").tag("360p15")
                        Text("480p · 15 FPS").tag("480p15")
                        Text("480p · 30 FPS").tag("480p30")
                        Text("720p · 24 FPS").tag("720p24")
                        Text("720p · 30 FPS").tag("720p30")
                        Text("720p · 60 FPS").tag("720p60")
                    }
                    let isLocalSelected = LocalModelManager.supportsOnDeviceSwap && liveEngine == "local"
                    Toggle(L10n.tr("mouth_mask", lang: appLang), isOn: $mouthMask)
                    Toggle(L10n.tr("many_faces", lang: appLang), isOn: $manyFaces)
                        .disabled(isLocalSelected)
                }

                Section(L10n.tr("demo_lang_section", lang: appLang)) {
                    Picker(L10n.tr("language", lang: appLang), selection: $appLang) {
                        Text("简体中文").tag("zh-Hans")
                        Text("English").tag("en")
                    }
                    Button(L10n.tr("load_demo", lang: appLang)) {
                        onLoadDemo()
                        dismiss()
                    }
                }
            }
            .navigationTitle(L10n.tr("settings", lang: appLang))
            .navigationBarTitleDisplayMode(.inline)
            .scrollContentBackground(.hidden)
            .background(Color(red: 0.043, green: 0.067, blue: 0.125))
            .preferredColorScheme(.dark)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button(L10n.tr("done", lang: appLang)) { dismiss() }
                }
            }
            .onAppear {
                // Lock internal algorithm parameters to verified optimal defaults
                enhanceStrength = 0.35
                swapOpacity = 1.0
                detectInterval = 1
                colorMatchMode = "lab"
                maskBlur = 0.30
                faceScale = 1.00
                colorMatch = true
                useOccluder = true
            }
        }
    }

    private func checkServer() {
        guard let url = URL(string: "\(serverURL.trimmingCharacters(in: CharacterSet(charactersIn: "/")))/v1/capabilities") else {
            probeStatus = L10n.tr("invalid_url", lang: appLang)
            return
        }
        probeStatus = L10n.tr("testing", lang: appLang)
        Task {
            do {
                var req = URLRequest(url: url)
                req.timeoutInterval = 5.0
                let trimmedToken = apiToken.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmedToken.isEmpty {
                    req.setValue("Bearer \(trimmedToken)", forHTTPHeaderField: "Authorization")
                }
                let (data, _) = try await URLSession.shared.data(for: req)
                let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any]
                if (obj?["auth_valid"] as? Bool) == false {
                    let invalidMsg = appLang == "en" ? "Invalid API Token" : "访问令牌 (API Token) 无效"
                    probeStatus = L10n.fmt("conn_fail_fmt", invalidMsg, lang: appLang)
                    return
                }
                let ready = (obj?["models_ready"] as? Bool) ?? false
                let backend = (obj?["active_backend"] as? String) ?? "unknown"
                probeStatus = ready ? L10n.fmt("conn_ok_fmt", backend, lang: appLang) : L10n.tr("conn_missing", lang: appLang)
            } catch {
                probeStatus = L10n.fmt("conn_fail_fmt", error.localizedDescription, lang: appLang)
            }
        }
    }
}
