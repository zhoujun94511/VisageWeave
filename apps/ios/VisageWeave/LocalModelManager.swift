import Foundation
import Metal

/// Downloads and unpacks compiled CoreML `.mlmodelc` bundles (`.vwpkg` format) from the VisageWeave server
/// directly into Application Support with streaming disk I/O (zero RAM spike for 400MB+ swapper weights).
@MainActor
final class LocalModelManager: ObservableObject {
    static let shared = LocalModelManager()

    /// Hardware gate for 256x256 on-device CoreML Live swap:
    /// Requires physical iOS device (non-simulator) with >= 6 GB RAM and Apple GPU family >= apple8 (A15 Bionic / M1+).
    /// Older/lower-RAM devices automatically hide on-device UI and default to Server/Cloud WebRTC mode.
    nonisolated static let supportsOnDeviceSwap: Bool = {
        #if targetEnvironment(simulator)
        return false
        #else
        let minRamBytes: UInt64 = 5_500_000_000 // 6 GB RAM class (~5.5 GB reported usable)
        guard ProcessInfo.processInfo.physicalMemory >= minRamBytes else { return false }
        guard let device = MTLCreateSystemDefaultDevice() else { return false }
        return device.supportsFamily(.apple8)
        #endif
    }()

    static let detectorModelName = "det_10g_fp16"
    static let swapperModelName = "hyperswap_1a_256_fp16"
    static let requiredModels = [detectorModelName, swapperModelName]

    @Published var isDownloading = false
    @Published var downloadProgress: Double = 0.0
    @Published var statusText: String = ""
    @Published var modelsReady: Bool = false

    private let modelsRoot: URL

    init() {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        self.modelsRoot = appSupport.appendingPathComponent("VisageWeaveModels", isDirectory: true)
        try? FileManager.default.createDirectory(at: modelsRoot, withIntermediateDirectories: true)
        var rv = URLResourceValues()
        rv.isExcludedFromBackup = true
        var mutableRoot = self.modelsRoot
        try? mutableRoot.setResourceValues(rv)
        refreshReadyState()
    }

    func modelURL(name: String) -> URL {
        modelsRoot.appendingPathComponent("\(name).mlmodelc", isDirectory: true)
    }

    func refreshReadyState() {
        let fm = FileManager.default
        modelsReady = Self.requiredModels.allSatisfy { name in
            var isDir: ObjCBool = false
            let url = modelURL(name: name)
            return fm.fileExists(atPath: url.path, isDirectory: &isDir) && isDir.boolValue
        }
    }

    func downloadRequiredModels(serverURL: String, apiToken: String) async {
        guard !isDownloading else { return }
        guard let base = URL(string: serverURL.trimmingCharacters(in: CharacterSet(charactersIn: "/"))) else {
            statusText = L10n.tr("invalid_url")
            return
        }
        isDownloading = true
        downloadProgress = 0.0
        statusText = L10n.tr("status_checking_models")
        defer {
            isDownloading = false
            refreshReadyState()
        }

        do {
            let api = ApiClient(baseURL: base, apiToken: apiToken)
            let remoteModels = try await api.listMobileModels()
            let available = Dictionary(uniqueKeysWithValues: remoteModels.map { ($0.name, $0) })

            for (idx, name) in Self.requiredModels.enumerated() {
                var isDir: ObjCBool = false
                if FileManager.default.fileExists(atPath: modelURL(name: name).path, isDirectory: &isDir), isDir.boolValue {
                    downloadProgress = Double(idx + 1) / Double(Self.requiredModels.count)
                    continue
                }
                guard let entry = available[name] else {
                    throw NSError(
                        domain: "VisageWeave",
                        code: 20,
                        userInfo: [NSLocalizedDescriptionKey: "Server missing compiled CoreML model: \(name)"]
                    )
                }
                let mb = Double(entry.size_bytes) / (1024.0 * 1024.0)
                statusText = L10n.fmt("status_downloading_fmt", name, mb)
                let dlURL = base.appendingPathComponent(entry.url.trimmingCharacters(in: CharacterSet(charactersIn: "/")))
                var req = URLRequest(url: dlURL)
                req.setValue("Bearer \(apiToken)", forHTTPHeaderField: "Authorization")
                req.timeoutInterval = 300

                let (tmpURL, resp) = try await URLSession.shared.download(for: req)
                defer { try? FileManager.default.removeItem(at: tmpURL) }
                guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                    throw NSError(
                        domain: "VisageWeave",
                        code: 21,
                        userInfo: [NSLocalizedDescriptionKey: "HTTP \((resp as? HTTPURLResponse)?.statusCode ?? 0) (\(name))"]
                    )
                }
                statusText = L10n.fmt("status_unpacking_fmt", name)
                let destDir = modelURL(name: name)
                try await Task.detached(priority: .userInitiated) {
                    try Self.unpackVwpkg(pkgFile: tmpURL, destDir: destDir)
                }.value
                downloadProgress = Double(idx + 1) / Double(Self.requiredModels.count)
            }
            statusText = L10n.tr("local_models_ready")
        } catch {
            statusText = L10n.fmt("status_dl_failed_fmt", error.localizedDescription)
        }
    }

    func clearModels() {
        for name in Self.requiredModels {
            try? FileManager.default.removeItem(at: modelURL(name: name))
        }
        refreshReadyState()
        statusText = L10n.tr("status_cleared")
    }

    private nonisolated static func unpackVwpkg(pkgFile: URL, destDir: URL) throws {
        let fm = FileManager.default
        let staging = destDir.deletingLastPathComponent()
            .appendingPathComponent("\(destDir.lastPathComponent).tmp_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: staging) }

        let fh = try FileHandle(forReadingFrom: pkgFile)
        defer { try? fh.close() }

        func readExact(_ count: Int) throws -> Data {
            var buf = Data()
            buf.reserveCapacity(count)
            while buf.count < count {
                let chunk = try fh.read(upToCount: count - buf.count) ?? Data()
                if chunk.isEmpty {
                    throw NSError(domain: "VisageWeave", code: 22, userInfo: [NSLocalizedDescriptionKey: "Truncated vwpkg"])
                }
                buf.append(chunk)
            }
            return buf
        }

        let magic = try readExact(4)
        guard magic == Data("VWPK".utf8) else {
            throw NSError(domain: "VisageWeave", code: 23, userInfo: [NSLocalizedDescriptionKey: "Invalid vwpkg magic"])
        }
        let countData = try readExact(4)
        let fileCount = countData.withUnsafeBytes { $0.load(as: UInt32.self).littleEndian }

        for _ in 0..<fileCount {
            let pathLen = try readExact(4).withUnsafeBytes { $0.load(as: UInt32.self).littleEndian }
            let relPath = String(data: try readExact(Int(pathLen)), encoding: .utf8) ?? ""
            let dataLen = try readExact(8).withUnsafeBytes { $0.load(as: UInt64.self).littleEndian }

            let cleanRel = relPath.split(separator: "/").filter { $0 != ".." && !$0.isEmpty }.joined(separator: "/")
            let outURL = staging.appendingPathComponent(cleanRel)
            try fm.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            fm.createFile(atPath: outURL.path, contents: nil)
            let outFH = try FileHandle(forWritingTo: outURL)
            defer { try? outFH.close() }

            var remaining = dataLen
            while remaining > 0 {
                let step = Int(min(remaining, 1_048_576))
                let chunk = try readExact(step)
                try outFH.write(contentsOf: chunk)
                remaining -= UInt64(step)
            }
        }

        if fm.fileExists(atPath: destDir.path) {
            try fm.removeItem(at: destDir)
        }
        try fm.moveItem(at: staging, to: destDir)
    }
}
