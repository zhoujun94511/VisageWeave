import Foundation

struct SourceAssetResponse: Decodable {
    let asset_id: String
    let face_count: Int
    let selected_face_index: Int?
    let input_count: Int?
    let fused_count: Int?
    let skipped_count: Int?
}

struct SourceEmbeddingResponse: Decodable {
    let asset_id: String
    let selected_face_index: Int
    let embedding: [Float]
}

struct MobileModelEntry: Decodable {
    let name: String
    let size_bytes: Int
    let url: String
}

struct MobileModelListResponse: Decodable {
    let format: String
    let models: [MobileModelEntry]
}

struct CreateSessionResponse: Decodable {
    let session_id: String
    let session_token: String
    let state: String
    let active_backend: String
}

struct AnswerResponse: Decodable {
    let sdp: String
    let type: String
}

struct TargetAssetResponse: Decodable {
    let target_asset_id: String
    let media_type: String
}

struct JobStatusResponse: Decodable {
    let job_id: String
    let state: String
    let media_type: String
    let progress: Double
    let output_ready: Bool
    let error_message: String?
}

final class ApiClient {
    private static let sharedSession: URLSession = {
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 30
        cfg.timeoutIntervalForResource = 120
        return URLSession(configuration: cfg)
    }()

    let baseURL: URL
    let apiToken: String
    private var session: URLSession { Self.sharedSession }

    init(baseURL: URL, apiToken: String) {
        self.baseURL = baseURL
        self.apiToken = apiToken
    }

    func uploadSource(jpegData: Data) async throws -> SourceAssetResponse {
        let boundary = "Boundary-\(UUID().uuidString)"
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/source-assets"))
        req.httpMethod = "POST"
        req.setValue("Bearer \(apiToken)", forHTTPHeaderField: "Authorization")
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var body = Data()
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"file\"; filename=\"source.jpg\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: image/jpeg\r\n\r\n".data(using: .utf8)!)
        body.append(jpegData)
        body.append("\r\n--\(boundary)--\r\n".data(using: .utf8)!)
        req.httpBody = body

        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw NSError(domain: "VisageWeave", code: 1, userInfo: [NSLocalizedDescriptionKey: String(data: data, encoding: .utf8) ?? "Upload failed"])
        }
        return try JSONDecoder().decode(SourceAssetResponse.self, from: data)
    }

    func uploadSources(jpegList: [Data]) async throws -> SourceAssetResponse {
        guard !jpegList.isEmpty else {
            throw NSError(domain: "VisageWeave", code: 1, userInfo: [NSLocalizedDescriptionKey: "No source images selected"])
        }
        if jpegList.count == 1 {
            return try await uploadSource(jpegData: jpegList[0])
        }
        let boundary = "Boundary-\(UUID().uuidString)"
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/source-assets/blend"))
        req.httpMethod = "POST"
        req.setValue("Bearer \(apiToken)", forHTTPHeaderField: "Authorization")
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var body = Data()
        for (idx, jpegData) in jpegList.prefix(6).enumerated() {
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"files\"; filename=\"source_\(idx).jpg\"\r\n".data(using: .utf8)!)
            body.append("Content-Type: image/jpeg\r\n\r\n".data(using: .utf8)!)
            body.append(jpegData)
            body.append("\r\n".data(using: .utf8)!)
        }
        body.append("--\(boundary)--\r\n".data(using: .utf8)!)
        req.httpBody = body

        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw NSError(domain: "VisageWeave", code: 1, userInfo: [NSLocalizedDescriptionKey: String(data: data, encoding: .utf8) ?? "Blend upload failed"])
        }
        return try JSONDecoder().decode(SourceAssetResponse.self, from: data)
    }

    func createSession(assetId: String, quality: String? = nil) async throws -> CreateSessionResponse {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/sessions"))
        req.httpMethod = "POST"
        req.setValue("Bearer \(apiToken)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let defaults = UserDefaults.standard
        let resolvedQuality = quality ?? defaults.string(forKey: "vw_quality") ?? "480p30"
        let mouthMask = defaults.bool(forKey: "vw_mouth_mask")
        let manyFaces = defaults.bool(forKey: "vw_many_faces")
        let payload: [String: Any] = [
            "client_protocol_version": "1.0.0",
            "asset_id": assetId,
            "selected_face_index": 0,
            "quality": resolvedQuality,
            "consent_acknowledged": true,
            "enhance_strength": 0.35,
            "swap_opacity": 1.0,
            "detect_interval": 1,
            "color_match": true,
            "color_match_mode": "lab",
            "mask_blur": 0.30,
            "face_scale": 1.00,
            "mouth_mask": mouthMask,
            "target_face_policy": manyFaces ? "all" : "largest",
            "use_occluder": true
        ]
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)
        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw NSError(domain: "VisageWeave", code: 2, userInfo: [NSLocalizedDescriptionKey: String(data: data, encoding: .utf8) ?? "Create session failed"])
        }
        return try JSONDecoder().decode(CreateSessionResponse.self, from: data)
    }

    func sendOffer(sessionId: String, sessionToken: String, sdp: String) async throws -> AnswerResponse {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/sessions/\(sessionId)/offer"))
        req.httpMethod = "POST"
        req.setValue("Bearer \(sessionToken)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: ["sdp": sdp, "type": "offer"])
        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw NSError(domain: "VisageWeave", code: 3, userInfo: [NSLocalizedDescriptionKey: String(data: data, encoding: .utf8) ?? "Offer failed"])
        }
        return try JSONDecoder().decode(AnswerResponse.self, from: data)
    }

    func sendIce(sessionId: String, sessionToken: String, candidate: String, sdpMid: String?, sdpMLineIndex: Int32) async {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/sessions/\(sessionId)/ice"))
        req.httpMethod = "POST"
        req.setValue("Bearer \(sessionToken)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        var payload: [String: Any] = [
            "candidate": candidate,
            "sdpMLineIndex": Int(sdpMLineIndex)
        ]
        if let sdpMid { payload["sdpMid"] = sdpMid }
        req.httpBody = try? JSONSerialization.data(withJSONObject: payload)
        _ = try? await session.data(for: req)
    }

    func patchSourceAsset(sessionId: String, sessionToken: String, assetId: String) async throws {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/sessions/\(sessionId)/config"))
        req.httpMethod = "PATCH"
        req.setValue("Bearer \(sessionToken)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: ["asset_id": assetId, "selected_face_index": 0])
        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let msg = String(data: data, encoding: .utf8) ?? "Hot-swap failed"
            throw NSError(domain: "VisageWeave", code: 8, userInfo: [NSLocalizedDescriptionKey: msg])
        }
    }

    func patchPaused(sessionId: String, sessionToken: String, paused: Bool) async {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/sessions/\(sessionId)/config"))
        req.httpMethod = "PATCH"
        req.setValue("Bearer \(sessionToken)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: ["paused": paused])
        _ = try? await session.data(for: req)
    }

    func patchSessionTuning(sessionId: String, sessionToken: String) async {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/sessions/\(sessionId)/config"))
        req.httpMethod = "PATCH"
        req.setValue("Bearer \(sessionToken)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let defaults = UserDefaults.standard
        let quality = defaults.string(forKey: "vw_quality") ?? "480p30"
        let mouthMask = defaults.bool(forKey: "vw_mouth_mask")
        let manyFaces = defaults.bool(forKey: "vw_many_faces")
        let payload: [String: Any] = [
            "quality": quality,
            "enhance_strength": 0.35,
            "swap_opacity": 1.0,
            "detect_interval": 1,
            "color_match": true,
            "color_match_mode": "lab",
            "mask_blur": 0.30,
            "face_scale": 1.00,
            "mouth_mask": mouthMask,
            "target_face_policy": manyFaces ? "all" : "largest",
            "use_occluder": true,
        ]
        req.httpBody = try? JSONSerialization.data(withJSONObject: payload)
        _ = try? await session.data(for: req)
    }

    func deleteSession(sessionId: String, sessionToken: String) async {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/sessions/\(sessionId)"))
        req.httpMethod = "DELETE"
        req.setValue("Bearer \(sessionToken)", forHTTPHeaderField: "Authorization")
        _ = try? await session.data(for: req)
    }

    func cancelJob(jobId: String) async {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/jobs/\(jobId)"))
        req.httpMethod = "DELETE"
        req.setValue("Bearer \(apiToken)", forHTTPHeaderField: "Authorization")
        _ = try? await session.data(for: req)
    }

    func uploadTarget(fileURL: URL, filename: String, mimeType: String) async throws -> TargetAssetResponse {
        let boundary = "Boundary-\(UUID().uuidString)"
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/target-assets"))
        req.httpMethod = "POST"
        req.setValue("Bearer \(apiToken)", forHTTPHeaderField: "Authorization")
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        // Stream multipart payload to a temporary file off the main thread so large videos never spike RAM
        let tmpBodyURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("vw_mp_\(UUID().uuidString).tmp")
        defer { try? FileManager.default.removeItem(at: tmpBodyURL) }

        try await Task.detached(priority: .userInitiated) {
            FileManager.default.createFile(atPath: tmpBodyURL.path, contents: nil)
            let outHandle = try FileHandle(forWritingTo: tmpBodyURL)
            defer { try? outHandle.close() }
            let header = "--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"\(filename)\"\r\nContent-Type: \(mimeType)\r\n\r\n"
            outHandle.write(header.data(using: .utf8)!)
            let inHandle = try FileHandle(forReadingFrom: fileURL)
            defer { try? inHandle.close() }
            while true {
                let chunk = inHandle.readData(ofLength: 1024 * 1024)
                if chunk.isEmpty { break }
                outHandle.write(chunk)
            }
            outHandle.write("\r\n--\(boundary)--\r\n".data(using: .utf8)!)
        }.value

        let (respData, resp) = try await session.upload(for: req, fromFile: tmpBodyURL)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let msg = String(data: respData, encoding: .utf8) ?? "Target upload failed"
            throw NSError(domain: "VisageWeave", code: 4, userInfo: [NSLocalizedDescriptionKey: msg])
        }
        return try JSONDecoder().decode(TargetAssetResponse.self, from: respData)
    }

    func uploadTarget(data: Data, filename: String, mimeType: String) async throws -> TargetAssetResponse {
        let boundary = "Boundary-\(UUID().uuidString)"
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/target-assets"))
        req.httpMethod = "POST"
        req.setValue("Bearer \(apiToken)", forHTTPHeaderField: "Authorization")
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var body = Data()
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"file\"; filename=\"\(filename)\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: \(mimeType)\r\n\r\n".data(using: .utf8)!)
        body.append(data)
        body.append("\r\n--\(boundary)--\r\n".data(using: .utf8)!)
        req.httpBody = body

        let (respData, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let msg = String(data: respData, encoding: .utf8) ?? "Target upload failed"
            throw NSError(domain: "VisageWeave", code: 4, userInfo: [NSLocalizedDescriptionKey: msg])
        }
        return try JSONDecoder().decode(TargetAssetResponse.self, from: respData)
    }

    func createJob(sourceAssetId: String, targetAssetId: String) async throws -> JobStatusResponse {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/jobs"))
        req.httpMethod = "POST"
        req.setValue("Bearer \(apiToken)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let defaults = UserDefaults.standard
        let mouthMask = defaults.bool(forKey: "vw_mouth_mask")
        let manyFaces = defaults.bool(forKey: "vw_many_faces")
        let payload: [String: Any] = [
            "client_protocol_version": "1.0.0",
            "source_asset_id": sourceAssetId,
            "target_asset_id": targetAssetId,
            "selected_face_index": 0,
            "consent_acknowledged": true,
            "enhance_strength": 0.35,
            "swap_opacity": 1.0,
            "detect_interval": 1,
            "color_match": true,
            "color_match_mode": "lab",
            "mask_blur": 0.30,
            "face_scale": 1.00,
            "mouth_mask": mouthMask,
            "target_face_policy": manyFaces ? "all" : "largest",
            "use_occluder": true
        ]
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)
        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let msg = String(data: data, encoding: .utf8) ?? "Create job failed"
            throw NSError(domain: "VisageWeave", code: 5, userInfo: [NSLocalizedDescriptionKey: msg])
        }
        return try JSONDecoder().decode(JobStatusResponse.self, from: data)
    }

    func getJob(jobId: String) async throws -> JobStatusResponse {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/jobs/\(jobId)"))
        req.httpMethod = "GET"
        req.setValue("Bearer \(apiToken)", forHTTPHeaderField: "Authorization")
        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let msg = String(data: data, encoding: .utf8) ?? "Get job failed"
            throw NSError(domain: "VisageWeave", code: 6, userInfo: [NSLocalizedDescriptionKey: msg])
        }
        return try JSONDecoder().decode(JobStatusResponse.self, from: data)
    }

    func downloadJobOutput(jobId: String, to destinationURL: URL) async throws {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/jobs/\(jobId)/output"))
        req.httpMethod = "GET"
        req.setValue("Bearer \(apiToken)", forHTTPHeaderField: "Authorization")
        let (tmpURL, resp) = try await session.download(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            try? FileManager.default.removeItem(at: tmpURL)
            throw NSError(domain: "VisageWeave", code: 7, userInfo: [NSLocalizedDescriptionKey: "Download output failed"])
        }
        try? FileManager.default.removeItem(at: destinationURL)
        try FileManager.default.moveItem(at: tmpURL, to: destinationURL)
    }

    func downloadJobOutput(jobId: String) async throws -> Data {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/jobs/\(jobId)/output"))
        req.httpMethod = "GET"
        req.setValue("Bearer \(apiToken)", forHTTPHeaderField: "Authorization")
        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let msg = String(data: data, encoding: .utf8) ?? "Download output failed"
            throw NSError(domain: "VisageWeave", code: 7, userInfo: [NSLocalizedDescriptionKey: msg])
        }
        return data
    }

    func fetchSourceEmbedding(assetId: String, faceIndex: Int = 0) async throws -> [Float] {
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/source-assets/\(assetId)/embedding"), resolvingAgainstBaseURL: false)
        comps?.queryItems = [URLQueryItem(name: "face_index", value: "\(faceIndex)")]
        guard let url = comps?.url else {
            throw NSError(domain: "VisageWeave", code: 9, userInfo: [NSLocalizedDescriptionKey: "Invalid embedding URL"])
        }
        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        req.setValue("Bearer \(apiToken)", forHTTPHeaderField: "Authorization")
        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let msg = String(data: data, encoding: .utf8) ?? "Fetch embedding failed"
            throw NSError(domain: "VisageWeave", code: 9, userInfo: [NSLocalizedDescriptionKey: msg])
        }
        return try JSONDecoder().decode(SourceEmbeddingResponse.self, from: data).embedding
    }

    func listMobileModels() async throws -> [MobileModelEntry] {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/mobile-models"))
        req.httpMethod = "GET"
        req.setValue("Bearer \(apiToken)", forHTTPHeaderField: "Authorization")
        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let msg = String(data: data, encoding: .utf8) ?? "List mobile models failed"
            throw NSError(domain: "VisageWeave", code: 10, userInfo: [NSLocalizedDescriptionKey: msg])
        }
        return try JSONDecoder().decode(MobileModelListResponse.self, from: data).models
    }
}
