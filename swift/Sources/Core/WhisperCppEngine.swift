import Foundation

/// In-process whisper.cpp engine (linked against Homebrew libwhisper).
final class WhisperCppEngine: SpeechEngine, @unchecked Sendable {
    private static let loadBackends: Void = {
        ggml_backend_load_all()
    }()

    /// Silero VAD skips music and silence, where Whisper otherwise hallucinates
    /// captions like "Thank you for watching." Bundled with the app (885 KB).
    static let vadModelURL: URL? = Bundle.main.url(forResource: "ggml-silero-v6.2.0", withExtension: "bin")

    private var ctx: OpaquePointer?
    private let lock = NSLock()

    func prepare(modelPath: URL) async throws {
        try await Task.detached(priority: .userInitiated) { [self] in
            try self.loadModel(modelPath: modelPath)
        }.value
    }

    func transcribe(request: TranscriptionRequest) async throws -> [SubtitleSegment] {
        try await Task.detached(priority: .userInitiated) { [self] in
            try self.transcribeSync(request: request)
        }.value
    }

    private func loadModel(modelPath: URL) throws {
        guard FileManager.default.fileExists(atPath: modelPath.path) else {
            throw NSError(domain: "LiveTranslate", code: 20, userInfo: [NSLocalizedDescriptionKey: "Model file missing: \(modelPath.path)"])
        }
        _ = Self.loadBackends
        lock.lock()
        defer { lock.unlock() }
        if ctx != nil { return }
        var params = whisper_context_default_params()
        params.use_gpu = true
        let newCtx = modelPath.path.withCString { cPath in
            whisper_init_from_file_with_params(cPath, params)
        }
        guard let newCtx else {
            throw NSError(domain: "LiveTranslate", code: 21, userInfo: [NSLocalizedDescriptionKey: "Failed to load whisper model at \(modelPath.path)"])
        }
        ctx = newCtx
    }

    private func transcribeSync(request: TranscriptionRequest) throws -> [SubtitleSegment] {
        lock.lock()
        defer { lock.unlock() }
        guard let localCtx = ctx else {
            throw NSError(domain: "LiveTranslate", code: 22, userInfo: [NSLocalizedDescriptionKey: "Whisper model not loaded"])
        }

        var params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY)
        params.print_progress = false
        params.print_special = false
        params.print_realtime = false
        params.print_timestamps = false
        params.translate = request.mode == .translateToEnglish
        params.n_threads = Int32(max(2, min(8, ProcessInfo.processInfo.processorCount)))
        params.no_context = true
        params.single_segment = false
        params.suppress_nst = true

        let lang = request.sourceLanguage ?? "auto"
        let vadPath = Self.vadModelURL?.path ?? ""
        let rc = lang.withCString { cLang in
            params.language = cLang
            return vadPath.withCString { cVad in
                if !vadPath.isEmpty {
                    params.vad = true
                    params.vad_model_path = cVad
                }
                return request.audioSamples.withUnsafeBufferPointer { buf in
                    whisper_full(localCtx, params, buf.baseAddress, Int32(buf.count))
                }
            }
        }
        guard rc == 0 else {
            throw NSError(domain: "LiveTranslate", code: 23, userInfo: [NSLocalizedDescriptionKey: "whisper_full failed (\(rc))"])
        }

        let n = Int(whisper_full_n_segments(localCtx))
        let langId = whisper_full_lang_id(localCtx)
        let detectedLang: String?
        if langId >= 0, let c = whisper_lang_str(langId) {
            detectedLang = String(cString: c)
        } else {
            detectedLang = request.sourceLanguage
        }

        let offset = request.startTime
        var segments: [SubtitleSegment] = []
        segments.reserveCapacity(n)
        for i in 0..<n {
            guard let cText = whisper_full_get_segment_text(localCtx, Int32(i)) else { continue }
            let text = String(cString: cText).trimmingCharacters(in: .whitespacesAndNewlines)
            if text.isEmpty { continue }
            let t0 = Double(whisper_full_get_segment_t0(localCtx, Int32(i))) / 100.0
            let t1 = Double(whisper_full_get_segment_t1(localCtx, Int32(i))) / 100.0
            let start = t0 + offset
            let end = t1 + offset
            guard end > start else { continue }
            segments.append(SubtitleSegment(start: start, end: end, text: text, sourceLanguage: detectedLang))
        }
        return segments
    }

    deinit {
        if let ctx { whisper_free(ctx) }
    }
}
