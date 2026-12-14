import XCTest
@testable import LiveTranslate

final class LiveTranslateTests: XCTestCase {
    func testSRTExportFormat() throws {
        let segs = [
            SubtitleSegment(start: 0, end: 1.234, text: "Hello"),
            SubtitleSegment(start: 61.5, end: 63.0, text: "World")
        ]
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".srt")
        defer { try? FileManager.default.removeItem(at: url) }
        try SRTExporter.export(segments: segs, to: url)
        let text = try String(contentsOf: url)
        XCTAssertTrue(text.contains("1\n00:00:00,000 --> 00:00:01,234\nHello"))
        XCTAssertTrue(text.contains("2\n00:01:01,500 --> 00:01:03,000\nWorld"))
    }

    func testSubtitleStoreSaveLoadRoundTrip() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        // fake "video" file so metadata exists
        let video = dir.appendingPathComponent("video.mp4")
        try Data("fake".utf8).write(to: video)

        let db = dir.appendingPathComponent("library.sqlite")
        let store = SubtitleStore(dbURL: db)

        let segs = [SubtitleSegment(start: 1.0, end: 2.0, text: "Hi", sourceLanguage: "ja")]
        store.save(videoURL: video, model: .small, mode: .translateToEnglish, segments: segs)

        let loaded = store.load(videoURL: video, model: .small, mode: .translateToEnglish)
        XCTAssertEqual(loaded?.count, 1)
        XCTAssertEqual(loaded?.first?.text, "Hi")
        XCTAssertEqual(loaded?.first?.sourceLanguage, "ja")

        // different mode should miss
        let miss = store.load(videoURL: video, model: .small, mode: .transcribe)
        XCTAssertNil(miss)
    }

    func testSubtitleStoreCacheMissOnChangedFile() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let video = dir.appendingPathComponent("video.mp4")
        try Data("fake".utf8).write(to: video)
        let db = dir.appendingPathComponent("library.sqlite")
        let store = SubtitleStore(dbURL: db)

        let segs = [SubtitleSegment(start: 0, end: 1, text: "Old")]
        store.save(videoURL: video, model: .base, mode: .transcribe, segments: segs)
        XCTAssertNotNil(store.load(videoURL: video, model: .base, mode: .transcribe))

        // change file contents/size => cache key changes
        try Data("fake but longer".utf8).write(to: video)
        XCTAssertNil(store.load(videoURL: video, model: .base, mode: .transcribe))
    }

    func testModelStoreDeleteRemovesModelAndPartialDownload() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = ModelStore(baseDir: dir)
        try store.ensureDirs()
        let modelURL = store.modelURL(for: .base)
        try Data("model".utf8).write(to: modelURL)
        let partial = store.modelsDir.appendingPathComponent("ggml-base.bin.download")
        try Data("partial".utf8).write(to: partial)

        XCTAssertTrue(store.isInstalled(model: .base))
        try store.delete(model: .base)
        XCTAssertFalse(store.isInstalled(model: .base))
        XCTAssertFalse(FileManager.default.fileExists(atPath: partial.path))
    }

    func testAppErrorMapsActionableFailures() {
        let noAudio = AppError.make(
            from: NSError(domain: "LiveTranslate", code: 10),
            during: .transcription
        )
        XCTAssertEqual(noAudio.title, "This video has no audio")
        XCTAssertNil(noAudio.recovery)

        let damaged = AppError.make(
            from: NSError(domain: "LiveTranslate", code: 1),
            during: .download(.small)
        )
        XCTAssertEqual(damaged.recovery, .retryDownload(.small))

        let offline = AppError.make(from: URLError(.notConnectedToInternet), during: .transcription)
        XCTAssertEqual(offline.recovery, .retryTranscription)
    }

    func testSileroVADModelIsBundled() {
        XCTAssertNotNil(WhisperCppEngine.vadModelURL)
    }

    func testEveryModelOptionCanBeDownloadedAndVerified() {        for model in WhisperModelOption.allCases {
            XCTAssertTrue(model.fileName.hasPrefix("ggml-"), model.rawValue)
            XCTAssertEqual(model.downloadURL.lastPathComponent, model.fileName)
            XCTAssertEqual(model.sha256?.count, 64, model.rawValue)
            XCTAssertNotEqual(model.label, "", model.rawValue)
        }
        XCTAssertEqual(Set(WhisperModelOption.allCases.map(\.fileName)).count, WhisperModelOption.allCases.count)
        XCTAssertFalse(WhisperModelOption.largeV3Turbo.supportsTranslate)
        XCTAssertTrue(WhisperModelOption.small.supportsTranslate)
        XCTAssertTrue(WhisperModelOption.largeV3.supportsTranslate)

        // The combination the app must refuse: translate mode + a transcribe-only model.
        XCTAssertFalse(TranscriptionMode.translateToEnglish.isSupported(by: .largeV3Turbo))
        XCTAssertTrue(TranscriptionMode.transcribe.isSupported(by: .largeV3Turbo))
        for model in WhisperModelOption.allCases {
            XCTAssertTrue(TranscriptionMode.translateToEnglish.isSupported(by: model) == model.supportsTranslate)
        }
    }

    /// Exercises the vendored static whisper.cpp build end to end (backend init, Metal, tokenizer).
    /// Skipped when no model is installed, so it stays green on a clean machine.
    func testVendoredEngineTranscribesInstalledModel() async throws {
        let path = ModelStore.shared.modelURL(for: .small)
        try XCTSkipUnless(FileManager.default.fileExists(atPath: path.path), "Whisper Small not installed")

        let engine = WhisperCppEngine()
        try await engine.prepare(modelPath: path)
        let silence = [Float](repeating: 0, count: 16000)
        let segments = try await engine.transcribe(
            request: TranscriptionRequest(
                audioSamples: silence,
                sampleRate: 16000,
                startTime: 0,
                mode: .transcribe,
                sourceLanguage: "en",
                modelPath: path
            )
        )
        XCTAssertNotNil(segments)
    }

    func testPickNextPrefersSeekTarget() {
        let chunks = [
            AudioChunk(samples: [], startTime: 0, duration: 10),
            AudioChunk(samples: [], startTime: 9, duration: 10),
            AudioChunk(samples: [], startTime: 18, duration: 10),
            AudioChunk(samples: [], startTime: 27, duration: 10),
        ]
        let pending: Set<Int> = [0, 1, 2, 3]
        XCTAssertEqual(TranscriptionPipeline.pickNext(pending: pending, chunks: chunks, target: 20), 2)
        XCTAssertEqual(TranscriptionPipeline.pickNext(pending: pending, chunks: chunks, target: 100), 0) // backfill
        XCTAssertEqual(TranscriptionPipeline.pickNext(pending: [0, 1], chunks: chunks, target: 10), 1)
    }

    func testSeekTargetPrefersNearbySubtitleThenSkipsTenSeconds() {
        let segs = [
            SubtitleSegment(start: 20, end: 22, text: "a"),
            SubtitleSegment(start: 40, end: 42, text: "b"),
        ]
        func target(_ current: Double, _ direction: Int) -> Double {
            AppModel.seekTarget(from: current, direction: direction, segments: segs, duration: 100)
        }
        XCTAssertEqual(target(15, 1), 20) // next subtitle within 10s
        XCTAssertEqual(target(5, 1), 15) // no subtitle within 10s -> +10s
        XCTAssertEqual(target(25, -1), 20) // previous subtitle within 10s
        XCTAssertEqual(target(60, -1), 50) // no subtitle within 10s -> -10s
        XCTAssertEqual(target(21, -1), 20) // inside a cue -> restart it
        XCTAssertEqual(target(95, 1), 100) // clamp to duration
        XCTAssertEqual(target(5, -1), 0) // clamp to zero
    }

    func testSegmentAtHoldsThroughShortGapsOnly() {
        let segs = [
            SubtitleSegment(start: 10, end: 12, text: "a"),
            SubtitleSegment(start: 20, end: 22, text: "b"),
        ]
        XCTAssertEqual(AppModel.segment(at: 11, in: segs)?.text, "a") // inside
        XCTAssertEqual(AppModel.segment(at: 13, in: segs)?.text, "a") // short pause holds
        XCTAssertNil(AppModel.segment(at: 15, in: segs))              // long pause clears
        XCTAssertNil(AppModel.segment(at: 5, in: segs))               // before first cue
    }
}
