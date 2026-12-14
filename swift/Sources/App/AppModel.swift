import AVFoundation
import AppKit
import Combine
import Foundation

enum CaptionDock {
    case right
    case bottom
    case hidden
}

@MainActor
final class AppModel: ObservableObject {
    @Published var player: AVPlayer?
    @Published var videoURL: URL?
    @Published var segments: [SubtitleSegment] = []
    @Published var currentSubtitleText: String?
    @Published var currentSegmentID: UUID?
    @Published var subtitlesEnabled = true
    @Published var selectedModel: WhisperModelOption = .small
    @Published var mode: TranscriptionMode = .translateToEnglish
    @Published var modelStatus: ModelStatus = .notDownloaded
    @Published var isTranscribing = false
    @Published var progress: Double = 0
    @Published var transcribedRanges: [TimeRange] = []
    @Published var videoDurationSeconds: Double = 0
    @Published var downloadProgress: Double = 0
    @Published var downloadingModel: WhisperModelOption?
    @Published var error: AppError?
    @Published var statusLine: String = "Ready. Open a video."
    @Published var showModelSheet = false
    @Published var captionDock: CaptionDock = .right
    /// True while the caption list should track playback. Turns off when the
    /// user scrolls away, back on after a seek or an explicit jump.
    @Published var isFollowing = true
    /// Scroll anchor for the caption list. The view writes it on user scroll;
    /// the model writes it to follow playback or jump back to the live line.
    @Published var captionScrollID: UUID?

    private var timeObserver: Any?
    private var keyMonitor: Any?
    private var transcriber: TranscriptionPipeline?
    private let cursor = TranscriptionCursor()
    private var lastObservedTime: Double = 0

    init() {
        refreshModelStatus()
        // Keys work regardless of which control inside the window has focus.
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            MainActor.assumeIsolated {
                guard let self, self.handleKey(event) else { return event }
                return nil
            }
        }
    }

    func openVideo() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.movie, .mpeg4Movie, .quickTimeMovie, .avi]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.message = "Choose a video file"
        if panel.runModal() == .OK, let url = panel.url {
            loadVideo(url: url)
        }
    }

    func loadVideo(url: URL) {
        stopObservation()
        error = nil
        videoURL = url
        segments = []
        currentSubtitleText = nil
        currentSegmentID = nil
        isFollowing = true
        captionScrollID = nil
        progress = 0
        lastObservedTime = 0
        cursor.set(0)
        transcribedRanges = []
        videoDurationSeconds = 0
        let item = AVPlayerItem(url: url)
        let player = AVPlayer(playerItem: item)
        self.player = player
        observeTime(player: player)
        Task { [weak self] in
            let asset = AVURLAsset(url: url)
            if let duration = try? await asset.load(.duration) {
                let secs = CMTimeGetSeconds(duration)
                if secs.isFinite && secs > 0 {
                    await MainActor.run {
                        guard let self else { return }
                        self.videoDurationSeconds = secs
                        // If cache/completed loaded before duration was known, extend range to full duration.
                        if !self.isTranscribing, self.progress >= 1, !self.segments.isEmpty {
                            self.transcribedRanges = [TimeRange(start: 0, end: secs)]
                        }
                    }
                }
            }
        }
        statusLine = "Opened \(url.lastPathComponent)."
        refreshModelStatus()
        loadCachedOrTranscribe()
    }

    func modelOrModeChanged() {
        error = nil
        refreshModelStatus()
        guard videoURL != nil else { return }
        loadCachedOrTranscribe()
    }

    func downloadModel(_ model: WhisperModelOption? = nil) {
        let model = model ?? selectedModel
        guard downloadingModel == nil else { return }
        Task {
            do {
                downloadingModel = model
                error = nil
                if selectedModel == model { modelStatus = .downloading(0) }
                downloadProgress = 0
                statusLine = "Downloading \(model.fileName)..."
                try await ModelStore.shared.download(model: model) { [weak self] p in
                    Task { @MainActor in
                        guard let self, self.downloadingModel == model else { return }
                        self.downloadProgress = p
                        if self.selectedModel == model {
                            self.modelStatus = .downloading(p)
                        }
                        self.statusLine = "Downloading \(model.fileName)... \(Int(p * 100))%"
                    }
                }
                if selectedModel == model {
                    downloadProgress = 1
                    modelStatus = .ready
                }
                downloadingModel = nil
                error = nil
                statusLine = "Downloaded \(model.fileName)."
                refreshModelStatus()
                if videoURL != nil, selectedModel == model {
                    loadCachedOrTranscribe()
                }
            } catch {
                if selectedModel == model { modelStatus = .failed(error.localizedDescription) }
                self.error = AppError.make(from: error, during: .download(model))
                downloadingModel = nil
                statusLine = "Download failed."
            }
        }
    }

    func deleteModel(_ model: WhisperModelOption) {
        guard downloadingModel != model else { return }
        let stopsTranscription = isTranscribing && selectedModel == model
        if selectedModel == model {
            transcriber?.cancel()
            transcriber = nil
            isTranscribing = false
            if stopsTranscription {
                progress = 0
                transcribedRanges = []
                segments = []
            }
        }
        do {
            try ModelStore.shared.delete(model: model)
            error = nil
            if selectedModel == model {
                refreshModelStatus()
                if stopsTranscription {
                    statusLine = "Deleted \(model.label). Transcription stopped."
                } else if videoURL != nil, !segments.isEmpty {
                    statusLine = "Deleted \(model.label). Existing subtitles stay available."
                } else {
                    statusLine = "Deleted \(model.label). Download it again to transcribe."
                }
            } else {
                statusLine = "Deleted \(model.label)."
            }
        } catch {
            self.error = AppError(
                title: "Couldn't delete \(model.label)",
                message: error.localizedDescription,
                systemImage: "trash",
                recovery: nil
            )
        }
    }

    /// Rebuilds subtitles even when a cached transcript exists.
    func retranscribe() {
        guard videoURL != nil, !isTranscribing else { return }
        guard ModelStore.shared.isInstalled(model: selectedModel) else {
            error = AppError(
                title: "Model not downloaded",
                message: "Download \(selectedModel.label) before transcribing.",
                systemImage: "arrow.down.circle",
                recovery: .openModels
            )
            return
        }
        error = nil
        loadCachedOrTranscribe(useCache: false)
    }

    func cancelTranscription() {
        guard isTranscribing else { return }
        transcriber?.cancel()
        transcriber = nil
        isTranscribing = false
        statusLine = "Transcription cancelled."
    }

    func recover(from recovery: AppError.Recovery) {
        switch recovery {
        case .retryTranscription:
            retranscribe()
        case .retryDownload(let model):
            downloadModel(model)
        case .openModels:
            error = nil
            showModelSheet = true
        }
    }

    func dismissError() {
        error = nil
    }

    func exportSRT() {
        guard !segments.isEmpty else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.plainText]
        panel.nameFieldStringValue = (videoURL?.deletingPathExtension().lastPathComponent ?? "subtitles") + ".srt"
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try SRTExporter.export(segments: segments, to: url)
                error = nil
                statusLine = "Exported SRT to \(url.lastPathComponent)."
            } catch {
                self.error = AppError.make(from: error, during: .export)
                statusLine = "Export failed."
            }
        }
    }

    func seek(to segment: SubtitleSegment) {
        guard let player else { return }
        let t = max(0, segment.start)
        cursor.set(t)
        let time = CMTime(seconds: t, preferredTimescale: CMTimeScale(NSEC_PER_SEC))
        player.seek(to: time, toleranceBefore: .zero, toleranceAfter: .zero)
        currentSubtitleText = segment.text
        currentSegmentID = segment.id
        pinToCurrent()
    }

    /// Re-pins the caption list to the line playing right now, without seeking.
    func followCurrentSegment() {
        pinToCurrent()
    }

    func cycleCaptionDock() {
        switch captionDock {
        case .right: captionDock = .bottom
        case .bottom: captionDock = .hidden
        case .hidden: captionDock = .right
        }
    }

    private func pinToCurrent() {
        isFollowing = true
        if let id = currentSegmentID {
            captionScrollID = id
        }
    }

    /// ←/→ jumps to the nearest subtitle start within 10s, otherwise skips 10s.
    func seek(by direction: Int) {
        guard let player, videoURL != nil else { return }
        let current = max(0, player.currentTime().seconds)
        let target = Self.seekTarget(
            from: current,
            direction: direction,
            segments: segments,
            duration: videoDurationSeconds
        )
        cursor.set(target)
        lastObservedTime = target
        let time = CMTime(seconds: target, preferredTimescale: CMTimeScale(NSEC_PER_SEC))
        player.seek(to: time, toleranceBefore: .zero, toleranceAfter: .zero)
        isFollowing = true
        updateCurrentSubtitle(for: target)
        if let id = currentSegmentID {
            captionScrollID = id
        }
    }

    nonisolated static func seekTarget(
        from current: Double,
        direction: Int,
        segments: [SubtitleSegment],
        duration: Double,
        window: Double = 10
    ) -> Double {
        let starts = segments.map(\.start)
        let target: Double
        if direction >= 0 {
            if let next = starts.filter({ $0 > current + 0.05 }).min(), next - current <= window {
                target = next
            } else {
                target = current + window
            }
        } else if let cue = segments.first(where: { current > $0.start && current <= $0.end }),
                  current - cue.start > 0.5 {
            target = cue.start // restart the cue we are inside first
        } else if let prev = starts.filter({ $0 < current - 0.05 }).max(), current - prev <= window {
            target = prev
        } else {
            target = current - window
        }
        let lower = max(0, target)
        return duration > 0 ? min(lower, duration) : lower
    }

    private func handleKey(_ event: NSEvent) -> Bool {
        if event.modifierFlags.contains([.command, .shift]),
           event.charactersIgnoringModifiers?.lowercased() == "c" {
            cycleCaptionDock()
            return true
        }
        guard player != nil, videoURL != nil else { return false }
        guard event.modifierFlags.isDisjoint(with: [.command, .control, .option]) else { return false }
        // Ignore sheets (model picker) and open/save panels.
        guard let window = NSApp.keyWindow, window.sheetParent == nil, !(window is NSPanel) else { return false }
        guard !(window.firstResponder is NSTextView) else { return false }
        switch event.keyCode {
        case 123: seek(by: -1) // ←
        case 124: seek(by: 1) // →
        case 3: followCurrentSegment() // F
        default: return false
        }
        return true
    }

    func refreshModelStatus() {
        let has = ModelStore.shared.isInstalled(model: selectedModel)
        switch modelStatus {
        case .downloading:
            if downloadingModel == selectedModel { return }
            fallthrough
        default:
            modelStatus = has ? .ready : .notDownloaded
            if !isTranscribing {
                statusLine = has ? "\(selectedModel.label) ready." : "\(selectedModel.label) not downloaded."
            }
        }
    }

    private func loadCachedOrTranscribe(useCache: Bool = true) {
        guard let videoURL else { return }
        let model = selectedModel
        let mode = self.mode
        transcriber?.cancel()
        transcriber = nil
        isTranscribing = false
        progress = 0
        transcribedRanges = []
        isFollowing = true
        captionScrollID = nil

        if useCache, let cached = SubtitleStore.shared.load(videoURL: videoURL, model: model, mode: mode), !cached.isEmpty {
            segments = cached
            statusLine = "Loaded \(cached.count) cached subtitle lines (\(model.label), \(mode.label))."
            markFullyTranscribed()
            return
        }

        guard ModelStore.shared.isInstalled(model: model) else {
            segments = []
            statusLine = "Download \(model.label) to start transcription."
            return
        }

        guard mode.isSupported(by: model) else {
            segments = []
            error = AppError(
                title: "\(model.label) can't translate",
                message: "It transcribes in the source language only. Choose another model, or switch to Transcribe mode.",
                systemImage: "character.bubble",
                recovery: .openModels
            )
            return
        }

        let modelPath = ModelStore.shared.modelURL(for: model)
        let engine = WhisperCppEngine()
        let pipeline = TranscriptionPipeline()
        transcriber = pipeline
        isTranscribing = true
        segments = []
        statusLine = "Transcribing with \(model.label)..."
        cursor.set(player?.currentTime().seconds ?? 0)
        pipeline.start(
            videoURL: videoURL,
            modelPath: modelPath,
            mode: mode,
            sourceLanguage: nil, // Auto-detect
            engine: engine,
            cursor: cursor,
            onProgress: { [weak self] p in
                self?.segments = p.segments
                self?.progress = Double(p.completedChunks) / Double(p.totalChunks)
                self?.transcribedRanges = p.completedRanges
                self?.statusLine = "Transcribing... \(p.completedChunks)/\(p.totalChunks) chunks (\(p.segments.count) subtitle lines)"
            },
            onDone: { [weak self] in
                guard let self else { return }
                self.isTranscribing = false
                self.progress = 1
                if self.transcribedRanges.isEmpty, self.videoDurationSeconds > 0 {
                    self.transcribedRanges = [TimeRange(start: 0, end: self.videoDurationSeconds)]
                }
                SubtitleStore.shared.save(videoURL: videoURL, model: model, mode: mode, segments: self.segments)
                if self.segments.isEmpty {
                    self.statusLine = "Transcription complete. No speech detected."
                } else {
                    self.statusLine = "Transcription complete. \(self.segments.count) subtitle lines."
                }
            },
            onError: { [weak self] err in
                guard let self else { return }
                self.isTranscribing = false
                self.error = AppError.make(from: err, during: .transcription)
                self.statusLine = "Transcription stopped."
            }
        )
    }

    private func markFullyTranscribed() {
        let end = videoDurationSeconds > 0 ? videoDurationSeconds : Double.greatestFiniteMagnitude
        transcribedRanges = [TimeRange(start: 0, end: end)]
        progress = 1
    }

    private func observeTime(player: AVPlayer) {
        let interval = CMTime(seconds: 0.25, preferredTimescale: CMTimeScale(NSEC_PER_SEC))
        timeObserver = player.addPeriodicTimeObserver(forInterval: interval, queue: .main) { [weak self] time in
            guard let self else { return }
            Task { @MainActor in
                self.updateCurrentSubtitle(for: time.seconds)
            }
        }
    }

    private func updateCurrentSubtitle(for seconds: Double) {
        let jump = abs(seconds - lastObservedTime)
        if jump > 1.5 {
            cursor.set(seconds) // user seek/scrub -> prioritize transcription from here
        }
        lastObservedTime = seconds

        guard subtitlesEnabled else {
            currentSubtitleText = nil
            currentSegmentID = nil
            return
        }
        let seg = Self.segment(at: seconds, in: segments)
        currentSubtitleText = seg?.text
        guard seg?.id != currentSegmentID else { return }
        currentSegmentID = seg?.id
        if isFollowing, let id = seg?.id {
            captionScrollID = id
        }
    }

    /// The line being spoken. Holds the previous line through short pauses so
    /// the caption does not blink between cues.
    nonisolated static func segment(
        at seconds: Double,
        in segments: [SubtitleSegment],
        gapGrace: Double = 1.5
    ) -> SubtitleSegment? {
        segments.first { seconds >= $0.start && seconds <= $0.end }
            ?? segments.last { seconds > $0.end && seconds - $0.end <= gapGrace }
    }

    private func stopObservation() {
        if let player, let timeObserver {
            player.removeTimeObserver(timeObserver)
        }
        timeObserver = nil
        transcriber?.cancel()
        transcriber = nil
        isTranscribing = false
    }
}
