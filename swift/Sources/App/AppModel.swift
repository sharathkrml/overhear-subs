import AVFoundation
import AppKit
import Combine
import Foundation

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
    @Published var downloadError: String?
    @Published var statusLine: String = "Ready. Open a video."
    @Published var showModelSheet = false
    @Published var showSidebar = true

    private var timeObserver: Any?
    private var transcriber: TranscriptionPipeline?
    private let cursor = TranscriptionCursor()
    private var lastObservedTime: Double = 0

    init() {
        refreshModelStatus()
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
        videoURL = url
        segments = []
        currentSubtitleText = nil
        currentSegmentID = nil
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
                downloadError = nil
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
                statusLine = "Downloaded \(model.fileName)."
                refreshModelStatus()
                if videoURL != nil, selectedModel == model {
                    loadCachedOrTranscribe()
                }
            } catch {
                if selectedModel == model { modelStatus = .failed(error.localizedDescription) }
                downloadError = error.localizedDescription
                downloadingModel = nil
                statusLine = "Download failed: \(error.localizedDescription)"
            }
        }
    }

    func exportSRT() {
        guard !segments.isEmpty else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.plainText]
        panel.nameFieldStringValue = (videoURL?.deletingPathExtension().lastPathComponent ?? "subtitles") + ".srt"
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try SRTExporter.export(segments: segments, to: url)
                statusLine = "Exported SRT to \(url.lastPathComponent)."
            } catch {
                statusLine = "Export failed: \(error.localizedDescription)"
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

    private func loadCachedOrTranscribe() {
        guard let videoURL else { return }
        let model = selectedModel
        let mode = self.mode
        transcriber?.cancel()
        isTranscribing = false
        progress = 0
        transcribedRanges = []

        if let cached = SubtitleStore.shared.load(videoURL: videoURL, model: model, mode: mode), !cached.isEmpty {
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
                self.statusLine = "Transcription complete. \(self.segments.count) subtitle lines."
            },
            onError: { [weak self] err in
                self?.isTranscribing = false
                self?.statusLine = "Transcription failed: \(err.localizedDescription)"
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
        if let seg = segments.first(where: { seconds >= $0.start && seconds <= $0.end }) {
            currentSubtitleText = seg.text
            currentSegmentID = seg.id
        } else {
            currentSubtitleText = nil
            currentSegmentID = nil
        }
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
