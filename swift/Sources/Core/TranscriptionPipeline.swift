import Foundation

struct TranscriptionProgress {
    let completedChunks: Int
    let totalChunks: Int
    let segments: [SubtitleSegment]
    let completedRanges: [TimeRange]
}

final class TranscriptionCursor: @unchecked Sendable {
    private let lock = NSLock()
    private var _time: Double = 0

    func set(_ t: Double) {
        lock.lock(); _time = max(0, t); lock.unlock()
    }

    func get() -> Double {
        lock.lock(); let t = _time; lock.unlock(); return t
    }
}

final class TranscriptionPipeline {
    private var task: Task<Void, Never>?

    func cancel() {
        task?.cancel()
        task = nil
    }

    func start(
        videoURL: URL,
        modelPath: URL,
        mode: TranscriptionMode,
        sourceLanguage: String?,
        engine: SpeechEngine,
        cursor: TranscriptionCursor,
        onProgress: @escaping @MainActor (TranscriptionProgress) -> Void,
        onDone: @escaping @MainActor () -> Void,
        onError: @escaping @MainActor (Error) -> Void
    ) {
        cancel()
        task = Task.detached(priority: .userInitiated) {
            do {
                try await engine.prepare(modelPath: modelPath)
                let chunks = try AudioChunker.chunks(from: videoURL)
                let total = max(chunks.count, 1)
                var all: [SubtitleSegment] = []
                var doneRanges: [TimeRange] = []
                var pending = Set(chunks.indices)
                var completed = 0

                while !pending.isEmpty {
                    try Task.checkCancellation()
                    let target = cursor.get()
                    let idx = Self.pickNext(pending: pending, chunks: chunks, target: target)
                    pending.remove(idx)
                    let chunk = chunks[idx]

                    let req = TranscriptionRequest(
                        audioSamples: chunk.samples,
                        sampleRate: 16000,
                        startTime: chunk.startTime,
                        mode: mode,
                        sourceLanguage: sourceLanguage,
                        modelPath: modelPath
                    )
                    let newSegments = try await engine.transcribe(request: req)
                    // De-dupe overlap: drop segments that start near an existing segment with same text.
                    let filtered = newSegments.filter { seg in
                        !all.contains(where: { abs($0.start - seg.start) < 0.5 && $0.text == seg.text })
                    }
                    all.append(contentsOf: filtered)
                    all.sort { $0.start < $1.start }
                    doneRanges.append(TimeRange(start: chunk.startTime, end: chunk.startTime + chunk.duration))
                    completed += 1
                    let snapshot = all
                    let rangesSnapshot = doneRanges
                    let doneCount = completed
                    await onProgress(TranscriptionProgress(completedChunks: doneCount, totalChunks: total, segments: snapshot, completedRanges: rangesSnapshot))
                }

                await onDone()
            } catch is CancellationError {
                return
            } catch {
                await onError(error)
            }
        }
    }

    static func pickNext(pending: Set<Int>, chunks: [AudioChunk], target: Double) -> Int {
        // 1) Chunk containing target (user seeked here).
        if let containing = pending.filter({ chunks[$0].startTime <= target && chunks[$0].startTime + chunks[$0].duration >= target })
            .min(by: { abs(chunks[$0].startTime - target) < abs(chunks[$1].startTime - target) }) {
            return containing
        }
        // 2) Earliest chunk starting after target.
        if let forward = pending.filter({ chunks[$0].startTime >= target }).min(by: { chunks[$0].startTime < chunks[$1].startTime }) {
            return forward
        }
        // 3) Backfill from start.
        return pending.min(by: { chunks[$0].startTime < chunks[$1].startTime })!
    }
}
