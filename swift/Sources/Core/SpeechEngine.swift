import Foundation

struct TranscriptionRequest {
    let audioSamples: [Float] // 16kHz mono PCM
    let sampleRate: Int
    let startTime: Double
    let mode: TranscriptionMode
    let sourceLanguage: String? // nil = auto
    let modelPath: URL
}

protocol SpeechEngine {
    func prepare(modelPath: URL) async throws
    func transcribe(request: TranscriptionRequest) async throws -> [SubtitleSegment]
}
