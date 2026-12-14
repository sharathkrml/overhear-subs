import Foundation
import SwiftUI

enum WhisperModelOption: String, CaseIterable, Identifiable, Codable {
    case small
    case largeV3Turbo
    case largeV3
    case base

    var id: String { rawValue }

    var label: String {
        switch self {
        case .small: return "Whisper Small"
        case .largeV3Turbo: return "Whisper Large v3 Turbo"
        case .largeV3: return "Whisper Large v3"
        case .base: return "Whisper Base"
        }
    }

    var fileName: String {
        switch self {
        case .small: return "ggml-small.bin"
        case .largeV3Turbo: return "ggml-large-v3-turbo.bin"
        case .largeV3: return "ggml-large-v3.bin"
        case .base: return "ggml-base.bin"
        }
    }

    var downloadURL: URL {
        // Official whisper.cpp model files.
        URL(string: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/\(fileName)")!
    }

    /// large-v3-turbo's 4-layer decoder ignores the translate task: asked to translate
    /// Japanese or French to English, whisper.cpp returns the source language verbatim.
    var supportsTranslate: Bool { self != .largeV3Turbo }

    // SHA256 from official ggerganov/whisper.cpp Hugging Face LFS pointers.
    var sha256: String? {
        switch self {
        case .small: return "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b"
        case .largeV3Turbo: return "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69"
        case .largeV3: return "64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2"
        case .base: return "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe"
        }
    }
}

enum TranscriptionMode: String, CaseIterable, Identifiable, Codable {
    case translateToEnglish
    case transcribe

    var id: String { rawValue }

    var label: String {
        switch self {
        case .translateToEnglish: return "Translate to English"
        case .transcribe: return "Transcribe"
        }
    }

    func isSupported(by model: WhisperModelOption) -> Bool {
        self != .translateToEnglish || model.supportsTranslate
    }
}

enum ModelStatus: Equatable {
    case notDownloaded
    case downloading(Double)
    case downloaded
    case preparing
    case ready
    case failed(String)

    var isBusy: Bool {
        switch self {
        case .downloading, .preparing: return true
        default: return false
        }
    }

    var label: String {
        switch self {
        case .notDownloaded: return "Model not downloaded"
        case .downloading(let p): return "Downloading model \(Int(p * 100))%"
        case .downloaded: return "Model downloaded"
        case .preparing: return "Preparing model"
        case .ready: return "Model ready"
        case .failed(let msg): return "Model failed: \(msg)"
        }
    }

    var color: Color {
        switch self {
        case .notDownloaded: return .gray
        case .downloading, .preparing: return .orange
        case .downloaded, .ready: return .green
        case .failed: return .red
        }
    }
}

struct TimeRange: Sendable, Equatable {
    let start: Double
    let end: Double
}

struct SubtitleSegment: Identifiable, Codable, Equatable {
    let id: UUID
    let start: Double
    let end: Double
    let text: String
    let originalText: String?
    let sourceLanguage: String?

    init(id: UUID = UUID(), start: Double, end: Double, text: String, originalText: String? = nil, sourceLanguage: String? = nil) {
        self.id = id
        self.start = start
        self.end = end
        self.text = text
        self.originalText = originalText
        self.sourceLanguage = sourceLanguage
    }
}
