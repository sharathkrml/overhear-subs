import Foundation

/// A user-facing failure with a recovery action the interface can offer.
struct AppError: Identifiable, Equatable {
    enum Recovery: Equatable {
        case retryTranscription
        case retryDownload(WhisperModelOption)
        case openModels
    }

    enum Context {
        case transcription
        case download(WhisperModelOption)
        case export
    }

    let id = UUID()
    let title: String
    let message: String
    let systemImage: String
    let recovery: Recovery?

    var isDownloadError: Bool {
        switch recovery {
        case .retryDownload: return true
        default: return false
        }
    }

    static func make(from error: Error, during context: Context) -> AppError {
        if let urlError = error as? URLError {
            switch urlError.code {
            case .notConnectedToInternet, .networkConnectionLost:
                return AppError(
                    title: "No internet connection",
                    message: "Connect to the internet, then try again.",
                    systemImage: "wifi.exclamationmark",
                    recovery: recovery(for: context)
                )
            case .timedOut:
                return AppError(
                    title: "Download timed out",
                    message: "Check your connection, then try again.",
                    systemImage: "clock.badge.exclamationmark",
                    recovery: recovery(for: context)
                )
            default:
                break
            }
        }

        let ns = error as NSError
        if ns.domain == "LiveTranslate" {
            switch ns.code {
            case 10:
                return AppError(
                    title: "This video has no audio",
                    message: "Choose a video with an audio track to generate subtitles.",
                    systemImage: "speaker.slash",
                    recovery: nil
                )
            case 11, 12, 13:
                return AppError(
                    title: "Couldn't read the audio track",
                    message: "The video may use an unsupported audio format. Try another file.",
                    systemImage: "waveform.slash",
                    recovery: nil
                )
            case 1:
                return AppError(
                    title: "Download is damaged",
                    message: "The file didn't match its expected checksum and was removed. Download it again.",
                    systemImage: "checkmark.shield",
                    recovery: recovery(for: context)
                )
            case 2:
                return AppError(
                    title: "Download is incomplete",
                    message: "The file was smaller than expected and was removed. Try again.",
                    systemImage: "arrow.down.circle",
                    recovery: recovery(for: context)
                )
            case 20:
                return AppError(
                    title: "Model file is missing",
                    message: "Download the model again from the Models window.",
                    systemImage: "shippingbox",
                    recovery: .openModels
                )
            default:
                break
            }
        }

        if ns.domain == NSCocoaErrorDomain, ns.code == NSFileWriteOutOfSpaceError {
            return AppError(
                title: "Not enough disk space",
                message: "Free up space in your Library folder, then try again.",
                systemImage: "externaldrive.badge.exclamationmark",
                recovery: recovery(for: context)
            )
        }

        switch context {
        case .transcription:
            return AppError(
                title: "Transcription stopped",
                message: error.localizedDescription,
                systemImage: "exclamationmark.triangle",
                recovery: .retryTranscription
            )
        case .download(let model):
            return AppError(
                title: "Couldn't download \(model.label)",
                message: error.localizedDescription,
                systemImage: "arrow.down.circle",
                recovery: .retryDownload(model)
            )
        case .export:
            return AppError(
                title: "Couldn't export subtitles",
                message: error.localizedDescription,
                systemImage: "square.and.arrow.up",
                recovery: nil
            )
        }
    }

    private static func recovery(for context: Context) -> Recovery? {
        switch context {
        case .transcription: return .retryTranscription
        case .download(let model): return .retryDownload(model)
        case .export: return nil
        }
    }
}
