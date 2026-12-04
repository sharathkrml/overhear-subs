# LiveTranslate

Native macOS app that plays a local video, transcribes its audio locally with Whisper, and shows progressive subtitles.

## What works (milestone 1)

- Open a local video and play it with AVFoundation.
- Extract audio in 16kHz mono chunks (10s window, 1s overlap).
- Transcribe locally in-process via whisper.cpp (`libwhisper`) behind a `SpeechEngine` interface.
- Silero VAD skips music and silence, so quiet stretches don't turn into hallucinated captions.
- Modes: **Translate to English** (default) or **Transcribe**. Source language is auto-detected.
- Progressive subtitle overlay while processing.
- Captions sidebar (click a line to seek).
- Download Whisper models from the app (`small` default, `base` fallback), and delete them to reclaim disk space.
- Re-transcribe on demand when you want fresh subtitles instead of the cached result.
- Inline error banners with recovery actions, and Cancel while transcription is running.
- SQLite cache for transcription results; reopening the same video reuses cached subtitles for the same model/mode.
- Export subtitles as `.srt`.

## Requirements

- macOS 14+ (Apple Silicon target)
- Xcode + command line tools
- [`xcodegen`](https://github.com/yonaskolb/XcodeGen)
- whisper.cpp library (Homebrew):

```sh
brew install whisper-cpp xcodegen
```

## Run

```sh
make run
```

Or build only:

```sh
make build
```

## Models & storage

Models are downloaded on demand from official `ggerganov/whisper.cpp` Hugging Face files into:

```text
~/Library/Application Support/LiveTranslate/Models/
```

Cached subtitle results are stored in:

```text
~/Library/Application Support/LiveTranslate/library.sqlite
```

## Notes

- Engine is in-process whisper.cpp (`libwhisper` from Homebrew). For a shippable app, bundle whisper.cpp as an xcframework/SPM package.
- Silero VAD model (`ggml-silero-v6.2.0.bin`, 885 KB) is bundled in `swift/Resources/`; whisper.cpp uses it to drop non-speech audio.
- No cloud transcription, no accounts.
- Performance claims should be measured on the target machine (M1 Pro).

## License

[MIT](LICENSE)
