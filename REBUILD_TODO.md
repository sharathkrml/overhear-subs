# Rebuild TODO (live-transcribe)

Last updated: 2026-12-04

## Confirmed decisions
- [x] Rebuild direction: native macOS app (SwiftUI) per SRS; old Python/web app archived to `_archive/python-web/`.
- [x] Milestone 1: open local video, play via AVFoundation, extract bounded audio chunks, run local Whisper transcription, show progressive subtitles, save segments to SQLite, reuse cache on reopen, export SRT.
- [x] Milestone 1 use case: other-language audio -> English subtitles (Whisper translate). English transcription also works. Wording is "other language", not Japanese-specific.
- [x] Runtime: `whisper-cli` (whisper.cpp) behind a `SpeechEngine` interface (SPM in-process wrapper deferred).
- [x] App name: `LiveTranslate`. `swift/` is the app home.
- [x] Default model `small`, fallback `base`. Model source: official `ggerganov/whisper.cpp` HF (`ggml-small.bin`, `ggml-base.bin`).
- [x] Optional larger models: `large-v3-turbo` (1.5 GB) and `large-v3` (3.1 GB). Turbo is marked transcribe-only (see below).
- [x] Default mode `Translate to English`, source language `Auto-detect`, manual `Transcribe` toggle.
- [x] Storage location: `~/Library/Application Support/LiveTranslate/` (models + `library.sqlite`).

## Done
- [x] Archive old Python/web files to `_archive/python-web/`.
- [x] Save SRS to `docs/SRS.md`.
- [x] SwiftUI macOS app skeleton (`xcodegen`, `make build/run`).
- [x] AVFoundation player (open/play/seek/volume).
- [x] Audio extraction + chunker (16kHz mono, 10s chunks, 1s overlap). `shortcut:` buffers decoded samples in memory (ok for milestone 1; stream-window for very long videos).
- [x] Whisper backend behind `SpeechEngine` (in-process `WhisperCppEngine` via Homebrew `libwhisper`).
- [x] Progressive subtitle pipeline + overlay.
- [x] SQLite cache (`library.sqlite`) keyed by video path+size+mtime+model+mode; reopen reuses cached segments.
- [x] SRT export.
- [x] Dedicated model download UX (Models sheet: per-model status/size/download, storage path).
- [x] Captions sidebar (loaded segments list, click to seek, current-segment highlight/auto-scroll).
- [x] Basic tests (SRT formatting + subtitle cache save/load/miss-on-file-change). `xcodebuild ... test` passes.
- [x] Pin SHA256 checksums for model downloads (`ggml-small.bin` / `ggml-base.bin` from HF LFS pointers); streaming hash verification.
- [x] In-process whisper.cpp integration (replaced CLI shell-out). `shortcut:` links Homebrew `libwhisper` (1.9.6) via bridging header; bundle as xcframework/SPM for a shippable app.
- [x] Re-transcribe action, model delete (with confirmation), structured error banners with recovery actions, cancel transcription, and empty-state next steps (Apple HIG pass).
- [x] Silero VAD (bundled model) skips music/silence so Whisper stops hallucinating "Thank you for watching" on intros.

## Pending / follow-ups
- [x] Vendor whisper.cpp as static arm64 libraries (`swift/Vendor/whisper/`, v1.9.6, macOS 14 target, Metal embedded). The app no longer links Homebrew dylibs, which were built for macOS 27 and could not run on the 14.0 target.
- [ ] Stream-window chunking for very long videos (current in-memory buffer shortcut).
- [ ] Context carry-over between chunks. `no_context = true` today because the pipeline decodes in seek order, so a previous chunk's transcript is not a safe prompt. Needs in-order decoding first.
- [ ] Benchmark translation quality on real video. All numbers so far are FLEURS clips and `say` TTS, which flatter every model.

## Notes
- Product wording: "other language -> English" (not Japanese-specific).
- Do not claim performance from other machines; measure on target M1 Pro.
- Destructive actions require explicit confirmation.
- Measured on target M1 Pro (Dec 2026), whisper.cpp 1.9.6 with Metal, greedy, the app's 10 s / 1 s-overlap chunk unit, inference only (model already loaded), 10 s Japanese clip in Translate mode: `small` 456 ms (21.9× realtime), `large-v3-turbo` 1073 ms (9.3×), `large-v3` 1972 ms (5.1×). English transcribe on a 40 s clip: `large-v3` 6.8×. Playback is 1×, so accuracy is the scarce resource, not speed.
- First load matters more than per-chunk cost: `small` 0.23 s, `large-v3` 11.3 s from disk. Load happens once per app session.
- `large-v3-turbo` ignores the translate task in whisper.cpp: with `-l ja -tr` and `-l fr -tr` it returns the source language verbatim. `small` and `large-v3` both translate. Hence `supportsTranslate == false` for turbo and a hard guard in AppModel.
- Japanese accuracy on FLEURS dev (3 clips, CER): `small` 6.4%, `large-v3-turbo` 3.1%, `large-v3` 2.3%.
