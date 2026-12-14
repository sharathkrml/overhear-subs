# Local AI Video Player — Software Requirements Specification

**Product:** Local-first macOS video player with automatically generated, progressive subtitles  
**Target platform:** macOS on Apple Silicon  
**Initial hardware target:** Apple M1 Pro, 16 GB unified memory  
**Primary use case:** Watch videos in their original language while the app generates subtitles locally, including other-language → English translation.

---

## 1. Product vision

Build a native macOS video player that automatically transcribes video audio and displays subtitles while the video is playing.

The user should be able to:

- Open a local video file and start watching immediately.
- Have subtitle generation begin automatically in the background.
- See subtitles appear progressively as audio is processed.
- Translate supported other-language audio into English.
- Choose between faster and more accurate speech models.
- Reopen a previously processed video and reuse its saved subtitles.
- Export subtitles as SRT or another standard subtitle format.

**Core principle:** Video playback must never wait for AI processing. Transcription should run independently, with bounded memory usage.

## 2. Model picker

The app must provide a model selection screen during initial setup and an option to change models later in Settings.

### Recommended model options

| Model | Best for | Description |
|---|---|---|
| Phonon-2.5 English | English accuracy | English-only transcription. Published 4.82% average WER across seven English test sets. |
| Phonon-2.5 Multilingual | Supported other languages | Transcribes 25 languages, automatically detecting the source language. |
| Whisper Base / Small | Other languages (default) | Multilingual transcription and English translation. Small is the default; measured 0.84 s per 10 s chunk on the M1 Pro target (≈10× realtime). |
| Whisper Large v3 | Translation quality | 3.1 GB, 32-layer decoder. Translates Japanese and French correctly; measured 5.1× realtime on Japanese and 6.8× on English on the M1 Pro target, so it keeps ahead of playback. First load ~11 s from disk. |
| Whisper Large v3 Turbo | Fast, accurate source-language transcription | 1.5 GB. **Transcribe only.** Its 4-layer decoder ignores the translate task (measured Dec 2026 on whisper.cpp 1.9.6: Japanese and French audio came back untranslated), so the app refuses to pair it with Translate mode. |

### Important language distinction

Phonon-2.5 supports these 25 languages: English, Spanish, French, German, Italian, Portuguese, Dutch, Polish, Russian, Ukrainian, Romanian, Czech, Slovak, Bulgarian, Croatian, Swedish, Danish, Finnish, Estonian, Latvian, Lithuanian, Hungarian, Slovenian, Maltese, and Greek.

Some languages (including Japanese) are not included. Other-language → English must use Whisper or another capable recognition model followed by a translation stage.

### Model picker UX requirements

Each model card must display: model name, short description, primary benefit (Fast/Accurate/Multilingual), supported languages, whether it supports direct English translation, approximate download size, approximate disk space required, estimated resource usage (Low/Medium/High), Download/Downloaded/Update status.

Do not claim a model is faster on the user's machine based solely on another computer's benchmark. Show measured performance only after benchmarking on the actual device.

### Recommended default selection

- English source audio: recommend Phonon-2.5 English.
- Supported non-English Phonon language: recommend Phonon-2.5 Multilingual for transcription.
- Other-language → English: recommend Whisper Small as balanced starting point; offer Base as lower-resource alternative; offer Large-v3 Turbo as advanced option.
- Allow installing more than one model and switching without losing existing subtitle data.

---

## 3. First-run experience and model installation

### First launch flow

1. User opens the application.
2. Welcome screen explains that transcription runs locally on the Mac.
3. User chooses primary use case: English transcription / Other-language transcription / Other-language → English translation.
4. App recommends a suitable model.
5. User confirms model selection.
6. App downloads required model files.
7. App verifies downloaded files.
8. App prepares inference runtime.
9. App runs lightweight initialization check.
10. Player becomes ready.

### Download screen requirements

Display: model name/description, download progress %, downloaded/total size, speed, ETA when available, pause/resume/cancel, storage requirement.

Download process must: support resumable downloads where possible; verify integrity (checksum/equivalent); store in app-managed directory; avoid downloading unselected models; handle insufficient disk space, interrupted downloads, network failures; allow retry.

### Model initialization

Distinguish states: Not downloaded / Downloading / Downloaded / Preparing model / Ready / Failed. First-run compilation/preparation shown as separate loading stage. Inform user first initialization can take longer.

### Future model management

Settings → AI Models: view installed models, download additional, remove unused, view disk usage, change default, retry failed installations.

---

## 4. Core application requirements

### 4.1 Video playback

- Open common local video formats.
- Play, pause, seek, adjust volume.
- Support subtitle overlays.
- Support fullscreen playback.
- Maintain smooth playback while transcription is running.
- Allow selecting an external subtitle file.
- Remember playback position where practical.

Initial implementation: AVFoundation. FFmpeg may be introduced if needed.

### 4.2 Automatic transcription

When a video is opened: identify video and check existing subtitles; load cached subtitles immediately if present; else initialize selected model; extract audio independently of playback; convert to model format; process in small chunks; generate timestamped segments; publish completed segments to player; continue until done.

Transcription must not require playback. User may pause playback while background processing continues.

### 4.3 Progressive subtitles

Subtitles appear as soon as corresponding chunks are processed. Requirements: every segment has start/end timestamp; ordered by media timestamp; no duplicate text from overlapping chunks; persist completed segments immediately; display correct subtitle by playback position; handle gaps without blocking playback. Translation mode translates before publishing.

### 4.4 Audio chunking

Process bounded chunks, not whole audio in memory. Initial config: 16 kHz mono PCM where required; ~10s chunks; optional overlap; max queued chunks 3; concurrent inference jobs 1 initially.

Must: preserve original timestamps; handle silence/long pauses; avoid duplicate text at boundaries; support long videos; apply backpressure when inference slower than extraction.

### 4.5 Seeking

Seeking must not break transcription. Forward seek: prioritize audio around new position, generate subtitles for new section, allow background completion where practical. Backward seek: reuse existing subtitles, avoid reprocessing unless necessary. Scheduler distinguishes playback priority from background completion priority.

### 4.6 Subtitle controls

Enable/disable subtitles; change subtitle language where available; adjust font size/color/background opacity/position; export SRT; view generated subtitles in transcript panel.

---

## 5. Translation requirements

Distinguish speech recognition and translation.

- English → English: recognition only.
- Other language → English: use recognition model with direct translation support (e.g. Whisper translate mode), or recognition + separate local translation model.
- Translation engine independent of speech recognition engine.

Settings: source language Auto-detect or manual; target language English initially; mode Direct translation or transcription+translation; preserve timestamps; do not alter original audio.

---

## 6. Technical architecture

| Layer | Technology | Responsibility |
|---|---|---|
| Application UI | SwiftUI | Native macOS interface |
| Video playback | AVFoundation | Video rendering and playback controls |
| Audio extraction | AVAssetReader initially; FFmpeg if needed | Read and decode audio |
| Audio processing | Swift / native DSP | Resampling, channel conversion, chunk preparation |
| Speech inference | Core ML, MLX, or whisper.cpp | Local speech recognition |
| Translation | Whisper translate mode or separate local model | Convert recognized speech into target language |
| Background processing | Swift concurrency | Queues, scheduling, worker lifecycle |
| Persistence | SQLite | Subtitle segments, video metadata, model settings |
| Subtitle rendering | SwiftUI overlay | Display timestamped captions |

Principles: keep UI independent from inference; inference independent from playback; common interface for speech engines; no full media load into RAM; configurable concurrency; cancellable/recoverable inference; persist completed results immediately.

Speech engine abstraction: `SpeechEngine.transcribe(audioChunk, options) -> [SubtitleSegment]` where segment contains start/end time, recognized text, optional translated text, source language, confidence (if available).

---

## 7. Memory and performance requirements

- Never load entire video into memory.
- Decode audio incrementally.
- Bounded audio queue.
- Start with one inference worker.
- Release temporary audio buffers after processing.
- Avoid loading multiple large models simultaneously.
- Avoid unnecessary video-frame processing for transcription.
- Allow inference backend to be selected independently of UI.

Initial targets (validate on M1 Pro): smooth playback during inference; audio queue max 3; inference concurrency 1; first subtitle after first usable chunk; bounded memory; save each completed segment; cache reuse; seeking prioritizes requested region.

Record local benchmark data: time to first subtitle, processing speed vs playback speed, peak memory, CPU/GPU utilization, model init time, subtitle quality.

---

## 8. Caching and database

Do not identify video by filename only. Use stronger fingerprint (file metadata + content-derived info; full hash most reliable, sampled fingerprint acceptable initial lookup).

Suggested entities: Videos, Transcriptions, SubtitleSegments, InstalledModels (as in SRS).

Cache behavior: reopen loads existing subtitles; switching models creates separate transcription record; changing translation settings does not destroy original transcription; incomplete jobs resumable where possible; cache cleanup user-controlled.

---

## 9. Error handling

Handle: unsupported formats, missing audio tracks, corrupt media, insufficient disk space, interrupted downloads, model init failures, inference failures, translation failures, memory pressure, app termination during transcription, missing/moved video files. Errors understandable/actionable. Failed transcription must not crash or stop playback.

---

## 10. Privacy and offline behavior

Core product works locally. Video/audio not uploaded for transcription. Model downloads may use internet during setup. Transcription/translation local when local models selected. No video/audio telemetry. Optional crash reporting must avoid media contents and transcript text. Disclose any future cloud feature.

---

## 11. MVP scope

### Must have
- Native macOS video player.
- Open local video files.
- Initial model picker.
- Model download and installation flow.
- English transcription.
- Other-language → English translation.
- Automatic background audio extraction.
- Progressive timestamped subtitles.
- Subtitle overlay and basic controls.
- Pause and seek support.
- SQLite persistence.
- Reuse cached subtitles.
- SRT export.
- Bounded memory and inference queue.

### Should have
- Transcript side panel.
- Multiple installed models.
- Manual source-language selection.
- Adjustable subtitle appearance.
- Model management settings.
- Resume incomplete transcription.
- Benchmark diagnostics.

### Later
- Additional target languages.
- Speaker identification.
- Word-level highlighting.
- Subtitle editing.
- Additional local translation models.
- More advanced playback controls.
- User-defined model profiles.

---

## 12. Initial implementation plan

Phase 1: Playback foundation (SwiftUI shell, AVFoundation, open/play, subtitle overlay with mock segments).  
Phase 2: Model installation (picker, download manager, verify, readiness states).  
Phase 3: Speech engine (Phonon English, Whisper multilingual, common interface, test on M1 Pro).  
Phase 4: Progressive transcription (audio extraction/chunking, bounded queues/workers, publish segments, translation mode).  
Phase 5: Persistence (SQLite, fingerprinting, cache, recovery, SRT export).  
Phase 6: Optimization (benchmark, memory pressure, tune chunk/queue, test seeking/long videos).

---

## 13. Acceptance criteria

MVP ready when: user can install app and download selected model; open local video and play without waiting for transcription; transcription begins automatically; subtitles appear progressively; other-language audio can be translated to English using selected engine; English audio can be transcribed; seeking does not corrupt timestamps/duplicate segments; pausing playback does not unnecessarily stop background transcription; reopening processed video reuses cached subtitles; long video does not cause linear memory growth; user can export SRT; playback remains usable if inference fails.

---

## 14. Technical references

- Phonon-2.5 multilingual: https://huggingface.co/FermionResearch/Phonon-2.5
- Phonon-2.5 English: https://huggingface.co/FermionResearch/Phonon-2.5-English
- Phonon speech model docs: https://www.fermionresearch.com/docs/speech-models/
- Phonon Core ML: https://www.fermionresearch.com/models/phonon-2-5/
- whisper.cpp: https://github.com/ggml-org/whisper.cpp
- Apple AVFoundation: https://developer.apple.com/av-foundation/
- Apple Core ML: https://developer.apple.com/machine-learning/core-ml/

**Implementation note:** Benchmark on the actual M1 Pro before making a final default-model decision. Published speed figures from newer Macs must not be presented as expected M1 Pro performance.
