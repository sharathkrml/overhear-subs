"""Local ASR backends: Whisper translation, WhisperX alignment, and Phonon.

Whisper's built-in `task="translate"` does any-language -> English in one pass.
WhisperX keeps the original language and adds forced alignment; Phonon-2 is
English-only. The user picks one before transcription starts.

Kokoro speaks those cues back for read-along. It needs espeak-ng as its
grapheme-to-phoneme step, like every small open English TTS.

mlx-lm names a topic every so often so the panel gets a chapter list. It runs
in this process on the chapter worker thread, so its weights load on the first
window rather than at boot and then stay resident next to the ASR model.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import threading
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from pipeline import CACHE_DIR, SAMPLE_RATE, Cue

# large-v3-turbo silently ignores task="translate" (it just transcribes), so use
# the full large-v3 weights, which are translate-capable.
TRANSLATE_ASR = os.environ.get("LT_TRANSLATE_MODEL", "mlx-community/whisper-large-v3-mlx")

# WhisperX uses CTranslate2's Apple GPU backend. Its upstream default preserves
# the source language, which lets the alignment model match the text.
WHISPERX_MODEL = os.environ.get("LT_WHISPERX_MODEL", "small")
WHISPERX_DEVICE = os.environ.get("LT_WHISPERX_DEVICE", "mps")
WHISPERX_COMPUTE_TYPE = os.environ.get(
    "LT_WHISPERX_COMPUTE_TYPE", "float16" if WHISPERX_DEVICE == "mps" else "int8")
WHISPERX_BATCH_SIZE = int(os.environ.get("LT_WHISPERX_BATCH_SIZE", "4"))
PHONON_MODEL = os.environ.get("LT_PHONON_MODEL", "phonon-2")
ASR_BACKENDS = ("whisper", "whisperx", "whisperx-translate", "phonon")

log = logging.getLogger("overhear-subs")

# Kokoro is the fastest of the good small English voices and measured 12.7x
# realtime on an M1 Pro, so a cue is spoken in ~4% of the look-ahead window.
# 4bit is indistinguishable from bf16 in speed and ~20% lighter.
TTS_MODEL = os.environ.get("LT_TTS_MODEL", "mlx-community/Kokoro-82M-4bit")
TTS_VOICE = os.environ.get("LT_TTS_VOICE", "af_heart")
TTS_LANG = os.environ.get("LT_TTS_LANG", "a")  # 'a' = American English

# mlx-lm names the chapter titles. A small instruct model is enough: the only job
# is naming a topic from ~1.5k words of context, so the thing that matters is
# finding topic boundaries reliably, not fluency.
#
# Measured on a three-topic window, 6 runs each, both found all 3 chapters:
# Qwen3.5-4B found both real topic changes 6/6, Llama-3.2-3B only 4/6. For 1.2 GB
# and 1.2s more, against a 300s window where 1.2s is nothing.
CHAPTER_MODEL = os.environ.get("LT_CHAPTER_MODEL",
                               "mlx-community/Qwen3.5-4B-MLX-4bit")
CHAPTER_MAX_PER_WINDOW = 4


def _point_at_espeak() -> None:
    """Teach phonemizer where Homebrew put espeak-ng.

    ctypes.util.find_library doesn't search Homebrew prefixes, so phonemizer
    reports "espeak not installed" on a perfectly good install. Both vars are
    phonemizer's own documented overrides, so nothing here is phonemizer-specific.
    """
    for prefix in ("/opt/homebrew", "/usr/local"):  # Apple Silicon, then Intel
        lib = Path(prefix) / "lib" / "libespeak-ng.dylib"
        data = Path(prefix) / "share" / "espeak-ng-data"
        if lib.is_file() and data.is_dir():
            os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", str(lib))
            os.environ.setdefault("PHONEMIZER_ESPEAK_DATA_PATH", str(data))
            return


_point_at_espeak()


def hf_token() -> str | None:
    """HF_TOKEN (or the legacy HUGGING_FACE_HUB_TOKEN)."""
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def resolve_model(repo_or_path: str) -> str:
    """A local dir (e.g. an HF snapshot) is used as-is; otherwise the repo id.

    mlx-whisper (`path_or_hf_repo`) accepts either, so anything already sitting
    in the HF cache on this machine works offline with no download.
    """
    p = Path(os.path.expanduser(repo_or_path))
    return str(p) if p.is_dir() else repo_or_path


# mlx-whisper calls huggingface_hub internally and reads the token from the
# environment, so make sure a legacy var is visible under the standard name.
if hf_token():
    os.environ.setdefault("HF_TOKEN", hf_token())


class WhisperASR:
    """Whisper via MLX. `task="translate"` is Whisper's built-in X->English."""

    def __init__(self, model: str = TRANSLATE_ASR, language: str | None = None,
                 task: str = "translate"):
        self.model = model
        self.language = language
        self.task = task
        self._prompt: str | None = None
        # mlx_whisper's model cache is process-global, so serialise the first
        # load: a startup warm and an early chunk must not both load it.
        self._lock = threading.Lock()

    def warm(self) -> None:
        """Load the weights now so the first chunk doesn't stall mid-playback."""
        import mlx_whisper

        with self._lock:
            mlx_whisper.transcribe(
                np.zeros(SAMPLE_RATE, dtype=np.float32),
                path_or_hf_repo=resolve_model(self.model),
                language=self.language,
                task=self.task,
                condition_on_previous_text=False,
            )

    def run(self, audio, offset: float) -> list[Cue]:
        import mlx_whisper

        with self._lock:
            result = mlx_whisper.transcribe(
                audio,
                path_or_hf_repo=resolve_model(self.model),
                language=self.language,
                task=self.task,
                initial_prompt=self._prompt,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
            )

        cues: list[Cue] = []
        for seg in result.get("segments", []):
            if (seg.get("no_speech_prob") or 0.0) > 0.6:
                continue
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            cues.append(Cue(offset + seg["start"], offset + seg["end"], text))

        if cues:
            tail = " ".join(c.source for c in cues[-8:])
            self._prompt = tail[-200:]
        return cues


def whisperx_available() -> bool:
    """Whether the optional WhisperX package is importable without loading it."""
    try:
        return importlib.util.find_spec("whisperx") is not None
    except (ImportError, ValueError):
        return False


class WhisperXASR:
    """WhisperX batched ASR on Apple GPU, with optional forced alignment.

    `task="transcribe"` preserves the spoken language and aligns it with a
    language-specific model. `task="translate"` renders English but skips
    alignment because those models expect source-language text.
    """

    def __init__(self, model: str = WHISPERX_MODEL, language: str | None = None,
                 device: str = WHISPERX_DEVICE,
                 compute_type: str = WHISPERX_COMPUTE_TYPE,
                 batch_size: int = WHISPERX_BATCH_SIZE, task: str = "transcribe"):
        if task not in ("transcribe", "translate"):
            raise ValueError(f"unknown WhisperX task {task!r}")
        self.model = model
        self.language = language
        self.device = device
        self.compute_type = compute_type
        self.batch_size = batch_size
        self.task = task
        self._model = None
        self._align_model = None
        self._align_metadata: dict | None = None
        self._align_language: str | None = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            try:
                import whisperx
            except ImportError as exc:
                raise RuntimeError(
                    "WhisperX is not installed; run `make setup-whisperx`") from exc
            self._model = whisperx.load_model(
                self.model,
                self.device,
                compute_type=self.compute_type,
                language=self.language,
                task=self.task,
            )
        return self._model

    def warm(self) -> None:
        """Load ASR and VAD weights; alignment loads on the first detected language."""
        with self._lock:
            self._load()

    @staticmethod
    def _cues(segments: list[dict], offset: float) -> list[Cue]:
        cues: list[Cue] = []
        for seg in segments:
            text = (seg.get("text") or "").strip()
            start, end = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
            if text and np.isfinite(start) and np.isfinite(end) and end > start:
                cues.append(Cue(offset + max(0.0, start), offset + end, text))
        return cues

    def run(self, audio, offset: float) -> list[Cue]:
        waveform = np.ascontiguousarray(audio, dtype=np.float32)
        with self._lock:
            result = self._load().transcribe(
                waveform,
                batch_size=self.batch_size,
                language=self.language,
                task=self.task,
            )
            segments = result.get("segments") or []
            language = result.get("language")
            # Detection is per file in upstream WhisperX. This process sees one
            # video at a time, so remember the first result for later chunks.
            if self.language is None and language:
                self.language = language
            if self.task == "transcribe" and segments and language:
                try:
                    import whisperx

                    if self._align_language != language:
                        self._align_model, self._align_metadata = whisperx.load_align_model(
                            language, self.device)
                        self._align_language = language
                    aligned = whisperx.align(
                        segments,
                        self._align_model,
                        self._align_metadata,
                        waveform,
                        self.device,
                        return_char_alignments=False,
                    )
                    segments = aligned.get("segments") or segments
                except Exception as exc:
                    log.warning("WhisperX alignment failed for %s: %s", language, exc)
        return self._cues(segments, offset)


class PhononASR:
    """English-only transcription via fermion (Phonon-2, MLX).

    Same interface as WhisperASR: run(audio, offset) -> list[Cue] with
    absolute times. Phonon segments already arrive sentence-sized with their
    own timings, so mapping is offset + filter.
    """

    def __init__(self, model: str = PHONON_MODEL):
        self.model = model
        self._model = None
        # fermion holds its own resident model, so serialise callers the same
        # way: warm + first chunk must not load twice.
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            try:
                import fermion
            except ImportError as exc:
                raise RuntimeError(
                    "phonon needs the fermion-research package "
                    "(`pip install fermion-research`)") from exc
            self._model = fermion.load_speech(self.model)
        return self._model

    def warm(self) -> None:
        """Load the weights now so the first chunk doesn't stall mid-playback."""
        with self._lock:
            self._load().transcribe_array(
                np.zeros(SAMPLE_RATE, dtype=np.float32))

    def run(self, audio, offset: float) -> list[Cue]:
        with self._lock:
            tr = self._load().transcribe_array_detailed(
                np.asarray(audio, dtype=np.float32))

        cues: list[Cue] = []
        for seg in tr.segments or []:
            if isinstance(seg, dict):
                text, start, end = seg.get("text", ""), seg.get("start", 0.0), seg.get("end", 0.0)
            else:
                text, start, end = seg.text, seg.start, seg.end
            if (text or "").strip() and end > start:
                cues.append(Cue(offset + start, offset + end, text.strip()))
        if not cues:
            # Untimed fallback: text without segments is still transcript.
            text = (tr.text or "").strip()
            if text:
                cues.append(Cue(offset, offset + len(audio) / SAMPLE_RATE, text))
        return cues


_backends: dict = {}
_asr_name: str | None = None


def current_backend_name() -> str | None:
    return _asr_name


def set_backend(name: str):
    """Select an engine. Each stays resident once loaded."""
    global _asr_name
    name = (name or "").strip().lower()
    if name not in ASR_BACKENDS:
        raise ValueError(f"unknown ASR backend {name!r} (want one of {ASR_BACKENDS})")
    if name in ("whisperx", "whisperx-translate") and not whisperx_available():
        raise ValueError("WhisperX is not installed; run `make setup-whisperx`")
    _asr_name = name
    backend = get_backend()
    if isinstance(backend, WhisperXASR):
        # The resident backend survives New/open; each video detects its own
        # language instead of inheriting the previous video's first chunk.
        backend.language = None
    return backend


def get_backend(name: str | None = None):
    """The resident model. No arg = the currently selected engine."""
    if name is None:
        name = _asr_name
        if name is None:
            raise ValueError("select an ASR backend before transcribing")
    if name not in ASR_BACKENDS:
        raise ValueError(f"unknown ASR backend {name!r} (want one of {ASR_BACKENDS})")
    if name not in _backends:
        if name == "whisper":
            _backends[name] = WhisperASR(TRANSLATE_ASR, None, "translate")
        elif name in ("whisperx", "whisperx-translate"):
            task = "translate" if name == "whisperx-translate" else "transcribe"
            _backends[name] = WhisperXASR(task=task)
        else:  # phonon
            _backends[name] = PhononASR()
    return _backends[name]


def asr_state() -> dict:
    return {
        "current": _asr_name,
        "available": list(ASR_BACKENDS),
        "models": {
            "whisper": TRANSLATE_ASR,
            "whisperx": WHISPERX_MODEL,
            "whisperx-translate": WHISPERX_MODEL,
            "phonon": PHONON_MODEL,
        },
        "installed": {
            name: name not in ("whisperx", "whisperx-translate") or whisperx_available()
            for name in ASR_BACKENDS
        },
    }


# --------------------------------------------------------------------------
# Kokoro: speaks the translated cues for read-along
# --------------------------------------------------------------------------

_WS = re.compile(r"\s+")


def speech_text(raw: str) -> str:
    """Cue text -> something worth speaking.

    reflow_cues emits two-line cues and Kokoro's default split_pattern is r"\\n+",
    so the newline is folded into a space rather than splitting one cue into two
    prosody resets. Whisper's occasional [Music] / ♪ noise is dropped so it never
    reaches the synthesiser.
    """
    text = _WS.sub(" ", raw or "").strip()
    text = re.sub(r"[\[\(](music|applause|inaudible|silence)[^\]\)]*[\]\)]", " ", text, flags=re.I)
    text = text.replace("♪", " ").replace("♫", " ")
    return _WS.sub(" ", text).strip(" -–—")


class KokoroTTS:
    """Kokoro via MLX. Loaded on first use, not at boot."""

    sample_rate = 24000

    # The published Kokoro-82M voice set. Hardcoded so the UI can render a
    # picker without a round-trip that downloads the voices directory.
    voices = (
        "af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "af_nova",
        "af_aoede", "af_alloy", "af_jessica", "af_kore", "af_river",
        "am_michael", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
        "am_onyx", "am_puck", "am_santa",
        "bf_emma", "bf_isabella", "bf_alice", "bf_lily",
        "bm_george", "bm_fable", "bm_lewis", "bm_daniel",
    )

    def __init__(self, model: str = TTS_MODEL, voice: str = TTS_VOICE, lang: str = TTS_LANG):
        self.model = model
        self.voice = voice
        self.lang = lang
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            from mlx_audio.tts.utils import load_model

            self._model = load_model(resolve_model(self.model))
        return self._model

    def warm(self) -> None:
        """Pay the model + phonemizer load now, off the caller's critical path."""
        import mlx.core as mx

        with self._lock:
            for _ in self._load().generate(text="ready.", voice=self.voice, lang_code=self.lang):
                pass
            mx.clear_cache()

    def speak(self, text: str, speed: float = 1.0) -> np.ndarray | None:
        """Synthesise one cue. Returns mono float32 at `sample_rate`, or None if
        there was nothing speakable in the text."""
        import mlx.core as mx

        text = speech_text(text)
        if not text:
            return None

        with self._lock:
            chunks = [
                np.asarray(r.audio, dtype=np.float32)
                for r in self._load().generate(
                    text=text, voice=self.voice, speed=speed, lang_code=self.lang
                )
            ]
            # Kokoro compiles its decoder graph; without this the cache grows
            # unbounded next to a resident Whisper model.
            mx.clear_cache()

        if not chunks:
            return None
        audio = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        return audio if audio.size else None


_tts: KokoroTTS | None = None


def get_tts() -> KokoroTTS:
    global _tts
    if _tts is None:
        _tts = KokoroTTS()
    return _tts


# --------------------------------------------------------------------------
# MLX-LM: names a topic in a window of transcript
# --------------------------------------------------------------------------

# Offsets, not video time: a window is a few minutes of a two-hour file, and a
# small model handed absolute timestamps reliably invents them. Relative ones it
# can read straight off the [mm:ss] stamps.
#
# One plain line per chapter rather than JSON. mlx-lm has no constrained decoding
# (its logits processors are penalties only), so the reply shape has to come
# from the prompt -- and a line format is both easier for a small model to hold
# and safe to cut off: a JSON reply truncated by max_tokens throws away every
# chapter in it, a line reply keeps the ones it finished writing.
#
# The worked example is deliberately off-topic, and must stay that way. Measured
# against this transcript on Llama-3.2-3B, an example titled after the subject
# ("Why the scheduler reads ahead") got copied verbatim into the reply in 2 of 12
# runs; the bread-baking example, in 0 of 12.
_CHAPTER_PROMPT = """Split this transcript excerpt into video chapters.

Reply with 1-{max} lines and nothing else, each in exactly this form:
  <mm:ss> - <title>
where <mm:ss> is the stamp of the first transcript line of that chapter and
<title> is 3-8 words naming what is discussed from that point on. To show the
shape only, here is the reply to an unrelated talk about bread baking:
  00:00 - Why the starter needs feeding twice a day
  01:47 - Shaping and scoring the loaf
Those two lines are an example, not an answer: title THIS transcript instead.

The stamps are offsets from the start of this excerpt, so the first one is
00:00. No numbering, no quotes, no trailing punctuation, and never reuse the
previous chapter's title.

Cut where the topic actually changes, not at even intervals. If the excerpt is
one continuous topic, reply with a single line starting at 00:00.

Previous chapter: {prev}

Transcript:
{text}"""

# The stamp is unbracketed and the title follows a dash, so a line quoted back
# out of the transcript (those look like `[01:23] text`) cannot be mistaken for
# a chapter. Horizontal space only: `\s` would let a title-less line swallow the
# newline and merge itself with the next chapter.
_CHAPTER_LINE = re.compile(
    r"^[ \t]*(\d{1,3}):([0-5]\d)[ \t]+[-–—][ \t]+(.+?)[ \t]*$", re.MULTILINE)
_TITLE_EDGES = re.compile(r"^[\s\"'“‘]+|[\s\"'”’.,;:!?]+$")


class MLXLLM:
    """Chapter titles for a window of transcript, from a local MLX model.

    Weights load on the first window and then stay resident for the life of the
    process. There is no keep-alive to expire them the way a served model has,
    so the cost is unified memory held beside Whisper — see the README.
    """

    def __init__(self, model: str = CHAPTER_MODEL,
                 max_chapters: int = CHAPTER_MAX_PER_WINDOW,
                 max_tokens: int = 256):
        self.model = model
        self.max_chapters = max_chapters
        self.max_tokens = max_tokens
        self._model = None
        self._tokenizer = None

    def has_model(self) -> bool:
        """Are the weights already on disk?

        Same reason the ollama probe existed: the first `chapters()` call on a
        repo that isn't cached pulls a couple of GB nobody asked for, so the
        chapterer stays off until they are there. Asking only about `*.safetensors`
        keeps a half-populated cache (tokenizer fetched, weights not) from reading
        as ready, and `local_files_only` makes it a cache stat — no network, and
        nothing to serialise against a generation in flight.
        """
        target = resolve_model(self.model)
        if Path(target).is_dir():
            return True
        try:
            snapshot_download(target, local_files_only=True,
                              allow_patterns=["*.safetensors"])
            return True
        except Exception:
            return False

    def chapters(self, text: str, prev: str | None = None) -> list[dict]:
        """[{start, title}] with `start` in seconds from the start of `text`."""
        model, tokenizer = self._load()
        template = {"tokenize": False, "add_generation_prompt": True}
        # A reasoning model would otherwise spend its whole budget thinking about
        # titles. apply_chat_template remaps or drops this for models with no
        # thinking channel.
        template["enable_thinking"] = False
        prompt = tokenizer.apply_chat_template([{
            "role": "user",
            "content": _CHAPTER_PROMPT.format(
                max=self.max_chapters, prev=prev or "(none)", text=text),
        }], **template)

        # ponytail: no lock around the load. Chapterer runs a single worker
        # thread, so `chapters()` has one caller; add one if a second lands.
        reply = generate(model, tokenizer, prompt, max_tokens=self.max_tokens,
                         sampler=make_sampler(temp=0.4))

        out = []
        for minutes, seconds, title in _CHAPTER_LINE.findall(reply):
            title = _TITLE_EDGES.sub("", title)[:80]
            if title:
                out.append({"start": int(minutes) * 60 + int(seconds),
                            "title": title})
        return sorted(out, key=lambda c: c["start"])[:self.max_chapters]

    def _load(self):
        """Load the weights once, lazily.

        The first window pays a cold load (seconds from disk). That is fine here
        and nowhere else: Chapterer runs this on its own worker thread, so the
        load cannot stall the playhead the way a request thread would.
        """
        if self._model is None:
            self._model, self._tokenizer = load(resolve_model(self.model))
        return self._model, self._tokenizer


_llm: MLXLLM | None = None


def get_llm() -> MLXLLM:
    """The one resident LLM client. Cheap to build: it holds no weights yet."""
    global _llm
    if _llm is None:
        _llm = MLXLLM()
    return _llm
