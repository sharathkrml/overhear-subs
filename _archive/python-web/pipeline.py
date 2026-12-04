"""Media prep, chunk planning, and the look-ahead scheduler.

The whole trick: a local video's audio track is random-access once demuxed to
raw PCM. Transcription is just an index into a memmap, so we can transcribe
whatever is about to play before the playhead gets there. No streaming ASR, no
ring buffer, no VAD.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import threading
import wave
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
CACHE_DIR = Path(os.environ.get("LT_CACHE", Path.home() / ".cache" / "overhear-subs"))

# Shorter chunks mean a seek waits less for the in-flight chunk to clear;
# whisper's native window is 30s. Tunable via LT_CHUNK.
CHUNK_TARGET = float(os.environ.get("LT_CHUNK", "30.0"))
CHUNK_MAX = CHUNK_TARGET
SILENCE_SNAP = 6.0  # how far a boundary may drift to land on a silence
LOOKAHEAD = float(os.environ.get("LT_LOOKAHEAD", "10.0"))

VIDEO_EXT = {
    ".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi",
    ".ts", ".flv", ".wmv", ".mpg", ".mpeg",
}
# Containers the browser can play as-is, given browser-safe codecs inside.
CONTAINER_OK = {".mp4", ".m4v", ".mov", ".webm"}
BROWSER_VIDEO = {"h264", "vp8", "vp9", "av1"}
BROWSER_AUDIO = {"aac", "mp3", "opus", "vorbis"}


@dataclass
class Cue:
    """One subtitle line. `target` is empty when no translation ran."""

    start: float
    end: float
    source: str
    target: str = ""


# --------------------------------------------------------------------------
# ffmpeg media prep
# --------------------------------------------------------------------------


def _cache_key(video: Path) -> str:
    """Identity of a source file, including its size and mtime.

    Editing a video therefore changes its key, which is what makes the cache
    correct -- and also what orphans the old entry: nothing else ever reclaims
    it, so a remuxed copy plus ~230 MB of PCM per hour of video accumulates per
    revision until the disk fills. `prune_cache` is that reclamation.
    """
    st = video.stat()
    raw = f"{video.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------
# cache management
# --------------------------------------------------------------------------

# Total bytes the cache may occupy. 0 disables pruning entirely.
CACHE_MAX_MB = float(os.environ.get("LT_CACHE_MAX", "4096"))

# The two subtrees that hang off a cache key. Everything else is a flat
# `<key>.<ext>` file sitting directly in CACHE_DIR.
_CACHE_DIRS = ("frames", "tts")


def _walk_bytes(path: Path) -> tuple[int, float]:
    """Total size and newest mtime of the regular files under `path`.

    Directories are skipped: their st_size is a filesystem implementation detail
    (64 or 96 bytes for a few bytes of name), not something unlinking reclaims,
    so counting them made small caches look larger than they were.
    Symlinks are skipped so a link out of the cache is never weighed or followed.
    """
    total = mtime = 0.0
    targets = [path] if path.is_file() else path.rglob("*")
    for child in targets:
        try:
            if child.is_symlink() or not child.is_file():
                continue
            st = child.stat()
        except OSError:
            continue  # raced with a prune, or unreadable: not worth failing over
        total += st.st_size
        mtime = max(mtime, st.st_mtime)
    return total, mtime


def cache_entries() -> dict[str, tuple[float, int]]:
    """Every cache key -> (newest mtime, total bytes).

    One key's footprint is spread over `<key>.f32`, `<key>.json`, `<key>.mp4`,
    `frames/<key>/`, and `tts/<key>/<voice>/`, so all of those have to be summed
    together or eviction would think a video is nearly free when it is the
    largest thing in the directory.
    """
    sizes: dict[str, int] = {}
    newest: dict[str, float] = {}

    def add(key: str, path: Path) -> None:
        if not key:
            return
        total, mtime = _walk_bytes(path)
        if total or mtime:
            sizes[key] = sizes.get(key, 0) + total
            newest[key] = max(newest.get(key, 0.0), mtime)

    if not CACHE_DIR.is_dir():
        return {}
    for path in CACHE_DIR.iterdir():
        if path.is_dir():
            if path.name in _CACHE_DIRS:
                for child in path.iterdir():
                    add(child.name, child)
        else:
            add(path.name.split(".")[0], path)
    return {key: (newest[key], sizes[key]) for key in sizes}


def _unlink_tree(path: Path) -> int:
    """Delete a file or a whole directory, returning the bytes reclaimed.
    Best-effort throughout: a cache we cannot delete is a nuisance, not a
    failure worth propagating into an open."""
    try:
        if path.is_dir() and not path.is_symlink():
            freed = sum(p.stat().st_size for p in path.rglob("*")
                        if p.is_file() and not p.is_symlink())
            shutil.rmtree(path, ignore_errors=True)
            return freed
        freed = path.lstat().st_size
        path.unlink(missing_ok=True)
        return freed
    except OSError:
        return 0


def remove_cache_key(key: str) -> int:
    """Drop everything belonging to one cache key. Returns bytes reclaimed."""
    if not CACHE_DIR.is_dir():
        return 0
    freed = 0
    for path in CACHE_DIR.iterdir():
        if path.name == key or (path.is_file() and path.name.split(".")[0] == key):
            freed += _unlink_tree(path)
    for sub in _CACHE_DIRS:
        freed += _unlink_tree(CACHE_DIR / sub / key)
    return freed


def prune_cache(protect: set[str] | None = None, max_mb: float | None = None) -> dict:
    """Evict least-recently-used keys until the cache fits its budget.

    `protect` holds the active session's key and is never evicted: its PCM may
    still be an open memmap and its remux may still be in flight. Deleting
    either would not fail loudly -- the open mapping survives an unlink -- so
    the damage would show up much later as missing cues.
    """
    budget = CACHE_MAX_MB if max_mb is None else max_mb
    entries = cache_entries()
    total = sum(size for _, size in entries.values())
    result = {"freed": 0, "evicted": [], "bytes": total, "budget": budget}
    if budget <= 0 or not entries:
        return result
    protect = protect or set()
    limit = budget * 1024 * 1024
    # Oldest first. mtime stands in for "last used": every file is written when
    # its key is created, so a video you rewatch often still ages out and is
    # re-demuxed on demand. Cheaper than tracking access, and the expensive
    # artefacts (TTS audio) are written fresh each session anyway.
    for key, (mtime, size) in sorted(entries.items(), key=lambda kv: kv[1][0]):
        if total <= limit:
            break
        if key in protect:
            continue
        freed = remove_cache_key(key)
        if freed or key in entries:
            result["evicted"].append(key)
        total -= size
        result["freed"] += freed
    result["bytes"] = total
    return result


def cache_status() -> dict:
    """What the cache is holding, for `make cache-status`."""
    entries = cache_entries()
    total = sum(size for _, size in entries.values())
    biggest = max(entries.items(), key=lambda kv: kv[1][1], default=None)
    return {
        "dir": str(CACHE_DIR),
        "keys": len(entries),
        "bytes": total,
        "budget_bytes": CACHE_MAX_MB * 1024 * 1024 if CACHE_MAX_MB > 0 else 0,
        "largest": None if biggest is None else {
            "key": biggest[0], "bytes": biggest[1][1]},
    }


def _run_ffmpeg(args: list[str], duration: float = 0.0,
                on_progress: Callable[[float], None] | None = None,
                timeout: float = 0.0) -> str:
    """Run ffmpeg, reporting fraction done from its own -progress lines."""
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    watchdog = None
    timed_out = False
    if timeout > 0:
        def _kill() -> None:
            nonlocal timed_out
            if proc.poll() is None:
                timed_out = True
                proc.kill()

        watchdog = threading.Timer(timeout, _kill)
        watchdog.daemon = True
        watchdog.start()
    log: list[str] = []
    try:
        for line in proc.stderr:
            if on_progress and duration > 0 and line.startswith("out_time_ms="):
                try:
                    micros = int(line.split("=", 1)[1] or 0)
                except ValueError:
                    continue
                on_progress(min(1.0, micros / 1_000_000 / duration))
                continue
            if len(log) < 10:
                log.append(line.rstrip())
            elif line.strip().startswith(("silence_", "Parsed", "[Parsed", "[silencedetect")):
                if len(log) >= 15:
                    log.pop(0)
                log.append(line.rstrip())
        proc.wait()
    finally:
        if watchdog:
            watchdog.cancel()
    if timed_out:
        raise TimeoutError(f"ffmpeg timed out after {timeout:g}s")
    if proc.returncode != 0:
        raise RuntimeError("".join(log[-12:]).strip() or "ffmpeg failed")
    return "\n".join(log)


def _ffmpeg_budget(duration: float) -> float:
    """Watchdog for a full-file ffmpeg pass.

    Audio demux and silence detection both read the whole file, so a real one
    needs minutes on a long video. Allow ten times the runtime plus a minute of
    slack for slow disks and a cold cache, and floor it so a file whose duration
    could not be probed still gets a bounded run instead of none.
    """
    return max(60.0, duration * 10.0 + 60.0) if duration > 0 else 300.0


def extract_pcm(video: Path, duration: float = 0.0,
                on_progress: Callable[[float], None] | None = None) -> Path:
    """Demux the audio track to mono 16k float32, cached by file identity."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / f"{_cache_key(video)}.f32"
    meta = out.with_suffix(".json")
    if out.exists() and meta.exists() and out.stat().st_size > 0:
        return out
    tmp = out.with_suffix(".f32.tmp")
    try:
        _run_ffmpeg(
            ["ffmpeg", "-v", "error", "-y", "-i", str(video),
             "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le",
             "-progress", "pipe:2", "-nostats", str(tmp)],
            duration, on_progress, _ffmpeg_budget(duration),
        )
        os.replace(tmp, out)
        meta.write_text(json.dumps({"source": str(video)}))
    finally:
        tmp.unlink(missing_ok=True)
    return out


def frame_jpeg(video: Path, t: float, root: Path) -> Path | None:
    """One JPEG at `t`, input-seeked so it stays fast in a long file.

    Cached by time, so a second hover on the same chapter is a file read. Returns
    None for audio-only input, which lets the caller draw a placeholder instead
    of a broken image.
    """
    key = int(round(max(0.0, t) * 1000))
    out = root / f"{key}.jpg"
    if out.is_file() and out.stat().st_size:
        return out
    # `-ss` before `-i` seeks by keyframe; without the frames limit ffmpeg would
    # decode to the end of the file.
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin",
         "-ss", f"{key / 1000:.3f}", "-i", str(video),
         "-frames:v", "1", "-q:v", "5", "-f", "mjpeg", "-"],
        capture_output=True, timeout=60,
    )
    if not proc.stdout:
        return None
    # The browser fetches these, and a half-written file decodes as noise.
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".jpg.tmp")
    try:
        tmp.write_bytes(proc.stdout)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def probe_codecs(video: Path) -> dict[str, str]:
    """First video/audio codec name per stream type, e.g. {"video": "hevc"}."""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name",
         "-of", "json", str(video)],
        capture_output=True, text=True, check=True,
    )
    codecs: dict[str, str] = {}
    for stream in json.loads(proc.stdout).get("streams", []):
        codecs.setdefault(stream.get("codec_type", ""), stream.get("codec_name", ""))
    return codecs


def _needs_conversion(video: Path, codecs: dict[str, str]) -> str | None:
    """Why this file can't be played as-is, or None if it can."""
    if video.suffix.lower() not in CONTAINER_OK:
        return "container"
    video_codec = codecs.get("video")
    if video_codec not in BROWSER_VIDEO:
        return f"video codec '{video_codec or 'none'}'"
    audio_codec = codecs.get("audio")
    if audio_codec is not None and audio_codec not in BROWSER_AUDIO:
        return f"audio codec '{audio_codec}'"
    return None


@lru_cache(maxsize=1)
def _video_encoder() -> str:
    """Hardware H.264 when the ffmpeg build has it, else libx264."""
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                          capture_output=True, text=True)
    return "h264_videotoolbox" if "h264_videotoolbox" in proc.stdout else "libx264"


def _duration(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return 0.0


class PlaybackPrep:
    """Produces a browser-playable mp4, in the background if it must transcode.

    Codec matters as much as container: an HEVC .mp4 looks playable by
    extension but Chromium refuses the streams, so the player just dies. We
    probe first and only re-encode what the browser can't already decode.
    """

    def __init__(self, source: Path):
        self.source = source
        self.output: Path | None = None
        self.error: str | None = None
        self.reason: str | None = None
        self.progress = 0.0
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._cancelled = threading.Event()
        self._proc: subprocess.Popen | None = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if os.environ.get("LT_REMUX", "1") == "0":
            return self._finish(self.source)
        try:
            codecs = probe_codecs(self.source)
            self.reason = _needs_conversion(self.source, codecs)
        except Exception as exc:
            self.error = f"could not probe streams: {exc}"
            self._ready.set()
            return

        if self.reason is None:
            return self._finish(self.source)

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache = CACHE_DIR / f"{_cache_key(self.source)}.mp4"
        if cache.exists() and cache.stat().st_size > 0 and self._cache_is_good(cache):
            return self._finish(cache)
        cache.unlink(missing_ok=True)

        self._thread = threading.Thread(target=self._run, args=(codecs, cache), daemon=True)
        self._thread.start()

    def cancel(self) -> None:
        """Abandon an in-flight conversion; safe to call at any point."""
        self._cancelled.set()
        proc = self._proc
        if proc and proc.poll() is None:
            proc.kill()

    def _finish(self, output: Path) -> None:
        self.output = output
        self._ready.set()

    def _cache_is_good(self, cache: Path) -> bool:
        """Never trust a cache written by an older ffmpeg invocation."""
        try:
            return _needs_conversion(cache, probe_codecs(cache)) is None
        except Exception:
            return False

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    def state(self) -> dict:
        return {
            "ready": self.ready,
            "error": self.error,
            "reason": self.reason,
            "progress": round(self.progress, 3),
            "converted": bool(self.output) and self.output != self.source,
        }

    # -- conversion --------------------------------------------------------

    def _run(self, codecs: dict[str, str], cache: Path) -> None:
        part = cache.with_name(cache.stem + ".part.mp4")
        log: list[str] = []
        try:
            duration = _duration(self.source)
            # stderr folds into stdout so one drained stream carries both the
            # -progress lines and the log. Keeping them separate would deadlock:
            # the loop below blocks on stdout while ffmpeg blocks writing a full
            # stderr pipe buffer, and neither side ever moves again.
            proc = subprocess.Popen(
                _convert_args(self.source, part, codecs),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            self._proc = proc
            for line in proc.stdout:
                if self._cancelled.is_set():
                    proc.kill()
                    break
                if line.startswith("out_time_ms=") and duration > 0:
                    try:
                        micros = int(line.split("=", 1)[1] or 0)
                    except ValueError:
                        continue
                    self.progress = min(1.0, micros / 1_000_000 / duration)
                    continue
                if len(log) < 10:
                    log.append(line.rstrip())
                elif len(log) >= 15:
                    pass  # drop noisy lines
                else:
                    log.append(line.rstrip())
            proc.wait()
            if self._cancelled.is_set():
                part.unlink(missing_ok=True)
                return
            if proc.returncode != 0:
                raise RuntimeError(("".join(log[-12:]) or "ffmpeg failed").strip()[-400:])
            part.replace(cache)
            self.progress = 1.0
            self.output = cache
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            part.unlink(missing_ok=True)
        finally:
            self._proc = None
            self._ready.set()


def _convert_args(video: Path, out: Path, codecs: dict[str, str]) -> list[str]:
    args = ["ffmpeg", "-v", "error", "-y", "-i", str(video),
            "-map", "0:v:0", "-map", "0:a:0?", "-sn", "-dn"]
    if codecs.get("video") in BROWSER_VIDEO:
        args += ["-c:v", "copy"]
    elif _video_encoder() == "h264_videotoolbox":
        # ponytail: bitrate-capped hardware encode, no quality tuning.
        # Swap to libx264 -crf if a file comes out visibly soft.
        # -g 48: a short GOP so scrubbing only decodes ~2s back to a keyframe.
        args += ["-c:v", "h264_videotoolbox", "-b:v", "8M", "-g", "48"]
    else:
        args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                 "-g", "48", "-keyint_min", "48", "-sc_threshold", "0"]
    audio = codecs.get("audio")
    if audio is None:
        pass
    elif audio in BROWSER_AUDIO:
        args += ["-c:a", "copy"]
    else:
        args += ["-c:a", "aac", "-b:a", "192k"]
    return args + ["-movflags", "+faststart", "-progress", "pipe:1", "-nostats", str(out)]


_SILENCE = re.compile(r"silence_(start|end):\s*(-?[\d.]+)")


def detect_silences(video: Path, duration: float = 0.0,
                    on_progress: Callable[[float], None] | None = None) -> list[float]:
    """Midpoints of silence regions, used to avoid cutting mid-word."""
    stderr = _run_ffmpeg(
        ["ffmpeg", "-v", "info", "-i", str(video),
         "-af", "silencedetect=n=-35dB:d=0.4", "-f", "null",
         "-progress", "pipe:2", "-nostats", "-"],
        duration, on_progress, _ffmpeg_budget(duration),
    )
    starts: list[float] = []
    mids: list[float] = []
    for kind, value in _SILENCE.findall(stderr):
        t = float(value)
        if t < 0:
            continue
        if kind == "start":
            starts.append(t)
        elif starts:
            mids.append((starts.pop(0) + t) / 2.0)
    return mids


def plan_chunks(
    duration: float,
    silences: list[float],
    target: float = CHUNK_TARGET,
    max_len: float = CHUNK_MAX,
    snap: float = SILENCE_SNAP,
) -> list[tuple[float, float]]:
    """Contiguous [t0, t1) chunks of at most `max_len`, edges snapped to silence."""
    points = sorted(silences)
    chunks: list[tuple[float, float]] = []
    start = 0.0
    while start < duration - 0.05:
        if duration - start <= max_len:
            chunks.append((start, duration))
            break
        target_end = start + target
        end = _snap(target_end, points, snap)
        if not (start + 1.0 < end <= start + max_len):
            end = min(target_end, duration)
        chunks.append((start, end))
        start = end
    return chunks


def _snap(t: float, points: list[float], tol: float) -> float:
    best, best_d = t, tol
    for p in points:
        d = abs(p - t)
        if d <= best_d:
            best, best_d = p, d
    return best


# --------------------------------------------------------------------------
# subtitle reflow: one cue = max 2 lines on video
# --------------------------------------------------------------------------

SUB_LINE_CHARS = 42  # per line, incl. CJK chars
# ponytail: 80 not 84 — halves balance at ~40, so a word on the seam can't
# push either line past ~42 into a wrapped 3rd line.
SUB_MAX_CHARS = 80


def _greedy(text: str) -> list[str]:
    """Fewest pieces of ≤ SUB_MAX_CHARS, preferring word boundaries."""
    text = " ".join(text.split())
    if not text:
        return []
    if " " not in text:  # CJK / one long word: hard cut
        return [text[i:i + SUB_MAX_CHARS] for i in range(0, len(text), SUB_MAX_CHARS)]
    pieces, cur_len, cur = [], 0, []
    for w in text.split(" "):
        while len(w) > SUB_MAX_CHARS:  # pathological word: hard cut it
            if cur:
                pieces.append(" ".join(cur))
                cur, cur_len = [], 0
            pieces.append(w[:SUB_MAX_CHARS])
            w = w[SUB_MAX_CHARS:]
        add = len(w) + (1 if cur else 0)
        if cur and cur_len + add > SUB_MAX_CHARS:
            pieces.append(" ".join(cur))
            cur, cur_len = [w], len(w)
        else:
            cur.append(w)
            cur_len += add
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def _slice_like(text: str, sizes: list[int]) -> list[str]:
    """Cut `text` into len(sizes) pieces ∝ sizes, snapping to word edges."""
    text = " ".join(text.split())
    total = sum(sizes)
    if not text or not total:
        return [""] * len(sizes)
    bounds = []
    pos = 0.0
    for s in sizes[:-1]:
        pos += s
        bounds.append(int(round(pos / total * len(text))))
    pieces, prev = [], 0
    for b in bounds:
        b = max(prev + 1, min(len(text) - 1, b)) if prev + 1 < len(text) else len(text)
        snap = text.rfind(" ", prev + 1, b + 11)  # nearest space, slight lookahead
        cut = snap if snap > prev else b
        pieces.append(text[prev:cut].strip())
        prev = cut
    pieces.append(text[prev:].strip())
    return pieces


def _balance(text: str) -> str:
    """One `\n` near the middle so the overlay renders as 2 balanced lines."""
    if len(text) <= SUB_LINE_CHARS or "\n" in text:
        return text
    mid = len(text) // 2
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    if spaces:
        i = min(spaces, key=lambda s: (abs(s - mid), s))
        return text[:i] + "\n" + text[i + 1:]
    return text[:mid] + "\n" + text[mid:]


def reflow_cues(cues: list[Cue]) -> list[Cue]:
    """Split long cues so every cue fits 1-2 lines; time split ∝ text length."""
    out: list[Cue] = []
    for cue in cues:
        src = _greedy(cue.source)
        tgt = _greedy(cue.target) if cue.target else []
        if len(src) <= 1 and len(tgt) <= 1:
            cue.source = _balance(cue.source)
            if cue.target:
                cue.target = _balance(cue.target)
            out.append(cue)
            continue
        # Boundaries follow the longer side; the shorter side is sliced ∝.
        if len(tgt) > len(src):
            sizes = [len(p) for p in tgt]
            src = _slice_like(cue.source, sizes)
        else:
            sizes = [len(p) for p in src]
            tgt = _slice_like(cue.target, sizes) if cue.target else [""] * len(src)
        weights = [max(1, len(s) + len(t)) for s, t in zip(src, tgt)]
        span, t = cue.end - cue.start, cue.start
        total = sum(weights)
        for i, (s, tg, w) in enumerate(zip(src, tgt, weights)):
            end = cue.end if i == len(src) - 1 else t + span * w / total
            out.append(Cue(t, end, _balance(s), _balance(tg)))
            t = end
    return out


class AudioSource:
    """Random-access float32 mono audio."""

    def __init__(self, pcm_path: Path):
        self.data = np.memmap(pcm_path, dtype="<f4", mode="r")

    @property
    def duration(self) -> float:
        return len(self.data) / SAMPLE_RATE

    def slice(self, t0: float, t1: float) -> np.ndarray:
        a = max(0, int(t0 * SAMPLE_RATE))
        b = min(len(self.data), int(t1 * SAMPLE_RATE))
        arr = self.data[a:b]
        return np.ascontiguousarray(arr, dtype=np.float32)


def build_media(
    video: Path,
    on_progress: Callable[[str, float], None] | None = None,
) -> tuple[AudioSource, float, list[tuple[float, float]]]:
    """Extract audio + plan chunks, reporting ("audio"|"silence", fraction)."""
    report = on_progress or (lambda stage, frac: None)
    duration = _duration(video)
    pcm = extract_pcm(video, duration, lambda f: report("audio", f))
    report("audio", 1.0)  # a cache hit jumps straight here
    source = AudioSource(pcm)
    duration = source.duration
    silences = detect_silences(video, duration, lambda f: report("silence", f))
    return source, duration, plan_chunks(duration, silences)


# --------------------------------------------------------------------------
# look-ahead scheduler
# --------------------------------------------------------------------------


class LookaheadScheduler:
    """Transcribes forward from the playhead, then back-fills behind it.

    A seek moves `next_idx` to the target, so transcription resumes there and
    runs to the end before sweeping up chunks skipped over (e.g. seek to 10:00:
    do 10:00→finish, then 0:00→10:00). Results are cached by chunk index, so a
    backward seek re-serves them instantly.

    Once the user selects a model, transcription runs eagerly: the worker
    sweeps the whole file as fast as the GPU allows, so it is always ahead of or
    past the playhead. `lookahead` is only the threshold the client uses to
    decide it has enough transcript to colour the playhead indicator -- it does
    not gate the worker.
    """

    # A chunk that fails deterministically (corrupt audio, an unrecoverable OOM)
    # must not be retried forever: _pick() only skips chunks already in `cache`,
    # so without this the same index is returned on every pass, spinning at 1Hz
    # and re-taking the ASR lock each time so the synthesiser never runs.
    _TRIES = 3

    def __init__(
        self,
        chunks: list[tuple[float, float]],
        run_chunk,
        lookahead: float = LOOKAHEAD,
        on_cues=None,
        poll: float = 0.2,
    ):
        self.chunks = list(chunks)
        self.run_chunk = run_chunk
        self.lookahead = lookahead
        self.on_cues = on_cues or (lambda idx, cues: None)
        self.poll = poll

        self.cache: dict[int, list[Cue]] = {}
        self.next_idx = 0
        self.playhead = 0.0
        self.error: str | None = None
        self.warming = bool(self.chunks)
        self.failed: set[int] = set()

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._started = False
        self._tries: dict[int, int] = {}
        self._thread = threading.Thread(target=self._loop, daemon=True)

    @property
    def started(self) -> bool:
        return self._started

    def start(self) -> None:
        """Start once, after the user has selected a transcription model."""
        with self._lock:
            if self._started or self._stop.is_set():
                return
            self._started = True
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            started = self._started
        if started:
            self._thread.join(timeout=5.0)

    def set_playhead(self, t: float) -> None:
        with self._lock:
            self.playhead = t
            idx = self._index_at(t)
            if idx is not None:
                self.next_idx = idx

    def state(self) -> dict:
        with self._lock:
            until = self._transcribed_until()
            done = len(self.cache)
            return {
                "playhead": round(self.playhead, 2),
                "transcribed_until": round(until, 2),
                "ahead": round(until - self.playhead, 2),
                "lookahead": self.lookahead,
                "chunks_done": done,
                "chunks_total": len(self.chunks),
                "cached": sorted(self.cache),
                "failed": sorted(self.failed),
                "started": self._started,
                "finished": self._started and done >= len(self.chunks),
                "error": self.error,
                "warming": self._started and self.warming and done == 0 and self.error is None,
            }

    def all_cues(self) -> list[Cue]:
        with self._lock:
            out: list[Cue] = []
            for idx in sorted(self.cache):
                out.extend(self.cache[idx])
        return sorted(out, key=lambda c: c.start)

    # -- internals ---------------------------------------------------------

    def _index_at(self, t: float) -> int | None:
        for i, (a, b) in enumerate(self.chunks):
            if a <= t < b:
                return i
        return None

    def _transcribed_until(self) -> float:
        """End of the contiguous transcribed run containing the playhead."""
        idx = self._index_at(self.playhead)
        if idx is None:
            return self.chunks[-1][1] if self.chunks else 0.0
        j = idx
        while j in self.cache:
            j += 1
        return self.chunks[j - 1][1] if j > idx else self.chunks[idx][0]

    def _pick(self) -> int | None:
        """Next chunk to run: forward from the playhead, then anything behind.

        Forward first so a seek's target streams immediately; only once there's
        nothing left ahead do we sweep up chunks skipped by earlier seeks.
        """
        with self._lock:
            idx = self.next_idx
            while idx < len(self.chunks) and idx in self.cache:
                idx += 1
            self.next_idx = idx
            if idx < len(self.chunks):
                return idx
            for i, _ in enumerate(self.chunks):
                if i not in self.cache:
                    return i
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            idx = self._pick()
            if idx is None:
                self._stop.wait(self.poll)
                continue

            t0, t1 = self.chunks[idx]
            try:
                cues = reflow_cues(self.run_chunk(idx, t0, t1))
            except Exception as exc:  # keep the worker alive; surface to the UI
                self.warming = False
                with self._lock:
                    self._tries[idx] = self._tries.get(idx, 0) + 1
                    give_up = self._tries[idx] >= self._TRIES
                    self.error = f"chunk {idx}: {type(exc).__name__}: {exc}"
                    if give_up:
                        # Cache it empty so _pick() moves on and the session can
                        # still reach "finished". `failed` keeps the gap visible:
                        # the cue really is missing, it just isn't a 1Hz spin.
                        self.cache[idx] = []
                        self.failed.add(idx)
                        self._tries.pop(idx, None)
                self._stop.wait(0.2 if give_up else 1.0)
                continue

            self.warming = False
            with self._lock:
                self._tries.pop(idx, None)
                self.cache[idx] = cues
                # Only clear the message while nothing has been given up on —
                # otherwise the next successful chunk erases the warning that a
                # chunk of this video was skipped.
                if not self.failed:
                    self.error = None
                if self.next_idx == idx:
                    self.next_idx = idx + 1
            try:
                self.on_cues(idx, cues)
            except Exception:
                pass


# --------------------------------------------------------------------------
# read-along TTS
# --------------------------------------------------------------------------

TTS_PEAK = 0.95  # normalise so every cue lands at a consistent loudness
TTS_MAX_SPEED = 1.6


def write_wav(path: Path, audio, sample_rate: int) -> None:
    """Mono float32 -> 16-bit PCM wav, written atomically.

    The browser polls for these files, so a half-written one would decode as
    noise. Write beside the target and rename.
    """
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if 0.01 < peak < 1.0:  # leave silence alone, don't amplify hiss
        pcm = (np.clip(audio / peak * TTS_PEAK, -1.0, 1.0) * 32767.0).astype("<i2")

    tmp = path.with_suffix(".wav.tmp")
    with wave.open(str(tmp), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes(pcm.tobytes())
    os.replace(tmp, path)


class TTSSynthesizer:
    """Speaks cues ahead of the playhead into the same cache an export would read.

    Kokoro runs ~12x realtime, so the ten seconds of runway the ASR scheduler
    already keeps is plenty: a cue is on disk long before the playhead reaches
    it. Cues are keyed by start time, so a re-broadcast (a rewind, a duplicate
    chunk) is free and a resumed session reuses the cache.
    """

    # Same reason the scheduler caps chunk retries: a cue that always throws
    # must not spin this worker, which would stall every later cue behind it.
    _TRIES = 3

    def __init__(self, speak, sample_rate: int, root: Path, voice: str,
                 enabled: bool = False):
        self.speak = speak
        self.sample_rate = sample_rate
        self.root = Path(root)
        self.voice = voice
        self.enabled = enabled

        self.cues: dict[int, Cue] = {}
        self.claimed: set[int] = set()  # queued or written: dedup set
        self.written = 0                # wavs actually on disk
        self.error: str | None = None
        self._retries: dict[int, int] = {}
        self._queue: queue.Queue[Cue | None] = queue.Queue()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="tts")

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        # Always start: `enabled` gates what work arrives, not the thread
        # itself, so toggling read-along on later needs no restart dance.
        self._thread.start()

    def set_voice(self, voice: str) -> None:
        """Switch voice mid-session. Each voice caches under its own directory,
        so switching back replays instantly instead of re-synthesising."""
        with self._lock:
            if voice == self.voice:
                return
            self.voice = voice
            self.claimed.clear()
            # A cue that exhausted its retries under the old voice gets a fresh
            # budget under the new one.
            self._retries.clear()
            # `written` is scoped to the cache directory, and that's what the
            # browser fetches from, so it restarts with the voice.
            self.written = 0
            pending = list(self.cues.values())
        self.submit(pending)  # re-speak everything under the new voice

    def stop(self) -> None:
        self._stop.set()
        for _ in range(64):  # bounded: a drain in flight finishes on its own
            if self._queue.empty():
                break
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    # -- work --------------------------------------------------------------

    def submit(self, cues: list[Cue]) -> None:
        """Queue whatever hasn't been claimed yet. Cues with nothing speakable
        are claimed too, so they aren't reconsidered on every re-broadcast."""
        if not self.enabled or self._stop.is_set():
            return
        for cue in cues:
            key = self._key(cue)
            with self._lock:
                if key in self.claimed:
                    continue
                self.claimed.add(key)
                self.cues[key] = cue
            self._queue.put(cue)

    def _dir(self) -> Path:
        return self.root / self.voice

    def path_for(self, start: float) -> Path | None:
        path = self._dir() / f"{self._key(start)}.wav"
        return path if path.is_file() else None

    def state(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "ready": self.written > 0,
                "voice": self.voice,
                # Counts finished wavs, not claimed cues: the browser uses this
                # to decide when to look for more audio.
                "spoken": self.written,
                "queued": self._queue.qsize(),
                "error": self.error,
            }

    # -- internals ---------------------------------------------------------

    def _key(self, cue) -> int:
        return int(round((cue.start if hasattr(cue, "start") else cue) * 1000))

    def _one(self, cue: Cue) -> None:
        text = cue.target or cue.source
        audio = self.speak(text)
        if audio is None:
            return
        # A cue shorter than the line it holds would cut the audio off mid-word.
        # One retry at a higher speed, then accept the overlap: at 10s of runway
        # the second pass is free, and chopping audio is worse than a little
        # bleed into the next cue.
        span = max(0.05, cue.end - cue.start)
        if audio.size / self.sample_rate > span:
            faster = self.speak(text, speed=min(TTS_MAX_SPEED, audio.size / self.sample_rate / span))
            if faster is not None:
                audio = faster
        out = self._dir()
        out.mkdir(parents=True, exist_ok=True)
        write_wav(out / f"{self._key(cue)}.wav", audio, self.sample_rate)
        with self._lock:
            self.written += 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                cue = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if cue is not None:
                    self._one(cue)
            except Exception as exc:  # a bad cue must not kill the worker
                with self._lock:
                    self.error = f"{type(exc).__name__}: {exc}"
                    key = self._key(cue)
                    tries = self._retries.get(key, 0) + 1
                    self._retries[key] = tries
                    again = tries < self._TRIES
                # Nothing re-submits a cue once its chunk is cached, so a throw
                # here loses the line's audio for the rest of the session. Put
                # it back once or twice; after that it is a bad cue, not a
                # transient one, and spinning on it would starve every other cue.
                if again:
                    self._queue.put(cue)
            else:
                if cue is not None:
                    with self._lock:
                        self._retries.pop(self._key(cue), None)
            finally:
                self._queue.task_done()


# --------------------------------------------------------------------------
# chapters: a local LLM names the topic every so often
# --------------------------------------------------------------------------

# Transcript handed to the LLM per call. The window is only how much context one
# call gets — the model picks the cuts inside it. Aim is the sweet spot; the
# clamps matter once you retune it, keeping a short video from getting a chapter
# per eight seconds and a long one from getting forty meandering titles.
CHAPTER_AIM = float(os.environ.get("LT_CHAPTER_AIM", "300"))
CHAPTER_MIN = float(os.environ.get("LT_CHAPTER_MIN", "180"))
CHAPTER_MAX = float(os.environ.get("LT_CHAPTER_MAX", "480"))
# Prompt backstop, not a knob. A window of speech is ~7k characters, so this
# only bites if LT_CHAPTER_AIM is set absurdly high.
CHAPTER_CHARS = 24000


def chapter_window(duration: float, aim: float = CHAPTER_AIM,
                   lo: float = CHAPTER_MIN, hi: float = CHAPTER_MAX) -> float:
    """Seconds of transcript per LLM call, derived from the video's length.

    Rounded up to a whole number of windows so the windows tile the video with no
    remainder, which is what keeps a cut from landing on a fractional edge.
    """
    if duration <= 0:
        return aim
    return max(lo, min(hi, duration / max(1, math.ceil(duration / aim))))


def chapter_script(cues: list[Cue]) -> str:
    """Cues -> one '[mm:ss] line' per cue, for the model to read.

    The stamps are what it quotes back as a chapter start, so they have to be
    relative to the window, not to the video.
    """
    lines = []
    for cue in cues:
        text = " ".join((cue.target or cue.source).split())
        if text:
            lines.append(f"[{_stamp(cue.start)}] {text}")
    return "\n".join(lines)


def _stamp(t: float) -> str:
    m, s = divmod(max(0.0, t), 60.0)
    return f"{int(m):02d}:{s:04.1f}"


class Chapterer:
    """Names a topic once per window of transcript, off the request thread.

    Cues are bucketed into fixed windows and each one is summarised as soon as it
    is fully transcribed, so a chapter exists ~a window after you watch it rather
    than when the video ends. Windows are taken lowest-index-first, so the
    backfill sweep after a seek fills in the chapters the seek skipped over.
    """

    # Give up on a window rather than retry it forever: the chapter model being
    # unloadable is a reason to stop, not a reason to spin a worker forever.
    _TRIES = 3

    def __init__(self, summarize, every: float, is_finished=lambda: False,
                 enabled: bool = True):
        self.summarize = summarize
        self.every = every
        self.is_finished = is_finished
        self.enabled = enabled

        self.chapters: list[dict] = []
        self.error: str | None = None
        self._windows: dict[int, list[Cue]] = {}
        self._done: set[int] = set()
        self._tries: dict[int, int] = {}
        self._prev: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="chapters")

    def start(self) -> None:
        # Always start, like the synthesiser: `enabled` gates the work arriving,
        # not the thread, so nothing has to be re-plumbed to turn it on later.
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def submit(self, cues: list[Cue]) -> None:
        if not self.enabled or self._stop.is_set():
            return
        with self._lock:
            for cue in cues:
                self._windows.setdefault(int(cue.start // self.every), []).append(cue)

    def state(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "every": self.every,
                "chapters": list(self.chapters),
                "error": self.error,
            }

    # -- internals ---------------------------------------------------------

    def _ready(self, final: bool = False) -> int | None:
        """Lowest window worth summarising, or None.

        A window is done-transcribing once its cues run past its end, because
        transcription is contiguous in time. `final` ignores that and takes
        whatever is left, so the trailing partial window still gets a chapter
        once there is no more transcript coming.
        """
        with self._lock:
            for idx in sorted(self._windows):
                if idx in self._done:
                    continue
                cues = self._windows[idx]
                if final or max(c.end for c in cues) >= (idx + 1) * self.every:
                    return idx
        return None

    def _one(self, idx: int) -> None:
        with self._lock:
            cues = sorted(self._windows[idx], key=lambda c: c.start)
            prev = self._prev
        base = idx * self.every
        found = self.summarize(chapter_script(cues)[:CHAPTER_CHARS], prev)

        # The model may point a cut anywhere in the window, so clamp it to the
        # transcript actually in hand; two cuts can land on the same instant.
        span = max(0.0, cues[-1].end - base)
        out = [{"start": base + min(c["start"], span), "title": c["title"]}
               for c in sorted(found, key=lambda c: c["start"])]
        if not out:
            out = [{"start": base, "title": prev or "Continued"}]
        kept = [out[0]]
        for chapter in out[1:]:
            if chapter["start"] > kept[-1]["start"]:
                kept.append(chapter)
        out = kept
        # The window edge is always a real boundary, so the window opens with a
        # chapter even if the model started its first one on a later line.
        out[0]["start"] = base

        with self._lock:
            self._done.add(idx)
            self._tries.pop(idx, None)
            self._prev = out[-1]["title"]
            self.chapters.extend(out)
            self.chapters.sort(key=lambda c: c["start"])

    def _loop(self) -> None:
        while not self._stop.is_set():
            idx = self._ready()
            if idx is None and self.is_finished():
                idx = self._ready(final=True)
            if idx is None:
                self._stop.wait(0.2)
                continue
            try:
                self._one(idx)
            except Exception as exc:
                with self._lock:
                    self._tries[idx] = self._tries.get(idx, 0) + 1
                    give_up = self._tries[idx] >= self._TRIES
                    self.error = f"chapter {idx}: {type(exc).__name__}: {exc}"
                    if give_up:
                        self._done.add(idx)
                self._stop.wait(2.0)
            else:
                with self._lock:
                    self.error = None


if __name__ == "__main__":
    # `python pipeline.py` reports what the cache is holding. Everything above
    # is imported, never run -- this is the only reason the module is a script.
    _info = cache_status()
    _mb = 1 << 20
    print(f"{_info['dir']}: {_info['keys']} key(s), {_info['bytes'] / _mb:.0f} MB")
    if _info["budget_bytes"]:
        print(f"  budget {_info['budget_bytes'] / _mb:.0f} MB")
    if _info["largest"]:
        print(f"  largest {_info['largest']['key']}: "
              f"{_info['largest']['bytes'] / _mb:.0f} MB")
