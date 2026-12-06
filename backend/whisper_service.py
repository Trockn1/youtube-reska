from __future__ import annotations

import glob
import importlib
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Callable, Optional

from .models import TranscriptCue, WordTiming

_MODEL_LOCK = threading.Lock()
_GPU_LOCK = threading.Lock()  # one GPU transcription at a time keeps VRAM usage predictable
_LOADED_MODELS: dict[str, object] = {}
_DEVICE_STATE: dict[str, object] = {"device": None, "error": None}

GPU_DEFAULT_MODEL = "large-v3-turbo"
CPU_DEFAULT_MODEL = "small"


def is_whisper_available() -> bool:
    try:
        importlib.import_module("faster_whisper")
        return True
    except Exception:
        return False


def _register_cuda_dlls() -> None:
    """Expose pip-installed NVIDIA cuBLAS / cuDNN DLLs (nvidia-cublas-cu12, nvidia-cudnn-cu12) on Windows."""
    if os.name != "nt":
        return
    roots = {Path(p) for p in sys.path if p and p.endswith("site-packages")}
    roots.add(Path(sys.prefix) / "Lib" / "site-packages")
    for root in roots:
        for bin_dir in glob.glob(str(root / "nvidia" / "*" / "bin")):
            try:
                os.add_dll_directory(bin_dir)
            except Exception:
                pass
            if bin_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


def whisper_device() -> str:
    """'cuda' when an NVIDIA GPU with working cuBLAS/cuDNN is available, else 'cpu' (cached)."""
    dev = _DEVICE_STATE.get("device")
    if dev:
        return str(dev)
    if os.environ.get("CLIPPULSE_WHISPER_DEVICE", "").strip().lower() == "cpu":
        _DEVICE_STATE["device"] = "cpu"
        return "cpu"
    device = "cpu"
    try:
        _register_cuda_dlls()
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            device = "cuda"
    except Exception as exc:
        _DEVICE_STATE["error"] = str(exc)
    _DEVICE_STATE["device"] = device
    return device


def resolve_model_size(model_size: Optional[str]) -> str:
    """'auto' / empty -> best model for the hardware (GPU: large-v3-turbo, CPU: small)."""
    size = (model_size or "").strip()
    env = os.environ.get("CLIPPULSE_WHISPER_MODEL", "").strip()
    if size in ("", "auto"):
        if env:
            return env
        return GPU_DEFAULT_MODEL if whisper_device() == "cuda" else CPU_DEFAULT_MODEL
    return size


def whisper_info() -> dict:
    dev = whisper_device() if is_whisper_available() else "none"
    return {
        "available": is_whisper_available(),
        "device": dev,
        "default_model": resolve_model_size("auto") if dev != "none" else None,
        "error": _DEVICE_STATE.get("error"),
    }


class _BatchedModel:
    """Batched GPU pipeline (several x faster on long audio) with the plain WhisperModel API."""

    def __init__(self, model) -> None:
        from faster_whisper import BatchedInferencePipeline

        self.model = model
        self.pipe = BatchedInferencePipeline(model=model)

    def transcribe(self, audio, **kwargs):
        kwargs.setdefault("batch_size", 16)
        kwargs.pop("condition_on_previous_text", None)
        return self.pipe.transcribe(audio, **kwargs)


def _get_whisper_model(model_size: str):
    from faster_whisper import WhisperModel

    with _MODEL_LOCK:
        cached = _LOADED_MODELS.get(model_size)
        if cached is not None:
            return cached

        model = None
        if whisper_device() == "cuda":
            try:
                model = _BatchedModel(WhisperModel(model_size, device="cuda", compute_type="float16"))
            except Exception as exc:
                # Missing cuDNN/cuBLAS or out of VRAM -> permanently fall back to CPU for this process
                _DEVICE_STATE["device"] = "cpu"
                _DEVICE_STATE["error"] = f"CUDA недоступна для Whisper: {exc}"
                model = None
        if model is None:
            threads = max(4, min(16, (os.cpu_count() or 8)))
            model = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=threads)
        _LOADED_MODELS[model_size] = model
        return model


def _transcribe_kwargs(model, language: Optional[str]) -> dict:
    kw: dict = {
        "language": language,
        "vad_filter": True,
        "word_timestamps": True,
        "beam_size": 1,
    }
    if not isinstance(model, _BatchedModel):
        # Prevents the classic long-audio hallucination loops
        kw["condition_on_previous_text"] = False
    return kw


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _group_words_to_cues(words, max_words: int = 7, max_dur: float = 3.8) -> list[TranscriptCue]:
    cues: list[TranscriptCue] = []
    buf: list[WordTiming] = []
    start_t: Optional[float] = None
    end_t: float = 0.0

    for w in words:
        raw = getattr(w, "word", "") or ""
        txt = raw.strip()
        if not txt:
            continue
        ws = round(float(getattr(w, "start", 0.0) or 0.0), 3)
        we = round(max(ws + 0.08, float(getattr(w, "end", ws + 0.2) or (ws + 0.2))), 3)
        # Whisper emits word pieces like "-таки" / "-то" without a leading space: glue them to the
        # previous word so captions read "Все-таки", not "Все -таки".
        if not raw[:1].isspace() and txt[:1] in "-'’" and (buf or cues):
            target_cue = None if buf else cues[-1]
            prev = buf[-1] if buf else (target_cue.words[-1] if target_cue and target_cue.words else None)
            if prev is not None:
                prev.word = prev.word + txt
                prev.end = max(prev.end, we)
                if buf:
                    end_t = max(end_t, we)
                elif target_cue is not None:
                    target_cue.text = " ".join(item.word for item in target_cue.words)
                    target_cue.end = round(max(target_cue.end, we), 3)
                continue
        if start_t is None:
            start_t = ws
        buf.append(WordTiming(start=ws, end=we, word=txt))
        end_t = max(end_t, we)

        ends_sentence = txt.endswith((".", "!", "?", "…"))
        if len(buf) >= max_words or (end_t - start_t) >= max_dur or ends_sentence:
            cues.append(
                TranscriptCue(
                    start=round(start_t, 3),
                    end=round(max(end_t, start_t + 0.25), 3),
                    text=" ".join(item.word for item in buf),
                    words=list(buf),
                )
            )
            buf = []
            start_t = None

    if buf and start_t is not None:
        cues.append(
            TranscriptCue(
                start=round(start_t, 3),
                end=round(max(end_t, start_t + 0.25), 3),
                text=" ".join(item.word for item in buf),
                words=list(buf),
            )
        )
    return cues


def transcribe_media(
    media_path: Path,
    model_size: Optional[str] = "auto",
    language: Optional[str] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[str, list[TranscriptCue]]:
    """Transcribe local audio/video file via faster-whisper into TranscriptCue list with word timings."""
    if not is_whisper_available():
        raise RuntimeError("Пакет faster-whisper не установлен. Выполните: pip install faster-whisper")

    model_size = resolve_model_size(model_size)
    if progress_cb:
        progress_cb(32, f"Загрузка модели Whisper ({model_size}, {whisper_device().upper()})...")

    model = _get_whisper_model(model_size)

    if progress_cb:
        progress_cb(40, "Распознавание речи с пословными таймкодами (Whisper)...")

    lang_arg = (language or "").strip() or None
    gpu = isinstance(model, _BatchedModel)
    if gpu:
        _GPU_LOCK.acquire()
    try:
        return _run_transcription(model, media_path, lang_arg, progress_cb, cancel_event)
    finally:
        if gpu:
            _GPU_LOCK.release()


def _run_transcription(
    model,
    media_path: Path,
    lang_arg: Optional[str],
    progress_cb: Optional[Callable[[int, str], None]],
    cancel_event: Optional[threading.Event],
) -> tuple[str, list[TranscriptCue]]:
    segments_iter, info = model.transcribe(str(media_path), **_transcribe_kwargs(model, lang_arg))

    total_dur = float(getattr(info, "duration", 0.0) or 0.0)
    detected_lang = str(getattr(info, "language", "") or lang_arg or "auto")

    cues: list[TranscriptCue] = []
    for seg in segments_iter:
        if cancel_event is not None and cancel_event.is_set():
            break
        words = getattr(seg, "words", None)
        if words:
            cues.extend(_group_words_to_cues(words))
        else:
            txt = (getattr(seg, "text", "") or "").strip()
            if txt:
                cues.append(
                    TranscriptCue(
                        start=round(float(seg.start), 3),
                        end=round(max(float(seg.end), float(seg.start) + 0.25), 3),
                        text=txt,
                    )
                )
        if progress_cb and total_dur > 0:
            frac = min(1.0, max(0.0, float(seg.end) / total_dur))
            pct = int(40 + frac * 50)
            progress_cb(pct, f"Распознавание речи ({int(frac * 100)}%)...")

    return detected_lang, cues


def transcribe_clip_segments(
    clip_entries: list[tuple[Path, float, float, float]],
    ffmpeg_exe: str,
    model_size: Optional[str] = "auto",
    language: Optional[str] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[str, list[TranscriptCue]]:
    """
    Ultra-fast clip-only Whisper transcription for videos of ANY length (even 3h+ streams).
    Each entry is (media_path, local_start, local_end, orig_timeline_start).
    Extracts tiny 16 kHz mono WAV slices via FFmpeg and shifts all cue/word timestamps back
    onto the original video timeline so Shorts get 100% synced word-level karaoke captions in ~3s/clip.
    """
    if not clip_entries or not is_whisper_available():
        return "auto", []

    model = _get_whisper_model(resolve_model_size(model_size))
    lang_arg = (language or "").strip() or None
    detected_lang = lang_arg or "auto"
    all_cues: list[TranscriptCue] = []
    seen_ranges: set[tuple[str, int, int]] = set()

    with tempfile.TemporaryDirectory(prefix="clippulse_wseg_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        total = len(clip_entries)
        for idx, (media_path, loc_s, loc_e, orig_s) in enumerate(clip_entries):
            if cancel_event is not None and cancel_event.is_set():
                break
            dur = max(0.3, float(loc_e) - float(loc_s))
            dedup_key = (str(media_path), int(round(loc_s * 10)), int(round(loc_e * 10)))
            if dedup_key in seen_ranges:
                continue
            seen_ranges.add(dedup_key)

            wav_path = tmp_root / f"seg_{idx}.wav"
            cmd = [
                ffmpeg_exe,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-ss",
                f"{max(0.0, float(loc_s)):.3f}",
                "-t",
                f"{dur:.3f}",
                "-i",
                str(media_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                str(wav_path),
            ]
            try:
                proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25)
                if proc.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size < 512:
                    continue
            except Exception:
                continue

            if progress_cb:
                progress_cb(
                    int(35 + ((idx + 0.2) / max(1, total)) * 6),
                    f"Быстрые субтитры Whisper для клипа {idx + 1}/{total}...",
                )

            try:
                with _GPU_LOCK if isinstance(model, _BatchedModel) else _NullCtx():
                    segments_iter, info = model.transcribe(str(wav_path), **_transcribe_kwargs(model, lang_arg))
                    segments_list = list(segments_iter)
                if detected_lang == "auto" and getattr(info, "language", None):
                    detected_lang = str(info.language)
                offset = float(orig_s)
                for seg in segments_list:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    words = getattr(seg, "words", None)
                    if words:
                        local_cues = _group_words_to_cues(words)
                        for c in local_cues:
                            shifted_words = [
                                WordTiming(
                                    start=round(offset + w.start, 3),
                                    end=round(offset + w.end, 3),
                                    word=w.word,
                                )
                                for w in c.words
                            ]
                            all_cues.append(
                                TranscriptCue(
                                    start=round(offset + c.start, 3),
                                    end=round(offset + c.end, 3),
                                    text=c.text,
                                    words=shifted_words,
                                )
                            )
                    else:
                        txt = (getattr(seg, "text", "") or "").strip()
                        if txt:
                            all_cues.append(
                                TranscriptCue(
                                    start=round(offset + float(seg.start), 3),
                                    end=round(offset + max(float(seg.end), float(seg.start) + 0.25), 3),
                                    text=txt,
                                )
                            )
            except Exception:
                continue

    all_cues.sort(key=lambda c: (c.start, c.end))
    return detected_lang, all_cues
