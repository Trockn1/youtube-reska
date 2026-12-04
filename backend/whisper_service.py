from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Optional

from .models import TranscriptCue, WordTiming

_MODEL_LOCK = threading.Lock()
_LOADED_MODELS: dict[str, object] = {}


def is_whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


def _get_whisper_model(model_size: str):
    from faster_whisper import WhisperModel

    with _MODEL_LOCK:
        cached = _LOADED_MODELS.get(model_size)
        if cached is not None:
            return cached

        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        _LOADED_MODELS[model_size] = model
        return model


def _group_words_to_cues(words, max_words: int = 7, max_dur: float = 3.8) -> list[TranscriptCue]:
    cues: list[TranscriptCue] = []
    buf: list[WordTiming] = []
    start_t: Optional[float] = None
    end_t: float = 0.0

    for w in words:
        txt = (getattr(w, "word", "") or "").strip()
        if not txt:
            continue
        ws = round(float(getattr(w, "start", 0.0) or 0.0), 3)
        we = round(max(ws + 0.08, float(getattr(w, "end", ws + 0.2) or (ws + 0.2))), 3)
        if start_t is None:
            start_t = ws
        buf.append(WordTiming(start=ws, end=we, word=txt))
        end_t = max(end_t, we)

        ends_sentence = txt.endswith((".", "!", "?", "…"))
        if len(buf) >= max_words or (end_t - start_t) >= max_dur or (ends_sentence and len(buf) >= 3):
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
    model_size: str = "base",
    language: Optional[str] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> tuple[str, list[TranscriptCue]]:
    """Transcribe local audio/video file via faster-whisper into TranscriptCue list with word timings."""
    if not is_whisper_available():
        raise RuntimeError("Пакет faster-whisper не установлен. Выполните: pip install faster-whisper")

    if progress_cb:
        progress_cb(32, f"Загрузка модели Whisper ({model_size})...")

    model = _get_whisper_model(model_size)

    if progress_cb:
        progress_cb(40, "Распознавание речи с пословными таймкодами (Whisper)...")

    lang_arg = (language or "").strip() or None
    segments_iter, info = model.transcribe(
        str(media_path),
        language=lang_arg,
        vad_filter=True,
        word_timestamps=True,
        beam_size=1,
    )

    total_dur = float(getattr(info, "duration", 0.0) or 0.0)
    detected_lang = str(getattr(info, "language", "") or lang_arg or "auto")

    cues: list[TranscriptCue] = []
    for seg in segments_iter:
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
