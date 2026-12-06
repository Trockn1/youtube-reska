"""Deep analysis inputs: media for analysis, audio/visual signals, Whisper transcript, viewer timestamps."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Optional

from . import paths
from .cancel_registry import CANCEL_REGISTRY, JobCancelledError
from .highlight_engine import MediaSignals, load_or_extract_signals
from .models import VideoMeta, ViewerMark
from .web_common import _find_uploaded_media, _safe_id
from .whisper_service import is_whisper_available, transcribe_media, whisper_device
from .youtube_service import download_audio_cached, fetch_viewer_marks, get_ffmpeg_exe

# ===== Deep analysis inputs: audio/visual signals + full Whisper transcript =====
WHISPER_FULL_MAX_SEC_GPU = 3 * 3600.0
WHISPER_FULL_MAX_SEC_CPU = 600.0
SIGNALS_MAX_SEC = 4 * 3600.0


def _whisper_cache_path(video_id: str) -> Path:
    return paths.CACHE_DIR / f"{_safe_id(video_id)}_whisper.json"


def _load_cached_whisper(video_id: str) -> Optional[tuple[str, list]]:
    path = _whisper_cache_path(video_id)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        from .models import TranscriptCue

        cues = [TranscriptCue(**c) for c in data.get("cues") or []]
        return str(data.get("language") or "auto"), cues
    except Exception:
        return None


def _save_cached_whisper(video_id: str, lang: str, cues: list) -> None:
    try:
        _whisper_cache_path(video_id).write_text(
            json.dumps({"language": lang, "cues": [c.model_dump() for c in cues]}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


def _should_full_whisper(video: VideoMeta, transcript: list) -> bool:
    """Full transcription when there are no captions, or only auto-captions and a fast GPU is present."""
    if not is_whisper_available():
        return False
    gpu = whisper_device() == "cuda"
    limit = WHISPER_FULL_MAX_SEC_GPU if gpu else WHISPER_FULL_MAX_SEC_CPU
    if video.duration > limit:
        return False
    if not transcript:
        return True
    return gpu and bool(getattr(video, "captions_auto", False))


VIEWER_MARKS_TTL_SEC = 3 * 24 * 3600.0
VIEWER_MARKS_WAIT_SEC = 25.0


def _viewer_marks_cache_path(video_id: str) -> Path:
    return paths.CACHE_DIR / f"{_safe_id(video_id)}_comments.json"


def _load_or_fetch_viewer_marks(
    video: VideoMeta,
    cookies_browser: Optional[str] = None,
    proxy_url: Optional[str] = None,
) -> list[ViewerMark]:
    """Timestamps viewers left in the top comments (cached for 3 days). Never raises."""
    if video.source_type != "youtube" or os.environ.get("CLIPPULSE_COMMENTS", "1").strip() == "0":
        return []
    path = _viewer_marks_cache_path(video.video_id)
    try:
        if path.exists() and time.time() - path.stat().st_mtime < VIEWER_MARKS_TTL_SEC:
            data = json.loads(path.read_text(encoding="utf-8"))
            return [ViewerMark(**m) for m in data.get("marks") or []]
    except Exception:
        pass
    try:
        marks = fetch_viewer_marks(
            video.url,
            video.duration,
            cookies_browser=cookies_browser,
            proxy_url=proxy_url,
            cookies_file=paths.COOKIES_FILE if paths.COOKIES_FILE.exists() else None,
        )
    except Exception:
        return []
    try:
        path.write_text(
            json.dumps({"marks": [m.model_dump() for m in marks]}, ensure_ascii=False), encoding="utf-8"
        )
    except Exception:
        pass
    return marks


def _resolve_analysis_media(
    video: VideoMeta,
    local_media_path: Optional[Path],
    cookies_browser: Optional[str],
    proxy_url: Optional[str],
    cancel_key: Optional[str],
    progress: Optional[callable],
) -> tuple[Optional[Path], bool]:
    """Media file used for analysis and whether it contains a video stream."""
    if local_media_path is not None and local_media_path.exists():
        return local_media_path, True
    if video.source_type == "local":
        media = _find_uploaded_media(video.video_id)
        return (media, True) if media else (None, False)
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", video.video_id)
    full = paths.CACHE_DIR / f"{safe}.mp4"
    if full.exists() and full.stat().st_size > 100_000:
        return full, True
    if video.duration > SIGNALS_MAX_SEC:
        return None, False
    if progress:
        progress(12, "Скачивание аудиодорожки для анализа эмоций и речи...")
    audio = download_audio_cached(
        url=video.url,
        video_id=video.video_id,
        cache_dir=paths.CACHE_DIR,
        cookies_browser=cookies_browser,
        proxy_url=proxy_url,
        cookies_file=paths.COOKIES_FILE if paths.COOKIES_FILE.exists() else None,
        cancel_key=cancel_key,
    )
    has_video = audio.suffix.lower() == ".mp4" and not audio.stem.endswith("_audio")
    return audio, has_video


def _prepare_deep_analysis(
    video: VideoMeta,
    transcript: list,
    local_media_path: Optional[Path] = None,
    cookies_browser: Optional[str] = None,
    proxy_url: Optional[str] = None,
    cancel_key: Optional[str] = None,
    progress: Optional[callable] = None,
    allow_whisper: bool = True,
) -> tuple[list, Optional[MediaSignals]]:
    """
    Gather everything the viral-moment engine needs:
      1) the media (local file, cached full video, or a light audio-only download for YouTube)
      2) audio emotion + visual dynamics signals (cached per video)
      3) a full Whisper transcript when captions are missing / auto-generated (GPU: any length)
    Never raises (except cancellation): analysis degrades gracefully to whatever signals are available.
    """
    cancel_event = CANCEL_REGISTRY.get_event(cancel_key) if cancel_key else None

    # Comments are fetched in parallel with the audio download / signal extraction
    marks_box: dict[str, list[ViewerMark]] = {}
    marks_thread: Optional[threading.Thread] = None
    if video.source_type == "youtube" and not video.viewer_marks:
        def _marks_worker() -> None:
            marks_box["marks"] = _load_or_fetch_viewer_marks(video, cookies_browser, proxy_url)

        marks_thread = threading.Thread(target=_marks_worker, daemon=True)
        marks_thread.start()
    marks_started = time.time()

    try:
        media, has_video = _resolve_analysis_media(
            video, local_media_path, cookies_browser, proxy_url, cancel_key, progress
        )
    except JobCancelledError:
        raise
    except Exception:
        media, has_video = None, False

    if cancel_key and CANCEL_REGISTRY.is_cancelled(cancel_key):
        raise JobCancelledError("Отменено пользователем.")

    signals: Optional[MediaSignals] = None
    if media is not None:
        if progress:
            progress(15, "Анализ аудио-эмоций, смеха и динамики кадра...")
        try:
            signals = load_or_extract_signals(
                get_ffmpeg_exe(),
                media,
                video.duration,
                cache_path=paths.CACHE_DIR / f"{_safe_id(video.video_id)}_signals.npz",
                with_video=has_video,
                cancel_event=cancel_event,
            )
        except Exception:
            signals = None

    if cancel_key and CANCEL_REGISTRY.is_cancelled(cancel_key):
        raise JobCancelledError("Отменено пользователем.")

    if allow_whisper and media is not None and _should_full_whisper(video, transcript):
        cached = _load_cached_whisper(video.video_id)
        if cached and cached[1]:
            lang, cues = cached
        else:
            lang, cues = "auto", []
            try:
                device = whisper_device().upper()

                def _w_cb(pct: int, msg: str) -> None:
                    if progress:
                        progress(17 + int(max(0, min(100, pct)) / 100 * 7), f"Whisper ({device}): {msg}")

                lang, cues = transcribe_media(media, model_size="auto", progress_cb=_w_cb, cancel_event=cancel_event)
                if cues and not (cancel_event is not None and cancel_event.is_set()):
                    _save_cached_whisper(video.video_id, lang, cues)
            except Exception:
                cues = []
        if cancel_key and CANCEL_REGISTRY.is_cancelled(cancel_key):
            raise JobCancelledError("Отменено пользователем.")
        if cues:
            transcript = cues
            video.has_transcript = True
            video.transcript_language = lang
            video.transcript_source = "whisper"
            video.captions_auto = False
            video.has_word_timings = any(bool(c.words) for c in cues)

    if marks_thread is not None:
        marks_thread.join(timeout=max(0.5, VIEWER_MARKS_WAIT_SEC - (time.time() - marks_started)))
        if marks_box.get("marks"):
            video.viewer_marks = marks_box["marks"]

    used: list[str] = []
    if signals is not None:
        used.append("аудио-эмоции")
        if signals.events:
            used.append("смех и реакции (нейросеть)")
        if signals.has_video:
            used.append("динамика кадра")
    if video.viewer_marks:
        used.append(f"таймкоды зрителей ({len(video.viewer_marks)})")
    if used:
        video.signals_used = used
    return transcript, signals


def _display_heatmap(heatmap: list, signals: Optional[MediaSignals]) -> list:
    """YouTube 'Most Replayed' when present, otherwise the audio/visual energy curve."""
    if heatmap:
        return heatmap
    if signals is not None:
        return signals.to_heatmap()
    return []
