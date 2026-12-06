from __future__ import annotations

import asyncio
import io
import json
import os
import platform
import re
import shutil
import subprocess
import threading
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .analyzer import (
    _build_hook_short_title,
    analyze_video,
    compute_local_viral_metrics,
    probe_local_llm,
    score_short_cut,
)
from .cancel_registry import CANCEL_REGISTRY, JobCancelledError
from .models import (
    DEFAULT_GEMINI_MODEL,
    NICHE_PRESETS,
    SUPPORTED_COOKIE_BROWSERS,
    SUPPORTED_GEMINI_MODELS,
    SUPPORTED_SUBTITLE_FONTS,
    AnalyzeRequest,
    AnalyzeResponse,
    AutopilotItem,
    AutopilotRequest,
    AutopilotRun,
    BatchQueueJob,
    BatchQueueRequest,
    BatchRenderRequest,
    BatchRenderResponse,
    CacheStats,
    ChannelProfile,
    ClipSegment,
    ExportSrtRequest,
    ExportZipRequest,
    QueuePackResult,
    QueueVideoItem,
    RebuildJobRequest,
    RegenerateCoverRequest,
    RenderClipInput,
    RenderJob,
    RenderRequest,
    SaveProfileRequest,
    ScoreRequest,
    StorageBucketStats,
    StorageStats,
    TranscribeJob,
    TranscribeRequest,
    UniqualizationOptions,
    VideoMeta,
    ViewerMark,
    ViralMetrics,
)
from .reframe_service import detect_scene_framing_profile, is_face_tracking_available
from .renderer import (
    detect_best_video_encoder,
    generate_cover_image,
    generate_srt_text,
    render_short_video,
)
from .satisfying_bg import ALL_SATISFYING_MODE_IDS, SATISFYING_MODES
from . import audio_events
from .highlight_engine import MediaSignals, load_or_extract_signals
from .whisper_service import (
    is_whisper_available,
    transcribe_clip_segments,
    transcribe_media,
    whisper_device,
    whisper_info,
)
from .youtube_service import (
    clear_cache,
    download_audio_cached,
    download_clips_media,
    fetch_video_bundle,
    fetch_viewer_marks,
    get_cache_stats,
    get_ffmpeg_exe,
    get_ffmpeg_info,
    inspect_local_video,
)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = DATA_DIR / "outputs"
UPLOADS_DIR = DATA_DIR / "uploads"
MUSIC_DIR = DATA_DIR / "assets" / "music"
WATERMARK_DIR = DATA_DIR / "assets" / "watermarks"
COOKIES_FILE = DATA_DIR / "cookies.txt"
PROFILES_FILE = DATA_DIR / "profiles.json"
STATIC_DIR = BASE_DIR / "static"

for _d in (CACHE_DIR, OUTPUT_DIR, UPLOADS_DIR, MUSIC_DIR, WATERMARK_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ALLOWED_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
ALLOWED_MUSIC_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
ALLOWED_WM_EXTS = {".png", ".webp"}

@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    _prune_old_uploads(max_age_hours=24.0)
    yield
    CANCEL_REGISTRY.kill_all_active()


try:
    app = FastAPI(
        title="ClipPulse — YouTube & Local to 1-Min Video Studio",
        version="2.5.0",
        lifespan=_app_lifespan,
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )
except TypeError:
    app = FastAPI(title="ClipPulse — YouTube & Local to 1-Min Video Studio", version="2.5.0", lifespan=_app_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _no_cache_ui_assets(request, call_next):
    response = await call_next(request)
    path = request.url.path or ""
    if path in ("/", "/index.html") or path.endswith((".js", ".css")):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response

JOBS: dict[str, RenderJob] = {}
JOBS_LOCK = threading.Lock()
RENDER_SEMAPHORE = threading.Semaphore(2)

TRANSCRIBE_JOBS: dict[str, TranscribeJob] = {}
TRANSCRIBE_LOCK = threading.Lock()

QUEUE_JOBS: dict[str, BatchQueueJob] = {}
QUEUE_LOCK = threading.Lock()
AUTOPILOT_RUNS: dict[str, AutopilotRun] = {}
AUTOPILOT_LOCK = threading.Lock()
PROFILES_LOCK = threading.Lock()

BUILTIN_PROFILES: list[ChannelProfile] = [
    ChannelProfile(
        profile_id="builtin_hormozi",
        name="🔥 Агрессивный Hormozi",
        builtin=True,
        settings={
            "aspectRatio": "9:16",
            "cropMode": "smart",
            "burnSubtitles": True,
            "subtitleStyle": "hormozi",
            "subtitleFont": "Impact",
            "subtitleAccentColor": "#39FF14",
            "subtitlePosition": "bottom",
            "subtitleScale": "lg",
            "subtitleAnimation": True,
            "subtitleSmartHighlight": True,
            "subtitleAutoEmoji": True,
            "removeSilence": True,
            "minSilenceSec": 0.45,
            "silenceThresholdDb": -31.0,
            "loudnorm": True,
            "nichePreset": "aggressive_hook",
            "uniq": {
                "enabled": True,
                "preset": "custom",
                "mirror_flip": False,
                "zoom_crop": True,
                "ken_burns": False,
                "color_grade": True,
                "speed": 1.06,
                "audio_pitch": True,
                "progress_bar": True,
                "top_hook_banner": False,
                "hook_banner_duration": 3.0,
                "sfx_transitions": True,
                "seamless_loop": False,
                "strip_metadata": True,
                "satisfying_bg": "off",
                "satisfying_split": "50_50",
                "satisfying_audio": True,
                "satisfying_audio_db": -18,
            },
        },
    ),
    ChannelProfile(
        profile_id="builtin_physics",
        name="🎮 Физика + Удержание 9:16",
        builtin=True,
        settings={
            "aspectRatio": "9:16",
            "cropMode": "smart",
            "burnSubtitles": True,
            "subtitleStyle": "hormozi",
            "subtitleFont": "Impact",
            "subtitleAccentColor": "#FFE500",
            "subtitlePosition": "center",
            "subtitleScale": "md",
            "subtitleAnimation": True,
            "subtitleSmartHighlight": True,
            "subtitleAutoEmoji": True,
            "removeSilence": True,
            "minSilenceSec": 0.55,
            "silenceThresholdDb": -32.0,
            "loudnorm": True,
            "nichePreset": "general",
            "uniq": {
                "enabled": True,
                "preset": "custom",
                "mirror_flip": False,
                "zoom_crop": True,
                "ken_burns": False,
                "color_grade": True,
                "speed": 1.04,
                "audio_pitch": True,
                "progress_bar": True,
                "top_hook_banner": False,
                "hook_banner_duration": 3.0,
                "sfx_transitions": True,
                "seamless_loop": False,
                "strip_metadata": True,
                "satisfying_bg": "random",
                "satisfying_split": "50_50",
                "satisfying_audio": True,
                "satisfying_audio_db": -18,
            },
        },
    ),
    ChannelProfile(
        profile_id="builtin_podcast",
        name="🎙 Подкаст / Инсайты",
        builtin=True,
        settings={
            "aspectRatio": "9:16",
            "cropMode": "split",
            "burnSubtitles": True,
            "subtitleStyle": "karaoke",
            "subtitleFont": "Bahnschrift",
            "subtitleAccentColor": "#FFE500",
            "subtitlePosition": "center",
            "subtitleScale": "md",
            "subtitleAnimation": True,
            "subtitleSmartHighlight": True,
            "subtitleAutoEmoji": False,
            "removeSilence": True,
            "minSilenceSec": 0.65,
            "silenceThresholdDb": -34.0,
            "loudnorm": True,
            "nichePreset": "podcast",
            "uniq": {
                "enabled": True,
                "preset": "soft",
                "mirror_flip": False,
                "zoom_crop": True,
                "ken_burns": False,
                "color_grade": True,
                "speed": 1.04,
                "audio_pitch": False,
                "progress_bar": True,
                "top_hook_banner": False,
                "hook_banner_duration": 3.0,
                "sfx_transitions": True,
                "seamless_loop": False,
                "strip_metadata": True,
                "satisfying_bg": "off",
                "satisfying_split": "50_50",
                "satisfying_audio": True,
                "satisfying_audio_db": -18,
            },
        },
    ),
    ChannelProfile(
        profile_id="builtin_loop_edu",
        name="🔁 Обучение + Бесшовная петля",
        builtin=True,
        settings={
            "aspectRatio": "9:16",
            "cropMode": "smart",
            "burnSubtitles": True,
            "subtitleStyle": "neon_box",
            "subtitleFont": "Segoe UI",
            "subtitleAccentColor": "#00E5FF",
            "subtitlePosition": "bottom",
            "subtitleScale": "md",
            "subtitleAnimation": True,
            "subtitleSmartHighlight": True,
            "subtitleAutoEmoji": True,
            "removeSilence": True,
            "minSilenceSec": 0.55,
            "silenceThresholdDb": -32.0,
            "loudnorm": True,
            "nichePreset": "education",
            "uniq": {
                "enabled": True,
                "preset": "custom",
                "mirror_flip": False,
                "zoom_crop": True,
                "ken_burns": False,
                "color_grade": True,
                "speed": 1.04,
                "audio_pitch": False,
                "progress_bar": True,
                "top_hook_banner": False,
                "hook_banner_duration": 3.0,
                "sfx_transitions": True,
                "seamless_loop": True,
                "strip_metadata": True,
                "satisfying_bg": "off",
                "satisfying_split": "50_50",
                "satisfying_audio": True,
                "satisfying_audio_db": -18,
            },
        },
    ),
]


def _safe_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", raw or "")
    if not cleaned:
        raise HTTPException(status_code=400, detail="Некорректный идентификатор.")
    return cleaned


def _safe_asset_name(raw: str) -> str:
    name = Path(raw or "").name
    cleaned = re.sub(r"[^\w.\- ]", "_", name, flags=re.UNICODE).strip()
    if not cleaned or cleaned in (".", ".."):
        raise HTTPException(status_code=400, detail="Некорректное имя файла.")
    return cleaned


def _safe_filename(name: str, fallback: str = "short_video", ext: str = ".mp4") -> str:
    cleaned = re.sub(r"[^\w\s-]", "", name, flags=re.UNICODE).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)[:60]
    return (cleaned or fallback) + ext


def _build_content_disposition(filename: str, fallback_ascii: str, ext: str = ".mp4") -> str:
    """RFC 5987 Content-Disposition safe for Cyrillic/Unicode filenames on Starlette/Uvicorn."""
    ascii_name = re.sub(r"[^a-zA-Z0-9._-]", "_", filename).strip("_")
    if not ascii_name or ascii_name == ext:
        ascii_name = fallback_ascii
    if not ascii_name.lower().endswith(ext.lower()):
        ascii_name += ext
    utf8_encoded = quote(filename, safe="")
    return f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{utf8_encoded}'


def _find_uploaded_media(video_id: str) -> Optional[Path]:
    safe = _safe_id(video_id)
    for ext in ALLOWED_VIDEO_EXTS:
        p = UPLOADS_DIR / f"{safe}{ext}"
        if p.exists():
            return p
    return None


def _list_asset_files(directory: Path, exts: set[str]) -> list[str]:
    if not directory.exists():
        return []
    return sorted(
        [p.name for p in directory.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=lambda s: s.lower(),
    )


def _dir_bucket_stats(directory: Path) -> StorageBucketStats:
    if not directory.exists():
        return StorageBucketStats(file_count=0, total_bytes=0, total_mb=0.0)
    files = [p for p in directory.rglob("*") if p.is_file()]
    total = 0
    for f in files:
        try:
            total += f.stat().st_size
        except OSError:
            continue
    return StorageBucketStats(
        file_count=len(files),
        total_bytes=total,
        total_mb=round(total / (1024 * 1024), 2),
    )


def _prune_old_uploads(max_age_hours: float = 24.0, keep_video_id: Optional[str] = None) -> int:
    """Automatically remove stale uploaded videos from data/uploads (> max_age_hours) to protect disk space."""
    if not UPLOADS_DIR.exists():
        return 0
    cutoff = time.time() - max(1.0, float(max_age_hours)) * 3600.0
    removed = 0
    for p in UPLOADS_DIR.iterdir():
        if not p.is_file():
            continue
        if keep_video_id and p.stem.startswith(keep_video_id):
            continue
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def _load_saved_history() -> list[RenderJob]:
    items: list[RenderJob] = []
    for meta_file in OUTPUT_DIR.glob("*.json"):
        if meta_file.name.startswith("autopilot_") or meta_file.name.endswith(".req.json"):
            continue
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            job = RenderJob(**data)
            mp4 = OUTPUT_DIR / f"{job.job_id}.mp4"
            if mp4.exists():
                job.can_rebuild = (OUTPUT_DIR / f"{job.job_id}.req.json").exists()
                items.append(job)
        except Exception:
            continue
    items.sort(key=lambda j: j.created_at, reverse=True)
    return items


# ===== Deep analysis inputs: audio/visual signals + full Whisper transcript =====
WHISPER_FULL_MAX_SEC_GPU = 3 * 3600.0
WHISPER_FULL_MAX_SEC_CPU = 600.0
SIGNALS_MAX_SEC = 4 * 3600.0


def _whisper_cache_path(video_id: str) -> Path:
    return CACHE_DIR / f"{_safe_id(video_id)}_whisper.json"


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
    return CACHE_DIR / f"{_safe_id(video_id)}_comments.json"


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
            cookies_file=COOKIES_FILE if COOKIES_FILE.exists() else None,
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
    full = CACHE_DIR / f"{safe}.mp4"
    if full.exists() and full.stat().st_size > 100_000:
        return full, True
    if video.duration > SIGNALS_MAX_SEC:
        return None, False
    if progress:
        progress(12, "Скачивание аудиодорожки для анализа эмоций и речи...")
    audio = download_audio_cached(
        url=video.url,
        video_id=video.video_id,
        cache_dir=CACHE_DIR,
        cookies_browser=cookies_browser,
        proxy_url=proxy_url,
        cookies_file=COOKIES_FILE if COOKIES_FILE.exists() else None,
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
                cache_path=CACHE_DIR / f"{_safe_id(video.video_id)}_signals.npz",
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



@app.get("/api/health")
def health() -> dict:
    ffmpeg_exe, ffmpeg_source = get_ffmpeg_info()
    encoder_name, _ = detect_best_video_encoder(ffmpeg_exe)
    cache = get_cache_stats(CACHE_DIR)
    storage = StorageStats(
        cache=_dir_bucket_stats(CACHE_DIR),
        uploads=_dir_bucket_stats(UPLOADS_DIR),
        outputs=_dir_bucket_stats(OUTPUT_DIR),
        total_mb=0.0,
    )
    storage.total_mb = round(storage.cache.total_mb + storage.uploads.total_mb + storage.outputs.total_mb, 2)
    return {
        "status": "ok",
        "version": "2.5.0",
        "has_env_gemini_key": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "whisper_available": is_whisper_available(),
        "whisper": whisper_info(),
        "audio_events": audio_events.status(),
        "face_tracking_available": is_face_tracking_available(),
        "ffmpeg_source": ffmpeg_source,
        "detected_encoder": encoder_name,
        "has_cookies_file": COOKIES_FILE.exists() and COOKIES_FILE.stat().st_size > 20,
        "cache": cache.model_dump(),
        "storage": storage.model_dump(),
        "default_gemini_model": DEFAULT_GEMINI_MODEL,
        "supported_gemini_models": SUPPORTED_GEMINI_MODELS,
        "supported_subtitle_fonts": SUPPORTED_SUBTITLE_FONTS,
        "supported_cookie_browsers": SUPPORTED_COOKIE_BROWSERS,
        "niche_presets": {k: v["label"] for k, v in NICHE_PRESETS.items()},
        "satisfying_modes": SATISFYING_MODES,
        "music_files": _list_asset_files(MUSIC_DIR, ALLOWED_MUSIC_EXTS),
        "watermark_files": _list_asset_files(WATERMARK_DIR, ALLOWED_WM_EXTS),
    }


@app.get("/api/llm/local/status")
async def api_local_llm_status(url: Optional[str] = Query(default=None)) -> dict:
    return await probe_local_llm(url)


@app.get("/api/storage", response_model=StorageStats)
def api_storage_stats() -> StorageStats:
    c = _dir_bucket_stats(CACHE_DIR)
    u = _dir_bucket_stats(UPLOADS_DIR)
    o = _dir_bucket_stats(OUTPUT_DIR)
    return StorageStats(
        cache=c,
        uploads=u,
        outputs=o,
        total_mb=round(c.total_mb + u.total_mb + o.total_mb, 2),
    )


@app.delete("/api/uploads")
def api_clear_uploads() -> dict:
    removed = 0
    freed = 0
    if UPLOADS_DIR.exists():
        for p in UPLOADS_DIR.iterdir():
            if p.is_file():
                try:
                    freed += p.stat().st_size
                    p.unlink()
                    removed += 1
                except OSError:
                    pass
    return {"cleared": True, "removed_files": removed, "freed_mb": round(freed / (1024 * 1024), 2)}


@app.delete("/api/outputs/old")
def api_prune_old_outputs(keep_latest: int = Query(default=5, ge=0, le=100)) -> dict:
    history = _load_saved_history()
    to_remove = history[keep_latest:]
    removed_jobs = 0
    freed = 0
    for job in to_remove:
        safe = _safe_id(job.job_id)
        for p in (
            OUTPUT_DIR / f"{safe}.mp4",
            OUTPUT_DIR / f"{safe}.json",
            OUTPUT_DIR / f"{safe}.req.json",
            OUTPUT_DIR / f"{safe}_cover.jpg",
            OUTPUT_DIR / f"{safe}.srt",
        ):
            if p.exists():
                try:
                    freed += p.stat().st_size
                    p.unlink()
                except OSError:
                    pass
        with JOBS_LOCK:
            JOBS.pop(safe, None)
        removed_jobs += 1
    # Also prune old autopilot session snapshots (> 15 newest)
    auto_files = sorted(OUTPUT_DIR.glob("autopilot_*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    for old_auto in auto_files[15:]:
        try:
            freed += old_auto.stat().st_size
            old_auto.unlink()
        except OSError:
            pass
    return {
        "pruned_jobs": removed_jobs,
        "kept": min(len(history), keep_latest),
        "freed_mb": round(freed / (1024 * 1024), 2),
    }


@app.post("/api/outputs/open-folder")
def api_open_outputs_folder() -> dict:
    folder = OUTPUT_DIR.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        sys_name = platform.system()
        if sys_name == "Windows" and hasattr(os, "startfile"):
            os.startfile(str(folder))  # type: ignore[attr-defined]
        elif sys_name == "Darwin":
            subprocess.Popen(["open", str(folder)])
        else:
            subprocess.Popen(["xdg-open", str(folder)])
        return {"opened": True, "path": str(folder)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Не удалось открыть папку: {exc}") from exc


@app.get("/api/cache", response_model=CacheStats)
def api_cache_stats() -> CacheStats:
    return get_cache_stats(CACHE_DIR)


@app.delete("/api/cache")
def api_clear_cache() -> dict:
    res = clear_cache(CACHE_DIR)
    stats = get_cache_stats(CACHE_DIR)
    return {
        "cleared": True,
        "removed_files": res["removed_files"],
        "freed_mb": round(res["freed_bytes"] / (1024 * 1024), 2),
        "cache": stats.model_dump(),
    }


# ===== Cookies.txt Management =====
@app.post("/api/settings/cookies")
async def api_upload_cookies(file: UploadFile = File(...)) -> dict:
    content = await file.read()
    if len(content) < 20:
        raise HTTPException(status_code=400, detail="Файл cookies.txt пуст или слишком мал.")
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Файл cookies.txt слишком большой (> 5 МБ).")
    COOKIES_FILE.write_bytes(content)
    return {"has_cookies_file": True, "size_bytes": len(content)}


@app.delete("/api/settings/cookies")
def api_delete_cookies() -> dict:
    if COOKIES_FILE.exists():
        COOKIES_FILE.unlink()
    return {"has_cookies_file": False}


# ===== Studio Assets (Music & Watermarks) =====
@app.get("/api/assets")
def api_list_assets() -> dict:
    return {
        "music": _list_asset_files(MUSIC_DIR, ALLOWED_MUSIC_EXTS),
        "watermarks": _list_asset_files(WATERMARK_DIR, ALLOWED_WM_EXTS),
    }


@app.post("/api/assets/music")
async def api_upload_music(file: UploadFile = File(...)) -> dict:
    safe_name = _safe_asset_name(file.filename or "track.mp3")
    if Path(safe_name).suffix.lower() not in ALLOWED_MUSIC_EXTS:
        raise HTTPException(status_code=400, detail="Поддерживаются аудиофайлы: MP3, WAV, M4A, AAC, OGG, FLAC.")
    dest = MUSIC_DIR / safe_name
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    return {"filename": safe_name, "music": _list_asset_files(MUSIC_DIR, ALLOWED_MUSIC_EXTS)}


@app.delete("/api/assets/music/{filename}")
def api_delete_music(filename: str) -> dict:
    safe = _safe_asset_name(filename)
    target = MUSIC_DIR / safe
    if target.exists():
        target.unlink()
    return {"deleted": True, "music": _list_asset_files(MUSIC_DIR, ALLOWED_MUSIC_EXTS)}


@app.post("/api/assets/watermark")
async def api_upload_watermark(file: UploadFile = File(...)) -> dict:
    safe_name = _safe_asset_name(file.filename or "logo.png")
    if Path(safe_name).suffix.lower() not in ALLOWED_WM_EXTS:
        raise HTTPException(status_code=400, detail="Для логотипа поддерживаются PNG и WEBP с прозрачностью.")
    dest = WATERMARK_DIR / safe_name
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    return {"filename": safe_name, "watermarks": _list_asset_files(WATERMARK_DIR, ALLOWED_WM_EXTS)}


@app.delete("/api/assets/watermark/{filename}")
def api_delete_watermark(filename: str) -> dict:
    safe = _safe_asset_name(filename)
    target = WATERMARK_DIR / safe
    if target.exists():
        target.unlink()
    return {"deleted": True, "watermarks": _list_asset_files(WATERMARK_DIR, ALLOWED_WM_EXTS)}


@app.get("/api/assets/watermarks/{filename}")
def api_get_watermark(filename: str) -> FileResponse:
    safe = _safe_asset_name(filename)
    target = WATERMARK_DIR / safe
    if not target.exists():
        raise HTTPException(status_code=404, detail="Логотип не найден.")
    return FileResponse(target)


# ===== Local Video Upload =====
@app.post("/api/upload", response_model=AnalyzeResponse)
async def api_upload_local_video(
    file: UploadFile = File(...),
    target_duration: int = Form(default=55),
    shorts_count: int = Form(default=1),
    mode: str = Form(default="auto"),
    pacing_mode: str = Form(default="story"),
    niche_preset: str = Form(default="general"),
    custom_prompt: Optional[str] = Form(default=None),
    gemini_api_key: Optional[str] = Form(default=None),
    gemini_model: str = Form(default=DEFAULT_GEMINI_MODEL),
    local_llm_url: Optional[str] = Form(default=None),
    local_llm_model: Optional[str] = Form(default=None),
) -> AnalyzeResponse:
    _prune_old_uploads(max_age_hours=24.0)
    orig_name = Path(file.filename or "local_video.mp4")
    ext = orig_name.suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="Поддерживаются видеофайлы: MP4, MKV, MOV, WEBM, AVI, M4V.")

    video_id = f"loc_{uuid.uuid4().hex[:10]}"
    media_path = UPLOADS_DIR / f"{video_id}{ext}"
    thumb_path = UPLOADS_DIR / f"{video_id}.jpg"
    meta_path = UPLOADS_DIR / f"{video_id}.json"

    try:
        with media_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        video = await asyncio.to_thread(inspect_local_video, media_path, video_id, orig_name.stem, thumb_path)
        meta_path.write_text(video.model_dump_json(indent=2), encoding="utf-8")
    except Exception as exc:
        if media_path.exists():
            media_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Не удалось обработать локальный файл: {exc}") from exc

    # Deep analysis: audio emotion + visual dynamics, plus automatic Whisper (instant on GPU)
    allow_whisper = whisper_device() == "cuda" or video.duration <= 180.0
    transcript, signals = await asyncio.to_thread(
        _prepare_deep_analysis, video, [], media_path, None, None, None, None, allow_whisper
    )
    display_heatmap = _display_heatmap([], signals)
    if display_heatmap:
        video.has_heatmap = True
    try:
        meta_path.write_text(video.model_dump_json(indent=2), encoding="utf-8")
    except Exception:
        pass

    safe_mode = mode if mode in ("auto", "ai", "local_llm", "local") else "auto"
    safe_pacing = pacing_mode if pacing_mode in ("story", "montage") else "story"
    mode_used, notice, short_title, summary, clips, shorts = await analyze_video(
        video=video,
        transcript=transcript,
        heatmap=[],
        chapters=[],
        target_duration=max(15, min(60, target_duration)),
        mode=safe_mode,
        shorts_count=max(1, min(5, shorts_count)),
        niche_preset=niche_preset,
        custom_prompt=custom_prompt,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        local_llm_url=local_llm_url,
        local_llm_model=local_llm_model,
        pacing_mode=safe_pacing,
        signals=signals,
    )

    if transcript:
        hint = "Речь распознана автоматически (Whisper) — моменты подобраны по смыслу, эмоциям и динамике кадра."
    elif signals is not None:
        hint = "Моменты подобраны по аудио-эмоциям и динамике кадра. Нажмите «Распознать речь (Whisper)» для субтитров и подбора по смыслу."
    else:
        hint = "Локальный файл загружен! Нажмите «Распознать речь (Whisper)», чтобы получить субтитры и умный подбор хайлайтов по речи."
    combined_notice = f"{notice} • {hint}" if notice else hint

    return AnalyzeResponse(
        video=video,
        analysis_mode_used=mode_used,
        notice=combined_notice,
        short_title=short_title,
        overall_summary=summary,
        clips=clips,
        shorts=shorts,
        heatmap=display_heatmap,
        chapters=[],
        transcript=transcript,
        whisper_available=is_whisper_available(),
    )


@app.get("/api/uploads/{video_id}/media")
def api_get_uploaded_media(video_id: str) -> FileResponse:
    media = _find_uploaded_media(video_id)
    if not media:
        raise HTTPException(status_code=404, detail="Локальное видео не найдено.")
    return FileResponse(media)


@app.get("/api/uploads/{video_id}/thumb.jpg")
def api_get_uploaded_thumb(video_id: str) -> FileResponse:
    safe = _safe_id(video_id)
    thumb = UPLOADS_DIR / f"{safe}.jpg"
    if not thumb.exists():
        raise HTTPException(status_code=404, detail="Превью не найдено.")
    return FileResponse(thumb, media_type="image/jpeg")


# ===== YouTube Analyze =====
@app.post("/api/analyze", response_model=AnalyzeResponse)
async def api_analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    try:
        video, transcript, heatmap, chapters = await asyncio.to_thread(
            fetch_video_bundle,
            req.url,
            req.cookies_browser,
            req.proxy_url,
            COOKIES_FILE if COOKIES_FILE.exists() else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Не удалось загрузить данные видео с YouTube: {exc}",
        ) from exc

    # Deep analysis (audio emotion + Whisper on GPU); bounded so the synchronous request stays snappy
    allow_whisper = whisper_device() == "cuda" and video.duration <= 2 * 3600
    transcript, signals = await asyncio.to_thread(
        _prepare_deep_analysis,
        video,
        transcript,
        None,
        req.cookies_browser,
        req.proxy_url,
        None,
        None,
        allow_whisper,
    )

    mode_used, notice, short_title, summary, clips, shorts = await analyze_video(
        video=video,
        transcript=transcript,
        heatmap=heatmap,
        chapters=chapters,
        target_duration=req.target_duration,
        mode=req.mode,
        shorts_count=req.shorts_count,
        niche_preset=req.niche_preset,
        custom_prompt=req.custom_prompt,
        gemini_api_key=req.gemini_api_key,
        gemini_model=req.gemini_model,
        local_llm_url=req.local_llm_url,
        local_llm_model=req.local_llm_model,
        pacing_mode=req.pacing_mode,
        signals=signals,
    )

    return AnalyzeResponse(
        video=video,
        analysis_mode_used=mode_used,
        notice=notice,
        short_title=short_title,
        overall_summary=summary,
        clips=clips,
        shorts=shorts,
        heatmap=_display_heatmap(heatmap, signals),
        chapters=chapters,
        transcript=transcript,
        whisper_available=is_whisper_available(),
    )


@app.post("/api/score", response_model=ViralMetrics)
async def api_score_short(req: ScoreRequest) -> ViralMetrics:
    return await score_short_cut(
        video=req.video,
        short_title=req.short_title,
        clips=req.clips,
        transcript=req.transcript,
        heatmap=req.heatmap,
        burn_subtitles=req.burn_subtitles,
        remove_silence=req.remove_silence,
        crop_mode=req.crop_mode,
        aspect_ratio=req.aspect_ratio,
        mode=req.mode,
        gemini_api_key=req.gemini_api_key,
        gemini_model=req.gemini_model,
        local_llm_url=req.local_llm_url,
        local_llm_model=req.local_llm_model,
    )


# ===== Whisper Transcription =====
def _update_transcribe_job(job_id: str, **fields) -> None:
    with TRANSCRIBE_LOCK:
        job = TRANSCRIBE_JOBS.get(job_id)
        if not job:
            return
        for k, v in fields.items():
            setattr(job, k, v)


def _run_transcribe_pipeline(job_id: str, req: TranscribeRequest) -> None:
    try:
        if req.source_type == "local":
            audio_path = _find_uploaded_media(req.video_id)
            if not audio_path:
                raise RuntimeError("Локальный видеофайл не найден.")
            _update_transcribe_job(job_id, status="downloading", progress=25, stage="Используем локальный видеофайл...")
        else:
            _update_transcribe_job(job_id, status="downloading", progress=5, stage="Скачивание аудиодорожки...")

            def dl_cb(pct: int, msg: str) -> None:
                _update_transcribe_job(job_id, status="downloading", progress=pct, stage=msg)

            audio_path = download_audio_cached(
                url=req.url,
                video_id=req.video_id,
                cache_dir=CACHE_DIR,
                progress_cb=dl_cb,
                cookies_browser=req.cookies_browser,
                proxy_url=req.proxy_url,
                cookies_file=COOKIES_FILE if COOKIES_FILE.exists() else None,
            )

        def tr_cb(pct: int, msg: str) -> None:
            _update_transcribe_job(job_id, status="transcribing", progress=pct, stage=msg)

        detected_lang, cues = transcribe_media(
            media_path=audio_path,
            model_size=req.model_size,
            language=req.language,
            progress_cb=tr_cb,
        )

        if cues:
            _save_cached_whisper(req.video_id, detected_lang, cues)

        analysis_resp = None
        if req.reanalyze and cues:
            _update_transcribe_job(job_id, status="analyzing", progress=93, stage="Подбор хайлайтов по распознанному тексту...")
            if req.source_type == "local":
                safe = _safe_id(req.video_id)
                meta_path = UPLOADS_DIR / f"{safe}.json"
                if meta_path.exists():
                    video = VideoMeta(**json.loads(meta_path.read_text(encoding="utf-8")))
                else:
                    video = inspect_local_video(audio_path, safe, audio_path.stem, UPLOADS_DIR / f"{safe}.jpg")
                heatmap, chapters = [], []
            else:
                video, _, heatmap, chapters = fetch_video_bundle(
                    req.url,
                    req.cookies_browser,
                    req.proxy_url,
                    COOKIES_FILE if COOKIES_FILE.exists() else None,
                )

            video.has_transcript = True
            video.transcript_language = detected_lang
            video.transcript_source = "whisper"
            video.captions_auto = False
            video.has_word_timings = any(bool(c.words) for c in cues)

            _, signals = _prepare_deep_analysis(
                video,
                cues,
                local_media_path=audio_path if req.source_type == "local" else None,
                cookies_browser=req.cookies_browser,
                proxy_url=req.proxy_url,
                allow_whisper=False,
            )

            mode_used, notice, short_title, summary, clips, shorts = asyncio.run(
                analyze_video(
                    video=video,
                    transcript=cues,
                    heatmap=heatmap,
                    chapters=chapters,
                    target_duration=req.target_duration,
                    mode=req.mode,
                    shorts_count=req.shorts_count,
                    niche_preset=req.niche_preset,
                    custom_prompt=req.custom_prompt,
                    gemini_api_key=req.gemini_api_key,
                    gemini_model=req.gemini_model,
                    local_llm_url=req.local_llm_url,
                    local_llm_model=req.local_llm_model,
                    pacing_mode=req.pacing_mode,
                    signals=signals,
                )
            )
            analysis_resp = AnalyzeResponse(
                video=video,
                analysis_mode_used=mode_used,
                notice=notice,
                short_title=short_title,
                overall_summary=summary,
                clips=clips,
                shorts=shorts,
                heatmap=_display_heatmap(heatmap, signals),
                chapters=chapters,
                transcript=cues,
                whisper_available=True,
            )

        _update_transcribe_job(
            job_id,
            status="done",
            progress=100,
            stage=f"Готово! Распознано реплик: {len(cues)} ({detected_lang}).",
            language=detected_lang,
            transcript=cues,
            analysis=analysis_resp,
        )
    except Exception as exc:
        _update_transcribe_job(
            job_id,
            status="error",
            stage="Ошибка распознавания речи",
            error=str(exc),
        )


@app.post("/api/transcribe", response_model=TranscribeJob)
def api_transcribe(req: TranscribeRequest) -> TranscribeJob:
    if not is_whisper_available():
        raise HTTPException(
            status_code=503,
            detail="Локальный Whisper (faster-whisper) не установлен в текущем окружении.",
        )
    job_id = f"tr_{uuid.uuid4().hex[:10]}"
    job = TranscribeJob(
        job_id=job_id,
        status="queued",
        progress=2,
        stage="Задача Whisper поставлена в очередь...",
    )
    with TRANSCRIBE_LOCK:
        TRANSCRIBE_JOBS[job_id] = job

    worker = threading.Thread(target=_run_transcribe_pipeline, args=(job_id, req), daemon=True)
    worker.start()
    return job


@app.get("/api/transcribe/{job_id}", response_model=TranscribeJob)
def api_transcribe_status(job_id: str) -> TranscribeJob:
    safe = _safe_id(job_id)
    with TRANSCRIBE_LOCK:
        job = TRANSCRIBE_JOBS.get(safe)
        if job:
            return job
    raise HTTPException(status_code=404, detail="Задача распознавания не найдена.")


# ===== Render Pipeline =====
def _update_job(job_id: str, **fields) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        for k, v in fields.items():
            setattr(job, k, v)


def _validate_render_clips(req: RenderRequest) -> list:
    valid_clips = [c for c in req.clips if c.end > c.start + 0.3]
    if not valid_clips:
        raise HTTPException(status_code=400, detail="Выберите хотя бы один фрагмент для создания видео.")
    uniq_on = bool(req.uniqualization.enabled and req.uniqualization.preset != "off")
    speed = max(0.9, min(1.25, float(req.uniqualization.speed) if uniq_on else 1.0))
    raw_dur = sum(c.end - c.start for c in valid_clips)
    final_dur = raw_dur / speed
    if final_dur > 60.5:
        raise HTTPException(
            status_code=400,
            detail=f"Итоговая длительность ({final_dur:.1f} с) превышает 60 секунд.",
        )
    return valid_clips


def _run_render_pipeline(
    job_id: str,
    req: RenderRequest,
    preloaded_sources: Optional[list[tuple[Path, float, float]]] = None,
) -> None:
    if CANCEL_REGISTRY.is_cancelled(job_id):
        _update_job(job_id, status="cancelled", stage="Отменено пользователем.")
        CANCEL_REGISTRY.cleanup(job_id)
        return

    with RENDER_SEMAPHORE:
        output_path = OUTPUT_DIR / f"{job_id}.mp4"
        try:
            if CANCEL_REGISTRY.is_cancelled(job_id):
                raise JobCancelledError("Задача отменена до начала рендера.")

            valid_clips = [c for c in req.clips if c.end > c.start + 0.3]
            _update_job(job_id, status="downloading", progress=5, stage="Подготовка медиафайлов...")

            if preloaded_sources is not None and len(preloaded_sources) == len(valid_clips):
                clip_sources = preloaded_sources
                _update_job(job_id, status="downloading", progress=46, stage="Медиа готовы из кэша...")
            elif req.source_type == "local":
                local_media = _find_uploaded_media(req.video_id)
                if not local_media:
                    raise RuntimeError("Локальный видеофайл не найден.")
                clip_sources = [(local_media, float(c.start), float(c.end)) for c in valid_clips]
                _update_job(job_id, status="downloading", progress=45, stage="Локальный файл готов...")
            else:
                def dl_progress(pct: int, msg: str) -> None:
                    _update_job(job_id, status="downloading", progress=pct, stage=msg)

                clip_sources = download_clips_media(
                    url=req.url,
                    video_id=req.video_id,
                    clips=valid_clips,
                    cache_dir=CACHE_DIR,
                    partial_download=req.partial_download,
                    video_duration=req.video_duration,
                    progress_cb=dl_progress,
                    cookies_browser=req.cookies_browser,
                    proxy_url=req.proxy_url,
                    cookies_file=COOKIES_FILE if COOKIES_FILE.exists() else None,
                    cancel_key=job_id,
                )

            if CANCEL_REGISTRY.is_cancelled(job_id):
                raise JobCancelledError("Отменено пользователем.")

            music_path = None
            if req.music_file:
                cand_music = MUSIC_DIR / _safe_asset_name(req.music_file)
                if cand_music.exists():
                    music_path = cand_music

            wm_path = None
            if req.watermark_file:
                cand_wm = WATERMARK_DIR / _safe_asset_name(req.watermark_file)
                if cand_wm.exists():
                    wm_path = cand_wm

            _update_job(job_id, status="rendering", progress=50, stage="Запуск FFmpeg рендера...")

            def render_progress(pct: int, msg: str) -> None:
                _update_job(job_id, status="rendering", progress=pct, stage=msg)

            meta_out: dict = {}
            final_dur = render_short_video(
                source_path=None,
                clips=valid_clips,
                output_path=output_path,
                aspect_ratio=req.aspect_ratio,
                crop_mode=req.crop_mode,
                burn_subtitles=req.burn_subtitles,
                subtitle_style=req.subtitle_style,
                subtitle_position=req.subtitle_position,
                subtitle_scale=req.subtitle_scale,
                subtitle_font=req.subtitle_font,
                subtitle_accent_color=req.subtitle_accent_color,
                subtitle_animation=req.subtitle_animation,
                subtitle_smart_highlight=req.subtitle_smart_highlight,
                subtitle_auto_emoji=req.subtitle_auto_emoji,
                remove_silence=req.remove_silence,
                silence_threshold_db=req.silence_threshold_db,
                min_silence_sec=req.min_silence_sec,
                audio_crossfade=req.audio_crossfade,
                loudnorm=req.loudnorm,
                music_path=music_path,
                music_volume_db=req.music_volume_db,
                music_ducking=req.music_ducking,
                watermark_path=wm_path,
                watermark_position=req.watermark_position,
                watermark_opacity=req.watermark_opacity,
                watermark_scale=req.watermark_scale,
                encoder_mode=req.encoder_mode,
                uniqualization=req.uniqualization,
                short_title=req.short_title or req.video_title,
                transcript=req.transcript,
                clip_sources=clip_sources,
                progress_cb=render_progress,
                meta_out=meta_out,
                cancel_key=job_id,
            )

            if CANCEL_REGISTRY.is_cancelled(job_id):
                raise JobCancelledError("Отменено пользователем.")

            _update_job(job_id, status="rendering", progress=97, stage="Генерация обложки и SRT...")
            cover_path = OUTPUT_DIR / f"{job_id}_cover.jpg"
            cover_res = generate_cover_image(
                video_path=output_path,
                cover_path=cover_path,
                title=req.short_title or req.video_title,
                aspect_ratio=req.aspect_ratio,
                duration=final_dur,
                subtitle_font=req.subtitle_font,
                subtitle_accent_color=req.subtitle_accent_color,
            )

            srt_url: Optional[str] = None
            if req.transcript:
                uniq_on = bool(req.uniqualization.enabled and req.uniqualization.preset != "off")
                eff_speed = float(req.uniqualization.speed) if uniq_on else 1.0
                synced_clips = meta_out.get("synced_clips") or valid_clips
                srt_content = generate_srt_text(synced_clips, req.transcript, speed=eff_speed)
                if srt_content.strip():
                    (OUTPUT_DIR / f"{job_id}.srt").write_text(srt_content, encoding="utf-8")
                    srt_url = f"/api/videos/{job_id}.srt"

            # Save quick-rebuild recipe so user can swap physics/title in 1 click directly on any card!
            req_path = OUTPUT_DIR / f"{job_id}.req.json"
            try:
                req_path.write_text(req.model_dump_json(), encoding="utf-8")
            except Exception:
                pass

            filename = _safe_filename(req.short_title or req.video_title, fallback=f"short_{job_id}")
            _update_job(
                job_id,
                status="done",
                progress=100,
                stage="Готово! Видео и обложка собраны.",
                output_url=f"/api/videos/{job_id}.mp4",
                cover_url=f"/api/videos/{job_id}_cover.jpg" if cover_res else None,
                srt_url=srt_url,
                download_filename=filename,
                duration=final_dur,
                encoder_used=meta_out.get("encoder_used"),
                satisfying_mode=meta_out.get("satisfying_mode_used"),
                can_rebuild=req_path.exists(),
            )
            with JOBS_LOCK:
                job = JOBS[job_id]
                meta_path = OUTPUT_DIR / f"{job_id}.json"
                meta_path.write_text(job.model_dump_json(indent=2), encoding="utf-8")

        except JobCancelledError:
            try:
                output_path.unlink(missing_ok=True)
            except OSError:
                pass
            _update_job(job_id, status="cancelled", stage="Отменено пользователем.")
        except Exception as exc:
            _update_job(
                job_id,
                status="error",
                stage="Ошибка при создании видео",
                error=str(exc),
            )
        finally:
            CANCEL_REGISTRY.cleanup(job_id)


def _prune_finished_store(store: dict, max_items: int = 150) -> None:
    if len(store) <= max_items:
        return
    removable = [k for k, v in store.items() if getattr(v, "status", "") in ("done", "error")]
    excess = len(store) - max_items
    for k in removable[:excess]:
        store.pop(k, None)


def _enqueue_render_job(
    req: RenderRequest,
    batch_id: str | None = None,
    pack_id: str | None = None,
    preloaded_sources: Optional[list[tuple[Path, float, float]]] = None,
) -> RenderJob:
    valid_clips = _validate_render_clips(req)
    req_clean = req.model_copy(update={"clips": valid_clips})

    uniq_enabled = bool(
        (req.uniqualization.enabled and req.uniqualization.preset != "off")
        or (req.aspect_ratio == "9:16" and req.uniqualization.satisfying_bg != "off")
    )
    viral_metrics = req.viral_metrics
    if viral_metrics is None:
        # Always compute 0-100 viral metrics for every rendered cut even if caller didn't pass them
        pseudo_meta = VideoMeta(
            video_id=req.video_id,
            url=req.url,
            title=req.video_title,
            channel="",
            duration=float(req.video_duration or max((c.end for c in valid_clips), default=60.0)),
            thumbnail="",
            source_type=req.source_type,
            has_transcript=bool(req.transcript),
        )
        pseudo_clips = [
            ClipSegment(id=f"rc_{i}", start=c.start, end=c.end, title=c.title or f"Фрагмент #{i+1}", reason="", score=80)
            for i, c in enumerate(valid_clips)
        ]
        viral_metrics = compute_local_viral_metrics(
            video=pseudo_meta,
            clips=pseudo_clips,
            transcript=req.transcript,
            heatmap=[],
            short_title=req.short_title or req.video_title,
            burn_subtitles=req.burn_subtitles,
            remove_silence=req.remove_silence,
            crop_mode=req.crop_mode,
            aspect_ratio=req.aspect_ratio,
        )

    job_id = uuid.uuid4().hex[:10]
    job = RenderJob(
        job_id=job_id,
        batch_id=batch_id,
        pack_id=pack_id,
        status="queued",
        progress=2,
        stage="Задача поставлена в очередь...",
        aspect_ratio=req.aspect_ratio,
        crop_mode=req.crop_mode,
        burn_subtitles=req.burn_subtitles,
        subtitle_style=req.subtitle_style,
        uniqualized=uniq_enabled,
        short_title=req.short_title or req.video_title,
        video_title=req.video_title,
        video_id=req.video_id,
        description=req.description,
        hashtags=req.hashtags,
        pinned_comment=req.pinned_comment,
        title_variants=list(req.title_variants or []),
        viral_metrics=viral_metrics,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    with JOBS_LOCK:
        JOBS[job_id] = job
        _prune_finished_store(JOBS, max_items=150)

    worker = threading.Thread(
        target=_run_render_pipeline,
        args=(job_id, req_clean, preloaded_sources),
        daemon=True,
    )
    worker.start()
    return job


@app.post("/api/render", response_model=RenderJob)
def api_render(req: RenderRequest) -> RenderJob:
    return _enqueue_render_job(req)


@app.post("/api/render/batch", response_model=BatchRenderResponse)
def api_render_batch(req: BatchRenderRequest) -> BatchRenderResponse:
    if not req.items:
        raise HTTPException(status_code=400, detail="Список шортсов для пакетной сборки пуст.")
    batch_id = f"batch_{uuid.uuid4().hex[:8]}"
    jobs: list[RenderJob] = []
    for item in req.items[:5]:
        single = RenderRequest(
            url=req.url,
            video_id=req.video_id,
            video_title=req.video_title,
            source_type=req.source_type,
            short_title=item.short_title or req.video_title,
            video_duration=req.video_duration,
            clips=item.clips,
            aspect_ratio=req.aspect_ratio,
            crop_mode=req.crop_mode,
            burn_subtitles=req.burn_subtitles,
            subtitle_style=req.subtitle_style,
            subtitle_position=req.subtitle_position,
            subtitle_scale=req.subtitle_scale,
            subtitle_font=req.subtitle_font,
            subtitle_accent_color=req.subtitle_accent_color,
            subtitle_animation=req.subtitle_animation,
            subtitle_smart_highlight=req.subtitle_smart_highlight,
            subtitle_auto_emoji=req.subtitle_auto_emoji,
            remove_silence=req.remove_silence,
            silence_threshold_db=req.silence_threshold_db,
            min_silence_sec=req.min_silence_sec,
            audio_crossfade=req.audio_crossfade,
            loudnorm=req.loudnorm,
            music_file=req.music_file,
            music_volume_db=req.music_volume_db,
            music_ducking=req.music_ducking,
            watermark_file=req.watermark_file,
            watermark_position=req.watermark_position,
            watermark_opacity=req.watermark_opacity,
            watermark_scale=req.watermark_scale,
            encoder_mode=req.encoder_mode,
            partial_download=req.partial_download,
            cookies_browser=req.cookies_browser,
            proxy_url=req.proxy_url,
            description=item.description,
            hashtags=item.hashtags,
            pinned_comment=item.pinned_comment,
            title_variants=list(item.title_variants or []),
            viral_metrics=item.viral_metrics,
            uniqualization=req.uniqualization,
            transcript=req.transcript,
        )
        jobs.append(_enqueue_render_job(single, batch_id=batch_id, pack_id=item.pack_id))
    return BatchRenderResponse(batch_id=batch_id, jobs=jobs)


# ===== SRT & ZIP Export =====
@app.post("/api/export/srt")
def api_export_srt(req: ExportSrtRequest) -> Response:
    srt_text = generate_srt_text(req.clips, req.transcript, speed=req.speed)
    if not srt_text.strip():
        raise HTTPException(status_code=400, detail="Нет субтитров в выбранных фрагментах для экспорта SRT.")
    filename = _safe_filename(req.short_title, fallback="subtitles", ext=".srt")
    headers = {
        "Content-Disposition": _build_content_disposition(filename, "subtitles.srt", ext=".srt"),
    }
    return Response(content=srt_text.encode("utf-8"), media_type="application/x-subrip; charset=utf-8", headers=headers)


@app.post("/api/export/zip")
def api_export_zip(req: ExportZipRequest) -> Response:
    if not req.job_ids:
        raise HTTPException(status_code=400, detail="Не указаны ролики для упаковки в ZIP.")

    buf = io.BytesIO()
    added = 0
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, raw_id in enumerate(req.job_ids[:20], start=1):
            safe = _safe_id(raw_id)
            mp4 = OUTPUT_DIR / f"{safe}.mp4"
            if not mp4.exists():
                continue
            meta_file = OUTPUT_DIR / f"{safe}.json"
            meta = {}
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}

            base_title = _safe_filename(meta.get("short_title") or f"short_{safe}", fallback=f"short_{safe}", ext="")
            prefix = f"{idx:02d}_{base_title}"
            zf.write(mp4, arcname=f"{prefix}.mp4")

            cover_jpg = OUTPUT_DIR / f"{safe}_cover.jpg"
            if cover_jpg.exists():
                zf.write(cover_jpg, arcname=f"{prefix}_cover.jpg")

            srt_file = OUTPUT_DIR / f"{safe}.srt"
            if srt_file.exists():
                zf.write(srt_file, arcname=f"{prefix}.srt")

            desc_lines = [f"Заголовок: {meta.get('short_title', '')}"]
            vm = meta.get("viral_metrics")
            if isinstance(vm, dict):
                desc_lines.append(
                    f"Оценка виральности: {vm.get('overall_score', 0)}/100 (Ранг {vm.get('grade', '-')}, шанс залёта {vm.get('viral_probability', 0)}%) — {vm.get('verdict', '')}"
                )
                desc_lines.append(
                    f"Хук: {vm.get('hook_score', 0)}/100 | Интерес: {vm.get('interest_score', 0)}/100 | "
                    f"Вовлечённость: {vm.get('engagement_score', 0)}/100 | Удержание: {vm.get('retention_score', 0)}/100 | "
                    f"Эмоции: {vm.get('emotion_score', 0)}/100 | Финал: {vm.get('payoff_score', 0)}/100"
                )
            if meta.get("title_variants"):
                desc_lines.append("\nВарианты заголовка:\n" + "\n".join(f"• {t}" for t in meta["title_variants"]))
            if meta.get("description"):
                desc_lines.append(f"\nОписание:\n{meta['description']}")
            if meta.get("hashtags"):
                desc_lines.append(f"\nХэштеги:\n{' '.join(meta['hashtags'])}")
            if meta.get("pinned_comment"):
                desc_lines.append(f"\nЗакреплённый комментарий:\n{meta['pinned_comment']}")
            zf.writestr(f"{prefix}_publish.txt", "\n".join(desc_lines).encode("utf-8"))
            added += 1

    if added == 0:
        raise HTTPException(status_code=404, detail="Готовые видеофайлы не найдены.")

    zip_name = _safe_filename(req.archive_name, fallback="clippulse_shorts", ext=".zip")
    headers = {
        "Content-Disposition": _build_content_disposition(zip_name, "clippulse_shorts.zip", ext=".zip"),
    }
    return Response(content=buf.getvalue(), media_type="application/zip", headers=headers)


@app.get("/api/jobs/{job_id}", response_model=RenderJob)
def api_job_status(job_id: str) -> RenderJob:
    safe = _safe_id(job_id)
    with JOBS_LOCK:
        job = JOBS.get(safe)
        if job:
            return job
    meta_path = OUTPUT_DIR / f"{safe}.json"
    if meta_path.exists():
        return RenderJob(**json.loads(meta_path.read_text(encoding="utf-8")))
    raise HTTPException(status_code=404, detail="Задача не найдена.")


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str) -> dict:
    safe = _safe_id(job_id)
    killed = CANCEL_REGISTRY.cancel(safe)
    with JOBS_LOCK:
        job = JOBS.get(safe)
        if job and job.status not in ("done", "error"):
            job.status = "cancelled"
            job.stage = "Отменено пользователем."
    return {"cancelled": True, "job_id": safe, "killed_processes": killed}


@app.post("/api/jobs/{job_id}/rebuild", response_model=RenderJob)
def api_rebuild_job(job_id: str, patch: RebuildJobRequest) -> RenderJob:
    """1-click quick rebuild directly from a finished card (swap physics, title, subtitles, or crop in seconds)."""
    safe = _safe_id(job_id)
    req_path = OUTPUT_DIR / f"{safe}.req.json"
    if not req_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Рецепт быстрой пересборки не найден (доступно для роликов, созданных в версии 2.5+).",
        )
    try:
        base_req = RenderRequest.model_validate_json(req_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Не удалось прочитать настройки ролика: {exc}") from exc

    updates: dict = {}
    uniq_updates: dict = {}

    if patch.short_title is not None and patch.short_title.strip():
        updates["short_title"] = patch.short_title.strip()[:80]
    if patch.satisfying_bg is not None:
        uniq_updates["satisfying_bg"] = patch.satisfying_bg
        if patch.satisfying_bg == "off":
            updates["subtitle_position"] = "bottom"
        else:
            updates["subtitle_position"] = "center"
            if base_req.crop_mode == "crop":
                updates["crop_mode"] = "blur"
    if patch.subtitle_style is not None:
        updates["subtitle_style"] = patch.subtitle_style
    if patch.subtitle_accent_color is not None and patch.subtitle_accent_color.strip():
        updates["subtitle_accent_color"] = patch.subtitle_accent_color.strip()
    if patch.crop_mode is not None:
        updates["crop_mode"] = patch.crop_mode

    # Old autopilot recipes burned the title as a top banner over the first seconds (duplicates subtitles) -> drop it
    if base_req.uniqualization.top_hook_banner:
        uniq_updates["top_hook_banner"] = False

    if uniq_updates:
        updates["uniqualization"] = base_req.uniqualization.model_copy(update=uniq_updates)

    new_req = base_req.model_copy(update=updates)
    return _enqueue_render_job(new_req)


@app.get("/api/history", response_model=list[RenderJob])
def api_history() -> list[RenderJob]:
    return _load_saved_history()


@app.delete("/api/history/{job_id}")
def api_delete_history(job_id: str) -> dict:
    safe = _safe_id(job_id)
    mp4 = OUTPUT_DIR / f"{safe}.mp4"
    meta = OUTPUT_DIR / f"{safe}.json"
    req_f = OUTPUT_DIR / f"{safe}.req.json"
    cover = OUTPUT_DIR / f"{safe}_cover.jpg"
    srt = OUTPUT_DIR / f"{safe}.srt"
    removed = False
    for p in (mp4, meta, req_f, cover, srt):
        if p.exists():
            p.unlink()
            removed = True
    with JOBS_LOCK:
        JOBS.pop(safe, None)
    if not removed:
        raise HTTPException(status_code=404, detail="Видео не найдено.")
    return {"deleted": True, "job_id": safe}


@app.post("/api/jobs/{job_id}/cover")
def api_regenerate_cover(job_id: str, req: RegenerateCoverRequest) -> dict:
    safe = _safe_id(job_id)
    mp4 = OUTPUT_DIR / f"{safe}.mp4"
    if not mp4.exists():
        raise HTTPException(status_code=404, detail="Видеофайл не найден.")

    meta_path = OUTPUT_DIR / f"{safe}.json"
    meta: dict = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    title = (req.title or "").strip() or meta.get("short_title") or "ЛУЧШИЙ МОМЕНТ"
    aspect = meta.get("aspect_ratio") or "9:16"
    dur = float(meta.get("duration") or 10.0)
    cover_path = OUTPUT_DIR / f"{safe}_cover.jpg"

    res = generate_cover_image(
        video_path=mp4,
        cover_path=cover_path,
        title=title,
        aspect_ratio=aspect,
        duration=dur,
        subtitle_font=req.subtitle_font,
        subtitle_accent_color=req.subtitle_accent_color,
        frame_time=req.frame_time,
    )
    if not res:
        raise HTTPException(status_code=500, detail="Не удалось сгенерировать обложку.")

    cover_url = f"/api/videos/{safe}_cover.jpg"
    if meta:
        meta["cover_url"] = cover_url
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    _update_job(safe, cover_url=cover_url)
    return {"cover_url": cover_url, "frame_time": req.frame_time}


@app.get("/api/videos/{job_id}_cover.jpg")
def api_get_cover(job_id: str, download: bool = Query(default=False)) -> FileResponse:
    safe = _safe_id(job_id)
    cover = OUTPUT_DIR / f"{safe}_cover.jpg"
    if not cover.exists():
        raise HTTPException(status_code=404, detail="Обложка не найдена.")
    headers = {}
    if download:
        filename = f"cover_{safe}.jpg"
        meta = OUTPUT_DIR / f"{safe}.json"
        if meta.exists():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                if data.get("short_title"):
                    filename = _safe_filename(data["short_title"], fallback=f"cover_{safe}", ext="_cover.jpg")
            except Exception:
                pass
        headers["Content-Disposition"] = _build_content_disposition(filename, f"cover_{safe}.jpg", ext=".jpg")
    return FileResponse(cover, media_type="image/jpeg", headers=headers)


@app.get("/api/videos/{job_id}.srt")
def api_get_job_srt(job_id: str, download: bool = Query(default=True)) -> FileResponse:
    safe = _safe_id(job_id)
    srt = OUTPUT_DIR / f"{safe}.srt"
    if not srt.exists():
        raise HTTPException(status_code=404, detail="SRT-файл не найден.")
    headers = {}
    if download:
        filename = f"subtitles_{safe}.srt"
        meta = OUTPUT_DIR / f"{safe}.json"
        if meta.exists():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                if data.get("short_title"):
                    filename = _safe_filename(data["short_title"], fallback=f"subtitles_{safe}", ext=".srt")
            except Exception:
                pass
        headers["Content-Disposition"] = _build_content_disposition(filename, f"subtitles_{safe}.srt", ext=".srt")
    return FileResponse(srt, media_type="application/x-subrip; charset=utf-8", headers=headers)


@app.get("/api/videos/{job_id}.mp4")
def api_get_video(job_id: str, download: bool = Query(default=False)) -> FileResponse:
    safe = _safe_id(job_id)
    mp4 = OUTPUT_DIR / f"{safe}.mp4"
    if not mp4.exists():
        raise HTTPException(status_code=404, detail="Видеофайл не найден.")
    filename = f"short_{safe}.mp4"
    meta = OUTPUT_DIR / f"{safe}.json"
    if meta.exists():
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
            if data.get("download_filename"):
                filename = data["download_filename"]
        except Exception:
            pass
    headers = {}
    if download:
        headers["Content-Disposition"] = _build_content_disposition(filename, f"short_{safe}.mp4")
    return FileResponse(mp4, media_type="video/mp4", headers=headers)


# ===== Channel Profiles (Presets) =====
def _load_custom_profiles() -> list[ChannelProfile]:
    if not PROFILES_FILE.exists():
        return []
    try:
        raw = json.loads(PROFILES_FILE.read_text(encoding="utf-8"))
        return [ChannelProfile(**item) for item in raw if isinstance(item, dict)]
    except Exception:
        return []


def _save_custom_profiles(items: list[ChannelProfile]) -> None:
    PROFILES_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROFILES_FILE.write_text(
        json.dumps([p.model_dump() for p in items], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


@app.get("/api/profiles", response_model=list[ChannelProfile])
def api_list_profiles() -> list[ChannelProfile]:
    with PROFILES_LOCK:
        return [*BUILTIN_PROFILES, *_load_custom_profiles()]


@app.post("/api/profiles", response_model=ChannelProfile)
def api_save_profile(req: SaveProfileRequest) -> ChannelProfile:
    clean_name = req.name.strip()[:64]
    if not clean_name:
        raise HTTPException(status_code=400, detail="Укажите название профиля канала.")
    now_iso = datetime.now(timezone.utc).isoformat()
    with PROFILES_LOCK:
        custom = _load_custom_profiles()
        existing = next((p for p in custom if p.name.lower() == clean_name.lower()), None)
        if existing is not None:
            existing.name = clean_name
            existing.settings = dict(req.settings)
            existing.updated_at = now_iso
            saved = existing
        else:
            saved = ChannelProfile(
                profile_id=f"prof_{uuid.uuid4().hex[:8]}",
                name=clean_name,
                builtin=False,
                settings=dict(req.settings),
                updated_at=now_iso,
            )
            custom.append(saved)
        _save_custom_profiles(custom)
    return saved


@app.delete("/api/profiles/{profile_id}")
def api_delete_profile(profile_id: str) -> dict:
    safe = _safe_id(profile_id)
    if safe.startswith("builtin_"):
        raise HTTPException(status_code=400, detail="Встроенные профили нельзя удалить.")
    with PROFILES_LOCK:
        custom = _load_custom_profiles()
        kept = [p for p in custom if p.profile_id != safe]
        if len(kept) == len(custom):
            raise HTTPException(status_code=404, detail="Профиль не найден.")
        _save_custom_profiles(kept)
    return {"deleted": True, "profile_id": safe}


# ===== Batch URL Queue + Auto Viral Score Filter =====
def _sync_queue_pack_statuses(qjob: BatchQueueJob) -> None:
    rendered = 0
    for item in qjob.items:
        for pk in item.packs:
            if pk.job_id:
                with JOBS_LOCK:
                    rj = JOBS.get(pk.job_id)
                if rj is not None:
                    pk.status = rj.status
                    pk.progress = rj.progress
                    pk.output_url = rj.output_url
                    pk.download_filename = rj.download_filename
                    pk.error = rj.error
            if pk.status == "done":
                rendered += 1
    qjob.rendered_count = rendered


def _run_batch_queue(queue_id: str, req: BatchQueueRequest) -> None:
    with QUEUE_LOCK:
        qjob = QUEUE_JOBS.get(queue_id)
        if qjob is None:
            return
        qjob.status = "running"

    cookies_file = COOKIES_FILE if COOKIES_FILE.exists() else None
    for idx in range(len(qjob.items)):
        with QUEUE_LOCK:
            item = qjob.items[idx]
            item.status = "analyzing"
            item.stage = "Загрузка данных и анализ моментов..."

        try:
            video, transcript, heatmap, chapters = fetch_video_bundle(
                item.url,
                cookies_browser=req.cookies_browser,
                proxy_url=req.proxy_url,
                cookies_file=cookies_file,
            )
            with QUEUE_LOCK:
                item.video_id = video.video_id
                item.title = video.title
                item.stage = "Оценка виральности (0–100)..."

            if CANCEL_REGISTRY.is_cancelled(queue_id):
                break

            def _q_progress(_pct: int, msg: str) -> None:
                with QUEUE_LOCK:
                    item.stage = msg

            transcript, signals = _prepare_deep_analysis(
                video,
                transcript,
                cookies_browser=req.cookies_browser,
                proxy_url=req.proxy_url,
                cancel_key=queue_id,
                progress=_q_progress,
            )
            if CANCEL_REGISTRY.is_cancelled(queue_id):
                break
            _, _, _, _, _, packs = asyncio.run(
                analyze_video(
                    video=video,
                    transcript=transcript,
                    heatmap=heatmap,
                    chapters=chapters,
                    target_duration=req.target_duration,
                    mode=req.mode,
                    shorts_count=req.shorts_count,
                    niche_preset=req.niche_preset,
                    custom_prompt=req.custom_prompt,
                    gemini_api_key=req.gemini_api_key,
                    gemini_model=req.gemini_model,
                    local_llm_url=req.local_llm_url,
                    local_llm_model=req.local_llm_model,
                    pacing_mode=req.pacing_mode,
                    signals=signals,
                )
            )
            packs = packs or []
            accepted_job_ids: list[str] = []
            pack_results: list[QueuePackResult] = []

            for pk in packs:
                vm = pk.viral_metrics
                score = int(vm.overall_score) if vm else int(pk.score or 0)
                prob = int(vm.viral_probability) if vm else score
                grade = vm.grade if vm else ("A" if score >= 78 else "B")
                ok = score >= req.min_viral_score and len(pk.clips) > 0

                pr = QueuePackResult(
                    pack_id=pk.pack_id,
                    short_title=pk.short_title,
                    score=score,
                    viral_probability=prob,
                    grade=grade,
                    accepted=ok,
                    status="queued" if ok else "skipped",
                )
                if ok:
                    r_req = RenderRequest(
                        url=video.url,
                        video_id=video.video_id,
                        video_title=video.title,
                        short_title=pk.short_title or video.title,
                        source_type="youtube",
                        video_duration=video.duration,
                        clips=[RenderClipInput(start=c.start, end=c.end, title=c.title) for c in pk.clips],
                        aspect_ratio=req.aspect_ratio,
                        crop_mode=req.crop_mode,
                        burn_subtitles=req.burn_subtitles and bool(transcript),
                        subtitle_style=req.subtitle_style,
                        subtitle_position=req.subtitle_position,
                        subtitle_scale=req.subtitle_scale,
                        subtitle_font=req.subtitle_font,
                        subtitle_accent_color=req.subtitle_accent_color,
                        subtitle_animation=req.subtitle_animation,
                        subtitle_smart_highlight=req.subtitle_smart_highlight,
                        subtitle_auto_emoji=req.subtitle_auto_emoji,
                        remove_silence=req.remove_silence,
                        silence_threshold_db=req.silence_threshold_db,
                        min_silence_sec=req.min_silence_sec,
                        audio_crossfade=req.audio_crossfade,
                        loudnorm=req.loudnorm,
                        music_file=req.music_file,
                        music_volume_db=req.music_volume_db,
                        music_ducking=req.music_ducking,
                        watermark_file=req.watermark_file,
                        watermark_position=req.watermark_position,
                        watermark_opacity=req.watermark_opacity,
                        watermark_scale=req.watermark_scale,
                        encoder_mode=req.encoder_mode,
                        partial_download=req.partial_download,
                        cookies_browser=req.cookies_browser,
                        proxy_url=req.proxy_url,
                        description=pk.description,
                        hashtags=pk.hashtags,
                        pinned_comment=pk.pinned_comment,
                        title_variants=list(pk.title_variants or []),
                        viral_metrics=pk.viral_metrics,
                        uniqualization=req.uniqualization,
                        transcript=transcript,
                    )
                    rj = _enqueue_render_job(r_req, batch_id=queue_id, pack_id=pk.pack_id)
                    CANCEL_REGISTRY.link(queue_id, rj.job_id)
                    pr.job_id = rj.job_id
                    accepted_job_ids.append(rj.job_id)
                pack_results.append(pr)

            with QUEUE_LOCK:
                item.packs = pack_results
                qjob.accepted_count += len(accepted_job_ids)
                qjob.skipped_count += sum(1 for p in pack_results if not p.accepted)
                if not accepted_job_ids:
                    item.status = "skipped"
                    item.stage = f"Отсеяно по порогу (все ролики < {req.min_viral_score}/100)"
                else:
                    item.status = "rendering"
                    item.stage = f"Сборка {len(accepted_job_ids)} отобранных шортсов..."

            # Wait for accepted renders of this video to complete before moving to next URL
            if accepted_job_ids:
                while True:
                    if CANCEL_REGISTRY.is_cancelled(queue_id):
                        break
                    all_finished = True
                    with QUEUE_LOCK:
                        _sync_queue_pack_statuses(qjob)
                        for p in item.packs:
                            if p.job_id and p.status not in ("done", "error", "cancelled"):
                                all_finished = False
                    if all_finished:
                        break
                    time.sleep(0.75)

                with QUEUE_LOCK:
                    _sync_queue_pack_statuses(qjob)
                    ok_renders = sum(1 for p in item.packs if p.status == "done")
                    item.status = "done" if ok_renders > 0 else "error"
                    item.stage = f"Готово: собрано {ok_renders} из {len(accepted_job_ids)}"
        except Exception as exc:
            with QUEUE_LOCK:
                item.status = "error"
                item.error = str(exc)
                item.stage = "Ошибка обработки ссылки"
        finally:
            with QUEUE_LOCK:
                qjob.processed_urls += 1
                _sync_queue_pack_statuses(qjob)

    with QUEUE_LOCK:
        _sync_queue_pack_statuses(qjob)
        qjob.status = "cancelled" if CANCEL_REGISTRY.is_cancelled(queue_id) else "done"
    CANCEL_REGISTRY.cleanup(queue_id)


@app.post("/api/queue/batch", response_model=BatchQueueJob)
def api_start_batch_queue(req: BatchQueueRequest) -> BatchQueueJob:
    clean_urls: list[str] = []
    seen: set[str] = set()
    for raw in req.urls:
        u = (raw or "").strip()
        if u and u not in seen:
            seen.add(u)
            clean_urls.append(u)
    clean_urls = clean_urls[:10]
    if not clean_urls:
        raise HTTPException(status_code=400, detail="Добавьте хотя бы одну ссылку YouTube в очередь.")

    queue_id = f"q_{uuid.uuid4().hex[:8]}"
    qjob = BatchQueueJob(
        queue_id=queue_id,
        status="queued",
        min_viral_score=req.min_viral_score,
        total_urls=len(clean_urls),
        items=[QueueVideoItem(url=u) for u in clean_urls],
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    with QUEUE_LOCK:
        QUEUE_JOBS[queue_id] = qjob

    t = threading.Thread(target=_run_batch_queue, args=(queue_id, req), daemon=True)
    t.start()
    return qjob


@app.post("/api/queue/{queue_id}/cancel")
def api_cancel_batch_queue(queue_id: str) -> dict:
    safe = _safe_id(queue_id)
    killed = CANCEL_REGISTRY.cancel(safe)
    with QUEUE_LOCK:
        qjob = QUEUE_JOBS.get(safe)
        if qjob and qjob.status not in ("done", "error"):
            qjob.status = "cancelled"
    return {"cancelled": True, "queue_id": safe, "killed_processes": killed}


@app.get("/api/queue/{queue_id}", response_model=BatchQueueJob)
def api_get_batch_queue(queue_id: str) -> BatchQueueJob:
    safe = _safe_id(queue_id)
    with QUEUE_LOCK:
        qjob = QUEUE_JOBS.get(safe)
        if qjob is None:
            raise HTTPException(status_code=404, detail="Очередь не найдена.")
        _sync_queue_pack_statuses(qjob)
        return qjob.model_copy(deep=True)


# ===== Full Autopilot (1-Click Ready-to-Publish Shorts Factory) =====
_AUTOPILOT_PHYSICS_ORDER = ["rings", "battle", "multiply", "race", "plinko", "spikes", "grow", "gap", "traps"]
_AUTOPILOT_ACCENTS = ["#FFE500", "#39FF14", "#00E5FF", "#FF8C00", "#FF3B5C"]


def _choose_autopilot_packaging(
    style: str,
    scene_profile: str,
    idx: int,
    has_transcript: bool,
    run_seed: int,
) -> dict:
    """
    Automatically pick the best framing, physics animation, subtitle style, and retention polish
    per Short so every generated Short is genuinely publish-ready and visually distinct.
    """
    sat_idx = (run_seed + idx) % len(_AUTOPILOT_PHYSICS_ORDER)
    sat_mode = _AUTOPILOT_PHYSICS_ORDER[sat_idx]
    sat_short = SATISFYING_MODES[sat_mode]["short"]
    accent = _AUTOPILOT_ACCENTS[idx % len(_AUTOPILOT_ACCENTS)]

    use_physics = False
    sat_split = "50_50"
    crop_mode = "smart"
    sub_style = "hormozi"
    sub_font = "Impact"
    sub_pos = "bottom"
    remove_silence = False
    badge_parts: list[str] = []

    if scene_profile == "wide":
        # Cartoons, anime, gameplay, movies: preserve 100% of the wide scene (never chop characters!)
        if style in ("auto", "physics"):
            use_physics = True
            crop_mode = "blur"
            sat_split = "50_50"
            sub_pos = "center"
            badge_parts.append(f"🎮 {sat_short}")
            badge_parts.append("Широкий кадр")
        else:
            crop_mode = "blur"
            sub_pos = "bottom"
            badge_parts.append("Широкий кадр + Blur")
    elif scene_profile == "split":
        # 2-speaker podcast/interview
        if style == "physics":
            use_physics = True
            crop_mode = "smart"
            sat_split = "50_50"
            sub_pos = "center"
            remove_silence = has_transcript
            badge_parts.append(f"🎮 {sat_short}")
            badge_parts.append("Face AI")
        else:
            crop_mode = "split"
            sub_style = "karaoke"
            sub_font = "Bahnschrift"
            sub_pos = "center"
            remove_silence = has_transcript
            badge_parts.append("👥 2 спикера")
    else:
        # 1 human speaker (talking head / vlog / expert)
        remove_silence = has_transcript
        if style == "physics" or (style == "auto" and idx % 2 == 1):
            use_physics = True
            crop_mode = "smart"
            sat_split = "58_42"
            sub_pos = "center"
            badge_parts.append("🎯 Face AI")
            badge_parts.append(f"🎮 {sat_short}")
        else:
            crop_mode = "smart"
            sub_style = "hormozi" if idx % 2 == 0 else "karaoke"
            sub_font = "Impact" if sub_style == "hormozi" else "Bahnschrift"
            sub_pos = "bottom"
            badge_parts.append("🎯 Face AI")

    if has_transcript:
        badge_parts.append("Hormozi" if sub_style == "hormozi" else "Караоке")
    badge_parts.append("SFX")

    uniq = UniqualizationOptions(
        enabled=True,
        preset="custom",
        mirror_flip=False,
        zoom_crop=(crop_mode != "blur"),
        ken_burns=False,
        color_grade=True,
        speed=1.04,
        audio_pitch=False,
        progress_bar=True,
        top_hook_banner=False,
        hook_banner_duration=3.0,
        sfx_transitions=True,
        seamless_loop=False,
        strip_metadata=True,
        satisfying_bg=sat_mode if use_physics else "off",
        satisfying_split=sat_split,
        satisfying_audio=True,
        satisfying_audio_db=-18.0,
    )

    return {
        "crop_mode": crop_mode,
        "subtitle_style": sub_style,
        "subtitle_font": sub_font,
        "subtitle_accent_color": accent,
        "subtitle_position": sub_pos,
        "subtitle_scale": "md",
        "subtitle_animation": True,
        "subtitle_smart_highlight": True,
        "subtitle_auto_emoji": True,
        "remove_silence": remove_silence,
        "loudnorm": True,
        "uniqualization": uniq,
        "satisfying_mode": sat_mode if use_physics else None,
        "style_badge": " • ".join(badge_parts),
    }


def _save_autopilot_run_to_disk(run: AutopilotRun) -> None:
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / f"autopilot_{_safe_id(run.run_id)}.json"
        path.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    except Exception:
        pass


def _sync_autopilot_run(run: AutopilotRun) -> None:
    if not run.items:
        return
    total_pct = 0
    done_cnt = 0
    err_cnt = 0
    cancel_cnt = 0
    first_err: Optional[str] = None
    for it in run.items:
        if it.job_id:
            with JOBS_LOCK:
                rj = JOBS.get(it.job_id)
            if rj is not None:
                it.status = rj.status
                it.progress = rj.progress
                it.stage = rj.stage
                it.output_url = rj.output_url
                it.cover_url = rj.cover_url
                it.srt_url = rj.srt_url
                it.download_filename = rj.download_filename
                it.duration = rj.duration
                it.error = rj.error
                it.can_rebuild = rj.can_rebuild
                if rj.viral_metrics is not None:
                    it.viral_metrics = rj.viral_metrics
        total_pct += it.progress
        if it.status == "done":
            done_cnt += 1
        elif it.status == "cancelled":
            cancel_cnt += 1
        elif it.status == "error":
            err_cnt += 1
            if not first_err and it.error:
                first_err = it.error

    if run.status == "rendering":
        avg = total_pct / max(1, len(run.items))
        run.progress = min(99, max(42, int(42 + avg * 0.57)))
        run.stage = f"Сборка готовых Shorts: {done_cnt} из {len(run.items)} готово..."
        if done_cnt + err_cnt + cancel_cnt >= len(run.items):
            run.items.sort(key=lambda x: (x.viral_metrics.overall_score if x.viral_metrics else 0), reverse=True)
            if CANCEL_REGISTRY.is_cancelled(run.run_id) and done_cnt == 0:
                run.status = "cancelled"
                run.progress = 100
                run.stage = "Отменено пользователем."
            elif done_cnt > 0:
                run.status = "done"
                run.progress = 100
                run.stage = f"Готово! Собрано {done_cnt} роликов — выберите лучшие ниже."
            else:
                run.status = "error"
                run.progress = 100
                run.stage = "Не удалось собрать видео."
                run.error = first_err or "Все задачи рендера завершились с ошибкой."
            _save_autopilot_run_to_disk(run)


def _run_autopilot_pipeline(
    run_id: str,
    req: AutopilotRequest,
    local_media_path: Optional[Path] = None,
    local_video_id: Optional[str] = None,
    local_orig_name: Optional[str] = None,
) -> None:
    def _set_run(**kwargs) -> None:
        with AUTOPILOT_LOCK:
            r = AUTOPILOT_RUNS.get(run_id)
            if r:
                for k, v in kwargs.items():
                    setattr(r, k, v)

    def _check_cancel() -> None:
        if CANCEL_REGISTRY.is_cancelled(run_id):
            raise JobCancelledError("Автопилот отменён пользователем.")

    try:
        _check_cancel()
        cookies_file = COOKIES_FILE if COOKIES_FILE.exists() else None
        if local_media_path is not None and local_video_id is not None:
            _set_run(status="analyzing", progress=10, stage="Чтение локального видеофайла...")
            thumb_path = UPLOADS_DIR / f"{local_video_id}.jpg"
            title_stem = Path(local_orig_name or local_media_path.name).stem[:120]
            video = inspect_local_video(local_media_path, local_video_id, title_stem, thumb_path)
            transcript = []
            heatmap = []
            chapters = []
        else:
            _set_run(status="analyzing", progress=10, stage="Загрузка данных видео и субтитров...")
            video, transcript, heatmap, chapters = fetch_video_bundle(
                req.url,
                cookies_browser=req.cookies_browser,
                proxy_url=req.proxy_url,
                cookies_file=cookies_file,
            )

        _check_cancel()
        _set_run(video=video, progress=12, stage="Подготовка глубокого анализа (аудио, кадр, речь)...")
        transcript, signals = _prepare_deep_analysis(
            video,
            transcript,
            local_media_path=local_media_path,
            cookies_browser=req.cookies_browser,
            proxy_url=req.proxy_url,
            cancel_key=run_id,
            progress=lambda pct, msg: _set_run(progress=pct, stage=msg),
        )
        display_heatmap = _display_heatmap(heatmap, signals)
        if display_heatmap and not video.has_heatmap:
            video.has_heatmap = True

        _check_cancel()
        _set_run(video=video, progress=24, stage="Поиск самых цепляющих моментов (хук → кульминация → развязка)...")
        mode_used, notice, short_title, overall_summary, clips, packs = asyncio.run(
            analyze_video(
                video=video,
                transcript=transcript,
                heatmap=heatmap,
                chapters=chapters,
                target_duration=req.target_duration,
                mode=req.mode,
                shorts_count=req.shorts_count,
                niche_preset=req.niche_preset,
                gemini_api_key=req.gemini_api_key,
                gemini_model=req.gemini_model,
                local_llm_url=req.local_llm_url,
                local_llm_model=req.local_llm_model,
                pacing_mode=req.pacing_mode,
                signals=signals,
            )
        )

        if not packs:
            raise RuntimeError("Не удалось найти подходящие фрагменты в этом видео.")

        _check_cancel()
        analysis_resp = AnalyzeResponse(
            video=video,
            analysis_mode_used=mode_used,
            notice=notice,
            short_title=short_title,
            overall_summary=overall_summary,
            clips=clips,
            shorts=packs,
            heatmap=display_heatmap,
            chapters=chapters,
            transcript=transcript,
            whisper_available=is_whisper_available(),
        )
        _set_run(analysis=analysis_resp, progress=26, stage="Быстрая загрузка видео (один проход для всех вариантов)...")

        target_packs = packs[:5]
        pack_clip_inputs: list[list[RenderClipInput]] = [
            [RenderClipInput(start=c.start, end=c.end, title=c.title) for c in pk.clips if c.end > c.start + 0.3]
            for pk in target_packs
        ]
        preloaded_by_pack: list[Optional[list[tuple[Path, float, float]]]] = [None] * len(target_packs)

        if local_media_path is not None:
            for pi, c_list in enumerate(pack_clip_inputs):
                preloaded_by_pack[pi] = [(local_media_path, float(c.start), float(c.end)) for c in c_list]
        else:
            flat_clips = [c for c_list in pack_clip_inputs for c in c_list]
            if flat_clips:
                def _auto_dl_cb(pct: int, msg: str) -> None:
                    mapped = int(26 + (max(0, min(50, pct)) / 50.0) * 11)
                    _set_run(progress=mapped, stage=msg)

                all_sources = download_clips_media(
                    url=video.url,
                    video_id=video.video_id,
                    clips=flat_clips,
                    cache_dir=CACHE_DIR,
                    partial_download=True,
                    video_duration=video.duration,
                    progress_cb=_auto_dl_cb,
                    cookies_browser=req.cookies_browser,
                    proxy_url=req.proxy_url,
                    cookies_file=cookies_file,
                    cancel_key=run_id,
                )
                cursor_s = 0
                for pi, c_list in enumerate(pack_clip_inputs):
                    ln = len(c_list)
                    preloaded_by_pack[pi] = all_sources[cursor_s : cursor_s + ln]
                    cursor_s += ln

        _check_cancel()

        # Priority 2: Clip-only fast Whisper for videos of ANY length (>3m, 1h, 3h!) that had ZERO YouTube captions!
        if not transcript and is_whisper_available():
            clip_entries: list[tuple[Path, float, float, float]] = []
            for pi, c_list in enumerate(pack_clip_inputs):
                srcs = preloaded_by_pack[pi] or []
                for clip_in, (sp, ls, le) in zip(c_list, srcs):
                    clip_entries.append((sp, ls, le, float(clip_in.start)))
            if clip_entries:
                try:
                    _set_run(progress=36, stage=f"Быстрые субтитры Whisper для {len(clip_entries)} выбранных клипов...")
                    w_lang, seg_cues = transcribe_clip_segments(
                        clip_entries=clip_entries,
                        ffmpeg_exe=get_ffmpeg_exe(),
                        model_size="auto",
                        progress_cb=lambda p, m: _set_run(progress=p, stage=m),
                        cancel_event=CANCEL_REGISTRY.get_event(run_id),
                    )
                    if seg_cues:
                        transcript = seg_cues
                        video.has_transcript = True
                        video.transcript_language = w_lang
                        video.transcript_source = "whisper"
                        video.has_word_timings = any(c.words for c in seg_cues)
                        analysis_resp.transcript = seg_cues
                        analysis_resp.video = video
                        # Upgrade generic pack titles with punchy spoken hooks from Whisper transcript!
                        for pi, pk in enumerate(target_packs):
                            pk.short_title = _build_hook_short_title(pk.clips, transcript, video, pi)
                        _set_run(analysis=analysis_resp, video=video)
                except Exception:
                    pass

        _check_cancel()
        _set_run(progress=41, stage="Определение типа кадра (лица / анимация / подкаст)...")

        # Classify the actual scene framing profile directly on the already-fetched first clip (zero extra download!)
        scene_profile = "wide"
        try:
            first_srcs = preloaded_by_pack[0] or []
            if first_srcs:
                sp, ss, se = first_srcs[0]
                probe = detect_scene_framing_profile(sp, ss, min(se, ss + 10.0), samples=4)
                scene_profile = probe["profile"]
        except Exception:
            scene_profile = "wide"

        scene_labels = {
            "wide": "Анимация / Широкий кадр → сохранён полный кадр + неоновая физика" if req.style != "clean" else "Широкий кадр → полный кадр с мягким размытием",
            "split": "2 спикера в кадре → подкаст Split-Screen",
            "smart": "Спикер в кадре → умный трекинг лица (Face AI)",
        }
        run_seed = int(uuid.uuid4().hex[:6], 16)

        items: list[AutopilotItem] = []
        for idx, pk in enumerate(target_packs):
            pkg = _choose_autopilot_packaging(
                style=req.style,
                scene_profile=scene_profile,
                idx=idx,
                has_transcript=bool(transcript),
                run_seed=run_seed,
            )
            # Re-score with the real applied Autopilot settings (subtitles, jump-cut, framing)
            vm = compute_local_viral_metrics(
                video=video,
                clips=pk.clips,
                transcript=transcript,
                heatmap=display_heatmap,
                short_title=pk.short_title,
                burn_subtitles=bool(transcript),
                remove_silence=pkg["remove_silence"],
                crop_mode=pkg["crop_mode"],
                aspect_ratio="9:16",
            )
            if pk.viral_metrics and pk.viral_metrics.scored_by == "ai":
                vm = pk.viral_metrics

            r_req = RenderRequest(
                url=video.url,
                video_id=video.video_id,
                video_title=video.title,
                short_title=pk.short_title or video.title,
                source_type=video.source_type,
                video_duration=video.duration,
                clips=pack_clip_inputs[idx],
                aspect_ratio="9:16",
                crop_mode=pkg["crop_mode"],
                burn_subtitles=bool(transcript),
                subtitle_style=pkg["subtitle_style"],
                subtitle_position=pkg["subtitle_position"],
                subtitle_scale=pkg["subtitle_scale"],
                subtitle_font=pkg["subtitle_font"],
                subtitle_accent_color=pkg["subtitle_accent_color"],
                subtitle_animation=pkg["subtitle_animation"],
                subtitle_smart_highlight=pkg["subtitle_smart_highlight"],
                subtitle_auto_emoji=pkg["subtitle_auto_emoji"],
                remove_silence=pkg["remove_silence"],
                audio_crossfade=True,
                loudnorm=pkg["loudnorm"],
                music_file=req.music_file or None,
                watermark_file=req.watermark_file or None,
                encoder_mode="auto",
                partial_download=True,
                cookies_browser=req.cookies_browser,
                proxy_url=req.proxy_url,
                description=pk.description,
                hashtags=pk.hashtags,
                pinned_comment=pk.pinned_comment,
                title_variants=list(pk.title_variants or []),
                viral_metrics=vm,
                uniqualization=pkg["uniqualization"],
                transcript=transcript,
            )
            rj = _enqueue_render_job(
                r_req,
                batch_id=run_id,
                pack_id=pk.pack_id,
                preloaded_sources=preloaded_by_pack[idx],
            )
            CANCEL_REGISTRY.link(run_id, rj.job_id)
            items.append(
                AutopilotItem(
                    pack_id=pk.pack_id,
                    job_id=rj.job_id,
                    short_title=pk.short_title,
                    summary=pk.summary,
                    style_badge=pkg["style_badge"],
                    satisfying_mode=pkg["satisfying_mode"],
                    crop_mode=pkg["crop_mode"],
                    status=rj.status,
                    progress=rj.progress,
                    stage=rj.stage,
                    description=pk.description,
                    hashtags=pk.hashtags,
                    pinned_comment=pk.pinned_comment,
                    title_variants=list(pk.title_variants or []),
                    viral_metrics=vm,
                )
            )

        _set_run(
            status="rendering",
            progress=42,
            detected_scene=scene_labels.get(scene_profile, ""),
            stage=f"Собираем {len(items)} готовых вариантов Shorts...",
            items=items,
        )
    except JobCancelledError:
        _set_run(status="cancelled", progress=100, stage="Отменено пользователем.")
        CANCEL_REGISTRY.cleanup(run_id)
    except Exception as exc:
        _set_run(status="error", progress=100, stage="Ошибка автопилота", error=str(exc))
        with AUTOPILOT_LOCK:
            failed_run = AUTOPILOT_RUNS.get(run_id)
            if failed_run is not None:
                _save_autopilot_run_to_disk(failed_run)


@app.post("/api/autopilot", response_model=AutopilotRun)
def api_start_autopilot(req: AutopilotRequest) -> AutopilotRun:
    run_id = f"auto_{uuid.uuid4().hex[:8]}"
    run = AutopilotRun(
        run_id=run_id,
        status="queued",
        progress=3,
        stage="Запуск автопилота...",
        style=req.style,
        pacing_mode=req.pacing_mode,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    with AUTOPILOT_LOCK:
        AUTOPILOT_RUNS[run_id] = run
        _prune_finished_store(AUTOPILOT_RUNS, max_items=60)

    t = threading.Thread(target=_run_autopilot_pipeline, args=(run_id, req), daemon=True)
    t.start()
    return run


@app.post("/api/autopilot/upload", response_model=AutopilotRun)
async def api_start_autopilot_upload(
    file: UploadFile = File(...),
    style: str = Form(default="auto"),
    pacing_mode: str = Form(default="story"),
    shorts_count: int = Form(default=3),
    target_duration: int = Form(default=45),
    niche_preset: str = Form(default="general"),
    mode: str = Form(default="auto"),
    gemini_api_key: Optional[str] = Form(default=None),
    gemini_model: str = Form(default=DEFAULT_GEMINI_MODEL),
    local_llm_url: Optional[str] = Form(default=None),
    local_llm_model: Optional[str] = Form(default=None),
    music_file: Optional[str] = Form(default=None),
    watermark_file: Optional[str] = Form(default=None),
) -> AutopilotRun:
    _prune_old_uploads(max_age_hours=24.0)
    orig_name = Path(file.filename or "local_video.mp4")
    ext = orig_name.suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="Поддерживаются видеофайлы: MP4, MKV, MOV, WEBM, AVI, M4V.")

    video_id = f"loc_{uuid.uuid4().hex[:10]}"
    media_path = UPLOADS_DIR / f"{video_id}{ext}"
    with media_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    safe_style = style if style in ("auto", "physics", "clean") else "auto"
    safe_pacing = pacing_mode if pacing_mode in ("story", "montage") else "story"
    req = AutopilotRequest(
        url=f"local://{video_id}",
        style=safe_style,
        pacing_mode=safe_pacing,
        shorts_count=max(1, min(5, int(shorts_count or 3))),
        target_duration=max(20, min(60, int(target_duration or 45))),
        niche_preset=niche_preset or "general",
        mode=mode if mode in ("auto", "ai", "local_llm", "local") else "auto",
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        local_llm_url=local_llm_url,
        local_llm_model=local_llm_model,
        music_file=music_file,
        watermark_file=watermark_file,
    )
    run_id = f"auto_{uuid.uuid4().hex[:8]}"
    run = AutopilotRun(
        run_id=run_id,
        status="queued",
        progress=3,
        stage="Файл загружен, запуск автопилота...",
        style=safe_style,
        pacing_mode=safe_pacing,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    with AUTOPILOT_LOCK:
        AUTOPILOT_RUNS[run_id] = run
        _prune_finished_store(AUTOPILOT_RUNS, max_items=60)

    t = threading.Thread(
        target=_run_autopilot_pipeline,
        args=(run_id, req, media_path, video_id, orig_name.name),
        daemon=True,
    )
    t.start()
    return run


@app.post("/api/autopilot/{run_id}/cancel")
def api_cancel_autopilot(run_id: str) -> dict:
    safe = _safe_id(run_id)
    killed = CANCEL_REGISTRY.cancel(safe)
    with AUTOPILOT_LOCK:
        run = AUTOPILOT_RUNS.get(safe)
        if run and run.status not in ("done", "error"):
            run.status = "cancelled"
            run.stage = "Отменено пользователем."
            for it in run.items:
                if it.status not in ("done", "error"):
                    it.status = "cancelled"
                    it.stage = "Отменено"
                    if it.job_id:
                        with JOBS_LOCK:
                            rj = JOBS.get(it.job_id)
                            if rj and rj.status not in ("done", "error"):
                                rj.status = "cancelled"
                                rj.stage = "Отменено пользователем."
    return {"cancelled": True, "run_id": safe, "killed_processes": killed}


@app.get("/api/autopilot/{run_id}", response_model=AutopilotRun)
def api_get_autopilot(run_id: str) -> AutopilotRun:
    safe = _safe_id(run_id)
    with AUTOPILOT_LOCK:
        run = AUTOPILOT_RUNS.get(safe)
        if run is None:
            disk_path = OUTPUT_DIR / f"autopilot_{safe}.json"
            if disk_path.exists():
                try:
                    run = AutopilotRun.model_validate_json(disk_path.read_text(encoding="utf-8"))
                    AUTOPILOT_RUNS[safe] = run
                except Exception:
                    run = None
        if run is None:
            raise HTTPException(status_code=404, detail="Сессия автопилота не найдена.")
        _sync_autopilot_run(run)
        return run.model_copy(deep=True)


if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
