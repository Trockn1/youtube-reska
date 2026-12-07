"""Health, storage, cache, cookies and studio assets endpoints."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from . import audio_events, paths
from .analyzer import probe_local_llm
from .models import (
    CacheStats,
    DEFAULT_GEMINI_MODEL,
    NICHE_PRESETS,
    SUPPORTED_COOKIE_BROWSERS,
    SUPPORTED_GEMINI_MODELS,
    SUPPORTED_SUBTITLE_FONTS,
    StorageStats,
)
from .ad_insert import AD_MAX_SECONDS, AD_MIN_SECONDS, probe_media
from .paths import ALLOWED_MUSIC_EXTS, ALLOWED_VIDEO_EXTS, ALLOWED_WM_EXTS
from .reframe_service import is_face_tracking_available
from .renderer import detect_best_video_encoder
from .satisfying_bg import SATISFYING_MODES
from .state import JOBS, JOBS_LOCK
from .web_common import _dir_bucket_stats, _list_asset_files, _load_saved_history, _safe_asset_name, _safe_id
from .whisper_service import is_whisper_available, whisper_info
from .youtube_service import clear_cache, get_cache_stats, get_ffmpeg_exe, get_ffmpeg_info

router = APIRouter()


@router.get("/api/health")
def health() -> dict:
    ffmpeg_exe, ffmpeg_source = get_ffmpeg_info()
    encoder_name, _ = detect_best_video_encoder(ffmpeg_exe)
    cache = get_cache_stats(paths.CACHE_DIR)
    storage = StorageStats(
        cache=_dir_bucket_stats(paths.CACHE_DIR),
        uploads=_dir_bucket_stats(paths.UPLOADS_DIR),
        outputs=_dir_bucket_stats(paths.OUTPUT_DIR),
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
        "has_cookies_file": paths.COOKIES_FILE.exists() and paths.COOKIES_FILE.stat().st_size > 20,
        "cache": cache.model_dump(),
        "storage": storage.model_dump(),
        "default_gemini_model": DEFAULT_GEMINI_MODEL,
        "supported_gemini_models": SUPPORTED_GEMINI_MODELS,
        "supported_subtitle_fonts": SUPPORTED_SUBTITLE_FONTS,
        "supported_cookie_browsers": SUPPORTED_COOKIE_BROWSERS,
        "niche_presets": {k: v["label"] for k, v in NICHE_PRESETS.items()},
        "satisfying_modes": SATISFYING_MODES,
        "music_files": _list_asset_files(paths.MUSIC_DIR, ALLOWED_MUSIC_EXTS),
        "watermark_files": _list_asset_files(paths.WATERMARK_DIR, ALLOWED_WM_EXTS),
        "ad_files": _list_asset_files(paths.ADS_DIR, ALLOWED_VIDEO_EXTS),
    }


@router.get("/api/llm/local/status")
async def api_local_llm_status(url: Optional[str] = Query(default=None)) -> dict:
    return await probe_local_llm(url)


@router.get("/api/storage", response_model=StorageStats)
def api_storage_stats() -> StorageStats:
    c = _dir_bucket_stats(paths.CACHE_DIR)
    u = _dir_bucket_stats(paths.UPLOADS_DIR)
    o = _dir_bucket_stats(paths.OUTPUT_DIR)
    return StorageStats(
        cache=c,
        uploads=u,
        outputs=o,
        total_mb=round(c.total_mb + u.total_mb + o.total_mb, 2),
    )


@router.delete("/api/uploads")
def api_clear_uploads() -> dict:
    removed = 0
    freed = 0
    if paths.UPLOADS_DIR.exists():
        for p in paths.UPLOADS_DIR.iterdir():
            if p.is_file():
                try:
                    freed += p.stat().st_size
                    p.unlink()
                    removed += 1
                except OSError:
                    pass
    return {"cleared": True, "removed_files": removed, "freed_mb": round(freed / (1024 * 1024), 2)}


@router.delete("/api/outputs/old")
def api_prune_old_outputs(keep_latest: int = Query(default=5, ge=0, le=100)) -> dict:
    history = _load_saved_history()
    to_remove = history[keep_latest:]
    removed_jobs = 0
    freed = 0
    for job in to_remove:
        safe = _safe_id(job.job_id)
        for p in (
            paths.OUTPUT_DIR / f"{safe}.mp4",
            paths.OUTPUT_DIR / f"{safe}.json",
            paths.OUTPUT_DIR / f"{safe}.req.json",
            paths.OUTPUT_DIR / f"{safe}_cover.jpg",
            paths.OUTPUT_DIR / f"{safe}.srt",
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
    auto_files = sorted(paths.OUTPUT_DIR.glob("autopilot_*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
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


@router.post("/api/outputs/open-folder")
def api_open_outputs_folder() -> dict:
    folder = paths.OUTPUT_DIR.resolve()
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


@router.get("/api/cache", response_model=CacheStats)
def api_cache_stats() -> CacheStats:
    return get_cache_stats(paths.CACHE_DIR)


@router.delete("/api/cache")
def api_clear_cache() -> dict:
    res = clear_cache(paths.CACHE_DIR)
    stats = get_cache_stats(paths.CACHE_DIR)
    return {
        "cleared": True,
        "removed_files": res["removed_files"],
        "freed_mb": round(res["freed_bytes"] / (1024 * 1024), 2),
        "cache": stats.model_dump(),
    }


# ===== Cookies.txt Management =====
@router.post("/api/settings/cookies")
async def api_upload_cookies(file: UploadFile = File(...)) -> dict:
    content = await file.read()
    if len(content) < 20:
        raise HTTPException(status_code=400, detail="Файл cookies.txt пуст или слишком мал.")
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Файл cookies.txt слишком большой (> 5 МБ).")
    paths.COOKIES_FILE.write_bytes(content)
    return {"has_cookies_file": True, "size_bytes": len(content)}


@router.delete("/api/settings/cookies")
def api_delete_cookies() -> dict:
    if paths.COOKIES_FILE.exists():
        paths.COOKIES_FILE.unlink()
    return {"has_cookies_file": False}


# ===== Studio Assets (Music, Watermarks & Ads) =====
@router.get("/api/assets")
def api_list_assets() -> dict:
    return {
        "music": _list_asset_files(paths.MUSIC_DIR, ALLOWED_MUSIC_EXTS),
        "watermarks": _list_asset_files(paths.WATERMARK_DIR, ALLOWED_WM_EXTS),
        "ads": _list_asset_files(paths.ADS_DIR, ALLOWED_VIDEO_EXTS),
    }


@router.post("/api/assets/music")
async def api_upload_music(file: UploadFile = File(...)) -> dict:
    safe_name = _safe_asset_name(file.filename or "track.mp3")
    if Path(safe_name).suffix.lower() not in ALLOWED_MUSIC_EXTS:
        raise HTTPException(status_code=400, detail="Поддерживаются аудиофайлы: MP3, WAV, M4A, AAC, OGG, FLAC.")
    dest = paths.MUSIC_DIR / safe_name
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    return {"filename": safe_name, "music": _list_asset_files(paths.MUSIC_DIR, ALLOWED_MUSIC_EXTS)}


@router.delete("/api/assets/music/{filename}")
def api_delete_music(filename: str) -> dict:
    safe = _safe_asset_name(filename)
    target = paths.MUSIC_DIR / safe
    if target.exists():
        target.unlink()
    return {"deleted": True, "music": _list_asset_files(paths.MUSIC_DIR, ALLOWED_MUSIC_EXTS)}


@router.post("/api/assets/watermark")
async def api_upload_watermark(file: UploadFile = File(...)) -> dict:
    safe_name = _safe_asset_name(file.filename or "logo.png")
    if Path(safe_name).suffix.lower() not in ALLOWED_WM_EXTS:
        raise HTTPException(status_code=400, detail="Для логотипа поддерживаются PNG и WEBP с прозрачностью.")
    dest = paths.WATERMARK_DIR / safe_name
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    return {"filename": safe_name, "watermarks": _list_asset_files(paths.WATERMARK_DIR, ALLOWED_WM_EXTS)}


@router.delete("/api/assets/watermark/{filename}")
def api_delete_watermark(filename: str) -> dict:
    safe = _safe_asset_name(filename)
    target = paths.WATERMARK_DIR / safe
    if target.exists():
        target.unlink()
    return {"deleted": True, "watermarks": _list_asset_files(paths.WATERMARK_DIR, ALLOWED_WM_EXTS)}


@router.get("/api/assets/watermarks/{filename}")
def api_get_watermark(filename: str) -> FileResponse:
    safe = _safe_asset_name(filename)
    target = paths.WATERMARK_DIR / safe
    if not target.exists():
        raise HTTPException(status_code=404, detail="Логотип не найден.")
    return FileResponse(target)


@router.post("/api/assets/ad")
async def api_upload_ad(file: UploadFile = File(...)) -> dict:
    safe_name = _safe_asset_name(file.filename or "ad.mp4")
    if Path(safe_name).suffix.lower() not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="Рекламный ролик: MP4, MKV, MOV, WEBM, AVI или M4V.")
    dest = paths.ADS_DIR / safe_name
    tmp = paths.ADS_DIR / f".upload_{safe_name}"
    try:
        with tmp.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        info = probe_media(get_ffmpeg_exe(), tmp)
        if not info.has_video or info.width <= 0 or info.height <= 0:
            raise HTTPException(status_code=400, detail="В файле нет видео — рекламу нужно загрузить видеороликом.")
        if info.duration < AD_MIN_SECONDS:
            raise HTTPException(status_code=400, detail="Рекламный ролик короче секунды.")
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    note = None
    if info.duration > AD_MAX_SECONDS:
        note = f"Ролик длиннее {int(AD_MAX_SECONDS)} с — в Shorts войдут первые {int(AD_MAX_SECONDS)} с."
    return {
        "filename": safe_name,
        "duration": round(info.duration, 2),
        "width": info.width,
        "height": info.height,
        "has_audio": info.has_audio,
        "note": note,
        "ads": _list_asset_files(paths.ADS_DIR, ALLOWED_VIDEO_EXTS),
    }


@router.delete("/api/assets/ad/{filename}")
def api_delete_ad(filename: str) -> dict:
    safe = _safe_asset_name(filename)
    target = paths.ADS_DIR / safe
    if target.exists():
        target.unlink()
    return {"deleted": True, "ads": _list_asset_files(paths.ADS_DIR, ALLOWED_VIDEO_EXTS)}


@router.get("/api/assets/ads/{filename}")
def api_get_ad(filename: str) -> FileResponse:
    safe = _safe_asset_name(filename)
    target = paths.ADS_DIR / safe
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Рекламный ролик не найден.")
    return FileResponse(target)
