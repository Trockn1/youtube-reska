from __future__ import annotations

import asyncio
import io
import json
import os
import re
import shutil
import threading
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .analyzer import analyze_video, compute_local_viral_metrics, score_short_cut
from .models import (
    DEFAULT_GEMINI_MODEL,
    NICHE_PRESETS,
    SUPPORTED_COOKIE_BROWSERS,
    SUPPORTED_GEMINI_MODELS,
    SUPPORTED_SUBTITLE_FONTS,
    AnalyzeRequest,
    AnalyzeResponse,
    BatchRenderRequest,
    BatchRenderResponse,
    CacheStats,
    ClipSegment,
    ExportSrtRequest,
    ExportZipRequest,
    RegenerateCoverRequest,
    RenderJob,
    RenderRequest,
    ScoreRequest,
    TranscribeJob,
    TranscribeRequest,
    VideoMeta,
    ViralMetrics,
)
from .reframe_service import is_face_tracking_available
from .renderer import (
    detect_best_video_encoder,
    generate_cover_image,
    generate_srt_text,
    render_short_video,
)
from .satisfying_bg import SATISFYING_MODES
from .whisper_service import is_whisper_available, transcribe_media
from .youtube_service import (
    clear_cache,
    download_audio_cached,
    download_clips_media,
    fetch_video_bundle,
    get_cache_stats,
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
STATIC_DIR = BASE_DIR / "static"

for _d in (CACHE_DIR, OUTPUT_DIR, UPLOADS_DIR, MUSIC_DIR, WATERMARK_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ALLOWED_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
ALLOWED_MUSIC_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
ALLOWED_WM_EXTS = {".png", ".webp"}

try:
    app = FastAPI(
        title="ClipPulse — YouTube & Local to 1-Min Video Studio",
        version="2.2.0",
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )
except TypeError:
    app = FastAPI(title="ClipPulse — YouTube & Local to 1-Min Video Studio", version="2.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: dict[str, RenderJob] = {}
JOBS_LOCK = threading.Lock()
RENDER_SEMAPHORE = threading.Semaphore(2)

TRANSCRIBE_JOBS: dict[str, TranscribeJob] = {}
TRANSCRIBE_LOCK = threading.Lock()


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


def _load_saved_history() -> list[RenderJob]:
    items: list[RenderJob] = []
    for meta_file in OUTPUT_DIR.glob("*.json"):
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            job = RenderJob(**data)
            mp4 = OUTPUT_DIR / f"{job.job_id}.mp4"
            if mp4.exists():
                items.append(job)
        except Exception:
            continue
    items.sort(key=lambda j: j.created_at, reverse=True)
    return items


@app.get("/api/health")
def health() -> dict:
    ffmpeg_exe, ffmpeg_source = get_ffmpeg_info()
    encoder_name, _ = detect_best_video_encoder(ffmpeg_exe)
    cache = get_cache_stats(CACHE_DIR)
    return {
        "status": "ok",
        "version": "2.2.0",
        "has_env_gemini_key": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "whisper_available": is_whisper_available(),
        "face_tracking_available": is_face_tracking_available(),
        "ffmpeg_source": ffmpeg_source,
        "detected_encoder": encoder_name,
        "has_cookies_file": COOKIES_FILE.exists() and COOKIES_FILE.stat().st_size > 20,
        "cache": cache.model_dump(),
        "default_gemini_model": DEFAULT_GEMINI_MODEL,
        "supported_gemini_models": SUPPORTED_GEMINI_MODELS,
        "supported_subtitle_fonts": SUPPORTED_SUBTITLE_FONTS,
        "supported_cookie_browsers": SUPPORTED_COOKIE_BROWSERS,
        "niche_presets": {k: v["label"] for k, v in NICHE_PRESETS.items()},
        "satisfying_modes": SATISFYING_MODES,
        "music_files": _list_asset_files(MUSIC_DIR, ALLOWED_MUSIC_EXTS),
        "watermark_files": _list_asset_files(WATERMARK_DIR, ALLOWED_WM_EXTS),
    }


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
    niche_preset: str = Form(default="general"),
    custom_prompt: Optional[str] = Form(default=None),
    gemini_api_key: Optional[str] = Form(default=None),
    gemini_model: str = Form(default=DEFAULT_GEMINI_MODEL),
) -> AnalyzeResponse:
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

    mode_used, notice, short_title, summary, clips, shorts = await analyze_video(
        video=video,
        transcript=[],
        heatmap=[],
        chapters=[],
        target_duration=max(15, min(60, target_duration)),
        mode=mode if mode in ("auto", "ai", "local") else "auto",
        shorts_count=max(1, min(5, shorts_count)),
        niche_preset=niche_preset,
        custom_prompt=custom_prompt,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
    )

    hint = "Локальный файл загружен! Нажмите «Распознать (Whisper)», чтобы получить точные субтитры и умный подбор хайлайтов по речи."
    combined_notice = f"{notice} • {hint}" if notice else hint

    return AnalyzeResponse(
        video=video,
        analysis_mode_used=mode_used,
        notice=combined_notice,
        short_title=short_title,
        overall_summary=summary,
        clips=clips,
        shorts=shorts,
        heatmap=[],
        chapters=[],
        transcript=[],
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
    )

    return AnalyzeResponse(
        video=video,
        analysis_mode_used=mode_used,
        notice=notice,
        short_title=short_title,
        overall_summary=summary,
        clips=clips,
        shorts=shorts,
        heatmap=heatmap,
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
            video.has_word_timings = any(bool(c.words) for c in cues)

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
                heatmap=heatmap,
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


def _run_render_pipeline(job_id: str, req: RenderRequest) -> None:
    with RENDER_SEMAPHORE:
        try:
            valid_clips = [c for c in req.clips if c.end > c.start + 0.3]
            _update_job(job_id, status="downloading", progress=5, stage="Подготовка медиафайлов...")

            if req.source_type == "local":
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
                )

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
            output_path = OUTPUT_DIR / f"{job_id}.mp4"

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
            )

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
            )
            with JOBS_LOCK:
                job = JOBS[job_id]
                meta_path = OUTPUT_DIR / f"{job_id}.json"
                meta_path.write_text(job.model_dump_json(indent=2), encoding="utf-8")

        except Exception as exc:
            _update_job(
                job_id,
                status="error",
                stage="Ошибка при создании видео",
                error=str(exc),
            )


def _enqueue_render_job(req: RenderRequest, batch_id: str | None = None, pack_id: str | None = None) -> RenderJob:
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
        viral_metrics=viral_metrics,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    with JOBS_LOCK:
        JOBS[job_id] = job

    worker = threading.Thread(target=_run_render_pipeline, args=(job_id, req_clean), daemon=True)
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


@app.get("/api/history", response_model=list[RenderJob])
def api_history() -> list[RenderJob]:
    return _load_saved_history()


@app.delete("/api/history/{job_id}")
def api_delete_history(job_id: str) -> dict:
    safe = _safe_id(job_id)
    mp4 = OUTPUT_DIR / f"{safe}.mp4"
    meta = OUTPUT_DIR / f"{safe}.json"
    cover = OUTPUT_DIR / f"{safe}_cover.jpg"
    srt = OUTPUT_DIR / f"{safe}.srt"
    removed = False
    for p in (mp4, meta, cover, srt):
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


if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
