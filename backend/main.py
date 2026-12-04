from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .analyzer import analyze_video
from .models import (
    DEFAULT_GEMINI_MODEL,
    SUPPORTED_GEMINI_MODELS,
    SUPPORTED_SUBTITLE_FONTS,
    AnalyzeRequest,
    AnalyzeResponse,
    BatchRenderRequest,
    BatchRenderResponse,
    CacheStats,
    RenderJob,
    RenderRequest,
    TranscribeJob,
    TranscribeRequest,
)
from .reframe_service import is_face_tracking_available
from .renderer import render_short_video
from .whisper_service import is_whisper_available, transcribe_media
from .youtube_service import (
    clear_cache,
    download_audio_cached,
    download_clips_media,
    fetch_video_bundle,
    get_cache_stats,
    get_ffmpeg_info,
)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = DATA_DIR / "outputs"
STATIC_DIR = BASE_DIR / "static"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    app = FastAPI(
        title="ClipPulse — YouTube to 1-Min Video Studio",
        version="2.0.0",
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )
except TypeError:
    app = FastAPI(title="ClipPulse — YouTube to 1-Min Video Studio", version="2.0.0")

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


def _safe_filename(name: str, fallback: str = "short_video") -> str:
    cleaned = re.sub(r"[^\w\s-]", "", name, flags=re.UNICODE).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)[:60]
    return (cleaned or fallback) + ".mp4"


def _build_content_disposition(filename: str, fallback_ascii: str) -> str:
    """RFC 5987 Content-Disposition safe for Cyrillic/Unicode filenames on Starlette/Uvicorn."""
    ascii_name = re.sub(r"[^a-zA-Z0-9._-]", "_", filename).strip("_")
    if not ascii_name or ascii_name == ".mp4":
        ascii_name = fallback_ascii
    if not ascii_name.lower().endswith(".mp4"):
        ascii_name += ".mp4"
    utf8_encoded = quote(filename, safe="")
    return f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{utf8_encoded}'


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
    _, ffmpeg_source = get_ffmpeg_info()
    cache = get_cache_stats(CACHE_DIR)
    return {
        "status": "ok",
        "version": "2.0.0",
        "has_env_gemini_key": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "whisper_available": is_whisper_available(),
        "face_tracking_available": is_face_tracking_available(),
        "ffmpeg_source": ffmpeg_source,
        "cache": cache.model_dump(),
        "default_gemini_model": DEFAULT_GEMINI_MODEL,
        "supported_gemini_models": SUPPORTED_GEMINI_MODELS,
        "supported_subtitle_fonts": SUPPORTED_SUBTITLE_FONTS,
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


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def api_analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    try:
        video, transcript, heatmap, chapters = await asyncio.to_thread(fetch_video_bundle, req.url)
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


def _update_transcribe_job(job_id: str, **fields) -> None:
    with TRANSCRIBE_LOCK:
        job = TRANSCRIBE_JOBS.get(job_id)
        if not job:
            return
        for k, v in fields.items():
            setattr(job, k, v)


def _run_transcribe_pipeline(job_id: str, req: TranscribeRequest) -> None:
    try:
        _update_transcribe_job(job_id, status="downloading", progress=5, stage="Скачивание аудиодорожки...")

        def dl_cb(pct: int, msg: str) -> None:
            _update_transcribe_job(job_id, status="downloading", progress=pct, stage=msg)

        audio_path = download_audio_cached(
            url=req.url,
            video_id=req.video_id,
            cache_dir=CACHE_DIR,
            progress_cb=dl_cb,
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
            video, _, heatmap, chapters = fetch_video_bundle(req.url)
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
            )

            _update_job(job_id, status="rendering", progress=50, stage="Запуск FFmpeg рендера...")
            output_path = OUTPUT_DIR / f"{job_id}.mp4"

            def render_progress(pct: int, msg: str) -> None:
                _update_job(job_id, status="rendering", progress=pct, stage=msg)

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
                uniqualization=req.uniqualization,
                short_title=req.short_title or req.video_title,
                transcript=req.transcript,
                clip_sources=clip_sources,
                progress_cb=render_progress,
            )

            filename = _safe_filename(req.short_title or req.video_title, fallback=f"short_{job_id}")
            _update_job(
                job_id,
                status="done",
                progress=100,
                stage="Готово! Видео собрано.",
                output_url=f"/api/videos/{job_id}.mp4",
                download_filename=filename,
                duration=final_dur,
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

    uniq_enabled = bool(req.uniqualization.enabled and req.uniqualization.preset != "off")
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
            partial_download=req.partial_download,
            uniqualization=req.uniqualization,
            transcript=req.transcript,
        )
        jobs.append(_enqueue_render_job(single, batch_id=batch_id, pack_id=item.pack_id))
    return BatchRenderResponse(batch_id=batch_id, jobs=jobs)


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
    removed = False
    for p in (mp4, meta):
        if p.exists():
            p.unlink()
            removed = True
    with JOBS_LOCK:
        JOBS.pop(safe, None)
    if not removed:
        raise HTTPException(status_code=404, detail="Видео не найдено.")
    return {"deleted": True, "job_id": safe}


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
