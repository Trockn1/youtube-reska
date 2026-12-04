from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .analyzer import analyze_video
from .models import AnalyzeRequest, AnalyzeResponse, RenderJob, RenderRequest
from .renderer import render_short_video
from .youtube_service import download_video_cached, fetch_video_bundle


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
        version="1.0.0",
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )
except TypeError:
    app = FastAPI(title="ClipPulse — YouTube to 1-Min Video Studio", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: dict[str, RenderJob] = {}
JOBS_LOCK = threading.Lock()


def _safe_filename(name: str, fallback: str = "short_video") -> str:
    cleaned = re.sub(r"[^\w\s-]", "", name, flags=re.UNICODE).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)[:60]
    return (cleaned or fallback) + ".mp4"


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
    return {
        "status": "ok",
        "has_env_gemini_key": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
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

    mode_used, notice, short_title, summary, clips = await analyze_video(
        video=video,
        transcript=transcript,
        heatmap=heatmap,
        chapters=chapters,
        target_duration=req.target_duration,
        mode=req.mode,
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
        heatmap=heatmap,
        chapters=chapters,
        transcript=transcript,
    )


def _update_job(job_id: str, **fields) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        for k, v in fields.items():
            setattr(job, k, v)


def _run_render_pipeline(job_id: str, req: RenderRequest) -> None:
    try:
        _update_job(job_id, status="downloading", progress=5, stage="Подготовка к скачиванию видео...")

        def dl_progress(pct: int, msg: str) -> None:
            _update_job(job_id, status="downloading", progress=pct, stage=msg)

        source_path = download_video_cached(
            url=req.url,
            video_id=req.video_id,
            cache_dir=CACHE_DIR,
            progress_cb=dl_progress,
        )

        _update_job(job_id, status="rendering", progress=50, stage="Запуск FFmpeg рендера...")
        output_path = OUTPUT_DIR / f"{job_id}.mp4"

        def render_progress(pct: int, msg: str) -> None:
            _update_job(job_id, status="rendering", progress=pct, stage=msg)

        final_dur = render_short_video(
            source_path=source_path,
            clips=req.clips,
            output_path=output_path,
            aspect_ratio=req.aspect_ratio,
            crop_mode=req.crop_mode,
            burn_subtitles=req.burn_subtitles,
            subtitle_style=req.subtitle_style,
            subtitle_position=req.subtitle_position,
            uniqualization=req.uniqualization,
            short_title=req.short_title or req.video_title,
            transcript=req.transcript,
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


@app.post("/api/render", response_model=RenderJob)
def api_render(req: RenderRequest) -> RenderJob:
    valid_clips = [c for c in req.clips if c.end > c.start + 0.3]
    if not valid_clips:
        raise HTTPException(status_code=400, detail="Выберите хотя бы один фрагмент для создания видео.")
    total_dur = sum(c.end - c.start for c in valid_clips)
    if total_dur > 60.5:
        raise HTTPException(
            status_code=400,
            detail=f"Суммарная длительность выбранных фрагментов ({total_dur:.1f} с) превышает 60 секунд.",
        )

    uniq_enabled = bool(req.uniqualization.enabled and req.uniqualization.preset != "off")
    job_id = uuid.uuid4().hex[:10]
    job = RenderJob(
        job_id=job_id,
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

    worker = threading.Thread(target=_run_render_pipeline, args=(job_id, req), daemon=True)
    worker.start()
    return job


@app.get("/api/jobs/{job_id}", response_model=RenderJob)
def api_job_status(job_id: str) -> RenderJob:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job:
            return job
    meta_path = OUTPUT_DIR / f"{job_id}.json"
    if meta_path.exists():
        return RenderJob(**json.loads(meta_path.read_text(encoding="utf-8")))
    raise HTTPException(status_code=404, detail="Задача не найдена.")


@app.get("/api/history", response_model=list[RenderJob])
def api_history() -> list[RenderJob]:
    return _load_saved_history()


@app.delete("/api/history/{job_id}")
def api_delete_history(job_id: str) -> dict:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", job_id)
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
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", job_id)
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
        headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return FileResponse(mp4, media_type="video/mp4", headers=headers)


if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
