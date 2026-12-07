"""Local upload, YouTube analysis, viral score and Whisper transcription endpoints."""
from __future__ import annotations

import asyncio
import json
import shutil
import threading
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from . import paths
from .errors import explain_error
from .analyzer import analyze_video, score_short_cut
from .deep_analysis import _display_heatmap, _prepare_deep_analysis, _save_cached_whisper
from .models import (
    AnalyzeRequest,
    AnalyzeResponse,
    DEFAULT_GEMINI_MODEL,
    ScoreRequest,
    TranscribeJob,
    TranscribeRequest,
    VideoMeta,
    ViralMetrics,
)
from .paths import ALLOWED_VIDEO_EXTS
from .state import TRANSCRIBE_JOBS, TRANSCRIBE_LOCK
from .web_common import _find_uploaded_media, _prune_old_uploads, _safe_id
from .whisper_service import is_whisper_available, transcribe_media, whisper_device
from .youtube_service import download_audio_cached, fetch_video_bundle, inspect_local_video

router = APIRouter()


# ===== Local Video Upload =====
@router.post("/api/upload", response_model=AnalyzeResponse)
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
    media_path = paths.UPLOADS_DIR / f"{video_id}{ext}"
    thumb_path = paths.UPLOADS_DIR / f"{video_id}.jpg"
    meta_path = paths.UPLOADS_DIR / f"{video_id}.json"

    try:
        with media_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        video = await asyncio.to_thread(inspect_local_video, media_path, video_id, orig_name.stem, thumb_path)
        meta_path.write_text(video.model_dump_json(indent=2), encoding="utf-8")
    except Exception as exc:
        if media_path.exists():
            media_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Не удалось обработать локальный файл: {explain_error(exc)}") from exc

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


@router.get("/api/uploads/{video_id}/media")
def api_get_uploaded_media(video_id: str) -> FileResponse:
    media = _find_uploaded_media(video_id)
    if not media:
        raise HTTPException(status_code=404, detail="Локальное видео не найдено.")
    return FileResponse(media)


@router.get("/api/uploads/{video_id}/thumb.jpg")
def api_get_uploaded_thumb(video_id: str) -> FileResponse:
    safe = _safe_id(video_id)
    thumb = paths.UPLOADS_DIR / f"{safe}.jpg"
    if not thumb.exists():
        raise HTTPException(status_code=404, detail="Превью не найдено.")
    return FileResponse(thumb, media_type="image/jpeg")


# ===== YouTube Analyze =====
@router.post("/api/analyze", response_model=AnalyzeResponse)
async def api_analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    try:
        video, transcript, heatmap, chapters = await asyncio.to_thread(
            fetch_video_bundle,
            req.url,
            req.cookies_browser,
            req.proxy_url,
            paths.COOKIES_FILE if paths.COOKIES_FILE.exists() else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Не удалось загрузить данные видео с YouTube: {explain_error(exc)}",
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


@router.post("/api/score", response_model=ViralMetrics)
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
                cache_dir=paths.CACHE_DIR,
                progress_cb=dl_cb,
                cookies_browser=req.cookies_browser,
                proxy_url=req.proxy_url,
                cookies_file=paths.COOKIES_FILE if paths.COOKIES_FILE.exists() else None,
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
                meta_path = paths.UPLOADS_DIR / f"{safe}.json"
                if meta_path.exists():
                    video = VideoMeta(**json.loads(meta_path.read_text(encoding="utf-8")))
                else:
                    video = inspect_local_video(audio_path, safe, audio_path.stem, paths.UPLOADS_DIR / f"{safe}.jpg")
                heatmap, chapters = [], []
            else:
                video, _, heatmap, chapters = fetch_video_bundle(
                    req.url,
                    req.cookies_browser,
                    req.proxy_url,
                    paths.COOKIES_FILE if paths.COOKIES_FILE.exists() else None,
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
            error=explain_error(exc),
        )


@router.post("/api/transcribe", response_model=TranscribeJob)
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


@router.get("/api/transcribe/{job_id}", response_model=TranscribeJob)
def api_transcribe_status(job_id: str) -> TranscribeJob:
    safe = _safe_id(job_id)
    with TRANSCRIBE_LOCK:
        job = TRANSCRIBE_JOBS.get(safe)
        if job:
            return job
    raise HTTPException(status_code=404, detail="Задача распознавания не найдена.")
