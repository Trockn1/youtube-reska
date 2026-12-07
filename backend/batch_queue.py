"""Batch URL queue with automatic viral-score filtering."""
from __future__ import annotations

import asyncio
import threading
import time
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from . import paths
from .errors import explain_error
from .analyzer import analyze_video
from .cancel_registry import CANCEL_REGISTRY
from .deep_analysis import _prepare_deep_analysis
from .models import (
    BatchQueueJob,
    BatchQueueRequest,
    QueuePackResult,
    QueueVideoItem,
    RenderClipInput,
    RenderRequest,
)
from .render_jobs import _enqueue_render_job
from .state import JOBS, JOBS_LOCK, QUEUE_JOBS, QUEUE_LOCK
from .web_common import _safe_id
from .youtube_service import fetch_video_bundle

router = APIRouter()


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

    cookies_file = paths.COOKIES_FILE if paths.COOKIES_FILE.exists() else None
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
                        ad_file=req.ad_file,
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
                item.error = explain_error(exc)
                item.stage = "Ошибка обработки ссылки"
        finally:
            with QUEUE_LOCK:
                qjob.processed_urls += 1
                _sync_queue_pack_statuses(qjob)

    with QUEUE_LOCK:
        _sync_queue_pack_statuses(qjob)
        qjob.status = "cancelled" if CANCEL_REGISTRY.is_cancelled(queue_id) else "done"
    CANCEL_REGISTRY.cleanup(queue_id)


@router.post("/api/queue/batch", response_model=BatchQueueJob)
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


@router.post("/api/queue/{queue_id}/cancel")
def api_cancel_batch_queue(queue_id: str) -> dict:
    safe = _safe_id(queue_id)
    killed = CANCEL_REGISTRY.cancel(safe)
    with QUEUE_LOCK:
        qjob = QUEUE_JOBS.get(safe)
        if qjob and qjob.status not in ("done", "error"):
            qjob.status = "cancelled"
    return {"cancelled": True, "queue_id": safe, "killed_processes": killed}


@router.get("/api/queue/{queue_id}", response_model=BatchQueueJob)
def api_get_batch_queue(queue_id: str) -> BatchQueueJob:
    safe = _safe_id(queue_id)
    with QUEUE_LOCK:
        qjob = QUEUE_JOBS.get(safe)
        if qjob is None:
            raise HTTPException(status_code=404, detail="Очередь не найдена.")
        _sync_queue_pack_statuses(qjob)
        return qjob.model_copy(deep=True)
