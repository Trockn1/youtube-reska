"""Render pipeline, job registry endpoints, SRT/ZIP export, covers and video files."""
from __future__ import annotations

import io
import json
import threading
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response

from . import paths
from .errors import explain_error
from .analyzer import compute_local_viral_metrics
from .cancel_registry import CANCEL_REGISTRY, JobCancelledError
from .models import (
    BatchRenderRequest,
    BatchRenderResponse,
    ClipSegment,
    ExportSrtRequest,
    ExportZipRequest,
    RebuildJobRequest,
    RegenerateCoverRequest,
    RenderJob,
    RenderRequest,
    VideoMeta,
)
from .ad_insert import insert_ad_break, shift_rows
from .renderer import (
    _resolve_encoder_args,
    format_srt,
    generate_cover_image,
    generate_srt_text,
    render_short_video,
    subtitle_rows,
)
from .state import JOBS, JOBS_LOCK, RENDER_SEMAPHORE
from .web_common import (
    _build_content_disposition,
    _find_uploaded_media,
    _load_saved_history,
    _safe_asset_name,
    _safe_filename,
    _safe_id,
)
from .youtube_service import download_clips_media, get_ffmpeg_exe

router = APIRouter()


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
        output_path = paths.OUTPUT_DIR / f"{job_id}.mp4"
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
                    cache_dir=paths.CACHE_DIR,
                    partial_download=req.partial_download,
                    video_duration=req.video_duration,
                    progress_cb=dl_progress,
                    cookies_browser=req.cookies_browser,
                    proxy_url=req.proxy_url,
                    cookies_file=paths.COOKIES_FILE if paths.COOKIES_FILE.exists() else None,
                    cancel_key=job_id,
                )

            if CANCEL_REGISTRY.is_cancelled(job_id):
                raise JobCancelledError("Отменено пользователем.")

            music_path = None
            if req.music_file:
                cand_music = paths.MUSIC_DIR / _safe_asset_name(req.music_file)
                if cand_music.exists():
                    music_path = cand_music

            wm_path = None
            if req.watermark_file:
                cand_wm = paths.WATERMARK_DIR / _safe_asset_name(req.watermark_file)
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
            cover_path = paths.OUTPUT_DIR / f"{job_id}_cover.jpg"
            cover_res = generate_cover_image(
                video_path=output_path,
                cover_path=cover_path,
                title=req.short_title or req.video_title,
                aspect_ratio=req.aspect_ratio,
                duration=final_dur,
                subtitle_font=req.subtitle_font,
                subtitle_accent_color=req.subtitle_accent_color,
            )

            rows: list[tuple[float, float, str]] = []
            if req.transcript:
                uniq_on = bool(req.uniqualization.enabled and req.uniqualization.preset != "off")
                eff_speed = float(req.uniqualization.speed) if uniq_on else 1.0
                synced_clips = meta_out.get("synced_clips") or valid_clips
                rows = subtitle_rows(synced_clips, req.transcript, speed=eff_speed)

            # The ad goes in after the cover, so the cover is never a frame of the ad
            ad_fields: dict = {}
            if req.ad_file:
                ad_fields, final_dur, rows = _apply_ad_break(
                    job_id, req, output_path, rows, final_dur, split_top_h=meta_out.get("split_top_h"),
                )

            srt_url: Optional[str] = None
            srt_content = format_srt(rows) if rows else ""
            if srt_content.strip():
                (paths.OUTPUT_DIR / f"{job_id}.srt").write_text(srt_content, encoding="utf-8")
                srt_url = f"/api/videos/{job_id}.srt"

            # Save quick-rebuild recipe so user can swap physics/title in 1 click directly on any card!
            req_path = paths.OUTPUT_DIR / f"{job_id}.req.json"
            try:
                req_path.write_text(req.model_dump_json(), encoding="utf-8")
            except Exception:
                pass

            filename = _safe_filename(req.short_title or req.video_title, fallback=f"short_{job_id}")
            if ad_fields.get("ad_at") is not None:
                done_stage = "Готово! Видео, реклама и обложка собраны."
            elif ad_fields.get("ad_note"):
                done_stage = f"Готово, но без рекламы: {ad_fields['ad_note']}"
            else:
                done_stage = "Готово! Видео и обложка собраны."
            _update_job(
                job_id,
                status="done",
                progress=100,
                stage=done_stage,
                output_url=f"/api/videos/{job_id}.mp4",
                cover_url=f"/api/videos/{job_id}_cover.jpg" if cover_res else None,
                srt_url=srt_url,
                download_filename=filename,
                duration=final_dur,
                encoder_used=meta_out.get("encoder_used"),
                satisfying_mode=meta_out.get("satisfying_mode_used"),
                can_rebuild=req_path.exists(),
                **ad_fields,
            )
            with JOBS_LOCK:
                job = JOBS[job_id]
                meta_path = paths.OUTPUT_DIR / f"{job_id}.json"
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
                error=explain_error(exc),
            )
        finally:
            CANCEL_REGISTRY.cleanup(job_id)


def _apply_ad_break(
    job_id: str,
    req: RenderRequest,
    output_path: Path,
    rows: list[tuple[float, float, str]],
    final_dur: float,
    split_top_h: Optional[int] = None,
) -> tuple[dict, float, list[tuple[float, float, str]]]:
    """
    Put the user's ad into the finished Short. Returns (job fields, new duration, subtitle lines shifted past
    the ad). A missing or broken ad never loses the Short: it stays as rendered and the card says why.
    """
    try:
        ad_path = paths.ADS_DIR / _safe_asset_name(req.ad_file or "")
    except Exception:
        return {"ad_note": "некорректное имя рекламного ролика"}, final_dur, rows
    if not ad_path.is_file():
        return {"ad_note": "рекламный ролик не найден (удалён из списка?)"}, final_dur, rows
    _update_job(job_id, status="rendering", progress=98, stage="Вставка рекламы в лучший момент...")
    ffmpeg_exe = get_ffmpeg_exe()
    enc_name, enc_args = _resolve_encoder_args(ffmpeg_exe, req.encoder_mode)
    encoders = [(enc_name, enc_args)]
    if enc_name != "libx264":
        encoders.append(("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]))
    try:
        br = insert_ad_break(
            ffmpeg_exe, output_path, ad_path, rows, encoders,
            subtitle_position=req.subtitle_position, cancel_key=job_id,
            # Split-screen Short: the ad covers the animation panel, the paused video above stays visible
            region=(0, int(split_top_h), 1080, 1920 - int(split_top_h)) if split_top_h else None,
        )
    except JobCancelledError:
        raise
    except Exception as exc:
        return {"ad_note": f"не удалось вставить рекламу: {str(exc)[:240]}"}, final_dur, rows
    fields = {"ad_at": br.at, "ad_duration": br.duration, "ad_note": br.reason}
    return fields, round(final_dur + br.duration, 2), shift_rows(rows, br.at, br.duration)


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


@router.post("/api/render", response_model=RenderJob)
def api_render(req: RenderRequest) -> RenderJob:
    return _enqueue_render_job(req)


@router.post("/api/render/batch", response_model=BatchRenderResponse)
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
            ad_file=req.ad_file,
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
@router.post("/api/export/srt")
def api_export_srt(req: ExportSrtRequest) -> Response:
    srt_text = generate_srt_text(req.clips, req.transcript, speed=req.speed)
    if not srt_text.strip():
        raise HTTPException(status_code=400, detail="Нет субтитров в выбранных фрагментах для экспорта SRT.")
    filename = _safe_filename(req.short_title, fallback="subtitles", ext=".srt")
    headers = {
        "Content-Disposition": _build_content_disposition(filename, "subtitles.srt", ext=".srt"),
    }
    return Response(content=srt_text.encode("utf-8"), media_type="application/x-subrip; charset=utf-8", headers=headers)


@router.post("/api/export/zip")
def api_export_zip(req: ExportZipRequest) -> Response:
    if not req.job_ids:
        raise HTTPException(status_code=400, detail="Не указаны ролики для упаковки в ZIP.")

    buf = io.BytesIO()
    added = 0
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, raw_id in enumerate(req.job_ids[:20], start=1):
            safe = _safe_id(raw_id)
            mp4 = paths.OUTPUT_DIR / f"{safe}.mp4"
            if not mp4.exists():
                continue
            meta_file = paths.OUTPUT_DIR / f"{safe}.json"
            meta = {}
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}

            base_title = _safe_filename(meta.get("short_title") or f"short_{safe}", fallback=f"short_{safe}", ext="")
            prefix = f"{idx:02d}_{base_title}"
            zf.write(mp4, arcname=f"{prefix}.mp4")

            cover_jpg = paths.OUTPUT_DIR / f"{safe}_cover.jpg"
            if cover_jpg.exists():
                zf.write(cover_jpg, arcname=f"{prefix}_cover.jpg")

            srt_file = paths.OUTPUT_DIR / f"{safe}.srt"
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


@router.get("/api/jobs/{job_id}", response_model=RenderJob)
def api_job_status(job_id: str) -> RenderJob:
    safe = _safe_id(job_id)
    with JOBS_LOCK:
        job = JOBS.get(safe)
        if job:
            return job
    meta_path = paths.OUTPUT_DIR / f"{safe}.json"
    if meta_path.exists():
        return RenderJob(**json.loads(meta_path.read_text(encoding="utf-8")))
    raise HTTPException(status_code=404, detail="Задача не найдена.")


@router.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str) -> dict:
    safe = _safe_id(job_id)
    killed = CANCEL_REGISTRY.cancel(safe)
    with JOBS_LOCK:
        job = JOBS.get(safe)
        if job and job.status not in ("done", "error"):
            job.status = "cancelled"
            job.stage = "Отменено пользователем."
    return {"cancelled": True, "job_id": safe, "killed_processes": killed}


@router.post("/api/jobs/{job_id}/rebuild", response_model=RenderJob)
def api_rebuild_job(job_id: str, patch: RebuildJobRequest) -> RenderJob:
    """1-click quick rebuild directly from a finished card (swap physics, title, subtitles, or crop in seconds)."""
    safe = _safe_id(job_id)
    req_path = paths.OUTPUT_DIR / f"{safe}.req.json"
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


@router.get("/api/history", response_model=list[RenderJob])
def api_history() -> list[RenderJob]:
    return _load_saved_history()


@router.delete("/api/history/{job_id}")
def api_delete_history(job_id: str) -> dict:
    safe = _safe_id(job_id)
    mp4 = paths.OUTPUT_DIR / f"{safe}.mp4"
    meta = paths.OUTPUT_DIR / f"{safe}.json"
    req_f = paths.OUTPUT_DIR / f"{safe}.req.json"
    cover = paths.OUTPUT_DIR / f"{safe}_cover.jpg"
    srt = paths.OUTPUT_DIR / f"{safe}.srt"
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


@router.post("/api/jobs/{job_id}/cover")
def api_regenerate_cover(job_id: str, req: RegenerateCoverRequest) -> dict:
    safe = _safe_id(job_id)
    mp4 = paths.OUTPUT_DIR / f"{safe}.mp4"
    if not mp4.exists():
        raise HTTPException(status_code=404, detail="Видеофайл не найден.")

    meta_path = paths.OUTPUT_DIR / f"{safe}.json"
    meta: dict = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    title = (req.title or "").strip() or meta.get("short_title") or "ЛУЧШИЙ МОМЕНТ"
    aspect = meta.get("aspect_ratio") or "9:16"
    dur = float(meta.get("duration") or 10.0)
    cover_path = paths.OUTPUT_DIR / f"{safe}_cover.jpg"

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


@router.get("/api/videos/{job_id}_cover.jpg")
def api_get_cover(job_id: str, download: bool = Query(default=False)) -> FileResponse:
    safe = _safe_id(job_id)
    cover = paths.OUTPUT_DIR / f"{safe}_cover.jpg"
    if not cover.exists():
        raise HTTPException(status_code=404, detail="Обложка не найдена.")
    headers = {}
    if download:
        filename = f"cover_{safe}.jpg"
        meta = paths.OUTPUT_DIR / f"{safe}.json"
        if meta.exists():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                if data.get("short_title"):
                    filename = _safe_filename(data["short_title"], fallback=f"cover_{safe}", ext="_cover.jpg")
            except Exception:
                pass
        headers["Content-Disposition"] = _build_content_disposition(filename, f"cover_{safe}.jpg", ext=".jpg")
    return FileResponse(cover, media_type="image/jpeg", headers=headers)


@router.get("/api/videos/{job_id}.srt")
def api_get_job_srt(job_id: str, download: bool = Query(default=True)) -> FileResponse:
    safe = _safe_id(job_id)
    srt = paths.OUTPUT_DIR / f"{safe}.srt"
    if not srt.exists():
        raise HTTPException(status_code=404, detail="SRT-файл не найден.")
    headers = {}
    if download:
        filename = f"subtitles_{safe}.srt"
        meta = paths.OUTPUT_DIR / f"{safe}.json"
        if meta.exists():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                if data.get("short_title"):
                    filename = _safe_filename(data["short_title"], fallback=f"subtitles_{safe}", ext=".srt")
            except Exception:
                pass
        headers["Content-Disposition"] = _build_content_disposition(filename, f"subtitles_{safe}.srt", ext=".srt")
    return FileResponse(srt, media_type="application/x-subrip; charset=utf-8", headers=headers)


@router.get("/api/videos/{job_id}.mp4")
def api_get_video(job_id: str, download: bool = Query(default=False)) -> FileResponse:
    safe = _safe_id(job_id)
    mp4 = paths.OUTPUT_DIR / f"{safe}.mp4"
    if not mp4.exists():
        raise HTTPException(status_code=404, detail="Видеофайл не найден.")
    filename = f"short_{safe}.mp4"
    meta = paths.OUTPUT_DIR / f"{safe}.json"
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
