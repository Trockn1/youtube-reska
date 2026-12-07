"""Full autopilot: one click from a link/file to several ready-to-publish Shorts."""
from __future__ import annotations

import asyncio
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from . import paths
from .errors import explain_error
from .analyzer import _build_hook_short_title, analyze_video, compute_local_viral_metrics
from .cancel_registry import CANCEL_REGISTRY, JobCancelledError
from .deep_analysis import _display_heatmap, _prepare_deep_analysis
from .models import (
    AnalyzeResponse,
    AutopilotItem,
    AutopilotRequest,
    AutopilotRun,
    DEFAULT_GEMINI_MODEL,
    RenderClipInput,
    RenderRequest,
    UniqualizationOptions,
)
from .paths import ALLOWED_VIDEO_EXTS
from .reframe_service import detect_scene_framing_profile
from .render_jobs import _enqueue_render_job, _prune_finished_store
from .satisfying_bg import SATISFYING_MODES
from .state import AUTOPILOT_LOCK, AUTOPILOT_RUNS, JOBS, JOBS_LOCK
from .web_common import _prune_old_uploads, _safe_id
from .whisper_service import is_whisper_available, transcribe_clip_segments
from .youtube_service import download_clips_media, fetch_video_bundle, get_ffmpeg_exe, inspect_local_video

router = APIRouter()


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
        paths.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = paths.OUTPUT_DIR / f"autopilot_{_safe_id(run.run_id)}.json"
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
                it.ad_at = rj.ad_at
                it.ad_duration = rj.ad_duration
                it.ad_note = rj.ad_note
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
        cookies_file = paths.COOKIES_FILE if paths.COOKIES_FILE.exists() else None
        if local_media_path is not None and local_video_id is not None:
            _set_run(status="analyzing", progress=10, stage="Чтение локального видеофайла...")
            thumb_path = paths.UPLOADS_DIR / f"{local_video_id}.jpg"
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
                    cache_dir=paths.CACHE_DIR,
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
                ad_file=req.ad_file or None,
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
        _set_run(status="error", progress=100, stage="Ошибка автопилота", error=explain_error(exc))
        with AUTOPILOT_LOCK:
            failed_run = AUTOPILOT_RUNS.get(run_id)
            if failed_run is not None:
                _save_autopilot_run_to_disk(failed_run)


@router.post("/api/autopilot", response_model=AutopilotRun)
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


@router.post("/api/autopilot/upload", response_model=AutopilotRun)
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
    ad_file: Optional[str] = Form(default=None),
) -> AutopilotRun:
    _prune_old_uploads(max_age_hours=24.0)
    orig_name = Path(file.filename or "local_video.mp4")
    ext = orig_name.suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="Поддерживаются видеофайлы: MP4, MKV, MOV, WEBM, AVI, M4V.")

    video_id = f"loc_{uuid.uuid4().hex[:10]}"
    media_path = paths.UPLOADS_DIR / f"{video_id}{ext}"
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
        ad_file=ad_file or None,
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


@router.post("/api/autopilot/{run_id}/cancel")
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


@router.get("/api/autopilot/{run_id}", response_model=AutopilotRun)
def api_get_autopilot(run_id: str) -> AutopilotRun:
    safe = _safe_id(run_id)
    with AUTOPILOT_LOCK:
        run = AUTOPILOT_RUNS.get(safe)
        if run is None:
            disk_path = paths.OUTPUT_DIR / f"autopilot_{safe}.json"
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
