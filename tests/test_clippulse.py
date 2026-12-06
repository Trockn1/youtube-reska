from __future__ import annotations

import io
import json
import os
import subprocess
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.analyzer import (
    _extract_interaction_text,
    _snap_to_natural_boundaries,
    analyze_locally,
    compute_local_viral_metrics,
    normalize_gemini_model,
)
from backend import paths as paths_mod
from backend.main import _build_content_disposition, app
from backend.models import (
    DEFAULT_GEMINI_MODEL,
    ClipSegment,
    HeatmapPoint,
    RenderClipInput,
    TranscriptCue,
    UniqualizationOptions,
    VideoMeta,
    WordTiming,
)
from backend.reframe_service import (
    _smooth_trajectory_with_cuts,
    build_smart_crop_x_expr,
    is_face_tracking_available,
)
from backend.renderer import (
    _escape_ffmpeg_filter_path,
    _split_words_into_chunks,
    detect_best_video_encoder,
    generate_ass_overlay,
    generate_cover_image,
    generate_srt_text,
    hex_to_ass_color,
    render_short_video,
)
from backend.silence_service import detect_speech_intervals
from backend.youtube_service import (
    _parse_json3_subtitles,
    _parse_vtt_subtitles,
    clear_cache,
    get_cache_stats,
    get_ffmpeg_exe,
    merge_clip_ranges,
    prune_cache,
    validate_youtube_url,
)

# The API lives in several modules (routes_analyze, batch_queue, autopilot, render_jobs, ...), each of which
# imported the pipeline functions by name: replace a function everywhere the app can call it from.
_APP_MODULES = ("deep_analysis", "routes_analyze", "render_jobs", "batch_queue", "autopilot", "routes_system")


def _patch_app(monkeypatch, name: str, value) -> None:
    import importlib

    hit = False
    for mod_name in _APP_MODULES:
        mod = importlib.import_module(f"backend.{mod_name}")
        if hasattr(mod, name):
            monkeypatch.setattr(mod, name, value)
            hit = True
    assert hit, name



def _create_synthetic_video(out_path: Path, duration: float = 8.0) -> Path:
    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=640x360:rate=30:duration={duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:duration={duration}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(out_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    assert res.returncode == 0, f"Failed to synthesize video: {res.stderr}"
    return out_path


def test_content_disposition_cyrillic_header_is_latin1_safe():
    header = _build_content_disposition("Главный_секрет_Shorts.mp4", "short_abc123.mp4")
    # Starlette encodes HTTP header values as latin-1
    header.encode("latin-1")
    assert 'filename="Shorts.mp4"' in header
    assert "filename*=UTF-8''" in header
    assert "%D0%93" in header  # UTF-8 percent-encoded Cyrillic 'Г'

    pure_cyrillic = _build_content_disposition("Главный_секрет.mp4", "short_abc123.mp4")
    pure_cyrillic.encode("latin-1")
    assert 'filename="short_abc123.mp4"' in pure_cyrillic
    assert "filename*=UTF-8''" in pure_cyrillic


def test_escape_ffmpeg_filter_path_windows_safe(tmp_path: Path):
    ass = tmp_path / "тест_subs.ass"
    ass.write_text("test", encoding="utf-8")
    escaped = _escape_ffmpeg_filter_path(ass)
    assert "\\" not in escaped.replace(r"\:", "").replace(r"\'", "")
    if os.name == "nt":
        assert r"\:/" in escaped


def test_normalize_gemini_model():
    mdl, note = normalize_gemini_model("gemini-2.5-flash")
    assert mdl == DEFAULT_GEMINI_MODEL
    assert note is not None

    mdl2, note2 = normalize_gemini_model("gemini-4-neon")
    assert mdl2 == "gemini-4-neon"
    assert note2 is None


def test_extract_interaction_text_steps_and_outputs():
    body_steps = {
        "id": "int_1",
        "steps": [
            {"type": "thought", "content": [{"type": "text", "text": "thinking..."}]},
            {"type": "model_output", "content": [{"type": "text", "text": '{"overall_summary": "ok", "shorts": []}'}]},
        ],
    }
    assert _extract_interaction_text(body_steps) == '{"overall_summary": "ok", "shorts": []}'

    body_outputs = {"outputs": [{"type": "text", "text": "hello"}]}
    assert _extract_interaction_text(body_outputs) == "hello"


def test_subtitle_parsers_and_dedup():
    raw_json3 = json.dumps(
        {
            "events": [
                {"tStartMs": 1000, "dDurationMs": 1000, "segs": [{"utf8": "Привет"}]},
                {"tStartMs": 1500, "dDurationMs": 1500, "segs": [{"utf8": "Привет мир"}]},
                {"tStartMs": 4000, "dDurationMs": 1500, "segs": [{"utf8": "Как дела?"}]},
            ]
        }
    )
    cues = _parse_json3_subtitles(raw_json3)
    assert len(cues) == 2
    assert cues[0].text == "Привет мир"
    assert cues[1].text == "Как дела?"

    raw_vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nПервая строка\n\n00:00:03.500 --> 00:00:05.000\nВторая строка\n"
    vtt_cues = _parse_vtt_subtitles(raw_vtt)
    assert len(vtt_cues) == 2
    assert vtt_cues[0].start == 1.0


def test_merge_clip_ranges():
    clips = [
        RenderClipInput(start=10.0, end=20.0),
        RenderClipInput(start=24.0, end=32.0),  # within 6s gap after padding -> merged
        RenderClipInput(start=120.0, end=135.0),  # separate range
    ]
    ranges = merge_clip_ranges(clips, video_duration=200.0, pad_sec=2.0, merge_gap=6.0)
    assert len(ranges) == 2
    assert ranges[0] == (8.0, 34.0)
    assert ranges[1] == (118.0, 137.0)


def test_cache_pruning_and_clear(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CLIPPULSE_CACHE_MAX_DAYS", "3")
    monkeypatch.setenv("CLIPPULSE_CACHE_MAX_GB", "0.2")

    old_file = tmp_path / "old.mp4"
    old_file.write_bytes(b"x" * 1024)
    old_ts = time.time() - 5 * 86400
    os.utime(old_file, (old_ts, old_ts))

    fresh_file = tmp_path / "fresh.mp4"
    fresh_file.write_bytes(b"y" * 2048)

    removed = prune_cache(tmp_path)
    assert removed == 1
    assert not old_file.exists()
    assert fresh_file.exists()

    stats = get_cache_stats(tmp_path)
    assert stats.file_count == 1
    assert stats.total_bytes == 2048

    cleared = clear_cache(tmp_path)
    assert cleared["removed_files"] == 1
    assert get_cache_stats(tmp_path).file_count == 0


def test_multi_short_local_analyzer_non_overlapping():
    video = VideoMeta(
        video_id="demo123",
        url="https://www.youtube.com/watch?v=demo123",
        title="Большое интервью про технологии и ИИ",
        channel="TechChannel",
        duration=360.0,
        thumbnail="",
        has_transcript=True,
        has_heatmap=True,
    )
    transcript = [
        TranscriptCue(start=float(i * 4), end=float(i * 4 + 3.8), text=f"Главное правило номер {i}: почему это работает!")
        for i in range(85)
    ]
    heatmap = [
        HeatmapPoint(start_time=float(i * 20), end_time=float((i + 1) * 20), value=0.3 + (i % 5) * 0.16)
        for i in range(18)
    ]

    title, summary, clips, packs = analyze_locally(
        video=video,
        transcript=transcript,
        heatmap=heatmap,
        chapters=[],
        target_duration=45,
        shorts_count=3,
    )
    assert len(packs) == 3
    assert clips == packs[0].clips
    assert title == packs[0].short_title
    assert "3" in summary

    # Verify packs do not overlap each other and each pack <= 45.5s
    all_intervals = []
    for p in packs:
        dur = sum(c.end - c.start for c in p.clips)
        assert dur <= 45.5
        for c in p.clips:
            for s, e in all_intervals:
                assert c.end <= s + 0.05 or c.start >= e - 0.05
            all_intervals.append((c.start, c.end))


def test_ffmpeg_render_e2e_with_cyrillic_ass_and_multi_sources(tmp_path: Path):
    src = _create_synthetic_video(tmp_path / "source.mp4", duration=8.0)
    out = tmp_path / "rendered_short.mp4"

    clips = [
        RenderClipInput(start=0.5, end=2.5, title="Хук"),
        RenderClipInput(start=4.0, end=6.0, title="Вывод"),
    ]
    transcript = [
        TranscriptCue(start=0.5, end=2.4, text="Главный секрет монтажа на Windows!"),
        TranscriptCue(start=4.0, end=5.9, text="Работает быстро и без ошибок."),
    ]
    uniq = UniqualizationOptions(
        enabled=True,
        preset="soft",
        mirror_flip=False,
        zoom_crop=True,
        color_grade=True,
        speed=1.04,
        audio_pitch=True,
        progress_bar=True,
        top_hook_banner=True,
        strip_metadata=True,
    )

    final_dur = render_short_video(
        source_path=None,
        clips=clips,
        output_path=out,
        aspect_ratio="9:16",
        crop_mode="blur",
        burn_subtitles=True,
        subtitle_style="karaoke",
        subtitle_position="bottom",
        subtitle_scale="lg",
        audio_crossfade=True,
        uniqualization=uniq,
        short_title="Тест кириллицы 2026",
        transcript=transcript,
        clip_sources=[(src, 0.5, 2.5), (src, 4.0, 6.0)],
    )

    assert out.exists()
    assert out.stat().st_size > 20_000
    assert 3.4 <= final_dur <= 4.2
    # Temporary ASS file must be cleaned up
    assert not out.with_suffix(".ass").exists()


def test_generate_ass_overlay_scales(tmp_path: Path):
    ass = tmp_path / "sub.ass"
    res = generate_ass_overlay(
        clips=[RenderClipInput(start=0.0, end=5.0)],
        transcript=[TranscriptCue(start=0.2, end=3.0, text="Привет мир тест")],
        aspect_ratio="9:16",
        ass_path=ass,
        subtitle_style="neon_box",
        subtitle_scale="sm",
    )
    assert res is not None and res.exists()
    txt = res.read_text(encoding="utf-8")
    assert "Style: Default,Arial,60," in txt
    assert "ПРИВЕТ" in txt and "МИР" in txt and "ТЕСТ" in txt


def test_api_endpoints_and_cyrillic_download(tmp_path: Path, monkeypatch):

    monkeypatch.setattr(paths_mod, "OUTPUT_DIR", tmp_path)
    # Create fake rendered video with Cyrillic download filename
    job_id = "testjob99"
    (tmp_path / f"{job_id}.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)
    (tmp_path / f"{job_id}.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "status": "done",
                "progress": 100,
                "stage": "Готово",
                "output_url": f"/api/videos/{job_id}.mp4",
                "download_filename": "Лучший_шорт_дня.mp4",
                "short_title": "Лучший шорт дня",
                "video_title": "Оригинал",
                "video_id": "abc",
                "created_at": "2026-12-04T00:00:00+00:00",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    health_data = r_health.json()
    assert health_data["status"] == "ok"
    assert health_data["default_gemini_model"] == DEFAULT_GEMINI_MODEL
    assert health_data["whisper_available"] is True
    assert health_data["face_tracking_available"] is True
    assert "Impact" in health_data["supported_subtitle_fonts"]

    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "ClipPulse" in r_index.text

    # Download with Cyrillic filename must succeed without UnicodeEncodeError
    r_dl = client.get(f"/api/videos/{job_id}.mp4?download=1")
    assert r_dl.status_code == 200
    assert "filename*=UTF-8''" in r_dl.headers.get("content-disposition", "")

    # Path traversal attempt on /api/jobs/{job_id} must not escape
    r_bad = client.get("/api/jobs/..%2F..%2Fsecret")
    assert r_bad.status_code in (400, 404)

    # Validate YouTube URL rejects non-YouTube URLs
    with pytest.raises(ValueError):
        validate_youtube_url("https://example.com/watch?v=123")


def test_word_level_sync_json3_and_hormozi_ass(tmp_path: Path):
    raw_json3 = json.dumps(
        {
            "events": [
                {
                    "tStartMs": 1000,
                    "dDurationMs": 2000,
                    "segs": [
                        {"utf8": "Главный", "tOffsetMs": 0},
                        {"utf8": " секрет", "tOffsetMs": 600},
                        {"utf8": " роста", "tOffsetMs": 1350},
                    ],
                }
            ]
        }
    )
    cues = _parse_json3_subtitles(raw_json3)
    assert len(cues) == 1
    assert len(cues[0].words) == 3
    assert cues[0].words[0].start == 1.0
    assert cues[0].words[1].start == 1.6
    assert cues[0].words[2].start == 2.35

    assert hex_to_ass_color("#39FF14") == "&H0014FF39"

    ass_path = tmp_path / "hormozi.ass"
    res = generate_ass_overlay(
        clips=[RenderClipInput(start=1.0, end=3.0)],
        transcript=cues,
        aspect_ratio="9:16",
        ass_path=ass_path,
        subtitle_style="hormozi",
        subtitle_font="Impact",
        subtitle_accent_color="#39FF14",
        subtitle_animation=True,
    )
    assert res is not None and res.exists()
    content = res.read_text(encoding="utf-8")
    assert "Style: Default,Impact," in content
    assert "&H0014FF39" in content
    assert r"\t(0,75,\fscx118\fscy118)" in content
    # Exact timestamp for 2nd word: 1.6 - 1.0 = 0.60s -> 0:00:00.60
    assert "0:00:00.60" in content


def test_smart_reframe_and_split_screen_e2e(tmp_path: Path):
    assert is_face_tracking_available() is True

    expr = build_smart_crop_x_expr([(0.0, 0.25), (1.5, 0.50), (3.0, 0.75)])
    assert "if(lt(t," in expr
    assert "clip(" in expr

    src = _create_synthetic_video(tmp_path / "src_reframe.mp4", duration=4.0)
    cues = [
        TranscriptCue(
            start=0.2,
            end=3.2,
            text="Умный трекинг работает отлично",
            words=[
                WordTiming(start=0.2, end=0.9, word="Умный"),
                WordTiming(start=0.9, end=1.7, word="трекинг"),
                WordTiming(start=1.7, end=2.4, word="работает"),
                WordTiming(start=2.4, end=3.2, word="отлично"),
            ],
        )
    ]

    out_smart = tmp_path / "out_smart.mp4"
    dur_smart = render_short_video(
        source_path=src,
        clips=[RenderClipInput(start=0.0, end=3.5)],
        output_path=out_smart,
        aspect_ratio="9:16",
        crop_mode="smart",
        subtitle_style="hormozi",
        subtitle_font="Impact",
        subtitle_accent_color="#39FF14",
        subtitle_animation=True,
        transcript=cues,
    )
    assert out_smart.exists() and out_smart.stat().st_size > 15_000
    assert 3.0 <= dur_smart <= 3.8

    out_split = tmp_path / "out_split.mp4"
    dur_split = render_short_video(
        source_path=src,
        clips=[RenderClipInput(start=0.0, end=3.0)],
        output_path=out_split,
        aspect_ratio="9:16",
        crop_mode="split",
        burn_subtitles=False,
    )
    assert out_split.exists() and out_split.stat().st_size > 15_000
    assert 2.6 <= dur_split <= 3.3


def test_silence_removal_jump_cut_e2e(tmp_path: Path):
    ffmpeg_exe = get_ffmpeg_exe()
    src = tmp_path / "with_silence.mp4"
    # 2s tone + 2s dead silence + 2s tone = 6s total
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=640x360:rate=30:duration=6",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=2",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=channel_layout=stereo:sample_rate=48000:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=520:sample_rate=48000:duration=2",
        "-filter_complex",
        "[1:a]aformat=channel_layouts=stereo[a1];[3:a]aformat=channel_layouts=stereo[a3];[a1][2:a][a3]concat=n=3:v=0:a=1[aout]",
        "-map",
        "0:v",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(src),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    assert res.returncode == 0, res.stderr

    kept = detect_speech_intervals(ffmpeg_exe, src, 0.0, 6.0, noise_db=-32.0, min_silence_sec=0.5)
    assert len(kept) == 2
    assert sum(e - s for s, e in kept) < 4.6

    out = tmp_path / "jumpcut.mp4"
    final_dur = render_short_video(
        source_path=src,
        clips=[RenderClipInput(start=0.0, end=6.0)],
        output_path=out,
        aspect_ratio="9:16",
        crop_mode="crop",
        remove_silence=True,
        silence_threshold_db=-32.0,
        min_silence_sec=0.5,
        transcript=[
            TranscriptCue(start=0.2, end=1.8, text="Первая фраза"),
            TranscriptCue(start=4.2, end=5.8, text="Вторая фраза"),
        ],
    )
    assert out.exists() and out.stat().st_size > 15_000
    assert 3.8 <= final_dur <= 4.7


def test_music_ducking_loudnorm_watermark_ken_burns_and_gpu_detect(tmp_path: Path):
    enc_name, enc_args = detect_best_video_encoder()
    assert enc_name in {"h264_nvenc", "h264_qsv", "h264_amf", "libx264"}
    assert "-c:v" in enc_args

    ffmpeg_exe = get_ffmpeg_exe()
    src = _create_synthetic_video(tmp_path / "src_brand.mp4", duration=4.0)

    # Create a tiny synthetic background music MP3/WAV
    bgm = tmp_path / "bgm.wav"
    res_m = subprocess.run(
        [
            ffmpeg_exe, "-y", "-hide_banner",
            "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000:duration=2",
            str(bgm),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
    )
    assert res_m.returncode == 0

    # Create a tiny synthetic PNG logo with alpha
    wm = tmp_path / "logo.png"
    res_w = subprocess.run(
        [
            ffmpeg_exe, "-y", "-hide_banner",
            "-f", "lavfi", "-i", "color=c=red@0.8:s=120x60:d=0.1",
            "-frames:v", "1", str(wm),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
    )
    assert res_w.returncode == 0

    out = tmp_path / "branded.mp4"
    meta_out: dict = {}
    uniq = UniqualizationOptions(
        enabled=True,
        preset="custom",
        zoom_crop=False,
        ken_burns=True,
        color_grade=True,
        speed=1.0,
        audio_pitch=False,
        progress_bar=True,
    )
    dur = render_short_video(
        source_path=src,
        clips=[RenderClipInput(start=0.0, end=2.5)],
        output_path=out,
        aspect_ratio="9:16",
        crop_mode="crop",
        burn_subtitles=False,
        loudnorm=True,
        music_path=bgm,
        music_volume_db=-22.0,
        music_ducking=True,
        watermark_path=wm,
        watermark_position="top_right",
        watermark_opacity=0.8,
        encoder_mode="auto",
        uniqualization=uniq,
        meta_out=meta_out,
    )
    assert out.exists() and out.stat().st_size > 15_000
    assert 2.2 <= dur <= 2.8
    assert meta_out.get("encoder_used") == enc_name


def test_local_upload_srt_zip_and_cookies_api(tmp_path: Path, monkeypatch):

    monkeypatch.setattr(paths_mod, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(paths_mod, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(paths_mod, "MUSIC_DIR", tmp_path / "music")
    monkeypatch.setattr(paths_mod, "WATERMARK_DIR", tmp_path / "wm")
    monkeypatch.setattr(paths_mod, "COOKIES_FILE", tmp_path / "cookies.txt")
    for d in (paths_mod.OUTPUT_DIR, paths_mod.UPLOADS_DIR, paths_mod.MUSIC_DIR, paths_mod.WATERMARK_DIR):
        d.mkdir(parents=True, exist_ok=True)

    client = TestClient(app)

    # 1) SRT export
    srt = generate_srt_text(
        clips=[RenderClipInput(start=10.0, end=15.0)],
        transcript=[TranscriptCue(start=10.5, end=13.0, text="Тестовая строка")],
        speed=1.0,
    )
    assert "00:00:00,500 --> 00:00:03,000" in srt
    r_srt = client.post(
        "/api/export/srt",
        json={
            "short_title": "Русские субтитры",
            "clips": [{"start": 10.0, "end": 15.0}],
            "transcript": [{"start": 10.5, "end": 13.0, "text": "Тестовая строка"}],
            "speed": 1.0,
        },
    )
    assert r_srt.status_code == 200
    assert "Тестовая строка" in r_srt.text

    # 2) ZIP export with MP4 + cover JPG + SRT + publish description
    jid = "zipjob01"
    (paths_mod.OUTPUT_DIR / f"{jid}.mp4").write_bytes(b"FAKE_MP4_DATA" * 64)
    (paths_mod.OUTPUT_DIR / f"{jid}_cover.jpg").write_bytes(b"\xff\xd8\xff\xe0FAKE_JPG" * 32)
    (paths_mod.OUTPUT_DIR / f"{jid}.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nПривет\n", encoding="utf-8")
    (paths_mod.OUTPUT_DIR / f"{jid}.json").write_text(
        json.dumps(
            {
                "job_id": jid,
                "status": "done",
                "progress": 100,
                "short_title": "Тест Шорт",
                "description": "Описание ролика",
                "hashtags": ["#shorts", "#test"],
                "pinned_comment": "Пишите мнение!",
                "viral_metrics": {
                    "overall_score": 88,
                    "viral_probability": 81,
                    "grade": "A",
                    "verdict": "Сильный потенциал залёта ⚡",
                    "hook_score": 90,
                    "interest_score": 87,
                    "engagement_score": 85,
                    "retention_score": 89,
                    "emotion_score": 84,
                    "payoff_score": 86,
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    assert client.get(f"/api/videos/{jid}_cover.jpg?download=1").status_code == 200
    assert client.get(f"/api/videos/{jid}.srt?download=1").status_code == 200

    r_zip = client.post("/api/export/zip", json={"job_ids": [jid], "archive_name": "Пакет шортсов"})
    assert r_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
        names = zf.namelist()
        assert any(n.endswith(".mp4") for n in names)
        assert any(n.endswith("_cover.jpg") for n in names)
        assert any(n.endswith(".srt") for n in names)
        txt_name = next(n for n in names if n.endswith("_publish.txt"))
        pub_txt = zf.read(txt_name).decode("utf-8")
        assert "Описание ролика" in pub_txt and "#shorts" in pub_txt and "88/100" in pub_txt

    # 3) Local video upload + media & thumb endpoints
    src = _create_synthetic_video(tmp_path / "local_demo.mp4", duration=4.0)
    with src.open("rb") as f:
        r_up = client.post(
            "/api/upload",
            files={"file": ("my_podcast.mp4", f, "video/mp4")},
            data={"target_duration": "30", "shorts_count": "1", "niche_preset": "podcast"},
        )
    assert r_up.status_code == 200
    up_data = r_up.json()
    assert up_data["video"]["source_type"] == "local"
    assert len(up_data["shorts"]) == 1
    assert len(up_data["shorts"][0]["hashtags"]) >= 3
    vid_id = up_data["video"]["video_id"]
    assert client.get(f"/api/uploads/{vid_id}/media").status_code == 200
    assert client.get(f"/api/uploads/{vid_id}/thumb.jpg").status_code == 200

    # 4) Cookies.txt upload & delete
    r_ck = client.post(
        "/api/settings/cookies",
        files={"file": ("cookies.txt", b"# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tabc\n", "text/plain")},
    )
    assert r_ck.status_code == 200 and r_ck.json()["has_cookies_file"] is True
    r_ck_del = client.delete("/api/settings/cookies")
    assert r_ck_del.status_code == 200 and r_ck_del.json()["has_cookies_file"] is False


def test_cover_image_generation_e2e(tmp_path: Path):
    src = _create_synthetic_video(tmp_path / "cover_src.mp4", duration=3.0)
    cover = tmp_path / "cover_out.jpg"
    res = generate_cover_image(
        video_path=src,
        cover_path=cover,
        title="Главный секрет вирусных шортсов 2026",
        aspect_ratio="9:16",
        duration=3.0,
        subtitle_font="Impact",
        subtitle_accent_color="#39FF14",
    )
    assert res is not None and cover.exists()
    assert cover.stat().st_size > 5_000
    # JPEG magic bytes
    assert cover.read_bytes()[:2] == b"\xff\xd8"


def test_viral_score_engine_and_api_endpoint():
    video = VideoMeta(
        video_id="viral01",
        url="https://www.youtube.com/watch?v=viral01",
        title="Главная ошибка бизнеса за 100000 долларов",
        channel="ProChannel",
        duration=300.0,
        thumbnail="",
        has_transcript=True,
        has_heatmap=True,
    )
    strong_transcript = [
        TranscriptCue(start=10.0, end=14.0, text="Почему 90% людей совершают эту роковую ошибку? Шок!"),
        TranscriptCue(start=14.1, end=24.0, text="На самом деле главный секрет денег работает совсем иначе, представьте результат."),
        TranscriptCue(start=24.1, end=36.0, text="Вот главное правило и вывод: никогда не повторяйте этот миф, это решение спасает миллион!"),
    ]
    weak_transcript = [
        TranscriptCue(start=100.0, end=104.0, text="Всем привет ребята, в этом видео мы просто немного поболтаем"),
        TranscriptCue(start=104.1, end=112.0, text="Подписывайтесь на канал, ставьте лайк и жмите колокольчик, ссылка в описании"),
    ]
    heatmap = [
        HeatmapPoint(start_time=10.0, end_time=38.0, value=0.95),
        HeatmapPoint(start_time=100.0, end_time=115.0, value=0.12),
    ]

    strong_clip = [ClipSegment(id="c1", start=10.0, end=36.0, title="Хук", reason="Топ", score=92)]
    weak_clip = [ClipSegment(id="c2", start=100.0, end=112.0, title="Интро", reason="Слабо", score=50)]

    strong_vm = compute_local_viral_metrics(
        video=video,
        clips=strong_clip,
        transcript=strong_transcript,
        heatmap=heatmap,
        short_title="Почему 90% теряют деньги?",
        burn_subtitles=True,
        remove_silence=True,
        crop_mode="smart",
    )
    weak_vm = compute_local_viral_metrics(
        video=video,
        clips=weak_clip,
        transcript=weak_transcript,
        heatmap=heatmap,
        short_title="Всем привет",
        burn_subtitles=False,
        remove_silence=False,
        crop_mode="crop",
    )

    assert 0 <= weak_vm.overall_score < strong_vm.overall_score <= 100
    assert strong_vm.overall_score >= 82
    assert weak_vm.overall_score <= 60
    assert strong_vm.hook_score > weak_vm.hook_score
    assert strong_vm.viral_probability > weak_vm.viral_probability
    assert len(strong_vm.strengths) >= 1
    assert len(weak_vm.improvements) >= 1

    # Verify /api/score endpoint
    client = TestClient(app)
    resp = client.post(
        "/api/score",
        json={
            "video": video.model_dump(),
            "short_title": "Почему 90% теряют деньги?",
            "clips": [c.model_dump() for c in strong_clip],
            "transcript": [t.model_dump() for t in strong_transcript],
            "heatmap": [h.model_dump() for h in heatmap],
            "burn_subtitles": True,
            "remove_silence": True,
            "crop_mode": "smart",
            "mode": "local",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["overall_score"] == strong_vm.overall_score
    assert 1 <= data["viral_probability"] <= 99
    assert data["grade"] in ("S", "A", "B", "C", "D")


def test_scene_cut_snap_char_wrap_natural_boundaries_and_cover_regen(tmp_path: Path, monkeypatch):
    # 1) Scene-cut instant snap in face trajectory
    pts = _smooth_trajectory_with_cuts([(0.0, 0.25, False), (0.5, 0.26, False), (1.0, 0.78, True)])
    assert pts[-1][1] == 0.78  # snapped immediately on scene cut, not slowly drifted

    # 2) Char-budget subtitle wrapping prevents long Russian words from overflowing
    long_words = [
        (0.0, 0.6, "ПРОГРАММИРОВАНИЕ"),
        (0.6, 1.2, "ВОЗМОЖНОСТЕЙ"),
        (1.2, 1.8, "АВТОМАТИЗАЦИИ"),
    ]
    chunks = _split_words_into_chunks(long_words, max_words=3, max_chars=20)
    assert len(chunks) == 3  # each 13-16 char word gets its own clean line!

    # 3) Natural pause / sentence boundary snapping
    tx = [
        TranscriptCue(start=0.0, end=2.0, text="Первая фраза закончена."),
        TranscriptCue(start=2.6, end=6.0, text="Вторая важная мысль начинается здесь"),
        TranscriptCue(start=6.1, end=10.5, text="и заканчивается чётким выводом!"),
        TranscriptCue(start=11.2, end=14.0, text="Следующая тема"),
    ]
    ns, ne = _snap_to_natural_boundaries(1.7, 9.8, tx, duration=20.0)
    assert ns == 2.6  # snapped past sentence end to start of next sentence
    assert ne == 10.5  # snapped cleanly to exclamation mark end

    # 4) Custom frame cover regeneration endpoint + synced_clips in meta_out

    monkeypatch.setattr(paths_mod, "OUTPUT_DIR", tmp_path)
    jid = "covjob1"
    src = _create_synthetic_video(tmp_path / f"{jid}.mp4", duration=3.0)
    (tmp_path / f"{jid}.json").write_text(
        json.dumps({"job_id": jid, "status": "done", "short_title": "Кастом кадр", "aspect_ratio": "9:16", "duration": 3.0}),
        encoding="utf-8",
    )
    client = TestClient(app)
    r = client.post(
        f"/api/jobs/{jid}/cover",
        json={"frame_time": 1.4, "title": "Новый заголовок", "subtitle_font": "Impact", "subtitle_accent_color": "#FFE500"},
    )
    assert r.status_code == 200
    assert (tmp_path / f"{jid}_cover.jpg").exists()

    # Verify meta_out['synced_clips'] is populated on render
    meta_out: dict = {}
    out_mp4 = tmp_path / "synced_out.mp4"
    render_short_video(
        source_path=src,
        clips=[RenderClipInput(start=0.0, end=2.2)],
        output_path=out_mp4,
        aspect_ratio="9:16",
        crop_mode="crop",
        burn_subtitles=False,
        meta_out=meta_out,
    )
    assert len(meta_out.get("synced_clips", [])) >= 1
    # Verify temporary .ffscript was cleaned up
    assert not out_mp4.with_suffix(".ffscript").exists()


def test_all_nine_satisfying_physics_simulations():
    import numpy as np
    from backend.satisfying_bg import (
        ALL_SATISFYING_MODE_IDS,
        SATISFYING_MODES,
        _TextRenderer,
        create_simulation,
        resolve_satisfying_mode,
    )

    assert len(ALL_SATISFYING_MODE_IDS) == 9
    assert set(ALL_SATISFYING_MODE_IDS) == {
        "rings", "multiply", "gap", "grow", "traps", "spikes", "race", "plinko", "battle"
    }
    assert resolve_satisfying_mode("off") is None
    assert resolve_satisfying_mode("random", seed=7) in ALL_SATISFYING_MODE_IDS
    for m in ALL_SATISFYING_MODE_IDS:
        assert m in SATISFYING_MODES

    txt = _TextRenderer()
    w, h = 360, 320
    for mode in ALL_SATISFYING_MODE_IDS:
        sim = create_simulation(mode, w, h, seed=42)
        for step_idx in range(120):  # 4 seconds at 30fps
            sim.step(1.0 / 30.0)
            if step_idx in (59, 119):
                canvas = np.zeros((h, w, 3), dtype=np.uint8)
                glow = np.zeros((h, w, 3), dtype=np.uint8)
                sim.render(canvas, glow, txt)
                assert canvas.shape == (h, w, 3)
                assert int(canvas.max()) > 50, f"Mode {mode} rendered blank frame"
        assert len(sim.sound.events) > 0, f"Mode {mode} emitted no audio events over 4s"


def test_generate_satisfying_media_video_and_wav(tmp_path: Path):
    import wave
    from backend.satisfying_bg import generate_satisfying_media

    vid_out = tmp_path / "sat_battle.mp4"
    aud_out = tmp_path / "sat_battle.wav"
    mode_used, out_v, out_a = generate_satisfying_media(
        mode="battle",
        width=360,
        height=320,
        duration=1.5,
        video_out=vid_out,
        audio_out=aud_out,
        fps=30,
        ffmpeg_exe=get_ffmpeg_exe(),
        seed=11,
    )
    assert mode_used == "battle"
    assert out_v.exists() and out_v.stat().st_size > 4000
    assert out_a is not None and out_a.exists()
    with wave.open(str(out_a), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == 48000
        assert wf.getnframes() >= 48000


def test_satisfying_split_screen_e2e_render_and_health(tmp_path: Path):
    import cv2

    client = TestClient(app)
    h = client.get("/api/health").json()
    assert "satisfying_modes" in h
    assert len(h["satisfying_modes"]) == 9

    src = _create_synthetic_video(tmp_path / "src_sat.mp4", duration=3.0)
    cues = [
        TranscriptCue(
            start=0.2,
            end=2.2,
            text="Смотри до конца этот трюк",
            words=[
                WordTiming(start=0.2, end=0.7, word="Смотри"),
                WordTiming(start=0.7, end=1.1, word="до"),
                WordTiming(start=1.1, end=1.6, word="конца"),
                WordTiming(start=1.6, end=2.2, word="трюк"),
            ],
        )
    ]

    out_50 = tmp_path / "short_sat_rings.mp4"
    meta_out: dict = {}
    uniq = UniqualizationOptions(
        enabled=True,
        preset="soft",
        satisfying_bg="rings",
        satisfying_split="50_50",
        satisfying_audio=True,
        satisfying_audio_db=-16.0,
    )
    dur = render_short_video(
        source_path=src,
        clips=[RenderClipInput(start=0.0, end=2.2)],
        output_path=out_50,
        aspect_ratio="9:16",
        crop_mode="smart",
        burn_subtitles=True,
        subtitle_style="hormozi",
        subtitle_position="center",
        uniqualization=uniq,
        transcript=cues,
        meta_out=meta_out,
    )
    assert out_50.exists() and out_50.stat().st_size > 25_000
    assert 1.8 <= dur <= 2.4
    assert meta_out.get("satisfying_mode_used") == "rings"
    # Verify exact 1080x1920 vertical output
    cap = cv2.VideoCapture(str(out_50))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 1080
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 1920
    cap.release()
    # Verify ALL temporary files cleaned up
    assert not out_50.with_suffix(".sat.mp4").exists()
    assert not out_50.with_suffix(".sat.wav").exists()
    assert not out_50.with_suffix(".ffscript").exists()
    assert not out_50.with_suffix(".ass").exists()

    # Also test 58_42 split with preset='off' + satisfying_bg='race' (independent of color/pitch uniq)
    out_58 = tmp_path / "short_sat_race.mp4"
    meta_58: dict = {}
    uniq_only_sat = UniqualizationOptions(
        enabled=False,
        preset="off",
        satisfying_bg="race",
        satisfying_split="58_42",
        satisfying_audio=True,
    )
    dur2 = render_short_video(
        source_path=src,
        clips=[RenderClipInput(start=0.0, end=1.8)],
        output_path=out_58,
        aspect_ratio="9:16",
        crop_mode="crop",
        burn_subtitles=False,
        uniqualization=uniq_only_sat,
        meta_out=meta_58,
    )
    assert out_58.exists() and out_58.stat().st_size > 20_000
    assert 1.5 <= dur2 <= 2.1
    assert meta_58.get("satisfying_mode_used") == "race"


def test_animated_hook_smart_highlight_auto_emoji_and_sfx_wav(tmp_path: Path):
    import wave
    import numpy as np
    from backend.sfx_service import generate_transition_sfx_wav

    cues = [
        TranscriptCue(
            start=0.2,
            end=2.6,
            text="Главный секрет заработка 100% денег",
            words=[
                WordTiming(start=0.2, end=0.7, word="Главный"),
                WordTiming(start=0.7, end=1.2, word="секрет"),
                WordTiming(start=1.2, end=1.8, word="заработка"),
                WordTiming(start=1.8, end=2.2, word="100%"),
                WordTiming(start=2.2, end=2.6, word="денег"),
            ],
        )
    ]
    ass_path = tmp_path / "smart_emoji.ass"
    res = generate_ass_overlay(
        clips=[RenderClipInput(start=0.0, end=5.0)],
        transcript=cues,
        aspect_ratio="9:16",
        ass_path=ass_path,
        subtitle_style="hormozi",
        subtitle_font="Impact",
        subtitle_accent_color="#FFE500",
        subtitle_animation=True,
        subtitle_smart_highlight=True,
        subtitle_auto_emoji=True,
        top_hook_text="ПОЧЕМУ 90% ТЕРЯЮТ ДЕНЬГИ",
        hook_banner_duration=3.0,
        final_duration=5.0,
    )
    assert res is not None and res.exists()
    text = res.read_text(encoding="utf-8")
    # Animated 3s hook banner ends at 0:00:03.00 (not 5.00) with fad + scale pop
    assert "Dialogue: 1,0:00:00.00,0:00:03.00,HookBanner" in text
    assert r"\fad(160,340)" in text
    # Complementary neon green (&H0014FF39) highlights power words / 100%
    assert "&H0014FF39&" in text
    # Auto-emoji injected with Segoe UI Emoji
    assert "Segoe UI Emoji" in text
    assert ("💰" in text) or ("🤯" in text)

    # Verify procedural transition SFX WAV (hook pop + cut whoosh)
    sfx_wav = generate_transition_sfx_wav(
        out_path=tmp_path / "cuts.sfx.wav",
        total_duration=4.0,
        cut_times=[2.0],
        include_hook_pop=True,
    )
    assert sfx_wav is not None and sfx_wav.exists()
    with wave.open(str(sfx_wav), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == 48000
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
        assert int(np.max(np.abs(samples))) > 3000


def test_sfx_micro_zoom_and_seamless_loop_e2e_render(tmp_path: Path):
    src = _create_synthetic_video(tmp_path / "src_loop.mp4", duration=5.0)
    cues = [
        TranscriptCue(start=0.2, end=1.6, text="Секрет успеха 100%"),
        TranscriptCue(start=2.2, end=3.8, text="Смотри результат ракеты"),
    ]
    out = tmp_path / "loop_sfx.mp4"
    uniq = UniqualizationOptions(
        enabled=True,
        preset="custom",
        zoom_crop=True,
        color_grade=True,
        speed=1.0,
        audio_pitch=False,
        progress_bar=True,
        top_hook_banner=True,
        hook_banner_duration=3.0,
        sfx_transitions=True,
        seamless_loop=True,
    )
    dur = render_short_video(
        source_path=src,
        clips=[
            RenderClipInput(start=0.0, end=1.8, title="Часть 1"),
            RenderClipInput(start=2.0, end=3.9, title="Часть 2"),
        ],
        output_path=out,
        aspect_ratio="9:16",
        crop_mode="crop",
        burn_subtitles=True,
        subtitle_style="hormozi",
        subtitle_smart_highlight=True,
        subtitle_auto_emoji=True,
        uniqualization=uniq,
        short_title="СЕКРЕТ 100%",
        transcript=cues,
    )
    assert out.exists() and out.stat().st_size > 18_000
    # 1.8 + 1.9 = 3.7s minus 0.35s seamless loop crossfade = ~3.35s
    assert 3.1 <= dur <= 3.55
    assert not out.with_suffix(".sfx.wav").exists()
    assert not out.with_suffix(".ffscript").exists()
    assert not out.with_suffix(".ass").exists()


def test_channel_profiles_and_batch_url_queue_filtering(tmp_path: Path, monkeypatch):
    import time as _time
    import backend.main as main_mod
    from backend.models import ShortPack, ViralMetrics

    monkeypatch.setattr(paths_mod, "PROFILES_FILE", tmp_path / "profiles.json")
    client = TestClient(app)

    # 1) Channel Profiles CRUD
    r_list = client.get("/api/profiles")
    assert r_list.status_code == 200
    builtins = r_list.json()
    assert len(builtins) >= 4
    assert any(p["profile_id"] == "builtin_hormozi" for p in builtins)

    r_save = client.post(
        "/api/profiles",
        json={"name": "Мой Тест-Канал", "settings": {"subtitleStyle": "hormozi", "subtitleAutoEmoji": True}},
    )
    assert r_save.status_code == 200
    saved = r_save.json()
    pid = saved["profile_id"]
    assert saved["name"] == "Мой Тест-Канал"

    r_list2 = client.get("/api/profiles").json()
    assert any(p["profile_id"] == pid for p in r_list2)

    # Builtin profiles cannot be deleted
    assert client.delete("/api/profiles/builtin_hormozi").status_code == 400
    # Custom profile can be deleted
    assert client.delete(f"/api/profiles/{pid}").status_code == 200

    # 2) Batch URL Queue with Viral Score threshold filtering
    fake_video = VideoMeta(
        video_id="qvid1234567",
        url="https://www.youtube.com/watch?v=qvid1234567",
        title="Тест очереди",
        channel="TestCh",
        duration=120.0,
        thumbnail="",
    )

    def _fake_bundle(url, **kwargs):
        return fake_video, [], [], []

    async def _fake_analyze(**kwargs):
        p_high = ShortPack(
            pack_id="pk_high",
            short_title="Топовый момент",
            summary="Огонь",
            score=88,
            clips=[ClipSegment(id="c1", start=10, end=35, title="Хук", reason="Сильный", score=88)],
            viral_metrics=ViralMetrics(overall_score=88, viral_probability=85, grade="A", verdict="Высокий потенциал"),
        )
        p_low = ShortPack(
            pack_id="pk_low",
            short_title="Слабый момент",
            summary="Скучно",
            score=58,
            clips=[ClipSegment(id="c2", start=50, end=70, title="Слабый", reason="Ровный", score=58)],
            viral_metrics=ViralMetrics(overall_score=58, viral_probability=45, grade="C", verdict="Средний"),
        )
        return "local", None, "Топовый момент", "", p_high.clips, [p_high, p_low]

    def _fake_enqueue(req, batch_id=None, pack_id=None):
        jid = f"qjob_{pack_id}"
        rj = main_mod.RenderJob(
            job_id=jid,
            batch_id=batch_id,
            pack_id=pack_id,
            status="done",
            progress=100,
            stage="Готово",
            output_url=f"/api/videos/{jid}.mp4",
            download_filename=f"{jid}.mp4",
            short_title=req.short_title,
            video_title=req.video_title,
            video_id=req.video_id,
        )
        with main_mod.JOBS_LOCK:
            main_mod.JOBS[jid] = rj
        return rj

    _patch_app(monkeypatch, "fetch_video_bundle", _fake_bundle)
    _patch_app(monkeypatch, "analyze_video", _fake_analyze)
    _patch_app(monkeypatch, "_enqueue_render_job", _fake_enqueue)

    r_q = client.post(
        "/api/queue/batch",
        json={
            "urls": ["https://www.youtube.com/watch?v=qvid1234567"],
            "min_viral_score": 75,
            "shorts_count": 2,
        },
    )
    assert r_q.status_code == 200
    qid = r_q.json()["queue_id"]

    final_q = None
    for _ in range(30):
        res_q = client.get(f"/api/queue/{qid}").json()
        if res_q["status"] == "done":
            final_q = res_q
            break
        _time.sleep(0.1)

    assert final_q is not None
    assert final_q["processed_urls"] == 1
    assert final_q["accepted_count"] == 1
    assert final_q["skipped_count"] == 1
    assert final_q["rendered_count"] == 1
    packs = final_q["items"][0]["packs"]
    assert len(packs) == 2
    assert packs[0]["accepted"] is True and packs[0]["status"] == "done"
    assert packs[1]["accepted"] is False and packs[1]["status"] == "skipped"


def test_noise_caption_stripping_intro_skip_and_hook_titles(tmp_path: Path):
    from backend.youtube_service import _clean_text
    from backend.analyzer import analyze_locally

    assert _clean_text("[Music]") == ""
    assert _clean_text("♪ [Музыка] [Applause] ♪") == ""
    assert _clean_text("[Music] Главный секрет успеха (смех)") == "Главный секрет успеха"

    # Verify ASS renderer strips [MUSIC] even if present in raw transcript
    ass_path = tmp_path / "no_music.ass"
    res = generate_ass_overlay(
        clips=[RenderClipInput(start=0.0, end=4.0)],
        transcript=[
            TranscriptCue(start=0.0, end=1.2, text="[Music]"),
            TranscriptCue(start=1.3, end=3.5, text="[Музыка] Это работает на 100%!"),
        ],
        aspect_ratio="9:16",
        ass_path=ass_path,
        subtitle_style="hormozi",
    )
    assert res is not None and res.exists()
    ass_txt = res.read_text(encoding="utf-8")
    assert "[MUSIC]" not in ass_txt.upper()
    assert "МУЗЫКА" not in ass_txt.upper()
    assert "РАБОТАЕТ" in ass_txt.upper()

    # Verify local analyzer skips channel intro [0..8s] and produces non-generic hook titles
    video = VideoMeta(
        video_id="introskip12",
        url="https://www.youtube.com/watch?v=introskip12",
        title="AMONG US МУЛЬТИК. АНИМАЦИЯ.",
        channel="Cartoons",
        duration=160.0,
        thumbnail="",
    )
    tx = [
        TranscriptCue(start=0.0, end=4.0, text="Всем привет ребята подписывайтесь на канал"),
        TranscriptCue(start=22.0, end=38.0, text="Почему предатель всегда прячется в вентиляции? Главный секрет победы!"),
        TranscriptCue(start=78.0, end=95.0, text="Оказывается 90% игроков совершают эту критическую ошибку в финале!"),
    ]
    _, _, clips, packs = analyze_locally(video=video, transcript=tx, heatmap=[], chapters=[], target_duration=45, shorts_count=2)
    assert len(packs) >= 1
    for pk in packs:
        assert pk.clips[0].start >= 6.0  # skipped channel intro!
        assert "— Ч." not in pk.short_title  # generated punchy hook title!


def test_autopilot_smart_packaging_and_upload_e2e(tmp_path: Path, monkeypatch):
    import time as _time
    import backend.main as main_mod
    from backend.reframe_service import detect_scene_framing_profile

    monkeypatch.setattr(paths_mod, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(paths_mod, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(paths_mod, "CACHE_DIR", tmp_path / "cache")
    _patch_app(monkeypatch, "is_whisper_available", lambda: False)
    for d in (paths_mod.OUTPUT_DIR, paths_mod.UPLOADS_DIR, paths_mod.CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)

    src = _create_synthetic_video(tmp_path / "cartoon_wide.mp4", duration=4.0)
    prof = detect_scene_framing_profile(src, 0.0, 4.0)
    assert prof["profile"] == "wide"

    # Verify Autopilot assigns distinct physics modes & wide-preserving blur framing for cartoons
    p0 = main_mod._choose_autopilot_packaging("auto", "wide", idx=0, has_transcript=True, run_seed=0)
    p1 = main_mod._choose_autopilot_packaging("auto", "wide", idx=1, has_transcript=True, run_seed=0)
    p2 = main_mod._choose_autopilot_packaging("auto", "wide", idx=2, has_transcript=True, run_seed=0)
    assert p0["crop_mode"] == "blur"
    assert len({p0["satisfying_mode"], p1["satisfying_mode"], p2["satisfying_mode"]}) == 3
    assert p0["uniqualization"].top_hook_banner is False
    assert p0["uniqualization"].sfx_transitions is True

    # Full E2E POST /api/autopilot/upload -> renders ready vertical 9:16 MP4 automatically!
    client = TestClient(app)
    with src.open("rb") as fh:
        r = client.post(
            "/api/autopilot/upload",
            files={"file": ("cartoon_wide.mp4", fh, "video/mp4")},
            data={"style": "auto", "shorts_count": "1", "target_duration": "30"},
        )
    assert r.status_code == 200
    run_id = r.json()["run_id"]

    final_run = None
    for _ in range(120):
        rr = client.get(f"/api/autopilot/{run_id}").json()
        if rr["status"] in ("done", "error"):
            final_run = rr
            break
        _time.sleep(0.25)

    assert final_run is not None
    assert final_run["status"] == "done", f"Autopilot failed: {final_run.get('error')}"
    assert len(final_run["items"]) == 1
    it = final_run["items"][0]
    assert it["status"] == "done"
    assert it["output_url"]
    assert it["satisfying_mode"] is not None
    assert (paths_mod.OUTPUT_DIR / f"{it['job_id']}.mp4").exists()


def test_autopilot_youtube_url_path_and_backend_contract_audit(tmp_path: Path, monkeypatch):
    import ast
    import inspect
    import time as _time
    import backend.youtube_service as ys
    import backend.analyzer as az
    import backend.renderer as rn
    import backend.whisper_service as ws
    import backend.reframe_service as rf
    import backend.sfx_service as sfx
    import backend.satisfying_bg as sb

    # 1) Static AST contract audit: every call across backend/*.py must bind cleanly to real signatures
    funcs = {}
    for mod in (ys, az, rn, ws, rf, sfx, sb):
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if fn.__module__ == mod.__name__ and not name.startswith("_"):
                funcs[name] = inspect.signature(fn)

    for py in Path("backend").glob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in funcs:
                has_star = any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords)
                if not has_star:
                    pos = [object() for _ in node.args]
                    kw = {k.arg: object() for k in node.keywords if k.arg is not None}
                    funcs[node.func.id].bind(*pos, **kw)

    # 2) Exercise YouTube URL Autopilot path with real 4-tuple return from fetch_video_bundle
    monkeypatch.setattr(paths_mod, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(paths_mod, "CACHE_DIR", tmp_path / "cache")
    _patch_app(monkeypatch, "is_whisper_available", lambda: False)
    paths_mod.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths_mod.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    src = _create_synthetic_video(tmp_path / "yt_sample.mp4", duration=4.0)
    fake_meta = VideoMeta(
        video_id="ytauto12345",
        url="https://www.youtube.com/watch?v=ytauto12345",
        title="AMONG US Тест Автопилота",
        channel="TestCh",
        duration=4.0,
        thumbnail="",
        has_transcript=True,
        transcript_language="ru",
        transcript_source="youtube",
    )
    fake_tx = [
        TranscriptCue(start=0.2, end=2.0, text="Главный секрет победы 100%!"),
        TranscriptCue(start=2.1, end=3.8, text="Смотри этот поворот до конца!"),
    ]

    _patch_app(monkeypatch, "fetch_video_bundle", lambda *a, **kw: (fake_meta, fake_tx, [], []))
    _patch_app(monkeypatch, "download_clips_media", lambda url, video_id, clips, **kw: [(src, float(c.start), float(c.end)) for c in clips],
    )

    client = TestClient(app)
    r = client.post(
        "/api/autopilot",
        json={"url": fake_meta.url, "style": "auto", "shorts_count": 1, "target_duration": 30},
    )
    assert r.status_code == 200
    run_id = r.json()["run_id"]

    final_run = None
    for _ in range(120):
        rr = client.get(f"/api/autopilot/{run_id}").json()
        if rr["status"] in ("done", "error"):
            final_run = rr
            break
        _time.sleep(0.25)

    assert final_run is not None
    assert final_run["status"] == "done", f"YouTube Autopilot failed: {final_run.get('error')}"
    assert len(final_run["items"]) == 1
    assert final_run["items"][0]["status"] == "done"
    assert (paths_mod.OUTPUT_DIR / f"{final_run['items'][0]['job_id']}.mp4").exists()


def test_download_clips_media_timeout_and_full_download_strategy(tmp_path: Path, monkeypatch):
    import sys
    import backend.youtube_service as ys

    # 1) Smart full-download threshold: <= 30m or <= 45m with >= 2 ranges prefer single native chunked download
    assert ys.should_prefer_full_download(2151.0, 8) is True
    assert ys.should_prefer_full_download(600.0, 1) is True
    # Very long 90-min podcast or single-clip 36-min cut still uses partial segment download
    assert ys.should_prefer_full_download(5400.0, 3) is False
    assert ys.should_prefer_full_download(2151.0, 1) is False

    # 2) Hard wall-clock timeout in _download_single_segment kills stalled child process cleanly
    t0 = time.monotonic()

    class _SlowPopen(subprocess.Popen):
        def __init__(self, cmd, **kwargs):
            super().__init__([sys.executable, "-c", "import time; time.sleep(10)"], **kwargs)

    monkeypatch.setattr(ys.subprocess, "Popen", _SlowPopen)
    with pytest.raises(RuntimeError, match="Таймаут скачивания сегмента"):
        ys._download_single_segment(
            streams=[("https://example.invalid/v.mp4", "")],
            safe_id="hangtest",
            r_start=100.0,
            r_end=120.0,
            seg_dir=tmp_path / "segments",
            ffmpeg_exe="ffmpeg",
            hard_timeout_sec=1,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 4.5
    assert list((tmp_path / "segments").glob("*.part.mp4")) == []

    # 3) On partial download timeout/failure, download_clips_media immediately falls back to download_video_cached
    fallback_mp4 = tmp_path / "fallback.mp4"
    fallback_mp4.write_bytes(b"0" * 200_000)
    called_full = {"count": 0}

    monkeypatch.setattr(
        ys,
        "_extract_stream_sources",
        lambda *a, **kw: ([("https://example.invalid/v.mp4", "")], None),
    )

    def _fail_segment(*a, **kw):
        raise RuntimeError("Таймаут скачивания сегмента (25с).")

    def _fake_full(*a, **kw):
        called_full["count"] += 1
        return fallback_mp4

    monkeypatch.setattr(ys, "_download_single_segment", _fail_segment)
    monkeypatch.setattr(ys, "download_video_cached", _fake_full)

    clips = [
        RenderClipInput(start=120.0, end=140.0),
        RenderClipInput(start=900.0, end=925.0),
    ]
    progress_msgs: list[str] = []
    res = ys.download_clips_media(
        url="https://www.youtube.com/watch?v=longpodcast1",
        video_id="longpodcast1",
        clips=clips,
        cache_dir=tmp_path / "cache",
        partial_download=True,
        video_duration=5400.0,
        progress_cb=lambda pct, msg: progress_msgs.append(msg),
    )
    assert called_full["count"] == 1
    assert res == [(fallback_mp4, 120.0, 140.0), (fallback_mp4, 900.0, 925.0)]
    assert any("прямое скачивание" in m.lower() for m in progress_msgs)


def test_satisfying_broken_pipe_fallback_and_autopilot_disk_persistence(tmp_path: Path, monkeypatch):
    import backend.main as main_mod
    import backend.satisfying_bg as sb
    from backend.models import AutopilotRun

    # 1) If GPU encoder pipe fails with BrokenPipeError on frame 0, generate_satisfying_media falls back to libx264 cleanly
    real_popen = sb.subprocess.Popen
    calls = {"n": 0}

    def _flaky_popen(cmd, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1 and "h264_nvenc" in cmd:
            # Simulate immediate NVENC session-limit exit so stdin.write hits BrokenPipeError
            import sys
            return real_popen([sys.executable, "-c", "import sys; sys.exit(1)"], **kwargs)
        return real_popen(cmd, **kwargs)

    monkeypatch.setattr(sb.subprocess, "Popen", _flaky_popen)
    vid_out = tmp_path / "sat_fallback.mp4"
    aud_out = tmp_path / "sat_fallback.wav"
    mode_used, v_path, a_path = sb.generate_satisfying_media(
        mode="rings",
        width=320,
        height=240,
        duration=1.0,
        video_out=vid_out,
        audio_out=aud_out,
        fps=15,
        ffmpeg_exe=get_ffmpeg_exe(),
        encoder_args=["-c:v", "h264_nvenc", "-preset", "p2", "-cq", "23", "-pix_fmt", "yuv420p"],
        seed=42,
    )
    assert mode_used == "rings"
    assert calls["n"] == 2  # 1st failed GPU attempt + 2nd clean CPU libx264 fallback
    assert v_path.exists() and v_path.stat().st_size > 1000

    # 2) Finished Autopilot runs survive server restart via OUTPUT_DIR persistence & don't pollute /api/history
    monkeypatch.setattr(paths_mod, "OUTPUT_DIR", tmp_path / "out")
    paths_mod.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    saved_run = AutopilotRun(
        run_id="auto_persist1",
        status="done",
        progress=100,
        stage="Готово!",
        style="auto",
        created_at="2026-12-06T00:00:00+00:00",
    )
    main_mod._save_autopilot_run_to_disk(saved_run)
    with main_mod.AUTOPILOT_LOCK:
        main_mod.AUTOPILOT_RUNS.pop("auto_persist1", None)

    client = TestClient(app)
    r_get = client.get("/api/autopilot/auto_persist1")
    assert r_get.status_code == 200
    assert r_get.json()["status"] == "done"
    assert client.get("/api/history").json() == []


def test_corrupted_cache_auto_purge_and_word_boundary_description(tmp_path: Path):
    import backend.analyzer as az
    import backend.youtube_service as ys

    # 1) Word-boundary truncation never slices Russian words in half
    s = "Тебе достаточно голды. Что я пытаюсь сказать? Если ты хороший игрок, то у тебя всегда будут победы."
    out = az._truncate_at_word_boundary(s, max_len=55)
    assert out.endswith(("?", ".", "…"))
    assert not out.endswith("пытаюс…")

    # 2) Corrupted cached MP4 (> 100 KB of garbage bytes) is detected via ffprobe/ffmpeg and auto-deleted
    corrupt = tmp_path / "badvid123.mp4"
    corrupt.write_bytes(b"NOT_A_VALID_MP4_STREAM" * 10_000)
    assert corrupt.exists()
    found = ys._find_cached_full_media(tmp_path, "badvid123", get_ffmpeg_exe())
    assert found is None
    assert not corrupt.exists()

    # 3) Valid cached MKV/MP4 is found and reused
    valid_mp4 = _create_synthetic_video(tmp_path / "goodvid123.mp4", duration=2.0)
    # Pad size check only requires valid video > 100KB or check direct duration helper
    if valid_mp4.stat().st_size > 100_000:
        assert ys._find_cached_full_media(tmp_path, "goodvid123", get_ffmpeg_exe()) == valid_mp4


def test_story_mode_vs_montage_and_sentence_snapping():
    # Verify sentence boundary snapping prefers uppercase sentence start after '.' over lowercase continuation
    tx = [
        TranscriptCue(start=8.0, end=10.2, text="Это конец прошлой мысли."),
        TranscriptCue(start=10.4, end=13.0, text="Главный секрет победы начинается здесь!"),
        TranscriptCue(start=13.1, end=15.0, text="сожалению это середина фразы"),
        TranscriptCue(start=15.1, end=18.5, text="и финал всей истории готов."),
    ]
    s, e = _snap_to_natural_boundaries(11.8, 17.8, tx, duration=60.0)
    assert s == 10.4  # snapped cleanly to sentence start, NOT 13.1 lowercase fragment
    assert e == 18.5

    # Story mode produces 1 coherent continuous clip per Short; Montage mode produces multi-clip packs
    video = VideoMeta(
        video_id="story1",
        url="https://www.youtube.com/watch?v=story1",
        title="История одного матча",
        channel="StoryCh",
        duration=360.0,
        thumbnail="",
        has_transcript=True,
    )
    long_tx = [
        TranscriptCue(start=float(i * 4), end=float(i * 4 + 3.6), text=f"Секрет номер {i}: невероятный поворот сюжета!")
        for i in range(85)
    ]
    _, _, story_clips, story_packs = analyze_locally(
        video=video,
        transcript=long_tx,
        heatmap=[],
        chapters=[],
        target_duration=45,
        shorts_count=3,
        pacing_mode="story",
    )
    assert len(story_packs) == 3
    for pk in story_packs:
        assert len(pk.clips) == 1
        assert 22.0 <= (pk.clips[0].end - pk.clips[0].start) <= 45.5

    _, _, _, montage_packs = analyze_locally(
        video=video,
        transcript=long_tx,
        heatmap=[],
        chapters=[],
        target_duration=45,
        shorts_count=2,
        pacing_mode="montage",
    )
    assert len(montage_packs) == 2
    assert any(len(pk.clips) >= 2 for pk in montage_packs)


def test_audio_energy_peaks_and_clip_only_whisper(tmp_path: Path, monkeypatch):
    from backend.silence_service import detect_audio_energy_peaks
    import backend.whisper_service as ws

    # 1) Synthesize 8s video: quiet 0..4s (0.04 amp), loud burst 4..6s (0.95 amp), quiet 6..8s
    ffmpeg_exe = get_ffmpeg_exe()
    peak_vid = tmp_path / "audio_peak.mp4"
    cmd = [
        ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15:duration=8",
        "-f", "lavfi", "-i", "aevalsrc=0.04*sin(2*PI*300*t)+0.88*between(t\\,4\\,6)*sin(2*PI*650*t):s=48000:d=8",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", str(peak_vid),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    assert res.returncode == 0, res.stderr

    pts = detect_audio_energy_peaks(ffmpeg_exe, peak_vid, duration=8.0, window_sec=2.0)
    assert len(pts) >= 3
    top_pt = max(pts, key=lambda p: p.value)
    assert 3.5 <= top_pt.start_time <= 5.5
    assert top_pt.value >= 0.85

    # 2) Clip-only Whisper extracts tiny WAV and shifts word timestamps back to original timeline offset
    class _FakeWord:
        def __init__(self, start, end, word):
            self.start, self.end, self.word = start, end, word

    class _FakeSeg:
        def __init__(self):
            self.start, self.end, self.text = 0.2, 1.5, "Привет мир!"
            self.words = [_FakeWord(0.2, 0.8, "Привет"), _FakeWord(0.85, 1.5, "мир!")]

    class _FakeInfo:
        language = "ru"

    class _FakeModel:
        def transcribe(self, wav_path, **kwargs):
            assert Path(wav_path).exists() and Path(wav_path).stat().st_size > 1000
            return [_FakeSeg()], _FakeInfo()

    monkeypatch.setattr(ws, "_get_whisper_model", lambda size: _FakeModel())
    lang, cues = ws.transcribe_clip_segments(
        clip_entries=[(peak_vid, 1.0, 4.0, 120.0)],
        ffmpeg_exe=ffmpeg_exe,
        model_size="tiny",
    )
    assert lang == "ru"
    assert len(cues) == 1
    assert abs(cues[0].start - 120.2) < 0.05
    assert abs(cues[0].words[1].start - 120.85) < 0.05


def test_free_local_llm_json_extraction_and_analysis(monkeypatch):
    import asyncio
    import backend.analyzer as az

    # Handles DeepSeek/Qwen <think> tags and markdown fences cleanly
    parsed = az._extract_json_object('<think>reasoning here</think>\n```json\n{"ok": 42}\n```')
    assert parsed == {"ok": 42}

    fake_response_json = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "overall_summary": "Локальный ИИ выбрал 1 сюжетный шорт.",
                            "shorts": [
                                {
                                    "short_title": "НЕВЕРОЯТНЫЙ ФИНАЛ МАТЧА!",
                                    "summary": "Цельная сцена развязки",
                                    "description": "Смотри до конца этот момент!",
                                    "hashtags": ["#shorts", "#dota2"],
                                    "pinned_comment": "А вы бы так смогли?",
                                    "clips": [{"start": 10.0, "end": 42.0, "title": "Финал", "reason": "Кульминация", "score": 92}],
                                    "viral_metrics": {
                                        "overall_score": 89,
                                        "viral_probability": 84,
                                        "hook_score": 90,
                                        "interest_score": 88,
                                        "engagement_score": 86,
                                        "retention_score": 91,
                                        "emotion_score": 87,
                                        "payoff_score": 92,
                                        "verdict": "Топовый сюжетный момент!",
                                        "strengths": ["Сильный хук"],
                                        "improvements": ["Добавить музыку"],
                                    },
                                }
                            ],
                        },
                        ensure_ascii=False,
                    )
                }
            }
        ]
    }

    class _MockResp:
        status_code = 200
        text = ""
        def json(self):
            return fake_response_json

    class _MockClient:
        def __init__(self, **kw):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *a):
            return False
        async def post(self, url, json=None, **kw):
            assert url == "http://127.0.0.1:11434/v1/chat/completions"
            assert json["model"] == "qwen2.5:7b"
            return _MockResp()

    monkeypatch.setattr(az.httpx, "AsyncClient", _MockClient)
    video = VideoMeta(
        video_id="llm1", url="https://www.youtube.com/watch?v=llm1",
        title="Матч века", channel="Ch", duration=120.0, thumbnail="", has_transcript=True,
    )
    mode_used, notice, title, summary, clips, packs = asyncio.run(
        az.analyze_video(
            video=video,
            transcript=[TranscriptCue(start=10.0, end=42.0, text="Невероятный финал матча!")],
            heatmap=[],
            chapters=[],
            target_duration=45,
            mode="auto",
            local_llm_url="http://127.0.0.1:11434",
            local_llm_model="qwen2.5:7b",
            pacing_mode="story",
        )
    )
    assert mode_used == "local_llm"
    assert title == "НЕВЕРОЯТНЫЙ ФИНАЛ МАТЧА!"
    assert len(packs) == 1 and len(packs[0].clips) == 1
    assert packs[0].viral_metrics.overall_score == 89


def test_cancel_registry_quick_rebuild_and_storage_management(tmp_path: Path, monkeypatch):
    import sys
    import backend.main as main_mod
    from backend.cancel_registry import CancelRegistry

    # 1) CancelRegistry kills active subprocesses and linked children immediately
    reg = CancelRegistry()
    reg.link("run_parent", "job_child")
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"])
    reg.register_process("job_child", p)
    t0 = time.monotonic()
    killed = reg.cancel("run_parent")
    assert killed == 1
    assert reg.is_cancelled("job_child") is True
    assert p.poll() is not None
    assert (time.monotonic() - t0) < 3.0

    # 2) Storage stats, upload auto-prune (>24h), outputs old cleanup, and 1-click quick rebuild E2E
    monkeypatch.setattr(paths_mod, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(paths_mod, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(paths_mod, "CACHE_DIR", tmp_path / "cache")
    _patch_app(monkeypatch, "is_whisper_available", lambda: False)
    for d in (paths_mod.OUTPUT_DIR, paths_mod.UPLOADS_DIR, paths_mod.CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)

    old_up = paths_mod.UPLOADS_DIR / "stale_upload.mp4"
    old_up.write_bytes(b"1" * 4096)
    old_ts = time.time() - 30 * 3600
    os.utime(old_up, (old_ts, old_ts))
    fresh_up = paths_mod.UPLOADS_DIR / "fresh_upload.mp4"
    fresh_up.write_bytes(b"2" * 4096)

    removed_up = main_mod._prune_old_uploads(max_age_hours=24.0)
    assert removed_up == 1
    assert not old_up.exists() and fresh_up.exists()

    client = TestClient(app)
    r_st = client.get("/api/storage")
    assert r_st.status_code == 200
    assert r_st.json()["uploads"]["file_count"] == 1

    # Render a quick local Short via /api/render -> verify .req.json saved -> call /api/jobs/{id}/rebuild!
    _create_synthetic_video(paths_mod.UPLOADS_DIR / "loc_reb1.mp4", duration=3.5)
    r_rend = client.post(
        "/api/render",
        json={
            "url": "local://loc_reb1",
            "video_id": "loc_reb1",
            "video_title": "Test Local",
            "short_title": "Старый заголовок",
            "source_type": "local",
            "video_duration": 3.5,
            "clips": [{"start": 0.0, "end": 3.0, "title": "Сцена"}],
            "aspect_ratio": "9:16",
            "crop_mode": "blur",
            "burn_subtitles": False,
        },
    )
    assert r_rend.status_code == 200
    orig_id = r_rend.json()["job_id"]
    for _ in range(80):
        j = client.get(f"/api/jobs/{orig_id}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.25)
    assert j["status"] == "done", j.get("error")
    assert j["can_rebuild"] is True
    assert (paths_mod.OUTPUT_DIR / f"{orig_id}.req.json").exists()

    r_reb = client.post(
        f"/api/jobs/{orig_id}/rebuild",
        json={"short_title": "НОВЫЙ ХУК 2026!", "satisfying_bg": "rings"},
    )
    assert r_reb.status_code == 200
    reb_id = r_reb.json()["job_id"]
    for _ in range(100):
        j2 = client.get(f"/api/jobs/{reb_id}").json()
        if j2["status"] in ("done", "error"):
            break
        time.sleep(0.25)
    assert j2["status"] == "done", j2.get("error")
    assert j2["short_title"] == "НОВЫЙ ХУК 2026!"
    assert j2["satisfying_mode"] == "rings"

    # Prune keeping latest 1 removes the older job cleanly
    r_pr = client.delete("/api/outputs/old?keep_latest=1")
    assert r_pr.status_code == 200
    assert r_pr.json()["pruned_jobs"] == 1
    assert len(client.get("/api/history").json()) == 1

    # Cancel endpoints return clean JSON
    assert client.post(f"/api/jobs/{reb_id}/cancel").status_code == 200
    assert client.post("/api/autopilot/auto_missing1/cancel").status_code == 200
    assert client.post("/api/queue/q_missing1/cancel").status_code == 200
