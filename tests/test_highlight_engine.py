import subprocess
from pathlib import Path

import numpy as np

from backend.analyzer import analyze_locally, analyze_video, compute_local_viral_metrics
from backend.highlight_engine import (
    STEP,
    MediaSignals,
    analyze_text,
    build_units,
    extract_media_signals,
    find_viral_moments,
    format_candidates_for_prompt,
    load_or_extract_signals,
)
from backend.models import ClipSegment, TranscriptCue, VideoMeta, WordTiming
from backend.youtube_service import get_ffmpeg_exe


def _video(duration: float, vid: str = "eng1") -> VideoMeta:
    return VideoMeta(
        video_id=vid,
        url=f"https://www.youtube.com/watch?v={vid}",
        title="Тестовое видео про игру",
        channel="Ch",
        duration=duration,
        thumbnail="",
    )


def _filler(start: float, end: float, step: float = 4.0) -> list[TranscriptCue]:
    out = []
    t = start
    while t + step <= end:
        out.append(TranscriptCue(start=t, end=t + step - 0.3, text="мы идём дальше по карте и смотрим вокруг."))
        t += step
    return out


def _synthetic_signals(duration: float, peaks: list[tuple[float, float]], with_video: bool = False) -> MediaSignals:
    n = int(np.ceil(duration / STEP))
    base = np.full(n, 0.15, dtype=np.float32)
    exc = np.zeros(n, dtype=np.float32)
    for (a, b) in peaks:
        ia, ib = int(a / STEP), int(b / STEP)
        base[ia:ib] = 0.9
        exc[ia:ib] = 1.0
    return MediaSignals(
        duration=duration,
        loudness=base.copy(),
        excitement=exc,
        onset=base.copy(),
        active=np.ones(n, dtype=np.float32),
        motion=base.copy() if with_video else None,
    )


def test_text_profile_detects_hooks_emotion_payoff_and_penalties():
    hook = analyze_text("Почему 90% игроков совершают эту ошибку?")
    assert hook.question and hook.hook >= 0.6 and hook.numbers >= 1

    emo = analyze_text("Офигеть, какого чёрта он это сделал!")
    assert emo.emotion >= 0.7 and emo.exclaim

    payoff = analyze_text("Поэтому в итоге мы победили.")
    assert payoff.payoff >= 0.5 and payoff.terminal and not payoff.dangling

    cta = analyze_text("Подписывайтесь на канал и ставьте лайк")
    assert cta.cta
    assert analyze_text("Всем привет, ребята!").intro
    assert analyze_text("и потом он ушёл").bad_start
    assert analyze_text("он сказал что").dangling


def test_build_units_splits_on_punctuation_and_pauses_with_word_timings():
    words = [
        WordTiming(start=0.0, end=0.4, word="Это"),
        WordTiming(start=0.4, end=0.8, word="первая."),
        WordTiming(start=0.9, end=1.3, word="Вторая"),
        WordTiming(start=1.3, end=1.7, word="фраза"),
        WordTiming(start=3.0, end=3.4, word="третья"),  # 1.3 s pause -> new unit even without punctuation
        WordTiming(start=3.4, end=3.8, word="мысль"),
    ]
    units = build_units([TranscriptCue(start=0.0, end=3.8, text="Это первая. Вторая фраза третья мысль", words=words)])
    assert [u.text for u in units] == ["Это первая.", "Вторая фраза", "третья мысль"]
    assert units[1].gap_after >= 1.2


def test_engine_picks_hook_to_payoff_scene_not_filler_or_intro():
    duration = 300.0
    tx = [TranscriptCue(start=0.0, end=6.0, text="Всем привет, ребята! Подписывайтесь на канал.")]
    tx += _filler(8.0, 120.0)
    strong = [
        TranscriptCue(start=120.0, end=124.0, text="Почему никто не знает этот секрет?"),
        TranscriptCue(start=124.2, end=130.0, text="Я впервые увидел, как он взорвал всю базу за 10 секунд!"),
        TranscriptCue(start=130.2, end=136.0, text="Офигеть, какого чёрта, это просто невероятно!"),
        TranscriptCue(start=136.2, end=142.0, text="Все были в шоке, никто не верил своим глазам!"),
        TranscriptCue(start=142.2, end=148.0, text="Оказывается, он готовил этот план с самого начала."),
        TranscriptCue(start=148.2, end=154.0, text="Поэтому в итоге мы выиграли этот матч."),
    ]
    tx += strong
    tx += _filler(158.0, 296.0)
    video = _video(duration)
    sig = _synthetic_signals(duration, [(128.0, 140.0)])

    res = find_viral_moments(
        duration=duration, transcript=tx, heatmap=[], chapters=[], signals=sig,
        count=1, min_len=22.0, max_len=45.0, target_len=38.0,
    )
    assert res.moments, "engine must find a moment"
    m = res.moments[0]
    # Starts on the question hook (not mid-sentence, not the intro) and ends on the payoff sentence
    assert 119.5 <= m.start <= 120.1
    assert 153.5 <= m.end <= 154.6
    assert "секрет" in m.title.lower() or "почему" in m.title.lower()
    assert "аудио-эмоции" in res.signals_used and "смысл речи" in res.signals_used
    assert m.score100 >= 70
    prompt_block = format_candidates_for_prompt(res.top_candidates)
    assert "[119" in prompt_block or "[120" in prompt_block

    # Full analyzer path: clip carries the engine breakdown and the score blends it in
    title, summary, clips, packs = analyze_locally(
        video, tx, [], [], target_duration=45, shorts_count=2, signals=sig
    )
    assert len(packs) == 2
    best = max(packs, key=lambda p: p.clips[0].score)
    assert 119.5 <= best.clips[0].start <= 120.1
    assert best.clips[0].signals and best.clips[0].signals["hook"] > 0.4
    # The two packs never overlap
    (a,), (b,) = packs[0].clips, packs[1].clips
    assert a.end <= b.start or b.end <= a.start
    assert "Мультисигнальный" in summary


def test_engine_without_transcript_uses_audio_and_motion_peaks():
    duration = 600.0
    video = _video(duration, "noTx01")
    sig = _synthetic_signals(duration, [(300.0, 318.0)], with_video=True)
    title, summary, clips, packs = analyze_locally(
        video, [], [], [], target_duration=45, shorts_count=1, signals=sig
    )
    clip = packs[0].clips[0]
    assert clip.start <= 300.0 <= clip.end or clip.start <= 310.0 <= clip.end
    assert 15.0 <= clip.end - clip.start <= 45.5
    assert "эмоц" in clip.reason.lower() or "энергичн" in clip.reason.lower()
    assert "динамика кадра" in summary


def test_engine_score_blending_rewards_strong_signals():
    video = _video(200.0, "blend1")
    tx = [TranscriptCue(start=10.0, end=40.0, text="Мы просто идём по карте и разговариваем о погоде.")]
    weak = ClipSegment(id="w", start=10.0, end=40.0, title="t", reason="r",
                       signals={"hook": 0.1, "interest": 0.1, "climax": 0.2, "payoff": 0.1, "density": 0.3})
    strong = weak.model_copy(update={"id": "s", "signals": {"hook": 0.95, "interest": 0.9, "climax": 1.0, "payoff": 0.9, "density": 0.9}})
    vm_weak = compute_local_viral_metrics(video, [weak], tx, [])
    vm_strong = compute_local_viral_metrics(video, [strong], tx, [])
    assert vm_strong.overall_score >= vm_weak.overall_score + 10
    assert vm_strong.hook_score > vm_weak.hook_score


def test_media_signals_from_real_media_detect_burst_motion_and_cache(tmp_path: Path):
    ffmpeg = get_ffmpeg_exe()
    src = tmp_path / "burst.mp4"
    # 0-12 s: static grey frame + quiet tone; 12-18 s: moving test pattern + loud burst; 18-30 s: static + quiet
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=gray:s=160x90:r=10:d=12",
        "-f", "lavfi", "-i", "testsrc2=s=160x90:r=10:d=6",
        "-f", "lavfi", "-i", "color=c=gray:s=160x90:r=10:d=12",
        "-f", "lavfi", "-i",
        "aevalsrc=0.03*sin(2*PI*220*t)+0.9*between(t\\,12\\,18)*sin(2*PI*700*t)*sin(2*PI*3*t):s=16000:d=30",
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
        "-map", "[v]", "-map", "3:a",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    assert res.returncode == 0, res.stderr

    sig = extract_media_signals(ffmpeg, src, 30.0, with_video=True)
    assert sig is not None and sig.has_video
    peak_t = int(np.argmax(sig.excitement)) * STEP
    assert 11.5 <= peak_t <= 18.5
    burst = sig.motion[int(13 / STEP): int(17 / STEP)].mean()
    calm = sig.motion[int(2 / STEP): int(10 / STEP)].mean()
    assert burst > calm + 0.3
    assert any(11.0 <= c <= 13.0 for c in sig.cuts)
    hm = sig.to_heatmap()
    assert hm and max(hm, key=lambda p: p.value).start_time >= 10.0

    cache = tmp_path / "sig.npz"
    first = load_or_extract_signals(ffmpeg, src, 30.0, cache, with_video=True)
    assert cache.exists() and first is not None
    again = MediaSignals.load(cache)
    assert again is not None and again.has_video
    assert np.allclose(again.excitement, first.excitement)


def test_analyze_video_passes_engine_candidates_to_llm(monkeypatch):
    import asyncio
    import backend.analyzer as az

    captured = {}

    async def fake_gemini(**kwargs):
        captured.update(kwargs)
        raise RuntimeError("quota")

    monkeypatch.setattr(az, "analyze_with_gemini", fake_gemini)
    duration = 300.0
    tx = _filler(8.0, 120.0) + [
        TranscriptCue(start=120.0, end=124.0, text="Почему никто не знает этот секрет?"),
        TranscriptCue(start=124.2, end=150.0, text="Офигеть, это невероятно, все в шоке! Поэтому в итоге мы победили."),
    ] + _filler(152.0, 296.0)
    mode, notice, title, summary, clips, packs = asyncio.run(
        analyze_video(
            video=_video(duration, "llm1"), transcript=tx, heatmap=[], chapters=[], target_duration=45,
            mode="auto", shorts_count=1, gemini_api_key="test-key",
            signals=_synthetic_signals(duration, [(124.0, 140.0)]),
        )
    )
    assert "candidates_text" in captured and "балл" in captured["candidates_text"]
    assert mode == "local" and notice and "Gemini" in notice
    assert packs and packs[0].clips[0].signals


def test_youtube_heatmap_start_bias_is_capped():
    from backend.highlight_engine import _heatmap_bins
    from backend.models import HeatmapPoint

    duration = 1000.0
    pts = [HeatmapPoint(start_time=i * 10.0, end_time=(i + 1) * 10.0, value=0.2) for i in range(100)]
    pts[0].value = 1.0  # everyone watches the first seconds
    pts[60].value = 0.8  # real re-watch peak
    arr = _heatmap_bins(pts, int(duration / STEP))
    assert arr[int(605 / STEP)] > arr[int(5 / STEP)]


def test_whisper_model_resolution(monkeypatch):
    import backend.whisper_service as ws

    monkeypatch.delenv("CLIPPULSE_WHISPER_MODEL", raising=False)
    monkeypatch.setitem(ws._DEVICE_STATE, "device", "cuda")
    assert ws.resolve_model_size("auto") == "large-v3-turbo"
    assert ws.resolve_model_size(None) == "large-v3-turbo"
    assert ws.resolve_model_size("small") == "small"
    monkeypatch.setitem(ws._DEVICE_STATE, "device", "cpu")
    assert ws.resolve_model_size("auto") == "small"
