from pathlib import Path

import numpy as np
import pytest

from backend import audio_events
from backend.highlight_engine import STEP, MediaSignals, find_viral_moments
from backend.models import ClipSegment, TranscriptCue, VideoMeta
from backend.publish_text import (
    build_hashtags,
    build_publish_pack,
    canonical_forms,
    detect_niche,
    extract_keywords,
)
from backend.youtube_service import _author_tags, parse_comment_timestamps


def _video(duration: float, vid: str = "pub1") -> VideoMeta:
    return VideoMeta(
        video_id=vid,
        url=f"https://www.youtube.com/watch?v={vid}",
        title="Булгаков и Сталин: история одного звонка",
        channel="Литература LIVE",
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


def _flat_signals(duration: float) -> MediaSignals:
    n = int(np.ceil(duration / STEP))
    flat = np.full(n, 0.3, dtype=np.float32)
    return MediaSignals(
        duration=duration, loudness=flat.copy(), excitement=np.zeros(n, np.float32),
        onset=flat.copy(), active=np.ones(n, np.float32),
    )


def test_comment_timestamps_weights_and_clock_times():
    comments = [
        {"text": "Доброе утро! В 8:00 я начинаю день с вашего выпуска", "like_count": 40},
        {"text": "8:11 ору 😂", "like_count": 25},
        {"text": "на 12:10 он сказал главное", "like_count": 0},
        {"text": "смотрю в 7:45 утра", "like_count": 2},
        {"text": "1:02:03 лучший момент", "like_count": 3},
        {"text": "Содержание: 0:10 вступление 1:00 детство 2:00 война 3:00 Москва", "like_count": 300},
    ]
    marks = parse_comment_timestamps(comments, duration=4000)
    times = {m.time for m in marks}
    assert 480.0 not in times and 465.0 not in times  # clock times are not video moments
    assert {491.0, 730.0, 3723.0} <= times
    by_t = {m.time: m.weight for m in marks}
    assert by_t[491.0] > by_t[730.0]  # likes + reaction emoji outweigh a plain mention
    assert by_t[60.0] < 1.0  # table of contents is spread thin
    assert all(0 < m.time < 4000 for m in marks)


def test_viewer_marks_steer_the_engine_to_the_moment_viewers_named():
    duration = 400.0
    tx = _filler(0.0, 396.0)
    kwargs = dict(duration=duration, transcript=tx, heatmap=[], chapters=[], signals=_flat_signals(duration),
                  count=1, min_len=20.0, max_len=40.0, target_len=32.0)
    res = find_viral_moments(viewer_marks=[(250.0, 3.5), (251.0, 2.0)], **kwargs)
    m = res.moments[0]
    assert m.start - 5 <= 250.0 <= m.end
    assert "Зрители отметили" in m.reason
    assert any("таймкоды зрителей" in s for s in res.signals_used)


def test_laughter_after_punchline_is_kept_and_rewarded():
    duration = 300.0
    tx = _filler(0.0, 140.0) + [
        TranscriptCue(start=140.0, end=146.0, text="Знаешь, почему он никогда не берёт зонт?"),
        TranscriptCue(start=146.2, end=160.0, text="Потому что в итоге дождь сам его обходит стороной!"),
    ] + _filler(166.0, 296.0)
    sig = _flat_signals(duration)
    n = sig.n_bins
    laugh = np.zeros(n, dtype=np.float32)
    laugh[int(160.2 / STEP) : int(164.5 / STEP)] = 1.0  # laughter in the pause after the punchline
    sig.events = {"laughter": laugh, "applause": np.zeros(n, np.float32),
                  "scream": np.zeros(n, np.float32), "boom": np.zeros(n, np.float32)}
    res = find_viral_moments(duration=duration, transcript=tx, heatmap=[], chapters=[], signals=sig,
                             count=1, min_len=18.0, max_len=40.0, target_len=30.0)
    m = res.moments[0]
    assert m.start <= 160.0 and m.end >= 164.0, (m.start, m.end)
    assert "Смех" in m.reason
    assert "смех и реакции (нейросеть)" in res.signals_used


def test_media_signals_roundtrip_with_events(tmp_path: Path):
    sig = _flat_signals(30.0)
    sig.events = {"laughter": np.linspace(0, 1, sig.n_bins, dtype=np.float32)}
    path = tmp_path / "s.npz"
    sig.save(path)
    back = MediaSignals.load(path)
    assert back is not None and back.events is not None
    assert np.allclose(back.events["laughter"], sig.events["laughter"])
    plain = _flat_signals(30.0)
    plain.save(path)
    assert MediaSignals.load(path).events is None


def test_yamnet_features_and_grid_mapping():
    x = np.random.default_rng(0).standard_normal(16000 * 3).astype(np.float32) * 0.1
    p = audio_events.log_mel_patches(x)
    assert p.shape[1:] == (96, 64) and p.shape[0] == 1 + (len(x) - 15600) // 7680
    raw = {"laughter": np.array([0.0, 0.9, 0.0], dtype=np.float32)}
    grid = audio_events._to_grid(raw, n_bins=8, step=0.5)["laughter"]
    assert grid[0] == 0.0 and grid[1] == 1.0 and grid[2] == 1.0  # patch 1 = 0.72 .. 1.2 s (its centre)
    assert grid[3:].max() == 0.0


@pytest.mark.skipif(not audio_events.model_ready(), reason="YAMNet model not downloaded")
def test_yamnet_model_hears_silence_not_laughter():
    patches = audio_events.log_mel_patches(np.zeros(16000 * 2, dtype=np.float32))
    scores = audio_events.score_patches(patches)
    assert scores is not None and float(scores["laughter"].max()) < 0.05


def test_publish_pack_uses_names_topic_and_source():
    video = _video(600.0)
    tx = [
        TranscriptCue(start=0.0, end=5.0, text="Сегодня поговорим о том, как жил писатель."),
        TranscriptCue(start=100.0, end=106.0, text="Почему Сталин позвонил Булгакову именно в тот день?"),
        TranscriptCue(start=106.2, end=114.0, text="Булгаков был уверен, что это розыгрыш. Он бросил трубку!"),
        TranscriptCue(start=114.2, end=124.0, text="Но звонок повторили, и Булгаков понял, что это правда."),
    ]
    clip = ClipSegment(id="c1", start=100.0, end=124.0, title="Почему Сталин позвонил Булгакову?",
                       reason="😂 Смех в кадре • ❓ Цепляющий вопрос", excerpt="")
    pp = build_publish_pack("Почему Сталин позвонил Булгакову?", video, [clip], "podcast", tx)
    assert pp.hashtags[0] == "#shorts" and len(pp.hashtags) <= 8
    assert any("булгаков" in t for t in pp.hashtags) and any("сталин" in t for t in pp.hashtags)
    assert "#подкаст" in pp.hashtags
    assert pp.title_variants and pp.title_variants[0] == "Почему Сталин позвонил Булгакову?"
    assert "Источник: Литература LIVE" in pp.description
    assert "#" not in pp.description  # hashtags are their own block
    assert "смех" in pp.pinned_comment.lower()
    kws = extract_keywords("мы просто идём дальше и замечательно смотрим вокруг", "", "")
    assert kws == []  # ordinary words said once never become hashtags


def _meta(title: str, tags=(), categories=(), source_type="youtube") -> VideoMeta:
    return VideoMeta(video_id="n1", url="", title=title, channel="Канал", duration=60.0, thumbnail="",
                     tags=list(tags), categories=list(categories), source_type=source_type)


def test_niche_and_game_tags_come_from_youtube_metadata():
    dota = _meta("DOTA 2 репортёр весь 1 сезон", tags=["Dota", "Dota2", "репортёр"], categories=["People & Blogs"])
    assert detect_niche(dota) == ("gaming", ["#dota2", "#дота2"])
    cartoon = _meta("AMONG US МУЛЬТИК. АНИМАЦИЯ", tags=["мультик among us", "анимация", "among_us"])
    assert detect_niche(cartoon) == ("animation", ["#amongus", "#амонгас"])  # a cartoon about a game
    lecture = _meta("Булгаков и Сталин", tags=["уроки истории", "история"], categories=["Education"])
    assert detect_niche(lecture) == ("history", [])
    assert detect_niche(_meta("Моя история: как я провёл лето")) == (None, [])  # "story", not history

    tags = build_hashtags(["дота", "репортёр"], "general", "Mr. Almaz", topic_tags=["#dota2", "#дота2"],
                          detected_niche="gaming")
    assert tags[:3] == ["#shorts", "#dota2", "#дота2"] and "#игры" in tags and "#интересно" not in tags
    assert "#дота" not in tags and "#репортёр" in tags and len(tags) <= 8  # one topic takes one slot
    chosen = build_hashtags([], "podcast", "", topic_tags=["#dota2", "#дота2"], detected_niche="gaming")
    assert "#подкаст" in chosen and "#dota2" in chosen and "#игры" not in chosen  # the user's niche wins
    assert build_hashtags([], "general", "") == ["#shorts", "#интересно"]  # nothing known -> as before


def test_hashtags_use_the_searchable_form_of_a_word():
    speech = "Булгаков писал ночью. Булгакову позвонили. О Булгакове спорят. Он уехал на Кавказ, жил на Кавказе."
    assert canonical_forms(["булгакову", "кавказе"], speech, []) == ["булгаков", "кавказ"]
    assert canonical_forms(["булгакова"], "", ["михаил булгаков", "мастер и маргарита"]) == ["булгаков"]
    assert canonical_forms(["сталинграда"], "Сталин. Сталинград. Под Сталинградом", []) == ["сталинград"]
    assert extract_keywords("он смотрит и смотрит, говорит и говорит", "", "") == []  # verbs are not topics


def test_local_file_game_from_speech_and_author_hashtags():
    local = _meta("запись_obs_2026", source_type="local")
    speech = "ну что, заходим в доту. дота сегодня тяжёлая. в доте так всегда. люблю доту"
    assert detect_niche(local, speech) == ("gaming", ["#dota2", "#дота2"])
    assert detect_niche(local, "один раз сказал дота") == (None, [])
    info = {"tags": ["Dota 2", "dota 2"], "description": "Смотри https://site.ru/page#top и #анимация #among_us &#38;"}
    assert _author_tags(info) == ["Dota 2", "анимация", "among_us"]
