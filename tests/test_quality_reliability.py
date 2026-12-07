"""Readable captions, clean sound and picture, smarter ad placement, plain-language errors."""
import re
import subprocess


from backend.ad_insert import ad_box, pick_ad_moment, scene_cuts
from backend.errors import explain_error
from backend.models import RenderClipInput, RenderRequest, TranscriptCue
from backend.renderer import (
    _build_word_highlight_dialogues,
    _hold_chunks_on_screen,
    _split_words_into_chunks,
    subtitle_rows,
)
from backend.youtube_service import get_ffmpeg_exe


# ---------- captions ----------

def test_caption_chunks_end_at_sentence_ends_and_pauses():
    words = [
        (0.0, 0.3, "Он"), (0.3, 0.7, "закончил."), (0.75, 1.0, "Потом"),  # sentence end inside 3 words
        (1.0, 1.4, "пошёл"), (2.4, 2.8, "домой"),  # 1 s pause before "домой"
    ]
    chunks = [[w for _, _, w in ch] for ch in _split_words_into_chunks(words, max_words=3, max_chars=30)]
    assert chunks[0] == ["Он", "закончил."]
    assert ["Потом", "пошёл"] in chunks
    assert chunks[-1] == ["домой"]  # the orphan is not glued across the pause


def test_short_caption_stays_readable_but_never_runs_into_the_next():
    chunks = [[(1.0, 1.17, "Bang.")], [(1.5, 1.9, "Дальше")], [(5.0, 5.3, "Да!")]]
    _hold_chunks_on_screen(chunks)
    assert chunks[0][-1][1] == 1.48  # extended, stops 0.02 s before the next caption
    assert abs(chunks[1][-1][1] - 2.25) < 1e-9  # lingers 0.35 s after the last word
    assert chunks[2][-1][1] >= 5.0 + 0.7 - 1e-9  # last caption: at least 0.7 s on screen


def test_no_flicker_between_words_of_one_caption():
    chunk = [(0.0, 0.3, "раз"), (0.6, 0.9, "два"), (1.3, 1.6, "три")]  # 0.3-0.4 s gaps between words
    rows = _build_word_highlight_dialogues(chunk, uppercase=True, accent_ass="&H0000E5FF", pop_animation=True)
    assert [round(e, 2) for _, e, _ in rows[:-1]] == [0.6, 1.3]  # each step lasts until the next word


def test_srt_cues_never_overlap_and_short_cues_are_extended():
    clips = [RenderClipInput(start=0.0, end=10.0, title="x")]
    tx = [
        TranscriptCue(start=1.0, end=3.0, text="Первая фраза."),
        TranscriptCue(start=2.9, end=4.0, text="Наложение."),  # starts before the first ends
        TranscriptCue(start=6.0, end=6.15, text="Bang."),  # 0.15 s cue
        TranscriptCue(start=8.0, end=9.0, text="Финал."),
    ]
    rows = subtitle_rows(clips, tx)
    assert all(b[0] >= a[1] for a, b in zip(rows, rows[1:]))
    bang = next(r for r in rows if r[2] == "Bang.")
    assert bang[1] - bang[0] >= 0.8 - 1e-9


# ---------- sound & picture ----------

def test_loudness_normalisation_is_on_by_default():
    req = RenderRequest(url="local://x", video_id="x", video_title="t", short_title="t", clips=[{"start": 0, "end": 3}])
    assert req.loudnorm is True


def test_render_without_loudnorm_never_clips_and_is_colour_tagged(tmp_path, monkeypatch):
    import time

    from fastapi.testclient import TestClient

    from backend import paths as paths_mod
    from backend.main import app
    from tests.test_clippulse import _patch_app

    monkeypatch.setattr(paths_mod, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(paths_mod, "UPLOADS_DIR", tmp_path / "up")
    for d in (paths_mod.OUTPUT_DIR, paths_mod.UPLOADS_DIR):
        d.mkdir(parents=True)
    _patch_app(monkeypatch, "is_whisper_available", lambda: False)
    ff = get_ffmpeg_exe()
    src = paths_mod.UPLOADS_DIR / "loc_loud1.mp4"
    subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=640x360:rate=30:duration=4", "-f", "lavfi", "-i",
                    "sine=frequency=220:sample_rate=48000:duration=4", "-af", "volume=24dB",  # hard-clipped input
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                    str(src)], check=True, timeout=60)
    client = TestClient(app)
    body = {"url": "local://loc_loud1", "video_id": "loc_loud1", "video_title": "t", "short_title": "t", "source_type": "local",
            "video_duration": 4.0, "clips": [{"start": 0.0, "end": 3.5}], "aspect_ratio": "9:16",
            "crop_mode": "blur", "burn_subtitles": False, "loudnorm": False}
    jid = client.post("/api/render", json=body).json()["job_id"]
    for _ in range(120):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.25)
    assert j["status"] == "done", j.get("error")
    out = paths_mod.OUTPUT_DIR / f"{jid}.mp4"
    st = subprocess.run([ff, "-hide_banner", "-nostdin", "-i", str(out), "-af",
                         "astats=measure_overall=Peak_level:measure_perchannel=none", "-f", "null", "-"],
                        capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
    peak = float(re.findall(r"Peak level dB: (-?[\d.]+)", st)[-1])
    assert peak <= -0.5, peak  # was 0.0 dBFS (clipping) before
    info = subprocess.run([ff, "-hide_banner", "-i", str(out)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stderr
    assert re.search(r"yuv420p\(tv, bt709(?:, progressive)?\)", info), info  # fully tagged BT.709


# ---------- ad placement ----------

def test_ad_break_moves_onto_a_nearby_scene_cut():
    rows = [(0.5, 4.0, "Начало."), (4.4, 7.95, "Что было дальше?"), (8.6, 14.0, "А вот что.")]
    t, why = pick_ad_moment(20.0, rows, cuts=[8.3, 13.0])
    assert t == 8.3 and "смене кадра" in why and "вопрос" in why
    t2, why2 = pick_ad_moment(20.0, rows, cuts=[12.0])  # a cut inside speech is ignored
    assert 7.95 < t2 < 8.6 and "смене кадра" not in why2


def test_without_speech_a_scene_cut_beats_the_middle():
    t, why = pick_ad_moment(20.0, [], cuts=[7.0])
    assert t == 7.0 and why == "на смене кадра"


def test_scene_cuts_are_found_in_the_short(tmp_path):
    ff = get_ffmpeg_exe()
    out = tmp_path / "cut.mp4"
    subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=30:duration=3",
                    "-f", "lavfi", "-i", "color=c=red:size=360x640:rate=30:duration=3",
                    "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(out)],
                   check=True, timeout=60)
    cuts = scene_cuts(ff, out, 1.0, 5.5)
    assert len(cuts) == 1 and abs(cuts[0] - 3.0) < 0.05, cuts


def test_split_screen_ad_covers_the_animation_panel_not_the_video():
    panel = (0, 960, 1080, 960)
    for ad_w, ad_h in [(1920, 1080), (1080, 1080), (1080, 1920)]:
        x, y, w, h = ad_box(1080, 1920, ad_w, ad_h, region=panel)
        assert y >= 960 and y + h <= 1920 and x >= 0 and x + w <= 1080, (ad_w, ad_h)
        assert (w * h) / (1080 * 1920) <= 0.31
    x, y, w, h = ad_box(1080, 1920, 1920, 1080, region=panel)
    assert (w * h) / (1080 * 1920) > 0.28  # a wide ad still gets its full 30%
    assert y > 1010  # and stays clear of the captions on the seam


# ---------- errors ----------

def test_download_errors_are_explained_in_plain_russian():
    bot = "ERROR: [youtube] abc: Sign in to confirm you’re not a bot. Use --cookies-from-browser or --cookies"
    assert explain_error(Exception(bot)).startswith("YouTube просит подтвердить, что вы не бот")
    assert "приватное" in explain_error("ERROR: [youtube] abc: Private video. Sign in if you've been granted access")
    assert "ограничил запросы" in explain_error(RuntimeError("HTTP Error 429: Too Many Requests"))
    assert "Нет связи" in explain_error(OSError("[Errno 11001] getaddrinfo failed"))
    assert "закончилось место" in explain_error(OSError(28, "No space left on device"))
    assert explain_error(ValueError("что-то своё")) == "что-то своё"  # unknown errors pass through
    long = explain_error(Exception("Video unavailable. " + "x" * 500))
    assert "Видео недоступно" in long and len(long) < 400


def test_render_slots_follow_the_machine_and_can_be_forced(monkeypatch):
    from backend.state import _render_slots

    monkeypatch.setenv("CLIPPULSE_RENDER_SLOTS", "1")
    assert _render_slots() == 1
    monkeypatch.delenv("CLIPPULSE_RENDER_SLOTS")
    monkeypatch.setattr("os.cpu_count", lambda: 32)
    assert _render_slots() == 3
    monkeypatch.setattr("os.cpu_count", lambda: 4)
    assert _render_slots() == 2


def test_a_phrase_cut_by_a_segment_boundary_is_joined_back():
    clips = [RenderClipInput(start=0.0, end=10.0, title="x")]
    tx = [
        TranscriptCue(start=1.0, end=3.4, text="Начали искать трек Big"),
        TranscriptCue(start=3.42, end=3.6, text="Bang."),
        TranscriptCue(start=3.62, end=5.0, text="бейби-тейпа в GTA 6."),
    ]
    rows = subtitle_rows(clips, tx)
    assert [r[2] for r in rows] == ["Начали искать трек Big Bang.", "бейби-тейпа в GTA 6."]
    assert all(b[0] >= a[1] for a, b in zip(rows, rows[1:]))


def test_burned_captions_follow_the_sentence_not_the_segment(tmp_path):
    from backend.renderer import generate_ass_overlay

    clips = [RenderClipInput(start=0.0, end=10.0, title="x")]
    tx = [
        TranscriptCue(start=1.0, end=3.4, text="искать трек Big"),
        TranscriptCue(start=3.42, end=3.6, text="Bang."),
        TranscriptCue(start=3.62, end=5.0, text="в GTA"),
    ]
    ass = generate_ass_overlay(clips, tx, "9:16", tmp_path / "c.ass", subtitle_style="classic", final_duration=10.0)
    lines = [ln.split(",,", 1)[1] for ln in ass.read_text(encoding="utf-8").splitlines() if ln.startswith("Dialogue")]
    plain = [re.sub(r"\{[^}]*\}", "", ln) for ln in lines]
    assert any("BIG BANG." in ln for ln in plain), plain  # one caption, not a 0.2 s "BANG." flash
