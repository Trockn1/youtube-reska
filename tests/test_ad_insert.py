"""Ad break: where it goes, how big it is, the frozen Short behind it, the upload API and a full render."""
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import paths as paths_mod
from backend.ad_insert import (
    AD_AREA,
    HOOK_SECONDS,
    ad_box,
    insert_ad_break,
    pick_ad_moment,
    probe_media,
    shift_rows,
)
from backend.main import app
from backend.youtube_service import get_ffmpeg_exe

X264 = [("libx264", ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p"])]


def _make_video(path: Path, duration: float, size: str, src: str = "testsrc2", tone: int = 440,
                audio: bool = True) -> Path:
    ffmpeg = get_ffmpeg_exe()
    vsrc = f"{src}=size={size}:rate=30:duration={duration}" if src != "color" else \
        f"color=c=red:size={size}:rate=30:duration={duration}"
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", vsrc]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency={tone}:sample_rate=48000:duration={duration}",
                "-c:a", "aac", "-b:a", "96k"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-shortest", str(path)]
    subprocess.run(cmd, check=True, timeout=60)
    return path


def _frame(path: Path, t: float, w: int, h: int) -> np.ndarray:
    raw = subprocess.run(
        [get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(path),
         "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        stdout=subprocess.PIPE, check=True, timeout=30,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8)[: w * h * 3].reshape(h, w, 3).astype(np.int16)


# ---------- when ----------

def test_ad_goes_right_after_a_question_in_the_middle_not_in_the_hook_or_the_payoff():
    rows = [
        (0.2, 2.4, "Смотри, что сейчас будет."),  # inside the hook
        (2.6, 6.8, "Он решил прыгнуть с крыши."),
        (7.0, 11.9, "И знаешь, что случилось потом?"),
        (12.4, 17.0, "Он приземлился прямо в бассейн."),
        (17.2, 25.5, "Вот это и есть настоящая удача!"),  # payoff
    ]
    t, why = pick_ad_moment(28.0, rows)
    assert 11.9 < t < 12.4  # in the pause after the question, before the answer starts
    assert "вопрос" in why
    assert t >= max(HOOK_SECONDS, 0.18 * 28.0) and t <= 0.75 * 28.0


def test_ad_never_cuts_a_sentence_in_half():
    rows = [(0.0, 9.0, "очень длинная фраза без конца и края"), (9.05, 20.0, "и ещё одна такая же длинная фраза")]
    t, _ = pick_ad_moment(20.0, rows)
    assert not any(s + 0.05 < t < e - 0.05 for s, e, _ in rows) or (9.0 <= t <= 9.05)


def test_without_speech_the_ad_goes_to_the_quietest_moment():
    step = 0.1
    loud = np.ones(200, dtype=np.float32)  # 20 s of loud audio...
    loud[95:105] = 0.0  # ...with a hush around 10 s
    t, why = pick_ad_moment(20.0, [], loud, step)
    assert 9.4 <= t <= 10.6
    assert why == "в тихий момент"
    t2, why2 = pick_ad_moment(20.0, [])
    assert why2 == "в середине ролика" and 3.0 <= t2 <= 15.0
    t3, _ = pick_ad_moment(4.0, [])
    assert t3 == 2.0  # a tiny Short only has its middle


def test_subtitles_after_the_break_move_later_by_the_ad_length():
    rows = [(0.0, 2.0, "до"), (2.5, 4.5, "на стыке"), (5.0, 6.0, "после")]
    assert shift_rows(rows, 3.0, 5.0) == [(0.0, 2.0, "до"), (2.5, 3.0, "на стыке"), (10.0, 11.0, "после")]


# ---------- how big, where ----------

@pytest.mark.parametrize("ad_w,ad_h", [(1080, 1920), (1080, 1080), (1280, 1024)])
def test_ad_covers_about_30_percent_of_a_vertical_short_at_the_top(ad_w, ad_h):
    x, y, w, h = ad_box(1080, 1920, ad_w, ad_h)
    share = (w * h) / (1080 * 1920)
    assert abs(share - AD_AREA) < 0.02, share
    assert abs(w / h - ad_w / ad_h) < 0.02  # ad keeps its own proportions
    assert 0 <= x and x + w <= 1080 and abs((x + w / 2) - 540) <= 2  # centred
    assert y < 1920 * 0.15  # top: away from bottom subtitles and the Shorts UI
    assert w % 2 == 0 and h % 2 == 0


def test_wide_ad_on_a_vertical_short_becomes_a_full_width_banner_and_moves_down_for_top_subtitles():
    x, y, w, h = ad_box(1080, 1920, 1920, 1080)
    assert w >= 1050 and (w * h) / (1080 * 1920) > 0.25
    _, y_top_subs, _, h2 = ad_box(1080, 1920, 1920, 1080, subtitle_position="top")
    assert y_top_subs + h2 / 2 > 1920 / 2 and y_top_subs + h2 <= 1920  # lower half, clear of top captions


def test_ad_on_a_horizontal_video_sits_in_the_top_right_corner():
    x, y, w, h = ad_box(1920, 1080, 1920, 1080)
    assert abs((w * h) / (1920 * 1080) - AD_AREA) < 0.02
    assert 1920 - 100 <= x + w <= 1920 and y < 100  # hugs the top-right corner


# ---------- the insert ----------

def test_short_freezes_while_the_ad_plays_on_30_percent_and_then_continues(tmp_path):
    ffmpeg = get_ffmpeg_exe()
    short = _make_video(tmp_path / "short.mp4", 10.0, "360x640")
    ad = _make_video(tmp_path / "ad.mp4", 3.0, "320x180", src="color", tone=880)
    rows = [(0.5, 3.5, "Начало истории."), (3.7, 4.6, "Что было дальше?"), (5.2, 9.5, "А дальше вот что.")]

    br = insert_ad_break(ffmpeg, short, ad, rows, X264, cancel_key=None)
    assert 4.6 < br.at < 5.2 and br.duration == 3.0 and "вопрос" in br.reason

    out = probe_media(ffmpeg, short)
    assert abs(out.duration - 13.0) < 0.2  # nothing of the Short is cut: it is longer by the ad
    assert (out.width, out.height) == (360, 640) and out.has_audio
    assert (br.w * br.h) / (360 * 640) > 0.25

    a = _frame(short, br.at + 0.5, 360, 640)
    b = _frame(short, br.at + 2.5, 360, 640)
    outside = np.ones((640, 360), dtype=bool)
    outside[br.y: br.y + br.h, br.x: br.x + br.w] = False
    outside[:60, :] = False  # "Реклама" label may sit near the box corner
    assert np.abs(a - b)[outside].mean() < 2.0  # the Short behind the ad is a still frame
    inner = a[br.y + 10: br.y + br.h - 10, br.x + 10: br.x + br.w - 10]
    assert inner[..., 0].mean() > 150 and inner[..., 1].mean() < 90  # the red ad is on top

    after = _frame(short, br.at + br.duration + 1.0, 360, 640)
    assert np.abs(after - b)[outside].mean() > 5.0  # and then the Short plays on
    assert not list(tmp_path.glob("*.ad.*"))  # temp files cleaned


def test_broken_ad_file_gives_a_readable_error_and_keeps_the_short(tmp_path):
    ffmpeg = get_ffmpeg_exe()
    short = _make_video(tmp_path / "short.mp4", 6.0, "360x640")
    before = short.read_bytes()
    bad = tmp_path / "ad.mp4"
    bad.write_bytes(b"not a video at all" * 50)
    with pytest.raises(RuntimeError, match="нет видео"):
        insert_ad_break(ffmpeg, short, bad, [], X264)
    assert short.read_bytes() == before


# ---------- API + full render ----------

@pytest.fixture
def ads_env(tmp_path, monkeypatch):
    monkeypatch.setattr(paths_mod, "ADS_DIR", tmp_path / "ads")
    monkeypatch.setattr(paths_mod, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(paths_mod, "UPLOADS_DIR", tmp_path / "uploads")
    for d in (paths_mod.ADS_DIR, paths_mod.OUTPUT_DIR, paths_mod.UPLOADS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    return tmp_path


def test_ad_upload_list_and_delete(ads_env):
    client = TestClient(app)
    clip = _make_video(ads_env / "promo.mp4", 2.0, "320x180")
    with clip.open("rb") as f:
        r = client.post("/api/assets/ad", files={"file": ("Промо магазина.mp4", f, "video/mp4")})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["filename"] == "Промо магазина.mp4" and abs(data["duration"] - 2.0) < 0.2
    assert data["ads"] == ["Промо магазина.mp4"]
    assert client.get("/api/assets").json()["ads"] == ["Промо магазина.mp4"]
    assert client.get("/api/health").json()["ad_files"] == ["Промо магазина.mp4"]
    assert client.get("/api/assets/ads/Промо магазина.mp4").status_code == 200

    r_bad = client.post("/api/assets/ad", files={"file": ("fake.mp4", b"hello" * 100, "video/mp4")})
    assert r_bad.status_code == 400 and "нет видео" in r_bad.json()["detail"]
    r_ext = client.post("/api/assets/ad", files={"file": ("ad.png", b"x" * 100, "image/png")})
    assert r_ext.status_code == 400
    assert sorted(p.name for p in paths_mod.ADS_DIR.iterdir()) == ["Промо магазина.mp4"]  # no leftovers

    r_del = client.delete("/api/assets/ad/Промо магазина.mp4")
    assert r_del.status_code == 200 and r_del.json()["ads"] == []


def _wait_job(client, job_id, timeout=90.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.25)
    raise AssertionError("render did not finish")


def test_render_with_ad_file_inserts_the_break_and_shifts_the_srt(ads_env, monkeypatch):
    from tests.test_clippulse import _patch_app

    _patch_app(monkeypatch, "is_whisper_available", lambda: False)
    client = TestClient(app)
    _make_video(paths_mod.UPLOADS_DIR / "loc_ad1.mp4", 12.0, "640x360")
    _make_video(paths_mod.ADS_DIR / "promo.mp4", 2.0, "320x320", src="color", tone=880)
    body = {
        "url": "local://loc_ad1",
        "video_id": "loc_ad1",
        "video_title": "Тест рекламы",
        "short_title": "Тест",
        "source_type": "local",
        "video_duration": 12.0,
        "clips": [{"start": 0.0, "end": 10.0, "title": "Сцена"}],
        "aspect_ratio": "9:16",
        "crop_mode": "blur",
        "burn_subtitles": False,
        "ad_file": "promo.mp4",
        "uniqualization": {"enabled": False, "preset": "off"},  # exact timings
        "transcript": [
            {"start": 0.3, "end": 3.0, "text": "Сейчас покажу трюк."},
            {"start": 3.2, "end": 4.4, "text": "Получится или нет?"},
            {"start": 5.0, "end": 9.0, "text": "Конечно получилось."},
        ],
    }
    j = _wait_job(client, client.post("/api/render", json=body).json()["job_id"])
    assert j["status"] == "done", j.get("error")
    assert j["ad_duration"] == 2.0 and 4.4 < j["ad_at"] < 5.0, j
    assert "вопрос" in j["ad_note"] and "реклам" in j["stage"].lower()
    assert abs(j["duration"] - 12.0) < 0.4

    out = paths_mod.OUTPUT_DIR / f"{j['job_id']}.mp4"
    assert abs(probe_media(get_ffmpeg_exe(), out).duration - 12.0) < 0.4
    srt = (paths_mod.OUTPUT_DIR / f"{j['job_id']}.srt").read_text(encoding="utf-8")
    assert "00:00:07,000 --> 00:00:11,000" in srt  # "Конечно получилось." moved by the 2 s ad

    hist = client.get("/api/history").json()
    assert hist and hist[0]["ad_at"] == j["ad_at"]

    # The ad was deleted afterwards: the Short still renders, the card says why there is no ad
    (paths_mod.ADS_DIR / "promo.mp4").unlink()
    j2 = _wait_job(client, client.post("/api/render", json=body).json()["job_id"])
    assert j2["status"] == "done" and j2["ad_at"] is None
    assert "не найден" in j2["ad_note"] and abs(j2["duration"] - 10.0) < 0.4


def test_ad_insert_also_works_with_the_bundled_ffmpeg_9_without_filter_complex_script(tmp_path):
    import imageio_ffmpeg

    from backend.youtube_service import _avutil_major, filter_script_args

    bundled = imageio_ffmpeg.get_ffmpeg_exe()
    assert filter_script_args(bundled, tmp_path / "g.txt")[0] == "-/filter_complex"
    if _avutil_major(bundled) >= 61:  # FFmpeg 9 removed -filter_complex_script
        assert filter_script_args(bundled, tmp_path / "g.txt") == ["-/filter_complex", str(tmp_path / "g.txt")]
    short = _make_video(tmp_path / "short.mp4", 8.0, "360x640")
    ad = _make_video(tmp_path / "ad.mp4", 1.5, "320x180", src="color")
    br = insert_ad_break(bundled, short, ad, [], X264)
    assert abs(probe_media(bundled, short).duration - (8.0 + br.duration)) < 0.2


def test_frozen_frame_is_the_last_frame_of_the_old_scene_not_the_first_of_the_new(tmp_path):
    ffmpeg = get_ffmpeg_exe()
    short = tmp_path / "cut.mp4"
    # 14.5667 s = frame 437: red scene, then blue scene (the case that rounded to 14.567 and froze on blue)
    subprocess.run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=red:size=360x640:rate=30:duration=14.55",
                    "-f", "lavfi", "-i", "color=c=blue:size=360x640:rate=30:duration=8",
                    "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000:duration=22.55",
                    "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-map", "2:a",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-r", "30",
                    str(short)], check=True, timeout=60)
    ad = _make_video(tmp_path / "ad.mp4", 2.0, "320x180", src="color")
    rows = [(4.0, 14.45, "Красная сцена и вопрос?"), (15.2, 20.0, "Синяя сцена.")]
    br = insert_ad_break(ffmpeg, short, ad, rows, X264)
    assert abs(br.at - 14.5667) < 0.002 and "смене кадра" in br.reason
    corner = _frame(short, br.at + 1.0, 360, 640)[620:636, 4:20]  # bottom-left, outside the ad box
    assert corner[..., 0].mean() > 100 and corner[..., 2].mean() < 80  # frozen on red (old scene, dimmed)
    first = _frame(short, br.at + 0.0, 360, 640)
    inner = first[br.y + 10: br.y + br.h - 10, br.x + 10: br.x + br.w - 10]
    assert inner[..., 0].mean() > 150  # the ad is already on screen on the very first frozen frame
    after = _frame(short, br.at + br.duration + 0.1, 360, 640)[620:636, 4:20]
    assert after[..., 2].mean() > 100  # and the Short resumes with the blue scene
