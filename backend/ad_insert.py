"""
Ad break inside a finished Short.

The user uploads the advertiser's clip once. At render time the program picks the moment itself, the Short
freezes on that frame, the ad plays on top of it (about 30% of the frame, with its own sound and a small
"Реклама" label), then the Short continues exactly where it stopped. Nothing of the Short is cut.

Where: the end of a sentence in the middle of the Short, never inside the hook (first seconds) or the payoff
(last quarter). Best right after a question, because the viewer stays to hear the answer, then at an ordinary
sentence end, then at a quiet spot when there is no speech to go by.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .cancel_registry import CANCEL_REGISTRY, JobCancelledError
from .renderer import SETPARAMS_BT709
from .youtube_service import filter_script_args

AD_AREA = 0.30  # share of the frame the ad covers
AD_MAX_SECONDS = 30.0
AD_MIN_SECONDS = 1.0
HOOK_SECONDS = 3.0  # never interrupt the hook
FPS = 30

DURATION_RX = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
VIDEO_RX = re.compile(r"Stream #\S+.*?Video:.*?(?<![\w.])(\d{2,5})x(\d{2,5})(?![\w.])")
ROTATION_RX = re.compile(r"rotat(?:e|ion of)\D{0,20}?(-?\d+(?:\.\d+)?)")


@dataclass
class MediaInfo:
    duration: float
    width: int
    height: int
    has_video: bool
    has_audio: bool


@dataclass
class AdBreak:
    at: float  # second of the Short where it freezes
    duration: float  # how long the ad plays (the Short gets this much longer)
    x: int
    y: int
    w: int
    h: int
    reason: str


def probe_media(ffmpeg_exe: str, path: Path) -> MediaInfo:
    """Duration, display size (rotation applied) and streams, from `ffmpeg -i` (no ffprobe in the bundle)."""
    proc = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-i", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    err = proc.stderr or ""
    m = DURATION_RX.search(err)
    duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0
    v = VIDEO_RX.search(err)
    w, h = (int(v.group(1)), int(v.group(2))) if v else (0, 0)
    rot = ROTATION_RX.search(err)
    if rot and round(abs(float(rot.group(1)))) % 180 == 90:
        w, h = h, w
    return MediaInfo(duration=duration, width=w, height=h, has_video=v is not None, has_audio="Audio:" in err)


# ---------- when ----------

def pick_ad_moment(
    duration: float,
    rows: list[tuple[float, float, str]],
    loudness: Optional[np.ndarray] = None,
    step: float = 0.1,
    cuts: Optional[list[float]] = None,
) -> tuple[float, str]:
    """
    Second of the Short to freeze on, and why. `rows` are the Short's subtitle lines on its own timeline
    (start, end, text); `loudness` is its audio level per `step` seconds, 0..1, used when there is no speech;
    `cuts` are scene changes. A sentence end next to a cut moves onto the cut: the frozen frame is then the last
    frame of the scene the viewer was watching, and after the ad the next scene starts cleanly.
    """
    duration = max(0.0, float(duration))
    lo = max(HOOK_SECONDS, 0.18 * duration)
    hi = min(duration - 3.0, 0.75 * duration)
    if hi <= lo:  # very short Short: the middle is all there is
        return round(duration * 0.5, 2), "середина ролика"

    rows = sorted((float(s), float(e), (t or "").strip()) for s, e, t in rows if e > s)

    def inside_speech(t: float) -> bool:
        return any(s + 0.05 < t < e - 0.05 for s, e, _ in rows)

    def quiet(t: float) -> float:
        if loudness is None or not len(loudness):
            return 0.5
        a, b = int(max(0, (t - 0.25) / step)), int(min(len(loudness), (t + 0.25) / step + 1))
        return 1.0 - float(np.mean(loudness[a:b])) if b > a else 0.5

    def position(t: float) -> float:
        return max(0.0, 1.0 - abs(t / duration - 0.45) / 0.35)

    cut_list = sorted(c for c in (cuts or []) if lo <= c <= hi)

    def near_cut(t: float, before: float = 0.7, after: float = 0.5) -> Optional[float]:
        near = [c for c in cut_list if t - before <= c <= t + after and not inside_speech(c)]
        return min(near, key=lambda c: abs(c - t)) if near else None

    best: Optional[tuple[float, float, str]] = None
    for i, (s, e, text) in enumerate(rows):
        nxt = rows[i + 1][0] if i + 1 < len(rows) else duration
        gap = max(0.0, nxt - e)
        t = e + min(0.15, gap / 2)
        if not (lo <= t <= hi) or inside_speech(t):
            continue
        tail = text.rstrip(" \"'»)")
        if tail.endswith("?"):
            punct, why = 0.45, "после вопроса — зритель останется, чтобы узнать ответ"
        elif tail.endswith(("!", "…", "...")):
            punct, why = 0.25, "после яркой фразы, на паузе"
        elif tail.endswith("."):
            punct, why = 0.2, "в конце фразы, на паузе"
        elif gap >= 0.35:
            punct, why = 0.05, "на паузе между фразами"
        else:
            continue  # mid-sentence: the line just wraps
        score = position(t) + punct + 0.3 * min(gap, 1.0) + 0.25 * quiet(t)
        cut = near_cut(t)
        if cut is not None and cut >= s:
            t, score, why = cut, score + 0.25, why + ", на смене кадра"
        if best is None or score > best[0]:
            best = (score, t, why)
    if best:
        return round(best[1], 3), best[2]

    free_cuts = [(position(c) + 0.25 * quiet(c), c) for c in cut_list if not inside_speech(c)]
    if free_cuts:
        return round(max(free_cuts)[1], 3), "на смене кадра"

    if loudness is not None and len(loudness):
        cands = [(position(k * step) + 0.6 * quiet(k * step), k * step) for k in range(len(loudness))
                 if lo <= k * step <= hi and not inside_speech(k * step)]
        if cands:
            return round(max(cands)[1], 2), "в тихий момент"
    t = min(hi, max(lo, 0.45 * duration))
    return round(t, 2), "в середине ролика"


SHOWINFO_PTS_RX = re.compile(r"pts_time:\s*(-?\d+(?:\.\d+)?)")


def scene_cuts(ffmpeg_exe: str, path: Path, start: float, end: float, top_frac: float = 0.45,
               threshold: float = 0.3) -> list[float]:
    """Hard scene changes between `start` and `end` (seconds), seen in the top part of the frame."""
    if end - start < 0.2:
        return []
    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-nostdin", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
             "-i", str(path), "-an", "-vf",
             f"crop=iw:ih*{top_frac}:0:0,scale=160:-2,select='gt(scene,{threshold})',showinfo",
             "-f", "null", "-"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
            timeout=120,
        )
    except Exception:
        return []
    return sorted(round(start + float(m), 3) for m in SHOWINFO_PTS_RX.findall(proc.stderr or ""))


def audio_loudness(ffmpeg_exe: str, path: Path, step: float = 0.1) -> Optional[np.ndarray]:
    """Audio level of a file per `step` seconds, 0 (silence) .. 1 (its loudest)."""
    sr = 8000
    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-nostdin", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
             "-f", "s16le", "pipe:1"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
    except Exception:
        return None
    x = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    hop = int(sr * step)
    if len(x) < hop:
        return None
    n = len(x) // hop
    rms = np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-10)
    db = 20 * np.log10(rms)
    lo, hi = np.percentile(db, 5), np.percentile(db, 98)
    return np.clip((db - lo) / max(1e-6, hi - lo), 0.0, 1.0).astype(np.float32)


# ---------- where on screen ----------

def _even(v: float) -> int:
    return max(2, int(round(v / 2)) * 2)


def ad_box(
    frame_w: int,
    frame_h: int,
    ad_w: int,
    ad_h: int,
    area: float = AD_AREA,
    subtitle_position: str = "bottom",
    region: Optional[tuple[int, int, int, int]] = None,
) -> tuple[int, int, int, int]:
    """
    Rectangle (x, y, w, h) for the ad, white frame included: the ad's own proportions, `area` of the frame.
    Vertical Short: centred at the top, or at the bottom when the subtitles sit at the top.
    Horizontal video: top-right corner, like picture-in-picture.
    `region` (x, y, w, h): keep the ad inside it, centred - the animation panel of a split-screen Short, so the
    paused video above stays in view. The ad is never larger than `area` of the frame, smaller if it must fit.
    """
    aspect = (ad_w / ad_h) if ad_w > 0 and ad_h > 0 else 16 / 9
    w = math.sqrt(area * frame_w * frame_h * aspect)
    h = w / aspect
    if region is not None:
        rx, ry, rw, rh = region
        k = min(1.0, 0.98 * rw / w, 0.92 * rh / h)
        w, h = _even(w * k), _even(h * k)
        return int(rx + (rw - w) // 2), int(ry + (rh - h) // 2), int(w), int(h)
    # A 16:9 ad on a 9:16 Short becomes a full-width banner; a vertical ad stays clear of the bottom fifth
    k = min(1.0, 0.98 * frame_w / w, 0.6 * frame_h / h)
    w, h = _even(w * k), _even(h * k)
    margin = _even(frame_w * 0.03)
    if frame_h > frame_w:
        x = (frame_w - w) // 2
        y = frame_h - h - _even(frame_h * 0.2) if subtitle_position == "top" else _even(frame_h * 0.07)
    else:
        x, y = frame_w - w - margin, margin
    return int(x), int(y), int(w), int(h)


# ---------- the insert itself ----------

def _label_ass(path: Path, frame_w: int, frame_h: int, x: int, y: int, start: float, end: float) -> None:
    """Small "Реклама" tag on the corner of the ad (ads must be marked as such)."""
    size = max(22, int(frame_w * 0.03))

    def ts(t: float) -> str:
        cs = int(round(t * 100))
        return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"

    path.write_text(
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {frame_w}\nPlayResY: {frame_h}\nWrapStyle: 2\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding\n"
        f"Style: Ad,Arial,{size},&H00FFFFFF,&H00FFFFFF,&H90000000,&H90000000,1,0,0,0,100,100,1,0,3,6,0,7,0,0,0,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        f"Dialogue: 0,{ts(start)},{ts(end)},Ad,,0,0,0,,{{\\pos({x + 14},{y + 12})}}Реклама\n",
        encoding="utf-8",
    )


def _filter_path(path: Path) -> str:
    return path.resolve().as_posix().replace(":", r"\:").replace("'", r"\'")


def build_ad_filter(
    at: float,
    dur: float,
    total: float,
    box: tuple[int, int, int, int],
    main_audio: bool,
    ad_audio: bool,
    label_ass: Optional[Path] = None,
) -> tuple[str, bool]:
    """filter_complex for: Short until `at` -> frozen frame + ad for `dur` -> rest of the Short. (graph, has audio)"""
    x, y, w, h = box
    b = max(4, _even(w * 0.006))
    iw, ih = w - 2 * b, h - 2 * b
    # Cut the picture by frame number: a rounded time (14.567 for frame 437 at 14.5667) would let the first
    # frame of the next scene through, and that frame would be the one frozen behind the ad
    n = int(round(at * FPS))
    at_x = n / FPS
    t0 = (n - 0.5) / FPS  # between the last shown frame and the first frozen one
    end = at_x + dur
    parts = [
        "[0:v]split=2[va][vb]",
        f"[va]trim=end_frame={n},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={dur:.3f},"
        f"eq=brightness=-0.06:saturation=0.8:enable='gte(t,{t0:.5f})'[frz]",
        f"[1:v]trim=end={dur:.3f},setpts=PTS-STARTPTS,fps={FPS},"
        f"scale={iw}:{ih}:force_original_aspect_ratio=decrease,pad={iw}:{ih}:(ow-iw)/2:(oh-ih)/2:color=black,"
        f"pad={w}:{h}:{b}:{b}:color=white,setsar=1,format=yuv420p,setpts=PTS+{at_x:.6f}/TB[ad]",
        f"[frz][ad]overlay=x={x}:y={y}:eof_action=pass:enable='between(t,{t0:.5f},{end:.5f})'[mid]",
    ]
    mid = "mid"
    if label_ass is not None:
        parts.append(f"[mid]ass='{_filter_path(label_ass)}'[midl]")
        mid = "midl"
    parts.append(f"[vb]trim=start_frame={n},setpts=PTS-STARTPTS[post]")
    parts.append(f"[{mid}][post]concat=n=2:v=1:a=0,format=yuv420p,{SETPARAMS_BT709}[vout]")

    if not (main_audio or ad_audio):
        return ";".join(parts), False
    fmt = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
    if main_audio:
        parts += [
            "[0:a]asplit=2[aa][ab]",
            f"[aa]atrim=end={at:.3f},asetpts=PTS-STARTPTS,{fmt},afade=t=out:st={max(0.0, at - 0.04):.3f}:d=0.04[apre]",
            f"[ab]atrim=start={at:.3f},asetpts=PTS-STARTPTS,{fmt},afade=t=in:d=0.06[apost]",
        ]
    else:
        parts += [
            f"aevalsrc=0|0:c=stereo:s=48000:d={at:.3f},{fmt}[apre]",
            f"aevalsrc=0|0:c=stereo:s=48000:d={max(0.05, total - at):.3f},{fmt}[apost]",
        ]
    if ad_audio:
        parts.append(
            f"[1:a]atrim=end={dur:.3f},asetpts=PTS-STARTPTS,{fmt},loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000,"
            f"{fmt},apad=whole_dur={dur:.3f},atrim=end={dur:.3f},afade=t=in:d=0.05,"
            f"afade=t=out:st={max(0.0, dur - 0.08):.3f}:d=0.08[aad]"
        )
    else:
        parts.append(f"aevalsrc=0|0:c=stereo:s=48000:d={dur:.3f},{fmt}[aad]")
    parts.append("[apre][aad][apost]concat=n=3:v=0:a=1[aout]")
    return ";".join(parts), True


def insert_ad_break(
    ffmpeg_exe: str,
    video_path: Path,
    ad_path: Path,
    rows: list[tuple[float, float, str]],
    encoders: list[tuple[str, list[str]]],
    subtitle_position: str = "bottom",
    area: float = AD_AREA,
    label: bool = True,
    cancel_key: Optional[str] = None,
    region: Optional[tuple[int, int, int, int]] = None,
) -> AdBreak:
    """Insert the ad into `video_path` in place. Raises with a readable message when it cannot."""
    main = probe_media(ffmpeg_exe, video_path)
    ad = probe_media(ffmpeg_exe, ad_path)
    if not main.has_video or main.duration <= 0 or main.width <= 0:
        raise RuntimeError("не удалось прочитать готовый ролик")
    if not ad.has_video or ad.width <= 0:
        raise RuntimeError("в рекламном файле нет видео")
    if ad.duration < AD_MIN_SECONDS:
        raise RuntimeError("рекламный ролик короче секунды")
    dur = round(min(ad.duration, AD_MAX_SECONDS), 2)

    cuts = scene_cuts(ffmpeg_exe, video_path, max(0.0, HOOK_SECONDS - 1.0), main.duration * 0.8)
    loud = audio_loudness(ffmpeg_exe, video_path) if main.has_audio else None
    at, why = pick_ad_moment(main.duration, rows, loud, cuts=cuts)
    at = round(round(at * FPS) / FPS, 3)  # on a frame boundary
    box = ad_box(main.width, main.height, ad.width, ad.height, area, subtitle_position, region)

    tmp_out = video_path.with_name(video_path.stem + ".ad.mp4")
    script = video_path.with_name(video_path.stem + ".ad.ffscript")
    label_path = video_path.with_name(video_path.stem + ".ad.ass") if label else None
    try:
        if label_path is not None:
            _label_ass(label_path, main.width, main.height, box[0], box[1], at, at + dur)
        graph, with_audio = build_ad_filter(at, dur, main.duration, box, main.has_audio, ad.has_audio, label_path)
        script.write_text(graph, encoding="utf-8")
        last_err = ""
        for _name, enc_args in encoders:
            if cancel_key and CANCEL_REGISTRY.is_cancelled(cancel_key):
                raise JobCancelledError("Рендер отменён пользователем.")
            cmd = [ffmpeg_exe, "-hide_banner", "-nostdin", "-y", "-i", str(video_path), "-i", str(ad_path),
                   *filter_script_args(ffmpeg_exe, script), "-map", "[vout]"]
            if with_audio:
                cmd += ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
            else:
                cmd.append("-an")
            cmd += [*enc_args, "-r", str(FPS), "-map_metadata", "-1", "-movflags", "+faststart", str(tmp_out)]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                    encoding="utf-8", errors="replace")
            CANCEL_REGISTRY.register_process(cancel_key, proc)
            try:
                _, err = proc.communicate(timeout=max(120.0, (main.duration + dur) * 6 + 60))
            except subprocess.TimeoutExpired:
                proc.kill()
                _, err = proc.communicate()
                err = (err or "") + "\nFFmpeg: превышено время вставки рекламы"
            finally:
                CANCEL_REGISTRY.unregister_process(cancel_key, proc)
            if cancel_key and CANCEL_REGISTRY.is_cancelled(cancel_key):
                raise JobCancelledError("Рендер отменён пользователем.")
            if proc.returncode == 0 and tmp_out.exists() and tmp_out.stat().st_size > 1000:
                os.replace(tmp_out, video_path)
                return AdBreak(at=at, duration=dur, x=box[0], y=box[1], w=box[2], h=box[3], reason=why)
            last_err = "\n".join((err or "").strip().splitlines()[-6:])
        raise RuntimeError(f"FFmpeg не смог вставить рекламу:\n{last_err}")
    finally:
        for f in (tmp_out, script, label_path):
            if f is not None and f.exists():
                try:
                    f.unlink()
                except OSError:
                    pass


def shift_rows(rows: list[tuple[float, float, str]], at: float, dur: float) -> list[tuple[float, float, str]]:
    """Subtitle lines after the ad break move later by the ad's length."""
    out = []
    for s, e, t in rows:
        if s >= at - 0.01:
            out.append((s + dur, e + dur, t))
        elif e > at:
            out.append((s, at, t))
        else:
            out.append((s, e, t))
    return out
