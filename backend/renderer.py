from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Callable, Optional

import imageio_ffmpeg

from .models import RenderClipInput, TranscriptCue, UniqualizationOptions


def _probe_has_audio(ffmpeg_exe: str, source_path: Path) -> bool:
    proc = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-i", str(source_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return "Audio:" in (proc.stderr or "")


def _format_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    total_cs = int(round(seconds * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def _split_into_caption_chunks(text: str, start: float, end: float, max_words: int = 4) -> list[tuple[float, float, str]]:
    words = text.strip().split()
    if not words:
        return []
    if len(words) <= max_words or (end - start) < 1.0:
        return [(start, end, " ".join(words))]

    chunks: list[list[str]] = []
    for i in range(0, len(words), max_words):
        chunks.append(words[i : i + max_words])
    if len(chunks) >= 2 and len(chunks[-1]) == 1 and len(chunks[-2]) <= max_words:
        chunks[-2].extend(chunks[-1])
        chunks.pop()

    total_chars = sum(len(" ".join(ch)) for ch in chunks) or 1
    dur = max(0.3, end - start)
    result: list[tuple[float, float, str]] = []
    cursor = start
    for idx, ch in enumerate(chunks):
        ch_str = " ".join(ch)
        if idx == len(chunks) - 1:
            ch_end = end
        else:
            frac = len(ch_str) / total_chars
            ch_end = min(end, cursor + max(0.32, dur * frac))
        if ch_end > cursor + 0.08:
            result.append((cursor, ch_end, ch_str))
        cursor = ch_end
    return result


def _build_karaoke_dialogues(start: float, end: float, text: str, uppercase: bool) -> list[tuple[float, float, str]]:
    """Highlight each spoken word sequentially in bright yellow with slight pop scale."""
    words = text.strip().split()
    if not words:
        return []
    display_words = [w.upper() if uppercase else w for w in words]
    if len(display_words) == 1 or (end - start) < 0.35:
        w_esc = _escape_ass_text(display_words[0])
        return [(start, end, f"{{\\c&H0000E5FF&\\fscx106\\fscy106}}{w_esc}")]

    total_chars = sum(max(2, len(w)) for w in display_words)
    dur = max(0.25, end - start)
    cursor = start
    rows: list[tuple[float, float, str]] = []

    for active_idx, word in enumerate(display_words):
        if active_idx == len(display_words) - 1:
            w_end = end
        else:
            frac = max(2, len(word)) / total_chars
            w_end = min(end, cursor + max(0.12, dur * frac))
        if w_end <= cursor + 0.04:
            continue

        styled_parts: list[str] = []
        for idx, w in enumerate(display_words):
            esc = _escape_ass_text(w)
            if idx == active_idx:
                styled_parts.append(
                    f"{{\\c&H0000E5FF&\\fscx108\\fscy108}}{esc}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}"
                )
            else:
                styled_parts.append(esc)
        rows.append((cursor, w_end, " ".join(styled_parts)))
        cursor = w_end

    return rows


def generate_ass_overlay(
    clips: list[RenderClipInput],
    transcript: list[TranscriptCue],
    aspect_ratio: str,
    ass_path: Path,
    burn_subtitles: bool = True,
    subtitle_style: str = "karaoke",
    subtitle_position: str = "bottom",
    speed: float = 1.0,
    top_hook_text: Optional[str] = None,
    final_duration: float = 10.0,
) -> Optional[Path]:
    """Generate ASS overlay containing styled subtitles (classic/karaoke/neon_box) and/or top hook banner."""
    speed = max(0.9, min(1.25, float(speed or 1.0)))

    events: list[tuple[float, float, str]] = []
    if burn_subtitles and transcript and clips:
        offset = 0.0
        max_words = 3 if (aspect_ratio == "9:16" and subtitle_style == "karaoke") else (4 if aspect_ratio == "9:16" else 7)

        for clip in clips:
            c_start = float(clip.start)
            c_end = float(clip.end)
            c_dur = max(0.0, c_end - c_start)
            if c_dur <= 0:
                continue

            for cue in transcript:
                if cue.end <= c_start or cue.start >= c_end:
                    continue
                ov_start = max(cue.start, c_start)
                ov_end = min(cue.end, c_end)
                if ov_end - ov_start < 0.12:
                    continue
                new_start = (offset + (ov_start - c_start)) / speed
                new_end = (offset + (ov_end - c_start)) / speed
                for s, e, chunk in _split_into_caption_chunks(cue.text, new_start, new_end, max_words=max_words):
                    events.append((s, e, chunk))

            offset += c_dur

    has_hook = bool(top_hook_text and top_hook_text.strip())
    if not events and not has_hook:
        return None

    # Deduplicate/clamp subtitle overlaps
    events.sort(key=lambda x: x[0])
    cleaned: list[tuple[float, float, str]] = []
    for s, e, txt in events:
        if cleaned and s < cleaned[-1][1]:
            prev_s, _, prev_txt = cleaned[-1]
            cleaned[-1] = (prev_s, max(prev_s + 0.1, s - 0.02), prev_txt)
        cleaned.append((s, max(e, s + 0.15), txt))

    if aspect_ratio == "9:16":
        play_x, play_y = 1080, 1920
        font_size = 76 if subtitle_style == "karaoke" else 72
        margin_lr = 68
        hook_font_size = 52
        hook_margin_v = 115
        if subtitle_position == "center":
            alignment, margin_v = 5, 0
        elif subtitle_position == "top":
            alignment, margin_v = 8, 280 if has_hook else 170
        else:
            alignment, margin_v = 2, 340
    else:
        play_x, play_y = 1920, 1080
        font_size = 64
        margin_lr = 120
        hook_font_size = 46
        hook_margin_v = 48
        if subtitle_position == "center":
            alignment, margin_v = 5, 0
        elif subtitle_position == "top":
            alignment, margin_v = 8, 150 if has_hook else 75
        else:
            alignment, margin_v = 2, 82

    # Style definitions per preset
    if subtitle_style == "neon_box":
        border_style = 3
        outline = 16
        shadow = 0
        primary_col = "&H00FFFFFF"
        outline_col = "&H45241138"  # Translucent deep purple-black pill box
        back_col = "&H45241138"
    elif subtitle_style == "karaoke":
        border_style = 1
        outline = 7
        shadow = 3
        primary_col = "&H00FFFFFF"
        outline_col = "&H00000000"
        back_col = "&H80000000"
    else:  # classic
        border_style = 1
        outline = 6
        shadow = 3
        primary_col = "&H00FFFFFF"
        outline_col = "&H00000000"
        back_col = "&H80000000"

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {play_x}
PlayResY: {play_y}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,{font_size},{primary_col},&H0000E5FF,{outline_col},{back_col},-1,0,0,0,100,100,0,0,{border_style},{outline},{shadow},{alignment},{margin_lr},{margin_lr},{margin_v},1
Style: HookBanner,Arial,{hook_font_size},&H00FFFFFF,&H0000E5FF,&H3511131E,&H3511131E,-1,0,0,0,100,100,0,0,3,16,0,8,{margin_lr},{margin_lr},{hook_margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    if has_hook and top_hook_text:
        hook_clean = _escape_ass_text(top_hook_text.strip()[:72])
        lines.append(
            f"Dialogue: 1,{_format_ass_time(0.0)},{_format_ass_time(final_duration)},HookBanner,,0,0,0,,{hook_clean}\n"
        )

    uppercase = aspect_ratio == "9:16"
    for s, e, txt in cleaned:
        if subtitle_style == "karaoke":
            for ws, we, ktxt in _build_karaoke_dialogues(s, e, txt, uppercase=uppercase):
                lines.append(f"Dialogue: 0,{_format_ass_time(ws)},{_format_ass_time(we)},Default,,0,0,0,,{ktxt}\n")
        else:
            escaped = _escape_ass_text(txt.upper() if uppercase else txt)
            lines.append(f"Dialogue: 0,{_format_ass_time(s)},{_format_ass_time(e)},Default,,0,0,0,,{escaped}\n")

    ass_path.write_text("".join(lines), encoding="utf-8")
    return ass_path


def _escape_ffmpeg_filter_path(path: Path) -> str:
    p = str(path.resolve())
    p = p.replace("\\", r"\\")
    p = p.replace(":", r"\:")
    p = p.replace("'", r"\'")
    return p


def render_short_video(
    source_path: Path,
    clips: list[RenderClipInput],
    output_path: Path,
    aspect_ratio: str = "9:16",
    crop_mode: str = "crop",
    burn_subtitles: bool = True,
    subtitle_style: str = "karaoke",
    subtitle_position: str = "bottom",
    uniqualization: Optional[UniqualizationOptions] = None,
    short_title: str = "",
    transcript: Optional[list[TranscriptCue]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> float:
    """Cut, concatenate, format (9:16 or 16:9), apply uniqualization & ASS captions, and output MP4."""
    valid_clips = [c for c in clips if c.end > c.start + 0.3]
    if not valid_clips:
        raise ValueError("Нет выбранных фрагментов для нарезки.")

    raw_duration = sum(c.end - c.start for c in valid_clips)
    if raw_duration > 60.5:
        raise ValueError(f"Суммарная длительность ({raw_duration:.1f} с) превышает лимит 60 секунд.")

    uniq = uniqualization or UniqualizationOptions(enabled=False, preset="off")
    uniq_on = bool(uniq.enabled and uniq.preset != "off")
    speed = float(uniq.speed) if uniq_on else 1.0
    speed = max(0.9, min(1.25, speed))
    final_duration = max(0.5, raw_duration / speed)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    has_audio = _probe_has_audio(ffmpeg_exe, source_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path: Optional[Path] = None
    top_hook_text = short_title if (uniq_on and uniq.top_hook_banner) else None

    if (burn_subtitles and transcript) or top_hook_text:
        candidate_ass = output_path.with_suffix(".ass")
        ass_path = generate_ass_overlay(
            clips=valid_clips,
            transcript=transcript or [],
            aspect_ratio=aspect_ratio,
            ass_path=candidate_ass,
            burn_subtitles=burn_subtitles,
            subtitle_style=subtitle_style,
            subtitle_position=subtitle_position,
            speed=speed,
            top_hook_text=top_hook_text,
            final_duration=final_duration,
        )

    cmd: list[str] = [ffmpeg_exe, "-y", "-hide_banner"]

    for clip in valid_clips:
        dur = round(clip.end - clip.start, 3)
        cmd.extend(["-ss", f"{clip.start:.3f}", "-t", f"{dur:.3f}", "-i", str(source_path)])

    filter_parts: list[str] = []
    concat_inputs: list[str] = []

    for idx in range(len(valid_clips)):
        filter_parts.append(f"[{idx}:v]fps=30,setpts=PTS-STARTPTS[v{idx}]")
        if has_audio:
            filter_parts.append(
                f"[{idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{idx}]"
            )
            concat_inputs.append(f"[v{idx}][a{idx}]")
        else:
            concat_inputs.append(f"[v{idx}]")

    n = len(valid_clips)
    if has_audio:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[catv][cata]")
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=0[catv]")

    target_w, target_h = (1080, 1920) if aspect_ratio == "9:16" else (1920, 1080)

    # 1) Format aspect ratio
    if aspect_ratio == "9:16":
        if crop_mode == "blur":
            filter_parts.append(
                "[catv]split=2[bg][fg];"
                "[bg]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,gblur=sigma=28,eq=brightness=-0.12[bgb];"
                "[fg]scale=1080:1920:force_original_aspect_ratio=decrease[fgf];"
                "[bgb][fgf]overlay=(W-w)/2:(H-h)/2,setsar=1[fmtv]"
            )
        else:
            filter_parts.append(
                "[catv]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1[fmtv]"
            )
    else:
        filter_parts.append(
            "[catv]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:black,setsar=1[fmtv]"
        )

    cur_v = "fmtv"
    cur_a = "cata"

    # 2) Video & audio uniqualization chain
    if uniq_on:
        v_ops: list[str] = []
        if uniq.mirror_flip:
            v_ops.append("hflip")
        if uniq.zoom_crop:
            zoom_factor = 1.09 if uniq.preset == "strong" else 1.06
            zw = int(round(target_w * zoom_factor)) // 2 * 2
            zh = int(round(target_h * zoom_factor)) // 2 * 2
            v_ops.append(f"scale={zw}:{zh},crop={target_w}:{target_h},setsar=1")
        if uniq.color_grade:
            if uniq.preset == "strong":
                v_ops.append("eq=contrast=1.09:saturation=1.18:brightness=0.025,hue=h=5,unsharp=5:5:0.55:5:5:0.0")
            else:
                v_ops.append("eq=contrast=1.05:saturation=1.12:brightness=0.015,hue=h=3,unsharp=5:5:0.35:5:5:0.0")
        if abs(speed - 1.0) > 0.005:
            v_ops.append(f"setpts=PTS/{speed:.4f},fps=30")

        if v_ops:
            filter_parts.append(f"[{cur_v}]{','.join(v_ops)}[uniqv]")
            cur_v = "uniqv"

        if has_audio:
            a_ops: list[str] = []
            if uniq.audio_pitch:
                pitch = 1.035 if uniq.preset == "strong" else 1.025
                a_ops.append(f"asetrate=48000*{pitch:.4f}")
                a_ops.append("aresample=48000")
                combined_tempo = speed / pitch
                a_ops.append(f"atempo={combined_tempo:.4f}")
                a_ops.append("highpass=f=75")
                a_ops.append("equalizer=f=3200:t=q:w=1.2:g=2.2")
            elif abs(speed - 1.0) > 0.005:
                a_ops.append(f"atempo={speed:.4f}")

            if a_ops:
                filter_parts.append(f"[{cur_a}]{','.join(a_ops)}[uniqa]")
                cur_a = "uniqa"

        # Top animated progress bar
        if uniq.progress_bar:
            bar_h = 12 if aspect_ratio == "9:16" else 10
            dur_str = f"{max(0.5, final_duration):.3f}"
            filter_parts.append(f"color=c=#ff3b5c:s={target_w}x{bar_h}:r=30:d={dur_str}[pbar]")
            filter_parts.append(
                f"[{cur_v}][pbar]overlay=x='-w+(t/{dur_str})*w':y=0:shortest=1[progv]"
            )
            cur_v = "progv"

    # 3) Burn ASS captions & optional top hook banner
    if ass_path and ass_path.exists():
        esc_ass = _escape_ffmpeg_filter_path(ass_path)
        filter_parts.append(f"[{cur_v}]ass='{esc_ass}'[subv]")
        cur_v = "subv"

    filter_complex = ";".join(filter_parts)

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            f"[{cur_v}]",
        ]
    )
    if has_audio:
        cmd.extend(["-map", f"[{cur_a}]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"])
    else:
        cmd.append("-an")

    if uniq_on and uniq.strip_metadata:
        cmd.extend(["-map_metadata", "-1", "-map_chapters", "-1"])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )

    if progress_cb:
        progress_cb(52, "Уникализация и кодирование видео (FFmpeg)..." if uniq_on else "Монтаж и кодирование видео (FFmpeg)...")

    time_re = re.compile(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    stderr_tail: list[str] = []
    assert proc.stderr is not None
    for line in proc.stderr:
        stderr_tail.append(line.rstrip())
        if len(stderr_tail) > 40:
            stderr_tail.pop(0)
        m = time_re.search(line)
        if m and progress_cb and final_duration > 0:
            cur_s = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
            frac = min(1.0, max(0.0, cur_s / final_duration))
            pct = int(52 + frac * 45)
            stage_label = "Уникализация + субтитры..." if (uniq_on and ass_path) else ("Наложение субтитров..." if ass_path else "Склейка и рендер видео...")
            progress_cb(pct, f"{stage_label} ({int(frac * 100)}%)")

    ret = proc.wait()
    if ass_path and ass_path.exists():
        try:
            ass_path.unlink()
        except OSError:
            pass

    if ret != 0 or not output_path.exists():
        tail = "\n".join(stderr_tail[-12:])
        raise RuntimeError(f"Ошибка FFmpeg при рендере:\n{tail}")

    return round(final_duration, 2)
