from __future__ import annotations

import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from .cancel_registry import CANCEL_REGISTRY, JobCancelledError
from .models import (
    SUPPORTED_SUBTITLE_FONTS,
    RenderClipInput,
    TranscriptCue,
    UniqualizationOptions,
)
from .reframe_service import (
    analyze_clips_face_tracks,
    build_smart_crop_x_expr,
    build_split_screen_filter,
    detect_best_face_score_in_frame,
)
from .satisfying_bg import generate_satisfying_media, resolve_satisfying_mode
from .sfx_service import generate_transition_sfx_wav
from .silence_service import apply_silence_removal
from .youtube_service import filter_script_args, get_ffmpeg_exe


_ENCODER_LOCK = threading.Lock()
_DETECTED_ENCODER: Optional[tuple[str, list[str]]] = None

# Shorts are uploaded once and re-encoded by YouTube/TikTok: give them a clean master.
# Constant-quality VBR (no 2 Mbit/s default cap), High profile, adaptive quantisation for flat skies and faces.
NVENC_HQ_ARGS = [
    "-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "20", "-b:v", "0",
    "-maxrate", "24M", "-bufsize", "48M", "-profile:v", "high", "-spatial-aq", "1", "-temporal-aq", "1",
    "-rc-lookahead", "20", "-pix_fmt", "yuv420p",
]
# Explicit BT.709 so players and YouTube do not guess the colours (untagged video can look washed out)
COLOR_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
SETPARAMS_BT709 = "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
X264_ARGS = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-profile:v", "high", "-pix_fmt", "yuv420p",
             *COLOR_TAGS]


def detect_best_video_encoder(ffmpeg_exe: Optional[str] = None) -> tuple[str, list[str]]:
    """
    Probe hardware H.264 encoders (NVENC -> QSV -> AMF) with a 1-frame real smoke test
    so we never select a broken GPU driver. Falls back to reliable CPU libx264.
    """
    global _DETECTED_ENCODER
    with _ENCODER_LOCK:
        if _DETECTED_ENCODER is not None:
            return _DETECTED_ENCODER

        exe = ffmpeg_exe or get_ffmpeg_exe()
        candidates: list[tuple[str, list[str]]] = [
            ("h264_nvenc", [*NVENC_HQ_ARGS]),
            ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p3", "-cq", "21", "-pix_fmt", "yuv420p"]),
            ("h264_qsv", ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "23", "-pix_fmt", "yuv420p"]),
            (
                "h264_amf",
                ["-c:v", "h264_amf", "-quality", "speed", "-rc", "cqp", "-qp_i", "23", "-qp_p", "23", "-pix_fmt", "yuv420p"],
            ),
        ]

        for name, enc_args in candidates:
            cmd = [
                exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x144:d=0.1:r=30",
                "-frames:v",
                "1",
                *enc_args,
                "-f",
                "null",
                "-",
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=8,
                )
                if proc.returncode == 0:
                    _DETECTED_ENCODER = (name, [*enc_args, *COLOR_TAGS])
                    return _DETECTED_ENCODER
            except Exception:
                continue

        _DETECTED_ENCODER = ("libx264", [*X264_ARGS])
        return _DETECTED_ENCODER


def _resolve_encoder_args(ffmpeg_exe: str, encoder_mode: str = "auto") -> tuple[str, list[str]]:
    if encoder_mode == "cpu":
        return "libx264", [*X264_ARGS]
    return detect_best_video_encoder(ffmpeg_exe)


def _probe_has_audio(ffmpeg_exe: str, source_path: Path) -> bool:
    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", str(source_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        return "Audio:" in (proc.stderr or "")
    except Exception:
        return True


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


def _format_srt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def generate_srt_text(
    clips: list[RenderClipInput],
    transcript: list[TranscriptCue],
    speed: float = 1.0,
) -> str:
    """Export standard SRT subtitle text synced to the selected clips and playback speed."""
    return format_srt(subtitle_rows(clips, transcript, speed))


def format_srt(rows: list[tuple[float, float, str]]) -> str:
    blocks: list[str] = []
    for idx, (s, e, txt) in enumerate(sorted(rows, key=lambda r: r[0]), start=1):
        blocks.append(f"{idx}\n{_format_srt_time(s)} --> {_format_srt_time(e)}\n{txt}\n")
    return "\n".join(blocks)


def subtitle_rows(
    clips: list[RenderClipInput],
    transcript: list[TranscriptCue],
    speed: float = 1.0,
) -> list[tuple[float, float, str]]:
    """Spoken lines on the finished Short's own timeline: (start, end, text), sorted."""
    speed = max(0.9, min(1.25, float(speed or 1.0)))
    rows: list[tuple[float, float, str]] = []
    offset = 0.0

    for clip in clips:
        c_start = float(clip.start)
        c_end = float(clip.end)
        c_dur = max(0.0, c_end - c_start)
        if c_dur <= 0:
            continue
        for cue in transcript:
            if cue.end <= c_start or cue.start >= c_end:
                continue
            ov_s = max(cue.start, c_start)
            ov_e = min(cue.end, c_end)
            if ov_e - ov_s < 0.1:
                continue
            txt = cue.text.strip()
            if cue.words:
                # Keep only the words spoken inside the clip (no tail of the previous sentence)
                inside = [w for w in cue.words if w.end > c_start + 0.05 and w.start < c_end - 0.05]
                if not inside:
                    continue
                txt = " ".join(w.word.strip() for w in inside if w.word.strip())
                ov_s = max(c_start, inside[0].start)
                ov_e = min(c_end, max(inside[-1].end, ov_s + 0.1))
            ns = (offset + (ov_s - c_start)) / speed
            ne = (offset + (ov_e - c_start)) / speed
            if txt:
                rows.append((ns, max(ne, ns + 0.15), txt))
        offset += c_dur

    rows.sort(key=lambda r: r[0])
    return _readable_rows(rows)


def _readable_rows(rows: list[tuple[float, float, str]], min_show: float = 0.8) -> list[tuple[float, float, str]]:
    """Cues never overlap, and a short cue ("Да!", "Bang.") stays up long enough to read when there is room."""
    out: list[tuple[float, float, str]] = []
    for i, (s, e, t) in enumerate(rows):
        nxt = rows[i + 1][0] if i + 1 < len(rows) else None
        limit = (nxt - 0.02) if nxt is not None else float("inf")
        e = min(e, limit)
        if e - s < min_show:
            e = max(e, min(s + min_show, limit))
        # Still a flash (a segment boundary cut a phrase: "...трек Big" | "Bang.") -> join it to the line before
        if e - s < 0.5 and out and s - out[-1][1] < 0.15 and len(out[-1][2]) + len(t) < 90:
            ps, _, pt = out.pop()
            out.append((ps, max(e, s + 0.15), f"{pt} {t}"))
            continue
        out.append((s, max(e, s + 0.15), t))
    return out


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def hex_to_ass_color(hex_color: str, fallback: str = "&H0000E5FF") -> str:
    """Convert #RRGGBB hex string to ASS BGR color `&H00BBGGRR`."""
    cleaned = (hex_color or "").strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", cleaned):
        return fallback
    r = cleaned[0:2].upper()
    g = cleaned[2:4].upper()
    b = cleaned[4:6].upper()
    return f"&H00{b}{g}{r}"


def _sanitize_font_name(font: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9 _-]", "", (font or "").strip())
    if not cleaned:
        return "Arial"
    for allowed in SUPPORTED_SUBTITLE_FONTS:
        if cleaned.lower() == allowed.lower():
            return allowed
    return cleaned[:40]


_SENTENCE_END_RE = re.compile(r"[.!?…]+[\"'»)]*$")


def _split_words_into_chunks(
    timed_words: list[tuple[float, float, str]],
    max_words: int = 3,
    max_chars: int = 20,
    pause_break: float = 0.55,
) -> list[list[tuple[float, float, str]]]:
    """
    Group words into crisp 1-line subtitle chunks: word count, char width, and never across a sentence end or a
    pause (otherwise "...закончил. Потом" sits on screen as one caption, or a caption hangs through silence).
    """
    if not timed_words:
        return []
    chunks: list[list[tuple[float, float, str]]] = []
    cur: list[tuple[float, float, str]] = []
    cur_len = 0
    natural_breaks: set[int] = set()  # chunk indexes that end at a sentence end or a pause

    for item in timed_words:
        w_len = len(item[2])
        next_len = cur_len + (1 if cur else 0) + w_len
        natural = bool(cur) and (
            _SENTENCE_END_RE.search(cur[-1][2]) is not None or item[0] - cur[-1][1] > pause_break
        )
        if cur and (natural or len(cur) >= max_words or next_len > max_chars):
            if natural:
                natural_breaks.add(len(chunks))
            chunks.append(cur)
            cur = [item]
            cur_len = w_len
        else:
            cur.append(item)
            cur_len = next_len
    if cur:
        chunks.append(cur)

    # Merge lonely 1-word orphan into previous chunk if it fits within char budget (same sentence, no pause)
    if (len(chunks) >= 2 and len(chunks[-1]) == 1 and len(chunks[-2]) <= max_words
            and (len(chunks) - 2) not in natural_breaks):
        combined_len = sum(len(x[2]) for x in chunks[-2]) + len(chunks[-2]) + len(chunks[-1][0][2])
        if combined_len <= max_chars + 4:
            chunks[-2].extend(chunks[-1])
            chunks.pop()
    return chunks


def _hold_chunks_on_screen(
    chunk_events: list[list[tuple[float, float, str]]],
    linger: float = 0.35,
    min_show: float = 0.7,
) -> None:
    """
    A caption stays a moment after its last word (and at least `min_show` in total) so short phrases are
    readable, but never runs into the next caption.
    """
    for i, ch in enumerate(chunk_events):
        if not ch:
            continue
        limit = chunk_events[i + 1][0][0] - 0.02 if i + 1 < len(chunk_events) and chunk_events[i + 1] else float("inf")
        ls, le, lw = ch[-1]
        want = max(le + linger, ch[0][0] + min_show)
        ch[-1] = (ls, max(le, min(want, limit)), lw)


def _estimate_word_timings(text: str, start: float, end: float) -> list[tuple[float, float, str]]:
    words = text.strip().split()
    if not words:
        return []
    if len(words) == 1 or (end - start) < 0.25:
        return [(start, max(end, start + 0.12), words[0])]

    total_chars = sum(max(2, len(w)) for w in words)
    dur = max(0.25, end - start)
    cursor = start
    out: list[tuple[float, float, str]] = []
    for idx, word in enumerate(words):
        if idx == len(words) - 1:
            w_end = end
        else:
            frac = max(2, len(word)) / total_chars
            w_end = min(end, cursor + max(0.09, dur * frac))
        if w_end > cursor + 0.03:
            out.append((cursor, w_end, word))
        cursor = w_end
    return out


_CAPTION_NOISE_RE = re.compile(
    r"(\[(?:music|музыка|applause|аплодисменты|laughter|смех|cheering|noise|шум|silence|тишина|sound|звук|foreign|__|_+|\s*)\]"
    r"|\((?:music|музыка|applause|аплодисменты|laughter|смех)\)"
    r"|[♪♫♬]+)",
    flags=re.IGNORECASE,
)


def _strip_caption_noise(text: str) -> str:
    cleaned = _CAPTION_NOISE_RE.sub(" ", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned and not re.search(r"[\wа-яА-ЯёЁіїєґІЇЄҐ0-9]", cleaned):
        return ""
    return cleaned


def _extract_cue_timed_words(
    cue: TranscriptCue,
    c_start: float,
    c_end: float,
    offset: float,
    speed: float,
) -> list[tuple[float, float, str]]:
    clean_cue_text = _strip_caption_noise(cue.text)
    if not clean_cue_text:
        return []
    if cue.words:
        cleaned_words = []
        for w in cue.words:
            cw = _strip_caption_noise(w.word)
            if cw:
                cleaned_words.append((w.start, w.end, cw))
        joined = " ".join(cw for _, _, cw in cleaned_words)
        if joined.lower() == clean_cue_text.lower():
            timed: list[tuple[float, float, str]] = []
            for w_start, w_end, cw in cleaned_words:
                if w_end <= c_start or w_start >= c_end:
                    continue
                ws = max(w_start, c_start)
                we = min(w_end, c_end)
                if we <= ws + 0.02:
                    continue
                out_s = (offset + (ws - c_start)) / speed
                out_e = (offset + (we - c_start)) / speed
                timed.append((out_s, max(out_e, out_s + 0.06), cw))
            if timed:
                return timed

    ov_start = max(cue.start, c_start)
    ov_end = min(cue.end, c_end)
    if ov_end - ov_start < 0.12:
        return []
    new_start = (offset + (ov_start - c_start)) / speed
    new_end = (offset + (ov_end - c_start)) / speed
    return _estimate_word_timings(clean_cue_text, new_start, new_end)


_POWER_WORD_STEMS = (
    "секрет", "ошибк", "никогд", "главн", "деньг", "денег", "миллион", "миллиард",
    "шок", "правд", "взлом", "бесплатн", "важн", "обязательн", "лучш", "худш",
    "запрет", "проблем", "результат", "успех", "быстр", "факт", "смерт", "потер",
    "прибыл", "доход", "заработ", "идеальн", "невероятн", "конец", "досмотри",
    "secret", "mistake", "never", "money", "million", "billion", "shock", "truth",
    "hack", "free", "best", "worst", "stop", "crazy", "viral", "insane", "warning",
    "always", "profit", "important", "finally",
)

# (regex, emoji_char, ASS BGR color &H00BBGGRR)
_AUTO_EMOJI_RULES: list[tuple[str, str, str]] = [
    (r"(деньг|денег|доллар|рубл|заработ|доход|миллион|миллиард|богат|прибыл|бизнес|money|cash|dollar|million|profit|\$|₽|€)", "💰", "&H0000D7FF"),
    (r"(ошибк|опасн|нельзя|стоп|провал|проблем|запрет|потер|худш|mistake|error|danger|stop|fail|wrong|warning)", "⚠", "&H0000B8FF"),
    (r"(огонь|шок|горяч|круто|топ|бомб|жест|мощн|fire|crazy|insane|shock|hot|viral)", "🔥", "&H00266EFF"),
    (r"(секрет|мозг|инсайт|невероятн|взлом|психолог|secret|mind|hack|brain|truth)", "🤯", "&H00FF78E6"),
    (r"(рост|взлёт|успех|результат|старт|ускор|ракет|growth|launch|rocket|success|scale|fast)", "🚀", "&H00FFE500"),
    (r"(процент|%|x2|x3|x5|x10|статист|цифр|график|percent|chart|metric|score)", "📈", "&H0014FF39"),
    (r"(идея|совет|лайфхак|способ|метод|правил|шаг|инструкц|idea|tip|trick|rule|method)", "💡", "&H0038EEFF"),
    (r"(цель|главн|точно|фокус|попадан|goal|focus|target|exact)", "🎯", "&H006644FF"),
    (r"(врем|секунд|минут|час|быстр|срочн|time|second|minute|hour|quick)", "⏱", "&H00FFD040"),
    (r"(любл|сердц|отношен|счаст|душа|love|heart|happy)", "❤", "&H005C3BFF"),
    (r"(лидер|лучш|побед|корол|чемпион|номер 1|№1|best|king|winner|leader)", "👑", "&H0000D4FF"),
    (r"(смеш|шутк|мем|ржач|прикол|угар|funny|joke|meme|lol|laugh)", "😂", "&H0020E0FF"),
    (r"(видео|ролик|шортс|камер|монтаж|youtube|shorts|reels|tiktok|video)", "🎬", "&H00FF709B"),
    (r"(сил|мощ|энерг|тренир|power|strong|energy|gym)", "💪", "&H002095FF"),
]


def _complementary_power_ass(accent_hex: str) -> str:
    """Choose a contrasting high-impact second highlight color for numbers & power keywords."""
    c = (accent_hex or "#FFE500").strip().upper()
    if c in ("#FFE500", "#FF8C00", "#FFFFFF"):
        return "&H0014FF39"  # Neon Green
    if c in ("#39FF14", "#00E5FF"):
        return "&H0000E5FF"  # Bright Yellow
    if c in ("#FF3B5C",):
        return "&H00FFE500"  # Electric Cyan
    return "&H0014FF39"


def _is_power_word(word: str) -> bool:
    clean = re.sub(r"[^\w%$₽€+-]", "", (word or "").lower())
    if not clean:
        return False
    if re.search(r"[\d%$₽€]", clean):
        return True
    if len(clean) < 3:
        return False
    return any(clean.startswith(stem) for stem in _POWER_WORD_STEMS)


def _detect_chunk_emoji(words: list[str]) -> Optional[tuple[str, str]]:
    joined = " ".join(words).lower()
    for pattern, emoji_char, ass_col in _AUTO_EMOJI_RULES:
        if re.search(pattern, joined):
            return emoji_char, ass_col
    return None


def _build_word_highlight_dialogues(
    chunk: list[tuple[float, float, str]],
    uppercase: bool,
    accent_ass: str,
    pop_animation: bool,
    is_hormozi: bool = False,
    smart_highlight: bool = True,
    power_ass: str = "&H0014FF39",
    chunk_emoji: Optional[tuple[str, str]] = None,
    font_name: str = "Arial",
) -> list[tuple[float, float, str]]:
    if not chunk:
        return []

    raw_words = [w for _, _, w in chunk]
    display_words = [w.upper() if uppercase else w for w in raw_words]
    power_flags = [smart_highlight and _is_power_word(w) for w in raw_words]
    rows: list[tuple[float, float, str]] = []
    peak_scale = 118 if is_hormozi else 112
    rest_scale = 108 if is_hormozi else 104

    for active_idx, (ws, we, _) in enumerate(chunk):
        if we <= ws + 0.03:
            continue
        is_active_power = power_flags[active_idx]
        active_col = power_ass if is_active_power else accent_ass
        active_peak = peak_scale + 6 if is_active_power else peak_scale
        active_rest = rest_scale + 3 if is_active_power else rest_scale

        if pop_animation:
            anim = (
                f"\\c{active_col}&\\fscx100\\fscy100"
                f"\\t(0,75,\\fscx{active_peak}\\fscy{active_peak})"
                f"\\t(75,165,\\fscx{active_rest}\\fscy{active_rest})"
            )
        else:
            anim = f"\\c{active_col}&\\fscx{active_rest}\\fscy{active_rest}"

        styled_parts: list[str] = []
        for idx, word_str in enumerate(display_words):
            esc = _escape_ass_text(word_str)
            if idx == active_idx:
                styled_parts.append(f"{{{anim}}}{esc}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}")
            elif power_flags[idx]:
                styled_parts.append(f"{{\\c{power_ass}&}}{esc}{{\\c&H00FFFFFF&}}")
            else:
                styled_parts.append(esc)

        if chunk_emoji is not None:
            emo_char, emo_col = chunk_emoji
            emo_pop = "\\fscx85\\fscy85\\t(0,90,\\fscx112\\fscy112)\\t(90,170,\\fscx100\\fscy100)" if (pop_animation and active_idx == 0) else ""
            styled_parts.append(
                f"{{\\fnSegoe UI Emoji\\c{emo_col}&{emo_pop}}}{emo_char}{{\\fn{font_name}\\c&H00FFFFFF&\\fscx100\\fscy100}}"
            )

        # Inside a chunk the line stays up until the next word (no flicker between words)
        next_start = chunk[active_idx + 1][0] if active_idx + 1 < len(chunk) else we
        rows.append((ws, max(we, next_start), " ".join(styled_parts)))

    return rows


def generate_ass_overlay(
    clips: list[RenderClipInput],
    transcript: list[TranscriptCue],
    aspect_ratio: str,
    ass_path: Path,
    burn_subtitles: bool = True,
    subtitle_style: str = "karaoke",
    subtitle_position: str = "bottom",
    subtitle_scale: str = "md",
    subtitle_font: str = "Arial",
    subtitle_accent_color: str = "#FFE500",
    subtitle_animation: bool = True,
    subtitle_smart_highlight: bool = True,
    subtitle_auto_emoji: bool = False,
    speed: float = 1.0,
    top_hook_text: Optional[str] = None,
    hook_banner_duration: float = 3.0,
    final_duration: float = 10.0,
) -> Optional[Path]:
    """Generate ASS overlay with exact word-level karaoke/hormozi/neon_box/classic captions, smart keyword highlight, auto-emoji, and animated hook banner."""
    speed = max(0.9, min(1.25, float(speed or 1.0)))
    scale_mult = {"sm": 0.84, "md": 1.0, "lg": 1.18}.get(subtitle_scale, 1.0)
    font_name = _sanitize_font_name(subtitle_font)
    accent_ass = hex_to_ass_color(subtitle_accent_color, fallback="&H0000E5FF")
    power_ass = _complementary_power_ass(subtitle_accent_color)

    chunk_events: list[list[tuple[float, float, str]]] = []
    if burn_subtitles and transcript and clips:
        offset = 0.0
        if aspect_ratio == "9:16":
            max_words = 2 if subtitle_style == "hormozi" else (3 if subtitle_style in ("karaoke", "neon_box") else 4)
            max_chars = 16 if subtitle_style == "hormozi" else (21 if subtitle_style in ("karaoke", "neon_box") else 26)
        else:
            max_words = 4 if subtitle_style == "hormozi" else 7
            max_chars = 30 if subtitle_style == "hormozi" else 46

        for clip in clips:
            c_start = float(clip.start)
            c_end = float(clip.end)
            c_dur = max(0.0, c_end - c_start)
            if c_dur <= 0:
                continue

            # One word stream per clip: captions break at sentence ends and pauses, not at the arbitrary
            # boundaries of transcript segments ("...трек Big" | "Bang." would flash for 0.2 s)
            clip_words: list[tuple[float, float, str]] = []
            for cue in transcript:
                if cue.end <= c_start or cue.start >= c_end:
                    continue
                clip_words.extend(_extract_cue_timed_words(cue, c_start, c_end, offset, speed))
            clip_words.sort(key=lambda w: w[0])
            stream: list[tuple[float, float, str]] = []
            for w in clip_words:
                if stream and w[0] < stream[-1][1] - 0.15:  # overlapping cues repeat words
                    continue
                stream.append(w)
            for ch in _split_words_into_chunks(stream, max_words=max_words, max_chars=max_chars):
                chunk_events.append(ch)

            offset += c_dur

    has_hook = bool(top_hook_text and top_hook_text.strip())
    if not chunk_events and not has_hook:
        return None

    chunk_events.sort(key=lambda ch: ch[0][0])
    for i in range(len(chunk_events) - 1):
        cur_ch = chunk_events[i]
        next_start = chunk_events[i + 1][0][0]
        if cur_ch[-1][1] > next_start - 0.01:
            clamped_end = max(cur_ch[-1][0] + 0.05, next_start - 0.01)
            cur_ch[-1] = (cur_ch[-1][0], clamped_end, cur_ch[-1][2])
    _hold_chunks_on_screen(chunk_events)

    if aspect_ratio == "9:16":
        play_x, play_y = 1080, 1920
        base_font = 88 if subtitle_style == "hormozi" else (76 if subtitle_style == "karaoke" else 72)
        font_size = int(round(base_font * scale_mult))
        margin_lr = 72
        hook_font_size = 52
        hook_margin_v = 165
        if subtitle_position == "center":
            alignment, margin_v = 5, 0
        elif subtitle_position == "top":
            alignment, margin_v = 8, 320 if has_hook else 195
        else:
            alignment, margin_v = 2, 360
    else:
        play_x, play_y = 1920, 1080
        base_font = 74 if subtitle_style == "hormozi" else 64
        font_size = int(round(base_font * scale_mult))
        margin_lr = 120
        hook_font_size = 46
        hook_margin_v = 48
        if subtitle_position == "center":
            alignment, margin_v = 5, 0
        elif subtitle_position == "top":
            alignment, margin_v = 8, 150 if has_hook else 75
        else:
            alignment, margin_v = 2, 86

    if subtitle_style == "neon_box":
        border_style = 3
        outline = max(12, int(round(16 * scale_mult)))
        shadow = 0
        primary_col = "&H00FFFFFF"
        outline_col = "&H45241138"
        back_col = "&H45241138"
    elif subtitle_style == "hormozi":
        border_style = 1
        outline = max(8, int(round(10 * scale_mult)))
        shadow = 5
        primary_col = "&H00FFFFFF"
        outline_col = "&H00000000"
        back_col = "&H90000000"
    elif subtitle_style == "karaoke":
        border_style = 1
        outline = max(5, int(round(7 * scale_mult)))
        shadow = 3
        primary_col = "&H00FFFFFF"
        outline_col = "&H00000000"
        back_col = "&H80000000"
    else:
        border_style = 1
        outline = max(4, int(round(6 * scale_mult)))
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
Style: Default,{font_name},{font_size},{primary_col},{accent_ass},{outline_col},{back_col},-1,0,0,0,100,100,0,0,{border_style},{outline},{shadow},{alignment},{margin_lr},{margin_lr},{margin_v},1
Style: HookBanner,{font_name},{hook_font_size},&H00FFFFFF,{accent_ass},&H3511131E,&H3511131E,-1,0,0,0,100,100,0,0,3,16,0,8,{margin_lr},{margin_lr},{hook_margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    if has_hook and top_hook_text:
        hook_clean = _escape_ass_text(top_hook_text.strip()[:72])
        hook_end = min(final_duration, max(1.0, float(hook_banner_duration or 3.0)))
        if hook_end < final_duration - 0.5:
            hook_styled = (
                "{\\fad(160,340)\\fscx84\\fscy84"
                "\\t(0,175,\\fscx105\\fscy105)"
                "\\t(175,290,\\fscx100\\fscy100)}"
                f"{hook_clean}"
            )
        else:
            hook_styled = f"{{\\fad(160,220)}}{hook_clean}"
        lines.append(
            f"Dialogue: 1,{_format_ass_time(0.0)},{_format_ass_time(hook_end)},HookBanner,,0,0,0,,{hook_styled}\n"
        )

    uppercase = aspect_ratio == "9:16" or subtitle_style == "hormozi"
    for chunk in chunk_events:
        raw_chunk_words = [w for _, _, w in chunk]
        chunk_emo = _detect_chunk_emoji(raw_chunk_words) if subtitle_auto_emoji else None
        if subtitle_style in ("karaoke", "hormozi", "neon_box"):
            for ws, we, ktxt in _build_word_highlight_dialogues(
                chunk,
                uppercase=uppercase,
                accent_ass=accent_ass,
                pop_animation=subtitle_animation,
                is_hormozi=(subtitle_style == "hormozi"),
                smart_highlight=subtitle_smart_highlight,
                power_ass=power_ass,
                chunk_emoji=chunk_emo,
                font_name=font_name,
            ):
                if ws < final_duration - 0.03:
                    lines.append(
                        f"Dialogue: 0,{_format_ass_time(ws)},{_format_ass_time(min(we, final_duration))},Default,,0,0,0,,{ktxt}\n"
                    )
        else:
            s = chunk[0][0]
            if s >= final_duration - 0.03:
                continue
            e = min(final_duration, max(chunk[-1][1], s + 0.15))
            parts: list[str] = []
            for w in raw_chunk_words:
                esc = _escape_ass_text(w.upper() if uppercase else w)
                if subtitle_smart_highlight and _is_power_word(w):
                    parts.append(f"{{\\c{power_ass}&}}{esc}{{\\c&H00FFFFFF&}}")
                else:
                    parts.append(esc)
            if chunk_emo is not None:
                emo_char, emo_col = chunk_emo
                parts.append(f"{{\\fnSegoe UI Emoji\\c{emo_col}&}}{emo_char}{{\\fn{font_name}\\c&H00FFFFFF&}}")
            escaped = " ".join(parts)
            if subtitle_animation:
                escaped = f"{{\\fscx96\\fscy96\\t(0,90,\\fscx100\\fscy100)}}{escaped}"
            lines.append(f"Dialogue: 0,{_format_ass_time(s)},{_format_ass_time(e)},Default,,0,0,0,,{escaped}\n")

    ass_path.write_text("".join(lines), encoding="utf-8")
    return ass_path


def _escape_ffmpeg_filter_path(path: Path) -> str:
    p = path.resolve().as_posix()
    p = p.replace(":", r"\:")
    p = p.replace("'", r"\'")
    return p


def _watermark_overlay_coords(position: str, aspect_ratio: str) -> str:
    pad_x = 42 if aspect_ratio == "9:16" else 48
    pad_top = 48 if aspect_ratio == "9:16" else 36
    pad_bot = 160 if aspect_ratio == "9:16" else 48
    if position == "top_left":
        return f"x={pad_x}:y={pad_top}"
    if position == "bottom_left":
        return f"x={pad_x}:y=H-h-{pad_bot}"
    if position == "bottom_right":
        return f"x=W-w-{pad_x}:y=H-h-{pad_bot}"
    return f"x=W-w-{pad_x}:y={pad_top}"


def _pick_best_cover_timestamp(video_path: Path, duration: float) -> float:
    """Pick the sharpest, best-framed timestamp (preferring clear face frames) for the Short cover."""
    fallback = min(max(0.4, duration * 0.22), max(0.2, duration - 0.3))
    try:
        import cv2
        import numpy as np
    except Exception:
        return fallback

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return fallback

    try:
        min_t = 3.5 if duration > 8.0 else 0.25
        sample_times = [
            round(min(max(min_t, duration * frac), max(min_t, duration - 0.3)), 2)
            for frac in (0.22, 0.44, 0.68)
        ]
        best_t = fallback
        best_score = -1.0

        for t in sample_times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            small = cv2.resize(frame, (270, 480) if frame.shape[0] > frame.shape[1] else (480, 270))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            brightness = float(np.mean(gray))
            bright_factor = 1.0 if 45.0 <= brightness <= 215.0 else 0.35
            face_bonus = 1.0 + 1.8 * detect_best_face_score_in_frame(small)
            score = sharpness * bright_factor * face_bonus
            if score > best_score:
                best_score = score
                best_t = t

        return best_t
    finally:
        cap.release()


def generate_cover_image(
    video_path: Path,
    cover_path: Path,
    title: str,
    aspect_ratio: str = "9:16",
    duration: float = 10.0,
    subtitle_font: str = "Impact",
    subtitle_accent_color: str = "#FFE500",
    frame_time: Optional[float] = None,
) -> Optional[Path]:
    """Generate a high-impact Shorts/Reels cover JPG (best frame + vignette + stylized title via libass)."""
    if not video_path.exists():
        return None

    ffmpeg_exe = get_ffmpeg_exe()
    seek_t = float(frame_time) if frame_time is not None else _pick_best_cover_timestamp(video_path, duration)
    seek_t = max(0.0, min(max(0.0, duration - 0.15), seek_t))

    play_x, play_y = (1080, 1920) if aspect_ratio == "9:16" else (1920, 1080)
    font_name = _sanitize_font_name(subtitle_font or "Impact")
    accent_ass = hex_to_ass_color(subtitle_accent_color, fallback="&H0000E5FF")
    font_size = 96 if aspect_ratio == "9:16" else 84
    margin_lr = 76 if aspect_ratio == "9:16" else 120
    margin_v = 145 if aspect_ratio == "9:16" else 110

    # Format title: highlight first 2 words in accent color, wrap cleanly into 2-3 punchy lines
    raw_words = (title or "ЛУЧШИЙ МОМЕНТ").strip().upper().split()[:9]
    styled_words: list[str] = []
    for idx, w in enumerate(raw_words):
        esc = _escape_ass_text(w)
        if idx < 2:
            styled_words.append(f"{{\\c{accent_ass}&}}{esc}{{\\c&H00FFFFFF&}}")
        else:
            styled_words.append(esc)

    lines_grouped: list[str] = []
    per_line = 3 if aspect_ratio == "9:16" else 4
    for i in range(0, len(styled_words), per_line):
        lines_grouped.append(" ".join(styled_words[i : i + per_line]))
    cover_text = r"\N".join(lines_grouped)

    ass_tmp = cover_path.with_suffix(".cover.ass")
    ass_content = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {play_x}
PlayResY: {play_y}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: CoverTitle,{font_name},{font_size},&H00FFFFFF,{accent_ass},&H00000000,&HA0000000,-1,0,0,0,100,100,1,0,1,10,6,2,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:05.00,CoverTitle,,0,0,0,,{cover_text}
"""
    try:
        cover_path.parent.mkdir(parents=True, exist_ok=True)
        ass_tmp.write_text(ass_content, encoding="utf-8")
        esc_ass = _escape_ffmpeg_filter_path(ass_tmp)

        vf = (
            f"scale={play_x}:{play_y}:force_original_aspect_ratio=increase,"
            f"crop={play_x}:{play_y},"
            "eq=contrast=1.08:saturation=1.16,"
            f"drawbox=x=0:y={int(play_y * 0.72)}:w={play_x}:h={int(play_y * 0.28)}:color=black@0.58:t=fill,"
            f"ass='{esc_ass}'"
        )
        cmd = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-ss",
            f"{seek_t:.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            vf,
            "-q:v",
            "2",
            str(cover_path),
        ]
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        if proc.returncode == 0 and cover_path.exists() and cover_path.stat().st_size > 2000:
            return cover_path
        return None
    except Exception:
        return None
    finally:
        if ass_tmp.exists():
            try:
                ass_tmp.unlink()
            except OSError:
                pass


def render_short_video(
    source_path: Optional[Path],
    clips: list[RenderClipInput],
    output_path: Path,
    aspect_ratio: str = "9:16",
    crop_mode: str = "smart",
    burn_subtitles: bool = True,
    subtitle_style: str = "karaoke",
    subtitle_position: str = "bottom",
    subtitle_scale: str = "md",
    subtitle_font: str = "Arial",
    subtitle_accent_color: str = "#FFE500",
    subtitle_animation: bool = True,
    subtitle_smart_highlight: bool = True,
    subtitle_auto_emoji: bool = False,
    remove_silence: bool = False,
    silence_threshold_db: float = -32.0,
    min_silence_sec: float = 0.55,
    audio_crossfade: bool = True,
    loudnorm: bool = False,
    music_path: Optional[Path] = None,
    music_volume_db: float = -22.0,
    music_ducking: bool = True,
    watermark_path: Optional[Path] = None,
    watermark_position: str = "top_right",
    watermark_opacity: float = 0.75,
    watermark_scale: float = 0.15,
    encoder_mode: str = "auto",
    uniqualization: Optional[UniqualizationOptions] = None,
    short_title: str = "",
    transcript: Optional[list[TranscriptCue]] = None,
    clip_sources: Optional[list[tuple[Path, float, float]]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    meta_out: Optional[dict] = None,
    cancel_key: Optional[str] = None,
) -> float:
    """
    Full studio FFmpeg render pipeline:
    jump-cut silence removal, Smart Face Reframe / Split-Screen, uniqualization + Ken Burns,
    background music auto-ducking, -14 LUFS loudnorm, channel PNG watermark, ASS captions, GPU/CPU encoding.
    """
    valid_pairs: list[tuple[RenderClipInput, tuple[Path, float, float]]] = []
    if clip_sources is not None:
        if len(clip_sources) != len(clips):
            raise ValueError("Несоответствие списка клипов и медиаисточников.")
        for clip, src in zip(clips, clip_sources):
            if clip.end > clip.start + 0.3:
                valid_pairs.append((clip, src))
    else:
        if source_path is None:
            raise ValueError("Не указан исходный видеофайл.")
        for clip in clips:
            if clip.end > clip.start + 0.3:
                valid_pairs.append((clip, (source_path, float(clip.start), float(clip.end))))

    if not valid_pairs:
        raise ValueError("Нет выбранных фрагментов для нарезки.")

    ffmpeg_exe = get_ffmpeg_exe()
    probe_paths = {src[0] for _, src in valid_pairs}
    has_audio = all(_probe_has_audio(ffmpeg_exe, p) for p in probe_paths)

    if remove_silence and has_audio:
        if progress_cb:
            progress_cb(48, "Поиск и вырезание пауз тишины (Jump-Cut)...")
        valid_pairs = apply_silence_removal(
            ffmpeg_exe=ffmpeg_exe,
            valid_pairs=valid_pairs,
            noise_db=silence_threshold_db,
            min_silence_sec=min_silence_sec,
        )

    valid_clips = [p[0] for p in valid_pairs]
    if meta_out is not None:
        meta_out["synced_clips"] = valid_clips
    raw_duration = sum(c.end - c.start for c in valid_clips)

    uniq = uniqualization or UniqualizationOptions(enabled=False, preset="off")
    uniq_on = bool(uniq.enabled and uniq.preset != "off")
    speed = float(uniq.speed) if uniq_on else 1.0
    speed = max(0.9, min(1.25, speed))
    final_duration = max(0.5, raw_duration / speed)

    if final_duration > 60.5:
        raise ValueError(
            f"Итоговая длительность ({final_duration:.1f} с при темпе {speed:.2f}×) превышает лимит 60 секунд."
        )

    resolved_sat_mode = resolve_satisfying_mode(uniq.satisfying_bg) if aspect_ratio == "9:16" else None
    use_satisfying = resolved_sat_mode is not None
    if use_satisfying:
        top_h, bot_h = (960, 960) if uniq.satisfying_split == "50_50" else (1104, 816)
        vid_w, vid_h = 1080, top_h
    else:
        top_h, bot_h = (1920, 0) if aspect_ratio == "9:16" else (1080, 0)
        vid_w, vid_h = (1080, 1920) if aspect_ratio == "9:16" else (1920, 1080)

    use_sfx = bool(uniq_on and uniq.sfx_transitions)
    use_seamless_loop = bool(uniq_on and uniq.seamless_loop and final_duration >= 2.5)
    loop_fade = 0.35 if use_seamless_loop else 0.0
    output_duration = round(max(1.0, final_duration - loop_fade), 3)

    per_clip_tracks: list[Optional[dict]] = [None] * len(valid_pairs)
    use_per_clip_reframe = aspect_ratio == "9:16" and (
        crop_mode == "smart" or (crop_mode == "split" and not use_satisfying)
    )
    use_per_clip_crop = (
        not use_per_clip_reframe
        and aspect_ratio == "9:16"
        and crop_mode != "blur"
        and use_sfx
        and len(valid_pairs) > 1
    )
    if use_per_clip_reframe:
        if progress_cb:
            label = "Трекинг лиц спикера (Smart Reframe)..." if crop_mode == "smart" else "Поиск спикеров для Split-Screen..."
            progress_cb(50, label)
        per_clip_tracks = analyze_clips_face_tracks(
            [src for _, src in valid_pairs],
            sample_fps=2.4,
        )

    encoder_name, encoder_args = _resolve_encoder_args(ffmpeg_exe, encoder_mode=encoder_mode)
    if meta_out is not None:
        meta_out["encoder_used"] = encoder_name

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path: Optional[Path] = None
    filter_script_path: Optional[Path] = None
    sat_vid_path: Optional[Path] = None
    sat_aud_path: Optional[Path] = None
    sfx_aud_path: Optional[Path] = None
    top_hook_text = short_title if (uniq_on and uniq.top_hook_banner) else None

    use_music = bool(music_path and music_path.exists())
    use_watermark = bool(watermark_path and watermark_path.exists())

    try:
        if use_satisfying and resolved_sat_mode is not None:
            sat_vid_candidate = output_path.with_suffix(".sat.mp4")
            sat_aud_candidate = output_path.with_suffix(".sat.wav") if uniq.satisfying_audio else None
            # Render physics at fast crisp 640x(568|484) (2.8x fewer pixels), upscaled cleanly in FFmpeg C
            sat_render_w = 640
            sat_render_h = (int(round(bot_h * (sat_render_w / 1080.0))) // 2) * 2
            resolved_sat_mode, sat_vid_path, sat_aud_path = generate_satisfying_media(
                mode=resolved_sat_mode,
                width=sat_render_w,
                height=sat_render_h,
                duration=output_duration + 0.15,
                video_out=sat_vid_candidate,
                audio_out=sat_aud_candidate,
                fps=30,
                ffmpeg_exe=ffmpeg_exe,
                encoder_args=None,
                progress_cb=progress_cb,
                cancel_key=cancel_key,
            )
            if meta_out is not None:
                meta_out["satisfying_mode_used"] = resolved_sat_mode
                meta_out["split_top_h"] = top_h  # the video panel; the animation is below it

        if use_sfx:
            cut_times: list[float] = []
            if len(valid_clips) > 1:
                acc = 0.0
                for c in valid_clips[:-1]:
                    acc += max(0.3, float(c.end) - float(c.start)) / speed
                    if acc < output_duration - 0.15:
                        cut_times.append(acc)
            if cut_times or top_hook_text:
                sfx_aud_path = generate_transition_sfx_wav(
                    out_path=output_path.with_suffix(".sfx.wav"),
                    total_duration=output_duration + 0.1,
                    cut_times=cut_times,
                    include_hook_pop=bool(top_hook_text),
                )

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
                subtitle_scale=subtitle_scale,
                subtitle_font=subtitle_font,
                subtitle_accent_color=subtitle_accent_color,
                subtitle_animation=subtitle_animation,
                subtitle_smart_highlight=subtitle_smart_highlight,
                subtitle_auto_emoji=subtitle_auto_emoji,
                speed=speed,
                top_hook_text=top_hook_text,
                hook_banner_duration=float(uniq.hook_banner_duration),
                final_duration=output_duration,
            )

        cmd: list[str] = [ffmpeg_exe, "-y", "-hide_banner"]

        for _, (media_path, local_start, local_end) in valid_pairs:
            dur = round(max(0.3, local_end - local_start), 3)
            cmd.extend(["-ss", f"{max(0.0, local_start):.3f}", "-t", f"{dur:.3f}", "-i", str(media_path)])

        next_input_idx = len(valid_pairs)
        music_idx: Optional[int] = None
        if use_music and music_path is not None:
            music_idx = next_input_idx
            cmd.extend(["-stream_loop", "-1", "-i", str(music_path)])
            next_input_idx += 1

        wm_idx: Optional[int] = None
        if use_watermark and watermark_path is not None:
            wm_idx = next_input_idx
            cmd.extend(["-i", str(watermark_path)])
            next_input_idx += 1

        sat_v_idx: Optional[int] = None
        if use_satisfying and sat_vid_path is not None and sat_vid_path.exists():
            sat_v_idx = next_input_idx
            cmd.extend(["-i", str(sat_vid_path)])
            next_input_idx += 1

        sat_a_idx: Optional[int] = None
        if use_satisfying and sat_aud_path is not None and sat_aud_path.exists():
            sat_a_idx = next_input_idx
            cmd.extend(["-i", str(sat_aud_path)])
            next_input_idx += 1

        sfx_idx: Optional[int] = None
        if sfx_aud_path is not None and sfx_aud_path.exists():
            sfx_idx = next_input_idx
            cmd.extend(["-i", str(sfx_aud_path)])
            next_input_idx += 1

        filter_parts: list[str] = []
        concat_inputs: list[str] = []
        n = len(valid_pairs)

        for idx, (_, (_, local_start, local_end)) in enumerate(valid_pairs):
            clip_dur = max(0.3, local_end - local_start)
            do_cut_punch = bool(use_sfx and idx > 0 and clip_dur >= 0.55 and (use_per_clip_reframe or use_per_clip_crop))
            clip_out_lbl = f"vp{idx}" if do_cut_punch else f"v{idx}"

            if use_per_clip_reframe:
                track = per_clip_tracks[idx] or {}
                base_tag = f"vb{idx}"
                filter_parts.append(f"[{idx}:v]fps=30,setpts=PTS-STARTPTS[{base_tag}]")
                if crop_mode == "split" and not use_satisfying:
                    filter_parts.append(
                        build_split_screen_filter(
                            in_label=base_tag,
                            out_label=clip_out_lbl,
                            left_center=track.get("left_center", (0.25, 0.42)),
                            right_center=track.get("right_center", (0.75, 0.42)),
                            uid=str(idx),
                        )
                    )
                else:
                    src_w = float(track.get("src_w") or 1920)
                    src_h = float(track.get("src_h") or 1080)
                    if (src_w / max(1.0, src_h)) > (vid_w / max(1.0, vid_h) + 0.04):
                        x_expr = build_smart_crop_x_expr(track.get("keyframes") or [(0.0, 0.5)])
                        filter_parts.append(
                            f"[{base_tag}]scale={vid_w}:{vid_h}:force_original_aspect_ratio=increase,"
                            f"crop={vid_w}:{vid_h}:x='{x_expr}':y='clip(0.38*ih-oh/2,0,ih-oh)',setsar=1[{clip_out_lbl}]"
                        )
                    else:
                        filter_parts.append(
                            f"[{base_tag}]scale={vid_w}:{vid_h}:force_original_aspect_ratio=increase,"
                            f"crop={vid_w}:{vid_h}:x='(iw-ow)/2':y='clip(0.38*ih-oh/2,0,ih-oh)',setsar=1[{clip_out_lbl}]"
                        )
            elif use_per_clip_crop:
                filter_parts.append(
                    f"[{idx}:v]fps=30,setpts=PTS-STARTPTS,"
                    f"scale={vid_w}:{vid_h}:force_original_aspect_ratio=increase,"
                    f"crop={vid_w}:{vid_h}:x='(iw-ow)/2':y='clip(0.38*ih-oh/2,0,ih-oh)',setsar=1,format=yuv420p[{clip_out_lbl}]"
                )
            else:
                filter_parts.append(f"[{idx}:v]fps=30,setpts=PTS-STARTPTS,setsar=1,format=yuv420p[{clip_out_lbl}]")

            if do_cut_punch:
                # 150ms (5-frame) studio micro-zoom punch (1.065x -> 1.00x) with 0ms subtitle drift
                filter_parts.append(
                    f"[{clip_out_lbl}]split=2[za{idx}][zb{idx}];"
                    f"[za{idx}]trim=0:0.167,setpts=PTS-STARTPTS,"
                    f"zoompan=z='max(1,1.065-0.013*on)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={vid_w}x{vid_h}:fps=30,setsar=1[zpa{idx}];"
                    f"[zb{idx}]trim=0.167,setpts=PTS-STARTPTS[zpb{idx}];"
                    f"[zpa{idx}][zpb{idx}]concat=n=2:v=1:a=0,fps=30,setsar=1[v{idx}]"
                )

            if has_audio:
                a_chain = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS"
                if audio_crossfade and n > 1 and clip_dur >= 0.4:
                    fade_d = min(0.035, clip_dur * 0.15)
                    fade_out_st = max(0.0, clip_dur - fade_d)
                    a_chain += f",afade=t=in:st=0:d={fade_d:.3f},afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}"
                filter_parts.append(f"[{idx}:a]{a_chain}[a{idx}]")
                concat_inputs.append(f"[v{idx}][a{idx}]")
            else:
                concat_inputs.append(f"[v{idx}]")

        if has_audio:
            filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[catv][cata]")
        else:
            filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=0[catv]")

        target_w, target_h = (1080, 1920) if aspect_ratio == "9:16" else (1920, 1080)

        # 1) Format aspect ratio (or top panel when split-screen satisfying physics is active)
        if use_per_clip_reframe or use_per_clip_crop:
            cur_v = "catv"
        elif aspect_ratio == "9:16":
            if crop_mode == "blur":
                # Fast downscaled ambient blur (36x fewer pixels blurred -> identical silky look, 2-4x faster!)
                bw = 180
                bh = max(90, (int(round(vid_h * (bw / float(vid_w)))) // 2) * 2)
                filter_parts.append(
                    f"[catv]split=2[bg][fg];"
                    f"[bg]scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh},gblur=sigma=5,eq=brightness=-0.12,scale={vid_w}:{vid_h}:flags=bilinear[bgb];"
                    f"[fg]scale={vid_w}:{vid_h}:force_original_aspect_ratio=decrease[fgf];"
                    f"[bgb][fgf]overlay=(W-w)/2:(H-h)/2,setsar=1[fmtv]"
                )
            else:
                filter_parts.append(
                    f"[catv]scale={vid_w}:{vid_h}:force_original_aspect_ratio=increase,"
                    f"crop={vid_w}:{vid_h}:x='(iw-ow)/2':y='clip(0.38*ih-oh/2,0,ih-oh)',setsar=1[fmtv]"
                )
            cur_v = "fmtv"
        else:
            filter_parts.append(
                "[catv]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:black,setsar=1[fmtv]"
            )
            cur_v = "fmtv"

        cur_a = "cata"

        # 2) Video & audio uniqualization chain (applied to main video before bottom satisfying panel stack)
        if uniq_on:
            v_ops: list[str] = []
            if uniq.mirror_flip:
                v_ops.append("hflip")
            if uniq.zoom_crop:
                zoom_factor = 1.09 if uniq.preset == "strong" else 1.06
                zw = int(round(vid_w * zoom_factor)) // 2 * 2
                zh = int(round(vid_h * zoom_factor)) // 2 * 2
                v_ops.append(f"scale={zw}:{zh},crop={vid_w}:{vid_h},setsar=1")
            if uniq.color_grade:
                if uniq.preset == "strong":
                    v_ops.append("eq=contrast=1.09:saturation=1.18:brightness=0.025,hue=h=5,unsharp=5:5:0.55:5:5:0.0")
                else:
                    v_ops.append("eq=contrast=1.05:saturation=1.12:brightness=0.015,hue=h=3,unsharp=5:5:0.35:5:5:0.0")
            if abs(speed - 1.0) > 0.005:
                v_ops.append(f"setpts=PTS/{speed:.4f},fps=30")
            if uniq.ken_burns:
                # Smooth subtle dynamic zoom from 1.00x to 1.07x across output frames
                total_frames = max(30, int(round(final_duration * 30)))
                step_z = 0.07 / total_frames
                v_ops.append(
                    f"zoompan=z='min(1+{step_z:.6f}*on,1.07)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={vid_w}x{vid_h}:fps=30,setsar=1"
                )

            if v_ops:
                filter_parts.append(f"[{cur_v}]{','.join(v_ops)}[uniqv]")
                cur_v = "uniqv"

            if has_audio:
                a_ops: list[str] = []
                if uniq.audio_pitch:
                    pitch = 1.035 if uniq.preset == "strong" else 1.025
                    a_ops.append(f"asetrate=48000*{pitch:.4f}")
                    a_ops.append("aresample=48000")
                    combined_tempo = max(0.5, min(2.0, speed / pitch))
                    a_ops.append(f"atempo={combined_tempo:.4f}")
                    a_ops.append("highpass=f=75")
                    a_ops.append("equalizer=f=3200:t=q:w=1.2:g=2.2")
                    a_ops.append("alimiter=limit=0.95:level=disabled")  # auto-level would push peaks back to 0 dBFS
                elif abs(speed - 1.0) > 0.005:
                    a_ops.append(f"atempo={speed:.4f}")

                if a_ops:
                    filter_parts.append(f"[{cur_a}]{','.join(a_ops)}[uniqa]")
                    cur_a = "uniqa"

        # 2a) Seamless Loop mode: wrap last 0.35s smoothly into opening 0.35s so end==start on replay
        if use_seamless_loop:
            filter_parts.append(
                f"[{cur_v}]fps=30,format=yuv420p,setsar=1,tpad=stop_mode=clone:stop_duration=0.45,split=3[lp_tail][lp_head][lp_body];"
                f"[lp_tail]trim=start={output_duration:.3f}:duration={loop_fade:.3f},setpts=PTS-STARTPTS[lpt];"
                f"[lp_head]trim=start=0:duration={loop_fade:.3f},setpts=PTS-STARTPTS[lph];"
                f"[lp_body]trim=start={loop_fade:.3f}:end={output_duration:.3f},setpts=PTS-STARTPTS[lpb];"
                f"[lph][lpt]blend=all_expr='A*min(1,T/{loop_fade:.3f})+B*(1-min(1,T/{loop_fade:.3f}))':shortest=1[lpmix];"
                f"[lpmix][lpb]concat=n=2:v=1:a=0,fps=30,setsar=1[loopv]"
            )
            cur_v = "loopv"
            if has_audio:
                filter_parts.append(
                    f"[{cur_a}]asplit=3[la_tail][la_head][la_body];"
                    f"[la_tail]atrim=start={output_duration:.3f}:duration={loop_fade:.3f},asetpts=PTS-STARTPTS,afade=t=out:st=0:d={loop_fade:.3f}[lat];"
                    f"[la_head]atrim=start=0:duration={loop_fade:.3f},asetpts=PTS-STARTPTS,afade=t=in:st=0:d={loop_fade:.3f}[lah];"
                    f"[la_body]atrim=start={loop_fade:.3f}:end={output_duration:.3f},asetpts=PTS-STARTPTS[lab];"
                    f"[lah][lat]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[lamix];"
                    f"[lamix][lab]concat=n=2:v=0:a=1[loopa]"
                )
                cur_a = "loopa"

        # 2b) Stack procedural satisfying physics animation below main video (9:16 split-screen)
        if sat_v_idx is not None:
            filter_parts.append(
                f"[{cur_v}]trim=0:{output_duration:.3f},setpts=PTS-STARTPTS,fps=30,scale=1080:{top_h},setsar=1[topv]"
            )
            filter_parts.append(
                f"[{sat_v_idx}:v]trim=0:{output_duration:.3f},setpts=PTS-STARTPTS,fps=30,scale=1080:{bot_h}:flags=fast_bilinear,setsar=1[satv]"
            )
            filter_parts.append(
                f"[topv][satv]vstack=inputs=2,"
                f"drawbox=x=0:y={top_h - 3}:w=1080:h=6:color=#0b0c16@0.95:t=fill,"
                f"drawbox=x=0:y={top_h - 1}:w=1080:h=2:color=#7c5cff@0.95:t=fill,"
                f"setsar=1[stkv]"
            )
            cur_v = "stkv"

        # 2c) Top progress bar (over full 1080x1920 / 1920x1080 frame)
        if uniq_on and uniq.progress_bar:
            bar_h = 12 if aspect_ratio == "9:16" else 10
            dur_str = f"{max(0.5, output_duration):.3f}"
            filter_parts.append(f"color=c=#ff3b5c:s={target_w}x{bar_h}:r=30:d={dur_str}[pbar]")
            filter_parts.append(
                f"[{cur_v}][pbar]overlay=x='-w+(t/{dur_str})*w':y=0:shortest=1[progv]"
            )
            cur_v = "progv"

        # 3) Background music mixing with optional auto-ducking (sidechaincompress)
        if music_idx is not None:
            fade_out_d = min(1.2, max(0.2, output_duration * 0.25))
            fade_out_st = max(0.0, output_duration - fade_out_d)
            filter_parts.append(
                f"[{music_idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"atrim=0:{output_duration:.3f},asetpts=PTS-STARTPTS,"
                f"volume={music_volume_db:.1f}dB,"
                f"afade=t=in:st=0:d=0.45,afade=t=out:st={fade_out_st:.3f}:d={fade_out_d:.3f}[bgm]"
            )
            if has_audio:
                if music_ducking:
                    filter_parts.append(f"[{cur_a}]asplit=2[spmix][spsc]")
                    filter_parts.append(
                        "[bgm][spsc]sidechaincompress=threshold=0.025:ratio=6:attack=40:release=320[bgmduck]"
                    )
                    filter_parts.append("[spmix][bgmduck]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[mixa]")
                else:
                    filter_parts.append(f"[{cur_a}][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[mixa]")
                cur_a = "mixa"
            else:
                cur_a = "bgm"
                has_audio = True

        # 3b) Satisfying physics musical sound effects mix
        if sat_a_idx is not None:
            sat_db = max(-36.0, min(-6.0, float(uniq.satisfying_audio_db)))
            filter_parts.append(
                f"[{sat_a_idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"atrim=0:{output_duration:.3f},asetpts=PTS-STARTPTS,volume={sat_db:.1f}dB[sata]"
            )
            if has_audio:
                filter_parts.append(
                    f"[{cur_a}][sata]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[satmixa]"
                )
                cur_a = "satmixa"
            else:
                cur_a = "sata"
                has_audio = True

        # 3c) Studio transition SFX (Whoosh / Hook Pop) mix
        if sfx_idx is not None:
            filter_parts.append(
                f"[{sfx_idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"atrim=0:{output_duration:.3f},asetpts=PTS-STARTPTS,volume=-11.5dB[sfxa]"
            )
            if has_audio:
                filter_parts.append(
                    f"[{cur_a}][sfxa]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[sfxmixa]"
                )
                cur_a = "sfxmixa"
            else:
                cur_a = "sfxa"
                has_audio = True

        # 4) Standard -14 LUFS loudness normalization for Shorts/Reels/TikTok
        if loudnorm and has_audio:
            filter_parts.append(f"[{cur_a}]loudnorm=I=-14:TP=-1.5:LRA=11[norma]")
            cur_a = "norma"
        elif has_audio:
            # Mixing music/SFX can push peaks over 0 dBFS -> audible crackle after AAC; keep them at about -1 dBFS
            filter_parts.append(f"[{cur_a}]alimiter=limit=0.89:level=disabled[lima]")
            cur_a = "lima"

        # 5) Channel Watermark / Logo (PNG) overlay
        if wm_idx is not None:
            wm_w = max(64, int(round(target_w * max(0.06, min(0.35, watermark_scale)))))
            wm_alpha = max(0.15, min(1.0, float(watermark_opacity)))
            coords = _watermark_overlay_coords(watermark_position, aspect_ratio)
            filter_parts.append(
                f"[{wm_idx}:v]scale={wm_w}:-1,format=rgba,colorchannelmixer=aa={wm_alpha:.2f}[wm]"
            )
            filter_parts.append(f"[{cur_v}][wm]overlay={coords}[wmv]")
            cur_v = "wmv"

        # 6) Burn ASS captions & optional top hook banner
        if ass_path and ass_path.exists():
            esc_ass = _escape_ffmpeg_filter_path(ass_path)
            filter_parts.append(f"[{cur_v}]ass='{esc_ass}'[subv]")
            cur_v = "subv"

        # Tag the picture as BT.709 (FFmpeg 7+ takes colour info from the frames, not from encoder options)
        filter_parts.append(f"[{cur_v}]{SETPARAMS_BT709}[vtag]")
        cur_v = "vtag"
        filter_complex = ";".join(filter_parts)
        filter_script_path = output_path.with_suffix(".ffscript")
        filter_script_path.write_text(filter_complex, encoding="utf-8")

        base_cmd = list(cmd)
        base_cmd.extend([*filter_script_args(ffmpeg_exe, filter_script_path), "-map", f"[{cur_v}]"])
        if has_audio:
            base_cmd.extend(["-map", f"[{cur_a}]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"])
        else:
            base_cmd.append("-an")

        if uniq_on and uniq.strip_metadata:
            base_cmd.extend(["-map_metadata", "-1", "-map_chapters", "-1"])

        # Try chosen encoder (GPU if available); automatically fallback to CPU libx264 if GPU encoder fails at runtime
        attempts: list[tuple[str, list[str]]] = [(encoder_name, encoder_args)]
        if encoder_name != "libx264":
            attempts.append(
                ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p"])
            )

        time_re = re.compile(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)")
        last_tail = ""

        for attempt_idx, (enc_name, enc_args) in enumerate(attempts):
            run_cmd = [
                base_cmd[0],
                "-nostdin",
                *base_cmd[1:],
                *enc_args,
                "-movflags",
                "+faststart",
                str(output_path),
            ]
            if meta_out is not None:
                meta_out["encoder_used"] = enc_name

            encode_start_pct = 65 if use_satisfying else 54
            encode_span = 97 - encode_start_pct

            if progress_cb:
                enc_tag = f"GPU {enc_name}" if enc_name != "libx264" else "CPU libx264"
                if attempt_idx > 0:
                    progress_cb(encode_start_pct, f"Переключение на {enc_tag}...")
                else:
                    progress_cb(encode_start_pct, f"Кодирование видео ({enc_tag})...")

            if cancel_key and CANCEL_REGISTRY.is_cancelled(cancel_key):
                raise JobCancelledError("Рендер отменён пользователем.")

            proc = subprocess.Popen(
                run_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            CANCEL_REGISTRY.register_process(cancel_key, proc)

            # Watchdog prevents FFmpeg from ever hanging indefinitely or ignoring cancellation
            watch_stop = threading.Event()
            max_total_s = max(180.0, output_duration * 6.0 + 90.0)
            stall_limit_s = 90.0
            watch_state = {
                "start": time.monotonic(),
                "last_io": time.monotonic(),
                "killed_reason": None,
                "cancelled": False,
            }

            def _ffmpeg_watchdog() -> None:
                while not watch_stop.wait(0.6):
                    if proc.poll() is not None:
                        return
                    if cancel_key and CANCEL_REGISTRY.is_cancelled(cancel_key):
                        watch_state["cancelled"] = True
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        return
                    now = time.monotonic()
                    if now - watch_state["last_io"] > stall_limit_s:
                        watch_state["killed_reason"] = f"FFmpeg перестал отвечать более {int(stall_limit_s)}с"
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        return
                    if now - watch_state["start"] > max_total_s:
                        watch_state["killed_reason"] = f"Превышен лимит времени рендера ({int(max_total_s)}с)"
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        return

            wd_thread = threading.Thread(target=_ffmpeg_watchdog, daemon=True)
            wd_thread.start()

            stderr_tail: list[str] = []
            try:
                assert proc.stderr is not None
                for line in proc.stderr:
                    watch_state["last_io"] = time.monotonic()
                    stderr_tail.append(line.rstrip())
                    if len(stderr_tail) > 40:
                        stderr_tail.pop(0)
                    m = time_re.search(line)
                    if m and progress_cb and output_duration > 0:
                        cur_s = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
                        frac = min(1.0, max(0.0, cur_s / output_duration))
                        pct = int(encode_start_pct + frac * encode_span)
                        if use_satisfying:
                            stage_label = "Склейка Split-Screen + физика..."
                        elif uniq_on and ass_path:
                            stage_label = "Уникализация + субтитры..."
                        elif ass_path:
                            stage_label = "Наложение субтитров..."
                        else:
                            stage_label = "Склейка и рендер видео..."
                        progress_cb(pct, f"{stage_label} ({int(frac * 100)}%)")

                ret = proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
                ret = -1
                stderr_tail.append("FFmpeg завершён принудительно по таймауту.")
            finally:
                watch_stop.set()
                CANCEL_REGISTRY.unregister_process(cancel_key, proc)
                if proc.poll() is None:
                    try:
                        proc.kill()
                        proc.wait(timeout=3)
                    except Exception:
                        pass

            if watch_state["cancelled"] or (cancel_key and CANCEL_REGISTRY.is_cancelled(cancel_key)):
                try:
                    output_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise JobCancelledError("Рендер отменён пользователем.")

            if watch_state["killed_reason"]:
                stderr_tail.append(watch_state["killed_reason"])

            if ret == 0 and output_path.exists() and output_path.stat().st_size > 1000:
                return round(output_duration, 2)
            last_tail = "\n".join(stderr_tail[-12:])

        raise RuntimeError(f"Ошибка FFmpeg при рендере:\n{last_tail}")
    finally:
        for tmp_f in (ass_path, filter_script_path, sat_vid_path, sat_aud_path, sfx_aud_path):
            if tmp_f and tmp_f.exists():
                try:
                    tmp_f.unlink()
                except OSError:
                    pass
