from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .models import RenderClipInput


_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")


def detect_speech_intervals(
    ffmpeg_exe: str,
    media_path: Path,
    start: float,
    end: float,
    noise_db: float = -32.0,
    min_silence_sec: float = 0.55,
    pad_sec: float = 0.12,
) -> list[tuple[float, float]]:
    """
    Detect non-silent speech intervals within [start, end] of `media_path` using FFmpeg silencedetect.
    Returns list of (local_start, local_end) kept intervals. Falls back to [(start, end)] if
    audio has no speech or silence removal would discard too much content.
    """
    dur = max(0.0, float(end) - float(start))
    if dur < 1.2:
        return [(start, end)]

    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(media_path),
        "-af",
        f"silencedetect=noise={noise_db:.1f}dB:d={min_silence_sec:.2f}",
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
            timeout=30,
        )
    except Exception:
        return [(start, end)]

    stderr = proc.stderr or ""
    silences: list[tuple[float, float]] = []
    cur_start: float | None = None

    for line in stderr.splitlines():
        m_s = _SILENCE_START_RE.search(line)
        if m_s:
            cur_start = float(m_s.group(1))
            continue
        m_e = _SILENCE_END_RE.search(line)
        if m_e:
            s_end = float(m_e.group(1))
            s_start = cur_start if cur_start is not None else 0.0
            silences.append((max(0.0, s_start), min(dur, s_end)))
            cur_start = None

    if cur_start is not None:
        silences.append((max(0.0, cur_start), dur))

    if not silences:
        return [(start, end)]

    # Invert silences into speech intervals (relative to clip start)
    speech: list[tuple[float, float]] = []
    cursor = 0.0
    for s_start, s_end in sorted(silences):
        if s_start > cursor:
            speech.append((cursor, s_start))
        cursor = max(cursor, s_end)
    if cursor < dur:
        speech.append((cursor, dur))

    if not speech:
        return [(start, end)]

    # Add breathing padding and merge intervals closer than 0.24s
    padded: list[tuple[float, float]] = []
    for sp_s, sp_e in speech:
        ps = max(0.0, sp_s - pad_sec)
        pe = min(dur, sp_e + pad_sec)
        if padded and ps <= padded[-1][1] + 0.24:
            padded[-1] = (padded[-1][0], max(padded[-1][1], pe))
        else:
            padded.append((ps, pe))

    # Filter tiny blips < 0.35s
    kept = [(round(start + s, 3), round(start + e, 3)) for s, e in padded if (e - s) >= 0.35]
    if not kept:
        return [(start, end)]

    # Safety guard: if < 22% of audio was kept (e.g., quiet music / ambient video), keep original
    kept_total = sum(e - s for s, e in kept)
    if kept_total < dur * 0.22:
        return [(start, end)]

    return kept


def apply_silence_removal(
    ffmpeg_exe: str,
    valid_pairs: list[tuple[RenderClipInput, tuple[Path, float, float]]],
    noise_db: float = -32.0,
    min_silence_sec: float = 0.55,
    pad_sec: float = 0.12,
    max_total_segments: int = 36,
) -> list[tuple[RenderClipInput, tuple[Path, float, float]]]:
    """
    Split each clip into non-silent speech sub-clips while keeping original-timeline
    RenderClipInput coordinates 100% aligned for ASS subtitle rendering.
    """
    expanded: list[tuple[RenderClipInput, tuple[Path, float, float]]] = []

    for clip, (media_path, local_start, local_end) in valid_pairs:
        sub_intervals = detect_speech_intervals(
            ffmpeg_exe=ffmpeg_exe,
            media_path=media_path,
            start=local_start,
            end=local_end,
            noise_db=noise_db,
            min_silence_sec=min_silence_sec,
            pad_sec=pad_sec,
        )
        for ls, le in sub_intervals:
            delta_s = ls - local_start
            delta_e = le - local_start
            orig_s = round(float(clip.start) + delta_s, 3)
            orig_e = round(float(clip.start) + delta_e, 3)
            if orig_e - orig_s < 0.3:
                continue
            sub_clip = RenderClipInput(start=orig_s, end=orig_e, title=clip.title)
            expanded.append((sub_clip, (media_path, ls, le)))

    if not expanded:
        return valid_pairs

    # Cap total sub-segments by merging smallest gaps on identical media if needed
    while len(expanded) > max_total_segments:
        best_idx = -1
        best_gap = 1e9
        for i in range(len(expanded) - 1):
            c1, (m1, ls1, le1) = expanded[i]
            c2, (m2, ls2, le2) = expanded[i + 1]
            if m1 == m2 and ls2 >= le1:
                gap = ls2 - le1
                if gap < best_gap:
                    best_gap = gap
                    best_idx = i
        if best_idx < 0:
            break
        c1, (m1, ls1, _) = expanded[best_idx]
        c2, (_, _, le2) = expanded[best_idx + 1]
        merged = (
            RenderClipInput(start=c1.start, end=c2.end, title=c1.title),
            (m1, ls1, le2),
        )
        expanded[best_idx : best_idx + 2] = [merged]

    return expanded
