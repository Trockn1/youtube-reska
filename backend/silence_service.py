from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .models import HeatmapPoint, RenderClipInput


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


def detect_audio_energy_peaks(
    ffmpeg_exe: str,
    media_path: Path,
    duration: float,
    window_sec: float = 2.0,
) -> list[HeatmapPoint]:
    """
    Fast single-pass audio-energy peak detector (8 kHz mono PCM via FFmpeg + NumPy RMS/spike scoring).
    Produces normalized HeatmapPoint(0..1) so videos WITHOUT YouTube captions or YouTube Heatmap
    still surface their most emotional / energetic moments (laughter, shouts, climax).
    """
    if duration <= 3.0 or not media_path.exists():
        return []
    try:
        import numpy as np
    except Exception:
        return []

    sr = 8000
    # Cap scan to first 2 hours so memory stays bounded (< 115 MB raw PCM)
    scan_dur = min(float(duration), 7200.0)
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-vn",
        "-t",
        f"{scan_dur:.2f}",
        "-i",
        str(media_path),
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=40,
        )
    except Exception:
        return []

    raw = proc.stdout or b""
    if proc.returncode != 0 or len(raw) < sr * 2:
        return []

    samples = np.frombuffer(raw[: (len(raw) // 2) * 2], dtype=np.int16).astype(np.float32) / 32768.0
    win_samples = max(sr // 2, int(round(sr * max(1.0, window_sec))))
    n_wins = len(samples) // win_samples
    if n_wins < 2:
        return []

    frames = samples[: n_wins * win_samples].reshape(n_wins, win_samples)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    # Peak excitement = loud RMS + positive jump over local moving baseline (catches laughs/shouts/drops)
    k = min(9, max(3, n_wins // 8))
    kernel = np.ones(k, dtype=np.float32) / float(k)
    baseline = np.convolve(rms, kernel, mode="same")
    spike = np.maximum(0.0, rms - baseline * 0.85)
    energy = rms * 0.65 + spike * 0.85

    p10 = float(np.percentile(energy, 10))
    p98 = float(np.percentile(energy, 98))
    span = max(1e-5, p98 - p10)
    norm = np.clip((energy - p10) / span, 0.0, 1.0)

    points: list[HeatmapPoint] = []
    actual_win = float(win_samples) / float(sr)
    for idx in range(n_wins):
        s_t = round(idx * actual_win, 2)
        e_t = round(min(scan_dur, (idx + 1) * actual_win), 2)
        if e_t > s_t + 0.2:
            points.append(HeatmapPoint(start_time=s_t, end_time=e_t, value=round(float(norm[idx]), 4)))
    return points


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
