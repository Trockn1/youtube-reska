from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Optional

import numpy as np


def _synth_whoosh(sr: int = 48000, duration: float = 0.24, seed: int = 1) -> np.ndarray:
    """
    Synthesize a sleek CapCut/Shorts-style cinematic transition whoosh + warm sub thump
    (stereo float32 array shaped (N, 2)).
    """
    n = max(1, int(sr * duration))
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float64)
    u = t / max(1e-6, duration)

    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)

    # Smooth low-pass moving average for warm airy swoosh body
    win_soft = max(3, int(sr / 1800))
    kernel_soft = np.hanning(win_soft)
    kernel_soft /= np.sum(kernel_soft)
    airy = np.convolve(noise, kernel_soft, mode="same")

    # Sweeping tonal breath carrier (220 Hz -> 980 Hz -> 260 Hz)
    freq_env = 220.0 + 760.0 * np.sin(math.pi * u) ** 1.4
    phase = 2.0 * math.pi * np.cumsum(freq_env) / sr
    sweep_tone = np.sin(phase) * 0.26

    # Soft punchy sub-bass thump right around peak (u ~ 0.38)
    sub_u = np.clip((u - 0.18) / 0.65, 0.0, 1.0)
    sub_env = np.sin(math.pi * sub_u) * np.exp(-sub_u * 4.5) * (u >= 0.18)
    sub_freq = 128.0 - 74.0 * sub_u
    sub_phase = 2.0 * math.pi * np.cumsum(sub_freq) / sr
    sub = np.sin(sub_phase) * sub_env * 0.42

    # Overall asymmetric swoosh envelope peaking near 40%
    env = (np.sin(math.pi * u) ** 1.35) * np.exp(-1.2 * np.maximum(0.0, u - 0.42))
    mono = (airy * 0.58 + sweep_tone) * env + sub

    # Subtle left-to-right stereo sweep
    pan = -0.32 + 0.64 * u
    left = mono * np.sqrt(0.5 * (1.0 - pan))
    right = mono * np.sqrt(0.5 * (1.0 + pan))
    return np.stack([left, right], axis=1).astype(np.float32)


def _synth_hook_riser_pop(sr: int = 48000, duration: float = 0.32) -> np.ndarray:
    """
    Crisp opening hook banner sound: subtle quick shimmer + tactile pop at t ~ 0.09s.
    """
    n = max(1, int(sr * duration))
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float64)
    u = t / max(1e-6, duration)

    # Quick bright chord shimmer (C5 + G5 + C6 gentle rise)
    shimmer = (
        0.24 * np.sin(2.0 * math.pi * (523.25 * (0.94 + 0.06 * u)) * t)
        + 0.18 * np.sin(2.0 * math.pi * (783.99 * (0.95 + 0.05 * u)) * t)
        + 0.12 * np.sin(2.0 * math.pi * 1046.50 * t)
    )
    shimmer_env = np.minimum(1.0, t / 0.04) * np.exp(-t * 9.5)

    # Tactile pop transient at t = 0.05s
    tp = np.maximum(0.0, t - 0.045)
    pop_mask = (t >= 0.045).astype(np.float64)
    pop_freq = 440.0 + 380.0 * np.exp(-tp * 55.0)
    pop_phase = 2.0 * math.pi * np.cumsum(pop_freq) / sr
    pop = np.sin(pop_phase) * np.exp(-tp * 42.0) * pop_mask * 0.48

    mono = shimmer * shimmer_env + pop
    return np.stack([mono, mono * 0.96], axis=1).astype(np.float32)


def generate_transition_sfx_wav(
    out_path: Path,
    total_duration: float,
    cut_times: list[float],
    include_hook_pop: bool = True,
    sr: int = 48000,
) -> Optional[Path]:
    """
    Synthesize a 48kHz stereo WAV containing opening hook pop and soft whoosh/punch
    transitions precisely aligned to clip cut boundaries.
    """
    valid_cuts = [float(ct) for ct in cut_times if 0.15 < float(ct) < max(0.2, total_duration - 0.15)]
    if not include_hook_pop and not valid_cuts:
        return None

    total_samples = max(sr // 2, int(math.ceil(total_duration * sr)))
    buf = np.zeros((total_samples, 2), dtype=np.float32)

    if include_hook_pop:
        hook_sfx = _synth_hook_riser_pop(sr=sr)
        start_i = int(0.015 * sr)
        end_i = min(total_samples, start_i + len(hook_sfx))
        if end_i > start_i:
            buf[start_i:end_i] += hook_sfx[: end_i - start_i] * 0.85

    for idx, ct in enumerate(valid_cuts):
        whoosh = _synth_whoosh(sr=sr, duration=0.24, seed=101 + idx * 17)
        # Center the peak (~40% of 0.24s = 0.096s) directly on the cut timestamp
        start_i = max(0, int((ct - 0.096) * sr))
        end_i = min(total_samples, start_i + len(whoosh))
        if end_i > start_i:
            buf[start_i:end_i] += whoosh[: end_i - start_i] * 0.9

    # Gentle soft limiter
    buf = np.tanh(buf * 1.15) * 0.86
    pcm = (np.clip(buf, -1.0, 1.0) * 32767.0).astype("<i2")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out_path
