"""
Audio events for the viral-moment engine: laughter, applause/cheering, screams/shouts and explosions/gunshots.

Uses Google's YAMNet (MobileNetV1 trained on AudioSet, 521 classes) in the ONNX build published by
Qualcomm AI Hub (https://huggingface.co/qualcomm/YamNet). The model (~14 MB) is downloaded once into
data/models/yamnet, verified by SHA-256 and run on the CPU with onnxruntime (about 10 s per hour of audio).

Features follow upstream yamnet/features.py: 16 kHz mono, 25 ms Hann frames every 10 ms, |FFT 512|,
64 HTK mel bands 125-7500 Hz, ln(mel + 0.001), patches of 96 frames every 48 frames (0.96 s / 0.48 s).
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import subprocess
import threading
import time
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np

MODEL_URL = (
    "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yamnet/"
    "releases/v0.68.0/yamnet-onnx-float.zip"
)
MODEL_ZIP_SHA256 = "c474976813fb7bd2ae433ba954c72804a2455fbbac91efdb73db9ea9a1cbc872"
MODEL_ZIP_MAX_BYTES = 64 * 1024 * 1024
_ZIP_MEMBERS = {
    "yamnet-onnx-float/yamnet_onnx/yamnet.onnx": "yamnet.onnx",
    "yamnet-onnx-float/yamnet_onnx/yamnet.data": "yamnet.data",
    "yamnet-onnx-float/labels.txt": "labels.txt",
}

# AudioSet class names grouped into the reactions that make a clip work
EVENT_NAMES: dict[str, list[str]] = {
    "laughter": ["Laughter", "Baby laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle"],
    "applause": ["Clapping", "Cheering", "Applause"],
    "scream": ["Shout", "Yell", "Children shouting", "Screaming"],
    "boom": ["Explosion", "Gunshot, gunfire", "Boom"],
}
# Raw YAMNet scores are not calibrated: (score at which the event starts to count, score of a clear event)
EVENT_RANGES: dict[str, tuple[float, float]] = {
    "laughter": (0.08, 0.40),
    "applause": (0.12, 0.50),
    "scream": (0.12, 0.50),
    "boom": (0.12, 0.50),
}

SR = 16000
WIN = 400
HOP = 160
NFFT = 512
NMEL = 64
PATCH = 96
PATCH_HOP = 48
PATCH_SAMPLES = HOP * (PATCH - 1) + WIN  # 15600 samples = 0.975 s
PATCH_STEP_SAMPLES = HOP * PATCH_HOP  # 7680 samples = 0.48 s

_LOCK = threading.Lock()
_STATE: dict = {"session": None, "input": None, "idx": None, "error": None, "failed_at": 0.0}


def is_enabled() -> bool:
    return os.environ.get("CLIPPULSE_AUDIO_EVENTS", "1").strip().lower() not in ("0", "false", "off", "no")


def models_dir() -> Path:
    env = os.environ.get("CLIPPULSE_MODELS_DIR", "").strip()
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "data" / "models"


def _model_paths() -> tuple[Path, Path, Path]:
    d = models_dir() / "yamnet"
    return d / "yamnet.onnx", d / "yamnet.data", d / "labels.txt"


def model_ready() -> bool:
    return all(p.exists() and p.stat().st_size > 0 for p in _model_paths())


def status() -> dict:
    return {
        "enabled": is_enabled(),
        "model_ready": model_ready(),
        "error": _STATE.get("error"),
    }


def ensure_model(timeout: float = 120.0) -> Optional[Path]:
    """Download + verify + unpack the model once. Returns the .onnx path or None (no network, etc.)."""
    onnx_path, data_path, labels_path = _model_paths()
    if model_ready():
        return onnx_path
    if time.time() - float(_STATE.get("failed_at") or 0.0) < 600:
        return None  # recent failure: don't stall every analysis on a dead network
    try:
        import httpx

        buf = io.BytesIO()
        digest = hashlib.sha256()
        with httpx.stream("GET", MODEL_URL, timeout=timeout, follow_redirects=True) as resp:
            resp.raise_for_status()
            for chunk in resp.iter_bytes(1 << 16):
                buf.write(chunk)
                digest.update(chunk)
                if buf.tell() > MODEL_ZIP_MAX_BYTES:
                    raise ValueError("архив модели больше ожидаемого")
        if digest.hexdigest() != MODEL_ZIP_SHA256:
            raise ValueError("контрольная сумма модели не совпала")
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(buf) as zf:
            for member, out_name in _ZIP_MEMBERS.items():
                target = onnx_path.parent / out_name
                tmp = target.with_name(out_name + ".part")
                tmp.write_bytes(zf.read(member))
                tmp.replace(target)
        _STATE["error"] = None
        return onnx_path
    except Exception as exc:  # network / disk / checksum
        _STATE["error"] = f"{type(exc).__name__}: {exc}"[:300]
        _STATE["failed_at"] = time.time()
        return None


def _get_session():
    with _LOCK:
        if _STATE["session"] is not None:
            return _STATE["session"], _STATE["input"], _STATE["idx"]
        onnx_path = ensure_model()
        if onnx_path is None:
            return None
        try:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
            so.log_severity_level = 3
            sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
            labels = [ln.strip() for ln in onnx_path.with_name("labels.txt").read_text(encoding="utf-8").splitlines()]
            idx = {k: [labels.index(n) for n in names if n in labels] for k, names in EVENT_NAMES.items()}
            if not idx.get("laughter"):
                raise ValueError("в модели нет класса Laughter")
        except Exception as exc:
            _STATE["error"] = f"{type(exc).__name__}: {exc}"[:300]
            _STATE["failed_at"] = time.time()
            return None
        _STATE.update(session=sess, input=sess.get_inputs()[0].name, idx=idx)
        return sess, _STATE["input"], idx


def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    return 1127.0 * np.log1p(f / 700.0)


def _mel_matrix() -> np.ndarray:
    """tf.signal.linear_to_mel_weight_matrix(64, 257, 16000, 125, 7500) in numpy."""
    n_bins = NFFT // 2 + 1
    lin = np.linspace(0.0, SR / 2.0, n_bins)[1:]
    spec_mel = _hz_to_mel(lin)[:, None]
    edges = np.linspace(_hz_to_mel(np.array(125.0)), _hz_to_mel(np.array(7500.0)), NMEL + 2)
    lower, center, upper = edges[:-2][None, :], edges[1:-1][None, :], edges[2:][None, :]
    w = np.maximum(0.0, np.minimum((spec_mel - lower) / (center - lower), (upper - spec_mel) / (upper - center)))
    return np.vstack([np.zeros((1, NMEL)), w]).astype(np.float32)


_MEL = _mel_matrix()
_WINDOW = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(WIN) / WIN)).astype(np.float32)  # periodic Hann


def log_mel_patches(samples: np.ndarray) -> np.ndarray:
    """float32 waveform at 16 kHz -> [n_patches, 96, 64] log-mel patches (complete patches only)."""
    x = np.asarray(samples, dtype=np.float32)
    if len(x) < PATCH_SAMPLES:
        return np.zeros((0, PATCH, NMEL), dtype=np.float32)
    m = 1 + (len(x) - PATCH_SAMPLES) // PATCH_STEP_SAMPLES
    n_frames = PATCH_HOP * (m - 1) + PATCH
    frames = np.lib.stride_tricks.sliding_window_view(x[: HOP * (n_frames - 1) + WIN], WIN)[::HOP][:n_frames]
    mag = np.abs(np.fft.rfft(frames * _WINDOW, n=NFFT, axis=1)).astype(np.float32)
    logmel = np.log(mag @ _MEL + 0.001).astype(np.float32)
    idx = np.arange(m)[:, None] * PATCH_HOP + np.arange(PATCH)[None, :]
    return logmel[idx]


def score_patches(patches: np.ndarray) -> Optional[dict[str, np.ndarray]]:
    """Per-patch max score of each event group (raw YAMNet sigmoid outputs)."""
    got = _get_session()
    if got is None:
        return None
    sess, inp, idx = got
    out = {k: np.zeros(len(patches), dtype=np.float32) for k in EVENT_NAMES}
    for i, p in enumerate(patches):
        logits = sess.run(None, {inp: p[None, None, :, :]})[0][0]
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))  # this export outputs logits
        for k, cls in idx.items():
            if cls:
                out[k][i] = float(np.max(scores[cls]))
    return out


def _to_grid(raw: dict[str, np.ndarray], n_bins: int, step: float) -> dict[str, np.ndarray]:
    """Patch scores -> 0..1 strengths on the engine's time grid (max over overlapping patches)."""
    grid: dict[str, np.ndarray] = {}
    for k, vals in raw.items():
        lo, hi = EVENT_RANGES.get(k, (0.12, 0.5))
        arr = np.zeros(n_bins, dtype=np.float32)
        hop_s = PATCH_STEP_SAMPLES / SR
        last = len(vals) - 1
        for i, v in enumerate(vals):
            if v <= lo:
                continue
            # Central 0.48 s of each 0.96 s patch: patches tile the timeline without smearing into neighbours
            t0 = 0.0 if i == 0 else i * hop_s + hop_s / 2
            t1 = i * hop_s + 1.5 * hop_s if i < last else i * hop_s + PATCH_SAMPLES / SR
            a = int(t0 / step)
            b = int(math.ceil(t1 / step))
            a, b = max(0, a), min(n_bins, max(a + 1, b))
            arr[a:b] = np.maximum(arr[a:b], v)
        grid[k] = np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    return grid


def detect_audio_events(
    ffmpeg_exe: str,
    media_path: Path,
    duration: float,
    n_bins: int,
    step: float = 0.5,
    cancel_event: Optional[threading.Event] = None,
    max_seconds: float = 4 * 3600.0,
) -> Optional[dict[str, np.ndarray]]:
    """Stream 16 kHz audio through YAMNet. Returns {'laughter','applause','scream','boom'} on the grid."""
    if not is_enabled() or duration <= 2.0 or not media_path.exists():
        return None
    if _get_session() is None:
        return None
    scan = min(float(duration), max_seconds)
    cmd = [
        ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-t", f"{scan:.2f}", "-i", str(media_path),
        "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1",
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=creationflags)
    done = threading.Event()
    timeout = 60.0 + scan / 6.0

    def _watchdog() -> None:
        waited = 0.0
        while not done.wait(0.5):
            waited += 0.5
            if waited >= timeout or (cancel_event is not None and cancel_event.is_set()):
                try:
                    proc.kill()
                except Exception:
                    pass
                return

    threading.Thread(target=_watchdog, daemon=True).start()
    raw: dict[str, list[np.ndarray]] = {k: [] for k in EVENT_NAMES}
    buf = np.zeros(0, dtype=np.float32)
    try:
        assert proc.stdout is not None
        while True:
            data = proc.stdout.read(SR * 2 * 30)  # ~30 s of audio per read
            final = not data
            if data:
                chunk = np.frombuffer(data[: len(data) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
                buf = np.concatenate([buf, chunk])
            if final and 0 < len(buf) < PATCH_SAMPLES and len(buf) > SR // 3:
                buf = np.pad(buf, (0, PATCH_SAMPLES - len(buf)))
            patches = log_mel_patches(buf)
            if len(patches):
                scored = score_patches(patches)
                if scored is None:
                    return None
                for k, v in scored.items():
                    raw[k].append(v)
                buf = buf[len(patches) * PATCH_STEP_SAMPLES :]
            if final:
                break
            if cancel_event is not None and cancel_event.is_set():
                return None
        proc.wait(timeout=10)
    finally:
        done.set()
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:
            pass
    if cancel_event is not None and cancel_event.is_set():
        return None
    merged = {k: (np.concatenate(v) if v else np.zeros(0, dtype=np.float32)) for k, v in raw.items()}
    if not len(merged["laughter"]):
        return None
    return _to_grid(merged, n_bins, step)
