"""
Multi-signal viral moment detector ("what will hook a viewer in the first seconds and keep them").

Signals, all resampled onto one 0.5 s grid:
  * audio loudness + excitement (spikes over the local baseline: shouts, laughter, reactions)
  * audio onsets / spectral flux (hits, applause, punchlines landing)
  * visual motion + scene cuts (action, fast montage) when the media file is available locally
  * YouTube "Most Replayed" heatmap
  * transcript semantics: hooks, questions, emotion, numbers, payoff, CTA/intro/outro penalties

Candidate moments are spans of complete sentences (never cut mid-phrase). Each candidate is
scored on Hook (first ~3 s), Interest, Climax, Payoff (ending), Density/Pacing and Length fit,
then the best non-overlapping ones are selected.
"""
from __future__ import annotations

import math
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .models import ChapterInfo, HeatmapPoint, TranscriptCue

STEP = 0.5  # seconds per signal bin
SIGNALS_VERSION = 2


# =====================================================================================
# Text lexicon (RU / UK / EN). Stems match inflections: "ошибк" -> ошибка/ошибки/ошибку.
# =====================================================================================
def _rx(*parts: str) -> re.Pattern:
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")", re.IGNORECASE)


HOOK_RX = _rx(
    r"почему", r"зачем", r"как так", r"что будет", r"что если", r"знаете ли", r"ты знал", r"вы знали",
    r"неужели", r"секрет", r"никто не", r"мало кто", r"вот что", r"вот как", r"оказыва", r"на самом деле",
    r"правда в том", r"самая большая", r"самый большой", r"ошибк", r"никогда не", r"не делай", r"перестань",
    r"хватит", r"представь", r"запомни", r"внимание", r"смотри", r"слушай", r"не поверишь", r"не поверите",
    r"в шоке", r"шок", r"впервые", r"в последний раз", r"истори", r"случил", r"произошл", r"однажды",
    r"вдруг", r"внезапно", r"честно", r"признаюсь", r"правд", r"миф", r"обман", r"запрещ", r"опасн",
    r"проблем", r"лайфхак", r"совет", r"способ", r"лучш", r"худш", r"сам(?:ый|ая|ое|ые|ого|ую|ом)\b",
    r"главн", r"важн", r"деньг", r"бабк", r"миллион", r"миллиард", r"тысяч", r"доллар", r"рубл", r"план\b",
    r"чому", r"насправді", r"помилк", r"ніколи", r"найкращ", r"головн",
    r"why\b", r"what if", r"did you know", r"secret", r"nobody", r"no one", r"turns out", r"actually",
    r"the truth", r"biggest", r"mistake", r"never\b", r"stop\b", r"imagine", r"listen", r"watch this",
    r"you won'?t believe", r"story", r"happened", r"suddenly", r"honestly", r"best\b", r"worst\b",
    r"money", r"million",
)

QUESTION_START_RX = re.compile(
    r"^(?:а\s+|и\s+|но\s+|так\s+)?(?:почему|зачем|как|что|кто|когда|где|сколько|какой|какая|какое|какие|"
    r"неужели|разве|чому|хто|why|how|what|who|when|where|did|do|does|is|are|can|would)(?![\w-])",
    re.IGNORECASE,
)

EMOTION_RX = _rx(
    r"блин", r"черт", r"жесть", r"капец", r"кошмар", r"ужас", r"офиге", r"офиг", r"охрен", r"обалде",
    r"ого\b", r"вау\b", r"ух ты", r"боже", r"господи", r"невероят", r"безум", r"круто", r"крутой", r"страшн",
    r"смешн", r"ахах", r"хаха", r"хах\b", r"ой\b", r"ура\b", r"да ладно", r"серьезно", r"какого", r"что за",
    r"бля", r"пизд", r"хрен", r"сука", r"дичь", r"кринж", r"имба", r"жуть", r"нифига", r"ни фига",
    r"шикарн", r"гениальн", r"кайф", r"нет нет", r"стоп\b", r"помогите", r"беги", r"убили", r"убил",
    r"в шоке", r"шок\b", r"шокир", r"не верил", r"не может быть", r"с ума", r"испуг", r"слез", r"плак",
    r"wow", r"omg", r"oh my god", r"holy", r"crazy", r"insane", r"wtf", r"no way", r"what the",
    r"lol\b", r"haha", r"damn", r"shit", r"fuck", r"amazing", r"unbelievable", r"incredible",
)

PAYOFF_RX = _rx(
    r"поэтому", r"в итоге", r"итог", r"короче", r"вывод", r"вот почему", r"оказалось", r"в общем",
    r"так что", r"и тогда", r"главное", r"ответ\b", r"результат", r"получилось", r"смысл в том",
    r"суть в том", r"вот и вс", r"висновок", r"that'?s why", r"turns out", r"in the end", r"the point is",
    r"bottom line", r"the answer",
)

CTA_RX = _rx(
    r"подписыв", r"подпишит", r"подпишись", r"ставьте лайк", r"поставь лайк", r"лайк\w* и подпис",
    r"колокольч", r"ссылк\w* в описани", r"в описании", r"промокод", r"спонсор", r"реклам",
    r"patreon", r"boosty", r"бусти", r"донат", r"телеграм", r"telegram", r"subscribe", r"hit the bell",
    r"sponsor", r"link in the description", r"promo code", r"merch", r"підписуй", r"посилання в опис",
)

INTRO_RX = _rx(
    r"всем привет", r"привет всем", r"привет,? друзья", r"привет,? ребята", r"здравствуйте",
    r"добрый (?:день|вечер)", r"доброе утро", r"добро пожаловать", r"в этом видео", r"в сегодняшнем видео",
    r"сегодня мы (?:поговорим|расскажем|разберем|посмотрим|проведем)", r"с вами снова", r"меня зовут",
    r"hello everyone", r"hey guys", r"welcome back", r"welcome to", r"in this video", r"today we",
    r"вітаю", r"привіт",
)

OUTRO_RX = _rx(
    r"всем пока", r"до встречи", r"до новых встреч", r"спасибо за просмотр", r"увидимся", r"на этом вс",
    r"see you", r"thanks for watching", r"bye\b", r"до побачення",
)

# Sentence openers that need the previous context to make sense ("and then he...").
BAD_START_WORDS = {
    "и", "а", "но", "или", "потому", "поэтому", "который", "которая", "которые", "которое", "которых",
    "это", "этот", "эта", "эти", "он", "она", "они", "оно", "его", "ее", "их", "им", "ему", "там", "тут",
    "тоже", "также", "еще", "даже", "зато", "однако", "причем", "чтобы", "то", "ли", "же", "ну",
    "and", "but", "or", "because", "so", "which", "that", "it", "they", "he", "she", "also", "then",
}
DANGLING_END_WORDS = {
    "и", "а", "но", "или", "что", "чтобы", "потому", "который", "которая", "если", "когда", "как", "в", "на",
    "с", "к", "по", "за", "из", "у", "о", "об", "про", "для", "от", "до", "при", "через", "над", "под",
    "между", "без", "чем", "чего", "где", "куда", "это", "этот", "эта", "мой", "моя", "его", "их", "не",
    "the", "a", "an", "and", "but", "or", "to", "of", "that", "because", "with", "for", "in", "on", "my",
}
FILLER_LEAD_RX = re.compile(
    r"^(?:(?:ну|вот|так|короче|значит|в общем|слушай|смотри|кстати|и|а|но|well|so|and|but|okay|ok|like)[\s,]+)+",
    re.IGNORECASE,
)
WORD_RX = re.compile(r"[\w'’]+", re.UNICODE)
NUMBER_RX = re.compile(r"\b\d+[.,]?\d*%?")
TERMINAL_CHARS = (".", "!", "?", "…")


def _norm_text(text: str) -> str:
    return (text or "").lower().replace("ё", "е")


@dataclass
class TextProfile:
    words: int = 0
    hook: float = 0.0  # 0..1
    question: bool = False
    exclaim: bool = False
    emotion: float = 0.0  # 0..1
    payoff: float = 0.0  # 0..1
    numbers: int = 0
    cta: bool = False
    intro: bool = False
    outro: bool = False
    bad_start: bool = False
    terminal: bool = False
    dangling: bool = False

    @property
    def intensity(self) -> float:
        """How 'charged' the sentence is (0..1) — used to paint the text interest curve."""
        val = (
            0.45 * self.hook
            + 0.6 * self.emotion
            + (0.35 if self.question else 0.0)
            + (0.2 if self.exclaim else 0.0)
            + 0.35 * self.payoff
            + min(0.3, 0.12 * self.numbers)
        )
        if self.cta or self.intro or self.outro:
            val *= 0.25
        return float(min(1.0, val))


def analyze_text(text: str) -> TextProfile:
    raw = (text or "").strip()
    low = _norm_text(raw)
    words = WORD_RX.findall(low)
    prof = TextProfile(words=len(words))
    if not words:
        return prof
    hook_hits = len(HOOK_RX.findall(low))
    emo_hits = len(EMOTION_RX.findall(low))
    pay_hits = len(PAYOFF_RX.findall(low))
    prof.numbers = len(NUMBER_RX.findall(low))
    prof.question = "?" in raw or bool(QUESTION_START_RX.search(low))
    prof.exclaim = "!" in raw
    prof.hook = min(1.0, hook_hits * 0.4 + (0.3 if prof.question else 0.0) + min(0.2, prof.numbers * 0.1))
    prof.emotion = min(1.0, emo_hits * 0.45 + (0.25 if prof.exclaim else 0.0))
    prof.payoff = min(1.0, pay_hits * 0.5)
    prof.cta = bool(CTA_RX.search(low))
    prof.intro = bool(INTRO_RX.search(low))
    prof.outro = bool(OUTRO_RX.search(low))
    prof.bad_start = words[0] in BAD_START_WORDS
    stripped = raw.rstrip(" \"'»)]")
    prof.terminal = stripped.endswith(TERMINAL_CHARS)
    prof.dangling = (not prof.terminal) and (stripped.endswith((",", ":", "-", "—", ";")) or words[-1] in DANGLING_END_WORDS)
    return prof


# =====================================================================================
# Media signals (audio + optional video), cached per video
# =====================================================================================
@dataclass
class MediaSignals:
    duration: float
    loudness: np.ndarray  # 0..1 normalized loudness
    excitement: np.ndarray  # 0..1 spikes above local baseline
    onset: np.ndarray  # 0..1 spectral flux (hits / laughs / applause)
    active: np.ndarray  # 0/1 voice-or-sound activity
    motion: Optional[np.ndarray] = None  # 0..1 visual motion
    cuts: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    step: float = STEP
    # 0..1 per grid bin from the YAMNet audio-event model: laughter / applause / scream / boom
    events: Optional[dict[str, np.ndarray]] = None

    @property
    def has_video(self) -> bool:
        return self.motion is not None and len(self.motion) > 0

    @property
    def n_bins(self) -> int:
        return int(len(self.loudness))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(
            tmp,
            version=np.array([SIGNALS_VERSION]),
            duration=np.array([self.duration]),
            step=np.array([self.step]),
            loudness=self.loudness,
            excitement=self.excitement,
            onset=self.onset,
            active=self.active,
            motion=self.motion if self.motion is not None else np.zeros(0, dtype=np.float32),
            cuts=self.cuts,
            **{f"ev_{k}": np.asarray(v, dtype=np.float32) for k, v in (self.events or {}).items()},
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Optional["MediaSignals"]:
        try:
            with np.load(path) as d:
                if int(d["version"][0]) != SIGNALS_VERSION:
                    return None
                motion = d["motion"].astype(np.float32)
                events = {k[3:]: d[k].astype(np.float32) for k in d.files if k.startswith("ev_")}
                return cls(
                    duration=float(d["duration"][0]),
                    step=float(d["step"][0]),
                    loudness=d["loudness"].astype(np.float32),
                    excitement=d["excitement"].astype(np.float32),
                    onset=d["onset"].astype(np.float32),
                    active=d["active"].astype(np.float32),
                    motion=motion if motion.size else None,
                    cuts=d["cuts"].astype(np.float32),
                    events=events or None,
                )
        except Exception:
            return None

    def to_heatmap(self, window_sec: float = 2.0) -> list[HeatmapPoint]:
        """Compact 'interest' heatmap (for the UI chart and the viral score) from audio/visual energy."""
        n = self.n_bins
        if n < 2:
            return []
        energy = 0.5 * self.excitement + 0.3 * self.loudness + 0.2 * self.onset
        if self.has_video:
            m = _fit_len(self.motion, n)
            energy = 0.8 * energy + 0.2 * m
        energy = _pnorm(_smooth(energy, 3), 5, 98)
        per = max(1, int(round(window_sec / self.step)))
        pts: list[HeatmapPoint] = []
        for i in range(0, n, per):
            seg = energy[i : i + per]
            if not len(seg):
                continue
            s_t = round(i * self.step, 2)
            e_t = round(min(self.duration, (i + len(seg)) * self.step), 2)
            if e_t > s_t + 0.2:
                pts.append(HeatmapPoint(start_time=s_t, end_time=e_t, value=round(float(np.mean(seg)), 4)))
        return pts


def _fit_len(arr: np.ndarray, n: int) -> np.ndarray:
    if len(arr) == n:
        return arr
    if len(arr) > n:
        return arr[:n]
    out = np.zeros(n, dtype=np.float32)
    out[: len(arr)] = arr
    if len(arr):
        out[len(arr) :] = arr[-1]
    return out


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < 2:
        return x.astype(np.float32)
    k = min(k, len(x))
    pad = k // 2
    xp = np.pad(x.astype(np.float32), (pad, k - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(k, dtype=np.float32) / k, mode="valid").astype(np.float32)


def _rolling_mean(x: np.ndarray, k: int) -> np.ndarray:
    return _smooth(x, max(1, k))


def _pnorm(x: np.ndarray, lo: float = 5, hi: float = 98) -> np.ndarray:
    if len(x) == 0:
        return x.astype(np.float32)
    p_lo, p_hi = np.percentile(x, [lo, hi])
    span = float(p_hi - p_lo)
    if span < 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - p_lo) / span, 0.0, 1.0).astype(np.float32)


def _run_ffmpeg_pipe(cmd: list[str], timeout: float, cancel_event: Optional[threading.Event]) -> bytes:
    """Run FFmpeg streaming raw data to stdout with a hard watchdog and cancel support."""
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=creationflags)
    chunks: list[bytes] = []
    done = threading.Event()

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

    wd = threading.Thread(target=_watchdog, daemon=True)
    wd.start()
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(1 << 20)
            if not buf:
                break
            chunks.append(buf)
        proc.wait(timeout=10)
    finally:
        done.set()
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:
            pass
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("cancelled")
    return b"".join(chunks)


def _extract_audio_features(
    ffmpeg_exe: str,
    media_path: Path,
    duration: float,
    cancel_event: Optional[threading.Event] = None,
) -> Optional[dict[str, np.ndarray]]:
    sr = 8000
    scan = min(float(duration), 4 * 3600.0)
    cmd = [
        ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-t", f"{scan:.2f}", "-i", str(media_path),
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "pipe:1",
    ]
    raw = _run_ffmpeg_pipe(cmd, timeout=40.0 + scan / 12.0, cancel_event=cancel_event)
    block = int(sr * STEP)
    n_blocks = len(raw) // (2 * block)
    if n_blocks < 4:
        return None

    frame = 250  # 31.25 ms -> 16 frames per 0.5 s block
    per_block = block // frame
    window = np.hanning(frame).astype(np.float32)
    rms_all: list[np.ndarray] = []
    flux_all: list[np.ndarray] = []
    hf_all: list[np.ndarray] = []
    prev_mag: Optional[np.ndarray] = None
    chunk_blocks = 240  # 2 minutes per vectorized chunk keeps memory small

    for c0 in range(0, n_blocks, chunk_blocks):
        c1 = min(n_blocks, c0 + chunk_blocks)
        seg = np.frombuffer(raw, dtype=np.int16, count=(c1 - c0) * block, offset=c0 * block * 2)
        x = seg.astype(np.float32) / 32768.0
        blocks = x.reshape(c1 - c0, block)
        rms_all.append(np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-10))

        frames = x[: (len(x) // frame) * frame].reshape(-1, frame) * window
        mag = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)
        mag = np.log1p(mag * 20.0)
        prev = np.vstack([prev_mag[None, :] if prev_mag is not None else mag[:1], mag[:-1]])
        flux = np.sum(np.maximum(0.0, mag - prev), axis=1)
        prev_mag = mag[-1]
        flux_all.append(flux.reshape(-1, per_block).mean(axis=1))

        power = mag * mag
        hf_cut = int(power.shape[1] * 0.5)  # > 2 kHz at 8 kHz sample rate
        hf = power[:, hf_cut:].sum(axis=1) / (power.sum(axis=1) + 1e-6)
        hf_all.append(hf.reshape(-1, per_block).mean(axis=1))

    rms = np.concatenate(rms_all)
    flux = np.concatenate(flux_all)
    hf = np.concatenate(hf_all)
    n = min(len(rms), len(flux), len(hf))
    return {"rms": rms[:n], "flux": flux[:n], "hf": hf[:n]}


def _extract_video_motion(
    ffmpeg_exe: str,
    media_path: Path,
    duration: float,
    cancel_event: Optional[threading.Event] = None,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    fps = 2.0 if duration <= 5400 else 1.0
    w, h = 64, 36
    cmd = [
        ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "0",
        "-t", f"{min(duration, 4 * 3600.0):.2f}", "-i", str(media_path), "-an",
        "-vf", f"fps={fps:g},scale={w}:{h}:flags=fast_bilinear,format=gray",
        "-f", "rawvideo", "pipe:1",
    ]
    raw = _run_ffmpeg_pipe(cmd, timeout=45.0 + duration / 10.0, cancel_event=cancel_event)
    fsize = w * h
    nf = len(raw) // fsize
    if nf < 4:
        return None
    frames = np.frombuffer(raw, dtype=np.uint8, count=nf * fsize).reshape(nf, h, w).astype(np.float32)
    diff = np.zeros(nf, dtype=np.float32)
    diff[1:] = np.mean(np.abs(frames[1:] - frames[:-1]), axis=(1, 2)) / 255.0

    med = _rolling_mean(diff, int(fps * 20))
    cut_mask = (diff >= 0.11) & (diff >= med * 2.8)
    cut_times = (np.nonzero(cut_mask)[0] / fps).astype(np.float32)

    # Motion without the cut spikes, resampled onto the STEP grid
    motion_f = np.where(cut_mask, med, diff)
    n_bins = int(math.ceil(duration / STEP))
    t_frames = np.arange(nf) / fps
    idx = np.clip((t_frames / STEP).astype(int), 0, max(0, n_bins - 1))
    acc = np.zeros(n_bins, dtype=np.float32)
    cnt = np.zeros(n_bins, dtype=np.float32)
    np.add.at(acc, idx, motion_f)
    np.add.at(cnt, idx, 1.0)
    filled = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan)
    # Forward-fill gaps (1 fps sampling leaves every other 0.5 s bin empty)
    valid = ~np.isnan(filled)
    if not valid.any():
        return None
    last = float(filled[valid][0])
    for i in range(n_bins):
        if np.isnan(filled[i]):
            filled[i] = last
        else:
            last = float(filled[i])
    return filled.astype(np.float32), cut_times


def extract_media_signals(
    ffmpeg_exe: str,
    media_path: Path,
    duration: float,
    with_video: bool = True,
    cancel_event: Optional[threading.Event] = None,
) -> Optional[MediaSignals]:
    """Single pass audio (+ optional visual) feature extraction. Returns None if audio is unreadable."""
    if duration <= 3.0 or not media_path.exists():
        return None

    video_result: dict[str, object] = {}

    def _video_worker() -> None:
        try:
            video_result["v"] = _extract_video_motion(ffmpeg_exe, media_path, duration, cancel_event)
        except Exception:
            video_result["v"] = None

    vt: Optional[threading.Thread] = None
    if with_video:
        vt = threading.Thread(target=_video_worker, daemon=True)
        vt.start()

    try:
        audio = _extract_audio_features(ffmpeg_exe, media_path, duration, cancel_event)
    except Exception:
        audio = None
    if vt is not None:
        vt.join(timeout=60.0 + duration / 8.0)
    if cancel_event is not None and cancel_event.is_set():
        return None
    if audio is None:
        return None

    n_bins = max(len(audio["rms"]), int(math.ceil(duration / STEP)))
    rms = _fit_len(audio["rms"], n_bins)
    flux = _fit_len(audio["flux"], n_bins)
    hf = _fit_len(audio["hf"], n_bins)

    db = 20.0 * np.log10(rms + 1e-5)
    floor_db = float(np.percentile(db, 10))
    active = (db > floor_db + 9.0).astype(np.float32)
    loud = _pnorm(db, 5, 99)

    # Excitement = loudness jumps over the ~40 s local baseline + onset bursts + brighter (shouty) spectrum
    base_db = _rolling_mean(db, int(40 / STEP))
    loud_jump = np.clip((db - base_db - 1.5) / 9.0, 0.0, 1.0)
    base_flux = _rolling_mean(flux, int(40 / STEP))
    flux_std = float(np.std(flux)) + 1e-6
    flux_jump = np.clip((flux - base_flux) / (2.5 * flux_std), 0.0, 1.0)
    base_hf = _rolling_mean(hf, int(40 / STEP))
    hf_jump = np.clip((hf - base_hf) / (3.0 * (float(np.std(hf)) + 1e-6)), 0.0, 1.0)
    excitement = _smooth(0.55 * loud_jump + 0.3 * flux_jump + 0.15 * hf_jump, 3)
    excitement = np.clip(excitement / max(1e-6, float(np.percentile(excitement, 99))), 0.0, 1.0)

    motion = None
    cuts = np.zeros(0, dtype=np.float32)
    v = video_result.get("v") if with_video else None
    if isinstance(v, tuple):
        motion_raw, cuts = v
        motion = _pnorm(_fit_len(motion_raw, n_bins), 5, 98)

    return MediaSignals(
        duration=float(duration),
        loudness=loud.astype(np.float32),
        excitement=excitement.astype(np.float32),
        onset=_pnorm(flux, 5, 99),
        active=active,
        motion=motion,
        cuts=np.asarray(cuts, dtype=np.float32),
    )


def load_or_extract_signals(
    ffmpeg_exe: str,
    media_path: Path,
    duration: float,
    cache_path: Optional[Path],
    with_video: bool = True,
    cancel_event: Optional[threading.Event] = None,
    with_events: bool = True,
) -> Optional[MediaSignals]:
    sig: Optional[MediaSignals] = None
    dirty = False
    if cache_path is not None and cache_path.exists():
        cached = MediaSignals.load(cache_path)
        if cached is not None and (cached.has_video or not with_video) and abs(cached.duration - duration) < 3.0:
            sig = cached
    if sig is None:
        sig = extract_media_signals(ffmpeg_exe, media_path, duration, with_video=with_video, cancel_event=cancel_event)
        dirty = sig is not None
    if sig is not None and with_events and sig.events is None:
        try:
            from .audio_events import detect_audio_events, is_enabled

            if is_enabled():
                ev = detect_audio_events(
                    ffmpeg_exe, media_path, duration, n_bins=sig.n_bins, step=sig.step, cancel_event=cancel_event
                )
                if ev:
                    sig.events = ev
                    dirty = True
        except Exception:
            pass
    if dirty and sig is not None and cache_path is not None:
        try:
            sig.save(cache_path)
        except Exception:
            pass
    return sig


# =====================================================================================
# Transcript -> sentence units
# =====================================================================================
@dataclass
class Unit:
    start: float
    end: float
    text: str
    prof: TextProfile
    gap_before: float = 0.0
    gap_after: float = 0.0


def _tokens_from_transcript(transcript: list[TranscriptCue]) -> list[tuple[float, float, str]]:
    toks: list[tuple[float, float, str]] = []
    for cue in transcript:
        txt = (cue.text or "").strip()
        if not txt:
            continue
        if cue.words:
            ws = [w for w in cue.words if (w.word or "").strip()]
            for i, w in enumerate(ws):
                end = float(w.end)
                # YouTube json3 word ends often stretch to the next caption line; clamp to next word start
                if i + 1 < len(ws):
                    end = min(end, float(ws[i + 1].start))
                end = min(end, float(cue.end) + 0.3)
                toks.append((float(w.start), max(float(w.start) + 0.05, end), w.word.strip()))
        else:
            parts = txt.split()
            span = max(0.2, float(cue.end) - float(cue.start))
            per = span / len(parts)
            for i, p in enumerate(parts):
                s = float(cue.start) + i * per
                toks.append((s, s + per, p))
    toks.sort(key=lambda t: t[0])
    return toks


def build_units(transcript: list[TranscriptCue]) -> list[Unit]:
    """Group words into sentence-like units using punctuation, speech pauses and length limits."""
    toks = _tokens_from_transcript(transcript)
    units: list[Unit] = []
    buf: list[tuple[float, float, str]] = []

    def _flush() -> None:
        if not buf:
            return
        text = " ".join(t[2] for t in buf)
        units.append(Unit(start=buf[0][0], end=max(buf[-1][1], buf[0][0] + 0.3), text=text, prof=analyze_text(text)))
        buf.clear()

    for i, tok in enumerate(toks):
        buf.append(tok)
        word = tok[2].rstrip(" \"'»)]")
        nxt_gap = (toks[i + 1][0] - tok[1]) if i + 1 < len(toks) else 9.0
        dur = tok[1] - buf[0][0]
        if (
            word.endswith(TERMINAL_CHARS)
            or nxt_gap >= 0.8
            or (dur >= 11.0 and (word.endswith((",", ";", ":", "—", "-")) or nxt_gap >= 0.3))
            or dur >= 18.0
        ):
            _flush()
    _flush()

    for i, u in enumerate(units):
        u.gap_before = (u.start - units[i - 1].end) if i > 0 else u.start
        u.gap_after = (units[i + 1].start - u.end) if i + 1 < len(units) else 9.0
    return units


def _units_from_signals(sig: MediaSignals) -> list[Unit]:
    """Pseudo-sentences for videos without speech text: split audio at pauses / quiet dips."""
    n = sig.n_bins
    units: list[Unit] = []
    empty = TextProfile()
    i = 0
    active = sig.active > 0.5
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n and (active[j] or (j + 1 < n and active[j + 1])):
            j += 1
        # Split long active regions (constant game sound / music) at the quietest bin every ~4-6 s
        a = i
        while j - a > 12:
            seg = sig.loudness[a + 6 : min(j, a + 12)]
            cut = a + 6 + int(np.argmin(seg)) if len(seg) else a + 8
            units.append(Unit(start=a * STEP, end=cut * STEP, text="", prof=empty))
            a = cut
        if j > a:
            units.append(Unit(start=a * STEP, end=j * STEP, text="", prof=empty))
        i = j + 1
    for k, u in enumerate(units):
        u.gap_before = (u.start - units[k - 1].end) if k > 0 else u.start
        u.gap_after = (units[k + 1].start - u.end) if k + 1 < len(units) else 9.0
    return units


def _grid_units(duration: float, size: float = 3.0) -> list[Unit]:
    empty = TextProfile()
    out = []
    t = 0.0
    while t < duration - 0.5:
        out.append(Unit(start=t, end=min(duration, t + size), text="", prof=empty, gap_before=0.0, gap_after=0.0))
        t += size
    return out


# =====================================================================================
# Interest curve
# =====================================================================================
@dataclass
class CurveBundle:
    curve: np.ndarray
    heat: Optional[np.ndarray]
    audio: Optional[np.ndarray]
    excitement: Optional[np.ndarray]
    motion: Optional[np.ndarray]
    text: Optional[np.ndarray]
    active: Optional[np.ndarray]
    viewers: Optional[np.ndarray] = None  # timestamps viewers left in comments
    viewer_conf: float = 0.0
    react: Optional[np.ndarray] = None  # laughter / applause / scream / boom (neural)
    events: Optional[dict[str, np.ndarray]] = None


def _viewer_curve(marks: list[tuple[float, float]], n: int) -> tuple[Optional[np.ndarray], float]:
    """Comment timestamps -> 0..1 curve. A mark covers ~3 s before it to ~18 s after (the moment it names)."""
    if not marks:
        return None, 0.0
    arr = np.zeros(n, dtype=np.float32)
    total = 0.0
    for t, w in marks:
        if w <= 0 or t < 0:
            continue
        total += float(w)
        a = max(0, int((t - 3.0) / STEP))
        b = min(n, int((t + 18.0) / STEP) + 1)
        for i in range(a, b):
            dt = i * STEP - t
            k = (dt + 3.0) / 3.0 if dt < 0 else (1.0 if dt <= 8.0 else max(0.0, 1.0 - (dt - 8.0) / 10.0))
            arr[i] += float(w) * k
    peak = float(arr.max()) if len(arr) else 0.0
    if total <= 0 or peak <= 0:
        return None, 0.0
    return (arr / peak).astype(np.float32), float(min(1.0, total / 5.0))


EVENT_WEIGHTS = (("laughter", 1.0), ("applause", 0.9), ("scream", 0.75), ("boom", 0.6))


def _event_rarity(arr: np.ndarray) -> float:
    """Constant game SFX / canned laughter are background, not a reaction: damp events present everywhere."""
    frac = float((arr > 0.5).mean()) if len(arr) else 0.0
    return 1.0 if frac <= 0.02 else max(0.3, 0.02 / frac)


def _react_curve(events: Optional[dict[str, np.ndarray]], n: int) -> Optional[np.ndarray]:
    if not events:
        return None
    parts = []
    for k, w in EVENT_WEIGHTS:
        arr = events.get(k)
        if arr is None or not len(arr):
            continue
        parts.append(w * _event_rarity(arr) * arr)
    if not parts:
        return None
    return np.clip(np.maximum.reduce(parts), 0.0, 1.0).astype(np.float32)


def _heatmap_bins(heatmap: list[HeatmapPoint], n: int) -> Optional[np.ndarray]:
    if not heatmap:
        return None
    arr = np.zeros(n, dtype=np.float32)
    hit = np.zeros(n, dtype=bool)
    # YouTube's curve is always inflated at the very start (every viewer sees it): cap the opening
    # points at the 90th percentile of the rest so "Most Replayed" reflects real re-watches.
    duration = n * STEP
    head_end = max(20.0, duration * 0.03)
    rest = [float(p.value) for p in heatmap if p.start_time >= head_end]
    head_cap = float(np.percentile(rest, 90)) if len(rest) >= 5 else 1.0
    for pt in heatmap:
        a = max(0, int(pt.start_time / STEP))
        b = min(n, max(a + 1, int(math.ceil(pt.end_time / STEP))))
        val = max(0.0, min(1.0, float(pt.value)))
        if pt.start_time < head_end:
            val = min(val, head_cap)
        arr[a:b] = val
        hit[a:b] = True
    if not hit.any():
        return None
    return _pnorm(arr, 2, 99)


def build_interest_curve(
    duration: float,
    units: list[Unit],
    heatmap: list[HeatmapPoint],
    signals: Optional[MediaSignals],
    viewer_marks: Optional[list[tuple[float, float]]] = None,
) -> CurveBundle:
    n = max(2, int(math.ceil(duration / STEP)))
    heat = _heatmap_bins(heatmap, n)

    audio = exc = motion = active = None
    if signals is not None and signals.n_bins >= 2:
        exc = _fit_len(signals.excitement, n)
        audio = 0.55 * exc + 0.25 * _fit_len(signals.onset, n) + 0.2 * _fit_len(signals.loudness, n)
        active = _fit_len(signals.active, n)
        if signals.has_video:
            m = _fit_len(signals.motion, n)
            cut_density = np.zeros(n, dtype=np.float32)
            for t in signals.cuts:
                k = int(t / STEP)
                if 0 <= k < n:
                    cut_density[k] += 1.0
            cut_density = np.clip(_smooth(cut_density, int(8 / STEP)) * (8 / STEP) / 3.0, 0.0, 1.0)
            motion = 0.7 * m + 0.3 * cut_density

    events = react = None
    if signals is not None and signals.events:
        events = {k: _fit_len(np.asarray(v, dtype=np.float32), n) for k, v in signals.events.items()}
        react = _react_curve(events, n)
        if react is not None and audio is not None:
            audio = np.clip(0.75 * audio + 0.45 * _smooth(react, 3), 0.0, 1.0)
    viewers, viewer_conf = _viewer_curve(viewer_marks or [], n)

    text = None
    if units and any(u.text for u in units):
        text = np.zeros(n, dtype=np.float32)
        for u in units:
            a = max(0, int(u.start / STEP))
            b = min(n, max(a + 1, int(math.ceil(u.end / STEP))))
            text[a:b] = np.maximum(text[a:b], u.prof.intensity)
        text = _smooth(text, 5)

    parts: list[tuple[float, np.ndarray]] = []
    if heat is not None:
        parts.append((0.40, heat))
    if audio is not None:
        parts.append((0.30, audio))
    if text is not None:
        parts.append((0.20, text))
    if motion is not None:
        parts.append((0.10, motion))
    if viewers is not None and viewer_conf > 0:
        parts.append((0.35 * viewer_conf, viewers))
    if parts:
        total_w = sum(w for w, _ in parts)
        curve = sum(w * arr for w, arr in parts) / total_w
        curve = _pnorm(_smooth(curve.astype(np.float32), 3), 3, 99)
    else:
        curve = np.full(n, 0.5, dtype=np.float32)
    return CurveBundle(
        curve=curve, heat=heat, audio=audio, excitement=exc, motion=motion, text=text, active=active,
        viewers=viewers, viewer_conf=viewer_conf, react=react, events=events,
    )


# =====================================================================================
# Candidates & selection
# =====================================================================================
@dataclass
class Moment:
    start: float
    end: float
    score: float  # composite 0..1
    title: str
    reason: str
    excerpt: str
    hook: float = 0.0
    interest: float = 0.0
    climax: float = 0.0
    payoff: float = 0.0
    density: float = 0.0

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def score100(self) -> int:
        return int(max(1, min(99, round(28 + self.score * 82))))


def _prefix(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if arr is None:
        return None
    return np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])


def _wmean(pref: Optional[np.ndarray], a: int, b: int, default: float = 0.0) -> float:
    if pref is None or b <= a:
        return default
    b = min(b, len(pref) - 1)
    a = max(0, min(a, b - 1))
    return float((pref[b] - pref[a]) / max(1, b - a))


def _clean_title(text: str, max_len: int = 56) -> str:
    t = re.sub(r"\s+", " ", (text or "")).strip(" -—,;:")
    t = re.sub(r"(\w) -(?=\w)", r"\1-", t)  # "Все -таки" -> "Все-таки"
    t = FILLER_LEAD_RX.sub("", t).strip(" -—,;:")
    if not t:
        return ""
    if len(t) > max_len:
        cut = t[:max_len]
        sp = cut.rfind(" ")
        t = (cut[:sp] if sp >= max_len * 0.5 else cut).rstrip(" ,;:-—") + "…"
    words = WORD_RX.findall(_norm_text(t))
    while words and words[-1] in DANGLING_END_WORDS and len(words) > 3:
        t = re.sub(r"\s*\S+\s*…?$", "", t).rstrip(" ,;:-—")
        words = words[:-1]
        if not t.endswith(TERMINAL_CHARS):
            t = t + "…"
    if t.endswith(".") and not t.endswith(".."):
        t = t[:-1].rstrip()
    return t[:1].upper() + t[1:]


def _pick_title(units: list[Unit], start: float, end: float, peak_t: float) -> str:
    inside = [u for u in units if u.end > start + 0.2 and u.start < end - 0.2 and u.text]
    if inside:
        first = inside[0]

        def rank(u: Unit) -> float:
            p = u.prof
            r = p.hook * 1.3 + p.emotion + (0.6 if p.question else 0) + (0.25 if p.exclaim else 0)
            r += 0.4 if 3 <= p.words <= 11 else (-0.6 if p.words < 3 else -0.2)
            r -= 1.5 if (p.cta or p.intro or p.outro) else 0
            r -= 0.3 if p.bad_start else 0
            return r

        best = max(inside[:8], key=rank)
        opener_is_hook = (first.prof.question or first.prof.hook >= 0.6) and not first.prof.bad_start
        if first.prof.words >= 3 and (opener_is_hook or rank(first) >= rank(best) - 0.3):
            best = first  # title == opening line keeps the promise consistent with the first second
        title = _clean_title(best.text)
        if len(title) >= 8:
            return title
    mm, ss = divmod(int(peak_t), 60)
    return f"Пик эмоций · {mm:02d}:{ss:02d}"


def _reasons(m: dict, has_heat: bool, has_text: bool, has_motion: bool) -> str:
    r: list[tuple[float, str]] = []
    if m.get("viewers", 0.0) >= 0.5:
        r.append((m["viewers"] + 0.45, "💬 Зрители отметили этот момент в комментариях"))
    if has_heat and m["heat"] >= 0.55:
        r.append((m["heat"] + 0.3, f"📈 Пик пересмотров YouTube ({int(m['heat'] * 100)}%)"))
    if m.get("laugh", 0.0) >= 0.5:
        r.append((m["laugh"] + 0.25, "😂 Смех в кадре"))
    if m.get("applause", 0.0) >= 0.5:
        r.append((m["applause"] + 0.2, "👏 Аплодисменты / овации"))
    if m.get("scream", 0.0) >= 0.55:
        r.append((m["scream"] + 0.05, "😱 Крик / бурная реакция"))
    if m.get("boom", 0.0) >= 0.6:
        r.append((m["boom"] * 0.8, "💥 Взрывы / выстрелы"))
    if m["exc_peak"] >= 0.6:
        label = "🔊 Всплеск громкости и эмоций" if m.get("has_events") else "🔊 Всплеск эмоций/громкости (реакция, смех, крик)"
        r.append((m["exc_peak"], label))
    if has_text and m["hook_text"] >= 0.45:
        r.append((m["hook_text"] + 0.1, "❓ Цепляющий вопрос в первые секунды" if m["q_start"] else "🪝 Сильный хук в первые секунды"))
    if has_motion and m["motion"] >= 0.6:
        r.append((m["motion"], "🎬 Динамичная картинка и склейки"))
    if m.get("arc"):
        r.append((0.9, "🔁 Интрига в начале → ответ в конце"))
    elif has_text and m["payoff_text"] >= 0.55:
        r.append((m["payoff_text"], "✅ Законченная мысль с развязкой"))
    if has_text and m["emotion"] >= 0.35:
        r.append((m["emotion"] + 0.05, "😮 Эмоциональная лексика"))
    if m["climax_pos_ok"] and m["climax"] >= 0.75:
        r.append((0.55, "⛰ Нарастание к кульминации"))
    if not r:
        r.append((0.1, "💬 Плотная динамичная речь" if has_text else "⚡ Самый энергичный участок видео"))
    r.sort(key=lambda x: x[0], reverse=True)
    return " • ".join(t for _, t in r[:3])


def _intro_skip(duration: float) -> float:
    if duration >= 120:
        return min(12.0, duration * 0.06)
    if duration >= 65:
        return 6.0
    if duration >= 40:
        return 3.0
    return 0.0


def generate_candidates(
    duration: float,
    units: list[Unit],
    bundle: CurveBundle,
    min_len: float,
    max_len: float,
    target_len: float,
    chapters: Optional[list[ChapterInfo]] = None,
) -> list[Moment]:
    if not units:
        return []
    has_text = any(u.text for u in units)
    text_units = [u for u in units if u.text]
    # Whisper / manual captions carry punctuation -> sentence ends are reliable, enforce them
    punctuated = bool(text_units) and sum(1 for u in text_units if u.prof.terminal) >= 0.35 * len(text_units)
    curve = bundle.curve
    n = len(curve)
    p_curve = _prefix(curve)
    p_heat = _prefix(bundle.heat)
    p_exc = _prefix(bundle.excitement)
    p_motion = _prefix(bundle.motion)
    p_active = _prefix(bundle.active)
    curve_s = _smooth(curve, 5)
    exc = bundle.excitement
    react = bundle.react
    view = bundle.viewers
    vconf = bundle.viewer_conf
    events = bundle.events or {}
    boom_rare = "boom" in events and _event_rarity(events["boom"]) >= 1.0

    skip = _intro_skip(duration)
    outro_start = duration * 0.95 if duration > 140 else duration + 1
    chapter_starts = [c.start_time for c in (chapters or [])]
    cands: list[Moment] = []
    # Precompute word counts & emotion density per unit for O(1)-ish window aggregation
    words_pref = np.concatenate([[0], np.cumsum([u.prof.words for u in units])])
    emo_pref = np.concatenate([[0.0], np.cumsum([u.prof.emotion + u.prof.hook * 0.5 for u in units])])
    cta_pref = np.concatenate([[0], np.cumsum([1 if u.prof.cta else 0 for u in units])])

    for i, u0 in enumerate(units):
        s = u0.start
        if s < skip or s > duration - min_len * 0.6 or s >= outro_start:
            continue
        # Start a bit before the first word so the opener is not clipped
        s_eff = max(0.0, s - min(0.25, max(0.0, u0.gap_before - 0.05)))
        for j in range(i, len(units)):
            uj = units[j]
            e = uj.end
            dur = e - s_eff
            if dur > max_len:
                break
            if dur < min_len:
                # Allow padding into the following non-speech gap (action / reaction without words)
                nxt = units[j + 1].start if j + 1 < len(units) else duration
                pad_end = min(nxt - 0.15, s_eff + target_len, duration)
                if pad_end - s_eff < min_len or (j + 1 < len(units) and pad_end - e > 25.0):
                    continue
                e = pad_end
                dur = e - s_eff
            e = min(duration, e + min(0.35, max(0.0, uj.gap_after - 0.05)))
            if react is not None:
                # Keep the laugh / applause that follows the punchline instead of cutting it off
                nxt_start = units[j + 1].start if j + 1 < len(units) else duration
                limit_t = min(nxt_start - 0.1, s_eff + max_len, duration)
                k0, k1 = int(e / STEP), int(limit_t / STEP)
                if k1 > k0 and float(react[k0 : min(k1, k0 + 4)].max(initial=0.0)) >= 0.45:
                    k = k0
                    while k < k1 and react[k] >= 0.3:
                        k += 1
                    e = max(e, min(limit_t, k * STEP + 0.3))
            dur = e - s_eff
            if dur < min_len - 0.01 or dur > max_len + 0.01:
                continue

            a = int(s_eff / STEP)
            b = max(a + 2, min(n, int(math.ceil(e / STEP))))
            hook_b = min(b, a + int(3.5 / STEP))
            end_a = max(a, b - int(4.0 / STEP))

            # Interest = overall level + how strong the strong half is (so setup/resolution around
            # the peak is not punished as hard as a plain mean would)
            seg_raw = curve[a:b]
            mean_all = _wmean(p_curve, a, b)
            if len(seg_raw) >= 4:
                half = len(seg_raw) // 2
                top_half = float(np.mean(np.partition(seg_raw, half)[half:]))
            else:
                top_half = mean_all
            interest = 0.45 * mean_all + 0.55 * top_half
            seg = curve_s[a:b]
            climax = float(seg.max()) if len(seg) else interest
            pk = int(np.argmax(seg)) if len(seg) else 0
            pos = pk / max(1, len(seg) - 1)
            climax_pos_ok = 0.3 <= pos <= 0.92
            exc_peak = float(exc[a:b].max()) if exc is not None and b > a else 0.0

            # ---- Hook (first ~3.5 s)
            hook_sig = 0.6 * _wmean(p_curve, a, hook_b) + 0.4 * _wmean(p_exc, a, hook_b, default=_wmean(p_curve, a, hook_b))
            hook_units = [u for u in units[i : j + 1] if u.start < s_eff + 4.0] or [u0]
            hook_text = max(u.prof.hook + 0.5 * u.prof.emotion for u in hook_units)
            hook_text += 0.15 if u0.prof.question else 0.0
            q_start = u0.prof.question
            if has_text:
                hook_text -= 0.45 if u0.prof.bad_start else 0.0
                hook_text -= 0.8 if any(u.prof.intro for u in hook_units) else 0.0
                if u0.prof.words <= 1 and u0.end - u0.start < 1.0:
                    hook_text -= 0.15
                hook_text = max(-0.5, min(1.0, hook_text))
                hook = 0.55 * max(0.0, hook_text) + 0.45 * hook_sig - (0.25 if hook_text < 0 else 0.0)
            else:
                hook = hook_sig

            # ---- Payoff (ending)
            last = uj
            payoff_sig = float(np.max(curve_s[end_a:b])) if b > end_a else 0.0
            if exc is not None and b > end_a:
                payoff_sig = max(payoff_sig * 0.7, float(np.max(exc[end_a:b])))
            if has_text:
                pt = 0.0
                pt += 0.4 if last.prof.terminal else 0.0
                pt += 0.25 if last.gap_after >= 0.5 else 0.0
                pt += 0.35 * last.prof.payoff + 0.25 * last.prof.emotion
                pt -= 0.45 if last.prof.dangling else 0.0
                payoff_text = max(0.0, min(1.0, pt))
                payoff = 0.7 * payoff_text + 0.3 * payoff_sig
            else:
                payoff_text = 0.0
                payoff = payoff_sig
            react_peak = float(react[a:b].max(initial=0.0)) if react is not None and b > a else 0.0
            if react is not None and b > end_a:
                react_end = float(react[end_a : min(n, b + int(2.0 / STEP))].max(initial=0.0))
                payoff = min(1.0, payoff + 0.35 * react_end)  # the joke / moment visibly landed
            v_raw = float(view[a:b].max(initial=0.0)) if view is not None and b > a else 0.0
            v_peak = v_raw * vconf

            # ---- Density / pacing
            words = int(words_pref[j + 1] - words_pref[i])
            if has_text:
                wps = words / max(1.0, uj.end - s)
                pace = 1.0 if 1.9 <= wps <= 4.2 else max(0.0, 1.0 - min(abs(wps - 1.9), abs(wps - 4.2)) / 1.6)
                emo_density = min(1.0, float(emo_pref[j + 1] - emo_pref[i]) / max(1.0, dur / 12.0))
                density = 0.55 * pace + 0.45 * emo_density
            else:
                density = 0.5
            act = _wmean(p_active, a, b, default=0.8)
            mot = _wmean(p_motion, a, b, default=0.0)
            if act < 0.5 and mot < 0.55:
                density -= (0.5 - act) * 0.8

            length_fit = math.exp(-(((dur - target_len) / max(4.0, 0.45 * target_len)) ** 2))

            # Open loop -> closed loop: a hook/question at the start answered later in the same scene
            arc = 0.0
            if has_text and (u0.prof.question or u0.prof.hook >= 0.4) and not u0.prof.bad_start:
                mid_t = s_eff + 0.4 * dur
                if any(u.prof.payoff >= 0.5 and u.start >= mid_t for u in units[i + 1 : j + 1]):
                    arc = 0.06

            penalty = 0.0
            if punctuated:
                if not last.prof.terminal and last.gap_after < 1.2:
                    penalty += 0.10  # ends mid-sentence
                prev_u = units[i - 1] if i > 0 else None
                if prev_u is not None and prev_u.text and not prev_u.prof.terminal and prev_u.gap_after < 1.0:
                    penalty += 0.10  # starts mid-sentence
            if int(cta_pref[j + 1] - cta_pref[i]) > 0:
                penalty += 0.22
            if any(u.prof.outro for u in units[i : j + 1]):
                penalty += 0.12
            chapter_bonus = 0.03 if any(abs(c - s) <= 4.0 for c in chapter_starts) else 0.0

            score = (
                0.25 * hook
                + 0.22 * interest
                + 0.14 * climax
                + 0.17 * payoff
                + 0.12 * density
                + 0.06 * length_fit
                + (0.04 if climax_pos_ok and climax >= 0.7 else 0.0)
                + arc
                + chapter_bonus
                + 0.06 * react_peak
                + 0.10 * v_peak
                - penalty
            )
            metrics = {
                "heat": _wmean(p_heat, a, b),
                "exc_peak": exc_peak,
                "hook_text": hook_text if has_text else 0.0,
                "q_start": q_start,
                "motion": mot,
                "payoff_text": payoff_text,
                "emotion": float(emo_pref[j + 1] - emo_pref[i]) / max(1, j + 1 - i),
                "climax": climax,
                "climax_pos_ok": climax_pos_ok,
                "arc": arc > 0,
                "viewers": v_raw if vconf >= 0.2 else 0.0,
                "has_events": bool(events),
                "laugh": float(events["laughter"][a:b].max(initial=0.0)) if "laughter" in events and b > a else 0.0,
                "applause": float(events["applause"][a:b].max(initial=0.0)) if "applause" in events and b > a else 0.0,
                "scream": float(events["scream"][a:b].max(initial=0.0)) if "scream" in events and b > a else 0.0,
                "boom": float(events["boom"][a:b].max(initial=0.0)) if boom_rare and b > a else 0.0,
            }
            cands.append(
                Moment(
                    start=round(s_eff, 2),
                    end=round(e, 2),
                    score=float(score),
                    title="",
                    reason=_reasons(metrics, p_heat is not None, has_text, p_motion is not None),
                    excerpt="",
                    hook=float(hook),
                    interest=float(interest),
                    climax=float(climax),
                    payoff=float(payoff),
                    density=float(density),
                )
            )
    return cands


def select_moments(cands: list[Moment], count: int, min_gap: float) -> list[Moment]:
    picked: list[Moment] = []
    for c in sorted(cands, key=lambda m: m.score, reverse=True):
        if any(not (c.end + min_gap <= p.start or c.start >= p.end + min_gap) for p in picked):
            continue
        picked.append(c)
        if len(picked) >= count:
            break
    return picked


def _excerpt(transcript: list[TranscriptCue], start: float, end: float, max_chars: int = 220) -> str:
    parts = [c.text for c in transcript if c.end > start and c.start < end]
    joined = " ".join(parts).strip()
    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rstrip() + "…"
    return joined


@dataclass
class HighlightResult:
    moments: list[Moment]
    top_candidates: list[Moment]
    units: list[Unit]
    bundle: CurveBundle
    signals_used: list[str]


def find_viral_moments(
    duration: float,
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    chapters: list[ChapterInfo],
    signals: Optional[MediaSignals],
    count: int,
    min_len: float,
    max_len: float,
    target_len: float,
    min_gap: float = 4.0,
    viewer_marks: Optional[list[tuple[float, float]]] = None,
) -> HighlightResult:
    units = build_units(transcript) if transcript else []
    if not units and signals is not None:
        units = _units_from_signals(signals)
    if not units and heatmap:
        units = _grid_units(duration, 3.0)

    bundle = build_interest_curve(duration, units, heatmap, signals, viewer_marks)
    used: list[str] = []
    if bundle.viewers is not None:
        used.append("таймкоды зрителей из комментариев")
    if bundle.heat is not None:
        used.append("пики пересмотров YouTube")
    if bundle.audio is not None:
        used.append("аудио-эмоции")
    if bundle.react is not None:
        used.append("смех и реакции (нейросеть)")
    if bundle.motion is not None:
        used.append("динамика кадра")
    if bundle.text is not None:
        used.append("смысл речи")

    if not units:
        return HighlightResult([], [], units, bundle, used)

    cands = generate_candidates(duration, units, bundle, min_len, max_len, target_len, chapters)
    if not cands and min_len > 8:
        # Very sparse speech: relax length bounds
        cands = generate_candidates(duration, units, bundle, max(6.0, min_len * 0.5), max_len, target_len, chapters)
    picked = select_moments(cands, count, min_gap)
    top = select_moments(cands, max(count, 14), max(2.0, min_gap * 0.5))

    for m in picked + top:
        if not m.title:
            seg = bundle.curve[int(m.start / STEP) : max(int(m.start / STEP) + 1, int(m.end / STEP))]
            peak_t = m.start + (int(np.argmax(seg)) * STEP if len(seg) else 0.0)
            m.title = _pick_title(units, m.start, m.end, peak_t)
            unit_text = " ".join(u.text for u in units if u.text and u.start >= m.start - 0.3 and u.end <= m.end + 0.5)
            unit_text = re.sub(r"(\w) -(?=\w)", r"\1-", unit_text).strip()
            if len(unit_text) > 220:
                unit_text = unit_text[:219].rstrip() + "…"
            m.excerpt = unit_text or _excerpt(transcript, m.start, m.end)
    return HighlightResult(picked, top, units, bundle, used)


def format_candidates_for_prompt(cands: list[Moment], limit: int = 12) -> str:
    lines = []
    for idx, m in enumerate(sorted(cands, key=lambda c: c.score, reverse=True)[:limit], start=1):
        txt = (m.excerpt or "").replace("\n", " ")
        if len(txt) > 160:
            txt = txt[:159] + "…"
        lines.append(
            f"{idx}. [{m.start:.1f}-{m.end:.1f}] балл {m.score100} | хук {int(m.hook * 100)} | "
            f"кульминация {int(m.climax * 100)} | развязка {int(m.payoff * 100)} | {m.reason}"
            + (f" | «{txt}»" if txt else "")
        )
    return "\n".join(lines)


ProgressCb = Callable[[int, str], None]
