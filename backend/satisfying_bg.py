from __future__ import annotations

import colorsys
import math
import random
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


from .cancel_registry import CANCEL_REGISTRY, JobCancelledError

SATISFYING_MODES: dict[str, dict[str, str]] = {
    "rings": {"label": "1. Побег из колец", "short": "Кольца"},
    "multiply": {"label": "2. Размножение", "short": "Размножение"},
    "gap": {"label": "3. Попади в просвет", "short": "Просвет"},
    "grow": {"label": "4. Растущий шар", "short": "Рост шара"},
    "traps": {"label": "5. Ловушки-размножители", "short": "Ловушки"},
    "spikes": {"label": "6. Шахта с шипами", "short": "Шипы"},
    "race": {"label": "7. Гонка шариков (x1–x4)", "short": "Гонка"},
    "plinko": {"label": "8. Плинко", "short": "Плинко"},
    "battle": {"label": "9. Битва цветов", "short": "Битва"},
}

ALL_SATISFYING_MODE_IDS = list(SATISFYING_MODES.keys())

# Pentatonic + major scale frequencies (Hz) for deeply satisfying ascending notes
_PENTATONIC_SEMITONES = [0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24, 26, 28, 31, 33, 36]


def _scale_freq(step: int, base_midi: int = 60) -> float:
    idx = max(0, step)
    octave_shift = (idx // len(_PENTATONIC_SEMITONES)) * 12
    semi = _PENTATONIC_SEMITONES[idx % len(_PENTATONIC_SEMITONES)]
    midi = min(98, base_midi + semi + octave_shift)
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _hsv_bgr(h_deg: float, s: float = 0.88, v: float = 0.98) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb((h_deg % 360.0) / 360.0, s, v)
    return (int(b * 255), int(g * 255), int(r * 255))


def _wrap_angle_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def _in_gap(angle: float, gap_center: float, gap_width: float) -> bool:
    return abs(_wrap_angle_diff(angle, gap_center)) <= gap_width * 0.5


def _clamp_speed(vx: float, vy: float, min_s: float = 0.0, max_s: float = 2000.0) -> tuple[float, float]:
    spd = math.hypot(vx, vy)
    if spd < 1e-6:
        return min_s, 0.0
    if max_s > 0 and spd > max_s:
        k = max_s / spd
        return vx * k, vy * k
    if min_s > 0 and spd < min_s:
        k = min_s / spd
        return vx * k, vy * k
    return vx, vy


# ===== Crisp Cached TrueType Cyrillic Text Renderer =====
class _TextRenderer:
    def __init__(self) -> None:
        self._font_path = self._find_font()
        self._fonts: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
        self._sprite_cache: dict[tuple[str, int, tuple[int, int, int]], tuple[np.ndarray, np.ndarray]] = {}

    @staticmethod
    def _find_font() -> Optional[str]:
        candidates = [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/impact.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        for p in candidates:
            if Path(p).exists():
                return p
        return None

    def _get_font(self, size: int):
        sz = max(10, int(size))
        f = self._fonts.get(sz)
        if f is None:
            if self._font_path:
                try:
                    f = ImageFont.truetype(self._font_path, sz)
                except Exception:
                    f = ImageFont.load_default()
            else:
                f = ImageFont.load_default()
            self._fonts[sz] = f
        return f

    def _get_sprite(self, text: str, size: int, color_bgr: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        key = (text, size, color_bgr)
        cached = self._sprite_cache.get(key)
        if cached is not None:
            return cached

        font = self._get_font(size)
        dummy = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
        d = ImageDraw.Draw(dummy)
        bbox = d.textbbox((0, 0), text, font=font)
        pad = max(4, size // 8)
        tw = max(4, (bbox[2] - bbox[0]) + pad * 2)
        th = max(4, (bbox[3] - bbox[1]) + pad * 2)

        img = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
        tx = pad - bbox[0]
        ty = pad - bbox[1]
        # Subtle dark outline for high readability
        draw.text((tx, ty), text, font=font, fill=(*rgb, 255), stroke_width=max(1, size // 18), stroke_fill=(8, 10, 18, 220))

        arr = np.asarray(img, dtype=np.uint8)
        bgr = arr[:, :, [2, 1, 0]].copy()
        alpha = (arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]

        if len(self._sprite_cache) > 512:
            self._sprite_cache.clear()
        self._sprite_cache[key] = (bgr, alpha)
        return bgr, alpha

    def draw_centered(
        self,
        canvas: np.ndarray,
        text: str,
        cx: float,
        cy: float,
        size: int,
        color_bgr: tuple[int, int, int] = (245, 248, 255),
        opacity: float = 1.0,
    ) -> None:
        if not text or opacity <= 0.02:
            return
        bgr, alpha = self._get_sprite(text, int(size), color_bgr)
        sh, sw = bgr.shape[:2]
        ch, cw = canvas.shape[:2]

        x0 = int(round(cx - sw * 0.5))
        y0 = int(round(cy - sh * 0.5))
        x1 = x0 + sw
        y1 = y0 + sh

        sx0 = max(0, -x0)
        sy0 = max(0, -y0)
        dx0 = max(0, x0)
        dy0 = max(0, y0)
        dx1 = min(cw, x1)
        dy1 = min(ch, y1)
        if dx1 <= dx0 or dy1 <= dy0:
            return

        sx1 = sx0 + (dx1 - dx0)
        sy1 = sy0 + (dy1 - dy0)
        a = alpha[sy0:sy1, sx0:sx1] * min(1.0, max(0.0, opacity))
        roi = canvas[dy0:dy1, dx0:dx1]
        canvas[dy0:dy1, dx0:dx1] = (roi.astype(np.float32) * (1.0 - a) + bgr[sy0:sy1, sx0:sx1].astype(np.float32) * a).astype(np.uint8)


# ===== Synthesized Satisfying Audio Engine =====
class _SoundRecorder:
    def __init__(self) -> None:
        self.events: list[tuple[float, float, str, float]] = []  # (t, freq, kind, gain)
        self._last_event_t: float = -1.0

    def add(self, t: float, freq: float, kind: str = "note", gain: float = 0.45) -> None:
        # Rate-limit ultra-dense micro-collisions to keep sound musical & clean
        if kind in ("note", "pop") and (t - self._last_event_t) < 0.018:
            return
        self._last_event_t = t
        self.events.append((max(0.0, t), max(65.0, min(3200.0, freq)), kind, min(1.0, max(0.05, gain))))

    def render_wav(self, wav_path: Path, duration: float, sr: int = 48000) -> Path:
        total_samples = max(sr // 2, int(round(duration * sr)))
        buf_l = np.zeros(total_samples, dtype=np.float32)
        buf_r = np.zeros(total_samples, dtype=np.float32)
        rng = np.random.default_rng(42)

        for t_ev, freq, kind, gain in self.events:
            start_i = int(round(t_ev * sr))
            if start_i >= total_samples:
                continue

            if kind == "explosion":
                dur_s = 0.42
                n = min(total_samples - start_i, int(dur_s * sr))
                tt = np.arange(n, dtype=np.float32) / sr
                pitch_env = np.linspace(freq, max(45.0, freq * 0.25), n, dtype=np.float32)
                phase = 2.0 * np.pi * np.cumsum(pitch_env) / sr
                boom = np.sin(phase) * np.exp(-tt * 9.0)
                noise = rng.normal(0.0, 0.35, n).astype(np.float32) * np.exp(-tt * 14.0)
                wave_s = (boom * 0.75 + noise * 0.45) * gain * 0.9
            elif kind == "shatter":
                dur_s = 0.28
                n = min(total_samples - start_i, int(dur_s * sr))
                tt = np.arange(n, dtype=np.float32) / sr
                env = np.minimum(1.0, tt / 0.003) * np.exp(-tt * 13.0)
                chime = (
                    np.sin(2.0 * np.pi * freq * tt)
                    + 0.4 * np.sin(2.0 * np.pi * freq * 1.5 * tt)
                    + 0.2 * np.sin(2.0 * np.pi * freq * 2.0 * tt)
                )
                sparkle = rng.normal(0.0, 0.14, n).astype(np.float32) * np.exp(-tt * 28.0)
                wave_s = (chime * 0.55 + sparkle) * env * gain
            elif kind == "pop":
                dur_s = 0.09
                n = min(total_samples - start_i, int(dur_s * sr))
                tt = np.arange(n, dtype=np.float32) / sr
                env = np.minimum(1.0, tt / 0.002) * np.exp(-tt * 34.0)
                wave_s = (np.sin(2.0 * np.pi * freq * tt) + 0.25 * np.sin(2.0 * np.pi * freq * 2.0 * tt)) * env * gain * 0.65
            else:  # warm marimba/bell note
                dur_s = 0.22
                n = min(total_samples - start_i, int(dur_s * sr))
                tt = np.arange(n, dtype=np.float32) / sr
                env = np.minimum(1.0, tt / 0.003) * np.exp(-tt * 15.0)
                wave_s = (
                    np.sin(2.0 * np.pi * freq * tt)
                    + 0.32 * np.sin(2.0 * np.pi * freq * 2.0 * tt)
                    + 0.10 * np.sin(2.0 * np.pi * freq * 3.0 * tt)
                ) * env * gain * 0.65

            # Slight stereo width alternating subtly
            pan = 0.42 + 0.16 * ((hash((round(t_ev, 3), int(freq))) % 100) / 100.0)
            buf_l[start_i : start_i + n] += wave_s * (1.0 - pan * 0.35)
            buf_r[start_i : start_i + n] += wave_s * (0.65 + pan * 0.35)

        # Smooth soft clipping limiter so audio never distorts even during big explosions
        buf_l = np.tanh(buf_l * 0.9) * 0.92
        buf_r = np.tanh(buf_r * 0.9) * 0.92
        stereo = np.stack([buf_l, buf_r], axis=1)
        pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)

        wav_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        return wav_path


# ===== Shared Visual Entities =====
@dataclass
class _Particle:
    x: float
    y: float
    vx: float
    vy: float
    color: tuple[int, int, int]
    r: float
    life: float
    max_life: float


@dataclass
class _FloatingText:
    x: float
    y: float
    text: str
    color: tuple[int, int, int]
    life: float
    max_life: float = 1.2


@dataclass
class _Ball:
    x: float
    y: float
    vx: float
    vy: float
    r: float
    color: tuple[int, int, int]
    trail: list[tuple[float, float]] = field(default_factory=list)
    cooldown: float = 0.0
    mult: int = 1
    score: int = 0
    team: int = 0


def _make_radial_bg(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - w * 0.5) / max(1.0, w * 0.65)
    dy = (yy - h * 0.5) / max(1.0, h * 0.65)
    dist = np.clip(np.sqrt(dx * dx + dy * dy), 0.0, 1.3)
    factor = np.clip(1.0 - dist * 0.78, 0.0, 1.0)
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    # Deep midnight navy-indigo center fading to rich near-black edges
    bg[:, :, 0] = (14 + 26 * factor).astype(np.uint8)  # B
    bg[:, :, 1] = (10 + 14 * factor).astype(np.uint8)  # G
    bg[:, :, 2] = (9 + 14 * factor).astype(np.uint8)   # R
    return bg


def _draw_arc_with_gap(
    img: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    gap_center: float,
    gap_width: float,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    r_int = max(2, int(round(radius)))
    if gap_width <= 0.002:
        cv2.circle(img, (int(round(cx)), int(round(cy))), r_int, color, thickness, cv2.LINE_AA)
        return
    start_deg = math.degrees(gap_center + gap_width * 0.5)
    end_deg = math.degrees(gap_center + 2.0 * math.pi - gap_width * 0.5)
    cv2.ellipse(
        img,
        (int(round(cx)), int(round(cy))),
        (r_int, r_int),
        0.0,
        start_deg,
        end_deg,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_ball(
    canvas: np.ndarray,
    glow: np.ndarray,
    b: _Ball,
    draw_trail: bool = False,
) -> None:
    if draw_trail and len(b.trail) >= 2:
        n = len(b.trail)
        for i in range(n - 1):
            frac = (i + 1) / n
            p1 = (int(round(b.trail[i][0])), int(round(b.trail[i][1])))
            p2 = (int(round(b.trail[i + 1][0])), int(round(b.trail[i + 1][1])))
            col = (int(b.color[0] * frac * 0.7), int(b.color[1] * frac * 0.7), int(b.color[2] * frac * 0.7))
            cv2.line(canvas, p1, p2, col, max(2, int(b.r * 1.15 * frac)), cv2.LINE_AA)

    pos = (int(round(b.x)), int(round(b.y)))
    ri = max(2, int(round(b.r)))
    cv2.circle(glow, pos, ri + 2, b.color, -1, cv2.LINE_AA)
    cv2.circle(canvas, pos, ri, b.color, -1, cv2.LINE_AA)
    # Specular glossy highlight
    if ri >= 7:
        hl_pos = (pos[0] - ri // 3, pos[1] - ri // 3)
        cv2.circle(canvas, hl_pos, max(2, ri // 4), (255, 255, 255), -1, cv2.LINE_AA)


class _BaseSim:
    def __init__(self, w: int, h: int, seed: Optional[int] = None) -> None:
        self.w = w
        self.h = h
        self.cx = w * 0.5
        self.cy = h * 0.5
        self.R = min(w, h) * 0.425
        self.scale = self.R / 400.0
        self.rng = random.Random(seed)
        self.sound = _SoundRecorder()
        self.particles: list[_Particle] = []
        self.floats: list[_FloatingText] = []
        self.t = 0.0

    def spawn_sparks(
        self,
        x: float,
        y: float,
        color: tuple[int, int, int],
        count: int = 16,
        speed_min: float = 90.0,
        speed_max: float = 340.0,
        r_min: float = 2.0,
        r_max: float = 4.5,
        life: float = 0.55,
    ) -> None:
        if len(self.particles) > 650:
            self.particles = self.particles[-450:]
        for _ in range(count):
            ang = self.rng.uniform(0.0, math.tau)
            spd = self.rng.uniform(speed_min, speed_max) * self.scale
            lf = life * self.rng.uniform(0.65, 1.25)
            self.particles.append(
                _Particle(
                    x=x,
                    y=y,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd,
                    color=color,
                    r=self.rng.uniform(r_min, r_max) * max(0.75, self.scale),
                    life=lf,
                    max_life=lf,
                )
            )

    def spawn_ring_shatter(self, cx: float, cy: float, radius: float, color: tuple[int, int, int], count: int = 48) -> None:
        for i in range(count):
            ang = (i / count) * math.tau + self.rng.uniform(-0.04, 0.04)
            px = cx + math.cos(ang) * radius
            py = cy + math.sin(ang) * radius
            spd = self.rng.uniform(80.0, 260.0) * self.scale
            lf = self.rng.uniform(0.45, 0.85)
            self.particles.append(
                _Particle(
                    x=px,
                    y=py,
                    vx=math.cos(ang) * spd + self.rng.uniform(-40, 40),
                    vy=math.sin(ang) * spd + self.rng.uniform(-40, 40),
                    color=color,
                    r=self.rng.uniform(2.5, 5.0) * max(0.75, self.scale),
                    life=lf,
                    max_life=lf,
                )
            )

    def update_fx(self, dt: float) -> None:
        alive_p: list[_Particle] = []
        drag = 0.965
        for p in self.particles:
            p.life -= dt
            if p.life <= 0:
                continue
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vx *= drag
            p.vy = p.vy * drag + 180.0 * self.scale * dt
            alive_p.append(p)
        self.particles = alive_p

        alive_f: list[_FloatingText] = []
        for f in self.floats:
            f.life -= dt
            if f.life <= 0:
                continue
            f.y -= 58.0 * self.scale * dt
            alive_f.append(f)
        self.floats = alive_f

    def draw_fx(self, canvas: np.ndarray, glow: np.ndarray, txt: _TextRenderer) -> None:
        for p in self.particles:
            frac = max(0.0, p.life / p.max_life)
            col = (int(p.color[0] * frac), int(p.color[1] * frac), int(p.color[2] * frac))
            ri = max(1, int(round(p.r * (0.4 + 0.6 * frac))))
            pos = (int(round(p.x)), int(round(p.y)))
            cv2.circle(canvas, pos, ri, col, -1, cv2.LINE_AA)
            if ri >= 2:
                cv2.circle(glow, pos, ri + 1, col, -1, cv2.LINE_AA)

        for f in self.floats:
            frac = max(0.0, f.life / f.max_life)
            txt.draw_centered(canvas, f.text, f.x, f.y, int(34 * max(0.8, self.scale)), f.color, opacity=frac)

    def step(self, dt: float) -> None:
        raise NotImplementedError

    def render(self, canvas: np.ndarray, glow: np.ndarray, txt: _TextRenderer) -> None:
        raise NotImplementedError


# ===== 1. Побег из колец (rings) =====
class _RingsSim(_BaseSim):
    def __init__(self, w: int, h: int, seed: Optional[int] = None) -> None:
        super().__init__(w, h, seed)
        self.rings: list[dict] = []
        self.active_idx = 0
        self.note_step = 0
        self.clear_timer = 0.0
        self.ball = _Ball(self.cx, self.cy, 0, 0, 16, (255, 255, 255))
        self._init_level()

    def _init_level(self) -> None:
        n = self.rng.randint(9, 14)
        hue0 = self.rng.uniform(0, 360)
        hue_span = self.rng.uniform(160, 300)
        thick = max(3, int(round(self.rng.randint(4, 7) * max(0.85, self.scale))))
        self.rings = []
        for i in range(n):
            frac = i / max(1, n - 1)
            rr = (0.17 + 0.83 * frac) * self.R
            omega = self.rng.uniform(0.5, 1.8) * (1 if i % 2 == 0 else -1)
            self.rings.append(
                {
                    "r": rr,
                    "gap": self.rng.uniform(0.28, 0.45),
                    "angle": self.rng.uniform(0, math.tau),
                    "omega": omega,
                    "color": _hsv_bgr(hue0 + hue_span * frac),
                    "thick": thick,
                    "broken": False,
                }
            )
        self.active_idx = 0
        self.note_step = 0
        self.clear_timer = 0.0
        spd = self.rng.uniform(380.0, 520.0) * self.scale
        ang = self.rng.uniform(0, math.tau)
        self.ball = _Ball(
            x=self.cx,
            y=self.cy,
            vx=math.cos(ang) * spd,
            vy=math.sin(ang) * spd,
            r=self.rng.uniform(14.0, 18.0) * max(0.45, self.scale),
            color=(255, 255, 255),
        )

    def step(self, dt: float) -> None:
        substeps = 4
        sdt = dt / substeps
        grav = 700.0 * self.scale
        max_spd = 1100.0 * self.scale
        min_spd = 340.0 * self.scale

        for _ in range(substeps):
            self.t += sdt
            for rg in self.rings:
                if not rg["broken"]:
                    rg["angle"] = (rg["angle"] + rg["omega"] * sdt) % math.tau

            b = self.ball
            b.vy += grav * sdt
            b.vx, b.vy = _clamp_speed(b.vx, b.vy, min_s=0.0, max_s=max_spd)
            b.x += b.vx * sdt
            b.y += b.vy * sdt

            dx = b.x - self.cx
            dy = b.y - self.cy
            dist = math.hypot(dx, dy)
            ang = math.atan2(dy, dx)

            if self.active_idx < len(self.rings):
                rg = self.rings[self.active_idx]
                if dist >= rg["r"] + b.r * 0.65:
                    # Escaped cleanly through gap -> shatter ring!
                    rg["broken"] = True
                    self.spawn_ring_shatter(self.cx, self.cy, rg["r"], rg["color"], count=48)
                    b.color = rg["color"]
                    self.sound.add(self.t, _scale_freq(self.note_step, base_midi=60), kind="shatter", gain=0.65)
                    self.note_step += 1
                    self.active_idx += 1
                    if self.active_idx >= len(self.rings):
                        self.clear_timer = 0.9
                elif dist <= rg["r"] and dist + b.r >= rg["r"] and not _in_gap(ang, rg["angle"], rg["gap"]):
                    nx = dx / max(1e-6, dist)
                    ny = dy / max(1e-6, dist)
                    vn = b.vx * nx + b.vy * ny
                    if vn > 0:
                        b.vx -= 2.02 * vn * nx
                        b.vy -= 2.02 * vn * ny
                        b.vx, b.vy = _clamp_speed(b.vx, b.vy, min_s=min_spd, max_s=max_spd)
                        b.x = self.cx + nx * (rg["r"] - b.r - 0.5)
                        b.y = self.cy + ny * (rg["r"] - b.r - 0.5)
                        self.spawn_sparks(self.cx + nx * rg["r"], self.cy + ny * rg["r"], rg["color"], count=8, life=0.35)
                        self.sound.add(self.t, _scale_freq(max(0, self.note_step), base_midi=52), kind="pop", gain=0.32)
            else:
                # 0.9s victory flight inside big outer circle R
                if dist + b.r >= self.R:
                    nx = dx / max(1e-6, dist)
                    ny = dy / max(1e-6, dist)
                    vn = b.vx * nx + b.vy * ny
                    if vn > 0:
                        b.vx -= 2.0 * vn * nx
                        b.vy -= 2.0 * vn * ny
                        b.x = self.cx + nx * (self.R - b.r - 0.5)
                        b.y = self.cy + ny * (self.R - b.r - 0.5)
                        self.spawn_sparks(self.cx + nx * self.R, self.cy + ny * self.R, b.color, count=10, life=0.35)
                self.clear_timer -= sdt
                if self.clear_timer <= 0:
                    self._init_level()
                    break

        self.ball.trail.append((self.ball.x, self.ball.y))
        if len(self.ball.trail) > 14:
            self.ball.trail.pop(0)
        self.update_fx(dt)

    def render(self, canvas: np.ndarray, glow: np.ndarray, txt: _TextRenderer) -> None:
        rem = len(self.rings) - self.active_idx
        txt.draw_centered(canvas, str(rem), self.cx, self.cy, int(112 * self.scale), (110, 122, 155), opacity=0.42)

        if self.active_idx >= len(self.rings):
            cv2.circle(canvas, (int(self.cx), int(self.cy)), int(self.R), (120, 130, 170), 4, cv2.LINE_AA)

        for idx, rg in enumerate(self.rings):
            if rg["broken"]:
                continue
            th = rg["thick"] + (2 if idx == self.active_idx else 0)
            _draw_arc_with_gap(canvas, self.cx, self.cy, rg["r"], rg["angle"], rg["gap"], rg["color"], th)
            if idx == self.active_idx:
                _draw_arc_with_gap(glow, self.cx, self.cy, rg["r"], rg["angle"], rg["gap"], rg["color"], th + 2)

        _draw_ball(canvas, glow, self.ball, draw_trail=True)
        self.draw_fx(canvas, glow, txt)


# ===== 2. Размножение (multiply) =====
class _MultiplySim(_BaseSim):
    def __init__(self, w: int, h: int, seed: Optional[int] = None) -> None:
        super().__init__(w, h, seed)
        self.gap_width = self.rng.uniform(0.45, 0.65)
        self.gap_angle = self.rng.uniform(0, math.tau)
        self.omega = self.rng.uniform(0.8, 1.6) * self.rng.choice([-1, 1])
        self.cap = self.rng.randint(120, 200)
        self.ring_color = _hsv_bgr(self.rng.uniform(180, 290), 0.75, 0.95)
        self.note_step = 0
        self.balls: list[_Ball] = []
        for _ in range(self.rng.randint(3, 6)):
            self._spawn_center_ball()

    def _spawn_center_ball(self) -> None:
        spd = self.rng.uniform(420.0, 620.0) * self.scale
        ang = self.rng.uniform(0, math.tau)
        self.balls.append(
            _Ball(
                x=self.cx + self.rng.uniform(-12, 12),
                y=self.cy + self.rng.uniform(-12, 12),
                vx=math.cos(ang) * spd,
                vy=math.sin(ang) * spd,
                r=self.rng.uniform(11.0, 15.0) * max(0.45, self.scale),
                color=_hsv_bgr(self.rng.uniform(0, 360)),
            )
        )

    def step(self, dt: float) -> None:
        substeps = 3
        sdt = dt / substeps
        grav = 260.0 * self.scale
        min_spd = 360.0 * self.scale
        max_spd = 860.0 * self.scale

        for _ in range(substeps):
            self.t += sdt
            self.gap_angle = (self.gap_angle + self.omega * sdt) % math.tau
            escaped = 0
            kept: list[_Ball] = []

            for b in self.balls:
                b.vy += grav * sdt
                b.vx, b.vy = _clamp_speed(b.vx, b.vy, min_s=min_spd, max_s=max_spd)
                b.x += b.vx * sdt
                b.y += b.vy * sdt

                dx = b.x - self.cx
                dy = b.y - self.cy
                dist = math.hypot(dx, dy)
                ang = math.atan2(dy, dx)

                if dist >= self.R + b.r * 0.45:
                    self.spawn_sparks(b.x, b.y, b.color, count=18, life=0.45)
                    self.sound.add(self.t, _scale_freq(self.note_step % 16, base_midi=62), kind="note", gain=0.5)
                    self.note_step += 1
                    escaped += 1
                    continue

                if dist <= self.R and dist + b.r >= self.R and not _in_gap(ang, self.gap_angle, self.gap_width):
                    nx = dx / max(1e-6, dist)
                    ny = dy / max(1e-6, dist)
                    vn = b.vx * nx + b.vy * ny
                    if vn > 0:
                        b.vx -= 2.0 * vn * nx
                        b.vy -= 2.0 * vn * ny
                        b.x = self.cx + nx * (self.R - b.r - 0.5)
                        b.y = self.cy + ny * (self.R - b.r - 0.5)
                        if len(self.balls) <= 24:
                            self.sound.add(self.t, _scale_freq((self.note_step + len(kept)) % 12, base_midi=50), kind="pop", gain=0.22)
                kept.append(b)

            self.balls = kept
            for _ in range(escaped):
                add_n = 2 if len(self.balls) < self.cap else 1
                for _ in range(add_n):
                    self._spawn_center_ball()

        keep_trails = len(self.balls) <= 12
        for b in self.balls:
            if keep_trails:
                b.trail.append((b.x, b.y))
                if len(b.trail) > 10:
                    b.trail.pop(0)
            else:
                b.trail.clear()
        self.update_fx(dt)

    def render(self, canvas: np.ndarray, glow: np.ndarray, txt: _TextRenderer) -> None:
        txt.draw_centered(canvas, str(len(self.balls)), self.cx, self.cy, int(124 * self.scale), (120, 134, 175), opacity=0.45)
        th = max(5, int(round(7 * self.scale)))
        _draw_arc_with_gap(canvas, self.cx, self.cy, self.R, self.gap_angle, self.gap_width, self.ring_color, th)
        _draw_arc_with_gap(glow, self.cx, self.cy, self.R, self.gap_angle, self.gap_width, self.ring_color, th + 2)

        draw_trails = len(self.balls) <= 12
        for b in self.balls:
            _draw_ball(canvas, glow, b, draw_trail=draw_trails)
        self.draw_fx(canvas, glow, txt)


# ===== 3. Попади в просвет (gap) =====
class _GapSim(_BaseSim):
    def __init__(self, w: int, h: int, seed: Optional[int] = None) -> None:
        super().__init__(w, h, seed)
        self.level = 1
        self.total_score = 0
        self.rings: list[dict] = []
        self.active_idx = 0
        self.next_level_timer = 0.0
        self.ball = _Ball(self.cx, self.cy, 0, 0, 15, (255, 255, 255))
        self._init_level()

    def _init_level(self) -> None:
        n = self.rng.randint(5, 8)
        base_gap = max(0.06, 0.16 * (0.85 ** (self.level - 1)))
        spd_mult = 1.0 + 0.16 * (self.level - 1)
        hue0 = (self.level * 53.0 + self.rng.uniform(0, 60)) % 360.0
        self.rings = []
        for i in range(n):
            frac = i / max(1, n - 1)
            rr = (0.26 + 0.74 * frac) * self.R
            omega = self.rng.uniform(0.65, 1.35) * spd_mult * (1 if i % 2 == 0 else -1)
            self.rings.append(
                {
                    "r": rr,
                    "gap": base_gap,
                    "angle": self.rng.uniform(0, math.tau),
                    "omega": omega,
                    "color": _hsv_bgr(hue0 + 210 * frac),
                    "broken": False,
                }
            )
        self.active_idx = 0
        self.next_level_timer = 0.0
        spd = 520.0 * self.scale
        ang = self.rng.uniform(0, math.tau)
        self.ball = _Ball(
            x=self.cx,
            y=self.cy,
            vx=math.cos(ang) * spd,
            vy=math.sin(ang) * spd,
            r=15.0 * max(0.45, self.scale),
            color=(255, 255, 255),
        )

    def step(self, dt: float) -> None:
        substeps = 4
        sdt = dt / substeps
        grav = 850.0 * self.scale
        min_spd = 430.0 * self.scale
        max_spd = 1050.0 * self.scale

        for _ in range(substeps):
            self.t += sdt
            if self.next_level_timer > 0:
                self.next_level_timer -= sdt
                if self.next_level_timer <= 0:
                    self.level += 1
                    self._init_level()
                continue

            for rg in self.rings:
                if not rg["broken"]:
                    rg["angle"] = (rg["angle"] + rg["omega"] * sdt) % math.tau

            b = self.ball
            b.vy += grav * sdt
            b.vx, b.vy = _clamp_speed(b.vx, b.vy, min_s=min_spd, max_s=max_spd)
            b.x += b.vx * sdt
            b.y += b.vy * sdt

            dx = b.x - self.cx
            dy = b.y - self.cy
            dist = math.hypot(dx, dy)
            ang = math.atan2(dy, dx)

            if self.active_idx < len(self.rings):
                rg = self.rings[self.active_idx]
                if dist >= rg["r"] + b.r * 0.55:
                    # Scored pass-through!
                    rg["broken"] = True
                    pts = (self.active_idx + 1) * self.level
                    self.total_score += pts
                    self.floats.append(_FloatingText(b.x, b.y, f"+{pts}", (80, 255, 190), life=1.2, max_life=1.2))
                    self.spawn_ring_shatter(self.cx, self.cy, rg["r"], rg["color"], count=44)
                    self.sound.add(self.t, _scale_freq(self.active_idx + self.level, base_midi=62), kind="shatter", gain=0.68)
                    self.active_idx += 1
                    if self.active_idx >= len(self.rings):
                        self.spawn_sparks(self.cx, self.cy, (100, 240, 255), count=110, speed_max=480, life=0.9)
                        self.sound.add(self.t, 180.0, kind="explosion", gain=0.8)
                        self.next_level_timer = 1.0
                elif dist <= rg["r"] and dist + b.r >= rg["r"] and not _in_gap(ang, rg["angle"], rg["gap"]):
                    nx = dx / max(1e-6, dist)
                    ny = dy / max(1e-6, dist)
                    vn = b.vx * nx + b.vy * ny
                    if vn > 0:
                        b.vx -= 2.02 * vn * nx
                        b.vy -= 2.02 * vn * ny
                        b.vx, b.vy = _clamp_speed(b.vx, b.vy, min_s=min_spd, max_s=max_spd)
                        b.x = self.cx + nx * (rg["r"] - b.r - 0.5)
                        b.y = self.cy + ny * (rg["r"] - b.r - 0.5)
                        # Miss widens gap by +0.03 rad and sparks fly from BOTH gap edges!
                        rg["gap"] = min(math.pi * 1.1, rg["gap"] + 0.03)
                        for sign in (-1.0, 1.0):
                            ea = rg["angle"] + sign * rg["gap"] * 0.5
                            self.spawn_sparks(
                                self.cx + math.cos(ea) * rg["r"],
                                self.cy + math.sin(ea) * rg["r"],
                                (90, 235, 255),
                                count=5,
                                speed_max=220,
                                life=0.35,
                            )
                        self.sound.add(self.t, _scale_freq(self.active_idx, base_midi=50), kind="pop", gain=0.34)

        self.ball.trail.append((self.ball.x, self.ball.y))
        if len(self.ball.trail) > 12:
            self.ball.trail.pop(0)
        self.update_fx(dt)

    def render(self, canvas: np.ndarray, glow: np.ndarray, txt: _TextRenderer) -> None:
        txt.draw_centered(canvas, str(self.total_score), self.cx, self.cy - 18 * self.scale, int(92 * self.scale), (240, 245, 255), opacity=0.58)
        txt.draw_centered(canvas, f"уровень {self.level}", self.cx, self.cy + 40 * self.scale, int(24 * self.scale), (175, 190, 235), opacity=0.78)

        for idx, rg in enumerate(self.rings):
            if rg["broken"]:
                continue
            th = max(4, int(round((7 if idx == self.active_idx else 5) * self.scale)))
            _draw_arc_with_gap(canvas, self.cx, self.cy, rg["r"], rg["angle"], rg["gap"], rg["color"], th)
            if idx == self.active_idx:
                _draw_arc_with_gap(glow, self.cx, self.cy, rg["r"], rg["angle"], rg["gap"], rg["color"], th + 2)

        if self.next_level_timer <= 0:
            _draw_ball(canvas, glow, self.ball, draw_trail=True)
        self.draw_fx(canvas, glow, txt)


# ===== 4. Растущий шар (grow) =====
class _GrowSim(_BaseSim):
    def __init__(self, w: int, h: int, seed: Optional[int] = None) -> None:
        super().__init__(w, h, seed)
        self.hue = self.rng.uniform(0, 360)
        self.bounces = 0
        self.ball = _Ball(self.cx, self.cy, 0, 0, 15, (255, 255, 255))
        self._init_round()

    def _init_round(self) -> None:
        self.hue = (self.hue + self.rng.uniform(75, 165)) % 360.0
        self.bounces = 0
        spd = 480.0 * self.scale
        ang = self.rng.uniform(0.3, math.tau - 0.3)
        self.ball = _Ball(
            x=self.cx,
            y=self.cy - self.R * 0.15,
            vx=math.cos(ang) * spd,
            vy=math.sin(ang) * spd,
            r=15.0 * max(0.45, self.scale),
            color=_hsv_bgr(self.hue),
        )

    def step(self, dt: float) -> None:
        substeps = 4
        sdt = dt / substeps
        grav = 800.0 * self.scale
        min_spd = 420.0 * self.scale
        max_spd = 980.0 * self.scale

        for _ in range(substeps):
            self.t += sdt
            b = self.ball
            b.vy += grav * sdt
            b.vx, b.vy = _clamp_speed(b.vx, b.vy, min_s=0.0, max_s=max_spd)
            b.x += b.vx * sdt
            b.y += b.vy * sdt

            dx = b.x - self.cx
            dy = b.y - self.cy
            dist = math.hypot(dx, dy)
            if dist + b.r >= self.R:
                nx = dx / max(1e-6, dist)
                ny = dy / max(1e-6, dist)
                vn = b.vx * nx + b.vy * ny
                if vn > 0:
                    # Slight random tangent kick so the big ball stays lively
                    b.vx -= 2.02 * vn * nx + self.rng.uniform(-35, 35) * self.scale
                    b.vy -= 2.02 * vn * ny
                    b.vx, b.vy = _clamp_speed(b.vx, b.vy, min_s=min_spd, max_s=max_spd)
                    b.r *= 1.045
                    self.bounces += 1
                    b.x = self.cx + nx * max(0.0, self.R - b.r - 0.5)
                    b.y = self.cy + ny * max(0.0, self.R - b.r - 0.5)

                    contact_x = self.cx + nx * self.R
                    contact_y = self.cy + ny * self.R
                    self.spawn_sparks(contact_x, contact_y, b.color, count=14, life=0.45)
                    note_step = self.bounces // 3
                    self.sound.add(self.t, _scale_freq(note_step, base_midi=57), kind="note", gain=0.55)

                    if b.r >= 0.82 * self.R:
                        # Huge 160-particle explosion!
                        self.spawn_sparks(self.cx, self.cy, b.color, count=160, speed_min=100, speed_max=540, r_max=6.5, life=0.95)
                        self.sound.add(self.t, 160.0, kind="explosion", gain=0.9)
                        self._init_round()
                        break

        self.ball.trail.append((self.ball.x, self.ball.y))
        if len(self.ball.trail) > 10:
            self.ball.trail.pop(0)
        self.update_fx(dt)

    def render(self, canvas: np.ndarray, glow: np.ndarray, txt: _TextRenderer) -> None:
        ring_col = _hsv_bgr((self.hue + 35) % 360, 0.75, 0.95)
        th = max(5, int(round(7 * self.scale)))
        cv2.circle(canvas, (int(self.cx), int(self.cy)), int(self.R), ring_col, th, cv2.LINE_AA)
        cv2.circle(glow, (int(self.cx), int(self.cy)), int(self.R), ring_col, th + 2, cv2.LINE_AA)
        txt.draw_centered(canvas, str(self.bounces), self.cx, self.cy, int(118 * self.scale), (130, 145, 185), opacity=0.4)
        _draw_ball(canvas, glow, self.ball, draw_trail=True)
        self.draw_fx(canvas, glow, txt)


# ===== 5. Ловушки-размножители (traps) =====
class _TrapsSim(_BaseSim):
    def __init__(self, w: int, h: int, seed: Optional[int] = None) -> None:
        super().__init__(w, h, seed)
        self.cy = h * 0.46
        self.R = min(w, h) * 0.40
        self.scale = self.R / 400.0
        self.trap_r = self.rng.uniform(0.32, 0.38) * self.R
        self.offset = self.rng.uniform(0.55, 0.70) * self.trap_r
        self.cap = self.rng.randint(110, 170)
        self.traps = [
            {
                "cx": self.cx - self.offset,
                "cy": self.cy,
                "r": self.trap_r,
                "gap": self.rng.uniform(0.70, 0.95),
                "angle": self.rng.uniform(0, math.tau),
                "omega": self.rng.uniform(1.1, 1.8),
                "color": (120, 220, 255),
            },
            {
                "cx": self.cx + self.offset,
                "cy": self.cy,
                "r": self.trap_r,
                "gap": self.rng.uniform(0.70, 0.95),
                "angle": self.rng.uniform(0, math.tau),
                "omega": -self.rng.uniform(1.1, 1.8),
                "color": (255, 110, 220),
            },
        ]
        self.note_step = 0
        self.balls: list[_Ball] = []
        self._reset_balls()

    def _reset_balls(self) -> None:
        self.balls = []
        starts = [
            (self.cx, self.cy),
            (self.cx + 35 * self.scale, self.cy - self.R * 0.42),
        ]
        for sx, sy in starts:
            ang = self.rng.uniform(0, math.tau)
            spd = 420.0 * self.scale
            self.balls.append(
                _Ball(
                    x=sx,
                    y=sy,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd,
                    r=11.5 * max(0.4, self.scale),
                    color=_hsv_bgr(self.rng.uniform(0, 360)),
                    cooldown=0.45,
                )
            )

    def step(self, dt: float) -> None:
        substeps = 4
        sdt = dt / substeps
        grav = 350.0 * self.scale
        min_spd = 300.0 * self.scale
        max_spd = 840.0 * self.scale
        half_wall = 3.5 * max(0.8, self.scale)

        for _ in range(substeps):
            self.t += sdt
            for tr in self.traps:
                tr["angle"] = (tr["angle"] + tr["omega"] * sdt) % math.tau

            new_balls: list[_Ball] = []
            for b in self.balls:
                b.cooldown = max(0.0, b.cooldown - sdt)
                old_x, old_y = b.x, b.y
                b.vy += grav * sdt
                b.vx, b.vy = _clamp_speed(b.vx, b.vy, min_s=min_spd, max_s=max_spd)
                b.x += b.vx * sdt
                b.y += b.vy * sdt

                # Outer boundary R
                dx = b.x - self.cx
                dy = b.y - self.cy
                dist = math.hypot(dx, dy)
                if dist + b.r >= self.R:
                    nx = dx / max(1e-6, dist)
                    ny = dy / max(1e-6, dist)
                    vn = b.vx * nx + b.vy * ny
                    if vn > 0:
                        b.vx -= 2.0 * vn * nx
                        b.vy -= 2.0 * vn * ny
                    b.x = self.cx + nx * (self.R - b.r - 0.5)
                    b.y = self.cy + ny * (self.R - b.r - 0.5)

                # Thin two-sided arc wall collision for both trap arcs
                for tr in self.traps:
                    tdx = b.x - tr["cx"]
                    tdy = b.y - tr["cy"]
                    tdist = math.hypot(tdx, tdy)
                    tang = math.atan2(tdy, tdx)
                    if abs(tdist - tr["r"]) < (b.r + half_wall) and not _in_gap(tang, tr["angle"], tr["gap"]):
                        old_d = math.hypot(old_x - tr["cx"], old_y - tr["cy"])
                        nx = tdx / max(1e-6, tdist)
                        ny = tdy / max(1e-6, tdist)
                        vn = b.vx * nx + b.vy * ny
                        if old_d < tr["r"]:
                            # Inside hitting outward
                            if vn > 0:
                                b.vx -= 2.0 * vn * nx
                                b.vy -= 2.0 * vn * ny
                            target_d = max(2.0, tr["r"] - b.r - half_wall)
                        else:
                            # Outside hitting inward
                            if vn < 0:
                                b.vx -= 2.0 * vn * nx
                                b.vy -= 2.0 * vn * ny
                            target_d = tr["r"] + b.r + half_wall
                        b.x = tr["cx"] + nx * target_d
                        b.y = tr["cy"] + ny * target_d
                        if len(self.balls) <= 24:
                            self.sound.add(self.t, _scale_freq((self.note_step + 2) % 12, base_midi=52), kind="pop", gain=0.22)

                # Trapped inside BOTH arcs simultaneously -> split!
                d0 = math.hypot(b.x - self.traps[0]["cx"], b.y - self.traps[0]["cy"])
                d1 = math.hypot(b.x - self.traps[1]["cx"], b.y - self.traps[1]["cy"])
                if d0 < (self.trap_r - b.r * 0.4) and d1 < (self.trap_r - b.r * 0.4) and b.cooldown <= 0.0:
                    b.cooldown = 0.8
                    scatter = self.rng.uniform(-0.55, 0.55)
                    ca, sa = math.cos(scatter), math.sin(scatter)
                    nvx = -(b.vx * ca - b.vy * sa)
                    nvy = -(b.vx * sa + b.vy * ca)
                    nvx, nvy = _clamp_speed(nvx, nvy, min_s=min_spd, max_s=max_spd)
                    new_col = _hsv_bgr(self.rng.uniform(0, 360))
                    new_balls.append(_Ball(b.x, b.y, nvx, nvy, b.r, new_col, cooldown=0.8))
                    self.spawn_sparks(b.x, b.y, new_col, count=10, life=0.35)
                    self.sound.add(self.t, _scale_freq(self.note_step % 16, base_midi=64), kind="note", gain=0.45)
                    self.note_step += 1

            if new_balls:
                self.balls.extend(new_balls)
                if len(self.balls) >= self.cap:
                    for bb in self.balls[:60]:
                        self.spawn_sparks(bb.x, bb.y, bb.color, count=3, speed_max=420, life=0.7)
                    self.sound.add(self.t, 150.0, kind="explosion", gain=0.85)
                    self._reset_balls()
                    break

        self.update_fx(dt)

    def render(self, canvas: np.ndarray, glow: np.ndarray, txt: _TextRenderer) -> None:
        cv2.circle(canvas, (int(self.cx), int(self.cy)), int(self.R), (140, 155, 200), max(4, int(5 * self.scale)), cv2.LINE_AA)
        for tr in self.traps:
            th = max(4, int(round(6 * self.scale)))
            _draw_arc_with_gap(canvas, tr["cx"], tr["cy"], tr["r"], tr["angle"], tr["gap"], tr["color"], th)
            _draw_arc_with_gap(glow, tr["cx"], tr["cy"], tr["r"], tr["angle"], tr["gap"], tr["color"], th + 2)

        for b in self.balls:
            _draw_ball(canvas, glow, b, draw_trail=False)

        txt.draw_centered(canvas, str(len(self.balls)), self.cx, self.h - 52 * self.scale, int(68 * self.scale), (235, 240, 255), opacity=0.92)
        self.draw_fx(canvas, glow, txt)


# ===== 6. Шахта с шипами (spikes) =====
class _SpikesSim(_BaseSim):
    def __init__(self, w: int, h: int, seed: Optional[int] = None) -> None:
        super().__init__(w, h, seed)
        self.shaft_w = self.rng.uniform(1.24, 1.48) * self.R
        self.tooth_h = self.rng.uniform(55.0, 80.0) * self.scale
        self.tooth_d = self.rng.uniform(32.0, 52.0) * self.scale
        self.exit_w = self.rng.uniform(60.0, 84.0) * self.scale
        self.cap = self.rng.randint(70, 110)

        self.top_y = h * 0.11
        self.funnel_y = h * 0.78
        self.exit_y = h * 0.93
        self.left_x = self.cx - self.shaft_w * 0.5
        self.right_x = self.cx + self.shaft_w * 0.5

        self.segments: list[tuple[float, float, float, float]] = []
        self.bucket_h = 60.0
        self.buckets: dict[int, list[tuple[float, float, float, float]]] = {}
        self._build_walls()

        self.note_step = 0
        self.balls: list[_Ball] = []
        for _ in range(3):
            self._spawn_top_ball()

    def _add_seg(self, x1: float, y1: float, x2: float, y2: float) -> None:
        seg = (x1, y1, x2, y2)
        self.segments.append(seg)
        b0 = int(min(y1, y2) // self.bucket_h)
        b1 = int(max(y1, y2) // self.bucket_h)
        for bi in range(b0, b1 + 1):
            self.buckets.setdefault(bi, []).append(seg)

    def _build_walls(self) -> None:
        # Left sawtooth
        y = self.top_y
        prev = (self.left_x, y)
        while y + self.tooth_h <= self.funnel_y:
            mid = (self.left_x + self.tooth_d, y + self.tooth_h * 0.5)
            nxt = (self.left_x, y + self.tooth_h)
            self._add_seg(prev[0], prev[1], mid[0], mid[1])
            self._add_seg(mid[0], mid[1], nxt[0], nxt[1])
            prev = nxt
            y += self.tooth_h
        # Left funnel to exit
        self._add_seg(prev[0], prev[1], self.cx - self.exit_w * 0.5, self.exit_y)

        # Right sawtooth (half-phase shifted for fun ricochets)
        y = self.top_y
        prev = (self.right_x, y)
        while y + self.tooth_h <= self.funnel_y:
            mid = (self.right_x - self.tooth_d, y + self.tooth_h * 0.5)
            nxt = (self.right_x, y + self.tooth_h)
            self._add_seg(prev[0], prev[1], mid[0], mid[1])
            self._add_seg(mid[0], mid[1], nxt[0], nxt[1])
            prev = nxt
            y += self.tooth_h
        # Right funnel to exit
        self._add_seg(prev[0], prev[1], self.cx + self.exit_w * 0.5, self.exit_y)

    def _spawn_top_ball(self) -> None:
        spread = (self.shaft_w - self.tooth_d * 2.4) * 0.42
        self.balls.append(
            _Ball(
                x=self.cx + self.rng.uniform(-spread, spread),
                y=self.top_y + self.rng.uniform(4, 24),
                vx=self.rng.uniform(-160, 160) * self.scale,
                vy=self.rng.uniform(30, 120) * self.scale,
                r=self.rng.uniform(10.0, 14.0) * max(0.45, self.scale),
                color=_hsv_bgr(self.rng.uniform(0, 360)),
            )
        )

    def step(self, dt: float) -> None:
        substeps = 4
        sdt = dt / substeps
        grav = 900.0 * self.scale
        restitution = 0.92
        max_spd = 1150.0 * self.scale

        for _ in range(substeps):
            self.t += sdt
            exited = 0
            kept: list[_Ball] = []

            for b in self.balls:
                b.vy += grav * sdt
                b.vx, b.vy = _clamp_speed(b.vx, b.vy, max_s=max_spd)
                b.x += b.vx * sdt
                b.y += b.vy * sdt

                if b.y >= self.exit_y + b.r * 0.35:
                    self.spawn_sparks(b.x, self.exit_y, (70, 255, 110), count=16, speed_max=300, life=0.45)
                    self.sound.add(self.t, _scale_freq(self.note_step % 16, base_midi=64), kind="note", gain=0.48)
                    self.note_step += 1
                    exited += 1
                    continue

                # Check only wall segments in ball's horizontal 60px band buckets
                b0 = int((b.y - b.r) // self.bucket_h)
                b1 = int((b.y + b.r) // self.bucket_h)
                seen: set[tuple[float, float, float, float]] = set()
                for bi in range(b0, b1 + 1):
                    for seg in self.buckets.get(bi, ()):
                        if seg in seen:
                            continue
                        seen.add(seg)
                        x1, y1, x2, y2 = seg
                        sx, sy = x2 - x1, y2 - y1
                        len2 = sx * sx + sy * sy
                        if len2 < 1e-6:
                            continue
                        t_proj = max(0.0, min(1.0, ((b.x - x1) * sx + (b.y - y1) * sy) / len2))
                        px = x1 + t_proj * sx
                        py = y1 + t_proj * sy
                        dx = b.x - px
                        dy = b.y - py
                        d = math.hypot(dx, dy)
                        if d < b.r and d > 1e-6:
                            nx, ny = dx / d, dy / d
                            b.x = px + nx * (b.r + 0.3)
                            b.y = py + ny * (b.r + 0.3)
                            vn = b.vx * nx + b.vy * ny
                            if vn < 0:
                                b.vx -= (1.0 + restitution) * vn * nx
                                b.vy -= (1.0 + restitution) * vn * ny
                                # Tiny horizontal nudge to prevent dead vertical stalls on tips
                                if abs(b.vx) < 25.0:
                                    b.vx += self.rng.choice([-45.0, 45.0]) * self.scale
                                if len(self.balls) <= 20 and abs(vn) > 90.0 * self.scale:
                                    self.sound.add(self.t, _scale_freq(self.note_step % 12, base_midi=54), kind="pop", gain=0.18)

                # Keep inside horizontal safety bounds
                if b.x < self.left_x + b.r:
                    b.x = self.left_x + b.r
                    b.vx = abs(b.vx) * restitution
                elif b.x > self.right_x - b.r:
                    b.x = self.right_x - b.r
                    b.vx = -abs(b.vx) * restitution
                if b.y < self.top_y - 20:
                    b.y = self.top_y - 20
                    b.vy = abs(b.vy) * 0.5
                kept.append(b)

            self.balls = kept
            for _ in range(exited):
                add_n = 2 if len(self.balls) < self.cap else 1
                for _ in range(add_n):
                    self._spawn_top_ball()

        self.update_fx(dt)

    def render(self, canvas: np.ndarray, glow: np.ndarray, txt: _TextRenderer) -> None:
        wall_col = (210, 130, 255)
        th = max(4, int(round(5 * self.scale)))
        for x1, y1, x2, y2 in self.segments:
            p1 = (int(round(x1)), int(round(y1)))
            p2 = (int(round(x2)), int(round(y2)))
            cv2.line(canvas, p1, p2, wall_col, th, cv2.LINE_AA)
            cv2.line(glow, p1, p2, wall_col, th + 1, cv2.LINE_AA)

        # Green glowing exit
        ex1 = (int(round(self.cx - self.exit_w * 0.5)), int(round(self.exit_y)))
        ex2 = (int(round(self.cx + self.exit_w * 0.5)), int(round(self.exit_y)))
        cv2.line(canvas, ex1, ex2, (70, 255, 110), th + 3, cv2.LINE_AA)
        cv2.line(glow, ex1, ex2, (70, 255, 110), th + 7, cv2.LINE_AA)

        for b in self.balls:
            _draw_ball(canvas, glow, b, draw_trail=False)

        txt.draw_centered(canvas, str(len(self.balls)), self.cx, self.h * 0.055, int(56 * self.scale), (235, 245, 255), opacity=0.92)
        self.draw_fx(canvas, glow, txt)


# ===== 7. Гонка шариков (race) =====
class _RaceSim(_BaseSim):
    def __init__(self, w: int, h: int, seed: Optional[int] = None) -> None:
        super().__init__(w, h, seed)
        self.cy = h * 0.54
        self.R = min(w, h) * 0.40
        self.scale = self.R / 400.0
        self.arcs = [
            {"r": 0.34 * self.R, "phase": 0.0, "omega": self.rng.uniform(0.15, 0.35), "base": math.pi * 0.5, "amp": 0.65, "color": (190, 140, 255)},
            {"r": 0.50 * self.R, "phase": 1.1, "omega": -self.rng.uniform(0.15, 0.35), "base": math.pi * 0.5, "amp": 0.65, "color": (255, 195, 110)},
            {"r": 0.66 * self.R, "phase": 2.2, "omega": self.rng.uniform(0.15, 0.35), "base": math.pi * 0.5, "amp": 0.65, "color": (120, 230, 255)},
        ]
        palette = [
            (95, 95, 255),   # x1 Coral Red
            (255, 215, 65),  # x2 Electric Cyan
            (95, 240, 120),  # x3 Neon Green
            (60, 225, 255),  # x4 Gold Yellow
        ]
        self.balls: list[_Ball] = []
        for idx in range(4):
            ang = (idx * 0.5 + 0.25) * math.pi
            spd = 520.0 * self.scale
            self.balls.append(
                _Ball(
                    x=self.cx + math.cos(ang) * self.R * 0.22,
                    y=self.cy - self.R * 0.15 + math.sin(ang) * self.R * 0.15,
                    vx=math.cos(ang + 1.0) * spd,
                    vy=math.sin(ang + 1.0) * spd,
                    r=21.0 * max(0.45, self.scale),
                    color=palette[idx],
                    mult=idx + 1,
                    score=0,
                )
            )
        self.mult_freqs = {1: 523.25, 2: 659.25, 3: 783.99, 4: 987.77}

    def step(self, dt: float) -> None:
        substeps = 4
        sdt = dt / substeps
        grav = 800.0 * self.scale
        min_spd = 450.0 * self.scale
        max_spd = 1000.0 * self.scale
        half_wall = 4.0 * max(0.8, self.scale)

        for _ in range(substeps):
            self.t += sdt
            for arc in self.arcs:
                arc["phase"] += arc["omega"] * sdt
                arc["gap_center"] = arc["base"] + math.sin(arc["phase"]) * arc["amp"]

            for b in self.balls:
                old_x, old_y = b.x, b.y
                b.vy += grav * sdt
                b.vx, b.vy = _clamp_speed(b.vx, b.vy, min_s=min_spd, max_s=max_spd)
                b.x += b.vx * sdt
                b.y += b.vy * sdt

                # Outer circle hit
                dx = b.x - self.cx
                dy = b.y - self.cy
                dist = math.hypot(dx, dy)
                if dist + b.r >= self.R:
                    nx = dx / max(1e-6, dist)
                    ny = dy / max(1e-6, dist)
                    vn = b.vx * nx + b.vy * ny
                    if vn > 0:
                        b.vx -= 2.0 * vn * nx
                        b.vy -= 2.0 * vn * ny
                        b.vx, b.vy = _clamp_speed(b.vx, b.vy, min_s=min_spd, max_s=max_spd)
                        b.score += b.mult
                        self.spawn_sparks(self.cx + nx * self.R, self.cy + ny * self.R, b.color, count=7, life=0.32)
                        self.sound.add(self.t, self.mult_freqs[b.mult], kind="note", gain=0.4)
                    b.x = self.cx + nx * (self.R - b.r - 0.5)
                    b.y = self.cy + ny * (self.R - b.r - 0.5)

                # Semicircular downward-open arcs (gap_width = pi)
                ang = math.atan2(dy, dx)
                for arc in self.arcs:
                    if abs(dist - arc["r"]) < (b.r + half_wall) and not _in_gap(ang, arc["gap_center"], math.pi):
                        old_d = math.hypot(old_x - self.cx, old_y - self.cy)
                        nx = dx / max(1e-6, dist)
                        ny = dy / max(1e-6, dist)
                        vn = b.vx * nx + b.vy * ny
                        hit = False
                        if old_d < arc["r"]:
                            if vn > 0:
                                b.vx -= 2.0 * vn * nx
                                b.vy -= 2.0 * vn * ny
                                hit = True
                            target_d = max(2.0, arc["r"] - b.r - half_wall)
                        else:
                            if vn < 0:
                                b.vx -= 2.0 * vn * nx
                                b.vy -= 2.0 * vn * ny
                                hit = True
                            target_d = arc["r"] + b.r + half_wall
                        b.x = self.cx + nx * target_d
                        b.y = self.cy + ny * target_d
                        if hit:
                            b.score += b.mult
                            self.spawn_sparks(b.x, b.y, b.color, count=6, life=0.28)
                            self.sound.add(self.t, self.mult_freqs[b.mult], kind="note", gain=0.42)

            # Elastic ball-ball collisions
            for i in range(len(self.balls)):
                for j in range(i + 1, len(self.balls)):
                    b1, b2 = self.balls[i], self.balls[j]
                    dx = b2.x - b1.x
                    dy = b2.y - b1.y
                    d = math.hypot(dx, dy)
                    min_d = b1.r + b2.r
                    if 1e-6 < d < min_d:
                        nx, ny = dx / d, dy / d
                        overlap = (min_d - d) * 0.5
                        b1.x -= nx * overlap
                        b1.y -= ny * overlap
                        b2.x += nx * overlap
                        b2.y += ny * overlap
                        rvx, rvy = b2.vx - b1.vx, b2.vy - b1.vy
                        vn = rvx * nx + rvy * ny
                        if vn < 0:
                            b1.vx += vn * nx
                            b1.vy += vn * ny
                            b2.vx -= vn * nx
                            b2.vy -= vn * ny

        self.update_fx(dt)

    def render(self, canvas: np.ndarray, glow: np.ndarray, txt: _TextRenderer) -> None:
        th = max(4, int(round(6 * self.scale)))
        cv2.circle(canvas, (int(self.cx), int(self.cy)), int(self.R), (160, 175, 220), th, cv2.LINE_AA)
        for arc in self.arcs:
            _draw_arc_with_gap(canvas, self.cx, self.cy, arc["r"], arc["gap_center"], math.pi, arc["color"], th)
            _draw_arc_with_gap(glow, self.cx, self.cy, arc["r"], arc["gap_center"], math.pi, arc["color"], th + 2)

        for b in self.balls:
            _draw_ball(canvas, glow, b, draw_trail=False)
            txt.draw_centered(canvas, f"x{b.mult}", b.x, b.y, int(19 * max(0.45, self.scale)), (18, 22, 34))

        # Top row: 4 scores in ball colors, leader bigger!
        max_sc = max((b.score for b in self.balls), default=0)
        for idx, b in enumerate(self.balls):
            sx = self.w * (0.16 + idx * 0.226)
            sy = self.h * 0.068
            is_leader = b.score == max_sc and max_sc > 0
            fsize = int((44 if is_leader else 33) * max(0.45, self.scale))
            txt.draw_centered(canvas, f"x{b.mult}: {b.score}", sx, sy, fsize, b.color, opacity=1.0 if is_leader else 0.85)

        self.draw_fx(canvas, glow, txt)


# ===== 8. Плинко (plinko) =====
class _PlinkoSim(_BaseSim):
    def __init__(self, w: int, h: int, seed: Optional[int] = None) -> None:
        super().__init__(w, h, seed)
        self.rows = self.rng.randint(9, 12)
        self.peg_r = 5.0 * max(0.45, self.scale)
        self.step_x = (1.75 * self.R) / (self.rows + 2)
        self.step_y = (h * 0.56) / max(1, self.rows)
        self.top_peg_y = h * 0.16
        self.spawn_interval = self.rng.uniform(0.09, 0.15)
        self.spawn_timer = 0.0
        self.total_dropped = 0

        self.pegs_by_row: list[list[tuple[float, float]]] = []
        for k in range(self.rows):
            cnt = k + 3
            row_w = (cnt - 1) * self.step_x
            x0 = self.cx - row_w * 0.5
            y = self.top_peg_y + k * self.step_y
            self.pegs_by_row.append([(x0 + j * self.step_x, y) for j in range(cnt)])

        self.num_bins = self.rows + 1
        self.bins_top_y = self.top_peg_y + self.rows * self.step_y + 10 * self.scale
        self.bins_bot_y = h * 0.90
        self.bins_left_x = self.cx - (self.num_bins * self.step_x) * 0.5
        self.bin_counts = [0] * self.num_bins
        self.balls: list[_Ball] = []

    def _spawn_ball(self) -> None:
        if len(self.balls) >= 90:
            return
        self.total_dropped += 1
        self.balls.append(
            _Ball(
                x=self.cx + self.rng.uniform(-3.0, 3.0),
                y=self.top_peg_y - self.step_y * 0.65,
                vx=self.rng.uniform(-18.0, 18.0) * self.scale,
                vy=40.0 * self.scale,
                r=self.rng.uniform(7.0, 9.0) * max(0.45, self.scale),
                color=_hsv_bgr(self.rng.uniform(0, 360)),
            )
        )

    def step(self, dt: float) -> None:
        self.spawn_timer += dt
        while self.spawn_timer >= self.spawn_interval:
            self.spawn_timer -= self.spawn_interval
            self._spawn_ball()

        substeps = 3
        sdt = dt / substeps
        grav = 900.0 * self.scale
        rest = 0.45

        for _ in range(substeps):
            self.t += sdt
            kept: list[_Ball] = []
            for b in self.balls:
                b.vy += grav * sdt
                b.x += b.vx * sdt
                b.y += b.vy * sdt

                # Neighbor-only peg collisions
                row_est = int(round((b.y - self.top_peg_y) / max(1.0, self.step_y)))
                r_sum = b.r + self.peg_r
                for rk in range(max(0, row_est - 1), min(self.rows, row_est + 2)):
                    for px, py in self.pegs_by_row[rk]:
                        dx = b.x - px
                        if abs(dx) > r_sum:
                            continue
                        dy = b.y - py
                        if abs(dy) > r_sum:
                            continue
                        d = math.hypot(dx, dy)
                        if 1e-6 < d < r_sum:
                            nx, ny = dx / d, dy / d
                            b.x = px + nx * (r_sum + 0.3)
                            b.y = py + ny * (r_sum + 0.3)
                            vn = b.vx * nx + b.vy * ny
                            if vn < 0:
                                b.vx -= (1.0 + rest) * vn * nx
                                b.vy -= (1.0 + rest) * vn * ny
                            # Tiny random sideways kick on peg hit
                            b.vx += self.rng.uniform(-42.0, 42.0) * self.scale
                            self.sound.add(self.t, _scale_freq(rk, base_midi=66), kind="pop", gain=0.18)

                # Keep balls neatly inside the horizontal bin arena
                bins_right_x = self.bins_left_x + self.num_bins * self.step_x
                if b.x - b.r < self.bins_left_x:
                    b.x = self.bins_left_x + b.r
                    b.vx = abs(b.vx) * 0.55
                elif b.x + b.r > bins_right_x:
                    b.x = bins_right_x - b.r
                    b.vx = -abs(b.vx) * 0.55

                # Bin dividers & settling
                if b.y >= self.bins_top_y:
                    rel_x = b.x - self.bins_left_x
                    bi = max(0, min(self.num_bins - 1, int(rel_x // self.step_x)))
                    left_div = self.bins_left_x + bi * self.step_x
                    right_div = left_div + self.step_x
                    if b.x - b.r < left_div:
                        b.x = left_div + b.r
                        b.vx = abs(b.vx) * 0.4
                    elif b.x + b.r > right_div:
                        b.x = right_div - b.r
                        b.vx = -abs(b.vx) * 0.4

                    if b.y >= self.bins_bot_y - b.r:
                        self.bin_counts[bi] += 1
                        self.spawn_sparks(b.x, self.bins_bot_y - 6, b.color, count=6, speed_max=150, life=0.3)
                        self.sound.add(self.t, _scale_freq(abs(bi - self.num_bins // 2) + 4, base_midi=60), kind="note", gain=0.25)
                        continue
                kept.append(b)
            self.balls = kept

        self.update_fx(dt)

    def render(self, canvas: np.ndarray, glow: np.ndarray, txt: _TextRenderer) -> None:
        txt.draw_centered(canvas, str(self.total_dropped), self.cx, self.h * 0.06, int(56 * self.scale), (235, 242, 255), opacity=0.92)

        # Draw pegs
        pr = max(3, int(round(self.peg_r)))
        for row in self.pegs_by_row:
            for px, py in row:
                cv2.circle(canvas, (int(round(px)), int(round(py))), pr, (215, 225, 255), -1, cv2.LINE_AA)

        # Draw bins & Gaussian histogram bars
        max_cnt = max(1, max(self.bin_counts))
        bin_h = self.bins_bot_y - self.bins_top_y
        for bi in range(self.num_bins):
            x0 = self.bins_left_x + bi * self.step_x
            x1 = x0 + self.step_x
            cv2.line(canvas, (int(round(x0)), int(round(self.bins_top_y))), (int(round(x0)), int(round(self.bins_bot_y))), (115, 125, 165), 2, cv2.LINE_AA)

            cnt = self.bin_counts[bi]
            if cnt > 0:
                bar_h = (cnt / max_cnt) * (bin_h * 0.92)
                hue = 210 - (cnt / max_cnt) * 165
                col = _hsv_bgr(hue, 0.85, 0.95)
                pad = max(3, int(self.step_x * 0.12))
                p1 = (int(round(x0 + pad)), int(round(self.bins_bot_y - bar_h)))
                p2 = (int(round(x1 - pad)), int(round(self.bins_bot_y)))
                cv2.rectangle(canvas, p1, p2, col, -1)
                cv2.rectangle(glow, p1, p2, col, -1)

            txt.draw_centered(canvas, str(cnt), (x0 + x1) * 0.5, self.bins_bot_y + 24 * self.scale, int(20 * max(0.8, self.scale)), (215, 225, 245))

        # Rightmost divider & floor
        rx = int(round(self.bins_left_x + self.num_bins * self.step_x))
        cv2.line(canvas, (rx, int(round(self.bins_top_y))), (rx, int(round(self.bins_bot_y))), (115, 125, 165), 2, cv2.LINE_AA)
        cv2.line(canvas, (int(round(self.bins_left_x)), int(round(self.bins_bot_y))), (rx, int(round(self.bins_bot_y))), (145, 160, 205), 3, cv2.LINE_AA)

        for b in self.balls:
            _draw_ball(canvas, glow, b, draw_trail=False)
        self.draw_fx(canvas, glow, txt)


# ===== 9. Битва цветов (battle) =====
class _BattleSim(_BaseSim):
    def __init__(self, w: int, h: int, seed: Optional[int] = None) -> None:
        super().__init__(w, h, seed)
        self.grid_n = self.rng.choice([24, 28, 32])
        self.side = int(round(1.72 * self.R))
        self.side = max(240, min(int(min(w * 0.88, h * 0.78)), self.side))
        self.cell = self.side / self.grid_n
        self.x0 = int(round(self.cx - self.side * 0.5))
        self.y0 = int(round(self.h * 0.54 - self.side * 0.5))

        hue_a = self.rng.uniform(0, 360)
        hue_b = (hue_a + 180.0) % 360.0
        self.col_a = _hsv_bgr(hue_a, 0.82, 0.92)
        self.col_b = _hsv_bgr(hue_b, 0.82, 0.92)
        self.palette = np.array([self.col_a, self.col_b], dtype=np.uint8)

        # Left half = team A (0), Right half = team B (1)
        self.grid = np.zeros((self.grid_n, self.grid_n), dtype=np.uint8)
        self.grid[:, self.grid_n // 2 :] = 1

        ball_r = 0.42 * self.cell
        spd_a = self.rng.uniform(520.0, 680.0) * self.scale
        spd_b = self.rng.uniform(520.0, 680.0) * self.scale
        ang_a = self.rng.uniform(-0.9, 0.9)
        ang_b = math.pi + self.rng.uniform(-0.9, 0.9)

        # Team A ball lives on A cells, drawn in color B; Team B ball lives on B cells, drawn in color A
        self.balls = [
            _Ball(
                x=self.x0 + self.side * 0.25,
                y=self.y0 + self.side * 0.5,
                vx=math.cos(ang_a) * spd_a,
                vy=math.sin(ang_a) * spd_a,
                r=ball_r,
                color=self.col_b,
                team=0,
            ),
            _Ball(
                x=self.x0 + self.side * 0.75,
                y=self.y0 + self.side * 0.5,
                vx=math.cos(ang_b) * spd_b,
                vy=math.sin(ang_b) * spd_b,
                r=ball_r,
                color=self.col_a,
                team=1,
            ),
        ]
        self._sample_angles = [(math.cos(k * math.pi / 4.0), math.sin(k * math.pi / 4.0)) for k in range(8)]

    def step(self, dt: float) -> None:
        substeps = 4
        sdt = dt / substeps

        for _ in range(substeps):
            self.t += sdt
            for b in self.balls:
                # Tiny random angular drift so trajectories never get stuck in loops
                drift = self.rng.uniform(-0.012, 0.012)
                cd, sd = math.cos(drift), math.sin(drift)
                b.vx, b.vy = b.vx * cd - b.vy * sd, b.vx * sd + b.vy * cd

                b.x += b.vx * sdt
                b.y += b.vy * sdt

                # Outer square wall bounce
                if b.x - b.r < self.x0:
                    b.x = self.x0 + b.r
                    b.vx = abs(b.vx)
                elif b.x + b.r > self.x0 + self.side:
                    b.x = self.x0 + self.side - b.r
                    b.vx = -abs(b.vx)
                if b.y - b.r < self.y0:
                    b.y = self.y0 + b.r
                    b.vy = abs(b.vy)
                elif b.y + b.r > self.y0 + self.side:
                    b.y = self.y0 + self.side - b.r
                    b.vy = -abs(b.vy)

                # Check 8 perimeter points around circumference
                hit_x = False
                hit_y = False
                flipped = False
                for ox, oy in self._sample_angles:
                    px = b.x + ox * b.r
                    py = b.y + oy * b.r
                    gx = int((px - self.x0) // self.cell)
                    gy = int((py - self.y0) // self.cell)
                    if 0 <= gx < self.grid_n and 0 <= gy < self.grid_n:
                        if self.grid[gy, gx] != b.team:
                            self.grid[gy, gx] = b.team
                            flipped = True
                            cell_cx = self.x0 + (gx + 0.5) * self.cell
                            cell_cy = self.y0 + (gy + 0.5) * self.cell
                            if abs(b.x - cell_cx) >= abs(b.y - cell_cy):
                                hit_x = True
                            else:
                                hit_y = True

                if flipped:
                    if hit_x:
                        b.vx = -b.vx
                    if hit_y:
                        b.vy = -b.vy
                    if not hit_x and not hit_y:
                        b.vx = -b.vx
                    self.spawn_sparks(b.x, b.y, self.col_a if b.team == 0 else self.col_b, count=6, speed_max=180, life=0.28)
                    self.sound.add(self.t, 440.0 if b.team == 0 else 587.33, kind="pop", gain=0.3)

        self.update_fx(dt)

    def render(self, canvas: np.ndarray, glow: np.ndarray, txt: _TextRenderer) -> None:
        # Render grid cleanly as a NumPy texture
        tex_small = self.palette[self.grid]  # (grid_n, grid_n, 3) uint8 BGR
        tex = cv2.resize(tex_small, (self.side, self.side), interpolation=cv2.INTER_NEAREST)
        canvas[self.y0 : self.y0 + self.side, self.x0 : self.x0 + self.side] = tex

        # Crisp border around arena
        cv2.rectangle(canvas, (self.x0, self.y0), (self.x0 + self.side, self.y0 + self.side), (235, 240, 255), 4, cv2.LINE_AA)

        for b in self.balls:
            pos = (int(round(b.x)), int(round(b.y)))
            ri = max(4, int(round(b.r)))
            cv2.circle(canvas, pos, ri + 2, (15, 18, 28), -1, cv2.LINE_AA)
            cv2.circle(canvas, pos, ri, b.color, -1, cv2.LINE_AA)
            cv2.circle(glow, pos, ri + 1, b.color, -1, cv2.LINE_AA)

        count_a = int(np.sum(self.grid == 0))
        count_b = int(self.grid.size - count_a)
        top_y = self.y0 * 0.52
        fsz = int(48 * max(0.8, self.scale))
        txt.draw_centered(canvas, str(count_a), self.cx - 88 * self.scale, top_y, fsz, self.col_a)
        txt.draw_centered(canvas, ":", self.cx, top_y - 3, fsz, (235, 240, 255))
        txt.draw_centered(canvas, str(count_b), self.cx + 88 * self.scale, top_y, fsz, self.col_b)

        self.draw_fx(canvas, glow, txt)


_SIM_REGISTRY: dict[str, type[_BaseSim]] = {
    "rings": _RingsSim,
    "multiply": _MultiplySim,
    "gap": _GapSim,
    "grow": _GrowSim,
    "traps": _TrapsSim,
    "spikes": _SpikesSim,
    "race": _RaceSim,
    "plinko": _PlinkoSim,
    "battle": _BattleSim,
}


def resolve_satisfying_mode(mode: str, seed: Optional[int] = None) -> Optional[str]:
    m = (mode or "off").strip().lower()
    if m == "off":
        return None
    if m == "random":
        rng = random.Random(seed)
        return rng.choice(ALL_SATISFYING_MODE_IDS)
    return m if m in _SIM_REGISTRY else None


def create_simulation(mode: str, width: int, height: int, seed: Optional[int] = None) -> _BaseSim:
    resolved = resolve_satisfying_mode(mode, seed=seed)
    if not resolved:
        raise ValueError(f"Неизвестный режим анимации: {mode}")
    return _SIM_REGISTRY[resolved](width, height, seed=seed)


def generate_satisfying_media(
    mode: str,
    width: int,
    height: int,
    duration: float,
    video_out: Path,
    audio_out: Optional[Path] = None,
    fps: int = 30,
    ffmpeg_exe: str = "ffmpeg",
    encoder_args: Optional[list[str]] = None,
    seed: Optional[int] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_key: Optional[str] = None,
) -> tuple[str, Path, Optional[Path]]:
    """
    Generate a high-quality procedural physics neon video (piped raw BGR24 -> FFmpeg)
    plus an optional synchronized 48kHz synthesized musical sound effects WAV.
    Returns (resolved_mode, video_out, audio_out_or_none).
    """
    resolved = resolve_satisfying_mode(mode, seed=seed)
    if not resolved:
        raise ValueError(f"Некорректный режим удерживающей анимации: {mode}")

    sim = _SIM_REGISTRY[resolved](width, height, seed=seed)
    base_bg = _make_radial_bg(width, height)
    txt = _TextRenderer()

    total_frames = max(15, int(math.ceil(duration * fps)))
    dt = 1.0 / fps
    video_out.parent.mkdir(parents=True, exist_ok=True)

    if encoder_args:
        enc = list(encoder_args)
        if "h264_nvenc" in enc and "-preset" in enc:
            p_i = enc.index("-preset")
            if p_i + 1 < len(enc):
                enc[p_i + 1] = "p1"
    else:
        # Fast CPU ultrafast for intermediate 640x568 physics pipe: 300+ FPS and consumes 0 GPU NVENC sessions!
        enc = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p"]
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        *enc,
        str(video_out),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    CANCEL_REGISTRY.register_process(cancel_key, proc)
    assert proc.stdin is not None
    glow_w, glow_h = max(24, width // 6), max(24, height // 6)
    label = SATISFYING_MODES[resolved]["short"]
    canvas = np.empty_like(base_bg)
    glow = np.zeros((height, width, 3), dtype=np.uint8)
    canvas_view = memoryview(canvas)

    pipe_broken = False
    try:
        for frame_idx in range(total_frames):
            if cancel_key and (frame_idx % 5 == 0) and CANCEL_REGISTRY.is_cancelled(cancel_key):
                raise JobCancelledError("Генерация физики отменена пользователем.")
            sim.step(dt)
            np.copyto(canvas, base_bg)
            glow.fill(0)
            sim.render(canvas, glow, txt)

            # Fast in-place neon bloom pass (6x downscale -> 7x7 blur -> bilinear addWeighted)
            small_glow = cv2.resize(glow, (glow_w, glow_h), interpolation=cv2.INTER_AREA)
            small_glow = cv2.GaussianBlur(small_glow, (7, 7), 0)
            bloom = cv2.resize(small_glow, (width, height), interpolation=cv2.INTER_LINEAR)
            cv2.addWeighted(canvas, 1.0, bloom, 0.42, 0, dst=canvas)

            try:
                proc.stdin.write(canvas_view)
            except (BrokenPipeError, OSError):
                pipe_broken = True
                break

            if progress_cb and (frame_idx % 15 == 0 or frame_idx == total_frames - 1):
                frac = (frame_idx + 1) / total_frames
                pct = int(50 + frac * 14)  # 50%..64% before main FFmpeg composite
                progress_cb(pct, f"Генерация физики «{label}» ({int(frac * 100)}%)...")

        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            _, stderr_bytes = proc.communicate(timeout=45)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr_bytes = proc.communicate(timeout=5)
        ret = proc.returncode

        if pipe_broken or ret != 0 or not video_out.exists() or video_out.stat().st_size < 1000:
            # Automatic fallback to ultrafast CPU libx264 if GPU pipe failed or hit NVENC session limit
            if encoder_args and "libx264" not in encoder_args:
                try:
                    video_out.unlink(missing_ok=True)
                except OSError:
                    pass
                return generate_satisfying_media(
                    mode=resolved,
                    width=width,
                    height=height,
                    duration=duration,
                    video_out=video_out,
                    audio_out=audio_out,
                    fps=fps,
                    ffmpeg_exe=ffmpeg_exe,
                    encoder_args=["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p"],
                    seed=seed,
                    progress_cb=progress_cb,
                )
            err = (stderr_bytes or b"").decode("utf-8", errors="replace")[-300:]
            raise RuntimeError(f"Ошибка рендера физической анимации ({resolved}): {err or 'pipe interrupted'}")
    finally:
        CANCEL_REGISTRY.unregister_process(cancel_key, proc)
        if proc.stdin and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass

    written_audio: Optional[Path] = None
    if audio_out is not None and sim.sound.events:
        written_audio = sim.sound.render_wav(audio_out, duration=duration, sr=48000)

    return resolved, video_out, written_audio
