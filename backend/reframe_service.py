from __future__ import annotations

import statistics
import threading
from pathlib import Path
from typing import Optional

import httpx


YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_DATA_MODELS_DIR = Path(__file__).resolve().parent.parent / "data" / "models"
_MODEL_LOCK = threading.Lock()


def _resolve_yunet_path() -> Optional[Path]:
    bundled = _ASSETS_DIR / YUNET_FILENAME
    if bundled.exists() and bundled.stat().st_size > 50_000:
        return bundled

    cached = _DATA_MODELS_DIR / YUNET_FILENAME
    if cached.exists() and cached.stat().st_size > 50_000:
        return cached

    with _MODEL_LOCK:
        if cached.exists() and cached.stat().st_size > 50_000:
            return cached
        try:
            _DATA_MODELS_DIR.mkdir(parents=True, exist_ok=True)
            with httpx.Client(timeout=20.0, follow_redirects=True) as client:
                resp = client.get(YUNET_URL)
                if resp.status_code == 200 and len(resp.content) > 50_000:
                    cached.write_bytes(resp.content)
                    return cached
        except Exception:
            return None
    return None


def is_face_tracking_available() -> bool:
    try:
        import cv2

        if not hasattr(cv2, "FaceDetectorYN"):
            return False
        bundled = _ASSETS_DIR / YUNET_FILENAME
        cached = _DATA_MODELS_DIR / YUNET_FILENAME
        return bundled.exists() or cached.exists()
    except Exception:
        return False


def _detect_faces_yunet(detector, frame_bgr, proc_w: int, proc_h: int) -> list[tuple[float, float, float, float, float]]:
    """Return list of (cx_norm, cy_norm, w_norm, h_norm, score)."""
    import cv2

    resized = cv2.resize(frame_bgr, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
    detector.setInputSize((proc_w, proc_h))
    _, faces = detector.detect(resized)
    results: list[tuple[float, float, float, float, float]] = []
    if faces is None or len(faces) == 0:
        return results

    for row in faces:
        x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        score = float(row[14]) if len(row) > 14 else 0.7
        if w <= 2 or h <= 2 or score < 0.52:
            continue
        cx = max(0.0, min(1.0, (x + w * 0.5) / proc_w))
        cy = max(0.0, min(1.0, (y + h * 0.5) / proc_h))
        results.append((cx, cy, w / proc_w, h / proc_h, score))
    return results


def _smooth_trajectory(raw_points: list[tuple[float, float]], alpha: float = 0.34, deadzone: float = 0.032) -> list[tuple[float, float]]:
    """EMA smoothing with deadzone hysteresis so camera pans smoothly without micro-jitter."""
    if not raw_points:
        return [(0.0, 0.5)]
    smoothed: list[tuple[float, float]] = []
    cur = raw_points[0][1]
    smoothed.append((raw_points[0][0], round(cur, 4)))

    for t_rel, target_x in raw_points[1:]:
        if abs(target_x - cur) >= deadzone:
            cur = cur + alpha * (target_x - cur)
        smoothed.append((t_rel, round(cur, 4)))

    return smoothed


def _compress_keyframes(points: list[tuple[float, float]], max_points: int = 18) -> list[tuple[float, float]]:
    """Keep representative control points so FFmpeg crop expression stays compact and fast."""
    if len(points) <= 1:
        return points or [(0.0, 0.5)]

    xs = [p[1] for p in points]
    if max(xs) - min(xs) < 0.035:
        med = round(statistics.median(xs), 4)
        return [(0.0, med)]

    if len(points) <= max_points:
        return points

    step = (len(points) - 1) / (max_points - 1)
    sampled = [points[int(round(i * step))] for i in range(max_points)]
    # Deduplicate identical timestamps
    out: list[tuple[float, float]] = []
    for t, x in sampled:
        if not out or t > out[-1][0] + 0.05:
            out.append((round(t, 2), round(x, 4)))
    return out


def analyze_clip_face_track(
    media_path: Path,
    start: float,
    end: float,
    sample_fps: float = 2.5,
) -> dict:
    """
    Sample frames across [start, end] and compute:
      - keyframes: [(t_rel, cx_norm), ...] for Smart Auto-Reframe
      - left_center / right_center: (cx, cy) for 2-speaker Split-Screen
      - src_w, src_h, faces_found
    """
    default_result = {
        "src_w": 1920,
        "src_h": 1080,
        "keyframes": [(0.0, 0.5)],
        "left_center": (0.25, 0.42),
        "right_center": (0.75, 0.42),
        "faces_found": 0,
    }

    dur = max(0.3, float(end) - float(start))
    try:
        import cv2
    except Exception:
        return default_result

    model_path = _resolve_yunet_path()
    cap = cv2.VideoCapture(str(media_path))
    if not cap.isOpened():
        return default_result

    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
        default_result["src_w"] = src_w
        default_result["src_h"] = src_h

        if model_path is None or not hasattr(cv2, "FaceDetectorYN"):
            return default_result

        proc_w = min(480, max(160, src_w))
        proc_h = max(90, int(round(src_h * (proc_w / max(1, src_w)))))
        detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (proc_w, proc_h),
            score_threshold=0.52,
            nms_threshold=0.3,
            top_k=10,
        )

        num_samples = max(2, min(55, int(round(dur * sample_fps)) + 1))
        raw_track: list[tuple[float, float]] = []
        left_xs: list[float] = []
        left_ys: list[float] = []
        right_xs: list[float] = []
        right_ys: list[float] = []

        prev_x = 0.5
        missed = 0
        faces_found = 0

        for i in range(num_samples):
            t_rel = (i / max(1, num_samples - 1)) * dur if num_samples > 1 else 0.0
            abs_ms = max(0.0, (start + t_rel) * 1000.0)
            cap.set(cv2.CAP_PROP_POS_MSEC, abs_ms)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            faces = _detect_faces_yunet(detector, frame, proc_w, proc_h)
            if faces:
                faces_found += 1
                missed = 0
                # Record left / right speaker candidates for split-screen
                for cx, cy, fw, fh, sc in faces:
                    if cx < 0.48:
                        left_xs.append(cx)
                        left_ys.append(cy)
                    elif cx > 0.52:
                        right_xs.append(cx)
                        right_ys.append(cy)

                # Choose primary speaker: prioritize large prominent face + continuity with prev_x
                def _face_rank(f: tuple[float, float, float, float, float]) -> float:
                    cx, _, fw, fh, sc = f
                    area = fw * fh
                    dist_pen = 1.0 - min(0.55, abs(cx - prev_x))
                    return area * (0.5 + sc) * (0.65 + 0.35 * dist_pen)

                best = max(faces, key=_face_rank)
                prev_x = best[0]
                raw_track.append((round(t_rel, 2), prev_x))
            else:
                missed += 1
                if missed > 4:
                    prev_x = prev_x + 0.15 * (0.5 - prev_x)
                raw_track.append((round(t_rel, 2), prev_x))

        if not raw_track:
            return default_result

        smoothed = _smooth_trajectory(raw_track)
        keyframes = _compress_keyframes(smoothed, max_points=18)

        left_center = (
            round(max(0.15, min(0.45, statistics.median(left_xs))), 4) if left_xs else 0.25,
            round(max(0.25, min(0.65, statistics.median(left_ys))), 4) if left_ys else 0.42,
        )
        right_center = (
            round(max(0.55, min(0.85, statistics.median(right_xs))), 4) if right_xs else 0.75,
            round(max(0.25, min(0.65, statistics.median(right_ys))), 4) if right_ys else 0.42,
        )

        return {
            "src_w": src_w,
            "src_h": src_h,
            "keyframes": keyframes,
            "left_center": left_center,
            "right_center": right_center,
            "faces_found": faces_found,
        }
    finally:
        cap.release()


def build_smart_crop_x_expr(keyframes: list[tuple[float, float]]) -> str:
    """
    Build a piecewise-linear FFmpeg crop x expression for `crop=1080:1920:x='<expr>':y=0`.
    Evaluates smoothly per frame using `t`, clamped to `[0, iw-ow]`.
    """
    if not keyframes:
        return "(iw-ow)/2"

    if len(keyframes) == 1:
        cx = max(0.0, min(1.0, float(keyframes[0][1])))
        return f"clip({cx:.4f}*iw-ow/2,0,iw-ow)"

    # Build right-to-left nested if(lt(t, t_{i+1}), lerp(x_i, x_{i+1}), ...)
    last_x = max(0.0, min(1.0, float(keyframes[-1][1])))
    expr = f"{last_x:.4f}"

    for i in range(len(keyframes) - 2, -1, -1):
        t0, x0 = float(keyframes[i][0]), max(0.0, min(1.0, float(keyframes[i][1])))
        t1, x1 = float(keyframes[i + 1][0]), max(0.0, min(1.0, float(keyframes[i + 1][1])))
        dt = max(0.01, t1 - t0)
        dx = x1 - x0
        if abs(dx) < 0.002:
            seg = f"{x0:.4f}"
        else:
            slope = dx / dt
            seg = f"({x0:.4f}+({slope:.5f})*(t-{t0:.2f}))"
        expr = f"if(lt(t,{t1:.2f}),{seg},{expr})"

    return f"clip(({expr})*iw-ow/2,0,iw-ow)"


def build_split_screen_filter(
    in_label: str,
    out_label: str,
    left_center: tuple[float, float] = (0.25, 0.42),
    right_center: tuple[float, float] = (0.75, 0.42),
    uid: str = "0",
) -> str:
    """
    Build a 2-speaker vertical Split-Screen filtergraph (top: left speaker, bottom: right speaker)
    yielding a 1080x1920 frame with a crisp dark divider line.
    """
    lx = max(0.12, min(0.46, float(left_center[0])))
    ly = max(0.22, min(0.68, float(left_center[1])))
    rx = max(0.54, min(0.88, float(right_center[0])))
    ry = max(0.22, min(0.68, float(right_center[1])))

    top_tag = f"spltop{uid}"
    bot_tag = f"splbot{uid}"
    top_out = f"splto{uid}"
    bot_out = f"splbo{uid}"

    return (
        f"[{in_label}]split=2[{top_tag}][{bot_tag}];"
        f"[{top_tag}]scale=1080:960:force_original_aspect_ratio=increase,"
        f"crop=1080:960:x='clip({lx:.4f}*iw-ow/2,0,iw-ow)':y='clip({ly:.4f}*ih-oh/2,0,ih-oh)'[{top_out}];"
        f"[{bot_tag}]scale=1080:960:force_original_aspect_ratio=increase,"
        f"crop=1080:960:x='clip({rx:.4f}*iw-ow/2,0,iw-ow)':y='clip({ry:.4f}*ih-oh/2,0,ih-oh)'[{bot_out}];"
        f"[{top_out}][{bot_out}]vstack=inputs=2,"
        f"drawbox=x=0:y=958:w=1080:h=4:color=black@0.85:t=fill,setsar=1[{out_label}]"
    )
