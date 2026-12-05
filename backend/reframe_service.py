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
        if w <= 2 or h <= 2 or score < 0.50:
            continue
        cx = max(0.0, min(1.0, (x + w * 0.5) / proc_w))
        cy = max(0.0, min(1.0, (y + h * 0.5) / proc_h))
        results.append((cx, cy, w / proc_w, h / proc_h, score))
    return results


def _is_scene_cut(prev_small_gray, cur_small_gray, threshold: float = 34.0) -> bool:
    """Fast L1 frame-difference detector to snap instantly on camera angle switches."""
    if prev_small_gray is None or cur_small_gray is None:
        return False
    import numpy as np

    diff = float(np.mean(np.abs(cur_small_gray.astype(np.float32) - prev_small_gray.astype(np.float32))))
    return diff >= threshold


def _smooth_trajectory_with_cuts(
    raw_points: list[tuple[float, float, bool]],
    alpha: float = 0.36,
    deadzone: float = 0.03,
) -> list[tuple[float, float]]:
    """
    EMA smoothing with deadzone hysteresis AND instant snap on detected camera scene cuts,
    so podcast angle switches snap cleanly instead of drifting slowly across the screen.
    """
    if not raw_points:
        return [(0.0, 0.5)]
    smoothed: list[tuple[float, float]] = []
    cur = raw_points[0][1]
    smoothed.append((raw_points[0][0], round(cur, 4)))

    for t_rel, target_x, is_cut in raw_points[1:]:
        if is_cut:
            # Insert a crisp hold right before the cut, then snap immediately to new speaker
            if t_rel - smoothed[-1][0] > 0.08:
                smoothed.append((round(t_rel - 0.04, 2), round(cur, 4)))
            cur = target_x
        elif abs(target_x - cur) >= deadzone:
            cur = cur + alpha * (target_x - cur)
        smoothed.append((round(t_rel, 2), round(cur, 4)))

    return smoothed


def _compress_keyframes(points: list[tuple[float, float]], max_points: int = 20) -> list[tuple[float, float]]:
    """Keep representative control points while preserving sharp scene-cut jumps."""
    if len(points) <= 1:
        return points or [(0.0, 0.5)]

    xs = [p[1] for p in points]
    if max(xs) - min(xs) < 0.032:
        med = round(statistics.median(xs), 4)
        return [(0.0, med)]

    if len(points) <= max_points:
        out: list[tuple[float, float]] = []
        for t, x in points:
            if not out or t > out[-1][0] + 0.02:
                out.append((round(t, 2), round(x, 4)))
        return out

    # Prioritize points with largest x-change (scene cuts & speaker shifts)
    important = {0, len(points) - 1}
    deltas = []
    for i in range(1, len(points) - 1):
        d = abs(points[i][1] - points[i - 1][1]) + abs(points[i + 1][1] - points[i][1])
        deltas.append((d, i))
    deltas.sort(reverse=True)
    for _, idx in deltas[: max_points - 2]:
        important.add(idx)

    chosen = [points[i] for i in sorted(important)]
    out = []
    for t, x in chosen:
        if not out or t > out[-1][0] + 0.02:
            out.append((round(t, 2), round(x, 4)))
    return out


_COVER_DETECTOR_CACHE: dict[tuple[int, int], object] = {}


def detect_best_face_score_in_frame(frame_bgr) -> float:
    """Return face prominence bonus (0.0 .. 1.0) for cover thumbnail selection (caches YuNet detector)."""
    try:
        import cv2
    except Exception:
        return 0.0
    model_path = _resolve_yunet_path()
    if model_path is None or not hasattr(cv2, "FaceDetectorYN"):
        return 0.0
    try:
        h, w = frame_bgr.shape[:2]
        proc_w = min(360, max(160, w))
        proc_h = max(90, int(round(h * (proc_w / max(1, w)))))
        key = (proc_w, proc_h)
        det = _COVER_DETECTOR_CACHE.get(key)
        if det is None:
            det = cv2.FaceDetectorYN.create(str(model_path), "", (proc_w, proc_h), score_threshold=0.55)
            _COVER_DETECTOR_CACHE[key] = det
        faces = _detect_faces_yunet(det, frame_bgr, proc_w, proc_h)
        if not faces:
            return 0.0
        best = max(faces, key=lambda f: f[2] * f[3] * f[4])
        cx, cy, fw, fh, sc = best
        center_bonus = 1.0 - min(0.5, abs(cx - 0.5))
        size_bonus = min(1.0, (fw * fh) * 18.0)
        return round(min(1.0, sc * center_bonus * (0.45 + 0.55 * size_bonus)), 3)
    except Exception:
        return 0.0


def detect_scene_framing_profile(
    media_path: Path,
    start: float = 0.0,
    end: float = 12.0,
    samples: int = 6,
) -> dict:
    """
    Quickly classify a video clip for Autopilot framing:
    - 'split': 2 human speakers side-by-side (podcast/interview)
    - 'smart': 1 human speaker face (talking head / vlog)
    - 'wide': cartoon, animation, gameplay, movie, or screen recording without human faces
    """
    fallback = {"profile": "wide", "face_ratio": 0.0, "dual_ratio": 0.0, "is_widescreen": True}
    try:
        import cv2
    except Exception:
        return fallback

    model_path = _resolve_yunet_path()
    cap = cv2.VideoCapture(str(media_path))
    if not cap.isOpened():
        return fallback

    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
        is_wide = (src_w / max(1.0, src_h)) >= 1.25
        if model_path is None or not hasattr(cv2, "FaceDetectorYN"):
            return {"profile": "wide" if is_wide else "smart", "face_ratio": 0.0, "dual_ratio": 0.0, "is_widescreen": is_wide}

        proc_w = min(420, max(160, src_w))
        proc_h = max(90, int(round(src_h * (proc_w / max(1, src_w)))))
        det = cv2.FaceDetectorYN.create(str(model_path), "", (proc_w, proc_h), score_threshold=0.58, nms_threshold=0.3, top_k=6)

        dur = max(1.0, float(end) - float(start))
        n = max(3, min(10, samples))
        checked = 0
        with_face = 0
        with_dual = 0

        for i in range(n):
            t = max(0.0, float(start) + dur * ((i + 0.5) / n))
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            checked += 1
            faces = _detect_faces_yunet(det, frame, proc_w, proc_h)
            # Filter out tiny background faces
            good_faces = [f for f in faces if (f[2] * f[3]) >= 0.008 and f[4] >= 0.58]
            if good_faces:
                with_face += 1
                left_ok = any(f[0] < 0.47 for f in good_faces)
                right_ok = any(f[0] > 0.53 for f in good_faces)
                if len(good_faces) >= 2 and left_ok and right_ok:
                    with_dual += 1

        if checked == 0:
            return {"profile": "wide" if is_wide else "smart", "face_ratio": 0.0, "dual_ratio": 0.0, "is_widescreen": is_wide}

        face_ratio = with_face / checked
        dual_ratio = with_dual / checked
        if dual_ratio >= 0.45 and is_wide:
            prof = "split"
        elif face_ratio >= 0.35:
            prof = "smart"
        else:
            prof = "wide"
        return {
            "profile": prof,
            "face_ratio": round(face_ratio, 2),
            "dual_ratio": round(dual_ratio, 2),
            "is_widescreen": is_wide,
        }
    except Exception:
        return fallback
    finally:
        cap.release()


def analyze_clips_face_tracks(
    clip_sources: list[tuple[Path, float, float]],
    sample_fps: float = 2.4,
) -> list[dict]:
    """
    Batch-analyze face tracks for multiple clip intervals while reusing a single
    cv2.VideoCapture and YuNet detector per media file (much faster with Jump-Cut!).
    """
    results: list[dict] = [{} for _ in clip_sources]
    by_path: dict[Path, list[tuple[int, float, float]]] = {}
    for idx, (path, s, e) in enumerate(clip_sources):
        by_path.setdefault(path, []).append((idx, s, e))

    for media_path, items in by_path.items():
        cap = None
        detector = None
        src_w, src_h = 1920, 1080
        proc_w, proc_h = 480, 270
        try:
            import cv2

            model_path = _resolve_yunet_path()
            cap = cv2.VideoCapture(str(media_path))
            if cap.isOpened():
                src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
                src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
                if model_path is not None and hasattr(cv2, "FaceDetectorYN"):
                    proc_w = min(480, max(160, src_w))
                    proc_h = max(90, int(round(src_h * (proc_w / max(1, src_w)))))
                    detector = cv2.FaceDetectorYN.create(
                        str(model_path),
                        "",
                        (proc_w, proc_h),
                        score_threshold=0.50,
                        nms_threshold=0.3,
                        top_k=10,
                    )

            for idx, start, end in items:
                results[idx] = _analyze_single_clip_with_open_cap(
                    cap=cap,
                    detector=detector,
                    src_w=src_w,
                    src_h=src_h,
                    proc_w=proc_w,
                    proc_h=proc_h,
                    start=start,
                    end=end,
                    sample_fps=sample_fps,
                )
        except Exception:
            for idx, _, _ in items:
                results[idx] = {
                    "src_w": src_w,
                    "src_h": src_h,
                    "keyframes": [(0.0, 0.5)],
                    "left_center": (0.25, 0.42),
                    "right_center": (0.75, 0.42),
                    "faces_found": 0,
                }
        finally:
            if cap is not None:
                cap.release()

    return results


def _analyze_single_clip_with_open_cap(
    cap,
    detector,
    src_w: int,
    src_h: int,
    proc_w: int,
    proc_h: int,
    start: float,
    end: float,
    sample_fps: float = 2.4,
) -> dict:
    default_result = {
        "src_w": src_w,
        "src_h": src_h,
        "keyframes": [(0.0, 0.5)],
        "left_center": (0.25, 0.42),
        "right_center": (0.75, 0.42),
        "faces_found": 0,
    }
    if cap is None or detector is None or not cap.isOpened():
        return default_result

    import cv2

    dur = max(0.3, float(end) - float(start))
    num_samples = max(2, min(50, int(round(dur * sample_fps)) + 1))

    raw_track: list[tuple[float, float, bool]] = []
    left_xs: list[float] = []
    left_ys: list[float] = []
    right_xs: list[float] = []
    right_ys: list[float] = []

    prev_x = 0.5
    prev_gray = None
    missed = 0
    faces_found = 0

    for i in range(num_samples):
        t_rel = (i / max(1, num_samples - 1)) * dur if num_samples > 1 else 0.0
        abs_ms = max(0.0, (start + t_rel) * 1000.0)
        cap.set(cv2.CAP_PROP_POS_MSEC, abs_ms)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        tiny_gray = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY)
        cut_detected = _is_scene_cut(prev_gray, tiny_gray)
        prev_gray = tiny_gray

        faces = _detect_faces_yunet(detector, frame, proc_w, proc_h)
        if faces:
            faces_found += 1
            missed = 0
            for cx, cy, fw, fh, sc in faces:
                if cx < 0.48:
                    left_xs.append(cx)
                    left_ys.append(cy)
                elif cx > 0.52:
                    right_xs.append(cx)
                    right_ys.append(cy)

            def _face_rank(f: tuple[float, float, float, float, float]) -> float:
                cx, cy, fw, fh, sc = f
                area = fw * fh
                # On a fresh scene cut, ignore old prev_x continuity and pick the most prominent face
                if cut_detected:
                    center_bias = 1.0 - min(0.35, abs(cx - 0.5))
                    return area * (0.5 + sc) * (0.8 + 0.2 * center_bias)
                dist_pen = 1.0 - min(0.55, abs(cx - prev_x))
                return area * (0.5 + sc) * (0.65 + 0.35 * dist_pen)

            best = max(faces, key=_face_rank)
            prev_x = best[0]
            raw_track.append((round(t_rel, 2), prev_x, cut_detected))
        else:
            missed += 1
            if cut_detected:
                prev_x = 0.5
            elif missed > 4:
                prev_x = prev_x + 0.15 * (0.5 - prev_x)
            raw_track.append((round(t_rel, 2), prev_x, cut_detected))

    if not raw_track:
        return default_result

    smoothed = _smooth_trajectory_with_cuts(raw_track)
    keyframes = _compress_keyframes(smoothed, max_points=20)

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


def analyze_clip_face_track(
    media_path: Path,
    start: float,
    end: float,
    sample_fps: float = 2.4,
) -> dict:
    return analyze_clips_face_tracks([(media_path, start, end)], sample_fps=sample_fps)[0]


def build_smart_crop_x_expr(keyframes: list[tuple[float, float]]) -> str:
    """Build piecewise-linear FFmpeg crop x expression for `crop=1080:1920:x='<expr>':y=0`."""
    if not keyframes:
        return "(iw-ow)/2"

    if len(keyframes) == 1:
        cx = max(0.0, min(1.0, float(keyframes[0][1])))
        return f"clip({cx:.4f}*iw-ow/2,0,iw-ow)"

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
