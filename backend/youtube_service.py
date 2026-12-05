from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse

import httpx
import imageio_ffmpeg
import yt_dlp
from yt_dlp.utils import download_range_func

from .models import (
    SUPPORTED_COOKIE_BROWSERS,
    CacheStats,
    ChapterInfo,
    HeatmapPoint,
    RenderClipInput,
    TranscriptCue,
    VideoMeta,
    WordTiming,
)


YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}

_LOCKS_GUARD = threading.Lock()
_DOWNLOAD_LOCKS: dict[str, threading.Lock] = {}

_FFMPEG_CACHE_LOCK = threading.Lock()
_FFMPEG_RESOLVED: Optional[tuple[str, str]] = None


def _get_lock(key: str) -> threading.Lock:
    with _LOCKS_GUARD:
        lock = _DOWNLOAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _DOWNLOAD_LOCKS[key] = lock
        return lock


def _ffmpeg_supports_ass(exe: str) -> bool:
    try:
        proc = subprocess.run(
            [exe, "-hide_banner", "-filters"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        return " ass " in (proc.stdout or "")
    except Exception:
        return False


def get_ffmpeg_info() -> tuple[str, str]:
    """Resolve best FFmpeg binary: prefer system FFmpeg with libass, fallback to imageio-ffmpeg."""
    global _FFMPEG_RESOLVED
    with _FFMPEG_CACHE_LOCK:
        if _FFMPEG_RESOLVED is not None:
            return _FFMPEG_RESOLVED

        sys_ffmpeg = shutil.which("ffmpeg")
        if sys_ffmpeg and _ffmpeg_supports_ass(sys_ffmpeg):
            _FFMPEG_RESOLVED = (sys_ffmpeg, "system")
            return _FFMPEG_RESOLVED

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        _FFMPEG_RESOLVED = (bundled, "imageio-ffmpeg")
        return _FFMPEG_RESOLVED


def get_ffmpeg_exe() -> str:
    return get_ffmpeg_info()[0]


def get_cache_config() -> tuple[float, int]:
    try:
        max_gb = max(0.2, float(os.environ.get("CLIPPULSE_CACHE_MAX_GB", "2.0")))
    except ValueError:
        max_gb = 2.0
    try:
        max_days = max(1, int(os.environ.get("CLIPPULSE_CACHE_MAX_DAYS", "7")))
    except ValueError:
        max_days = 7
    return max_gb, max_days


def _iter_cache_files(cache_dir: Path) -> list[Path]:
    if not cache_dir.exists():
        return []
    files: list[Path] = []
    for p in cache_dir.rglob("*"):
        if p.is_file():
            files.append(p)
    return files


def get_cache_stats(cache_dir: Path) -> CacheStats:
    max_gb, max_days = get_cache_config()
    files = _iter_cache_files(cache_dir)
    total = 0
    for f in files:
        try:
            total += f.stat().st_size
        except OSError:
            continue
    return CacheStats(
        file_count=len(files),
        total_bytes=total,
        total_mb=round(total / (1024 * 1024), 2),
        max_gb=max_gb,
        max_days=max_days,
    )


def prune_cache(cache_dir: Path, keep_paths: Optional[set[Path]] = None) -> int:
    """Prune expired and over-quota cached media files (LRU by mtime)."""
    if not cache_dir.exists():
        return 0
    keep_resolved = {p.resolve() for p in (keep_paths or set())}
    max_gb, max_days = get_cache_config()
    max_bytes = int(max_gb * 1024 * 1024 * 1024)
    cutoff = time.time() - max_days * 86400

    removed = 0
    remaining: list[tuple[float, int, Path]] = []

    for f in _iter_cache_files(cache_dir):
        try:
            resolved = f.resolve()
            st = f.stat()
        except OSError:
            continue
        if resolved in keep_resolved:
            continue
        if st.st_mtime < cutoff:
            try:
                f.unlink()
                removed += 1
            except OSError:
                pass
        else:
            remaining.append((st.st_mtime, st.st_size, f))

    total_size = sum(item[1] for item in remaining)
    if total_size > max_bytes:
        remaining.sort(key=lambda item: item[0])  # oldest first
        for _, size, f in remaining:
            if total_size <= max_bytes:
                break
            try:
                f.unlink()
                total_size -= size
                removed += 1
            except OSError:
                pass

    return removed


def clear_cache(cache_dir: Path) -> dict[str, int]:
    removed = 0
    freed = 0
    for f in _iter_cache_files(cache_dir):
        try:
            size = f.stat().st_size
            f.unlink()
            removed += 1
            freed += size
        except OSError:
            pass
    return {"removed_files": removed, "freed_bytes": freed}


def validate_youtube_url(url: str) -> str:
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("Введите ссылку на видео с YouTube.")
    if not cleaned.startswith(("http://", "https://")):
        cleaned = "https://" + cleaned
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if host not in YOUTUBE_HOSTS:
        raise ValueError("Пожалуйста, укажите корректную ссылку на YouTube (youtube.com или youtu.be).")
    return cleaned


def _pick_subtitle_track(info: dict[str, Any]) -> tuple[Optional[str], Optional[dict[str, Any]]]:
    """Select the best subtitle track (prefer manual over automatic, prefer original/ru/uk/en)."""
    preferred_langs: list[str] = []
    video_lang = info.get("language")
    if isinstance(video_lang, str) and video_lang:
        preferred_langs.append(video_lang)
        if "-" in video_lang:
            preferred_langs.append(video_lang.split("-")[0])
    for lang in ("ru", "ru-orig", "uk", "uk-orig", "en", "en-orig", "en-US", "en-GB"):
        if lang not in preferred_langs:
            preferred_langs.append(lang)

    for source_key in ("subtitles", "automatic_captions"):
        tracks = info.get(source_key) or {}
        if not isinstance(tracks, dict) or not tracks:
            continue

        candidate_langs = [l for l in preferred_langs if l in tracks]
        if not candidate_langs:
            for pref in preferred_langs:
                for key in tracks:
                    if key.lower().startswith(pref.lower()) and key not in candidate_langs:
                        candidate_langs.append(key)
        if not candidate_langs:
            candidate_langs = [k for k in tracks.keys() if k != "live_chat"]

        for lang in candidate_langs:
            formats = tracks.get(lang) or []
            for ext in ("json3", "vtt"):
                for fmt in formats:
                    if fmt.get("ext") == ext and fmt.get("url"):
                        return lang, fmt
    return None, None


_CAPTION_NOISE_RE = re.compile(
    r"(\[(?:music|музыка|applause|аплодисменты|laughter|смех|cheering|noise|шум|silence|тишина|sound|звук|foreign|иностранная речь|__|_+|\s*)\]"
    r"|\((?:music|музыка|applause|аплодисменты|laughter|смех|cheering|sigh|вздох)\)"
    r"|[♪♫♬]+)",
    flags=re.IGNORECASE,
)


def _clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = _CAPTION_NOISE_RE.sub(" ", text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()
    # Drop lines that contain only punctuation/brackets/symbols
    if text and not re.search(r"[\wа-яА-ЯёЁіїєґІЇЄҐ0-9]", text):
        return ""
    return text


def _parse_json3_subtitles(raw_text: str) -> list[TranscriptCue]:
    data = json.loads(raw_text)
    events = data.get("events") or []
    cues: list[TranscriptCue] = []

    for ev in events:
        segs = ev.get("segs")
        if not segs:
            continue
        start_ms = ev.get("tStartMs")
        dur_ms = ev.get("dDurationMs", 2500)
        if start_ms is None:
            continue
        text = "".join(str(s.get("utf8", "")) for s in segs)
        text = _clean_text(text)
        if not text:
            continue
        start = round(start_ms / 1000.0, 3)
        end = round((start_ms + max(dur_ms, 500)) / 1000.0, 3)

        # Extract word-level tOffsetMs from YouTube json3 when present
        words: list[WordTiming] = []
        has_offsets = any(isinstance(s, dict) and s.get("tOffsetMs") is not None for s in segs)
        if has_offsets:
            raw_tokens: list[tuple[float, str]] = []
            for s in segs:
                if not isinstance(s, dict):
                    continue
                tok = _clean_text(str(s.get("utf8", "")))
                if not tok:
                    continue
                off_ms = float(s.get("tOffsetMs") or 0.0)
                t_sec = round((start_ms + off_ms) / 1000.0, 3)
                for sub_tok in tok.split():
                    raw_tokens.append((t_sec, sub_tok))
            for idx, (wt_s, w_txt) in enumerate(raw_tokens):
                if idx + 1 < len(raw_tokens):
                    wt_e = max(wt_s + 0.08, raw_tokens[idx + 1][0])
                else:
                    wt_e = max(wt_s + 0.15, end)
                words.append(WordTiming(start=wt_s, end=round(min(end, wt_e), 3), word=w_txt))

        if cues and text == cues[-1].text:
            cues[-1].end = max(cues[-1].end, end)
            continue
        cues.append(TranscriptCue(start=start, end=end, text=text, words=words))

    return _normalize_cues(cues)


def _parse_timestamp_vtt(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(parts[0])


def _parse_vtt_subtitles(raw_text: str) -> list[TranscriptCue]:
    lines = raw_text.splitlines()
    cues: list[TranscriptCue] = []
    ts_re = re.compile(r"(\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}\s*-->\s*(\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}")

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if "-->" in line and ts_re.search(line):
            parts = line.split("-->")
            start_s = parts[0].strip().split(" ")[0]
            end_s = parts[1].strip().split(" ")[0]
            try:
                start = round(_parse_timestamp_vtt(start_s), 3)
                end = round(_parse_timestamp_vtt(end_s), 3)
            except ValueError:
                i += 1
                continue
            i += 1
            text_lines: list[str] = []
            while i < len(lines) and lines[i].strip():
                text_lines.append(lines[i].strip())
                i += 1
            text = _clean_text(" ".join(text_lines))
            if text and end > start:
                cues.append(TranscriptCue(start=start, end=end, text=text))
        else:
            i += 1

    return _normalize_cues(cues)


def _normalize_cues(cues: list[TranscriptCue]) -> list[TranscriptCue]:
    """Deduplicate rolling YouTube auto-captions and ensure clean non-overlapping cues."""
    if not cues:
        return []
    cues.sort(key=lambda c: (c.start, c.end))
    merged: list[TranscriptCue] = []

    for cue in cues:
        if not cue.text:
            continue
        if merged:
            prev = merged[-1]
            if cue.text.lower().startswith(prev.text.lower()) and (cue.start - prev.start) < 4.5:
                prev.text = cue.text
                prev.end = max(prev.end, cue.end)
                if cue.words:
                    prev.words = cue.words
                continue
            if prev.text.lower() == cue.text.lower() and (cue.start - prev.end) < 2.0:
                prev.end = max(prev.end, cue.end)
                continue
            if cue.start < prev.end:
                prev.end = max(prev.start + 0.2, round(cue.start - 0.02, 3))
        merged.append(
            TranscriptCue(
                start=cue.start,
                end=max(cue.end, cue.start + 0.3),
                text=cue.text,
                words=cue.words,
            )
        )

    return merged


def _apply_ytdlp_auth_opts(
    ydl_opts: dict[str, Any],
    cookies_browser: Optional[str] = None,
    proxy_url: Optional[str] = None,
    cookies_file: Optional[Path] = None,
) -> None:
    """Attach optional YouTube cookies (file or browser) and proxy URL to yt-dlp options."""
    if cookies_file and cookies_file.exists() and cookies_file.stat().st_size > 20:
        ydl_opts["cookiefile"] = str(cookies_file)
    else:
        browser = (cookies_browser or os.environ.get("CLIPPULSE_COOKIES_BROWSER", "")).strip().lower()
        if browser in SUPPORTED_COOKIE_BROWSERS:
            ydl_opts["cookiesfrombrowser"] = (browser,)

    proxy = (proxy_url or os.environ.get("CLIPPULSE_PROXY", "")).strip()
    if proxy and proxy.startswith(("http://", "https://", "socks4://", "socks5://", "socks5h://")):
        ydl_opts["proxy"] = proxy


def fetch_video_bundle(
    url: str,
    cookies_browser: Optional[str] = None,
    proxy_url: Optional[str] = None,
    cookies_file: Optional[Path] = None,
) -> tuple[VideoMeta, list[TranscriptCue], list[HeatmapPoint], list[ChapterInfo]]:
    clean_url = validate_youtube_url(url)

    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "extract_flat": False,
        "socket_timeout": 20,
    }
    _apply_ytdlp_auth_opts(ydl_opts, cookies_browser=cookies_browser, proxy_url=proxy_url, cookies_file=cookies_file)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(clean_url, download=False)

    if not info:
        raise ValueError("Не удалось получить информацию о видео.")

    if info.get("is_live"):
        raise ValueError("Прямые трансляции не поддерживаются — дождитесь завершения эфира.")

    video_id = str(info.get("id") or "")
    title = str(info.get("title") or "YouTube Video")
    channel = str(info.get("uploader") or info.get("channel") or "YouTube")
    duration = float(info.get("duration") or 0)
    if duration <= 0:
        raise ValueError("Не удалось определить длительность видео.")

    thumbnail = str(info.get("thumbnail") or "")
    if not thumbnail and video_id:
        thumbnail = f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"

    heatmap: list[HeatmapPoint] = []
    raw_heatmap = info.get("heatmap") or []
    if isinstance(raw_heatmap, list):
        for pt in raw_heatmap:
            if isinstance(pt, dict) and "start_time" in pt and "end_time" in pt and "value" in pt:
                heatmap.append(
                    HeatmapPoint(
                        start_time=float(pt["start_time"]),
                        end_time=float(pt["end_time"]),
                        value=float(pt["value"]),
                    )
                )

    chapters: list[ChapterInfo] = []
    raw_chapters = info.get("chapters") or []
    if isinstance(raw_chapters, list):
        for ch in raw_chapters:
            if isinstance(ch, dict) and "start_time" in ch and "end_time" in ch:
                chapters.append(
                    ChapterInfo(
                        start_time=float(ch["start_time"]),
                        end_time=float(ch["end_time"]),
                        title=str(ch.get("title") or ""),
                    )
                )

    transcript: list[TranscriptCue] = []
    lang, sub_fmt = _pick_subtitle_track(info)
    if sub_fmt and sub_fmt.get("url"):
        try:
            with httpx.Client(timeout=15.0, follow_redirects=True) as client:
                resp = client.get(sub_fmt["url"])
                if resp.status_code == 200 and resp.text:
                    if sub_fmt.get("ext") == "json3":
                        transcript = _parse_json3_subtitles(resp.text)
                    else:
                        transcript = _parse_vtt_subtitles(resp.text)
        except Exception:
            transcript = []

    meta = VideoMeta(
        video_id=video_id,
        url=info.get("webpage_url") or clean_url,
        title=title,
        channel=channel,
        duration=duration,
        thumbnail=thumbnail,
        view_count=info.get("view_count"),
        has_transcript=len(transcript) > 0,
        transcript_language=lang if transcript else None,
        transcript_source="youtube" if transcript else None,
        has_word_timings=any(bool(c.words) for c in transcript),
        has_heatmap=len(heatmap) > 0,
    )
    return meta, transcript, heatmap, chapters


def _probe_media_duration(ffmpeg_exe: str, path: Path) -> Optional[float]:
    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr or "")
        if m:
            return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    except Exception:
        pass
    return None


def inspect_local_video(
    media_path: Path,
    video_id: str,
    title: str,
    thumb_path: Path,
) -> VideoMeta:
    """Probe a locally uploaded video file and generate a JPEG preview thumbnail."""
    ffmpeg_exe = get_ffmpeg_exe()
    duration = _probe_media_duration(ffmpeg_exe, media_path)
    if not duration or duration <= 0.5:
        raise ValueError("Не удалось определить длительность загруженного видеофайла.")

    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    seek_t = min(max(0.5, duration * 0.15), max(0.0, duration - 0.5))
    try:
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-hide_banner",
                "-ss",
                f"{seek_t:.2f}",
                "-i",
                str(media_path),
                "-frames:v",
                "1",
                "-vf",
                "scale=640:-2",
                "-q:v",
                "3",
                str(thumb_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
    except Exception:
        pass

    thumb_url = f"/api/uploads/{video_id}/thumb.jpg" if thumb_path.exists() else ""
    return VideoMeta(
        video_id=video_id,
        url=f"local://{video_id}",
        title=title,
        channel="Локальный файл",
        duration=round(duration, 2),
        thumbnail=thumb_url,
        source_type="local",
        local_media_url=f"/api/uploads/{video_id}/media",
        has_transcript=False,
        has_word_timings=False,
        has_heatmap=False,
    )


def download_video_cached(
    url: str,
    video_id: str,
    cache_dir: Path,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cookies_browser: Optional[str] = None,
    proxy_url: Optional[str] = None,
    cookies_file: Optional[Path] = None,
) -> Path:
    """Download full video into cache_dir/{video_id}.mp4 (reuses existing cache, thread-safe)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", video_id)
    target_mp4 = cache_dir / f"{safe_id}.mp4"

    lock = _get_lock(f"full:{safe_id}")
    with lock:
        prune_cache(cache_dir, keep_paths={target_mp4})
        if target_mp4.exists() and target_mp4.stat().st_size > 100_000:
            try:
                target_mp4.touch()
            except OSError:
                pass
            if progress_cb:
                progress_cb(45, "Видео найдено в локальном кэше...")
            return target_mp4

        ffmpeg_exe = get_ffmpeg_exe()
        outtmpl = str(cache_dir / f"{safe_id}.%(ext)s")

        def hook(d: dict[str, Any]) -> None:
            if not progress_cb:
                return
            status = d.get("status")
            if status == "downloading":
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                downloaded = d.get("downloaded_bytes") or 0
                if total > 0:
                    pct = int(min(45, max(5, (downloaded / total) * 40 + 5)))
                    progress_cb(pct, f"Скачивание исходного видео ({int(downloaded / total * 100)}%)...")
                else:
                    progress_cb(15, "Скачивание исходного видео...")
            elif status == "finished":
                progress_cb(48, "Объединение видео и аудио дорожек...")

        ydl_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "ffmpeg_location": ffmpeg_exe,
            "format": (
                "bestvideo[height<=1080][vcodec^=avc1][ext=mp4]+bestaudio[ext=m4a]/"
                "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
                "best[height<=1080][ext=mp4]/"
                "bestvideo[height<=1080]+bestaudio/best"
            ),
            "merge_output_format": "mp4",
            "outtmpl": outtmpl,
            "progress_hooks": [hook],
            "socket_timeout": 30,
        }
        _apply_ytdlp_auth_opts(ydl_opts, cookies_browser=cookies_browser, proxy_url=proxy_url, cookies_file=cookies_file)

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        if target_mp4.exists() and target_mp4.stat().st_size > 100_000:
            return target_mp4

        matches = sorted(cache_dir.glob(f"{safe_id}.*"), key=lambda p: p.stat().st_size, reverse=True)
        for m in matches:
            if m.suffix.lower() in {".mp4", ".mkv", ".webm"} and m.stat().st_size > 100_000:
                return m

        raise RuntimeError("Не удалось скачать видео с YouTube.")


def merge_clip_ranges(
    clips: list[RenderClipInput],
    video_duration: Optional[float] = None,
    pad_sec: float = 2.0,
    merge_gap: float = 6.0,
) -> list[tuple[float, float]]:
    """Merge nearby padded clip intervals into compact download ranges."""
    if not clips:
        return []
    intervals: list[tuple[float, float]] = []
    for c in clips:
        s = max(0.0, round(float(c.start) - pad_sec, 2))
        e = round(float(c.end) + pad_sec, 2)
        if video_duration and video_duration > 0:
            e = min(round(video_duration, 2), e)
        if e > s + 0.5:
            intervals.append((s, e))

    intervals.sort(key=lambda x: x[0])
    merged: list[tuple[float, float]] = []
    for s, e in intervals:
        if merged and s <= merged[-1][1] + merge_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _download_single_segment(
    url: str,
    safe_id: str,
    r_start: float,
    r_end: float,
    seg_dir: Path,
    ffmpeg_exe: str,
    cookies_browser: Optional[str] = None,
    proxy_url: Optional[str] = None,
    cookies_file: Optional[Path] = None,
) -> Path:
    seg_dir.mkdir(parents=True, exist_ok=True)
    seg_key = f"{safe_id}_{int(round(r_start * 10))}_{int(round(r_end * 10))}"
    target_mp4 = seg_dir / f"{seg_key}.mp4"

    lock = _get_lock(f"seg:{seg_key}")
    with lock:
        if target_mp4.exists() and target_mp4.stat().st_size > 30_000:
            try:
                target_mp4.touch()
            except OSError:
                pass
            return target_mp4

        outtmpl = str(seg_dir / f"{seg_key}.%(ext)s")
        ydl_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "ffmpeg_location": ffmpeg_exe,
            "format": (
                "bestvideo[height<=1080][vcodec^=avc1][ext=mp4]+bestaudio[ext=m4a]/"
                "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
                "best[height<=1080][ext=mp4]/"
                "bestvideo[height<=1080]+bestaudio/best"
            ),
            "merge_output_format": "mp4",
            "download_ranges": download_range_func(None, [(r_start, r_end)]),
            "outtmpl": outtmpl,
            "socket_timeout": 30,
        }
        _apply_ytdlp_auth_opts(ydl_opts, cookies_browser=cookies_browser, proxy_url=proxy_url, cookies_file=cookies_file)

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        candidate: Optional[Path] = None
        if target_mp4.exists() and target_mp4.stat().st_size > 30_000:
            candidate = target_mp4
        else:
            matches = sorted(seg_dir.glob(f"{seg_key}.*"), key=lambda p: p.stat().st_size, reverse=True)
            for m in matches:
                if m.suffix.lower() in {".mp4", ".mkv", ".webm"} and m.stat().st_size > 30_000:
                    candidate = m
                    break

        if not candidate:
            raise RuntimeError("Сегмент не был загружен.")

        expected_dur = max(1.0, r_end - r_start)
        actual_dur = _probe_media_duration(ffmpeg_exe, candidate)
        if actual_dur is not None and actual_dur < expected_dur * 0.5:
            try:
                candidate.unlink()
            except OSError:
                pass
            raise RuntimeError(f"Длительность сегмента ({actual_dur:.1f}s) меньше ожидаемой ({expected_dur:.1f}s).")

        return candidate


def download_clips_media(
    url: str,
    video_id: str,
    clips: list[RenderClipInput],
    cache_dir: Path,
    partial_download: bool = True,
    video_duration: Optional[float] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cookies_browser: Optional[str] = None,
    proxy_url: Optional[str] = None,
    cookies_file: Optional[Path] = None,
) -> list[tuple[Path, float, float]]:
    """
    Prepare local media sources for each clip.
    Returns list of (media_path, local_start, local_end) matching `clips`.
    Uses fast partial segment download for long videos when full video isn't cached,
    with automatic fallback to full cached download.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", video_id)
    full_mp4 = cache_dir / f"{safe_id}.mp4"

    # Reuse full cache immediately if already downloaded
    if full_mp4.exists() and full_mp4.stat().st_size > 100_000:
        try:
            full_mp4.touch()
        except OSError:
            pass
        if progress_cb:
            progress_cb(45, "Видео найдено в локальном кэше...")
        return [(full_mp4, float(c.start), float(c.end)) for c in clips]

    total_clips_dur = sum(max(0.0, float(c.end) - float(c.start)) for c in clips)
    should_partial = (
        partial_download
        and len(clips) > 0
        and (
            video_duration is None
            or video_duration > 180.0
            or total_clips_dur < video_duration * 0.5
        )
    )

    if should_partial:
        ranges = merge_clip_ranges(clips, video_duration=video_duration, pad_sec=2.0, merge_gap=6.0)
        # For medium-length videos (<= 15 min) with >= 3 ranges, downloading full video ONCE
        # is much faster than spawning many separate yt-dlp segment processes and caches it for all Shorts!
        prefer_full_once = video_duration is not None and video_duration <= 900.0 and len(ranges) >= 3
        if not prefer_full_once:
            ffmpeg_exe = get_ffmpeg_exe()
            seg_dir = cache_dir / "segments"
            try:
                seg_results: dict[int, tuple[float, float, Path]] = {}
                keep_set: set[Path] = set()
                if progress_cb:
                    progress_cb(12, f"Параллельное скачивание {len(ranges)} отрезк(ов)...")

                workers = max(1, min(3, len(ranges)))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    fut_map = {
                        pool.submit(
                            _download_single_segment,
                            url,
                            safe_id,
                            r_start,
                            r_end,
                            seg_dir,
                            ffmpeg_exe,
                            cookies_browser=cookies_browser,
                            proxy_url=proxy_url,
                            cookies_file=cookies_file,
                        ): (idx, r_start, r_end)
                        for idx, (r_start, r_end) in enumerate(ranges)
                    }
                    done_n = 0
                    for fut in as_completed(fut_map):
                        idx, r_start, r_end = fut_map[fut]
                        seg_path = fut.result()
                        seg_results[idx] = (r_start, r_end, seg_path)
                        keep_set.add(seg_path)
                        done_n += 1
                        if progress_cb:
                            pct = int(12 + (done_n / max(1, len(ranges))) * 34)
                            progress_cb(pct, f"Скачано отрезков: {done_n}/{len(ranges)}...")

                seg_files = [seg_results[i] for i in range(len(ranges))]
                prune_cache(cache_dir, keep_paths=keep_set)

                mapped: list[tuple[Path, float, float]] = []
                for c in clips:
                    cs, ce = float(c.start), float(c.end)
                    matched = None
                    for r_start, r_end, seg_path in seg_files:
                        if cs >= r_start - 0.05 and ce <= r_end + 0.05:
                            local_s = max(0.0, round(cs - r_start, 3))
                            local_e = max(local_s + 0.3, round(ce - r_start, 3))
                            matched = (seg_path, local_s, local_e)
                            break
                    if matched is None:
                        raise RuntimeError("Не удалось сопоставить клип со скачанным сегментом.")
                    mapped.append(matched)

                if progress_cb:
                    progress_cb(46, f"Отрезки готовы ({len(ranges)} шт.) — запуск рендера...")
                return mapped
            except Exception:
                if progress_cb:
                    progress_cb(10, "Переход на полное скачивание видео...")

    full_path = download_video_cached(
        url=url,
        video_id=video_id,
        cache_dir=cache_dir,
        progress_cb=progress_cb,
        cookies_browser=cookies_browser,
        proxy_url=proxy_url,
        cookies_file=cookies_file,
    )
    return [(full_path, float(c.start), float(c.end)) for c in clips]


def download_audio_cached(
    url: str,
    video_id: str,
    cache_dir: Path,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cookies_browser: Optional[str] = None,
    proxy_url: Optional[str] = None,
    cookies_file: Optional[Path] = None,
) -> Path:
    """Download compact audio-only track for Whisper transcription (reuses full video if cached)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", video_id)
    full_mp4 = cache_dir / f"{safe_id}.mp4"
    if full_mp4.exists() and full_mp4.stat().st_size > 100_000:
        if progress_cb:
            progress_cb(25, "Используем аудиодорожку из кэшированного видео...")
        return full_mp4

    lock = _get_lock(f"audio:{safe_id}")
    with lock:
        for ext in (".m4a", ".webm", ".opus", ".mp3", ".mp4"):
            existing = cache_dir / f"{safe_id}_audio{ext}"
            if existing.exists() and existing.stat().st_size > 20_000:
                if progress_cb:
                    progress_cb(25, "Аудиодорожка найдена в кэше...")
                return existing

        ffmpeg_exe = get_ffmpeg_exe()
        outtmpl = str(cache_dir / f"{safe_id}_audio.%(ext)s")

        def hook(d: dict[str, Any]) -> None:
            if not progress_cb:
                return
            if d.get("status") == "downloading":
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                downloaded = d.get("downloaded_bytes") or 0
                if total > 0:
                    pct = int(min(28, max(4, (downloaded / total) * 24 + 4)))
                    progress_cb(pct, f"Скачивание аудио для Whisper ({int(downloaded / total * 100)}%)...")

        ydl_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "ffmpeg_location": ffmpeg_exe,
            "format": "bestaudio[ext=m4a]/bestaudio/best",
            "outtmpl": outtmpl,
            "progress_hooks": [hook],
            "socket_timeout": 30,
        }
        _apply_ytdlp_auth_opts(ydl_opts, cookies_browser=cookies_browser, proxy_url=proxy_url, cookies_file=cookies_file)

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        matches = sorted(cache_dir.glob(f"{safe_id}_audio.*"), key=lambda p: p.stat().st_size, reverse=True)
        for m in matches:
            if m.stat().st_size > 10_000:
                prune_cache(cache_dir, keep_paths={m})
                return m

        raise RuntimeError("Не удалось скачать аудиодорожку для распознавания речи.")
