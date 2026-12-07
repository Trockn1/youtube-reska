from __future__ import annotations

import html
import json
import math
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

from .cancel_registry import CANCEL_REGISTRY, JobCancelledError
from .models import (
    SUPPORTED_COOKIE_BROWSERS,
    CacheStats,
    ChapterInfo,
    HeatmapPoint,
    RenderClipInput,
    TranscriptCue,
    VideoMeta,
    ViewerMark,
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


_AVUTIL_MAJOR: dict[str, int] = {}


def _avutil_major(exe: str) -> int:
    """libavutil major version of an FFmpeg build (59 = FFmpeg 7.0); 0 when unknown."""
    if exe not in _AVUTIL_MAJOR:
        try:
            out = subprocess.run(
                [exe, "-hide_banner", "-version"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8", errors="replace", timeout=10,
            ).stdout or ""
            m = re.search(r"^libavutil\s+(\d+)\.", out, flags=re.M)
            _AVUTIL_MAJOR[exe] = int(m.group(1)) if m else 0
        except Exception:
            _AVUTIL_MAJOR[exe] = 0
    return _AVUTIL_MAJOR[exe]


def filter_script_args(ffmpeg_exe: str, script_path: Path) -> list[str]:
    """
    Read a long filter_complex from a file. FFmpeg 7+ does this with `-/filter_complex <file>`;
    `-filter_complex_script` is gone in FFmpeg 9 (the bundled imageio-ffmpeg build), so only very old builds get it.
    """
    if 0 < _avutil_major(ffmpeg_exe) < 59:
        return ["-filter_complex_script", str(script_path)]
    return ["-/filter_complex", str(script_path)]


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
                        picked = dict(fmt)
                        picked["_auto"] = source_key == "automatic_captions"
                        return lang, picked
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
        "extractor_retries": 2,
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
        captions_auto=bool(transcript) and bool((sub_fmt or {}).get("_auto")),
        tags=_author_tags(info),
        categories=[str(c) for c in (info.get("categories") or []) if c][:3],
    )
    return meta, transcript, heatmap, chapters


DESC_HASHTAG_RX = re.compile(r"(?<![\w&])#([^\s#.,!?;:()\[\]«»\"'/]{2,40})")


def _author_tags(info: dict) -> list[str]:
    """The author's own tags plus the hashtags written in the description: they name the game / topic."""
    raw = [str(t) for t in (info.get("tags") or []) if t]
    raw += DESC_HASHTAG_RX.findall(str(info.get("description") or ""))
    out: list[str] = []
    seen: set[str] = set()
    for t in raw:
        t = re.sub(r"\s+", " ", t).strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t[:60])
    return out[:40]


# ===== Viewer timestamps from YouTube comments ("3:45 😂 он не ожидал") =====
COMMENT_TS_RX = re.compile(r"(?<![\d:.,])(?:(\d{1,2}):)?([0-5]?\d):([0-5]\d)(?![\d:])")
CLOCK_BEFORE_RX = re.compile(r"(?:\b(?:в|во|к|до|с|со|около|at|by)|утр\w*|вечер\w*)\s*$")
CLOCK_AFTER_RX = re.compile(r"\s*(?:утра|вечера|дня|ночи|мск|по\s|am\b|pm\b|ч\b)")
COMMENT_REACTION_RX = re.compile(
    r"😂|🤣|😭|💀|🔥|😱|😳|🤯|❤|👏|ахах|хаха|азаз|ржу|ржал|ору|орал|угар|жиз|шок|легенд|"
    r"мурашк|топ\b|лучш|момент|lol|lmao|haha|insane|crazy|best part|goat",
    re.IGNORECASE,
)


def parse_comment_timestamps(comments: list[dict[str, Any]], duration: float) -> list[ViewerMark]:
    """
    Turn raw yt-dlp comments into weighted viewer marks.
    A single "12:10 😂" with many likes is a strong signal; a table of contents with 15 timestamps
    (navigation, not a reaction) is spread thin over its entries.
    """
    marks: list[ViewerMark] = []
    if duration <= 0:
        return marks
    for c in comments or []:
        if not isinstance(c, dict):
            continue
        text = str(c.get("text") or "")
        if not text or ":" not in text:
            continue
        times: list[float] = []
        for m in COMMENT_TS_RX.finditer(text):
            before = text[max(0, m.start() - 8) : m.start()].lower()
            after = text[m.end() : m.end() + 8].lower()
            if CLOCK_BEFORE_RX.search(before) and (m.group(3) in ("00", "30") or CLOCK_AFTER_RX.match(after)):
                continue  # "в 8:00 утра" is a clock time, not a moment of the video
            h = int(m.group(1) or 0)
            t = h * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            if 0 < t < duration - 1 and all(abs(t - x) > 2 for x in times):
                times.append(float(t))
        if not times:
            continue
        try:
            likes = max(0, int(c.get("like_count") or 0))
        except (TypeError, ValueError):
            likes = 0
        weight = 1.0 + min(4.0, 0.8 * math.log1p(likes))
        if COMMENT_REACTION_RX.search(text):
            weight *= 1.3
        if len(times) >= 4:
            weight *= 0.6 / len(times)  # chapter-like list
        elif len(times) > 1:
            weight /= len(times)
        snippet = re.sub(r"\s+", " ", text).strip()[:140]
        for t in times:
            marks.append(ViewerMark(time=round(t, 1), weight=round(weight, 3), likes=likes, text=snippet))
    marks.sort(key=lambda m: m.time)
    return marks


def fetch_viewer_marks(
    url: str,
    duration: float,
    cookies_browser: Optional[str] = None,
    proxy_url: Optional[str] = None,
    cookies_file: Optional[Path] = None,
    max_comments: int = 300,
) -> list[ViewerMark]:
    """Top comments of a YouTube video -> timestamps viewers pointed at. Network-only, no download."""
    clean_url = validate_youtube_url(url)
    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "getcomments": True,
        "ignore_no_formats_error": True,
        "socket_timeout": 15,
        "extractor_retries": 1,
        "extractor_args": {
            "youtube": {
                "comment_sort": ["top"],
                # max-comments, max-parents, max-replies, max-replies-per-thread, max-depth
                "max_comments": [str(max_comments), str(max_comments), "0", "0", "1"],
            }
        },
    }
    _apply_ytdlp_auth_opts(ydl_opts, cookies_browser=cookies_browser, proxy_url=proxy_url, cookies_file=cookies_file)
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        # process=False skips format selection; comments are fetched by the post-extractor hook
        info = ydl.extract_info(clean_url, download=False, process=False) or {}
        yt_dlp.YoutubeDL.post_extract(info)
    comments = info.get("comments") or []
    return parse_comment_timestamps(comments, duration)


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


_VIDEO_FORMAT_SELECTOR = (
    "bestvideo[height<=1080][vcodec^=avc1][ext=mp4]+bestaudio[ext=m4a]/"
    "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
    "best[height<=1080][ext=mp4]/"
    "bestvideo[height<=1080]+bestaudio/best"
)

_DIRECT_FFMPEG_PROTOCOLS = {"http", "https", "m3u8", "m3u8_native"}


def _find_cached_full_media(cache_dir: Path, safe_id: str, ffmpeg_exe: str) -> Optional[Path]:
    """Locate a valid cached full video (.mp4/.mkv/.webm); auto-delete corrupted files."""
    for ext in (".mp4", ".mkv", ".webm"):
        cand = cache_dir / f"{safe_id}{ext}"
        if cand.exists() and cand.stat().st_size > 100_000:
            if _probe_media_duration(ffmpeg_exe, cand) is not None:
                try:
                    cand.touch()
                except OSError:
                    pass
                return cand
            try:
                cand.unlink(missing_ok=True)
            except OSError:
                pass
    return None


def download_video_cached(
    url: str,
    video_id: str,
    cache_dir: Path,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cookies_browser: Optional[str] = None,
    proxy_url: Optional[str] = None,
    cookies_file: Optional[Path] = None,
    cancel_key: Optional[str] = None,
) -> Path:
    """Download full video into cache_dir/{video_id}.mp4 (reuses existing cache, thread-safe)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", video_id)
    target_mp4 = cache_dir / f"{safe_id}.mp4"

    lock = _get_lock(f"full:{safe_id}")
    with lock:
        prune_cache(cache_dir, keep_paths={target_mp4})
        ffmpeg_exe = get_ffmpeg_exe()
        cached = _find_cached_full_media(cache_dir, safe_id, ffmpeg_exe)
        if cached is not None:
            if progress_cb:
                progress_cb(45, "Видео найдено в локальном кэше...")
            return cached

        outtmpl = str(cache_dir / f"{safe_id}.%(ext)s")

        stream_state = {"done_count": 0}

        def hook(d: dict[str, Any]) -> None:
            if cancel_key and CANCEL_REGISTRY.is_cancelled(cancel_key):
                raise JobCancelledError("Загрузка отменена пользователем.")
            if not progress_cb:
                return
            status = d.get("status")
            if status == "downloading":
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                downloaded = d.get("downloaded_bytes") or 0
                speed = d.get("speed") or 0
                speed_txt = f" • {speed / (1024 * 1024):.1f} МБ/с" if speed and speed > 0 else ""
                is_audio_phase = stream_state["done_count"] >= 1
                if total > 0:
                    frac = max(0.0, min(1.0, downloaded / total))
                    if is_audio_phase:
                        pct = int(min(46, max(39, 39 + frac * 7)))
                        progress_cb(pct, f"Скачивание аудиодорожки: {int(frac * 100)}%{speed_txt}...")
                    else:
                        pct = int(min(38, max(5, 5 + frac * 33)))
                        progress_cb(pct, f"Скачивание видео: {int(frac * 100)}%{speed_txt}...")
                else:
                    mb_done = downloaded / (1024 * 1024)
                    label = "Скачивание аудио" if is_audio_phase else "Скачивание видео"
                    progress_cb(40 if is_audio_phase else 15, f"{label} ({mb_done:.1f} МБ{speed_txt})...")
            elif status == "finished":
                stream_state["done_count"] += 1
                if stream_state["done_count"] == 1:
                    progress_cb(39, "Видео скачано — загружаем аудиодорожку...")
                else:
                    progress_cb(48, "Объединение видео и аудио дорожек...")

        ydl_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "ffmpeg_location": ffmpeg_exe,
            "format": _VIDEO_FORMAT_SELECTOR,
            "merge_output_format": "mp4",
            "outtmpl": outtmpl,
            "progress_hooks": [hook],
            "socket_timeout": 20,
            "retries": 3,
            "fragment_retries": 3,
            "extractor_retries": 2,
            "file_access_retries": 3,
            "concurrent_fragment_downloads": 4,
            "http_chunk_size": 10 * 1024 * 1024,
        }
        _apply_ytdlp_auth_opts(ydl_opts, cookies_browser=cookies_browser, proxy_url=proxy_url, cookies_file=cookies_file)

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
        except Exception:
            for part_f in cache_dir.glob(f"{safe_id}*.part"):
                try:
                    part_f.unlink()
                except OSError:
                    pass
            raise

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


def _format_ffmpeg_headers(headers: Optional[dict[str, Any]], cookies: Optional[str] = None) -> str:
    hdrs: dict[str, str] = {}
    if isinstance(headers, dict):
        for k, v in headers.items():
            if k and v is not None:
                # Avoid CRLF injection and skip Host/Range overrides
                key_s = str(k).strip()
                if key_s.lower() in {"host", "range", "content-length"}:
                    continue
                val_s = str(v).replace("\r", "").replace("\n", "").strip()
                if val_s:
                    hdrs[key_s] = val_s
    if cookies and "Cookie" not in hdrs and "cookie" not in {k.lower() for k in hdrs}:
        hdrs["Cookie"] = str(cookies).replace("\r", "").replace("\n", "").strip()
    if not hdrs:
        return ""
    return "".join(f"{k}: {v}\r\n" for k, v in hdrs.items())


def _extract_stream_sources(
    url: str,
    cookies_browser: Optional[str] = None,
    proxy_url: Optional[str] = None,
    cookies_file: Optional[Path] = None,
) -> Optional[tuple[list[tuple[str, str]], Optional[str]]]:
    """
    Resolve direct video/audio stream URLs ONCE via yt-dlp without downloading.
    Returns ([(stream_url, ffmpeg_headers), ...], http_proxy_or_none) or None if direct FFmpeg seek is unsuitable.
    """
    eff_proxy = (proxy_url or os.environ.get("CLIPPULSE_PROXY", "")).strip()
    http_proxy: Optional[str] = None
    if eff_proxy:
        if eff_proxy.startswith(("http://", "https://")):
            http_proxy = eff_proxy
        else:
            # FFmpeg does not natively support SOCKS proxies; let yt-dlp full downloader handle it.
            return None

    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "format": _VIDEO_FORMAT_SELECTOR,
        "socket_timeout": 20,
    }
    _apply_ytdlp_auth_opts(ydl_opts, cookies_browser=cookies_browser, proxy_url=proxy_url, cookies_file=cookies_file)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    if not isinstance(info, dict):
        return None

    req_fmts = info.get("requested_formats")
    raw_entries: list[dict[str, Any]]
    if isinstance(req_fmts, list) and len(req_fmts) >= 1:
        raw_entries = [f for f in req_fmts if isinstance(f, dict)]
    elif info.get("url"):
        raw_entries = [info]
    else:
        return None

    base_headers = info.get("http_headers") if isinstance(info.get("http_headers"), dict) else {}
    streams: list[tuple[str, str]] = []
    for fmt in raw_entries[:2]:
        s_url = str(fmt.get("url") or "").strip()
        proto = str(fmt.get("protocol") or "https").lower()
        if not s_url.startswith(("http://", "https://")):
            return None
        if proto not in _DIRECT_FFMPEG_PROTOCOLS:
            return None
        merged_hdrs = dict(base_headers)
        if isinstance(fmt.get("http_headers"), dict):
            merged_hdrs.update(fmt["http_headers"])
        hdr_block = _format_ffmpeg_headers(merged_hdrs, cookies=fmt.get("cookies") or info.get("cookies"))
        streams.append((s_url, hdr_block))

    if not streams:
        return None
    return streams, http_proxy


def _download_single_segment(
    streams: list[tuple[str, str]],
    safe_id: str,
    r_start: float,
    r_end: float,
    seg_dir: Path,
    ffmpeg_exe: str,
    http_proxy: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    cancel_key: Optional[str] = None,
    rw_timeout_sec: int = 10,
    hard_timeout_sec: Optional[int] = None,
) -> Path:
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Скачивание сегмента отменено.")

    seg_dir.mkdir(parents=True, exist_ok=True)
    seg_key = f"{safe_id}_{int(round(r_start * 10))}_{int(round(r_end * 10))}"
    target_mp4 = seg_dir / f"{seg_key}.mp4"
    temp_mp4 = seg_dir / f"{seg_key}.{threading.get_ident()}.part.mp4"

    lock = _get_lock(f"seg:{seg_key}")
    with lock:
        if target_mp4.exists() and target_mp4.stat().st_size > 30_000:
            try:
                target_mp4.touch()
            except OSError:
                pass
            return target_mp4

        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Скачивание сегмента отменено.")

        seg_dur = max(1.0, round(r_end - r_start, 2))
        timeout_s = hard_timeout_sec if hard_timeout_sec is not None else max(18, min(60, int(seg_dur * 1.2) + 14))

        cmd: list[str] = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
        ]
        for stream_url, hdr_block in streams:
            cmd.extend([
                "-rw_timeout",
                str(max(5, rw_timeout_sec) * 1_000_000),
                "-reconnect",
                "1",
                "-reconnect_streamed",
                "1",
                "-reconnect_on_network_error",
                "1",
                "-reconnect_delay_max",
                "3",
                "-reconnect_max_retries",
                "2",
            ])
            if http_proxy:
                cmd.extend(["-http_proxy", http_proxy])
            if hdr_block:
                cmd.extend(["-headers", hdr_block])
            cmd.extend(["-ss", f"{r_start:.2f}", "-t", f"{seg_dur:.2f}", "-i", stream_url])

        if len(streams) >= 2:
            cmd.extend(["-map", "0:v:0", "-map", "1:a:0?"])
        cmd.extend(["-c", "copy", "-movflags", "+faststart", str(temp_mp4)])

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        CANCEL_REGISTRY.register_process(cancel_key, proc)
        deadline = time.monotonic() + timeout_s
        stderr_text = ""
        try:
            while True:
                if (cancel_event is not None and cancel_event.is_set()) or (cancel_key and CANCEL_REGISTRY.is_cancelled(cancel_key)):
                    proc.kill()
                    proc.wait(timeout=3)
                    raise JobCancelledError("Скачивание сегмента отменено.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    proc.kill()
                    proc.wait(timeout=3)
                    raise RuntimeError(f"Таймаут скачивания сегмента ({timeout_s}с).")
                try:
                    _, stderr_text = proc.communicate(timeout=min(0.5, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
        except Exception:
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
            try:
                temp_mp4.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        finally:
            CANCEL_REGISTRY.unregister_process(cancel_key, proc)

        if proc.returncode != 0 or not temp_mp4.exists() or temp_mp4.stat().st_size <= 30_000:
            err_tail = (stderr_text or "").strip()[-240:]
            try:
                temp_mp4.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError(f"Ошибка загрузки сегмента FFmpeg: {err_tail or 'пустой файл'}")

        actual_dur = _probe_media_duration(ffmpeg_exe, temp_mp4)
        if actual_dur is not None and actual_dur < seg_dur * 0.5:
            try:
                temp_mp4.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError(f"Длительность сегмента ({actual_dur:.1f}s) меньше ожидаемой ({seg_dur:.1f}s).")

        temp_mp4.replace(target_mp4)
        return target_mp4


def should_prefer_full_download(video_duration: Optional[float], range_count: int) -> bool:
    """
    Decide whether one native chunked full download is faster and more reliable
    than multiple separate HTTP range-seeks via FFmpeg.
    """
    if video_duration is None or video_duration <= 0:
        return False
    if video_duration <= 1800.0:
        return True
    if video_duration <= 2700.0 and range_count >= 2:
        return True
    return False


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
    cancel_key: Optional[str] = None,
) -> list[tuple[Path, float, float]]:
    """
    Prepare local media sources for each clip.
    Returns list of (media_path, local_start, local_end) matching `clips`.
    Uses fast timeout-enforced partial segment download for very long videos when full video
    isn't cached, with automatic fallback to native chunked full cached download.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", video_id)

    # Reuse full cache immediately if already downloaded and valid (.mp4/.mkv/.webm)
    cached_full = _find_cached_full_media(cache_dir, safe_id, get_ffmpeg_exe())
    if cached_full is not None:
        if progress_cb:
            progress_cb(45, "Видео найдено в локальном кэше...")
        return [(cached_full, float(c.start), float(c.end)) for c in clips]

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
        prefer_full_once = should_prefer_full_download(video_duration, len(ranges))
        if not prefer_full_once:
            ffmpeg_exe = get_ffmpeg_exe()
            seg_dir = cache_dir / "segments"
            cancel_event = threading.Event()
            try:
                if progress_cb:
                    progress_cb(10, f"Подготовка потоков для {len(ranges)} отрезк(ов)...")

                extracted = _extract_stream_sources(
                    url=url,
                    cookies_browser=cookies_browser,
                    proxy_url=proxy_url,
                    cookies_file=cookies_file,
                )
                if extracted is None:
                    raise RuntimeError("Прямая загрузка сегментов недоступна для этого потока.")
                streams, http_proxy = extracted

                seg_results: dict[int, tuple[float, float, Path]] = {}
                keep_set: set[Path] = set()
                if progress_cb:
                    progress_cb(14, f"Быстрое скачивание {len(ranges)} отрезк(ов)...")

                # Max 2 concurrent HTTP range seeks avoids YouTube per-IP throttling/stalls
                workers = max(1, min(2, len(ranges)))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    fut_map = {
                        pool.submit(
                            _download_single_segment,
                            streams,
                            safe_id,
                            r_start,
                            r_end,
                            seg_dir,
                            ffmpeg_exe,
                            http_proxy=http_proxy,
                            cancel_event=cancel_event,
                            cancel_key=cancel_key,
                        ): (idx, r_start, r_end)
                        for idx, (r_start, r_end) in enumerate(ranges)
                    }
                    done_n = 0
                    try:
                        for fut in as_completed(fut_map):
                            idx, r_start, r_end = fut_map[fut]
                            seg_path = fut.result()
                            seg_results[idx] = (r_start, r_end, seg_path)
                            keep_set.add(seg_path)
                            done_n += 1
                            if progress_cb:
                                pct = int(14 + (done_n / max(1, len(ranges))) * 32)
                                progress_cb(pct, f"Скачано отрезков: {done_n}/{len(ranges)}...")
                    except Exception:
                        cancel_event.set()
                        for pending_fut in fut_map:
                            pending_fut.cancel()
                        raise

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
            except JobCancelledError:
                cancel_event.set()
                raise
            except Exception:
                cancel_event.set()
                if cancel_key and CANCEL_REGISTRY.is_cancelled(cancel_key):
                    raise JobCancelledError("Загрузка отменена пользователем.")
                if progress_cb:
                    progress_cb(10, "Переход на прямое скачивание видео...")

    if cancel_key and CANCEL_REGISTRY.is_cancelled(cancel_key):
        raise JobCancelledError("Загрузка отменена пользователем.")

    full_path = download_video_cached(
        url=url,
        video_id=video_id,
        cache_dir=cache_dir,
        progress_cb=progress_cb,
        cookies_browser=cookies_browser,
        proxy_url=proxy_url,
        cookies_file=cookies_file,
        cancel_key=cancel_key,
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
    cancel_key: Optional[str] = None,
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
            if cancel_key and CANCEL_REGISTRY.is_cancelled(cancel_key):
                raise JobCancelledError("Загрузка отменена пользователем.")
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
            "socket_timeout": 20,
            "retries": 3,
            "fragment_retries": 3,
            "extractor_retries": 2,
            "file_access_retries": 3,
            "http_chunk_size": 10 * 1024 * 1024,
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
