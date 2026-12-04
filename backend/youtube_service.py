from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse

import httpx
import imageio_ffmpeg
import yt_dlp

from .models import ChapterInfo, HeatmapPoint, TranscriptCue, VideoMeta


YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}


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
            # Also match prefix like ru-RU or en-GB
            for pref in preferred_langs:
                for key in tracks:
                    if key.lower().startswith(pref.lower()) and key not in candidate_langs:
                        candidate_langs.append(key)
        if not candidate_langs:
            candidate_langs = [k for k in tracks.keys() if k != "live_chat"]

        for lang in candidate_langs:
            formats = tracks.get(lang) or []
            # Prefer json3 -> vtt -> srv3
            for ext in ("json3", "vtt"):
                for fmt in formats:
                    if fmt.get("ext") == ext and fmt.get("url"):
                        return lang, fmt
    return None, None


def _clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()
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
        if cues and text == cues[-1].text:
            cues[-1].end = max(cues[-1].end, end)
            continue
        cues.append(TranscriptCue(start=start, end=end, text=text))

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
            # Auto-captions often emit rolling prefixes: "hello" then "hello world"
            if cue.text.lower().startswith(prev.text.lower()) and (cue.start - prev.start) < 4.5:
                prev.text = cue.text
                prev.end = max(prev.end, cue.end)
                continue
            # Or repeat the last sentence at the start of the next cue
            if prev.text.lower() == cue.text.lower() and (cue.start - prev.end) < 2.0:
                prev.end = max(prev.end, cue.end)
                continue
            # Clamp overlap so subtitles never stack weirdly
            if cue.start < prev.end:
                prev.end = max(prev.start + 0.2, round(cue.start - 0.02, 3))
        merged.append(TranscriptCue(start=cue.start, end=max(cue.end, cue.start + 0.3), text=cue.text))

    return merged


def fetch_video_bundle(url: str) -> tuple[VideoMeta, list[TranscriptCue], list[HeatmapPoint], list[ChapterInfo]]:
    clean_url = validate_youtube_url(url)

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "extract_flat": False,
        "socket_timeout": 20,
    }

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
        has_heatmap=len(heatmap) > 0,
    )
    return meta, transcript, heatmap, chapters


def download_video_cached(
    url: str,
    video_id: str,
    cache_dir: Path,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Path:
    """Download video into cache_dir/{video_id}.mp4 (reuses existing cache)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", video_id)
    target_mp4 = cache_dir / f"{safe_id}.mp4"

    if target_mp4.exists() and target_mp4.stat().st_size > 100_000:
        if progress_cb:
            progress_cb(45, "Видео найдено в локальном кэше...")
        return target_mp4

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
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

    ydl_opts = {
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

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    if target_mp4.exists():
        return target_mp4

    # Fallback if yt-dlp wrote a slightly different extension
    matches = sorted(cache_dir.glob(f"{safe_id}.*"), key=lambda p: p.stat().st_size, reverse=True)
    for m in matches:
        if m.suffix.lower() in {".mp4", ".mkv", ".webm"} and m.stat().st_size > 100_000:
            return m

    raise RuntimeError("Не удалось скачать видео с YouTube.")
