"""Small helpers shared by the API routers: safe ids/filenames, uploads, history."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import HTTPException

from . import paths
from .models import RenderJob, StorageBucketStats
from .paths import ALLOWED_VIDEO_EXTS

def _safe_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", raw or "")
    if not cleaned:
        raise HTTPException(status_code=400, detail="Некорректный идентификатор.")
    return cleaned


def _safe_asset_name(raw: str) -> str:
    name = Path(raw or "").name
    cleaned = re.sub(r"[^\w.\- ]", "_", name, flags=re.UNICODE).strip()
    if not cleaned or cleaned in (".", ".."):
        raise HTTPException(status_code=400, detail="Некорректное имя файла.")
    return cleaned


def _safe_filename(name: str, fallback: str = "short_video", ext: str = ".mp4") -> str:
    cleaned = re.sub(r"[^\w\s-]", "", name, flags=re.UNICODE).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)[:60]
    return (cleaned or fallback) + ext


def _build_content_disposition(filename: str, fallback_ascii: str, ext: str = ".mp4") -> str:
    """RFC 5987 Content-Disposition safe for Cyrillic/Unicode filenames on Starlette/Uvicorn."""
    ascii_name = re.sub(r"[^a-zA-Z0-9._-]", "_", filename).strip("_")
    if not ascii_name or ascii_name == ext:
        ascii_name = fallback_ascii
    if not ascii_name.lower().endswith(ext.lower()):
        ascii_name += ext
    utf8_encoded = quote(filename, safe="")
    return f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{utf8_encoded}'


def _find_uploaded_media(video_id: str) -> Optional[Path]:
    safe = _safe_id(video_id)
    for ext in ALLOWED_VIDEO_EXTS:
        p = paths.UPLOADS_DIR / f"{safe}{ext}"
        if p.exists():
            return p
    return None


def _list_asset_files(directory: Path, exts: set[str]) -> list[str]:
    if not directory.exists():
        return []
    return sorted(
        [p.name for p in directory.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in exts],
        key=lambda s: s.lower(),
    )


def _dir_bucket_stats(directory: Path) -> StorageBucketStats:
    if not directory.exists():
        return StorageBucketStats(file_count=0, total_bytes=0, total_mb=0.0)
    files = [p for p in directory.rglob("*") if p.is_file()]
    total = 0
    for f in files:
        try:
            total += f.stat().st_size
        except OSError:
            continue
    return StorageBucketStats(
        file_count=len(files),
        total_bytes=total,
        total_mb=round(total / (1024 * 1024), 2),
    )


def _prune_old_uploads(max_age_hours: float = 24.0, keep_video_id: Optional[str] = None) -> int:
    """Automatically remove stale uploaded videos from data/uploads (> max_age_hours) to protect disk space."""
    if not paths.UPLOADS_DIR.exists():
        return 0
    cutoff = time.time() - max(1.0, float(max_age_hours)) * 3600.0
    removed = 0
    for p in paths.UPLOADS_DIR.iterdir():
        if not p.is_file():
            continue
        if keep_video_id and p.stem.startswith(keep_video_id):
            continue
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def _load_saved_history() -> list[RenderJob]:
    items: list[RenderJob] = []
    for meta_file in paths.OUTPUT_DIR.glob("*.json"):
        if meta_file.name.startswith("autopilot_") or meta_file.name.endswith(".req.json"):
            continue
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            job = RenderJob(**data)
            mp4 = paths.OUTPUT_DIR / f"{job.job_id}.mp4"
            if mp4.exists():
                job.can_rebuild = (paths.OUTPUT_DIR / f"{job.job_id}.req.json").exists()
                items.append(job)
        except Exception:
            continue
    items.sort(key=lambda j: j.created_at, reverse=True)
    return items
