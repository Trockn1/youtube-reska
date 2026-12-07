"""Filesystem locations of ClipPulse data (patch these attributes in tests)."""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = DATA_DIR / "outputs"
UPLOADS_DIR = DATA_DIR / "uploads"
MUSIC_DIR = DATA_DIR / "assets" / "music"
WATERMARK_DIR = DATA_DIR / "assets" / "watermarks"
ADS_DIR = DATA_DIR / "assets" / "ads"
COOKIES_FILE = DATA_DIR / "cookies.txt"
PROFILES_FILE = DATA_DIR / "profiles.json"
STATIC_DIR = BASE_DIR / "static"

for _d in (CACHE_DIR, OUTPUT_DIR, UPLOADS_DIR, MUSIC_DIR, WATERMARK_DIR, ADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ALLOWED_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
ALLOWED_MUSIC_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
ALLOWED_WM_EXTS = {".png", ".webp"}
