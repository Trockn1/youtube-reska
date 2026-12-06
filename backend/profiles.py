"""Channel profiles (built-in presets + user profiles)."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from . import paths
from .models import ChannelProfile, SaveProfileRequest
from .state import PROFILES_LOCK
from .web_common import _safe_id

router = APIRouter()


BUILTIN_PROFILES: list[ChannelProfile] = [
    ChannelProfile(
        profile_id="builtin_hormozi",
        name="🔥 Агрессивный Hormozi",
        builtin=True,
        settings={
            "aspectRatio": "9:16",
            "cropMode": "smart",
            "burnSubtitles": True,
            "subtitleStyle": "hormozi",
            "subtitleFont": "Impact",
            "subtitleAccentColor": "#39FF14",
            "subtitlePosition": "bottom",
            "subtitleScale": "lg",
            "subtitleAnimation": True,
            "subtitleSmartHighlight": True,
            "subtitleAutoEmoji": True,
            "removeSilence": True,
            "minSilenceSec": 0.45,
            "silenceThresholdDb": -31.0,
            "loudnorm": True,
            "nichePreset": "aggressive_hook",
            "uniq": {
                "enabled": True,
                "preset": "custom",
                "mirror_flip": False,
                "zoom_crop": True,
                "ken_burns": False,
                "color_grade": True,
                "speed": 1.06,
                "audio_pitch": True,
                "progress_bar": True,
                "top_hook_banner": False,
                "hook_banner_duration": 3.0,
                "sfx_transitions": True,
                "seamless_loop": False,
                "strip_metadata": True,
                "satisfying_bg": "off",
                "satisfying_split": "50_50",
                "satisfying_audio": True,
                "satisfying_audio_db": -18,
            },
        },
    ),
    ChannelProfile(
        profile_id="builtin_physics",
        name="🎮 Физика + Удержание 9:16",
        builtin=True,
        settings={
            "aspectRatio": "9:16",
            "cropMode": "smart",
            "burnSubtitles": True,
            "subtitleStyle": "hormozi",
            "subtitleFont": "Impact",
            "subtitleAccentColor": "#FFE500",
            "subtitlePosition": "center",
            "subtitleScale": "md",
            "subtitleAnimation": True,
            "subtitleSmartHighlight": True,
            "subtitleAutoEmoji": True,
            "removeSilence": True,
            "minSilenceSec": 0.55,
            "silenceThresholdDb": -32.0,
            "loudnorm": True,
            "nichePreset": "general",
            "uniq": {
                "enabled": True,
                "preset": "custom",
                "mirror_flip": False,
                "zoom_crop": True,
                "ken_burns": False,
                "color_grade": True,
                "speed": 1.04,
                "audio_pitch": True,
                "progress_bar": True,
                "top_hook_banner": False,
                "hook_banner_duration": 3.0,
                "sfx_transitions": True,
                "seamless_loop": False,
                "strip_metadata": True,
                "satisfying_bg": "random",
                "satisfying_split": "50_50",
                "satisfying_audio": True,
                "satisfying_audio_db": -18,
            },
        },
    ),
    ChannelProfile(
        profile_id="builtin_podcast",
        name="🎙 Подкаст / Инсайты",
        builtin=True,
        settings={
            "aspectRatio": "9:16",
            "cropMode": "split",
            "burnSubtitles": True,
            "subtitleStyle": "karaoke",
            "subtitleFont": "Bahnschrift",
            "subtitleAccentColor": "#FFE500",
            "subtitlePosition": "center",
            "subtitleScale": "md",
            "subtitleAnimation": True,
            "subtitleSmartHighlight": True,
            "subtitleAutoEmoji": False,
            "removeSilence": True,
            "minSilenceSec": 0.65,
            "silenceThresholdDb": -34.0,
            "loudnorm": True,
            "nichePreset": "podcast",
            "uniq": {
                "enabled": True,
                "preset": "soft",
                "mirror_flip": False,
                "zoom_crop": True,
                "ken_burns": False,
                "color_grade": True,
                "speed": 1.04,
                "audio_pitch": False,
                "progress_bar": True,
                "top_hook_banner": False,
                "hook_banner_duration": 3.0,
                "sfx_transitions": True,
                "seamless_loop": False,
                "strip_metadata": True,
                "satisfying_bg": "off",
                "satisfying_split": "50_50",
                "satisfying_audio": True,
                "satisfying_audio_db": -18,
            },
        },
    ),
    ChannelProfile(
        profile_id="builtin_loop_edu",
        name="🔁 Обучение + Бесшовная петля",
        builtin=True,
        settings={
            "aspectRatio": "9:16",
            "cropMode": "smart",
            "burnSubtitles": True,
            "subtitleStyle": "neon_box",
            "subtitleFont": "Segoe UI",
            "subtitleAccentColor": "#00E5FF",
            "subtitlePosition": "bottom",
            "subtitleScale": "md",
            "subtitleAnimation": True,
            "subtitleSmartHighlight": True,
            "subtitleAutoEmoji": True,
            "removeSilence": True,
            "minSilenceSec": 0.55,
            "silenceThresholdDb": -32.0,
            "loudnorm": True,
            "nichePreset": "education",
            "uniq": {
                "enabled": True,
                "preset": "custom",
                "mirror_flip": False,
                "zoom_crop": True,
                "ken_burns": False,
                "color_grade": True,
                "speed": 1.04,
                "audio_pitch": False,
                "progress_bar": True,
                "top_hook_banner": False,
                "hook_banner_duration": 3.0,
                "sfx_transitions": True,
                "seamless_loop": True,
                "strip_metadata": True,
                "satisfying_bg": "off",
                "satisfying_split": "50_50",
                "satisfying_audio": True,
                "satisfying_audio_db": -18,
            },
        },
    ),
]


# ===== Channel Profiles (Presets) =====
def _load_custom_profiles() -> list[ChannelProfile]:
    if not paths.PROFILES_FILE.exists():
        return []
    try:
        raw = json.loads(paths.PROFILES_FILE.read_text(encoding="utf-8"))
        return [ChannelProfile(**item) for item in raw if isinstance(item, dict)]
    except Exception:
        return []


def _save_custom_profiles(items: list[ChannelProfile]) -> None:
    paths.PROFILES_FILE.parent.mkdir(parents=True, exist_ok=True)
    paths.PROFILES_FILE.write_text(
        json.dumps([p.model_dump() for p in items], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


@router.get("/api/profiles", response_model=list[ChannelProfile])
def api_list_profiles() -> list[ChannelProfile]:
    with PROFILES_LOCK:
        return [*BUILTIN_PROFILES, *_load_custom_profiles()]


@router.post("/api/profiles", response_model=ChannelProfile)
def api_save_profile(req: SaveProfileRequest) -> ChannelProfile:
    clean_name = req.name.strip()[:64]
    if not clean_name:
        raise HTTPException(status_code=400, detail="Укажите название профиля канала.")
    now_iso = datetime.now(timezone.utc).isoformat()
    with PROFILES_LOCK:
        custom = _load_custom_profiles()
        existing = next((p for p in custom if p.name.lower() == clean_name.lower()), None)
        if existing is not None:
            existing.name = clean_name
            existing.settings = dict(req.settings)
            existing.updated_at = now_iso
            saved = existing
        else:
            saved = ChannelProfile(
                profile_id=f"prof_{uuid.uuid4().hex[:8]}",
                name=clean_name,
                builtin=False,
                settings=dict(req.settings),
                updated_at=now_iso,
            )
            custom.append(saved)
        _save_custom_profiles(custom)
    return saved


@router.delete("/api/profiles/{profile_id}")
def api_delete_profile(profile_id: str) -> dict:
    safe = _safe_id(profile_id)
    if safe.startswith("builtin_"):
        raise HTTPException(status_code=400, detail="Встроенные профили нельзя удалить.")
    with PROFILES_LOCK:
        custom = _load_custom_profiles()
        kept = [p for p in custom if p.profile_id != safe]
        if len(kept) == len(custom):
            raise HTTPException(status_code=404, detail="Профиль не найден.")
        _save_custom_profiles(kept)
    return {"deleted": True, "profile_id": safe}
