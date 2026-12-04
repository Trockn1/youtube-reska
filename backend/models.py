from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class TranscriptCue(BaseModel):
    start: float
    end: float
    text: str


class HeatmapPoint(BaseModel):
    start_time: float
    end_time: float
    value: float


class ChapterInfo(BaseModel):
    start_time: float
    end_time: float
    title: str


class ClipSegment(BaseModel):
    id: str
    start: float
    end: float
    title: str
    reason: str
    score: int = Field(default=80, ge=1, le=100)
    excerpt: str = ""
    enabled: bool = True


class AnalyzeRequest(BaseModel):
    url: str
    target_duration: int = Field(default=55, ge=15, le=60)
    mode: Literal["auto", "ai", "local"] = "auto"
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.5-flash"


class VideoMeta(BaseModel):
    video_id: str
    url: str
    title: str
    channel: str
    duration: float
    thumbnail: str
    view_count: Optional[int] = None
    has_transcript: bool = False
    transcript_language: Optional[str] = None
    has_heatmap: bool = False


class AnalyzeResponse(BaseModel):
    video: VideoMeta
    analysis_mode_used: Literal["ai", "local"]
    notice: Optional[str] = None
    short_title: str
    overall_summary: str
    clips: list[ClipSegment]
    heatmap: list[HeatmapPoint] = Field(default_factory=list)
    chapters: list[ChapterInfo] = Field(default_factory=list)
    transcript: list[TranscriptCue] = Field(default_factory=list)


class RenderClipInput(BaseModel):
    start: float
    end: float
    title: str = ""


class UniqualizationOptions(BaseModel):
    enabled: bool = True
    preset: Literal["off", "soft", "strong", "custom"] = "soft"
    mirror_flip: bool = False
    zoom_crop: bool = True
    color_grade: bool = True
    speed: float = Field(default=1.04, ge=0.9, le=1.25)
    audio_pitch: bool = True
    progress_bar: bool = True
    top_hook_banner: bool = False
    strip_metadata: bool = True


class RenderRequest(BaseModel):
    url: str
    video_id: str
    video_title: str
    short_title: str
    clips: list[RenderClipInput]
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    crop_mode: Literal["crop", "blur"] = "crop"
    burn_subtitles: bool = True
    subtitle_style: Literal["classic", "karaoke", "neon_box"] = "karaoke"
    subtitle_position: Literal["bottom", "center", "top"] = "bottom"
    uniqualization: UniqualizationOptions = Field(default_factory=UniqualizationOptions)
    transcript: list[TranscriptCue] = Field(default_factory=list)


class RenderJob(BaseModel):
    job_id: str
    status: Literal["queued", "downloading", "rendering", "done", "error"]
    progress: int = Field(default=0, ge=0, le=100)
    stage: str = "Ожидание..."
    error: Optional[str] = None
    output_url: Optional[str] = None
    download_filename: Optional[str] = None
    duration: Optional[float] = None
    aspect_ratio: str = "9:16"
    crop_mode: str = "crop"
    burn_subtitles: bool = True
    subtitle_style: str = "karaoke"
    uniqualized: bool = False
    short_title: str = ""
    video_title: str = ""
    video_id: str = ""
    created_at: str = ""
