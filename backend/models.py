from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

SUPPORTED_GEMINI_MODELS = [
    {"id": "gemini-4-hydrogen", "label": "Gemini 4 Hydrogen (быстрая и сбалансированная)"},
    {"id": "gemini-4-argon", "label": "Gemini 4 Argon (эффективное рассуждение)"},
    {"id": "gemini-4-neon", "label": "Gemini 4 Neon (высокая точность и виральность)"},
    {"id": "gemini-4-carbon", "label": "Gemini 4 Carbon (флагманская модель)"},
    {"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash-Lite (ультрабыстрая и экономная)"},
]

SUPPORTED_SUBTITLE_FONTS = [
    "Arial",
    "Impact",
    "Bahnschrift",
    "Segoe UI",
    "Trebuchet MS",
    "Verdana",
    "Montserrat",
]


class WordTiming(BaseModel):
    start: float
    end: float
    word: str


class TranscriptCue(BaseModel):
    start: float
    end: float
    text: str
    words: list[WordTiming] = Field(default_factory=list)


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


class ShortPack(BaseModel):
    pack_id: str
    short_title: str
    summary: str
    score: int = Field(default=85, ge=1, le=100)
    clips: list[ClipSegment] = Field(default_factory=list)


class AnalyzeRequest(BaseModel):
    url: str
    target_duration: int = Field(default=55, ge=15, le=60)
    mode: Literal["auto", "ai", "local"] = "auto"
    shorts_count: int = Field(default=1, ge=1, le=5)
    gemini_api_key: Optional[str] = None
    gemini_model: str = DEFAULT_GEMINI_MODEL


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
    transcript_source: Optional[Literal["youtube", "whisper"]] = None
    has_word_timings: bool = False
    has_heatmap: bool = False


class AnalyzeResponse(BaseModel):
    video: VideoMeta
    analysis_mode_used: Literal["ai", "local"]
    notice: Optional[str] = None
    short_title: str
    overall_summary: str
    clips: list[ClipSegment]
    shorts: list[ShortPack] = Field(default_factory=list)
    heatmap: list[HeatmapPoint] = Field(default_factory=list)
    chapters: list[ChapterInfo] = Field(default_factory=list)
    transcript: list[TranscriptCue] = Field(default_factory=list)
    whisper_available: bool = False


class TranscribeRequest(BaseModel):
    url: str
    video_id: str
    model_size: Literal["tiny", "base", "small"] = "base"
    language: Optional[str] = None
    reanalyze: bool = True
    target_duration: int = Field(default=55, ge=15, le=60)
    mode: Literal["auto", "ai", "local"] = "auto"
    shorts_count: int = Field(default=1, ge=1, le=5)
    gemini_api_key: Optional[str] = None
    gemini_model: str = DEFAULT_GEMINI_MODEL


class TranscribeJob(BaseModel):
    job_id: str
    status: Literal["queued", "downloading", "transcribing", "analyzing", "done", "error"]
    progress: int = Field(default=0, ge=0, le=100)
    stage: str = "Ожидание..."
    error: Optional[str] = None
    language: Optional[str] = None
    transcript: list[TranscriptCue] = Field(default_factory=list)
    analysis: Optional[AnalyzeResponse] = None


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


CropMode = Literal["crop", "blur", "smart", "split"]
SubtitleStyle = Literal["classic", "karaoke", "hormozi", "neon_box"]


class RenderRequest(BaseModel):
    url: str
    video_id: str
    video_title: str
    short_title: str
    video_duration: Optional[float] = None
    clips: list[RenderClipInput]
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    crop_mode: CropMode = "smart"
    burn_subtitles: bool = True
    subtitle_style: SubtitleStyle = "karaoke"
    subtitle_position: Literal["bottom", "center", "top"] = "bottom"
    subtitle_scale: Literal["sm", "md", "lg"] = "md"
    subtitle_font: str = "Arial"
    subtitle_accent_color: str = "#FFE500"
    subtitle_animation: bool = True
    remove_silence: bool = False
    silence_threshold_db: float = Field(default=-32.0, ge=-50.0, le=-15.0)
    min_silence_sec: float = Field(default=0.55, ge=0.25, le=2.0)
    audio_crossfade: bool = True
    partial_download: bool = True
    uniqualization: UniqualizationOptions = Field(default_factory=UniqualizationOptions)
    transcript: list[TranscriptCue] = Field(default_factory=list)


class BatchRenderItem(BaseModel):
    pack_id: Optional[str] = None
    short_title: str
    clips: list[RenderClipInput]


class BatchRenderRequest(BaseModel):
    url: str
    video_id: str
    video_title: str
    video_duration: Optional[float] = None
    items: list[BatchRenderItem]
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    crop_mode: CropMode = "smart"
    burn_subtitles: bool = True
    subtitle_style: SubtitleStyle = "karaoke"
    subtitle_position: Literal["bottom", "center", "top"] = "bottom"
    subtitle_scale: Literal["sm", "md", "lg"] = "md"
    subtitle_font: str = "Arial"
    subtitle_accent_color: str = "#FFE500"
    subtitle_animation: bool = True
    remove_silence: bool = False
    silence_threshold_db: float = Field(default=-32.0, ge=-50.0, le=-15.0)
    min_silence_sec: float = Field(default=0.55, ge=0.25, le=2.0)
    audio_crossfade: bool = True
    partial_download: bool = True
    uniqualization: UniqualizationOptions = Field(default_factory=UniqualizationOptions)
    transcript: list[TranscriptCue] = Field(default_factory=list)


class RenderJob(BaseModel):
    job_id: str
    batch_id: Optional[str] = None
    pack_id: Optional[str] = None
    status: Literal["queued", "downloading", "rendering", "done", "error"]
    progress: int = Field(default=0, ge=0, le=100)
    stage: str = "Ожидание..."
    error: Optional[str] = None
    output_url: Optional[str] = None
    download_filename: Optional[str] = None
    duration: Optional[float] = None
    aspect_ratio: str = "9:16"
    crop_mode: str = "smart"
    burn_subtitles: bool = True
    subtitle_style: str = "karaoke"
    uniqualized: bool = False
    short_title: str = ""
    video_title: str = ""
    video_id: str = ""
    created_at: str = ""


class BatchRenderResponse(BaseModel):
    batch_id: str
    jobs: list[RenderJob]


class CacheStats(BaseModel):
    file_count: int
    total_bytes: int
    total_mb: float
    max_gb: float
    max_days: int
