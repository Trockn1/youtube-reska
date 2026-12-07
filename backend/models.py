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

NICHE_PRESETS: dict[str, dict[str, str]] = {
    "general": {
        "label": "Универсальный (виральные хуки)",
        "instruction": "Выбирай самые цепляющие, эмоциональные и самодостаточные моменты с сильным хуком в первые 3 секунды.",
    },
    "podcast": {
        "label": "Подкаст / Интервью (инсайты)",
        "instruction": "Фокус на глубоких инсайтах, спорных утверждениях, личных историях и неожиданных признаниях гостей. Сохраняй целостность аргумента.",
    },
    "humor": {
        "label": "Юмор / Стримы / Мемы",
        "instruction": "Ищи самые смешные моменты, панчлайны, неловкие ситуации, живые реакции и резкие повороты диалога.",
    },
    "education": {
        "label": "Обучение / Гайды / Разбор",
        "instruction": "Выбирай конкретные пошаговые советы, лайфхаки, разоблачения мифов и чёткие объяснения сложных вещей простыми словами.",
    },
    "aggressive_hook": {
        "label": "Агрессивный хук (макс. удержание)",
        "instruction": "Ищи самые провокационные, контрастные и шокирующие заявления. Первые 2 секунды должны бить прямо в боль или интригу без раскачки, резкий темп, максимальный кликбейт в заголовке.",
    },
    "business": {
        "label": "Бизнес / Деньги / Мотивация",
        "instruction": "Ищи жёсткие инсайты про деньги, ошибки предпринимателей, конкретные цифры, кейсы и сильные мотивационные тезисы.",
    },
    "custom": {
        "label": "Свой промпт",
        "instruction": "",
    },
}

SUPPORTED_COOKIE_BROWSERS = ["chrome", "edge", "firefox", "brave", "opera", "chromium", "safari"]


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
    # Multi-signal engine breakdown (0..1): hook, interest, climax, payoff, density
    signals: Optional[dict[str, float]] = None


class ViralMetrics(BaseModel):
    overall_score: int = Field(default=75, ge=0, le=100)
    viral_probability: int = Field(default=68, ge=1, le=99)
    grade: Literal["S", "A", "B", "C", "D"] = "B"
    verdict: str = "Хороший потенциал"
    hook_score: int = Field(default=75, ge=0, le=100)
    interest_score: int = Field(default=75, ge=0, le=100)
    engagement_score: int = Field(default=70, ge=0, le=100)
    retention_score: int = Field(default=75, ge=0, le=100)
    emotion_score: int = Field(default=70, ge=0, le=100)
    payoff_score: int = Field(default=72, ge=0, le=100)
    strengths: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    scored_by: Literal["ai", "local"] = "local"


class ShortPack(BaseModel):
    pack_id: str
    short_title: str
    summary: str
    score: int = Field(default=85, ge=0, le=100)
    clips: list[ClipSegment] = Field(default_factory=list)
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)
    pinned_comment: str = ""
    title_variants: list[str] = Field(default_factory=list)
    viral_metrics: Optional[ViralMetrics] = None


PacingMode = Literal["story", "montage"]
AnalysisMode = Literal["auto", "ai", "local_llm", "local"]


class ScoreRequest(BaseModel):
    video: VideoMeta
    short_title: str = ""
    clips: list[ClipSegment]
    transcript: list[TranscriptCue] = Field(default_factory=list)
    heatmap: list[HeatmapPoint] = Field(default_factory=list)
    burn_subtitles: bool = True
    remove_silence: bool = False
    crop_mode: str = "smart"
    aspect_ratio: str = "9:16"
    mode: AnalysisMode = "auto"
    gemini_api_key: Optional[str] = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    local_llm_url: Optional[str] = None
    local_llm_model: Optional[str] = None


class AnalyzeRequest(BaseModel):
    url: str
    target_duration: int = Field(default=55, ge=15, le=60)
    mode: AnalysisMode = "auto"
    pacing_mode: PacingMode = "story"
    shorts_count: int = Field(default=1, ge=1, le=5)
    niche_preset: str = "general"
    custom_prompt: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    local_llm_url: Optional[str] = None
    local_llm_model: Optional[str] = None
    cookies_browser: Optional[str] = None
    proxy_url: Optional[str] = None


class ViewerMark(BaseModel):
    """A moment viewers pointed at in YouTube comments ("3:45 😂")."""
    time: float
    weight: float = 1.0
    likes: int = 0
    text: str = ""


class VideoMeta(BaseModel):
    video_id: str
    url: str
    title: str
    channel: str
    duration: float
    thumbnail: str
    view_count: Optional[int] = None
    source_type: Literal["youtube", "local"] = "youtube"
    local_media_url: Optional[str] = None
    has_transcript: bool = False
    transcript_language: Optional[str] = None
    transcript_source: Optional[Literal["youtube", "whisper"]] = None
    has_word_timings: bool = False
    has_heatmap: bool = False
    captions_auto: bool = False  # YouTube auto-generated captions (no punctuation, lower accuracy)
    signals_used: list[str] = Field(default_factory=list)  # e.g. audio emotion, visual dynamics
    viewer_marks: list[ViewerMark] = Field(default_factory=list)  # timestamps from YouTube comments
    tags: list[str] = Field(default_factory=list)  # author's YouTube tags + hashtags from the description
    categories: list[str] = Field(default_factory=list)  # YouTube category, e.g. "Gaming", "Education"


class AnalyzeResponse(BaseModel):
    video: VideoMeta
    analysis_mode_used: Literal["ai", "local_llm", "local"]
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
    source_type: Literal["youtube", "local"] = "youtube"
    model_size: Literal["auto", "tiny", "base", "small", "medium", "large-v3-turbo"] = "auto"
    language: Optional[str] = None
    reanalyze: bool = True
    target_duration: int = Field(default=55, ge=15, le=60)
    mode: AnalysisMode = "auto"
    pacing_mode: PacingMode = "story"
    shorts_count: int = Field(default=1, ge=1, le=5)
    niche_preset: str = "general"
    custom_prompt: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    local_llm_url: Optional[str] = None
    local_llm_model: Optional[str] = None
    cookies_browser: Optional[str] = None
    proxy_url: Optional[str] = None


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


SatisfyingBgMode = Literal[
    "off",
    "random",
    "rings",
    "multiply",
    "gap",
    "grow",
    "traps",
    "spikes",
    "race",
    "plinko",
    "battle",
]
SatisfyingSplitRatio = Literal["50_50", "58_42"]


class UniqualizationOptions(BaseModel):
    enabled: bool = True
    preset: Literal["off", "soft", "strong", "custom"] = "soft"
    mirror_flip: bool = False
    zoom_crop: bool = True
    ken_burns: bool = False
    color_grade: bool = True
    speed: float = Field(default=1.04, ge=0.9, le=1.25)
    audio_pitch: bool = True
    progress_bar: bool = True
    top_hook_banner: bool = False
    hook_banner_duration: float = Field(default=3.0, ge=1.0, le=60.0)
    sfx_transitions: bool = True
    seamless_loop: bool = False
    strip_metadata: bool = True
    satisfying_bg: SatisfyingBgMode = "off"
    satisfying_split: SatisfyingSplitRatio = "50_50"
    satisfying_audio: bool = True
    satisfying_audio_db: float = Field(default=-18.0, ge=-36.0, le=-6.0)


CropMode = Literal["crop", "blur", "smart", "split"]
SubtitleStyle = Literal["classic", "karaoke", "hormozi", "neon_box"]
WatermarkPosition = Literal["top_left", "top_right", "bottom_left", "bottom_right"]


class RenderRequest(BaseModel):
    url: str
    video_id: str
    video_title: str
    short_title: str
    source_type: Literal["youtube", "local"] = "youtube"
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
    subtitle_smart_highlight: bool = True
    subtitle_auto_emoji: bool = False
    remove_silence: bool = False
    silence_threshold_db: float = Field(default=-32.0, ge=-50.0, le=-15.0)
    min_silence_sec: float = Field(default=0.55, ge=0.25, le=2.0)
    audio_crossfade: bool = True
    loudnorm: bool = True  # -14 LUFS: Shorts/Reels/TikTok level, no clipping
    music_file: Optional[str] = None
    music_volume_db: float = Field(default=-22.0, ge=-40.0, le=-6.0)
    music_ducking: bool = True
    watermark_file: Optional[str] = None
    ad_file: Optional[str] = None  # advertiser's clip from data/assets/ads: inserted at the best moment
    watermark_position: WatermarkPosition = "top_right"
    watermark_opacity: float = Field(default=0.75, ge=0.15, le=1.0)
    watermark_scale: float = Field(default=0.15, ge=0.06, le=0.35)
    encoder_mode: Literal["auto", "cpu"] = "auto"
    partial_download: bool = True
    cookies_browser: Optional[str] = None
    proxy_url: Optional[str] = None
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)
    pinned_comment: str = ""
    title_variants: list[str] = Field(default_factory=list)
    viral_metrics: Optional[ViralMetrics] = None
    uniqualization: UniqualizationOptions = Field(default_factory=UniqualizationOptions)
    transcript: list[TranscriptCue] = Field(default_factory=list)


class BatchRenderItem(BaseModel):
    pack_id: Optional[str] = None
    short_title: str
    clips: list[RenderClipInput]
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)
    pinned_comment: str = ""
    title_variants: list[str] = Field(default_factory=list)
    viral_metrics: Optional[ViralMetrics] = None


class BatchRenderRequest(BaseModel):
    url: str
    video_id: str
    video_title: str
    source_type: Literal["youtube", "local"] = "youtube"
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
    subtitle_smart_highlight: bool = True
    subtitle_auto_emoji: bool = False
    remove_silence: bool = False
    silence_threshold_db: float = Field(default=-32.0, ge=-50.0, le=-15.0)
    min_silence_sec: float = Field(default=0.55, ge=0.25, le=2.0)
    audio_crossfade: bool = True
    loudnorm: bool = True  # -14 LUFS: Shorts/Reels/TikTok level, no clipping
    music_file: Optional[str] = None
    music_volume_db: float = Field(default=-22.0, ge=-40.0, le=-6.0)
    music_ducking: bool = True
    watermark_file: Optional[str] = None
    ad_file: Optional[str] = None  # advertiser's clip from data/assets/ads: inserted at the best moment
    watermark_position: WatermarkPosition = "top_right"
    watermark_opacity: float = Field(default=0.75, ge=0.15, le=1.0)
    watermark_scale: float = Field(default=0.15, ge=0.06, le=0.35)
    encoder_mode: Literal["auto", "cpu"] = "auto"
    partial_download: bool = True
    cookies_browser: Optional[str] = None
    proxy_url: Optional[str] = None
    uniqualization: UniqualizationOptions = Field(default_factory=UniqualizationOptions)
    transcript: list[TranscriptCue] = Field(default_factory=list)


class RenderJob(BaseModel):
    job_id: str
    batch_id: Optional[str] = None
    pack_id: Optional[str] = None
    status: Literal["queued", "downloading", "rendering", "done", "error", "cancelled"]
    progress: int = Field(default=0, ge=0, le=100)
    stage: str = "Ожидание..."
    error: Optional[str] = None
    output_url: Optional[str] = None
    cover_url: Optional[str] = None
    srt_url: Optional[str] = None
    download_filename: Optional[str] = None
    duration: Optional[float] = None
    encoder_used: Optional[str] = None
    aspect_ratio: str = "9:16"
    crop_mode: str = "smart"
    burn_subtitles: bool = True
    subtitle_style: str = "karaoke"
    uniqualized: bool = False
    satisfying_mode: Optional[str] = None
    ad_at: Optional[float] = None  # second of the finished Short where the ad break starts
    ad_duration: Optional[float] = None
    ad_note: Optional[str] = None  # why this moment, or why the ad could not be inserted
    short_title: str = ""
    video_title: str = ""
    video_id: str = ""
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)
    pinned_comment: str = ""
    title_variants: list[str] = Field(default_factory=list)
    viral_metrics: Optional[ViralMetrics] = None
    can_rebuild: bool = False
    created_at: str = ""


class RebuildJobRequest(BaseModel):
    short_title: Optional[str] = None
    satisfying_bg: Optional[SatisfyingBgMode] = None
    subtitle_style: Optional[SubtitleStyle] = None
    subtitle_accent_color: Optional[str] = None
    crop_mode: Optional[CropMode] = None


class StorageBucketStats(BaseModel):
    file_count: int
    total_bytes: int
    total_mb: float


class StorageStats(BaseModel):
    cache: StorageBucketStats
    uploads: StorageBucketStats
    outputs: StorageBucketStats
    total_mb: float


class BatchRenderResponse(BaseModel):
    batch_id: str
    jobs: list[RenderJob]


class ExportSrtRequest(BaseModel):
    short_title: str = "subtitles"
    clips: list[RenderClipInput]
    transcript: list[TranscriptCue] = Field(default_factory=list)
    speed: float = Field(default=1.0, ge=0.9, le=1.25)


class ExportZipRequest(BaseModel):
    job_ids: list[str]
    archive_name: str = "clippulse_shorts"


class RegenerateCoverRequest(BaseModel):
    frame_time: float = Field(ge=0.0)
    title: Optional[str] = None
    subtitle_font: str = "Impact"
    subtitle_accent_color: str = "#FFE500"


class CacheStats(BaseModel):
    file_count: int
    total_bytes: int
    total_mb: float
    max_gb: float
    max_days: int


class ChannelProfile(BaseModel):
    profile_id: str
    name: str
    builtin: bool = False
    settings: dict = Field(default_factory=dict)
    updated_at: str = ""


class SaveProfileRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    settings: dict = Field(default_factory=dict)


class BatchQueueRequest(BaseModel):
    urls: list[str]
    min_viral_score: int = Field(default=75, ge=0, le=100)
    target_duration: int = Field(default=55, ge=15, le=60)
    shorts_count: int = Field(default=2, ge=1, le=5)
    mode: AnalysisMode = "auto"
    pacing_mode: PacingMode = "story"
    niche_preset: str = "general"
    custom_prompt: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    local_llm_url: Optional[str] = None
    local_llm_model: Optional[str] = None
    cookies_browser: Optional[str] = None
    proxy_url: Optional[str] = None
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    crop_mode: CropMode = "smart"
    burn_subtitles: bool = True
    subtitle_style: SubtitleStyle = "karaoke"
    subtitle_position: Literal["bottom", "center", "top"] = "bottom"
    subtitle_scale: Literal["sm", "md", "lg"] = "md"
    subtitle_font: str = "Arial"
    subtitle_accent_color: str = "#FFE500"
    subtitle_animation: bool = True
    subtitle_smart_highlight: bool = True
    subtitle_auto_emoji: bool = False
    remove_silence: bool = False
    silence_threshold_db: float = Field(default=-32.0, ge=-50.0, le=-15.0)
    min_silence_sec: float = Field(default=0.55, ge=0.25, le=2.0)
    audio_crossfade: bool = True
    loudnorm: bool = True  # -14 LUFS: Shorts/Reels/TikTok level, no clipping
    music_file: Optional[str] = None
    music_volume_db: float = Field(default=-22.0, ge=-40.0, le=-6.0)
    music_ducking: bool = True
    watermark_file: Optional[str] = None
    ad_file: Optional[str] = None  # advertiser's clip from data/assets/ads: inserted at the best moment
    watermark_position: WatermarkPosition = "top_right"
    watermark_opacity: float = Field(default=0.75, ge=0.15, le=1.0)
    watermark_scale: float = Field(default=0.15, ge=0.06, le=0.35)
    encoder_mode: Literal["auto", "cpu"] = "auto"
    partial_download: bool = True
    uniqualization: UniqualizationOptions = Field(default_factory=UniqualizationOptions)


class QueuePackResult(BaseModel):
    pack_id: str
    short_title: str
    score: int = 0
    viral_probability: int = 0
    grade: str = "B"
    accepted: bool = False
    job_id: Optional[str] = None
    status: str = "pending"
    progress: int = 0
    output_url: Optional[str] = None
    download_filename: Optional[str] = None
    error: Optional[str] = None


class QueueVideoItem(BaseModel):
    url: str
    video_id: str = ""
    title: str = ""
    status: Literal["queued", "analyzing", "rendering", "done", "skipped", "error"] = "queued"
    stage: str = "В очереди..."
    error: Optional[str] = None
    packs: list[QueuePackResult] = Field(default_factory=list)


class BatchQueueJob(BaseModel):
    queue_id: str
    status: Literal["queued", "running", "done", "error", "cancelled"]
    min_viral_score: int = 75
    total_urls: int = 0
    processed_urls: int = 0
    accepted_count: int = 0
    skipped_count: int = 0
    rendered_count: int = 0
    items: list[QueueVideoItem] = Field(default_factory=list)
    created_at: str = ""


AutopilotStyle = Literal["auto", "physics", "clean"]


class AutopilotRequest(BaseModel):
    url: str
    style: AutopilotStyle = "auto"
    pacing_mode: PacingMode = "story"
    shorts_count: int = Field(default=3, ge=1, le=5)
    target_duration: int = Field(default=45, ge=20, le=60)
    niche_preset: str = "general"
    mode: AnalysisMode = "auto"
    gemini_api_key: Optional[str] = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    local_llm_url: Optional[str] = None
    local_llm_model: Optional[str] = None
    cookies_browser: Optional[str] = None
    proxy_url: Optional[str] = None
    music_file: Optional[str] = None
    watermark_file: Optional[str] = None
    ad_file: Optional[str] = None  # advertiser's clip from data/assets/ads: inserted at the best moment


class AutopilotItem(BaseModel):
    pack_id: str
    job_id: Optional[str] = None
    short_title: str
    summary: str = ""
    style_badge: str = ""
    satisfying_mode: Optional[str] = None
    crop_mode: str = "smart"
    status: Literal["queued", "downloading", "rendering", "done", "error", "cancelled"] = "queued"
    progress: int = 0
    stage: str = "В очереди..."
    output_url: Optional[str] = None
    cover_url: Optional[str] = None
    srt_url: Optional[str] = None
    download_filename: Optional[str] = None
    duration: Optional[float] = None
    ad_at: Optional[float] = None  # second of the finished Short where the ad break starts
    ad_duration: Optional[float] = None
    ad_note: Optional[str] = None  # why this moment, or why the ad could not be inserted
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)
    pinned_comment: str = ""
    title_variants: list[str] = Field(default_factory=list)
    viral_metrics: Optional[ViralMetrics] = None
    can_rebuild: bool = True
    error: Optional[str] = None


class AutopilotRun(BaseModel):
    run_id: str
    status: Literal["queued", "analyzing", "rendering", "done", "error", "cancelled"]
    progress: int = 0
    stage: str = "Запуск автопилота..."
    style: AutopilotStyle = "auto"
    pacing_mode: PacingMode = "story"
    detected_scene: str = ""
    video: Optional[VideoMeta] = None
    analysis: Optional[AnalyzeResponse] = None
    items: list[AutopilotItem] = Field(default_factory=list)
    error: Optional[str] = None
    created_at: str = ""
