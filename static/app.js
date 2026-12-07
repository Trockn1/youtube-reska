(() => {
  const STORAGE_KEY = "clippulse_gemini_api_key";
  const STORAGE_MODEL = "clippulse_gemini_model";
  const STORAGE_LOCAL_LLM_URL = "clippulse_local_llm_url";
  const STORAGE_LOCAL_LLM_MODEL = "clippulse_local_llm_model";
  const STORAGE_COOKIES_BROWSER = "clippulse_cookies_browser";
  const STORAGE_PROXY = "clippulse_proxy_url";
  const STORAGE_PREFS = "clippulse_studio_prefs_v1";
  const SESSION_ACTIVE_JOB = "clippulse_active_job_id";
  const SESSION_ACTIVE_BATCH = "clippulse_active_batch_ids";
  const SESSION_ACTIVE_AUTOPILOT = "clippulse_active_autopilot_id";
  const DEFAULT_MODEL = "gemini-4-hydrogen";
  const LEGACY_PREFIXES = ["gemini-2.5", "gemini-2.0", "gemini-1.5", "gemini-1.0"];

  const state = {
    sourceMode: "youtube",
    localFile: null,
    analysis: null,
    packs: [],
    activePackIndex: 0,
    clips: [],
    activeEditorTab: "clips",
    subsFilter: "active_clips",
    aspectRatio: "9:16",
    cropMode: "smart",
    burnSubtitles: true,
    subtitleStyle: "karaoke",
    subtitlePosition: "bottom",
    subtitleScale: "md",
    subtitleFont: "Arial",
    subtitleAccentColor: "#FFE500",
    subtitleAnimation: true,
    subtitleSmartHighlight: true,
    subtitleAutoEmoji: false,
    safeZoneMode: "off",
    removeSilence: false,
    silenceThresholdDb: -32.0,
    minSilenceSec: 0.55,
    loudnorm: true,
    musicFile: "",
    musicVolumeDb: -22,
    musicDucking: true,
    watermarkFile: "",
    watermarkPosition: "top_right",
    watermarkOpacity: 0.75,
    adFile: "",
    encoderMode: "auto",
    detectedEncoder: "libx264",
    partialDownload: true,
    audioCrossfade: true,
    livePreviewTimer: null,
    livePreviewWordIdx: 0,
    satPreviewRaf: null,
    satPreviewState: null,
    uniq: {
      enabled: true,
      preset: "soft",
      mirror_flip: false,
      zoom_crop: true,
      ken_burns: false,
      color_grade: true,
      speed: 1.04,
      audio_pitch: true,
      progress_bar: true,
      top_hook_banner: false,
      hook_banner_duration: 3.0,
      sfx_transitions: true,
      seamless_loop: false,
      strip_metadata: true,
      satisfying_bg: "off",
      satisfying_split: "50_50",
      satisfying_audio: true,
      satisfying_audio_db: -18,
    },
    profiles: [],
    activeProfileId: "",
    queueId: null,
    queuePollTimer: null,
    queueData: null,
    autopilotMode: true,
    autopilotStyle: "auto",
    autopilotRunId: null,
    autopilotPollTimer: null,
    autopilotData: null,
    autopilotSelectedIds: new Set(),
    hasEnvGeminiKey: false,
    hasCookiesFile: false,
    whisperAvailable: false,
    historyItems: [],
    shownOutputJob: null,
    pollTimer: null,
    activeJobId: null,
    batchPollTimer: null,
    batchJobs: [],
    whisperPollTimer: null,
    ytApiReady: false,
    ytPlayer: null,
    ytPlayerVideoId: null,
    ytStopAt: null,
    ytWatchTimer: null,
    localStopAt: null,
  };

  const UNIQ_PRESETS = {
    off: {
      enabled: false,
      preset: "off",
      mirror_flip: false,
      zoom_crop: false,
      ken_burns: false,
      color_grade: false,
      speed: 1.0,
      audio_pitch: false,
      progress_bar: false,
      top_hook_banner: false,
      hook_banner_duration: 3.0,
      sfx_transitions: false,
      seamless_loop: false,
      strip_metadata: false,
    },
    soft: {
      enabled: true,
      preset: "soft",
      mirror_flip: false,
      zoom_crop: true,
      ken_burns: false,
      color_grade: true,
      speed: 1.04,
      audio_pitch: true,
      progress_bar: true,
      top_hook_banner: false,
      hook_banner_duration: 3.0,
      sfx_transitions: true,
      seamless_loop: false,
      strip_metadata: true,
    },
    strong: {
      enabled: true,
      preset: "strong",
      mirror_flip: true,
      zoom_crop: true,
      ken_burns: true,
      color_grade: true,
      speed: 1.08,
      audio_pitch: true,
      progress_bar: true,
      top_hook_banner: false,
      hook_banner_duration: 3.0,
      sfx_transitions: true,
      seamless_loop: false,
      strip_metadata: true,
    },
  };

  const SAT_MODE_INFO = {
    off: { short: "Выкл", hint: "" },
    random: { short: "Случайная", hint: "Для каждого рендера случайным образом выбирается одна из 9 неоновых физических анимаций." },
    rings: { short: "Кольца", hint: "9–14 вложенных вращающихся колец с прорезью: шарик пробивает кольца, меняет цвет и играет нарастающую гамму." },
    multiply: { short: "Размножение", hint: "Круг с вращающейся прорезью: каждый вылетевший шарик взрывается искрами и создаёт 2 новых в центре (до 200)." },
    gap: { short: "Просвет", hint: "Узкие прорези сужаются с каждым уровнем; промах чуть расширяет прорезь, пролёт даёт очки +N." },
    grow: { short: "Растущий шар", hint: "Шар растёт на +4.5% с каждым отскоком и повышает тон нот, пока не лопнет взрывом из 160 частиц." },
    traps: { short: "Ловушки", hint: "Две перекрывающиеся вращающиеся дуги-ловушки: зажатый внутри обеих шарик делится надвое." },
    spikes: { short: "Шипы", hint: "Зигзаг-шахта с воронкой и зелёным выходом: вылетевший шар даёт зелёные искры и 2 новых сверху." },
    race: { short: "Гонка x1–x4", hint: "Четыре крупных цветных шара x1, x2, x3, x4 бьются о три покачивающиеся дуги и соревнуются за лидерство." },
    plinko: { short: "Плинко", hint: "Треугольник из 9–12 рядов штырьков: шарики падают вниз и строят живую гауссову гистограмму." },
    battle: { short: "Битва цветов", hint: "Два шара без гравитации захватывают клетки арены, переворачивая цвет противника при каждом касании." },
  };
  const SAT_ALL_IDS = ["rings", "multiply", "gap", "grow", "traps", "spikes", "race", "plinko", "battle"];

  const $ = (id) => document.getElementById(id);

  const els = {
    gpuBadge: $("gpuBadge"),
    cacheBtn: $("cacheBtn"),
    cacheStatusText: $("cacheStatusText"),
    openSettingsBtn: $("openSettingsBtn"),
    aiStatusDot: $("aiStatusDot"),
    aiStatusText: $("aiStatusText"),
    sourceModeTabs: $("sourceModeTabs"),
    youtubeSourceRow: $("youtubeSourceRow"),
    localSourceRow: $("localSourceRow"),
    queueSourceRow: $("queueSourceRow"),
    batchUrlsInput: $("batchUrlsInput"),
    queueMinScoreSelect: $("queueMinScoreSelect"),
    queueUrlCount: $("queueUrlCount"),
    heroProfileSelect: $("heroProfileSelect"),
    queueDashboard: $("queueDashboard"),
    queueSummaryText: $("queueSummaryText"),
    cancelQueueBtn: $("cancelQueueBtn"),
    downloadQueueZipBtn: $("downloadQueueZipBtn"),
    closeQueueBtn: $("closeQueueBtn"),
    queueItemsList: $("queueItemsList"),
    autopilotStyleBar: $("autopilotStyleBar"),
    autopilotModeToggle: $("autopilotModeToggle"),
    modeHintText: $("modeHintText"),
    goStepNum: $("goStepNum"),
    toggleManualStudioBtn: $("toggleManualStudioBtn"),
    autopilotGallery: $("autopilotGallery"),
    autopilotSceneBadge: $("autopilotSceneBadge"),
    autopilotSubtitle: $("autopilotSubtitle"),
    downloadAutoZipBtn: $("downloadAutoZipBtn"),
    openAutoStudioBtn: $("openAutoStudioBtn"),
    autopilotProgressBox: $("autopilotProgressBox"),
    autopilotStepper: $("autopilotStepper"),
    autopilotStageText: $("autopilotStageText"),
    autopilotPercentText: $("autopilotPercentText"),
    cancelAutopilotBtn: $("cancelAutopilotBtn"),
    autopilotProgressFill: $("autopilotProgressFill"),
    autopilotError: $("autopilotError"),
    autopilotGrid: $("autopilotGrid"),
    localFileInput: $("localFileInput"),
    pickLocalFileBtn: $("pickLocalFileBtn"),
    localFileName: $("localFileName"),
    analyzeForm: $("analyzeForm"),
    youtubeUrl: $("youtubeUrl"),
    pasteUrlBtn: $("pasteUrlBtn"),
    clearUrlBtn: $("clearUrlBtn"),
    toastContainer: $("toastContainer"),
    targetDuration: $("targetDuration"),
    pacingModeSelect: $("pacingModeSelect"),
    shortsCount: $("shortsCount"),
    nichePreset: $("nichePreset"),
    customPromptRow: $("customPromptRow"),
    customPromptInput: $("customPromptInput"),
    analysisMode: $("analysisMode"),
    analyzeBtn: $("analyzeBtn"),
    analyzeSpinner: $("analyzeSpinner"),
    autoRenderToggle: $("autoRenderToggle"),
    analyzeError: $("analyzeError"),
    analyzeNotice: $("analyzeNotice"),

    workspace: $("workspace"),
    thumbWrap: $("thumbWrap"),
    videoThumb: $("videoThumb"),
    activatePlayerBtn: $("activatePlayerBtn"),
    ytPlayerContainer: $("ytPlayerContainer"),
    localPlayerContainer: $("localPlayerContainer"),
    localPreviewVideo: $("localPreviewVideo"),
    ytTimeReadout: $("ytTimeReadout"),
    ytPreviewLabel: $("ytPreviewLabel"),
    ytStopBtn: $("ytStopBtn"),
    openOnYtLink: $("openOnYtLink"),
    modeUsedBadge: $("modeUsedBadge"),
    durationBadge: $("durationBadge"),
    transcriptBadge: $("transcriptBadge"),
    heatmapBadge: $("heatmapBadge"),
    videoTitle: $("videoTitle"),
    videoChannel: $("videoChannel"),
    overallSummary: $("overallSummary"),
    noSubtitlesBanner: $("noSubtitlesBanner"),
    quickWhisperBtn: $("quickWhisperBtn"),
    timelineLegend: $("timelineLegend"),
    heatmapSvg: $("heatmapSvg"),
    timelineClipsLayer: $("timelineClipsLayer"),
    tickMid: $("tickMid"),
    tickEnd: $("tickEnd"),

    shortsPackBar: $("shortsPackBar"),
    packTabs: $("packTabs"),
    addPackBtn: $("addPackBtn"),
    batchRenderBtn: $("batchRenderBtn"),

    viralScoreCard: $("viralScoreCard"),
    viralRingProgress: $("viralRingProgress"),
    viralScoreNumber: $("viralScoreNumber"),
    viralGradeBadge: $("viralGradeBadge"),
    viralProbBadge: $("viralProbBadge"),
    viralSourceBadge: $("viralSourceBadge"),
    viralVerdictText: $("viralVerdictText"),
    rescoreShortBtn: $("rescoreShortBtn"),
    vScoreHook: $("vScoreHook"),
    vBarHook: $("vBarHook"),
    vScoreInterest: $("vScoreInterest"),
    vBarInterest: $("vBarInterest"),
    vScoreEngagement: $("vScoreEngagement"),
    vBarEngagement: $("vBarEngagement"),
    vScoreRetention: $("vScoreRetention"),
    vBarRetention: $("vBarRetention"),
    vScoreEmotion: $("vScoreEmotion"),
    vBarEmotion: $("vBarEmotion"),
    vScorePayoff: $("vScorePayoff"),
    vBarPayoff: $("vBarPayoff"),
    viralStrengthsList: $("viralStrengthsList"),
    viralImprovementsList: $("viralImprovementsList"),

    clipsCountBadge: $("clipsCountBadge"),
    subsCountBadge: $("subsCountBadge"),
    clipsTabPane: $("clipsTabPane"),
    subtitlesTabPane: $("subtitlesTabPane"),
    publishTabPane: $("publishTabPane"),
    publishDescInput: $("publishDescInput"),
    publishTagsInput: $("publishTagsInput"),
    publishPinnedInput: $("publishPinnedInput"),
    copyPublishBtn: $("copyPublishBtn"),
    exportSrtBtn: $("exportSrtBtn"),

    totalDurationMeter: $("totalDurationMeter"),
    totalDurationText: $("totalDurationText"),
    shortTitleInput: $("shortTitleInput"),
    overLimitBar: $("overLimitBar"),
    autoTrimBtn: $("autoTrimBtn"),
    clipsList: $("clipsList"),
    addClipBtn: $("addClipBtn"),

    whisperStatusHint: $("whisperStatusHint"),
    whisperModelSelect: $("whisperModelSelect"),
    whisperReanalyzeCheck: $("whisperReanalyzeCheck"),
    runWhisperBtn: $("runWhisperBtn"),
    whisperProgressBox: $("whisperProgressBox"),
    whisperStageText: $("whisperStageText"),
    whisperPercentText: $("whisperPercentText"),
    whisperProgressFill: $("whisperProgressFill"),
    whisperError: $("whisperError"),
    subsFilterGroup: $("subsFilterGroup"),
    addCueBtn: $("addCueBtn"),
    subsEmptyHint: $("subsEmptyHint"),
    subtitlesList: $("subtitlesList"),

    aspectRatioGroup: $("aspectRatioGroup"),
    cropModeGroup: $("cropModeGroup"),
    cropModeButtons: $("cropModeButtons"),
    channelProfileSelect: $("channelProfileSelect"),
    saveProfileBtn: $("saveProfileBtn"),
    deleteProfileBtn: $("deleteProfileBtn"),
    safeZoneGroup: $("safeZoneGroup"),
    liveSafeZones: $("liveSafeZones"),
    szTopLabel: $("szTopLabel"),
    szBotLabel: $("szBotLabel"),
    wordSyncBadge: $("wordSyncBadge"),
    livePreviewCanvas: $("livePreviewCanvas"),
    liveBgBlur: $("liveBgBlur"),
    liveSplitTop: $("liveSplitTop"),
    liveSplitBot: $("liveSplitBot"),
    liveMainImg: $("liveMainImg"),
    liveSatPanel: $("liveSatPanel"),
    liveSatCanvas: $("liveSatCanvas"),
    liveFaceGuide: $("liveFaceGuide"),
    liveProgressBar: $("liveProgressBar"),
    liveWatermarkImg: $("liveWatermarkImg"),
    liveHookBanner: $("liveHookBanner"),
    liveSubStage: $("liveSubStage"),
    liveSubText: $("liveSubText"),
    burnSubtitlesToggle: $("burnSubtitlesToggle"),
    subtitlesHint: $("subtitlesHint"),
    subtitleOptionsBox: $("subtitleOptionsBox"),
    subtitleStyleGroup: $("subtitleStyleGroup"),
    subtitleFontSelect: $("subtitleFontSelect"),
    subtitleAccentGroup: $("subtitleAccentGroup"),
    subtitlePosGroup: $("subtitlePosGroup"),
    subtitleScaleGroup: $("subtitleScaleGroup"),
    subtitleAnimCheck: $("subtitleAnimCheck"),
    subtitleSmartHighlightCheck: $("subtitleSmartHighlightCheck"),
    subtitleAutoEmojiCheck: $("subtitleAutoEmojiCheck"),
    removeSilenceToggle: $("removeSilenceToggle"),
    silenceOptionsBox: $("silenceOptionsBox"),
    silencePresetGroup: $("silencePresetGroup"),
    uniqSummaryBadge: $("uniqSummaryBadge"),
    uniqPresetGroup: $("uniqPresetGroup"),
    uniqDetailsBox: $("uniqDetailsBox"),
    uniqColor: $("uniqColor"),
    uniqZoom: $("uniqZoom"),
    uniqKenBurns: $("uniqKenBurns"),
    uniqFlip: $("uniqFlip"),
    uniqPitch: $("uniqPitch"),
    uniqProgress: $("uniqProgress"),
    uniqBanner: $("uniqBanner"),
    uniqSfx: $("uniqSfx"),
    uniqLoop: $("uniqLoop"),
    uniqMeta: $("uniqMeta"),
    hookBannerDurRow: $("hookBannerDurRow"),
    uniqHookDurGroup: $("uniqHookDurGroup"),
    uniqSpeedGroup: $("uniqSpeedGroup"),
    satisfyingGroup: $("satisfyingGroup"),
    satSummaryBadge: $("satSummaryBadge"),
    satisfyingModeGroup: $("satisfyingModeGroup"),
    satisfyingExtraBox: $("satisfyingExtraBox"),
    satModeHint: $("satModeHint"),
    satisfyingSplitGroup: $("satisfyingSplitGroup"),
    satisfyingAudioCheck: $("satisfyingAudioCheck"),
    satisfyingAudioVolRow: $("satisfyingAudioVolRow"),
    satisfyingAudioSlider: $("satisfyingAudioSlider"),
    satisfyingAudioReadout: $("satisfyingAudioReadout"),
    musicFileSelect: $("musicFileSelect"),
    musicUploadInput: $("musicUploadInput"),
    uploadMusicBtn: $("uploadMusicBtn"),
    deleteMusicBtn: $("deleteMusicBtn"),
    musicControlsRow: $("musicControlsRow"),
    musicVolReadout: $("musicVolReadout"),
    musicVolumeSlider: $("musicVolumeSlider"),
    musicDuckingCheck: $("musicDuckingCheck"),
    loudnormCheck: $("loudnormCheck"),
    watermarkFileSelect: $("watermarkFileSelect"),
    watermarkUploadInput: $("watermarkUploadInput"),
    uploadWatermarkBtn: $("uploadWatermarkBtn"),
    deleteWatermarkBtn: $("deleteWatermarkBtn"),
    watermarkControlsRow: $("watermarkControlsRow"),
    watermarkPosGroup: $("watermarkPosGroup"),
    wmOpacityReadout: $("wmOpacityReadout"),
    wmOpacitySlider: $("wmOpacitySlider"),
    adPicker: $("adPicker"),
    adFileSelect: $("adFileSelect"),
    adUploadInput: $("adUploadInput"),
    uploadAdBtn: $("uploadAdBtn"),
    deleteAdBtn: $("deleteAdBtn"),
    partialDownloadCheck: $("partialDownloadCheck"),
    audioCrossfadeCheck: $("audioCrossfadeCheck"),
    gpuAutoCheck: $("gpuAutoCheck"),
    gpuCheckLabel: $("gpuCheckLabel"),
    renderBtn: $("renderBtn"),
    renderBatchPanelBtn: $("renderBatchPanelBtn"),
    renderProgressBox: $("renderProgressBox"),
    renderStageText: $("renderStageText"),
    renderPercentText: $("renderPercentText"),
    renderProgressFill: $("renderProgressFill"),
    batchQueueBox: $("batchQueueBox"),
    batchQueueSummary: $("batchQueueSummary"),
    batchJobsList: $("batchJobsList"),
    downloadBatchZipBtn: $("downloadBatchZipBtn"),
    renderError: $("renderError"),
    cancelRenderBtn: $("cancelRenderBtn"),
    outputPreviewBox: $("outputPreviewBox"),
    outputViralBadge: $("outputViralBadge"),
    outputMeta: $("outputMeta"),
    playerFrame: $("playerFrame"),
    outputVideo: $("outputVideo"),
    downloadLink: $("downloadLink"),
    outputExtrasRow: $("outputExtrasRow"),
    outputCoverThumb: $("outputCoverThumb"),
    downloadCoverLink: $("downloadCoverLink"),
    captureCoverFrameBtn: $("captureCoverFrameBtn"),
    downloadSrtLink: $("downloadSrtLink"),

    historyCount: $("historyCount"),
    historySortSelect: $("historySortSelect"),
    openOutputsFolderBtn: $("openOutputsFolderBtn"),
    pruneOldOutputsBtn: $("pruneOldOutputsBtn"),
    exportHistoryZipBtn: $("exportHistoryZipBtn"),
    historyEmpty: $("historyEmpty"),
    historyGrid: $("historyGrid"),

    settingsModal: $("settingsModal"),
    closeSettingsBtn: $("closeSettingsBtn"),
    presetOllamaBtn: $("presetOllamaBtn"),
    presetLmStudioBtn: $("presetLmStudioBtn"),
    presetLocalLlmOffBtn: $("presetLocalLlmOffBtn"),
    localLlmUrlInput: $("localLlmUrlInput"),
    probeLocalLlmBtn: $("probeLocalLlmBtn"),
    localLlmModelSelect: $("localLlmModelSelect"),
    localLlmModelCustom: $("localLlmModelCustom"),
    localLlmStatus: $("localLlmStatus"),
    geminiKeyInput: $("geminiKeyInput"),
    toggleKeyVisibility: $("toggleKeyVisibility"),
    geminiModelSelect: $("geminiModelSelect"),
    cookiesBrowserSelect: $("cookiesBrowserSelect"),
    cookiesFileInput: $("cookiesFileInput"),
    uploadCookiesBtn: $("uploadCookiesBtn"),
    deleteCookiesBtn: $("deleteCookiesBtn"),
    cookiesFileStatus: $("cookiesFileStatus"),
    proxyUrlInput: $("proxyUrlInput"),
    modalCacheInfo: $("modalCacheInfo"),
    modalClearCacheBtn: $("modalClearCacheBtn"),
    modalUploadsInfo: $("modalUploadsInfo"),
    modalClearUploadsBtn: $("modalClearUploadsBtn"),
    modalOutputsInfo: $("modalOutputsInfo"),
    modalOpenFolderBtn: $("modalOpenFolderBtn"),
    modalPruneOutputsBtn: $("modalPruneOutputsBtn"),
    clearKeyBtn: $("clearKeyBtn"),
    saveSettingsBtn: $("saveSettingsBtn"),
  };

  function formatTime(sec) {
    const s = Math.max(0, Math.round(Number(sec) || 0));
    const hrs = Math.floor(s / 3600);
    const mins = Math.floor((s % 3600) / 60);
    const rem = s % 60;
    if (hrs > 0) {
      return `${hrs}:${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
    }
    return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }

  function formatTimePrecise(sec) {
    const val = Math.max(0, Number(sec) || 0);
    const mins = Math.floor(val / 60);
    const rem = val - mins * 60;
    const whole = Math.floor(rem);
    const tenths = Math.round((rem - whole) * 10);
    if (tenths === 10) return formatTime(Math.ceil(val));
    if (tenths > 0) return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${tenths}`;
    return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}`;
  }

  function parseTimeInput(str, fallback = 0) {
    const cleaned = String(str || "").trim().replace(",", ".");
    if (!cleaned) return fallback;
    if (/^\d+(\.\d+)?$/.test(cleaned)) return parseFloat(cleaned);
    const parts = cleaned.split(":").map((p) => parseFloat(p));
    if (parts.some((n) => Number.isNaN(n))) return fallback;
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    return fallback;
  }

  function getSavedKey() {
    return (localStorage.getItem(STORAGE_KEY) || "").trim();
  }

  function getSavedModel() {
    const saved = (localStorage.getItem(STORAGE_MODEL) || "").trim();
    if (!saved || LEGACY_PREFIXES.some((p) => saved.toLowerCase().startsWith(p))) {
      localStorage.setItem(STORAGE_MODEL, DEFAULT_MODEL);
      return DEFAULT_MODEL;
    }
    return saved;
  }

  function showToast(msg, tone = "ok") {
    if (!els.toastContainer || !msg) return;
    const node = document.createElement("div");
    node.className = `toast-item toast-${tone}`;
    node.textContent = msg;
    els.toastContainer.appendChild(node);
    requestAnimationFrame(() => node.classList.add("visible"));
    setTimeout(() => {
      node.classList.remove("visible");
      setTimeout(() => node.remove(), 260);
    }, 2600);
  }

  function pluralRu(n, one, few, many) {
    const abs = Math.abs(Number(n) || 0) % 100;
    const last = abs % 10;
    if (abs > 10 && abs < 20) return `${n} ${many}`;
    if (last === 1) return `${n} ${one}`;
    if (last >= 2 && last <= 4) return `${n} ${few}`;
    return `${n} ${many}`;
  }

  function formatScoreBadgeText(score) {
    const sc = Math.round(score || 0);
    if (sc >= 80) return `🔥 ${sc}/100 • Топ`;
    if (sc >= 65) return `⚡ ${sc}/100 • Хорошо`;
    return `👍 ${sc}/100 • Базовый`;
  }

  function updateAutopilotStepper(run) {
    if (!els.autopilotStepper || !run) return;
    let activeStep = 1;
    if (run.status === "done") activeStep = 5;
    else if (run.status === "rendering" || (run.progress || 0) >= 42) activeStep = 3;
    else if ((run.progress || 0) >= 24) activeStep = 2;

    els.autopilotStepper.querySelectorAll(".auto-step").forEach((el) => {
      const s = Number(el.dataset.step || 1);
      const isDone = s < activeStep || run.status === "done";
      const isAct = s === activeStep && run.status !== "done" && run.status !== "error";
      el.classList.toggle("done", isDone);
      el.classList.toggle("active", isAct);
      const dot = el.querySelector(".auto-step-dot");
      if (dot) dot.textContent = isDone ? "✓" : String(s);
    });
  }

  function getSavedLocalLlmUrl() {
    return (localStorage.getItem(STORAGE_LOCAL_LLM_URL) || "").trim();
  }

  function getSavedLocalLlmModel() {
    return (localStorage.getItem(STORAGE_LOCAL_LLM_MODEL) || "").trim();
  }

  function getPacingMode() {
    return els.pacingModeSelect?.value === "montage" ? "montage" : "story";
  }

  function refreshAiStatusPill() {
    const hasKey = Boolean(getSavedKey()) || state.hasEnvGeminiKey;
    const localUrl = getSavedLocalLlmUrl();
    els.aiStatusDot.classList.toggle("ai-ready", hasKey || Boolean(localUrl));
    if (hasKey) {
      els.aiStatusText.textContent = "Настройки • Gemini ИИ";
    } else if (localUrl) {
      const label = localUrl.includes("11434") ? "Ollama" : localUrl.includes("1234") ? "LM Studio" : "Лок. ИИ";
      els.aiStatusText.textContent = `Настройки • ${label}`;
    } else {
      els.aiStatusText.textContent = "Настройки • Бесплатно";
    }
  }

  function showError(el, msg) {
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function getEffectiveSpeed() {
    if (state.uniq.enabled && state.uniq.preset !== "off") {
      return Math.max(0.9, Math.min(1.25, Number(state.uniq.speed) || 1.0));
    }
    return 1.0;
  }

  function getTotalEnabledDuration() {
    return state.clips
      .filter((c) => c.enabled)
      .reduce((acc, c) => acc + Math.max(0, c.end - c.start), 0);
  }

  function getSavedCookiesBrowser() {
    return (localStorage.getItem(STORAGE_COOKIES_BROWSER) || "").trim();
  }

  function getSavedProxy() {
    return (localStorage.getItem(STORAGE_PROXY) || "").trim();
  }

  const PREFS_VERSION = 2;

  function saveStudioPrefs() {
    try {
      const prefs = {
        prefsVersion: PREFS_VERSION,
        aspectRatio: state.aspectRatio,
        cropMode: state.cropMode,
        burnSubtitles: state.burnSubtitles,
        subtitleStyle: state.subtitleStyle,
        subtitlePosition: state.subtitlePosition,
        subtitleScale: state.subtitleScale,
        subtitleFont: state.subtitleFont,
        subtitleAccentColor: state.subtitleAccentColor,
        subtitleAnimation: state.subtitleAnimation,
        subtitleSmartHighlight: state.subtitleSmartHighlight,
        subtitleAutoEmoji: state.subtitleAutoEmoji,
        safeZoneMode: state.safeZoneMode,
        removeSilence: state.removeSilence,
        silenceThresholdDb: state.silenceThresholdDb,
        minSilenceSec: state.minSilenceSec,
        loudnorm: state.loudnorm,
        musicFile: state.musicFile,
        musicVolumeDb: state.musicVolumeDb,
        musicDucking: state.musicDucking,
        watermarkFile: state.watermarkFile,
        watermarkPosition: state.watermarkPosition,
        watermarkOpacity: state.watermarkOpacity,
        adFile: state.adFile,
        encoderMode: state.encoderMode,
        partialDownload: state.partialDownload,
        audioCrossfade: state.audioCrossfade,
        uniq: state.uniq,
        targetDuration: els.targetDuration.value,
        shortsCount: els.shortsCount.value,
        nichePreset: els.nichePreset.value,
        analysisMode: els.analysisMode.value,
        autoRender: els.autoRenderToggle.checked,
        autopilotMode: state.autopilotMode,
        autopilotStyle: state.autopilotStyle,
      };
      localStorage.setItem(STORAGE_PREFS, JSON.stringify(prefs));
    } catch (_) {}
  }

  function restoreStudioPrefs() {
    try {
      const raw = localStorage.getItem(STORAGE_PREFS);
      if (!raw) return;
      const p = JSON.parse(raw);
      if (!p || typeof p !== "object") return;

      if (p.aspectRatio) state.aspectRatio = p.aspectRatio;
      if (p.cropMode) state.cropMode = p.cropMode;
      if (typeof p.burnSubtitles === "boolean") state.burnSubtitles = p.burnSubtitles;
      if (p.subtitleStyle) state.subtitleStyle = p.subtitleStyle;
      if (p.subtitlePosition) state.subtitlePosition = p.subtitlePosition;
      if (p.subtitleScale) state.subtitleScale = p.subtitleScale;
      if (p.subtitleFont) state.subtitleFont = p.subtitleFont;
      if (p.subtitleAccentColor) state.subtitleAccentColor = p.subtitleAccentColor;
      if (typeof p.subtitleAnimation === "boolean") state.subtitleAnimation = p.subtitleAnimation;
      if (typeof p.subtitleSmartHighlight === "boolean") state.subtitleSmartHighlight = p.subtitleSmartHighlight;
      if (typeof p.subtitleAutoEmoji === "boolean") state.subtitleAutoEmoji = p.subtitleAutoEmoji;
      if (p.safeZoneMode) state.safeZoneMode = p.safeZoneMode;
      if (typeof p.removeSilence === "boolean") state.removeSilence = p.removeSilence;
      if (typeof p.silenceThresholdDb === "number") state.silenceThresholdDb = p.silenceThresholdDb;
      if (typeof p.minSilenceSec === "number") state.minSilenceSec = p.minSilenceSec;
      // v2: loudness normalisation became the default; an older saved "off" was the old default, not a choice
      if (typeof p.loudnorm === "boolean" && (p.prefsVersion || 1) >= 2) state.loudnorm = p.loudnorm;
      if (typeof p.musicFile === "string") state.musicFile = p.musicFile;
      if (typeof p.musicVolumeDb === "number") state.musicVolumeDb = p.musicVolumeDb;
      if (typeof p.musicDucking === "boolean") state.musicDucking = p.musicDucking;
      if (typeof p.watermarkFile === "string") state.watermarkFile = p.watermarkFile;
      if (p.watermarkPosition) state.watermarkPosition = p.watermarkPosition;
      if (typeof p.watermarkOpacity === "number") state.watermarkOpacity = p.watermarkOpacity;
      if (typeof p.adFile === "string") state.adFile = p.adFile;
      if (p.encoderMode) state.encoderMode = p.encoderMode;
      if (typeof p.partialDownload === "boolean") state.partialDownload = p.partialDownload;
      if (typeof p.audioCrossfade === "boolean") state.audioCrossfade = p.audioCrossfade;
      if (p.uniq && typeof p.uniq === "object") state.uniq = { ...state.uniq, ...p.uniq };

      // Sync DOM controls
      if (p.targetDuration) els.targetDuration.value = p.targetDuration;
      if (p.shortsCount) els.shortsCount.value = p.shortsCount;
      if (p.nichePreset) {
        els.nichePreset.value = p.nichePreset;
        els.customPromptRow.classList.toggle("hidden", p.nichePreset !== "custom");
      }
      if (p.analysisMode) els.analysisMode.value = p.analysisMode;
      if (typeof p.autoRender === "boolean") {
        els.autoRenderToggle.checked = p.autoRender;
      }
      if (typeof p.autopilotMode === "boolean") {
        state.autopilotMode = p.autopilotMode;
      }
      if (p.autopilotStyle) {
        state.autopilotStyle = p.autopilotStyle;
      }
      syncAutopilotModeUI();

      els.aspectRatioGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.value === state.aspectRatio));
      els.cropModeGroup.classList.toggle("hidden", state.aspectRatio !== "9:16");
      els.satisfyingGroup.classList.toggle("hidden", state.aspectRatio !== "9:16");
      els.cropModeButtons.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.value === state.cropMode));
      els.burnSubtitlesToggle.checked = state.burnSubtitles;
      els.subtitleOptionsBox.classList.toggle("hidden", !state.burnSubtitles);
      els.subtitleStyleGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b.dataset.value === state.subtitleStyle));
      els.subtitleFontSelect.value = state.subtitleFont;
      els.subtitleAccentGroup.querySelectorAll(".swatch-btn").forEach((b) => b.classList.toggle("active", b.dataset.color === state.subtitleAccentColor));
      els.subtitlePosGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b.dataset.value === state.subtitlePosition));
      els.subtitleScaleGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b.dataset.value === state.subtitleScale));
      els.subtitleAnimCheck.checked = state.subtitleAnimation;
      els.subtitleSmartHighlightCheck.checked = state.subtitleSmartHighlight;
      els.subtitleAutoEmojiCheck.checked = state.subtitleAutoEmoji;
      els.safeZoneGroup.querySelectorAll(".sz-chip").forEach((b) => b.classList.toggle("active", b.dataset.sz === state.safeZoneMode));

      els.removeSilenceToggle.checked = state.removeSilence;
      els.silenceOptionsBox.classList.toggle("hidden", !state.removeSilence);
      els.silencePresetGroup.querySelectorAll(".chip-btn").forEach((b) => {
        b.classList.toggle("active", Math.abs(parseFloat(b.dataset.sec) - state.minSilenceSec) < 0.05);
      });

      els.loudnormCheck.checked = state.loudnorm;
      els.musicVolumeSlider.value = String(state.musicVolumeDb);
      els.musicVolReadout.textContent = `${state.musicVolumeDb} дБ`;
      els.musicDuckingCheck.checked = state.musicDucking;
      els.watermarkPosGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b.dataset.pos === state.watermarkPosition));
      const wmPct = Math.round(state.watermarkOpacity * 100);
      els.wmOpacitySlider.value = String(wmPct);
      els.wmOpacityReadout.textContent = `${wmPct}%`;
      els.partialDownloadCheck.checked = state.partialDownload;
      els.audioCrossfadeCheck.checked = state.audioCrossfade;
      els.gpuAutoCheck.checked = state.encoderMode === "auto";
      syncUniqUI();
    } catch (_) {}
  }

  function saveCurrentPackState() {
    if (!state.packs.length || !state.packs[state.activePackIndex]) return;
    const pack = state.packs[state.activePackIndex];
    pack.short_title = els.shortTitleInput.value.trim() || pack.short_title;
    pack.clips = state.clips;
    pack.description = els.publishDescInput.value;
    pack.hashtags = els.publishTagsInput.value
      .split(/\s+/)
      .map((t) => t.trim())
      .filter(Boolean)
      .map((t) => (t.startsWith("#") ? t : `#${t}`));
    pack.pinned_comment = els.publishPinnedInput.value;
  }

  // ===== YouTube IFrame Player Preview =====
  function ensureYouTubeIframeAPI(onReady) {
    if (window.YT && window.YT.Player) {
      state.ytApiReady = true;
      onReady();
      return;
    }
    const prev = window.onYouTubeIframeAPIReady;
    window.onYouTubeIframeAPIReady = () => {
      state.ytApiReady = true;
      if (typeof prev === "function") prev();
      onReady();
    };
    if (!document.getElementById("yt-iframe-api-script")) {
      const tag = document.createElement("script");
      tag.id = "yt-iframe-api-script";
      tag.src = "https://www.youtube.com/iframe_api";
      document.head.appendChild(tag);
    }
  }

  function stopPreviewWatch() {
    state.ytStopAt = null;
    state.localStopAt = null;
    els.ytStopBtn.classList.add("hidden");
  }

  function startPlayerWatcher() {
    if (state.ytWatchTimer) clearInterval(state.ytWatchTimer);
    state.ytWatchTimer = setInterval(() => {
      if (!state.ytPlayer || typeof state.ytPlayer.getCurrentTime !== "function") return;
      try {
        const cur = state.ytPlayer.getCurrentTime();
        if (typeof cur === "number" && !Number.isNaN(cur)) {
          els.ytTimeReadout.textContent = formatTimePrecise(cur);
          if (state.ytStopAt !== null && cur >= state.ytStopAt) {
            state.ytPlayer.pauseVideo();
            els.ytPreviewLabel.textContent = `Пауза на конце фрагмента (${formatTimePrecise(state.ytStopAt)})`;
            stopPreviewWatch();
          }
        }
      } catch (_) {}
    }, 180);
  }

  function getYouTubeCurrentTime() {
    if (state.analysis?.video?.source_type === "local") {
      const v = els.localPreviewVideo;
      if (v && v.readyState >= 1) return Math.round(v.currentTime * 10) / 10;
      return null;
    }
    if (!state.ytPlayer || typeof state.ytPlayer.getCurrentTime !== "function") return null;
    try {
      const t = state.ytPlayer.getCurrentTime();
      return typeof t === "number" && !Number.isNaN(t) ? Math.round(t * 10) / 10 : null;
    } catch (_) {
      return null;
    }
  }

  els.localPreviewVideo.addEventListener("timeupdate", () => {
    const v = els.localPreviewVideo;
    els.ytTimeReadout.textContent = formatTimePrecise(v.currentTime || 0);
    if (state.localStopAt !== null && v.currentTime >= state.localStopAt) {
      v.pause();
      els.ytPreviewLabel.textContent = `Пауза на конце фрагмента (${formatTimePrecise(state.localStopAt)})`;
      stopPreviewWatch();
    }
  });

  function previewRangeInPlayer(startSec, endSec = null, label = "") {
    if (!state.analysis || !state.analysis.video.video_id) return;
    const vid = state.analysis.video;

    if (vid.source_type === "local" && vid.local_media_url) {
      els.thumbWrap.classList.add("hidden");
      els.ytPlayerContainer.classList.add("hidden");
      els.localPlayerContainer.classList.remove("hidden");
      const v = els.localPreviewVideo;
      if (!v.src || !v.src.includes(vid.local_media_url)) {
        v.src = vid.local_media_url;
      }
      state.localStopAt = endSec !== null ? endSec : null;
      els.ytStopBtn.classList.toggle("hidden", endSec === null);
      els.ytPreviewLabel.textContent =
        label ||
        (endSec !== null
          ? `Превью: ${formatTimePrecise(startSec)} – ${formatTimePrecise(endSec)}`
          : `Переход к ${formatTimePrecise(startSec)}`);

      const seekAndPlay = () => {
        v.currentTime = Math.max(0, startSec);
        v.play().catch(() => {});
      };
      if (v.readyState >= 1) seekAndPlay();
      else v.addEventListener("loadedmetadata", seekAndPlay, { once: true });
      return;
    }

    const videoId = vid.video_id;
    els.localPlayerContainer.classList.add("hidden");
    els.thumbWrap.classList.add("hidden");
    els.ytPlayerContainer.classList.remove("hidden");
    els.openOnYtLink.href = `https://youtu.be/${videoId}?t=${Math.floor(Math.max(0, startSec))}`;

    const playNow = () => {
      state.ytStopAt = endSec !== null ? endSec : null;
      els.ytStopBtn.classList.toggle("hidden", endSec === null);
      els.ytPreviewLabel.textContent =
        label ||
        (endSec !== null
          ? `Превью: ${formatTimePrecise(startSec)} – ${formatTimePrecise(endSec)}`
          : `Переход к ${formatTimePrecise(startSec)}`);

      if (state.ytPlayer && state.ytPlayerVideoId === videoId && typeof state.ytPlayer.seekTo === "function") {
        state.ytPlayer.seekTo(startSec, true);
        state.ytPlayer.playVideo();
        startPlayerWatcher();
        return;
      }

      if (state.ytPlayer && typeof state.ytPlayer.destroy === "function") {
        try {
          state.ytPlayer.destroy();
        } catch (_) {}
        state.ytPlayer = null;
      }

      els.ytPlayerContainer.innerHTML = '<div id="ytPlayerMount"></div>';
      state.ytPlayerVideoId = videoId;
      state.ytPlayer = new window.YT.Player("ytPlayerMount", {
        videoId,
        playerVars: {
          autoplay: 1,
          rel: 0,
          modestbranding: 1,
          start: Math.floor(Math.max(0, startSec)),
        },
        events: {
          onReady: (ev) => {
            ev.target.seekTo(startSec, true);
            ev.target.playVideo();
            startPlayerWatcher();
          },
          onError: () => {
            els.ytPreviewLabel.textContent = "Встраивание отключено автором — откройте по ссылке YouTube ↗";
          },
        },
      });
    };

    ensureYouTubeIframeAPI(playNow);
  }

  els.activatePlayerBtn.addEventListener("click", () => {
    const first = state.clips.find((c) => c.enabled);
    previewRangeInPlayer(first ? first.start : 0, first ? first.end : null, first ? `Превью: ${first.title}` : "Плеер открыт");
  });

  els.ytStopBtn.addEventListener("click", () => {
    stopPreviewWatch();
    if (state.analysis?.video?.source_type === "local") {
      els.localPreviewVideo.pause();
    } else if (state.ytPlayer && typeof state.ytPlayer.pauseVideo === "function") {
      state.ytPlayer.pauseVideo();
    }
    els.ytPreviewLabel.textContent = "Пауза";
  });

  // ===== Storage & Cache Management =====
  async function refreshCacheStats() {
    try {
      const [cResp, sResp] = await Promise.all([fetch("/api/cache"), fetch("/api/storage")]);
      if (cResp.ok) {
        const c = await cResp.json();
        els.cacheStatusText.textContent = `🗑 Кэш: ${Math.round(c.total_mb)} МБ`;
        els.modalCacheInfo.textContent = `${pluralRu(c.file_count, "файл", "файла", "файлов")} • ${c.total_mb} МБ (автоочистка > ${c.max_gb} ГБ / ${c.max_days} дн.)`;
      }
      if (sResp.ok) {
        const st = await sResp.json();
        if (els.modalUploadsInfo && st.uploads) {
          els.modalUploadsInfo.textContent = `${pluralRu(st.uploads.file_count, "файл", "файла", "файлов")} • ${st.uploads.total_mb} МБ (автоочистка > 24 ч)`;
        }
        if (els.modalOutputsInfo && st.outputs) {
          els.modalOutputsInfo.textContent = `${pluralRu(st.outputs.file_count, "файл", "файла", "файлов")} • ${st.outputs.total_mb} МБ`;
        }
      }
    } catch (_) {}
  }

  async function handleClearCache() {
    els.cacheStatusText.textContent = "Очистка...";
    try {
      const resp = await fetch("/api/cache", { method: "DELETE" });
      if (resp.ok) {
        const data = await resp.json();
        await refreshCacheStats();
        showToast(`✓ Кэш очищен: освобождено ${data.freed_mb} МБ`);
      }
    } catch (_) {
      await refreshCacheStats();
    }
  }

  async function handleClearUploads() {
    try {
      const resp = await fetch("/api/uploads", { method: "DELETE" });
      if (resp.ok) {
        const data = await resp.json();
        await refreshCacheStats();
        showToast(`✓ Загрузки очищены: освобождено ${data.freed_mb} МБ`);
      }
    } catch (_) {}
  }

  async function handlePruneOldOutputs() {
    try {
      const resp = await fetch("/api/outputs/old?keep_latest=5", { method: "DELETE" });
      if (resp.ok) {
        const data = await resp.json();
        await refreshCacheStats();
        await loadHistory();
        showToast(data.pruned_jobs > 0 ? `✓ Удалено старых роликов: ${data.pruned_jobs} (${data.freed_mb} МБ)` : "Старых роликов нет (≤ 5 шт.)", "info");
      }
    } catch (_) {}
  }

  async function handleOpenOutputsFolder() {
    try {
      const resp = await fetch("/api/outputs/open-folder", { method: "POST" });
      if (resp.ok) {
        showToast("📂 Папка с готовыми видео открыта в Проводнике");
      } else {
        showToast("Не удалось открыть папку", "info");
      }
    } catch (_) {}
  }

  els.cacheBtn.addEventListener("click", () => {
    if (confirm("Очистить локальный кэш скачанных видео и сегментов?")) {
      handleClearCache();
    }
  });
  els.modalClearCacheBtn.addEventListener("click", handleClearCache);
  els.modalClearUploadsBtn?.addEventListener("click", handleClearUploads);
  els.modalPruneOutputsBtn?.addEventListener("click", handlePruneOldOutputs);
  els.pruneOldOutputsBtn?.addEventListener("click", handlePruneOldOutputs);
  els.openOutputsFolderBtn?.addEventListener("click", handleOpenOutputsFolder);
  els.modalOpenFolderBtn?.addEventListener("click", handleOpenOutputsFolder);

  // ===== Packs Bar & Viral Score Dashboard =====
  function scoreColor(val) {
    if (val >= 85) return "#22c55e";
    if (val >= 72) return "#38bdf8";
    if (val >= 58) return "#a78bfa";
    if (val >= 45) return "#f59e0b";
    return "#ef4444";
  }

  function renderViralMetrics(vm) {
    if (!vm) {
      els.viralScoreCard.classList.add("hidden");
      return;
    }
    els.viralScoreCard.classList.remove("hidden");

    const score = Math.max(0, Math.min(100, Math.round(vm.overall_score || 0)));
    const circ = 314.16;
    const offset = circ * (1 - score / 100);
    els.viralRingProgress.style.strokeDashoffset = offset.toFixed(2);
    els.viralRingProgress.style.stroke = scoreColor(score);
    els.viralScoreNumber.textContent = String(score);
    els.viralScoreNumber.style.color = scoreColor(score);

    const grade = vm.grade || (score >= 90 ? "S" : score >= 78 ? "A" : score >= 64 ? "B" : score >= 50 ? "C" : "D");
    els.viralGradeBadge.textContent = `Ранг ${grade}`;
    els.viralGradeBadge.className = `grade-pill grade-${grade}`;
    els.viralProbBadge.textContent = `Вероятность залёта: ${vm.viral_probability || score}%`;
    els.viralSourceBadge.textContent = vm.scored_by === "ai" ? "ИИ-оценка (Gemini 4)" : "Анализ по 6 факторам";
    els.viralVerdictText.textContent = vm.verdict || "Потенциал нарезки";

    const bars = [
      [els.vScoreHook, els.vBarHook, vm.hook_score],
      [els.vScoreInterest, els.vBarInterest, vm.interest_score],
      [els.vScoreEngagement, els.vBarEngagement, vm.engagement_score],
      [els.vScoreRetention, els.vBarRetention, vm.retention_score],
      [els.vScoreEmotion, els.vBarEmotion, vm.emotion_score],
      [els.vScorePayoff, els.vBarPayoff, vm.payoff_score],
    ];
    bars.forEach(([numEl, barEl, rawVal]) => {
      const v = Math.max(0, Math.min(100, Math.round(rawVal || 0)));
      numEl.textContent = `${v}/100`;
      barEl.style.width = `${v}%`;
      barEl.style.background = scoreColor(v);
    });

    els.viralStrengthsList.innerHTML = "";
    (vm.strengths || []).forEach((s) => {
      const li = document.createElement("li");
      li.textContent = s;
      els.viralStrengthsList.appendChild(li);
    });

    els.viralImprovementsList.innerHTML = "";
    (vm.improvements || []).forEach((s) => {
      const li = document.createElement("li");
      li.textContent = s;
      els.viralImprovementsList.appendChild(li);
    });
  }

  async function rescoreActiveShort() {
    if (!state.analysis) return;
    saveCurrentPackState();
    const origText = els.rescoreShortBtn.textContent;
    els.rescoreShortBtn.disabled = true;
    els.rescoreShortBtn.textContent = "Оцениваем...";

    try {
      const resp = await fetch("/api/score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video: state.analysis.video,
          short_title: els.shortTitleInput.value.trim() || state.analysis.short_title,
          clips: state.clips,
          transcript: state.analysis.transcript || [],
          heatmap: state.analysis.heatmap || [],
          burn_subtitles: state.burnSubtitles,
          remove_silence: state.removeSilence,
          crop_mode: state.cropMode,
          aspect_ratio: state.aspectRatio,
          mode: els.analysisMode.value,
          gemini_api_key: getSavedKey() || null,
          gemini_model: getSavedModel(),
          local_llm_url: getSavedLocalLlmUrl() || null,
          local_llm_model: getSavedLocalLlmModel() || null,
        }),
      });
      if (!resp.ok) throw new Error("Не удалось пересчитать оценку.");
      const vm = await resp.json();
      const pack = state.packs[state.activePackIndex];
      if (pack) {
        pack.viral_metrics = vm;
        pack.score = vm.overall_score;
      }
      renderViralMetrics(vm);
      renderPacksBar();
    } catch (err) {
      showError(els.analyzeError, err.message);
    } finally {
      els.rescoreShortBtn.disabled = false;
      els.rescoreShortBtn.textContent = origText;
    }
  }

  els.rescoreShortBtn.addEventListener("click", rescoreActiveShort);

  function renderPacksBar() {
    els.packTabs.innerHTML = "";
    state.packs.forEach((pack, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pack-tab${idx === state.activePackIndex ? " active" : ""}`;
      const dur = (pack.clips || []).filter((c) => c.enabled !== false).reduce((s, c) => s + Math.max(0, c.end - c.start), 0);
      const sc = pack.viral_metrics?.overall_score ?? pack.score ?? 75;
      const tier = sc >= 80 ? "tier-high" : sc >= 65 ? "tier-mid" : "tier-low";
      btn.innerHTML = `<span>Шорт #${idx + 1}</span><span class="pack-score ${tier}">${sc}/100 • ${dur.toFixed(0)}с</span>`;
      btn.title = `${pack.short_title || `Шорт #${idx + 1}`} — оценка ${sc}/100`;
      btn.addEventListener("click", () => {
        saveCurrentPackState();
        state.activePackIndex = idx;
        loadActivePack();
      });
      els.packTabs.appendChild(btn);
    });

    const multi = state.packs.length > 1;
    els.batchRenderBtn.classList.toggle("hidden", !multi);
    els.renderBatchPanelBtn.classList.toggle("hidden", !multi);
    if (multi) {
      els.batchRenderBtn.textContent = `⚡ Собрать все (${state.packs.length})`;
      els.renderBatchPanelBtn.textContent = `⚡ Собрать все ${state.packs.length} шортсов пакетом`;
    }
  }

  function loadActivePack() {
    const pack = state.packs[state.activePackIndex];
    if (!pack) return;
    state.clips = (pack.clips || []).map((c) => ({ ...c, enabled: c.enabled !== false }));
    pack.clips = state.clips;
    els.shortTitleInput.value = pack.short_title || state.analysis?.short_title || "";
    els.publishDescInput.value = pack.description || "";
    els.publishTagsInput.value = (pack.hashtags || []).join(" ");
    els.publishPinnedInput.value = pack.pinned_comment || "";
    renderPacksBar();
    renderClipsList();
    renderTimeline();
    renderSubtitlesEditor();
    updateLivePreview();
    if (pack.viral_metrics) {
      renderViralMetrics(pack.viral_metrics);
    } else {
      rescoreActiveShort();
    }
  }

  els.addPackBtn.addEventListener("click", () => {
    if (!state.analysis || state.packs.length >= 5) return;
    saveCurrentPackState();
    const dur = state.analysis.video.duration;
    const idx = state.packs.length;
    const start = Math.min(Math.max(0, (idx * 25) % Math.max(10, dur - 15)), Math.max(0, dur - 12));
    const end = Math.min(dur, start + 20);
    state.packs.push({
      pack_id: `pack_${Math.random().toString(36).slice(2, 8)}`,
      short_title: `${state.analysis.video.title.slice(0, 44)} — Шорт #${idx + 1}`,
      summary: "Пользовательский вариант шортса",
      score: 85,
      clips: [
        {
          id: Math.random().toString(36).slice(2, 10),
          start: Math.round(start * 10) / 10,
          end: Math.round(end * 10) / 10,
          title: `Фрагмент #1`,
          reason: "Добавлено вручную",
          score: 85,
          excerpt: "",
          enabled: true,
        },
      ],
    });
    state.activePackIndex = state.packs.length - 1;
    loadActivePack();
  });

  // ===== Timeline =====
  function renderTimeline() {
    const analysis = state.analysis;
    if (!analysis) return;
    const dur = Math.max(1, analysis.video.duration);

    els.tickMid.textContent = formatTime(dur / 2);
    els.tickEnd.textContent = formatTime(dur);

    const hm = analysis.heatmap || [];
    if (hm.length > 1) {
      const pts = hm.map((p) => {
        const x = ((p.start_time + p.end_time) / 2 / dur) * 1000;
        const y = 96 - Math.max(0, Math.min(1, p.value)) * 84;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      });
      const firstX = ((hm[0].start_time / dur) * 1000).toFixed(1);
      const lastX = ((hm[hm.length - 1].end_time / dur) * 1000).toFixed(1);
      els.heatmapSvg.innerHTML = `
        <defs>
          <linearGradient id="hmGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#a78bfa" stop-opacity="0.55" />
            <stop offset="100%" stop-color="#a78bfa" stop-opacity="0.03" />
          </linearGradient>
        </defs>
        <polygon points="${firstX},100 ${pts.join(" ")} ${lastX},100" fill="url(#hmGrad)" />
        <polyline points="${pts.join(" ")}" fill="none" stroke="#a78bfa" stroke-width="2" stroke-opacity="0.7" />
      `;
      els.timelineLegend.textContent = "Фиолетовая кривая — пики пересмотров YouTube";
    } else {
      els.heatmapSvg.innerHTML = "";
      els.timelineLegend.textContent = "Выделены фрагменты активного шортса";
    }

    els.timelineClipsLayer.innerHTML = "";
    state.clips.forEach((clip, idx) => {
      if (!clip.enabled) return;
      const leftPct = (clip.start / dur) * 100;
      const widthPct = Math.max(1.2, ((clip.end - clip.start) / dur) * 100);
      const bar = document.createElement("div");
      bar.className = "timeline-clip";
      bar.style.left = `${leftPct}%`;
      bar.style.width = `${Math.min(100 - leftPct, widthPct)}%`;
      bar.title = `#${idx + 1}: ${clip.title} (${formatTime(clip.start)}–${formatTime(clip.end)}) — тяните края или кликните`;

      const leftH = document.createElement("div");
      leftH.className = "tl-handle left";
      const rightH = document.createElement("div");
      rightH.className = "tl-handle right";
      bar.append(leftH, rightH);

      let dragMode = null;
      let startX = 0;
      let origStart = clip.start;
      let origEnd = clip.end;
      let moved = false;

      const onPointerDown = (e, mode) => {
        e.stopPropagation();
        dragMode = mode;
        startX = e.clientX;
        origStart = clip.start;
        origEnd = clip.end;
        moved = false;
        bar.classList.add("dragging");

        const rect = els.timelineClipsLayer.getBoundingClientRect();
        const onMove = (ev) => {
          const dx = ev.clientX - startX;
          if (Math.abs(dx) > 3) moved = true;
          const dt = (dx / Math.max(1, rect.width)) * dur;
          if (dragMode === "left") {
            clip.start = Math.round(Math.max(0, Math.min(origEnd - 1.5, origStart + dt)) * 10) / 10;
          } else if (dragMode === "right") {
            clip.end = Math.round(Math.min(dur, Math.max(origStart + 1.5, origEnd + dt)) * 10) / 10;
          } else if (dragMode === "move") {
            const len = origEnd - origStart;
            const ns = Math.max(0, Math.min(dur - len, origStart + dt));
            clip.start = Math.round(ns * 10) / 10;
            clip.end = Math.round((ns + len) * 10) / 10;
          }
          const lp = (clip.start / dur) * 100;
          const wp = Math.max(1.2, ((clip.end - clip.start) / dur) * 100);
          bar.style.left = `${lp}%`;
          bar.style.width = `${Math.min(100 - lp, wp)}%`;
          updateDurationMeter();
        };

        const onUp = () => {
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
          bar.classList.remove("dragging");
          if (moved) {
            renderClipsList();
            renderTimeline();
          } else {
            previewRangeInPlayer(clip.start, clip.end, `#${idx + 1}: ${clip.title}`);
            const card = els.clipsList.querySelector(`[data-clip-id="${clip.id}"]`);
            if (card) {
              card.scrollIntoView({ behavior: "smooth", block: "center" });
              card.classList.add("highlight-flash");
              setTimeout(() => card.classList.remove("highlight-flash"), 1100);
            }
          }
        };

        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
      };

      leftH.addEventListener("pointerdown", (e) => onPointerDown(e, "left"));
      rightH.addEventListener("pointerdown", (e) => onPointerDown(e, "right"));
      bar.addEventListener("pointerdown", (e) => onPointerDown(e, "move"));

      els.timelineClipsLayer.appendChild(bar);
    });
  }

  function updateDurationMeter() {
    const rawTotal = getTotalEnabledDuration();
    const speed = getEffectiveSpeed();
    const finalTotal = rawTotal / speed;
    const enabledCount = state.clips.filter((c) => c.enabled).length;
    const isOver = finalTotal > 60.05;

    els.clipsCountBadge.textContent = String(enabledCount);
    if (Math.abs(speed - 1.0) > 0.005) {
      els.totalDurationText.textContent = `${rawTotal.toFixed(1)}с → ${finalTotal.toFixed(1)} / 60с`;
    } else {
      els.totalDurationText.textContent = `${rawTotal.toFixed(1)} / 60.0 сек`;
    }
    els.totalDurationMeter.classList.toggle("over", isOver);
    els.overLimitBar.classList.toggle("hidden", !isOver);
    els.renderBtn.disabled = enabledCount === 0 || isOver || Boolean(state.pollTimer);
    renderPacksBar();
  }

  // ===== Clips Editor =====
  function renderClipsList() {
    const maxDur = state.analysis ? state.analysis.video.duration : 600;
    els.clipsList.innerHTML = "";

    state.clips.forEach((clip, idx) => {
      const card = document.createElement("div");
      card.className = `clip-card${clip.enabled ? "" : " disabled"}`;
      card.dataset.clipId = clip.id;

      const clipDur = Math.max(0, clip.end - clip.start);

      const top = document.createElement("div");
      top.className = "clip-top";

      const titleWrap = document.createElement("div");
      titleWrap.className = "clip-title-wrap";

      const check = document.createElement("input");
      check.type = "checkbox";
      check.className = "clip-check";
      check.checked = clip.enabled;
      check.addEventListener("change", () => {
        clip.enabled = check.checked;
        card.classList.toggle("disabled", !clip.enabled);
        updateDurationMeter();
        renderTimeline();
        renderSubtitlesEditor();
      });

      const nameInput = document.createElement("input");
      nameInput.type = "text";
      nameInput.className = "clip-name-input";
      nameInput.value = clip.title;
      nameInput.addEventListener("input", () => {
        clip.title = nameInput.value;
      });

      titleWrap.append(check, nameInput);

      const actions = document.createElement("div");
      actions.className = "clip-actions";

      const playBtn = document.createElement("button");
      playBtn.type = "button";
      playBtn.className = "mini-btn play-btn";
      playBtn.title = "Проверить фрагмент во встроенном плеере";
      playBtn.textContent = "▶";
      playBtn.addEventListener("click", () => {
        previewRangeInPlayer(clip.start, clip.end, `#${idx + 1}: ${clip.title}`);
      });

      const cutOneBtn = document.createElement("button");
      cutOneBtn.type = "button";
      cutOneBtn.className = "mini-btn cut-btn";
      cutOneBtn.title = "Сразу вырезать и скачать только этот фрагмент (с оценкой 0–100)";
      cutOneBtn.textContent = "✂";
      cutOneBtn.addEventListener("click", () => {
        renderSingleClipDirectly(clip);
      });

      const scorePill = document.createElement("span");
      scorePill.className = "score-pill";
      scorePill.textContent = `${clip.score}/100`;

      const upBtn = document.createElement("button");
      upBtn.type = "button";
      upBtn.className = "mini-btn";
      upBtn.title = "Выше";
      upBtn.textContent = "↑";
      upBtn.disabled = idx === 0;
      upBtn.addEventListener("click", () => {
        if (idx === 0) return;
        [state.clips[idx - 1], state.clips[idx]] = [state.clips[idx], state.clips[idx - 1]];
        renderClipsList();
        renderTimeline();
      });

      const downBtn = document.createElement("button");
      downBtn.type = "button";
      downBtn.className = "mini-btn";
      downBtn.title = "Ниже";
      downBtn.textContent = "↓";
      downBtn.disabled = idx === state.clips.length - 1;
      downBtn.addEventListener("click", () => {
        if (idx >= state.clips.length - 1) return;
        [state.clips[idx + 1], state.clips[idx]] = [state.clips[idx], state.clips[idx + 1]];
        renderClipsList();
        renderTimeline();
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "mini-btn danger";
      delBtn.title = "Удалить фрагмент";
      delBtn.textContent = "×";
      delBtn.addEventListener("click", () => {
        state.clips.splice(idx, 1);
        renderClipsList();
        updateDurationMeter();
        renderTimeline();
        renderSubtitlesEditor();
      });

      actions.append(playBtn, cutOneBtn, scorePill, upBtn, downBtn, delBtn);
      top.append(titleWrap, actions);

      const times = document.createElement("div");
      times.className = "clip-times";

      const durBadge = document.createElement("span");
      durBadge.className = "clip-dur-badge";
      durBadge.textContent = `${clipDur.toFixed(1)} сек`;

      function buildTimeField(label, key) {
        const wrap = document.createElement("div");
        wrap.className = "time-field";

        const lbl = document.createElement("span");
        lbl.textContent = label;

        const minusBtn = document.createElement("button");
        minusBtn.type = "button";
        minusBtn.className = "nudge-btn";
        minusBtn.textContent = "−";
        minusBtn.title = "-2 сек";

        const inp = document.createElement("input");
        inp.type = "text";
        inp.value = formatTimePrecise(clip[key]);

        const plusBtn = document.createElement("button");
        plusBtn.type = "button";
        plusBtn.className = "nudge-btn";
        plusBtn.textContent = "+";
        plusBtn.title = "+2 сек";

        const capBtn = document.createElement("button");
        capBtn.type = "button";
        capBtn.className = "capture-btn";
        capBtn.textContent = "⌖";
        capBtn.title = `Взять текущее время из YouTube-плеера (${label.toLowerCase()})`;

        function applyVal(newVal) {
          let v = Math.max(0, Math.min(maxDur, newVal));
          if (key === "start") {
            v = Math.min(v, clip.end - 1);
            clip.start = Math.round(v * 10) / 10;
          } else {
            v = Math.max(v, clip.start + 1);
            clip.end = Math.round(v * 10) / 10;
          }
          inp.value = formatTimePrecise(clip[key]);
          durBadge.textContent = `${Math.max(0, clip.end - clip.start).toFixed(1)} сек`;
          updateDurationMeter();
          renderTimeline();
          if (state.activeEditorTab === "subtitles") renderSubtitlesEditor();
        }

        minusBtn.addEventListener("click", () => applyVal(clip[key] - 2));
        plusBtn.addEventListener("click", () => applyVal(clip[key] + 2));
        inp.addEventListener("change", () => applyVal(parseTimeInput(inp.value, clip[key])));
        capBtn.addEventListener("click", () => {
          const cur = getYouTubeCurrentTime();
          if (cur === null) {
            previewRangeInPlayer(clip[key], null, "Откройте плеер и поставьте паузу в нужной точке");
            return;
          }
          applyVal(cur);
        });

        wrap.append(lbl, minusBtn, inp, plusBtn, capBtn);
        return wrap;
      }

      times.append(buildTimeField("Начало", "start"), buildTimeField("Конец", "end"), durBadge);
      card.append(top, times);

      if (clip.reason) {
        const reasonEl = document.createElement("div");
        reasonEl.className = "clip-reason";
        reasonEl.textContent = clip.reason;
        card.appendChild(reasonEl);
      }
      if (clip.excerpt) {
        const excEl = document.createElement("div");
        excEl.className = "clip-excerpt";
        excEl.textContent = `«${clip.excerpt}»`;
        card.appendChild(excEl);
      }

      els.clipsList.appendChild(card);
    });

    updateDurationMeter();
  }

  // ===== Subtitles Editor =====
  function syncSubtitleAvailabilityUI() {
    const tx = state.analysis?.transcript || [];
    const hasTx = tx.length > 0;
    els.subsCountBadge.textContent = String(tx.length);

    if (hasTx) {
      const src = state.analysis.video.transcript_source === "whisper" ? "Whisper" : "YouTube";
      els.transcriptBadge.textContent = `Субтитры (${src}): ${state.analysis.video.transcript_language || "есть"}`;
      els.burnSubtitlesToggle.disabled = false;
      els.subtitlesHint.textContent = `Реплик: ${tx.length} — можно отредактировать во вкладке «Субтитры»`;
      els.noSubtitlesBanner.classList.add("hidden");
    } else {
      els.transcriptBadge.textContent = "Без субтитров";
      els.burnSubtitlesToggle.checked = false;
      els.burnSubtitlesToggle.disabled = true;
      state.burnSubtitles = false;
      els.subtitleOptionsBox.classList.add("hidden");
      els.subtitlesHint.textContent = "Нет субтитров — распознайте через Whisper во вкладке «Субтитры»";
      els.noSubtitlesBanner.classList.toggle("hidden", !state.whisperAvailable);
    }
  }

  function renderSubtitlesEditor() {
    const tx = state.analysis?.transcript || [];
    els.subsCountBadge.textContent = String(tx.length);
    els.subtitlesList.innerHTML = "";

    const enabledClips = state.clips.filter((c) => c.enabled);
    const items = [];
    tx.forEach((cue, origIdx) => {
      if (state.subsFilter === "active_clips") {
        const overlaps = enabledClips.some((c) => cue.end > c.start && cue.start < c.end);
        if (!overlaps) return;
      }
      items.push({ cue, origIdx });
    });

    els.subsEmptyHint.classList.toggle("hidden", items.length > 0);
    if (!items.length) {
      els.subsEmptyHint.textContent = tx.length
        ? "В выбранных фрагментах нет реплик. Переключите фильтр на «Весь транскрипт» или добавьте реплику."
        : "Субтитров пока нет. Запустите распознавание через Whisper выше или добавьте реплику вручную.";
      return;
    }

    const limit = state.subsFilter === "all" ? 250 : 200;
    items.slice(0, limit).forEach(({ cue, origIdx }) => {
      const row = document.createElement("div");
      row.className = "sub-row";

      const times = document.createElement("div");
      times.className = "sub-times";

      const sInp = document.createElement("input");
      sInp.type = "text";
      sInp.className = "sub-time-inp";
      sInp.value = formatTimePrecise(cue.start);
      sInp.addEventListener("change", () => {
        cue.start = Math.max(0, Math.round(parseTimeInput(sInp.value, cue.start) * 100) / 100);
        if (cue.end <= cue.start) cue.end = round2(cue.start + 0.5);
        sInp.value = formatTimePrecise(cue.start);
        eInp.value = formatTimePrecise(cue.end);
      });

      const dash = document.createElement("span");
      dash.textContent = "–";
      dash.className = "muted";

      const eInp = document.createElement("input");
      eInp.type = "text";
      eInp.className = "sub-time-inp";
      eInp.value = formatTimePrecise(cue.end);
      eInp.addEventListener("change", () => {
        cue.end = Math.max(cue.start + 0.2, Math.round(parseTimeInput(eInp.value, cue.end) * 100) / 100);
        eInp.value = formatTimePrecise(cue.end);
      });

      times.append(sInp, dash, eInp);

      const textInp = document.createElement("input");
      textInp.type = "text";
      textInp.className = "sub-text-inp";
      textInp.value = cue.text;
      textInp.addEventListener("input", () => {
        cue.text = textInp.value;
        cue.words = [];
        updateLivePreview();
      });

      const rowActions = document.createElement("div");
      rowActions.className = "sub-row-actions";

      const jumpBtn = document.createElement("button");
      jumpBtn.type = "button";
      jumpBtn.className = "mini-btn play-btn";
      jumpBtn.title = "Проверить момент в плеере";
      jumpBtn.textContent = "▶";
      jumpBtn.addEventListener("click", () => {
        previewRangeInPlayer(cue.start, cue.end + 0.5, cue.text.slice(0, 40));
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "mini-btn danger";
      delBtn.title = "Удалить реплику";
      delBtn.textContent = "×";
      delBtn.addEventListener("click", () => {
        state.analysis.transcript.splice(origIdx, 1);
        syncSubtitleAvailabilityUI();
        renderSubtitlesEditor();
      });

      rowActions.append(jumpBtn, delBtn);
      row.append(times, textInp, rowActions);
      els.subtitlesList.appendChild(row);
    });
  }

  function round2(v) {
    return Math.round(v * 100) / 100;
  }

  // Editor Tab switching
  document.querySelectorAll(".editor-tab").forEach((tabBtn) => {
    tabBtn.addEventListener("click", () => {
      const target = tabBtn.dataset.tab;
      state.activeEditorTab = target;
      document.querySelectorAll(".editor-tab").forEach((b) => b.classList.toggle("active", b === tabBtn));
      els.clipsTabPane.classList.toggle("hidden", target !== "clips");
      els.subtitlesTabPane.classList.toggle("hidden", target !== "subtitles");
      els.publishTabPane.classList.toggle("hidden", target !== "publish");
      if (target === "subtitles") renderSubtitlesEditor();
    });
  });

  // Publishing Copy & SRT Export
  els.copyPublishBtn.addEventListener("click", async () => {
    saveCurrentPackState();
    const title = els.shortTitleInput.value.trim();
    const desc = els.publishDescInput.value.trim();
    const tags = els.publishTagsInput.value.trim();
    const pinned = els.publishPinnedInput.value.trim();
    const block = [
      title ? `Заголовок:\n${title}` : "",
      desc ? `\nОписание:\n${desc}` : "",
      tags ? `\nХэштеги:\n${tags}` : "",
      pinned ? `\nЗакреплённый комментарий:\n${pinned}` : "",
    ]
      .filter(Boolean)
      .join("\n");
    try {
      await navigator.clipboard.writeText(block);
      const old = els.copyPublishBtn.textContent;
      els.copyPublishBtn.textContent = "✓ Скопировано!";
      setTimeout(() => (els.copyPublishBtn.textContent = old), 1500);
    } catch (_) {}
  });

  els.exportSrtBtn.addEventListener("click", async () => {
    if (!state.analysis) return;
    const selected = state.clips
      .filter((c) => c.enabled && c.end > c.start + 0.3)
      .map((c) => ({ start: c.start, end: c.end, title: c.title }));
    if (!selected.length) return;
    try {
      const resp = await fetch("/api/export/srt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          short_title: els.shortTitleInput.value.trim() || "subtitles",
          clips: selected,
          transcript: state.analysis.transcript || [],
          speed: getEffectiveSpeed(),
        }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || "Не удалось экспортировать SRT.");
      }
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${(els.shortTitleInput.value.trim() || "subtitles").slice(0, 40)}.srt`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      showError(els.analyzeError, err.message);
    }
  });

  els.subsFilterGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.subsFilter = btn.dataset.filter;
    els.subsFilterGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
    renderSubtitlesEditor();
  });

  els.addCueBtn.addEventListener("click", () => {
    if (!state.analysis) return;
    if (!state.analysis.transcript) state.analysis.transcript = [];
    const firstClip = state.clips.find((c) => c.enabled);
    const start = firstClip ? firstClip.start : 0;
    const end = round2(start + 2.5);
    state.analysis.transcript.push({ start, end, text: "Новый текст субтитра" });
    state.analysis.transcript.sort((a, b) => a.start - b.start);
    state.analysis.video.has_transcript = true;
    els.burnSubtitlesToggle.disabled = false;
    els.burnSubtitlesToggle.checked = true;
    state.burnSubtitles = true;
    els.subtitleOptionsBox.classList.remove("hidden");
    syncSubtitleAvailabilityUI();
    renderSubtitlesEditor();
  });

  // ===== Whisper Transcription =====
  async function startWhisperTranscription() {
    if (!state.analysis) return;
    if (!state.whisperAvailable) {
      showError(els.whisperError, "Whisper (faster-whisper) не установлен на сервере.");
      return;
    }

    // Switch to subtitles tab so user sees live progress
    document.querySelector('.editor-tab[data-tab="subtitles"]')?.click();
    showError(els.whisperError, "");
    els.whisperProgressBox.classList.remove("hidden");
    els.whisperStageText.textContent = "Запуск Whisper...";
    els.whisperPercentText.textContent = "3%";
    els.whisperProgressFill.style.width = "3%";
    els.runWhisperBtn.disabled = true;
    els.quickWhisperBtn.disabled = true;

    try {
      const resp = await fetch("/api/transcribe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url: state.analysis.video.url,
          video_id: state.analysis.video.video_id,
          source_type: state.analysis.video.source_type || "youtube",
          model_size: els.whisperModelSelect.value || "auto",
          reanalyze: els.whisperReanalyzeCheck.checked,
          target_duration: parseInt(els.targetDuration.value, 10) || 55,
          mode: els.analysisMode.value,
          shorts_count: parseInt(els.shortsCount.value, 10) || 1,
          niche_preset: els.nichePreset.value || "general",
          custom_prompt: els.customPromptInput.value.trim() || null,
          gemini_api_key: getSavedKey() || null,
          gemini_model: getSavedModel(),
          cookies_browser: getSavedCookiesBrowser() || null,
          proxy_url: getSavedProxy() || null,
        }),
      });
      const job = await resp.json();
      if (!resp.ok) throw new Error(job.detail || "Не удалось запустить Whisper.");
      pollWhisperJob(job.job_id);
    } catch (err) {
      els.whisperProgressBox.classList.add("hidden");
      showError(els.whisperError, err.message);
      els.runWhisperBtn.disabled = false;
      els.quickWhisperBtn.disabled = false;
    }
  }

  function pollWhisperJob(jobId) {
    if (state.whisperPollTimer) clearInterval(state.whisperPollTimer);
    let netFails = 0;

    const check = async () => {
      try {
        const resp = await fetch(`/api/transcribe/${jobId}`);
        if (!resp.ok) {
          if (resp.status === 404 || resp.status >= 500) {
            clearInterval(state.whisperPollTimer);
            state.whisperPollTimer = null;
            els.runWhisperBtn.disabled = false;
            els.quickWhisperBtn.disabled = false;
            els.whisperProgressBox.classList.add("hidden");
            showError(els.whisperError, resp.status === 404 ? "Сессия Whisper прервана (перезапуск сервера). Повторите запуск." : `Ошибка Whisper (HTTP ${resp.status}).`);
          }
          return;
        }
        netFails = 0;
        const job = await resp.json();

        els.whisperStageText.textContent = job.stage || "Распознавание...";
        els.whisperPercentText.textContent = `${job.progress || 0}%`;
        els.whisperProgressFill.style.width = `${job.progress || 0}%`;

        if (job.status === "done") {
          clearInterval(state.whisperPollTimer);
          state.whisperPollTimer = null;
          els.runWhisperBtn.disabled = false;
          els.quickWhisperBtn.disabled = false;
          els.whisperProgressBox.classList.add("hidden");

          if (job.analysis) {
            populateWorkspace(job.analysis);
            document.querySelector('.editor-tab[data-tab="subtitles"]')?.click();
          } else {
            state.analysis.transcript = job.transcript || [];
            state.analysis.video.has_transcript = state.analysis.transcript.length > 0;
            state.analysis.video.transcript_language = job.language || "auto";
            state.analysis.video.transcript_source = "whisper";
            state.analysis.video.has_word_timings = state.analysis.transcript.some((c) => c.words && c.words.length > 0);
            els.wordSyncBadge.classList.toggle("hidden", !state.analysis.video.has_word_timings);
            if (state.analysis.transcript.length > 0) {
              els.burnSubtitlesToggle.disabled = false;
              els.burnSubtitlesToggle.checked = true;
              state.burnSubtitles = true;
              els.subtitleOptionsBox.classList.remove("hidden");
            }
            syncSubtitleAvailabilityUI();
            renderSubtitlesEditor();
          }
          els.analyzeNotice.textContent = `Whisper завершён: распознано ${job.transcript.length} реплик (${job.language || "auto"}).`;
          els.analyzeNotice.classList.remove("hidden");
          refreshCacheStats();
        } else if (job.status === "error") {
          clearInterval(state.whisperPollTimer);
          state.whisperPollTimer = null;
          els.runWhisperBtn.disabled = false;
          els.quickWhisperBtn.disabled = false;
          els.whisperProgressBox.classList.add("hidden");
          showError(els.whisperError, job.error || "Ошибка Whisper.");
        }
      } catch (err) {
        netFails++;
        if (netFails >= 4) {
          clearInterval(state.whisperPollTimer);
          state.whisperPollTimer = null;
          els.runWhisperBtn.disabled = false;
          els.quickWhisperBtn.disabled = false;
          els.whisperProgressBox.classList.add("hidden");
          showError(els.whisperError, "Потеряна связь с сервером ClipPulse во время распознавания речи.");
        }
      }
    };

    check();
    state.whisperPollTimer = setInterval(check, 1200);
  }

  els.runWhisperBtn.addEventListener("click", startWhisperTranscription);
  els.quickWhisperBtn.addEventListener("click", startWhisperTranscription);

  // ===== Populate Workspace =====
  function populateWorkspace(data) {
    state.analysis = data;
    state.whisperAvailable = Boolean(data.whisper_available || state.whisperAvailable);

    // Reset YouTube player preview when switching video
    if (state.ytPlayerVideoId && state.ytPlayerVideoId !== data.video.video_id) {
      stopPreviewWatch();
      if (state.ytPlayer && typeof state.ytPlayer.destroy === "function") {
        try { state.ytPlayer.destroy(); } catch (_) {}
      }
      state.ytPlayer = null;
      state.ytPlayerVideoId = null;
      els.ytPlayerContainer.classList.add("hidden");
      els.thumbWrap.classList.remove("hidden");
    }

    if (Array.isArray(data.shorts) && data.shorts.length > 0) {
      state.packs = data.shorts.map((p) => ({
        ...p,
        clips: (p.clips || []).map((c) => ({ ...c, enabled: c.enabled !== false })),
      }));
    } else {
      state.packs = [
        {
          pack_id: "pack_main",
          short_title: data.short_title || data.video.title.slice(0, 60),
          summary: data.overall_summary || "",
          score: 88,
          clips: (data.clips || []).map((c) => ({ ...c, enabled: c.enabled !== false })),
        },
      ];
    }
    state.activePackIndex = 0;

    els.ytPlayerContainer.classList.add("hidden");
    els.localPlayerContainer.classList.add("hidden");
    els.thumbWrap.classList.remove("hidden");
    els.openOnYtLink.classList.toggle("hidden", data.video.source_type === "local");
    els.videoThumb.src = data.video.thumbnail || "";
    els.openOnYtLink.href = data.video.url || `https://youtu.be/${data.video.video_id}`;
    els.videoTitle.textContent = data.video.title;
    els.videoChannel.textContent = data.video.channel;
    els.overallSummary.textContent = data.overall_summary || "";

    els.modeUsedBadge.textContent =
      data.analysis_mode_used === "ai" ? "ИИ-анализ (Gemini 4)" : "Локальный анализ";
    els.durationBadge.textContent = `Оригинал: ${formatTime(data.video.duration)}`;

    if (data.video.has_transcript) {
      els.burnSubtitlesToggle.disabled = false;
      els.burnSubtitlesToggle.checked = true;
      state.burnSubtitles = true;
      els.subtitleOptionsBox.classList.remove("hidden");
    }
    syncSubtitleAvailabilityUI();

    els.heatmapBadge.classList.toggle("hidden", !data.video.has_heatmap);

    if (data.notice) {
      els.analyzeNotice.textContent = data.notice;
      els.analyzeNotice.classList.remove("hidden");
    } else {
      els.analyzeNotice.classList.add("hidden");
    }

    els.runWhisperBtn.disabled = !state.whisperAvailable;
    if (!state.whisperAvailable) {
      els.whisperStatusHint.textContent = "faster-whisper не установлен в окружении.";
    }

    els.outputPreviewBox.classList.add("hidden");
    els.renderProgressBox.classList.add("hidden");
    els.batchQueueBox.classList.add("hidden");
    showError(els.renderError, "");

    els.workspace.classList.remove("hidden");
    els.wordSyncBadge.classList.toggle("hidden", !data.video.has_word_timings);
    loadActivePack();
    updateLivePreview();
    startLivePreviewLoop();
  }

  // ===== Live 9:16 / 16:9 Frame & Subtitle Preview =====
  function getPreviewSampleWords() {
    const tx = state.analysis?.transcript || [];
    const firstEnabled = state.clips.find((c) => c.enabled);
    let sampleText = "ЭТО ГЛАВНЫЙ СЕКРЕТ";
    if (tx.length) {
      const cue =
        (firstEnabled && tx.find((q) => q.end > firstEnabled.start && q.start < firstEnabled.end)) ||
        tx[0];
      if (cue && cue.text) sampleText = cue.text;
    }
    const maxW = state.subtitleStyle === "hormozi" ? 2 : state.aspectRatio === "9:16" ? 3 : 5;
    const words = sampleText.trim().split(/\s+/).slice(0, maxW);
    const upper = state.aspectRatio === "9:16" || state.subtitleStyle === "hormozi";
    return words.map((w) => (upper ? w.toUpperCase() : w));
  }

  function updateLivePreview() {
    const canvas = els.livePreviewCanvas;
    if (!canvas) return;

    const isVert = state.aspectRatio === "9:16";
    canvas.classList.toggle("ratio-916-box", isVert);
    canvas.classList.toggle("ratio-169-box", !isVert);

    const satMode = state.uniq.satisfying_bg || "off";
    const hasSat = isVert && satMode !== "off";
    const satSplit = state.uniq.satisfying_split || "50_50";

    const thumb = state.analysis?.video?.thumbnail || "";
    const bgCss = thumb ? `url("${thumb}")` : "linear-gradient(135deg, #1d243b, #0e121b)";

    const isSplit = isVert && state.cropMode === "split" && !hasSat;
    const isBlur = isVert && state.cropMode === "blur";
    const isSmart = isVert && state.cropMode === "smart";

    canvas.classList.toggle("mode-blur", isBlur);
    canvas.classList.toggle("has-sat", hasSat);
    canvas.classList.toggle("sat-50-50", hasSat && satSplit === "50_50");
    canvas.classList.toggle("sat-58-42", hasSat && satSplit === "58_42");
    els.liveBgBlur.classList.toggle("hidden", !isBlur);
    els.liveSplitTop.classList.toggle("hidden", !isSplit);
    els.liveSplitBot.classList.toggle("hidden", !isSplit);
    els.liveMainImg.classList.toggle("hidden", isSplit);
    els.liveSatPanel.classList.toggle("hidden", !hasSat);
    els.liveFaceGuide.classList.toggle("hidden", !isSmart);

    if (hasSat) {
      ensureSatPreviewRunning();
    } else {
      stopSatPreviewLoop();
    }

    els.liveBgBlur.style.backgroundImage = bgCss;
    els.liveMainImg.style.backgroundImage = bgCss;
    els.liveSplitTop.style.backgroundImage = bgCss;
    els.liveSplitBot.style.backgroundImage = bgCss;

    const uniqOn = state.uniq.enabled && state.uniq.preset !== "off";
    els.liveProgressBar.classList.toggle("hidden", !(uniqOn && state.uniq.progress_bar));
    if (state.watermarkFile) {
      els.liveWatermarkImg.src = `/api/assets/watermarks/${encodeURIComponent(state.watermarkFile)}`;
      els.liveWatermarkImg.className = `live-watermark-img wm-${state.watermarkPosition}`;
      els.liveWatermarkImg.style.opacity = String(state.watermarkOpacity);
    } else {
      els.liveWatermarkImg.classList.add("hidden");
    }
    const showHook = uniqOn && state.uniq.top_hook_banner;
    els.liveHookBanner.classList.toggle("hidden", !showHook);
    if (showHook) {
      const hdur = Number(state.uniq.hook_banner_duration) || 3;
      const baseHook = (els.shortTitleInput.value || state.analysis?.short_title || "Заголовок").slice(0, 42);
      els.liveHookBanner.textContent = hdur <= 5 ? `${baseHook}` : baseHook;
      els.liveHookBanner.classList.toggle("hook-anim", hdur <= 5);
    }

    // Safe Zones Overlay (Shorts / TikTok / Reels)
    const sz = isVert ? state.safeZoneMode || "off" : "off";
    const showSz = sz !== "off";
    els.liveSafeZones.classList.toggle("hidden", !showSz);
    els.liveSafeZones.classList.remove("sz-shorts", "sz-tiktok", "sz-reels");
    if (showSz) {
      els.liveSafeZones.classList.add(`sz-${sz}`);
      const topMap = { shorts: "Shorts • Поиск", tiktok: "Подписки | Для вас", reels: "Reels • Камера" };
      const botMap = { shorts: "@канал • Заголовок Shorts", tiktok: "@user • Описание + ♫ звук", reels: "@account • Описание Reels" };
      els.szTopLabel.textContent = topMap[sz] || "UI";
      els.szBotLabel.textContent = botMap[sz] || "@канал";
    }
    const shortsUi = canvas.querySelector(".live-shorts-ui");
    if (shortsUi) shortsUi.classList.toggle("hidden", showSz);

    els.liveSubStage.classList.toggle("hidden", !state.burnSubtitles);
    els.liveSubStage.classList.remove("pos-bottom", "pos-center", "pos-top");
    els.liveSubStage.classList.add(`pos-${state.subtitlePosition}`);

    const sub = els.liveSubText;
    sub.className = `live-sub-text style-${state.subtitleStyle}`;
    sub.style.fontFamily = `"${state.subtitleFont}", Arial, sans-serif`;
    sub.style.setProperty("--sub-accent", state.subtitleAccentColor);
    const powerColor = ["#FFE500", "#FF8C00", "#FFFFFF"].includes(state.subtitleAccentColor.toUpperCase())
      ? "#39FF14"
      : state.subtitleAccentColor.toUpperCase() === "#FF3B5C"
        ? "#00E5FF"
        : "#FFE500";
    sub.style.setProperty("--sub-power", powerColor);

    const sizeMap = {
      sm: state.subtitleStyle === "hormozi" ? "0.84rem" : "0.72rem",
      md: state.subtitleStyle === "hormozi" ? "0.98rem" : "0.84rem",
      lg: state.subtitleStyle === "hormozi" ? "1.12rem" : "0.96rem",
    };
    sub.style.fontSize = sizeMap[state.subtitleScale] || "0.84rem";

    const words = getPreviewSampleWords();
    const activeIdx = words.length ? state.livePreviewWordIdx % words.length : 0;
    const isWordHighlight = state.subtitleStyle !== "classic";
    const isPowerPreview = (w) => {
      const c = String(w || "").toLowerCase();
      return /[\d%$₽€]/.test(c) || /(секрет|ошибк|никогд|главн|деньг|миллион|шок|правд|взлом|лучш|быстр|факт|secret|mistake|money|best|viral)/.test(c);
    };
    const detectPreviewEmoji = (arr) => {
      const j = arr.join(" ").toLowerCase();
      if (/(деньг|денег|доллар|рубл|миллион|money|\$|₽)/.test(j)) return "💰";
      if (/(ошибк|опасн|стоп|провал|mistake|stop)/.test(j)) return "⚠️";
      if (/(секрет|мозг|инсайт|взлом|secret|hack)/.test(j)) return "🤯";
      if (/(рост|успех|результат|быстр|rocket|growth)/.test(j)) return "🚀";
      if (/(процент|%|цифр|score)/.test(j)) return "📈";
      if (/(идея|совет|лайфхак|способ|idea|tip)/.test(j)) return "💡";
      if (/(огонь|шок|топ|круто|fire|viral)/.test(j)) return "🔥";
      return "🔥";
    };
    const emojiHtml = state.subtitleAutoEmoji && words.length ? `<span class="live-emoji-tag">${detectPreviewEmoji(words)}</span>` : "";

    sub.innerHTML =
      words
        .map((w, i) => {
          const active = isWordHighlight && i === activeIdx;
          const power = state.subtitleSmartHighlight && isPowerPreview(w);
          const popCls = active && state.subtitleAnimation ? " pop" : "";
          const cls = `live-word${power ? " power-word" : active ? " active-word" : ""}${popCls}`;
          return `<span class="${cls}">${escapeHtml(w)}</span>`;
        })
        .join(" ") + emojiHtml;
  }

  function startLivePreviewLoop() {
    if (state.livePreviewTimer) clearInterval(state.livePreviewTimer);
    state.livePreviewTimer = setInterval(() => {
      if (!state.analysis || !state.burnSubtitles) return;
      state.livePreviewWordIdx = (state.livePreviewWordIdx + 1) % 12;
      updateLivePreview();
    }, 620);
  }

  // ===== Live Mini-Preview Canvas for the 9 Satisfying Physics Modes =====
  function stopSatPreviewLoop() {
    if (state.satPreviewRaf) {
      cancelAnimationFrame(state.satPreviewRaf);
      state.satPreviewRaf = null;
    }
  }

  function initBattlePreviewGrid() {
    const g = [];
    for (let y = 0; y < 12; y++) {
      const row = [];
      for (let x = 0; x < 12; x++) row.push(x < 6 ? 0 : 1);
      g.push(row);
    }
    return {
      grid: g,
      balls: [
        { x: 3.1, y: 5.2, vx: 3.8, vy: 2.7, team: 0 },
        { x: 8.9, y: 6.8, vx: -3.5, vy: -3.1, team: 1 },
      ],
    };
  }

  function drawSatPreviewFrame(nowMs) {
    const cv = els.liveSatCanvas;
    if (!cv || els.liveSatPanel.classList.contains("hidden")) {
      stopSatPreviewLoop();
      return;
    }
    const ctx = cv.getContext("2d");
    const W = cv.width;
    const H = cv.height;
    const cx = W / 2;
    const cy = H / 2;
    const R = Math.min(W, H) * 0.41;
    const t = nowMs * 0.001;

    const reqMode = state.uniq.satisfying_bg || "off";
    const activeMode = reqMode === "random" ? SAT_ALL_IDS[Math.floor(t / 2.6) % SAT_ALL_IDS.length] : reqMode;

    const grad = ctx.createRadialGradient(cx, cy, 4, cx, cy, Math.max(W, H) * 0.68);
    grad.addColorStop(0, "#15182c");
    grad.addColorStop(1, "#07080f");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, W, H);

    ctx.lineCap = "round";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    if (activeMode === "rings" || activeMode === "gap") {
      const isGap = activeMode === "gap";
      const n = isGap ? 6 : 9;
      const gap = isGap ? 0.24 : 0.42;
      const brokenCount = Math.floor((t * 0.65) % (n + 1));
      for (let i = brokenCount; i < n; i++) {
        const frac = i / Math.max(1, n - 1);
        const rr = ((isGap ? 0.26 : 0.2) + (isGap ? 0.74 : 0.8) * frac) * R;
        const ang = t * (0.7 + frac * 0.8) * (i % 2 === 0 ? 1 : -1) + i * 0.9;
        ctx.strokeStyle = `hsl(${(190 + frac * 170) % 360}, 95%, 62%)`;
        ctx.lineWidth = isGap ? 2.6 : 2.2;
        ctx.beginPath();
        ctx.arc(cx, cy, rr, ang + gap / 2, ang + Math.PI * 2 - gap / 2);
        ctx.stroke();
      }
      const curR = Math.max(12, ((isGap ? 0.26 : 0.2) + (Math.min(brokenCount, n - 1) / Math.max(1, n - 1)) * 0.72) * R - 6);
      const bx = cx + Math.cos(t * 4.3) * curR * 0.72;
      const by = cy + Math.sin(t * 5.7) * curR * 0.72;
      ctx.fillStyle = isGap ? "#5ff0ff" : "#ffffff";
      ctx.beginPath();
      ctx.arc(bx, by, 4.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "rgba(235,240,255,0.88)";
      ctx.font = "800 18px Segoe UI, Arial";
      ctx.fillText(isGap ? String(brokenCount * 3) : String(Math.max(0, n - brokenCount)), cx, cy - (isGap ? 6 : 0));
      if (isGap) {
        ctx.fillStyle = "rgba(180,195,235,0.75)";
        ctx.font = "600 9px Segoe UI, Arial";
        ctx.fillText("уровень 1", cx, cy + 10);
      }
    } else if (activeMode === "multiply") {
      const ang = t * 1.15;
      const gap = 0.56;
      ctx.strokeStyle = "#8c6dff";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(cx, cy, R, ang + gap / 2, ang + Math.PI * 2 - gap / 2);
      ctx.stroke();
      const count = 4 + Math.floor((t * 3.2) % 18);
      for (let i = 0; i < count; i++) {
        const a = t * (1.8 + (i % 5) * 0.45) + i * 1.7;
        const rr = R * (0.25 + 0.62 * Math.abs(Math.sin(t * 1.4 + i)));
        ctx.fillStyle = `hsl(${(i * 41) % 360}, 95%, 64%)`;
        ctx.beginPath();
        ctx.arc(cx + Math.cos(a) * rr, cy + Math.sin(a * 1.25) * rr, 3.6, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = "rgba(255,255,255,0.85)";
      ctx.font = "800 20px Segoe UI, Arial";
      ctx.fillText(String(count), cx, cy);
    } else if (activeMode === "grow") {
      ctx.strokeStyle = "#5ad4ff";
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.stroke();
      const bounces = Math.floor((t * 2.5) % 24);
      const br = Math.min(R * 0.78, 6 + bounces * (R * 0.028));
      const orbit = Math.max(0, R - br - 2);
      const bx = cx + Math.cos(t * 3.3) * orbit * 0.85;
      const by = cy + Math.sin(t * 4.7) * orbit * 0.85;
      ctx.fillStyle = `hsl(${(bounces * 16 + 320) % 360}, 92%, 62%)`;
      ctx.beginPath();
      ctx.arc(bx, by, br, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "rgba(255,255,255,0.86)";
      ctx.font = "800 18px Segoe UI, Arial";
      ctx.fillText(String(bounces), cx, cy);
    } else if (activeMode === "traps") {
      ctx.strokeStyle = "#5a6898";
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.stroke();
      const tr = R * 0.36;
      const off = tr * 0.62;
      const drawTrap = (tx, a, col) => {
        ctx.strokeStyle = col;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(tx, cy, tr, a + 0.42, a + Math.PI * 2 - 0.42);
        ctx.stroke();
      };
      drawTrap(cx - off, t * 1.1, "#ff55a3");
      drawTrap(cx + off, -t * 1.1 + 1.2, "#4ef0ff");
      const cnt = 5 + Math.floor((t * 2.5) % 14);
      for (let i = 0; i < cnt; i++) {
        const a = t * 2.2 + i * 2.1;
        const rr = R * (0.2 + 0.6 * Math.abs(Math.cos(t * 1.3 + i)));
        ctx.fillStyle = `hsl(${(i * 53) % 360}, 95%, 64%)`;
        ctx.beginPath();
        ctx.arc(cx + Math.cos(a) * rr, cy + Math.sin(a * 1.1) * rr, 3.2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = "#e8edff";
      ctx.font = "800 13px Segoe UI, Arial";
      ctx.fillText(String(cnt), cx, H - 11);
    } else if (activeMode === "spikes") {
      const halfW = R * 0.72;
      const topY = 18;
      const botY = H - 22;
      const teeth = 5;
      const stepY = (botY - 14 - topY) / teeth;
      ctx.strokeStyle = "#916bff";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(cx - halfW, topY);
      for (let i = 0; i < teeth; i++) {
        const y0 = topY + i * stepY;
        ctx.lineTo(cx - halfW + 12, y0 + stepY * 0.5);
        ctx.lineTo(cx - halfW, y0 + stepY);
      }
      ctx.lineTo(cx - 11, botY);
      ctx.moveTo(cx + halfW, topY);
      for (let i = 0; i < teeth; i++) {
        const y0 = topY + i * stepY;
        ctx.lineTo(cx + halfW - 12, y0 + stepY * 0.5);
        ctx.lineTo(cx + halfW, y0 + stepY);
      }
      ctx.lineTo(cx + 11, botY);
      ctx.stroke();

      ctx.strokeStyle = "#39ff7a";
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      ctx.moveTo(cx - 11, botY);
      ctx.lineTo(cx + 11, botY);
      ctx.stroke();

      for (let i = 0; i < 9; i++) {
        const ph = (t * 0.65 + i * 0.13) % 1;
        const bx = cx + Math.sin(ph * 14 + i * 2.1) * (halfW - 18) * (1 - ph * 0.55);
        const by = topY + ph * (botY - topY);
        ctx.fillStyle = `hsl(${(170 + i * 26) % 360}, 95%, 64%)`;
        ctx.beginPath();
        ctx.arc(bx, by, 3.2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = "#e8edff";
      ctx.font = "800 12px Segoe UI, Arial";
      ctx.fillText(String(8 + Math.floor((t * 2) % 20)), cx, 10);
    } else if (activeMode === "race") {
      const rcy = cy + 8;
      const rR = R * 0.92;
      ctx.strokeStyle = "#525e8c";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(cx, rcy, rR, 0, Math.PI * 2);
      ctx.stroke();
      [0.34, 0.5, 0.66].forEach((f, idx) => {
        const rot = Math.sin(t * (0.8 + idx * 0.25)) * 0.45 * (idx % 2 === 0 ? 1 : -1);
        ctx.strokeStyle = ["#50d8ff", "#9b6eff", "#ff68a8"][idx];
        ctx.lineWidth = 2.3;
        ctx.beginPath();
        ctx.arc(cx, rcy, rR * f, Math.PI + rot, Math.PI * 2 + rot);
        ctx.stroke();
      });
      const rCols = ["#ff4d6d", "#ffd93d", "#39ff7a", "#38e4ff"];
      rCols.forEach((col, i) => {
        const a = t * (2.2 + i * 0.35) + i * 1.5;
        const rr = rR * (0.28 + 0.54 * Math.abs(Math.sin(t * 1.5 + i * 0.9)));
        const bx = cx + Math.cos(a) * rr;
        const by = rcy + Math.sin(a * 1.2) * rr;
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(bx, by, 6.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#0b0d14";
        ctx.font = "800 7px Segoe UI, Arial";
        ctx.fillText(`x${i + 1}`, bx, by + 0.5);

        ctx.fillStyle = col;
        ctx.font = "800 10px Segoe UI, Arial";
        ctx.fillText(String(Math.floor(t * (i + 2) * 3) % 99), 26 + i * 44, 11);
      });
    } else if (activeMode === "plinko") {
      const rows = 8;
      const topY = 22;
      const step = 11.5;
      ctx.fillStyle = "rgba(175, 200, 240, 0.78)";
      for (let r = 0; r < rows; r++) {
        const cnt = r + 3;
        const y = topY + r * step;
        const startX = cx - ((cnt - 1) * step) / 2;
        for (let c = 0; c < cnt; c++) {
          ctx.beginPath();
          ctx.arc(startX + c * step, y, 1.8, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      const bins = rows + 1;
      const binW = step;
      const leftBin = cx - (bins * binW) / 2;
      const baseH = H - 8;
      for (let i = 0; i < bins; i++) {
        const d = (i - (bins - 1) / 2) / (bins * 0.25);
        const h = Math.max(4, Math.exp(-0.5 * d * d) * 32 * (0.65 + 0.35 * Math.sin(t * 1.2 + i * 0.3)));
        ctx.fillStyle = `hsl(${190 + (i / bins) * 140}, 92%, 60%)`;
        ctx.fillRect(leftBin + i * binW + 1.5, baseH - h, binW - 3, h);
      }
      for (let i = 0; i < 6; i++) {
        const ph = (t * 0.8 + i * 0.17) % 1;
        const bx = cx + Math.sin(ph * 11 + i * 2.7) * ph * 38;
        const by = topY - 4 + ph * (rows * step);
        ctx.fillStyle = "#ffe04d";
        ctx.beginPath();
        ctx.arc(bx, by, 2.6, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = "#e8edff";
      ctx.font = "800 11px Segoe UI, Arial";
      ctx.fillText(String(24 + Math.floor(t * 8)), cx, 10);
    } else if (activeMode === "battle") {
      if (!state.satPreviewState || state.satPreviewState.kind !== "battle") {
        state.satPreviewState = { kind: "battle", last: nowMs, ...initBattlePreviewGrid() };
      }
      const st = state.satPreviewState;
      const dt = Math.min(0.05, Math.max(0.004, (nowMs - st.last) / 1000));
      st.last = nowMs;
      const N = 12;
      st.balls.forEach((b) => {
        b.x += b.vx * dt;
        b.y += b.vy * dt;
        if (b.x < 0.45) { b.x = 0.45; b.vx = Math.abs(b.vx); }
        if (b.x > N - 0.45) { b.x = N - 0.45; b.vx = -Math.abs(b.vx); }
        if (b.y < 0.45) { b.y = 0.45; b.vy = Math.abs(b.vy); }
        if (b.y > N - 0.45) { b.y = N - 0.45; b.vy = -Math.abs(b.vy); }
        for (let k = 0; k < 8; k++) {
          const a = (k * Math.PI) / 4;
          const gx = Math.floor(b.x + Math.cos(a) * 0.46);
          const gy = Math.floor(b.y + Math.sin(a) * 0.46);
          if (gx >= 0 && gx < N && gy >= 0 && gy < N && st.grid[gy][gx] !== b.team) {
            st.grid[gy][gx] = b.team;
            if (Math.abs(Math.cos(a)) >= Math.abs(Math.sin(a))) b.vx = -b.vx;
            else b.vy = -b.vy;
            break;
          }
        }
      });

      const side = Math.min(W - 28, H - 30);
      const x0 = cx - side / 2;
      const y0 = 22 + (H - 26 - side) / 2;
      const cell = side / N;
      let cntA = 0;
      for (let gy = 0; gy < N; gy++) {
        for (let gx = 0; gx < N; gx++) {
          const team = st.grid[gy][gx];
          if (team === 0) cntA++;
          ctx.fillStyle = team === 0 ? "#1bd2f5" : "#ff4488";
          ctx.fillRect(x0 + gx * cell, y0 + gy * cell, Math.ceil(cell), Math.ceil(cell));
        }
      }
      ctx.strokeStyle = "#dbe4ff";
      ctx.lineWidth = 1.6;
      ctx.strokeRect(x0, y0, side, side);
      st.balls.forEach((b) => {
        ctx.fillStyle = b.team === 0 ? "#ff4488" : "#1bd2f5";
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(x0 + b.x * cell, y0 + b.y * cell, cell * 0.42, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      });
      ctx.font = "800 11px Segoe UI, Arial";
      ctx.fillStyle = "#1bd2f5";
      ctx.fillText(String(cntA), cx - 18, 11);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(":", cx, 11);
      ctx.fillStyle = "#ff4488";
      ctx.fillText(String(N * N - cntA), cx + 18, 11);
    }

    if (reqMode === "random") {
      ctx.fillStyle = "rgba(10,12,22,0.75)";
      ctx.fillRect(4, 4, 52, 14);
      ctx.fillStyle = "#c4b5fd";
      ctx.font = "700 8px Segoe UI, Arial";
      ctx.fillText(`🎲 ${SAT_MODE_INFO[activeMode]?.short || ""}`, 30, 11);
    }

    state.satPreviewRaf = requestAnimationFrame(drawSatPreviewFrame);
  }

  function ensureSatPreviewRunning() {
    if (!state.satPreviewRaf) {
      state.satPreviewRaf = requestAnimationFrame(drawSatPreviewFrame);
    }
  }

  // ===== Source Tabs, Niche Preset & Analyze Submit =====
  function parseQueueUrls() {
    return (els.batchUrlsInput?.value || "")
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter((s) => s.length > 8);
  }

  function syncQueueUrlBadge() {
    const urls = parseQueueUrls();
    if (els.queueUrlCount) {
      els.queueUrlCount.textContent = `${Math.min(10, urls.length)} ссылок`;
    }
  }

  if (els.batchUrlsInput) {
    els.batchUrlsInput.addEventListener("input", syncQueueUrlBadge);
  }

  function syncAutopilotModeUI() {
    const isAuto = Boolean(state.autopilotMode);
    const isQueue = state.sourceMode === "queue";
    if (els.autopilotModeToggle) els.autopilotModeToggle.checked = isAuto;
    if (els.autopilotStyleBar) {
      els.autopilotStyleBar.classList.toggle("hidden", !isAuto || isQueue);
      els.autopilotStyleBar.querySelectorAll(".auto-style-card").forEach((b) => {
        b.classList.toggle("active", b.dataset.autostyle === state.autopilotStyle);
      });
    }
    if (els.goStepNum) {
      els.goStepNum.textContent = isAuto && !isQueue ? "3" : "2";
    }
    document.querySelectorAll(".manual-only-ctrl").forEach((el) => {
      el.classList.toggle("hidden", isAuto && !isQueue);
    });
    if (els.modeHintText) {
      if (isQueue) {
        els.modeHintText.innerHTML = "<strong>Пакетный режим:</strong> вставьте до 10 ссылок — отберём только лучшие моменты выше порога.";
      } else if (isAuto) {
        els.modeHintText.innerHTML = "<strong>Автопилот включён:</strong> программа сама подберёт моменты, субтитры и оформление — ничего настраивать не нужно.";
      } else {
        els.modeHintText.innerHTML = "<strong>Ручная студия:</strong> вы сами правите таймкоды, субтитры, шрифты, музыку и эффекты.";
      }
    }
    if (els.toggleManualStudioBtn) {
      els.toggleManualStudioBtn.textContent = isAuto ? "🛠 Ручная настройка →" : "← Вернуться в Автопилот";
    }
    syncAnalyzeBtnLabel();
  }

  function syncAnalyzeBtnLabel() {
    const autoCut = els.autoRenderToggle?.checked;
    const lbl = els.analyzeBtn.querySelector(".btn-label");
    if (!lbl) return;
    const cnt = parseInt(els.shortsCount?.value, 10) || 3;
    const cntLabel = cnt === 1 ? "1 готовый Short" : `${cnt} готовых Shorts`;
    if (state.sourceMode === "queue") {
      lbl.textContent = "🚀 Обработать все ссылки";
    } else if (state.autopilotMode) {
      lbl.textContent = state.sourceMode === "local" ? `✨ Сделать ${cntLabel}` : `✨ Сделать ${cntLabel}`;
    } else if (state.sourceMode === "local") {
      lbl.textContent = autoCut ? "🚀 Загрузить и собрать MP4" : "Открыть в редакторе";
    } else {
      lbl.textContent = autoCut ? "🚀 Найти и собрать MP4" : "Открыть в редакторе";
    }
  }

  els.shortsCount?.addEventListener("change", syncAnalyzeBtnLabel);

  els.autopilotStyleBar?.addEventListener("click", (e) => {
    const btn = e.target.closest(".auto-style-card");
    if (!btn) return;
    state.autopilotStyle = btn.dataset.autostyle || "auto";
    syncAutopilotModeUI();
    saveStudioPrefs();
  });

  els.autopilotModeToggle?.addEventListener("change", () => {
    state.autopilotMode = els.autopilotModeToggle.checked;
    syncAutopilotModeUI();
    saveStudioPrefs();
  });

  els.toggleManualStudioBtn?.addEventListener("click", () => {
    if (state.autopilotMode) {
      state.autopilotMode = false;
      syncAutopilotModeUI();
      saveStudioPrefs();
      if (state.autopilotData?.analysis) {
        populateWorkspace(state.autopilotData.analysis);
        els.workspace.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    } else {
      state.autopilotMode = true;
      syncAutopilotModeUI();
      saveStudioPrefs();
      if (state.autopilotData) {
        els.workspace.classList.add("hidden");
        els.autopilotGallery.classList.remove("hidden");
      }
    }
  });

  els.autoRenderToggle.addEventListener("change", () => {
    syncAnalyzeBtnLabel();
    saveStudioPrefs();
  });
  [els.targetDuration, els.shortsCount, els.analysisMode].forEach((sel) => {
    sel.addEventListener("change", saveStudioPrefs);
  });

  els.sourceModeTabs.addEventListener("click", (e) => {
    const btn = e.target.closest(".source-tab");
    if (!btn) return;
    state.sourceMode = btn.dataset.source;
    els.sourceModeTabs.querySelectorAll(".source-tab").forEach((b) => b.classList.toggle("active", b === btn));
    els.youtubeSourceRow.classList.toggle("hidden", state.sourceMode !== "youtube");
    els.localSourceRow.classList.toggle("hidden", state.sourceMode !== "local");
    els.queueSourceRow.classList.toggle("hidden", state.sourceMode !== "queue");
    syncAutopilotModeUI();
  });

  els.pickLocalFileBtn.addEventListener("click", () => els.localFileInput.click());
  els.localFileInput.addEventListener("change", () => {
    const f = els.localFileInput.files?.[0] || null;
    state.localFile = f;
    els.localFileName.textContent = f ? `${f.name} (${(f.size / (1024 * 1024)).toFixed(1)} МБ)` : "Файл не выбран";
  });

  els.nichePreset.addEventListener("change", () => {
    els.customPromptRow.classList.toggle("hidden", els.nichePreset.value !== "custom");
    saveStudioPrefs();
  });

  els.analyzeForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    showError(els.analyzeError, "");
    els.analyzeNotice.classList.add("hidden");

    if (state.sourceMode === "queue") {
      await startBatchUrlQueue();
      return;
    }

    if (state.autopilotMode) {
      await startAutopilotRun();
      return;
    }

    if (state.sourceMode === "local") {
      if (!state.localFile) {
        showError(els.analyzeError, "Выберите видеофайл с диска.");
        return;
      }
      els.analyzeBtn.disabled = true;
      els.analyzeSpinner.classList.remove("hidden");
      els.analyzeBtn.querySelector(".btn-label").textContent = "Загружаем...";
      try {
        const fd = new FormData();
        fd.append("file", state.localFile);
        fd.append("target_duration", String(parseInt(els.targetDuration.value, 10) || 55));
        fd.append("shorts_count", String(parseInt(els.shortsCount.value, 10) || 1));
        fd.append("mode", els.analysisMode.value);
        fd.append("pacing_mode", getPacingMode());
        fd.append("niche_preset", els.nichePreset.value || "general");
        if (els.customPromptInput.value.trim()) fd.append("custom_prompt", els.customPromptInput.value.trim());
        if (getSavedKey()) fd.append("gemini_api_key", getSavedKey());
        fd.append("gemini_model", getSavedModel());
        if (getSavedLocalLlmUrl()) fd.append("local_llm_url", getSavedLocalLlmUrl());
        if (getSavedLocalLlmModel()) fd.append("local_llm_model", getSavedLocalLlmModel());

        const resp = await fetch("/api/upload", { method: "POST", body: fd });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "Не удалось загрузить видеофайл.");
        populateWorkspace(data);
        if (els.autoRenderToggle.checked) {
          triggerAutoCutAfterAnalysis();
        }
      } catch (err) {
        showError(els.analyzeError, err.message || "Ошибка загрузки файла.");
      } finally {
        els.analyzeBtn.disabled = false;
        els.analyzeSpinner.classList.add("hidden");
        syncAnalyzeBtnLabel();
      }
      return;
    }

    const url = els.youtubeUrl.value.trim();
    if (!url) {
      showError(els.analyzeError, "Введите ссылку на видео с YouTube.");
      return;
    }

    els.analyzeBtn.disabled = true;
    els.analyzeSpinner.classList.remove("hidden");
    els.analyzeBtn.querySelector(".btn-label").textContent = "Анализируем...";

    try {
      const resp = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url,
          target_duration: parseInt(els.targetDuration.value, 10) || 55,
          shorts_count: parseInt(els.shortsCount.value, 10) || 1,
          niche_preset: els.nichePreset.value || "general",
          custom_prompt: els.customPromptInput.value.trim() || null,
          mode: els.analysisMode.value,
          pacing_mode: getPacingMode(),
          gemini_api_key: getSavedKey() || null,
          gemini_model: getSavedModel(),
          local_llm_url: getSavedLocalLlmUrl() || null,
          local_llm_model: getSavedLocalLlmModel() || null,
          cookies_browser: getSavedCookiesBrowser() || null,
          proxy_url: getSavedProxy() || null,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Не удалось проанализировать видео.");
      populateWorkspace(data);
      if (els.autoRenderToggle.checked) {
        triggerAutoCutAfterAnalysis();
      }
    } catch (err) {
      showError(els.analyzeError, err.message || "Ошибка при обращении к серверу.");
    } finally {
      state.isAutopilotSubmitting = false;
      els.analyzeBtn.disabled = false;
      els.analyzeSpinner.classList.add("hidden");
      syncAnalyzeBtnLabel();
    }
  });

  function triggerAutoCutAfterAnalysis() {
    if (!state.packs.length) return;
    if (state.packs.length > 1) {
      startBatchRender();
      els.batchQueueBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } else {
      startRender();
      els.renderProgressBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  // URL clear & one-click clipboard paste
  const syncUrlInlineBtns = () => {
    const hasVal = Boolean(els.youtubeUrl.value.trim());
    els.clearUrlBtn.classList.toggle("hidden", !hasVal);
    if (els.pasteUrlBtn) els.pasteUrlBtn.classList.toggle("hidden", hasVal);
  };
  els.youtubeUrl.addEventListener("input", syncUrlInlineBtns);
  els.clearUrlBtn.addEventListener("click", () => {
    els.youtubeUrl.value = "";
    syncUrlInlineBtns();
    els.youtubeUrl.focus();
  });
  els.pasteUrlBtn?.addEventListener("click", async () => {
    try {
      const txt = (await navigator.clipboard.readText()).trim();
      if (txt) {
        els.youtubeUrl.value = txt;
        syncUrlInlineBtns();
        showToast("✓ Ссылка вставлена из буфера");
      } else {
        els.youtubeUrl.focus();
        showToast("Буфер обмена пуст — вставьте через Ctrl+V", "info");
      }
    } catch (_) {
      els.youtubeUrl.focus();
      showToast("Нажмите Ctrl+V в поле ссылки", "info");
    }
  });

  // Add custom clip
  els.addClipBtn.addEventListener("click", () => {
    if (!state.analysis) return;
    const dur = state.analysis.video.duration;
    const ytCur = getYouTubeCurrentTime();
    const lastEnd = state.clips.length ? state.clips[state.clips.length - 1].end : 0;
    const start = ytCur !== null ? Math.min(ytCur, Math.max(0, dur - 8)) : Math.min(Math.max(0, lastEnd + 2), Math.max(0, dur - 10));
    const end = Math.min(dur, start + 12);
    state.clips.push({
      id: Math.random().toString(36).slice(2, 10),
      start: Math.round(start * 10) / 10,
      end: Math.round(end * 10) / 10,
      title: `Свой фрагмент #${state.clips.length + 1}`,
      reason: "Добавлен вручную",
      score: 90,
      excerpt: "",
      enabled: true,
    });
    renderClipsList();
    renderTimeline();
  });

  // Auto-trim to <= 58s final duration
  els.autoTrimBtn.addEventListener("click", () => {
    const enabled = state.clips.filter((c) => c.enabled);
    if (!enabled.length) return;
    const targetRaw = 58.0 * getEffectiveSpeed();
    const total = enabled.reduce((s, c) => s + (c.end - c.start), 0);
    if (total <= targetRaw) return;
    const ratio = targetRaw / total;
    enabled.forEach((c) => {
      const newLen = Math.max(3.0, Math.floor((c.end - c.start) * ratio * 10) / 10);
      c.end = Math.round((c.start + newLen) * 10) / 10;
    });
    renderClipsList();
    renderTimeline();
  });

  // ===== Render Controls =====
  els.shortTitleInput.addEventListener("input", updateLivePreview);

  els.aspectRatioGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.aspectRatio = btn.dataset.value;
    els.aspectRatioGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    els.cropModeGroup.classList.toggle("hidden", state.aspectRatio !== "9:16");
    els.satisfyingGroup.classList.toggle("hidden", state.aspectRatio !== "9:16");
    updateLivePreview();
    saveStudioPrefs();
  });

  els.cropModeButtons.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.cropMode = btn.dataset.value;
    els.cropModeButtons.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    updateLivePreview();
    saveStudioPrefs();
  });

  els.burnSubtitlesToggle.addEventListener("change", () => {
    state.burnSubtitles = els.burnSubtitlesToggle.checked;
    els.subtitleOptionsBox.classList.toggle("hidden", !state.burnSubtitles);
    updateLivePreview();
    saveStudioPrefs();
  });

  els.subtitleStyleGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.subtitleStyle = btn.dataset.value;
    els.subtitleStyleGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
    if (state.subtitleStyle === "hormozi" && state.subtitleFont === "Arial") {
      state.subtitleFont = "Impact";
      els.subtitleFontSelect.value = "Impact";
    }
    updateLivePreview();
    saveStudioPrefs();
  });

  els.subtitleFontSelect.addEventListener("change", () => {
    state.subtitleFont = els.subtitleFontSelect.value || "Arial";
    updateLivePreview();
    saveStudioPrefs();
  });

  els.subtitleAccentGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".swatch-btn");
    if (!btn) return;
    state.subtitleAccentColor = btn.dataset.color || "#FFE500";
    els.subtitleAccentGroup.querySelectorAll(".swatch-btn").forEach((b) => b.classList.toggle("active", b === btn));
    updateLivePreview();
    saveStudioPrefs();
  });

  els.subtitlePosGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.subtitlePosition = btn.dataset.value;
    els.subtitlePosGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
    updateLivePreview();
    saveStudioPrefs();
  });

  els.subtitleScaleGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.subtitleScale = btn.dataset.value;
    els.subtitleScaleGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
    updateLivePreview();
    saveStudioPrefs();
  });

  els.subtitleAnimCheck.addEventListener("change", () => {
    state.subtitleAnimation = els.subtitleAnimCheck.checked;
    updateLivePreview();
    saveStudioPrefs();
  });

  els.subtitleSmartHighlightCheck.addEventListener("change", () => {
    state.subtitleSmartHighlight = els.subtitleSmartHighlightCheck.checked;
    updateLivePreview();
    saveStudioPrefs();
  });

  els.subtitleAutoEmojiCheck.addEventListener("change", () => {
    state.subtitleAutoEmoji = els.subtitleAutoEmojiCheck.checked;
    updateLivePreview();
    saveStudioPrefs();
  });

  els.safeZoneGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".sz-chip");
    if (!btn) return;
    state.safeZoneMode = btn.dataset.sz || "off";
    els.safeZoneGroup.querySelectorAll(".sz-chip").forEach((b) => b.classList.toggle("active", b === btn));
    updateLivePreview();
    saveStudioPrefs();
  });

  els.removeSilenceToggle.addEventListener("change", () => {
    state.removeSilence = els.removeSilenceToggle.checked;
    els.silenceOptionsBox.classList.toggle("hidden", !state.removeSilence);
    saveStudioPrefs();
  });

  els.silencePresetGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.minSilenceSec = parseFloat(btn.dataset.sec) || 0.55;
    state.silenceThresholdDb = parseFloat(btn.dataset.db) || -32.0;
    els.silencePresetGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
    saveStudioPrefs();
  });

  els.partialDownloadCheck.addEventListener("change", () => {
    state.partialDownload = els.partialDownloadCheck.checked;
    saveStudioPrefs();
  });

  els.audioCrossfadeCheck.addEventListener("change", () => {
    state.audioCrossfade = els.audioCrossfadeCheck.checked;
    saveStudioPrefs();
  });

  els.gpuAutoCheck.addEventListener("change", () => {
    state.encoderMode = els.gpuAutoCheck.checked ? "auto" : "cpu";
    saveStudioPrefs();
  });

  // ===== Music & Watermark Assets =====
  function populateAssetSelects(musicFiles = [], wmFiles = []) {
    const prevM = els.musicFileSelect.value || state.musicFile;
    els.musicFileSelect.innerHTML = '<option value="">Без фоновой музыки</option>';
    musicFiles.forEach((f) => {
      const opt = document.createElement("option");
      opt.value = f;
      opt.textContent = f;
      els.musicFileSelect.appendChild(opt);
    });
    if (musicFiles.includes(prevM)) els.musicFileSelect.value = prevM;
    else state.musicFile = "";
    els.musicControlsRow.classList.toggle("hidden", !els.musicFileSelect.value);
    els.deleteMusicBtn.classList.toggle("hidden", !els.musicFileSelect.value);

    const prevW = els.watermarkFileSelect.value || state.watermarkFile;
    els.watermarkFileSelect.innerHTML = '<option value="">Без логотипа</option>';
    wmFiles.forEach((f) => {
      const opt = document.createElement("option");
      opt.value = f;
      opt.textContent = f;
      els.watermarkFileSelect.appendChild(opt);
    });
    if (wmFiles.includes(prevW)) els.watermarkFileSelect.value = prevW;
    else state.watermarkFile = "";
    els.watermarkControlsRow.classList.toggle("hidden", !els.watermarkFileSelect.value);
    els.deleteWatermarkBtn.classList.toggle("hidden", !els.watermarkFileSelect.value);
  }

  els.uploadMusicBtn.addEventListener("click", () => els.musicUploadInput.click());
  els.musicUploadInput.addEventListener("change", async () => {
    const file = els.musicUploadInput.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const resp = await fetch("/api/assets/music", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Ошибка загрузки музыки.");
      populateAssetSelects(data.music || [], [...els.watermarkFileSelect.options].map((o) => o.value).filter(Boolean));
      els.musicFileSelect.value = data.filename;
      state.musicFile = data.filename;
      els.musicControlsRow.classList.remove("hidden");
    } catch (err) {
      showError(els.renderError, err.message);
    } finally {
      els.musicUploadInput.value = "";
    }
  });

  els.musicFileSelect.addEventListener("change", () => {
    state.musicFile = els.musicFileSelect.value;
    els.musicControlsRow.classList.toggle("hidden", !state.musicFile);
    els.deleteMusicBtn.classList.toggle("hidden", !state.musicFile);
    saveStudioPrefs();
  });

  els.deleteMusicBtn.addEventListener("click", async () => {
    const name = els.musicFileSelect.value;
    if (!name) return;
    const resp = await fetch(`/api/assets/music/${encodeURIComponent(name)}`, { method: "DELETE" });
    if (resp.ok) {
      const data = await resp.json();
      state.musicFile = "";
      populateAssetSelects(data.music || [], [...els.watermarkFileSelect.options].map((o) => o.value).filter(Boolean));
      saveStudioPrefs();
    }
  });

  els.musicVolumeSlider.addEventListener("input", () => {
    state.musicVolumeDb = parseFloat(els.musicVolumeSlider.value) || -22;
    els.musicVolReadout.textContent = `${state.musicVolumeDb} дБ`;
    saveStudioPrefs();
  });

  els.musicDuckingCheck.addEventListener("change", () => {
    state.musicDucking = els.musicDuckingCheck.checked;
    saveStudioPrefs();
  });

  els.loudnormCheck.addEventListener("change", () => {
    state.loudnorm = els.loudnormCheck.checked;
    saveStudioPrefs();
  });

  els.uploadWatermarkBtn.addEventListener("click", () => els.watermarkUploadInput.click());
  els.watermarkUploadInput.addEventListener("change", async () => {
    const file = els.watermarkUploadInput.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const resp = await fetch("/api/assets/watermark", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Ошибка загрузки логотипа.");
      populateAssetSelects([...els.musicFileSelect.options].map((o) => o.value).filter(Boolean), data.watermarks || []);
      els.watermarkFileSelect.value = data.filename;
      state.watermarkFile = data.filename;
      els.watermarkControlsRow.classList.remove("hidden");
      updateLivePreview();
    } catch (err) {
      showError(els.renderError, err.message);
    } finally {
      els.watermarkUploadInput.value = "";
    }
  });

  els.watermarkFileSelect.addEventListener("change", () => {
    state.watermarkFile = els.watermarkFileSelect.value;
    els.watermarkControlsRow.classList.toggle("hidden", !state.watermarkFile);
    els.deleteWatermarkBtn.classList.toggle("hidden", !state.watermarkFile);
    updateLivePreview();
    saveStudioPrefs();
  });

  els.deleteWatermarkBtn.addEventListener("click", async () => {
    const name = els.watermarkFileSelect.value;
    if (!name) return;
    const resp = await fetch(`/api/assets/watermark/${encodeURIComponent(name)}`, { method: "DELETE" });
    if (resp.ok) {
      const data = await resp.json();
      state.watermarkFile = "";
      populateAssetSelects([...els.musicFileSelect.options].map((o) => o.value).filter(Boolean), data.watermarks || []);
      updateLivePreview();
      saveStudioPrefs();
    }
  });

  els.watermarkPosGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.watermarkPosition = btn.dataset.pos || "top_right";
    els.watermarkPosGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
    updateLivePreview();
    saveStudioPrefs();
  });

  els.wmOpacitySlider.addEventListener("input", () => {
    const pct = parseInt(els.wmOpacitySlider.value, 10) || 75;
    state.watermarkOpacity = pct / 100;
    els.wmOpacityReadout.textContent = `${pct}%`;
    updateLivePreview();
    saveStudioPrefs();
  });

  // ===== Ad break (own promo clip, placed by the engine) =====
  function syncAdPicker() {
    const on = Boolean(els.adFileSelect.value);
    els.deleteAdBtn.classList.toggle("hidden", !on);
    els.adPicker.classList.toggle("has-ad", on);
    els.adPicker.title = on
      ? `Реклама «${els.adFileSelect.value}»: программа сама найдёт лучший момент, остановит видео и покажет ролик поверх 30% кадра`
      : "Свой рекламный ролик. Программа сама выберет лучший момент: остановит видео и покажет рекламу поверх 30% кадра";
  }

  function populateAdSelect(files = []) {
    const prev = els.adFileSelect.value || state.adFile;
    els.adFileSelect.innerHTML = '<option value="">Без рекламы</option>';
    files.forEach((f) => {
      const opt = document.createElement("option");
      opt.value = f;
      opt.textContent = f;
      els.adFileSelect.appendChild(opt);
    });
    if (files.includes(prev)) {
      els.adFileSelect.value = prev;
      state.adFile = prev;
    } else {
      state.adFile = "";
    }
    syncAdPicker();
  }

  els.uploadAdBtn.addEventListener("click", () => els.adUploadInput.click());
  els.adUploadInput.addEventListener("change", async () => {
    const file = els.adUploadInput.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    els.uploadAdBtn.disabled = true;
    els.uploadAdBtn.textContent = "…";
    try {
      const resp = await fetch("/api/assets/ad", { method: "POST", body: fd });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.detail || "Не удалось загрузить рекламный ролик.");
      populateAdSelect(data.ads || []);
      els.adFileSelect.value = data.filename;
      state.adFile = data.filename;
      syncAdPicker();
      saveStudioPrefs();
      const secs = typeof data.duration === "number" ? ` (${data.duration.toFixed(1)} с)` : "";
      showToast(data.note || `Реклама «${data.filename}»${secs} будет вставлена в каждый ролик`, data.note ? "warn" : "ok");
    } catch (err) {
      showToast(err.message || "Не удалось загрузить рекламный ролик.", "error");
    } finally {
      els.uploadAdBtn.disabled = false;
      els.uploadAdBtn.textContent = "+";
      els.adUploadInput.value = "";
    }
  });

  els.adFileSelect.addEventListener("change", () => {
    state.adFile = els.adFileSelect.value;
    syncAdPicker();
    saveStudioPrefs();
  });

  els.deleteAdBtn.addEventListener("click", async () => {
    const name = els.adFileSelect.value;
    if (!name || !confirm(`Удалить рекламный ролик «${name}»?`)) return;
    const resp = await fetch(`/api/assets/ad/${encodeURIComponent(name)}`, { method: "DELETE" });
    if (resp.ok) {
      const data = await resp.json();
      state.adFile = "";
      els.adFileSelect.value = "";
      populateAdSelect(data.ads || []);
      saveStudioPrefs();
    }
  });

  function adMetaText(item) {
    if (!item) return "";
    if (typeof item.ad_at === "number") {
      const d = typeof item.ad_duration === "number" ? `, ${item.ad_duration.toFixed(1)} с` : "";
      return `📢 реклама на ${item.ad_at.toFixed(1)} с${d}`;
    }
    if (item.ad_note) return `⚠️ без рекламы: ${item.ad_note}`;
    return "";
  }

  function appendAdMeta(parent, item) {
    const txt = adMetaText(item);
    if (!txt) return;
    const row = document.createElement("div");
    row.className = `history-meta ad-meta${typeof item.ad_at === "number" ? "" : " warn"}`;
    row.textContent = txt;
    if (typeof item.ad_at === "number" && item.ad_note) row.title = `Почему здесь: ${item.ad_note}`;
    parent.appendChild(row);
  }

  function syncUniqUI() {
    const u = state.uniq;
    els.uniqPresetGroup.querySelectorAll(".chip-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.preset === u.preset);
    });
    const labels = { off: "Выкл", soft: "Мягкая", strong: "Сильная", custom: "Своя" };
    els.uniqSummaryBadge.textContent = labels[u.preset] || "Своя";
    els.uniqSummaryBadge.classList.toggle("badge-accent", u.enabled && u.preset !== "off");
    els.uniqDetailsBox.classList.toggle("hidden", u.preset === "off");

    els.uniqColor.checked = u.color_grade;
    els.uniqZoom.checked = u.zoom_crop;
    els.uniqKenBurns.checked = Boolean(u.ken_burns);
    els.uniqFlip.checked = u.mirror_flip;
    els.uniqPitch.checked = u.audio_pitch;
    els.uniqProgress.checked = u.progress_bar;
    els.uniqBanner.checked = u.top_hook_banner;
    els.uniqSfx.checked = u.sfx_transitions !== false;
    els.uniqLoop.checked = Boolean(u.seamless_loop);
    els.uniqMeta.checked = u.strip_metadata;
    els.hookBannerDurRow.classList.toggle("hidden", !u.top_hook_banner);
    const hdur = Number(u.hook_banner_duration) || 3;
    els.uniqHookDurGroup.querySelectorAll(".chip-btn").forEach((b) => {
      const targetD = parseFloat(b.dataset.hdur);
      b.classList.toggle("active", targetD <= 5 ? hdur <= 5 : hdur > 5);
    });

    els.uniqSpeedGroup.querySelectorAll(".chip-btn").forEach((b) => {
      b.classList.toggle("active", Math.abs(parseFloat(b.dataset.speed) - u.speed) < 0.005);
    });

    // Sync Satisfying Physics controls
    const satMode = u.satisfying_bg || "off";
    const satSplit = u.satisfying_split || "50_50";
    const satAudio = u.satisfying_audio !== false;
    const satDb = typeof u.satisfying_audio_db === "number" ? u.satisfying_audio_db : -18;
    const satInfo = SAT_MODE_INFO[satMode] || SAT_MODE_INFO.off;

    els.satSummaryBadge.textContent = satInfo.short;
    els.satSummaryBadge.classList.toggle("badge-accent", satMode !== "off");
    els.satisfyingModeGroup.querySelectorAll(".chip-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.sat === satMode);
    });
    els.satisfyingExtraBox.classList.toggle("hidden", satMode === "off");
    els.satModeHint.textContent = satInfo.hint || "";
    els.satisfyingSplitGroup.querySelectorAll(".chip-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.split === satSplit);
    });
    els.satisfyingAudioCheck.checked = satAudio;
    els.satisfyingAudioVolRow.classList.toggle("hidden", !satAudio);
    els.satisfyingAudioSlider.value = String(satDb);
    els.satisfyingAudioReadout.textContent = `${satDb} дБ`;

    if (state.analysis) updateDurationMeter();
    updateLivePreview();
    saveStudioPrefs();
  }

  els.uniqPresetGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    const preset = btn.dataset.preset;
    if (UNIQ_PRESETS[preset]) {
      state.uniq = {
        ...UNIQ_PRESETS[preset],
        satisfying_bg: state.uniq.satisfying_bg || "off",
        satisfying_split: state.uniq.satisfying_split || "50_50",
        satisfying_audio: state.uniq.satisfying_audio !== false,
        satisfying_audio_db: state.uniq.satisfying_audio_db ?? -18,
      };
    } else {
      state.uniq.enabled = true;
      state.uniq.preset = "custom";
    }
    syncUniqUI();
  });

  els.satisfyingModeGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.uniq.satisfying_bg = btn.dataset.sat || "off";
    state.satPreviewState = null;
    syncUniqUI();
  });

  els.satisfyingSplitGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.uniq.satisfying_split = btn.dataset.split || "50_50";
    syncUniqUI();
  });

  els.satisfyingAudioCheck.addEventListener("change", () => {
    state.uniq.satisfying_audio = els.satisfyingAudioCheck.checked;
    syncUniqUI();
  });

  els.satisfyingAudioSlider.addEventListener("input", () => {
    state.uniq.satisfying_audio_db = parseFloat(els.satisfyingAudioSlider.value) || -18;
    els.satisfyingAudioReadout.textContent = `${state.uniq.satisfying_audio_db} дБ`;
    saveStudioPrefs();
  });

  [
    [els.uniqColor, "color_grade"],
    [els.uniqZoom, "zoom_crop"],
    [els.uniqKenBurns, "ken_burns"],
    [els.uniqFlip, "mirror_flip"],
    [els.uniqPitch, "audio_pitch"],
    [els.uniqProgress, "progress_bar"],
    [els.uniqBanner, "top_hook_banner"],
    [els.uniqSfx, "sfx_transitions"],
    [els.uniqLoop, "seamless_loop"],
    [els.uniqMeta, "strip_metadata"],
  ].forEach(([el, key]) => {
    el.addEventListener("change", () => {
      state.uniq[key] = el.checked;
      state.uniq.enabled = true;
      state.uniq.preset = "custom";
      syncUniqUI();
    });
  });

  els.uniqHookDurGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.uniq.hook_banner_duration = parseFloat(btn.dataset.hdur) || 3.0;
    state.uniq.enabled = true;
    state.uniq.preset = "custom";
    syncUniqUI();
  });

  els.uniqSpeedGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.uniq.speed = parseFloat(btn.dataset.speed) || 1.0;
    state.uniq.enabled = true;
    state.uniq.preset = "custom";
    syncUniqUI();
  });

  syncUniqUI();

  // ===== Single Render & Per-Clip Direct Cut =====
  async function renderSingleClipDirectly(clip) {
    if (!state.analysis || !clip || clip.end <= clip.start + 0.3) return;
    showError(els.renderError, "");
    els.outputPreviewBox.classList.add("hidden");
    els.renderProgressBox.classList.remove("hidden");
    els.renderStageText.textContent = `Вырезаем фрагмент «${clip.title}»...`;
    els.renderPercentText.textContent = "2%";
    els.renderProgressFill.style.width = "2%";
    els.renderBtn.disabled = true;
    els.renderProgressBox.scrollIntoView({ behavior: "smooth", block: "nearest" });

    try {
      const resp = await fetch("/api/render", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url: state.analysis.video.url,
          video_id: state.analysis.video.video_id,
          video_title: state.analysis.video.title,
          source_type: state.analysis.video.source_type || "youtube",
          video_duration: state.analysis.video.duration,
          short_title: clip.title || els.shortTitleInput.value.trim() || state.analysis.short_title,
          clips: [{ start: clip.start, end: clip.end, title: clip.title }],
          aspect_ratio: state.aspectRatio,
          crop_mode: state.cropMode,
          burn_subtitles: state.burnSubtitles,
          subtitle_style: state.subtitleStyle,
          subtitle_position: state.subtitlePosition,
          subtitle_scale: state.subtitleScale,
          subtitle_font: state.subtitleFont,
          subtitle_accent_color: state.subtitleAccentColor,
          subtitle_animation: state.subtitleAnimation,
          subtitle_smart_highlight: state.subtitleSmartHighlight,
          subtitle_auto_emoji: state.subtitleAutoEmoji,
          remove_silence: state.removeSilence,
          silence_threshold_db: state.silenceThresholdDb,
          min_silence_sec: state.minSilenceSec,
          audio_crossfade: state.audioCrossfade,
          loudnorm: state.loudnorm,
          music_file: state.musicFile || null,
          music_volume_db: state.musicVolumeDb,
          music_ducking: state.musicDucking,
          watermark_file: state.watermarkFile || null,
          ad_file: state.adFile || null,
          watermark_position: state.watermarkPosition,
          watermark_opacity: state.watermarkOpacity,
          encoder_mode: state.encoderMode,
          partial_download: state.partialDownload,
          cookies_browser: getSavedCookiesBrowser() || null,
          proxy_url: getSavedProxy() || null,
          uniqualization: state.uniq,
          transcript: state.analysis.transcript || [],
        }),
      });
      const job = await resp.json();
      if (!resp.ok) throw new Error(job.detail || "Не удалось вырезать фрагмент.");
      state.activeJobId = job.job_id;
      pollJob(job.job_id);
    } catch (err) {
      els.renderProgressBox.classList.add("hidden");
      showError(els.renderError, err.message);
      updateDurationMeter();
    }
  }

  async function startRender() {
    if (!state.analysis) return;
    saveCurrentPackState();
    const selected = state.clips
      .filter((c) => c.enabled && c.end > c.start + 0.3)
      .map((c) => ({ start: c.start, end: c.end, title: c.title }));
    if (!selected.length) return;

    showError(els.renderError, "");
    els.outputPreviewBox.classList.add("hidden");
    els.renderProgressBox.classList.remove("hidden");
    els.renderStageText.textContent = "Запуск задачи...";
    els.renderPercentText.textContent = "2%";
    els.renderProgressFill.style.width = "2%";
    els.renderBtn.disabled = true;

    try {
      const resp = await fetch("/api/render", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url: state.analysis.video.url,
          video_id: state.analysis.video.video_id,
          video_title: state.analysis.video.title,
          source_type: state.analysis.video.source_type || "youtube",
          video_duration: state.analysis.video.duration,
          short_title: els.shortTitleInput.value.trim() || state.analysis.short_title,
          clips: selected,
          aspect_ratio: state.aspectRatio,
          crop_mode: state.cropMode,
          burn_subtitles: state.burnSubtitles,
          subtitle_style: state.subtitleStyle,
          subtitle_position: state.subtitlePosition,
          subtitle_scale: state.subtitleScale,
          subtitle_font: state.subtitleFont,
          subtitle_accent_color: state.subtitleAccentColor,
          subtitle_animation: state.subtitleAnimation,
          subtitle_smart_highlight: state.subtitleSmartHighlight,
          subtitle_auto_emoji: state.subtitleAutoEmoji,
          remove_silence: state.removeSilence,
          silence_threshold_db: state.silenceThresholdDb,
          min_silence_sec: state.minSilenceSec,
          audio_crossfade: state.audioCrossfade,
          loudnorm: state.loudnorm,
          music_file: state.musicFile || null,
          music_volume_db: state.musicVolumeDb,
          music_ducking: state.musicDucking,
          watermark_file: state.watermarkFile || null,
          ad_file: state.adFile || null,
          watermark_position: state.watermarkPosition,
          watermark_opacity: state.watermarkOpacity,
          encoder_mode: state.encoderMode,
          partial_download: state.partialDownload,
          cookies_browser: getSavedCookiesBrowser() || null,
          proxy_url: getSavedProxy() || null,
          description: els.publishDescInput.value.trim(),
          hashtags: els.publishTagsInput.value.split(/\s+/).filter(Boolean),
          pinned_comment: els.publishPinnedInput.value.trim(),
          viral_metrics: state.packs[state.activePackIndex]?.viral_metrics || null,
          uniqualization: state.uniq,
          transcript: state.analysis.transcript || [],
        }),
      });
      const job = await resp.json();
      if (!resp.ok) throw new Error(job.detail || "Не удалось запустить рендер.");
      state.activeJobId = job.job_id;
      pollJob(job.job_id);
    } catch (err) {
      els.renderProgressBox.classList.add("hidden");
      showError(els.renderError, err.message || "Ошибка запуска рендера.");
      updateDurationMeter();
    }
  }

  function pollJob(jobId) {
    if (state.pollTimer) clearInterval(state.pollTimer);
    try { sessionStorage.setItem(SESSION_ACTIVE_JOB, jobId); } catch (_) {}
    let netFails = 0;

    const check = async () => {
      try {
        const resp = await fetch(`/api/jobs/${jobId}`);
        if (!resp.ok) {
          if (resp.status === 404 || resp.status >= 500) {
            clearInterval(state.pollTimer);
            state.pollTimer = null;
            try { sessionStorage.removeItem(SESSION_ACTIVE_JOB); } catch (_) {}
            els.renderProgressBox.classList.add("hidden");
            showError(els.renderError, resp.status === 404 ? "Задача прервана (перезапуск сервера). Нажмите «Собрать видео» ещё раз." : `Ошибка сервера (HTTP ${resp.status}).`);
            updateDurationMeter();
          }
          return;
        }
        netFails = 0;
        const job = await resp.json();

        els.renderProgressBox.classList.remove("hidden");
        els.renderStageText.textContent = job.stage || "Обработка...";
        els.renderPercentText.textContent = `${job.progress || 0}%`;
        els.renderProgressFill.style.width = `${job.progress || 0}%`;

        if (job.status === "done") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          try { sessionStorage.removeItem(SESSION_ACTIVE_JOB); } catch (_) {}
          showRenderedVideo(job);
          loadHistory();
          refreshCacheStats();
          updateDurationMeter();
        } else if (job.status === "error" || job.status === "cancelled") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          try { sessionStorage.removeItem(SESSION_ACTIVE_JOB); } catch (_) {}
          els.renderProgressBox.classList.add("hidden");
          if (job.status === "cancelled") {
            showToast("⏹ Рендер остановлен", "info");
          } else {
            showError(els.renderError, job.error || "Ошибка при сборке видео.");
          }
          updateDurationMeter();
        }
      } catch (_) {
        netFails++;
        if (netFails >= 4) {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          try { sessionStorage.removeItem(SESSION_ACTIVE_JOB); } catch (_) {}
          els.renderProgressBox.classList.add("hidden");
          showError(els.renderError, "Потеряна связь с локальным сервером ClipPulse. Проверьте, запущен ли сервер.");
          updateDurationMeter();
        }
      }
    };

    check();
    state.pollTimer = setInterval(check, 900);
  }

  els.cancelRenderBtn?.addEventListener("click", async () => {
    if (!state.activeJobId) return;
    try {
      await fetch(`/api/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, { method: "POST" });
      showToast("⏹ Останавливаем рендер...", "info");
    } catch (_) {}
  });

  // ===== Quick 1-Click Inline Card Rebuild (Physics / Hook Title / Subtitle Style) =====
  function attachQuickRebuildControl(item, extrasContainer, cardBody, onRebuilt) {
    if (!item.job_id || item.can_rebuild === false) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "extra-pill-btn";
    btn.textContent = "🔄 Пересобрать";
    btn.title = "Быстро поменять заголовок-хук, физику снизу или стиль субтитров за 5–10 сек";
    extrasContainer.appendChild(btn);

    let panel = null;
    btn.addEventListener("click", () => {
      if (panel) {
        panel.remove();
        panel = null;
        return;
      }
      panel = document.createElement("div");
      panel.className = "quick-rebuild-panel";

      const titleInp = document.createElement("input");
      titleInp.type = "text";
      titleInp.value = item.short_title || "";
      titleInp.placeholder = "Новый заголовок-хук...";

      const row = document.createElement("div");
      row.className = "quick-rebuild-row";

      const satSel = document.createElement("select");
      const satOpts = [
        ["", "Физика: оставить"],
        ["off", "Без физики"],
        ["random", "🎲 Случайная"],
        ["rings", "1. Кольца"],
        ["multiply", "2. Размножение"],
        ["gap", "3. Просвет"],
        ["grow", "4. Рост шара"],
        ["traps", "5. Ловушки"],
        ["spikes", "6. Шипы"],
        ["race", "7. Гонка x1–x4"],
        ["plinko", "8. Плинко"],
        ["battle", "9. Битва цветов"],
      ];
      satOpts.forEach(([v, lbl]) => {
        const o = document.createElement("option");
        o.value = v;
        o.textContent = lbl;
        if (v && v === item.satisfying_mode) o.selected = true;
        satSel.appendChild(o);
      });

      const subSel = document.createElement("select");
      [
        ["", "Субтитры: оставить"],
        ["hormozi", "🔥 Hormozi Pop"],
        ["karaoke", "Караоке"],
        ["neon_box", "Неон-бокс"],
        ["classic", "Классика"],
      ].forEach(([v, lbl]) => {
        const o = document.createElement("option");
        o.value = v;
        o.textContent = lbl;
        subSel.appendChild(o);
      });
      row.append(satSel, subSel);

      const foot = document.createElement("div");
      foot.className = "quick-rebuild-footer";
      const stSpan = document.createElement("span");
      stSpan.className = "quick-rebuild-status";
      stSpan.textContent = "Из кэша (~6–12 сек)";

      const goBtn = document.createElement("button");
      goBtn.type = "button";
      goBtn.className = "btn btn-sm btn-primary";
      goBtn.textContent = "⚡ Применить";

      goBtn.addEventListener("click", async () => {
        goBtn.disabled = true;
        stSpan.textContent = "Запуск пересборки...";
        try {
          const payload = {};
          if (titleInp.value.trim()) payload.short_title = titleInp.value.trim();
          if (satSel.value) payload.satisfying_bg = satSel.value;
          if (subSel.value) payload.subtitle_style = subSel.value;
          const resp = await fetch(`/api/jobs/${encodeURIComponent(item.job_id)}/rebuild`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          const newJob = await resp.json();
          if (!resp.ok) throw new Error(newJob.detail || "Не удалось пересобрать.");

          const poll = setInterval(async () => {
            try {
              const jr = await fetch(`/api/jobs/${encodeURIComponent(newJob.job_id)}`);
              if (!jr.ok) return;
              const jd = await jr.json();
              stSpan.textContent = `${jd.progress || 0}% • ${jd.stage || "Сборка..."}`;
              if (jd.status === "done") {
                clearInterval(poll);
                showToast("✓ Ролик пересобран!");
                if (panel) { panel.remove(); panel = null; }
                loadHistory();
                if (typeof onRebuilt === "function") onRebuilt(jd);
              } else if (jd.status === "error" || jd.status === "cancelled") {
                clearInterval(poll);
                stSpan.textContent = jd.error || "Ошибка";
                goBtn.disabled = false;
              }
            } catch (_) {}
          }, 900);
        } catch (err) {
          stSpan.textContent = err.message || "Ошибка";
          goBtn.disabled = false;
        }
      });

      foot.append(stSpan, goBtn);
      panel.append(titleInp, row, foot);
      cardBody.appendChild(panel);
    });
  }

  // ===== Batch Render =====
  async function startBatchRender() {
    if (!state.analysis || !state.packs.length) return;
    saveCurrentPackState();

    const items = state.packs
      .map((pack, idx) => ({
        pack_id: pack.pack_id,
        short_title: pack.short_title || `Шорт #${idx + 1}`,
        description: pack.description || "",
        hashtags: pack.hashtags || [],
        pinned_comment: pack.pinned_comment || "",
        title_variants: pack.title_variants || [],
        viral_metrics: pack.viral_metrics || null,
        clips: (pack.clips || [])
          .filter((c) => c.enabled !== false && c.end > c.start + 0.3)
          .map((c) => ({ start: c.start, end: c.end, title: c.title })),
      }))
      .filter((it) => it.clips.length > 0);

    if (!items.length) return;

    showError(els.renderError, "");
    els.batchQueueBox.classList.remove("hidden");
    els.downloadBatchZipBtn.classList.add("hidden");
    els.batchRenderBtn.disabled = true;
    els.renderBatchPanelBtn.disabled = true;

    try {
      const resp = await fetch("/api/render/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url: state.analysis.video.url,
          video_id: state.analysis.video.video_id,
          video_title: state.analysis.video.title,
          source_type: state.analysis.video.source_type || "youtube",
          video_duration: state.analysis.video.duration,
          items,
          aspect_ratio: state.aspectRatio,
          crop_mode: state.cropMode,
          burn_subtitles: state.burnSubtitles,
          subtitle_style: state.subtitleStyle,
          subtitle_position: state.subtitlePosition,
          subtitle_scale: state.subtitleScale,
          subtitle_font: state.subtitleFont,
          subtitle_accent_color: state.subtitleAccentColor,
          subtitle_animation: state.subtitleAnimation,
          subtitle_smart_highlight: state.subtitleSmartHighlight,
          subtitle_auto_emoji: state.subtitleAutoEmoji,
          remove_silence: state.removeSilence,
          silence_threshold_db: state.silenceThresholdDb,
          min_silence_sec: state.minSilenceSec,
          audio_crossfade: state.audioCrossfade,
          loudnorm: state.loudnorm,
          music_file: state.musicFile || null,
          music_volume_db: state.musicVolumeDb,
          music_ducking: state.musicDucking,
          watermark_file: state.watermarkFile || null,
          ad_file: state.adFile || null,
          watermark_position: state.watermarkPosition,
          watermark_opacity: state.watermarkOpacity,
          encoder_mode: state.encoderMode,
          partial_download: state.partialDownload,
          cookies_browser: getSavedCookiesBrowser() || null,
          proxy_url: getSavedProxy() || null,
          uniqualization: state.uniq,
          transcript: state.analysis.transcript || [],
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Не удалось запустить пакетную сборку.");
      state.batchJobs = data.jobs || [];
      renderBatchQueue();
      pollBatchJobs();
    } catch (err) {
      showError(els.renderError, err.message);
      els.batchRenderBtn.disabled = false;
      els.renderBatchPanelBtn.disabled = false;
    }
  }

  function renderBatchQueue() {
    const doneCount = state.batchJobs.filter((j) => j.status === "done").length;
    els.batchQueueSummary.textContent = `${doneCount} / ${state.batchJobs.length} готово`;
    els.batchJobsList.innerHTML = "";

    state.batchJobs.forEach((job, idx) => {
      const row = document.createElement("div");
      row.className = "batch-job-row";

      const top = document.createElement("div");
      top.className = "batch-job-top";
      const scHtml = job.viral_metrics
        ? `<span class="batch-score-pill">${job.viral_metrics.overall_score}/100 • ${job.viral_metrics.viral_probability}%</span>`
        : "";
      top.innerHTML = `<span class="batch-job-title">#${idx + 1} ${escapeHtml(job.short_title || "Шорт")}</span>${scHtml}<strong>${job.progress || 0}%</strong>`;

      const track = document.createElement("div");
      track.className = "progress-track";
      track.innerHTML = `<div class="progress-fill" style="width:${job.progress || 0}%"></div>`;

      const stage = document.createElement("div");
      stage.className = "batch-job-stage";
      stage.textContent = job.status === "error" ? `Ошибка: ${job.error || "сбой"}` : job.stage || "";

      row.append(top, track, stage);

      if (job.status === "done" && job.output_url) {
        const actions = document.createElement("div");
        actions.className = "batch-job-actions";

        const watchBtn = document.createElement("button");
        watchBtn.type = "button";
        watchBtn.className = "btn btn-sm btn-ghost";
        watchBtn.textContent = "▶ Смотреть";
        watchBtn.addEventListener("click", () => showRenderedVideo(job));

        const dl = document.createElement("a");
        dl.className = "btn btn-sm btn-secondary";
        dl.href = `${job.output_url}?download=1`;
        dl.setAttribute("download", job.download_filename || `short_${job.job_id}.mp4`);
        dl.textContent = "Скачать MP4";

        actions.append(watchBtn, dl);
        row.appendChild(actions);
      }

      els.batchJobsList.appendChild(row);
    });
  }

  function pollBatchJobs() {
    if (state.batchPollTimer) clearInterval(state.batchPollTimer);
    let netFails = 0;

    const tick = async () => {
      let pending = 0;
      let anyOk = false;
      for (let i = 0; i < state.batchJobs.length; i++) {
        const cur = state.batchJobs[i];
        if (cur.status === "done" || cur.status === "error") continue;
        pending++;
        try {
          const r = await fetch(`/api/jobs/${cur.job_id}`);
          if (r.ok) {
            state.batchJobs[i] = await r.json();
            anyOk = true;
          } else if (r.status === 404) {
            state.batchJobs[i] = { ...cur, status: "error", stage: "Сессия прервана", error: "Задача не найдена (сервер перезапущен)" };
            anyOk = true;
          }
        } catch (_) {}
      }

      if (pending > 0 && !anyOk) {
        netFails++;
        if (netFails >= 5) {
          clearInterval(state.batchPollTimer);
          state.batchPollTimer = null;
          els.batchRenderBtn.disabled = false;
          els.renderBatchPanelBtn.disabled = false;
          showError(els.renderError, "Потеряна связь с сервером ClipPulse во время пакетного рендера.");
          return;
        }
      } else {
        netFails = 0;
      }

      renderBatchQueue();
      const doneCount = state.batchJobs.filter((j) => j.status === "done").length;
      els.downloadBatchZipBtn.classList.toggle("hidden", doneCount === 0);
      const stillRunning = state.batchJobs.some((j) => j.status !== "done" && j.status !== "error");
      if (!stillRunning || pending === 0) {
        clearInterval(state.batchPollTimer);
        state.batchPollTimer = null;
        els.batchRenderBtn.disabled = false;
        els.renderBatchPanelBtn.disabled = false;
        loadHistory();
        refreshCacheStats();
        const firstDone = state.batchJobs.find((j) => j.status === "done");
        if (firstDone) showRenderedVideo(firstDone);
      }
    };

    tick();
    state.batchPollTimer = setInterval(tick, 1200);
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function showRenderedVideo(job) {
    state.shownOutputJob = job;
    els.renderProgressBox.classList.add("hidden");
    els.outputPreviewBox.classList.remove("hidden");

    const isVert = job.aspect_ratio === "9:16";
    els.playerFrame.classList.toggle("vertical", isVert);
    els.playerFrame.classList.toggle("horizontal", !isVert);

    const durLabel = job.duration ? `${job.duration.toFixed(1)} сек` : "";
    const subLabel = job.burn_subtitles ? "• субтитры" : "";
    const satLabel = job.satisfying_mode ? `• 🎮 ${SAT_MODE_INFO[job.satisfying_mode]?.short || job.satisfying_mode}` : "";
    const uniqLabel = job.uniqualized ? "• уникализация" : "";
    const adLabel = adMetaText(job) ? `• ${adMetaText(job)}` : "";
    els.outputMeta.textContent = `${job.aspect_ratio} • ${durLabel} ${subLabel} ${satLabel} ${uniqLabel} ${adLabel}`.replace(/\s+/g, " ").trim();
    els.outputMeta.title = typeof job.ad_at === "number" && job.ad_note ? `Реклама: ${job.ad_note}` : "";

    if (job.viral_metrics) {
      const vm = job.viral_metrics;
      els.outputViralBadge.textContent = `${vm.overall_score}/100 • ${vm.viral_probability}%`;
      els.outputViralBadge.className = `grade-pill grade-${vm.grade || "A"}`;
    } else {
      els.outputViralBadge.classList.add("hidden");
    }

    els.outputVideo.src = `${job.output_url}?t=${Date.now()}`;
    els.downloadLink.href = `${job.output_url}?download=1`;
    els.downloadLink.setAttribute("download", job.download_filename || `short_${job.job_id}.mp4`);

    const hasCover = Boolean(job.cover_url);
    const hasSrt = Boolean(job.srt_url);
    els.outputExtrasRow.classList.toggle("hidden", !hasCover && !hasSrt);
    els.outputCoverThumb.classList.toggle("hidden", !hasCover);
    els.downloadCoverLink.classList.toggle("hidden", !hasCover);
    if (hasCover) {
      els.outputCoverThumb.src = `${job.cover_url}?t=${Date.now()}`;
      els.downloadCoverLink.href = `${job.cover_url}?download=1`;
    }
    els.downloadSrtLink.classList.toggle("hidden", !hasSrt);
    if (hasSrt) {
      els.downloadSrtLink.href = `${job.srt_url}?download=1`;
    }
  }

  els.captureCoverFrameBtn.addEventListener("click", async () => {
    const job = state.shownOutputJob;
    if (!job || !job.job_id) return;
    const frameTime = Math.max(0, Number(els.outputVideo.currentTime) || 0.5);
    const oldTxt = els.captureCoverFrameBtn.textContent;
    els.captureCoverFrameBtn.disabled = true;
    els.captureCoverFrameBtn.textContent = "Обновляем обложку...";
    try {
      const resp = await fetch(`/api/jobs/${job.job_id}/cover`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          frame_time: frameTime,
          title: job.short_title || els.shortTitleInput.value.trim(),
          subtitle_font: state.subtitleFont,
          subtitle_accent_color: state.subtitleAccentColor,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Не удалось обновить обложку.");
      job.cover_url = data.cover_url;
      els.outputExtrasRow.classList.remove("hidden");
      els.outputCoverThumb.classList.remove("hidden");
      els.downloadCoverLink.classList.remove("hidden");
      els.outputCoverThumb.src = `${data.cover_url}?t=${Date.now()}`;
      els.downloadCoverLink.href = `${data.cover_url}?download=1`;
      loadHistory();
    } catch (err) {
      showError(els.renderError, err.message);
    } finally {
      els.captureCoverFrameBtn.disabled = false;
      els.captureCoverFrameBtn.textContent = oldTxt;
    }
  });

  els.renderBtn.addEventListener("click", startRender);
  els.batchRenderBtn.addEventListener("click", startBatchRender);
  els.renderBatchPanelBtn.addEventListener("click", startBatchRender);

  async function downloadJobsZip(jobIds, archiveName = "clippulse_shorts") {
    if (!jobIds.length) return;
    try {
      const resp = await fetch("/api/export/zip", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_ids: jobIds, archive_name: archiveName }),
      });
      if (!resp.ok) throw new Error("Не удалось собрать ZIP архив.");
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${archiveName}.zip`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      showError(els.renderError, err.message);
    }
  }

  els.downloadBatchZipBtn.addEventListener("click", () => {
    const doneIds = state.batchJobs.filter((j) => j.status === "done").map((j) => j.job_id);
    downloadJobsZip(doneIds, state.analysis?.video?.title?.slice(0, 35) || "clippulse_batch");
  });

  els.exportHistoryZipBtn.addEventListener("click", () => {
    const ids = state.historyItems.map((it) => it.job_id);
    downloadJobsZip(ids, "clippulse_all_shorts");
  });

  function renderHistoryGrid() {
    const sortBy = els.historySortSelect?.value || "date";
    const items = [...state.historyItems];
    if (sortBy === "score") {
      items.sort((a, b) => (b.viral_metrics?.overall_score || 0) - (a.viral_metrics?.overall_score || 0));
    }

    els.historyCount.textContent = pluralRu(items.length, "ролик", "ролика", "роликов");
    els.exportHistoryZipBtn.classList.toggle("hidden", items.length === 0);
    els.pruneOldOutputsBtn?.classList.toggle("hidden", items.length <= 5);
    els.historyEmpty.classList.toggle("hidden", items.length > 0);
    els.historyGrid.innerHTML = "";

    items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "history-card";

      const wrap = document.createElement("div");
      wrap.className = `history-video-wrap${item.aspect_ratio === "16:9" ? " is-horizontal" : ""}`;
      const video = document.createElement("video");
      video.src = item.output_url;
      if (item.cover_url) video.poster = item.cover_url;
      video.controls = true;
      video.preload = "metadata";
      wrap.appendChild(video);

      const vm = item.viral_metrics;
      if (vm) {
        const sc = Math.round(vm.overall_score || 0);
        const tier = sc >= 80 ? "tier-high" : sc >= 65 ? "tier-mid" : "tier-low";
        const badge = document.createElement("div");
        badge.className = `history-score-badge ${tier}`;
        badge.textContent = formatScoreBadgeText(sc);
        badge.title = `${vm.verdict || ""} (шанс залёта ${vm.viral_probability || sc}%)`;
        wrap.appendChild(badge);
      }

      const body = document.createElement("div");
      body.className = "history-body";

      const title = document.createElement("div");
      title.className = "history-title";
      title.textContent = item.short_title || item.video_title || "Короткое видео";

      body.appendChild(title);

      if (vm) {
        const vline = document.createElement("div");
        vline.className = "history-viral-line";
        vline.textContent = `Шанс залёта: ${vm.viral_probability}% • ${vm.verdict}`;
        body.appendChild(vline);

        const mini = document.createElement("div");
        mini.className = "history-mini-metrics";
        mini.innerHTML =
          `<span class="hm-pill">Хук ${vm.hook_score}</span>` +
          `<span class="hm-pill">Интерес ${vm.interest_score}</span>` +
          `<span class="hm-pill">Вовлеч. ${vm.engagement_score}</span>` +
          `<span class="hm-pill">Удерж. ${vm.retention_score}</span>`;
        body.appendChild(mini);
      }

      const meta = document.createElement("div");
      meta.className = "history-meta";
      const durTxt = item.duration ? `${item.duration.toFixed(1)} сек` : "";
      const extra = [
        item.burn_subtitles ? "субтитры" : "",
        item.satisfying_mode ? `🎮 ${SAT_MODE_INFO[item.satisfying_mode]?.short || item.satisfying_mode}` : "",
        item.uniqualized ? "уникализация" : "",
        adMetaText(item),
      ].filter(Boolean).join(" • ");
      meta.textContent = `${item.aspect_ratio} • ${durTxt}${extra ? " • " + extra : ""}`;

      const actions = document.createElement("div");
      actions.className = "history-actions";

      const dl = document.createElement("a");
      dl.className = "btn btn-sm btn-primary btn-dl-main";
      dl.href = `${item.output_url}?download=1`;
      dl.setAttribute("download", item.download_filename || `short_${item.job_id}.mp4`);
      dl.textContent = "⬇ Скачать MP4";
      actions.append(dl);

      if (item.description || (item.hashtags && item.hashtags.length) || item.pinned_comment) {
        const copyPub = document.createElement("button");
        copyPub.type = "button";
        copyPub.className = "btn btn-sm btn-secondary";
        copyPub.title = "Скопировать заголовок, описание, хэштеги и закреплённый комментарий";
        copyPub.textContent = "📋 Текст";
        copyPub.addEventListener("click", () => copyPublishBundle(item, copyPub));
        actions.append(copyPub);
      }

      const extras = document.createElement("div");
      extras.className = "card-extra-actions";
      if (item.cover_url) {
        const cov = document.createElement("a");
        cov.className = "extra-pill-btn";
        cov.href = `${item.cover_url}?download=1`;
        cov.textContent = "🖼 Обложка";
        extras.append(cov);
      }
      if (item.srt_url) {
        const srtA = document.createElement("a");
        srtA.className = "extra-pill-btn";
        srtA.href = `${item.srt_url}?download=1`;
        srtA.textContent = "📄 Субтитры";
        extras.append(srtA);
      }
      const del = document.createElement("button");
      del.type = "button";
      del.className = "extra-pill-btn extra-pill-danger";
      del.textContent = "🗑 Удалить";
      del.addEventListener("click", async () => {
        await fetch(`/api/history/${item.job_id}`, { method: "DELETE" });
        showToast("Ролик удалён", "info");
        loadHistory();
      });
      attachQuickRebuildControl(item, extras, body);
      extras.append(del);

      body.append(meta, actions, extras);
      card.append(wrap, body);
      els.historyGrid.appendChild(card);
    });
  }

  els.historySortSelect.addEventListener("change", renderHistoryGrid);

  // ===== History =====
  async function loadHistory() {
    try {
      const resp = await fetch("/api/history");
      if (!resp.ok) return;
      state.historyItems = await resp.json();
      renderHistoryGrid();
    } catch (_) {}
  }

  // ===== Settings Modal =====
  function syncCookiesFileUI() {
    els.cookiesFileStatus.textContent = state.hasCookiesFile ? "cookies.txt загружен ✓" : "cookies.txt не загружен";
    els.deleteCookiesBtn.classList.toggle("hidden", !state.hasCookiesFile);
  }

  async function probeLocalLlmModels(customUrl) {
    const urlVal = (customUrl !== undefined ? customUrl : els.localLlmUrlInput?.value || "").trim();
    if (els.localLlmStatus) els.localLlmStatus.textContent = "Поиск запущенного Ollama / LM Studio...";
    try {
      const qs = urlVal ? `?url=${encodeURIComponent(urlVal)}` : "";
      const resp = await fetch(`/api/llm/local/status${qs}`);
      if (!resp.ok) throw new Error("Ошибка проверки");
      const data = await resp.json();
      if (data.available && Array.isArray(data.models) && data.models.length) {
        if (els.localLlmUrlInput && data.url) els.localLlmUrlInput.value = data.url;
        if (els.localLlmModelSelect) {
          const prev = getSavedLocalLlmModel();
          els.localLlmModelSelect.innerHTML = '<option value="">Автовыбор первой модели</option>';
          data.models.forEach((m) => {
            const opt = document.createElement("option");
            opt.value = m;
            opt.textContent = m;
            if (m === prev) opt.selected = true;
            els.localLlmModelSelect.appendChild(opt);
          });
          if (!prev && data.models[0]) els.localLlmModelSelect.value = data.models[0];
        }
        if (els.localLlmStatus) {
          els.localLlmStatus.textContent = `✓ Подключено (${data.provider}): найдено ${data.models.length} мод. — полностью бесплатно!`;
        }
        showToast(`✓ Локальный ИИ найден (${data.models[0]})`);
      } else {
        if (els.localLlmStatus) {
          els.localLlmStatus.textContent = "Сервер не найден. Запустите Ollama или LM Studio и нажмите «Найти модели» ещё раз.";
        }
      }
    } catch (_) {
      if (els.localLlmStatus) els.localLlmStatus.textContent = "Не удалось подключиться к локальному ИИ.";
    }
  }

  function openSettings() {
    els.geminiKeyInput.value = getSavedKey();
    els.geminiModelSelect.value = getSavedModel();
    if (els.localLlmUrlInput) els.localLlmUrlInput.value = getSavedLocalLlmUrl();
    if (els.localLlmModelCustom) els.localLlmModelCustom.value = getSavedLocalLlmModel();
    els.cookiesBrowserSelect.value = getSavedCookiesBrowser();
    els.proxyUrlInput.value = getSavedProxy();
    els.geminiKeyInput.type = "password";
    els.toggleKeyVisibility.textContent = "Показать";
    syncCookiesFileUI();
    refreshCacheStats();
    els.settingsModal.classList.remove("hidden");
  }

  els.presetOllamaBtn?.addEventListener("click", () => {
    els.localLlmUrlInput.value = "http://127.0.0.1:11434/v1";
    probeLocalLlmModels("http://127.0.0.1:11434/v1");
  });
  els.presetLmStudioBtn?.addEventListener("click", () => {
    els.localLlmUrlInput.value = "http://127.0.0.1:1234/v1";
    probeLocalLlmModels("http://127.0.0.1:1234/v1");
  });
  els.presetLocalLlmOffBtn?.addEventListener("click", () => {
    els.localLlmUrlInput.value = "";
    if (els.localLlmModelSelect) els.localLlmModelSelect.value = "";
    if (els.localLlmModelCustom) els.localLlmModelCustom.value = "";
    if (els.localLlmStatus) els.localLlmStatus.textContent = "Локальный ИИ отключён.";
  });
  els.probeLocalLlmBtn?.addEventListener("click", () => probeLocalLlmModels());
  els.localLlmModelSelect?.addEventListener("change", () => {
    if (els.localLlmModelSelect.value && els.localLlmModelCustom) {
      els.localLlmModelCustom.value = els.localLlmModelSelect.value;
    }
  });

  function closeSettings() {
    els.settingsModal.classList.add("hidden");
  }

  els.openSettingsBtn.addEventListener("click", openSettings);
  els.closeSettingsBtn.addEventListener("click", closeSettings);
  els.settingsModal.addEventListener("click", (e) => {
    if (e.target === els.settingsModal) closeSettings();
  });

  els.toggleKeyVisibility.addEventListener("click", () => {
    const isPass = els.geminiKeyInput.type === "password";
    els.geminiKeyInput.type = isPass ? "text" : "password";
    els.toggleKeyVisibility.textContent = isPass ? "Скрыть" : "Показать";
  });

  els.clearKeyBtn.addEventListener("click", () => {
    localStorage.removeItem(STORAGE_KEY);
    els.geminiKeyInput.value = "";
    refreshAiStatusPill();
    closeSettings();
  });

  els.uploadCookiesBtn.addEventListener("click", () => els.cookiesFileInput.click());
  els.cookiesFileInput.addEventListener("change", async () => {
    const f = els.cookiesFileInput.files?.[0];
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    try {
      const resp = await fetch("/api/settings/cookies", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Ошибка загрузки cookies.txt");
      state.hasCookiesFile = Boolean(data.has_cookies_file);
      syncCookiesFileUI();
    } catch (err) {
      els.cookiesFileStatus.textContent = err.message;
    } finally {
      els.cookiesFileInput.value = "";
    }
  });

  els.deleteCookiesBtn.addEventListener("click", async () => {
    await fetch("/api/settings/cookies", { method: "DELETE" });
    state.hasCookiesFile = false;
    syncCookiesFileUI();
  });

  els.saveSettingsBtn.addEventListener("click", () => {
    const key = els.geminiKeyInput.value.trim();
    if (key) localStorage.setItem(STORAGE_KEY, key);
    else localStorage.removeItem(STORAGE_KEY);
    localStorage.setItem(STORAGE_MODEL, els.geminiModelSelect.value || DEFAULT_MODEL);
    const llmUrl = (els.localLlmUrlInput?.value || "").trim();
    const llmModel = (els.localLlmModelCustom?.value || els.localLlmModelSelect?.value || "").trim();
    if (llmUrl) localStorage.setItem(STORAGE_LOCAL_LLM_URL, llmUrl);
    else localStorage.removeItem(STORAGE_LOCAL_LLM_URL);
    if (llmModel) localStorage.setItem(STORAGE_LOCAL_LLM_MODEL, llmModel);
    else localStorage.removeItem(STORAGE_LOCAL_LLM_MODEL);
    localStorage.setItem(STORAGE_COOKIES_BROWSER, els.cookiesBrowserSelect.value || "");
    localStorage.setItem(STORAGE_PROXY, els.proxyUrlInput.value.trim());
    refreshAiStatusPill();
    showToast("✓ Настройки сохранены");
    closeSettings();
  });

  // ===== Channel Profiles (1-Click Presets) =====
  function collectCurrentProfileSettings() {
    return {
      aspectRatio: state.aspectRatio,
      cropMode: state.cropMode,
      burnSubtitles: state.burnSubtitles,
      subtitleStyle: state.subtitleStyle,
      subtitleFont: state.subtitleFont,
      subtitleAccentColor: state.subtitleAccentColor,
      subtitlePosition: state.subtitlePosition,
      subtitleScale: state.subtitleScale,
      subtitleAnimation: state.subtitleAnimation,
      subtitleSmartHighlight: state.subtitleSmartHighlight,
      subtitleAutoEmoji: state.subtitleAutoEmoji,
      removeSilence: state.removeSilence,
      minSilenceSec: state.minSilenceSec,
      silenceThresholdDb: state.silenceThresholdDb,
      loudnorm: state.loudnorm,
      musicFile: state.musicFile,
      musicVolumeDb: state.musicVolumeDb,
      musicDucking: state.musicDucking,
      watermarkFile: state.watermarkFile,
      watermarkPosition: state.watermarkPosition,
      watermarkOpacity: state.watermarkOpacity,
      adFile: state.adFile,
      nichePreset: els.nichePreset.value || "general",
      customPrompt: els.customPromptInput.value || "",
      targetDuration: els.targetDuration.value || "55",
      shortsCount: els.shortsCount.value || "3",
      uniq: { ...state.uniq },
    };
  }

  function applyProfileSettings(s) {
    if (!s || typeof s !== "object") return;
    if (s.aspectRatio) state.aspectRatio = s.aspectRatio;
    if (s.cropMode) state.cropMode = s.cropMode;
    if (typeof s.burnSubtitles === "boolean") state.burnSubtitles = s.burnSubtitles;
    if (s.subtitleStyle) state.subtitleStyle = s.subtitleStyle;
    if (s.subtitleFont) state.subtitleFont = s.subtitleFont;
    if (s.subtitleAccentColor) state.subtitleAccentColor = s.subtitleAccentColor;
    if (s.subtitlePosition) state.subtitlePosition = s.subtitlePosition;
    if (s.subtitleScale) state.subtitleScale = s.subtitleScale;
    if (typeof s.subtitleAnimation === "boolean") state.subtitleAnimation = s.subtitleAnimation;
    if (typeof s.subtitleSmartHighlight === "boolean") state.subtitleSmartHighlight = s.subtitleSmartHighlight;
    if (typeof s.subtitleAutoEmoji === "boolean") state.subtitleAutoEmoji = s.subtitleAutoEmoji;
    if (typeof s.removeSilence === "boolean") state.removeSilence = s.removeSilence;
    if (typeof s.minSilenceSec === "number") state.minSilenceSec = s.minSilenceSec;
    if (typeof s.silenceThresholdDb === "number") state.silenceThresholdDb = s.silenceThresholdDb;
    if (typeof s.loudnorm === "boolean") state.loudnorm = s.loudnorm;
    if (typeof s.musicFile === "string") state.musicFile = s.musicFile;
    if (typeof s.musicVolumeDb === "number") state.musicVolumeDb = s.musicVolumeDb;
    if (typeof s.musicDucking === "boolean") state.musicDucking = s.musicDucking;
    if (typeof s.watermarkFile === "string") state.watermarkFile = s.watermarkFile;
    if (s.watermarkPosition) state.watermarkPosition = s.watermarkPosition;
    if (typeof s.watermarkOpacity === "number") state.watermarkOpacity = s.watermarkOpacity;
    if (typeof s.adFile === "string") state.adFile = s.adFile;
    if (s.uniq && typeof s.uniq === "object") state.uniq = { ...state.uniq, ...s.uniq };

    if (s.nichePreset) {
      els.nichePreset.value = s.nichePreset;
      els.customPromptRow.classList.toggle("hidden", s.nichePreset !== "custom");
    }
    if (typeof s.customPrompt === "string") els.customPromptInput.value = s.customPrompt;
    if (s.targetDuration) els.targetDuration.value = String(s.targetDuration);
    if (s.shortsCount) els.shortsCount.value = String(s.shortsCount);

    els.aspectRatioGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.value === state.aspectRatio));
    els.cropModeGroup.classList.toggle("hidden", state.aspectRatio !== "9:16");
    els.satisfyingGroup.classList.toggle("hidden", state.aspectRatio !== "9:16");
    els.cropModeButtons.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.value === state.cropMode));
    els.burnSubtitlesToggle.checked = state.burnSubtitles;
    els.subtitleOptionsBox.classList.toggle("hidden", !state.burnSubtitles);
    els.subtitleStyleGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b.dataset.value === state.subtitleStyle));
    els.subtitleFontSelect.value = state.subtitleFont;
    els.subtitleAccentGroup.querySelectorAll(".swatch-btn").forEach((b) => b.classList.toggle("active", b.dataset.color === state.subtitleAccentColor));
    els.subtitlePosGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b.dataset.value === state.subtitlePosition));
    els.subtitleScaleGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b.dataset.value === state.subtitleScale));
    els.subtitleAnimCheck.checked = state.subtitleAnimation;
    els.subtitleSmartHighlightCheck.checked = state.subtitleSmartHighlight;
    els.subtitleAutoEmojiCheck.checked = state.subtitleAutoEmoji;
    els.removeSilenceToggle.checked = state.removeSilence;
    els.silenceOptionsBox.classList.toggle("hidden", !state.removeSilence);
    els.loudnormCheck.checked = state.loudnorm;
    els.musicVolumeSlider.value = String(state.musicVolumeDb);
    els.musicVolReadout.textContent = `${state.musicVolumeDb} дБ`;
    els.musicDuckingCheck.checked = state.musicDucking;
    if ([...els.musicFileSelect.options].some((o) => o.value === state.musicFile)) {
      els.musicFileSelect.value = state.musicFile;
      els.musicControlsRow.classList.toggle("hidden", !state.musicFile);
      els.deleteMusicBtn.classList.toggle("hidden", !state.musicFile);
    }
    if ([...els.watermarkFileSelect.options].some((o) => o.value === state.watermarkFile)) {
      els.watermarkFileSelect.value = state.watermarkFile;
      els.watermarkControlsRow.classList.toggle("hidden", !state.watermarkFile);
      els.deleteWatermarkBtn.classList.toggle("hidden", !state.watermarkFile);
    }
    if ([...els.adFileSelect.options].some((o) => o.value === state.adFile)) {
      els.adFileSelect.value = state.adFile;
      syncAdPicker();
    }
    els.watermarkPosGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b.dataset.pos === state.watermarkPosition));
    const wmPct = Math.round(state.watermarkOpacity * 100);
    els.wmOpacitySlider.value = String(wmPct);
    els.wmOpacityReadout.textContent = `${wmPct}%`;
    syncUniqUI();
  }

  function renderProfileSelects() {
    const selects = [els.channelProfileSelect, els.heroProfileSelect].filter(Boolean);
    selects.forEach((sel) => {
      sel.innerHTML = '<option value="">Свои настройки</option>';
      const builtinGroup = document.createElement("optgroup");
      builtinGroup.label = "Готовые шаблоны";
      const customGroup = document.createElement("optgroup");
      customGroup.label = "Мои профили каналов";

      let hasCustom = false;
      state.profiles.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.profile_id;
        opt.textContent = p.name;
        if (p.builtin) builtinGroup.appendChild(opt);
        else {
          customGroup.appendChild(opt);
          hasCustom = true;
        }
      });
      sel.appendChild(builtinGroup);
      if (hasCustom) sel.appendChild(customGroup);
      sel.value = state.activeProfileId || "";
    });
    const active = state.profiles.find((p) => p.profile_id === state.activeProfileId);
    if (els.deleteProfileBtn) {
      els.deleteProfileBtn.classList.toggle("hidden", !active || active.builtin);
    }
  }

  async function loadProfiles() {
    try {
      const resp = await fetch("/api/profiles");
      if (!resp.ok) return;
      state.profiles = await resp.json();
      renderProfileSelects();
    } catch (_) {}
  }

  function handleProfileSelectChange(profileId) {
    state.activeProfileId = profileId || "";
    renderProfileSelects();
    const found = state.profiles.find((p) => p.profile_id === state.activeProfileId);
    if (found) {
      applyProfileSettings(found.settings);
    }
  }

  els.channelProfileSelect?.addEventListener("change", () => handleProfileSelectChange(els.channelProfileSelect.value));
  els.heroProfileSelect?.addEventListener("change", () => handleProfileSelectChange(els.heroProfileSelect.value));

  els.saveProfileBtn?.addEventListener("click", async () => {
    const suggested = state.profiles.find((p) => p.profile_id === state.activeProfileId && !p.builtin)?.name || "";
    const name = window.prompt("Название профиля канала (например: Канал Подкасты):", suggested);
    if (!name || !name.trim()) return;
    try {
      const resp = await fetch("/api/profiles", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: name.trim(), settings: collectCurrentProfileSettings() }),
      });
      const saved = await resp.json();
      if (!resp.ok) throw new Error(saved.detail || "Не удалось сохранить профиль.");
      state.activeProfileId = saved.profile_id;
      await loadProfiles();
    } catch (err) {
      showError(els.renderError, err.message);
    }
  });

  els.deleteProfileBtn?.addEventListener("click", async () => {
    const id = state.activeProfileId;
    if (!id || id.startsWith("builtin_")) return;
    const resp = await fetch(`/api/profiles/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (resp.ok) {
      state.activeProfileId = "";
      await loadProfiles();
    }
  });

  // ===== Batch URL Queue Pipeline =====
  async function startBatchUrlQueue() {
    const urls = parseQueueUrls();
    if (!urls.length) {
      showError(els.analyzeError, "Вставьте хотя бы одну ссылку YouTube (по одной на строку).");
      return;
    }

    els.analyzeBtn.disabled = true;
    els.analyzeSpinner.classList.remove("hidden");
    try {
      const resp = await fetch("/api/queue/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          urls: urls.slice(0, 10),
          min_viral_score: parseInt(els.queueMinScoreSelect.value, 10) || 0,
          target_duration: parseInt(els.targetDuration.value, 10) || 55,
          shorts_count: parseInt(els.shortsCount.value, 10) || 2,
          mode: els.analysisMode.value,
          pacing_mode: getPacingMode(),
          niche_preset: els.nichePreset.value || "general",
          custom_prompt: els.customPromptInput.value.trim() || null,
          gemini_api_key: getSavedKey() || null,
          gemini_model: getSavedModel(),
          local_llm_url: getSavedLocalLlmUrl() || null,
          local_llm_model: getSavedLocalLlmModel() || null,
          cookies_browser: getSavedCookiesBrowser() || null,
          proxy_url: getSavedProxy() || null,
          aspect_ratio: state.aspectRatio,
          crop_mode: state.cropMode,
          burn_subtitles: state.burnSubtitles,
          subtitle_style: state.subtitleStyle,
          subtitle_position: state.subtitlePosition,
          subtitle_scale: state.subtitleScale,
          subtitle_font: state.subtitleFont,
          subtitle_accent_color: state.subtitleAccentColor,
          subtitle_animation: state.subtitleAnimation,
          subtitle_smart_highlight: state.subtitleSmartHighlight,
          subtitle_auto_emoji: state.subtitleAutoEmoji,
          remove_silence: state.removeSilence,
          silence_threshold_db: state.silenceThresholdDb,
          min_silence_sec: state.minSilenceSec,
          audio_crossfade: state.audioCrossfade,
          loudnorm: state.loudnorm,
          music_file: state.musicFile || null,
          music_volume_db: state.musicVolumeDb,
          music_ducking: state.musicDucking,
          watermark_file: state.watermarkFile || null,
          ad_file: state.adFile || null,
          watermark_position: state.watermarkPosition,
          watermark_opacity: state.watermarkOpacity,
          encoder_mode: state.encoderMode,
          partial_download: state.partialDownload,
          uniqualization: state.uniq,
        }),
      });
      const qjob = await resp.json();
      if (!resp.ok) throw new Error(qjob.detail || "Не удалось запустить очередь.");
      state.queueId = qjob.queue_id;
      state.queueData = qjob;
      els.queueDashboard.classList.remove("hidden");
      renderQueueDashboard(qjob);
      pollBatchQueue(qjob.queue_id);
      els.queueDashboard.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      showError(els.analyzeError, err.message);
    } finally {
      state.isAutopilotSubmitting = false;
      els.analyzeBtn.disabled = false;
      els.analyzeSpinner.classList.add("hidden");
      syncAnalyzeBtnLabel();
    }
  }

  function renderQueueDashboard(q) {
    if (!q) return;
    els.queueSummaryText.textContent =
      `Обработано видео: ${q.processed_urls}/${q.total_urls} • Порог: ≥ ${q.min_viral_score}/100 • Отобрано: ${q.accepted_count} • Отсеяно: ${q.skipped_count} • Собрано MP4: ${q.rendered_count}`;

    const doneJobIds = [];
    els.queueItemsList.innerHTML = "";
    (q.items || []).forEach((it, idx) => {
      const card = document.createElement("div");
      card.className = "queue-item-card";

      const statusLabels = {
        queued: "В очереди",
        analyzing: "Анализ...",
        rendering: "Сборка MP4...",
        done: "Готово ✓",
        skipped: "Отсеяно",
        error: "Ошибка",
      };
      const pillCls = it.status === "done" ? "q-pill-ok" : it.status === "error" ? "q-pill-err" : "q-pill-skip";

      const top = document.createElement("div");
      top.className = "queue-item-top";
      top.innerHTML =
        `<span class="queue-item-title">#${idx + 1} ${escapeHtml(it.title || it.url)}</span>` +
        `<span class="${pillCls}">${statusLabels[it.status] || it.status}</span>`;

      const stage = document.createElement("div");
      stage.className = "queue-item-stage";
      stage.textContent = it.error ? `Ошибка: ${it.error}` : it.stage || "";

      card.append(top, stage);

      if (it.packs && it.packs.length) {
        const list = document.createElement("div");
        list.className = "queue-packs-list";
        it.packs.forEach((pk) => {
          const row = document.createElement("div");
          row.className = `queue-pack-row${pk.accepted ? "" : " skipped"}`;

          const left = document.createElement("div");
          left.className = "queue-pack-left";
          const scCls = pk.accepted ? "q-pill-ok" : "q-pill-skip";
          const scTxt = pk.accepted ? `${pk.score}/100 • ${pk.grade} ✓` : `${pk.score}/100 ✕ отсеян`;
          left.innerHTML = `<span class="${scCls}">${scTxt}</span><span class="queue-pack-name">${escapeHtml(pk.short_title || "Шорт")}</span>`;
          row.appendChild(left);

          if (pk.accepted) {
            if (pk.status === "done" && pk.output_url && pk.job_id) {
              doneJobIds.push(pk.job_id);
              const dl = document.createElement("a");
              dl.className = "btn btn-sm btn-secondary";
              dl.href = `${pk.output_url}?download=1`;
              dl.setAttribute("download", pk.download_filename || `short_${pk.job_id}.mp4`);
              dl.textContent = "Скачать MP4";
              row.appendChild(dl);
            } else if (pk.status === "error") {
              const errSp = document.createElement("span");
              errSp.className = "q-pill-err";
              errSp.textContent = "Ошибка рендера";
              row.appendChild(errSp);
            } else {
              const pctSp = document.createElement("strong");
              pctSp.textContent = `${pk.progress || 0}%`;
              row.appendChild(pctSp);
            }
          }
          list.appendChild(row);
        });
        card.appendChild(list);
      }

      els.queueItemsList.appendChild(card);
    });

    els.downloadQueueZipBtn.classList.toggle("hidden", doneJobIds.length === 0);
    els.downloadQueueZipBtn.dataset.jobIds = JSON.stringify(doneJobIds);
    els.cancelQueueBtn?.classList.toggle("hidden", q.status === "done" || q.status === "error" || q.status === "cancelled");
  }

  els.cancelQueueBtn?.addEventListener("click", async () => {
    if (!state.queueId) return;
    try {
      await fetch(`/api/queue/${encodeURIComponent(state.queueId)}/cancel`, { method: "POST" });
      showToast("⏹ Очередь остановлена", "info");
    } catch (_) {}
  });

  function pollBatchQueue(queueId) {
    if (state.queuePollTimer) clearInterval(state.queuePollTimer);
    let netFails = 0;
    const tick = async () => {
      try {
        const resp = await fetch(`/api/queue/${encodeURIComponent(queueId)}`);
        if (!resp.ok) {
          if (resp.status === 404 || resp.status >= 500) {
            clearInterval(state.queuePollTimer);
            state.queuePollTimer = null;
            showError(els.analyzeError, "Очередь была прервана (перезапуск сервера). Запустите очередь снова.");
          }
          return;
        }
        netFails = 0;
        const q = await resp.json();
        state.queueData = q;
        renderQueueDashboard(q);
        if (q.status === "done" || q.status === "error" || q.status === "cancelled") {
          clearInterval(state.queuePollTimer);
          state.queuePollTimer = null;
          els.cancelQueueBtn?.classList.add("hidden");
          loadHistory();
          refreshCacheStats();
        }
      } catch (_) {
        netFails++;
        if (netFails >= 5) {
          clearInterval(state.queuePollTimer);
          state.queuePollTimer = null;
          showError(els.analyzeError, "Потеряна связь с сервером ClipPulse во время пакетной очереди.");
        }
      }
    };
    tick();
    state.queuePollTimer = setInterval(tick, 1300);
  }

  els.downloadQueueZipBtn?.addEventListener("click", () => {
    try {
      const ids = JSON.parse(els.downloadQueueZipBtn.dataset.jobIds || "[]");
      if (ids.length) downloadJobsZip(ids, "clippulse_queue_best");
    } catch (_) {}
  });

  els.closeQueueBtn?.addEventListener("click", () => {
    els.queueDashboard.classList.add("hidden");
  });

  // ===== Autopilot 1-Click Factory & 9:16 Showcase Gallery =====
  function buildPublishText(item) {
    const tags = Array.isArray(item.hashtags) ? item.hashtags.filter(Boolean) : [];
    const title = (item.short_title || "").trim();
    const variants = (item.title_variants || []).filter((t) => t && t.trim() && t.trim() !== title);
    const blocks = [];
    if (title || item.description || tags.length) {
      blocks.push(
        [
          "🎬 YouTube Shorts",
          title ? `Название: ${title}` : "",
          item.description ? `\n${item.description}` : "",
          tags.length ? `\n${tags.join(" ")}` : "",
        ]
          .filter(Boolean)
          .join("\n")
      );
    }
    // TikTok / Reels: one caption line, without the YouTube-only #shorts tag
    const socialTags = tags.filter((t) => t.toLowerCase() !== "#shorts");
    const caption = [title, socialTags.join(" ")].filter(Boolean).join(" ");
    if (caption) blocks.push(`📱 TikTok / Reels\n${caption}`);
    if (item.pinned_comment) blocks.push(`📌 Закреплённый комментарий\n${item.pinned_comment}`);
    if (variants.length) blocks.push(`💡 Другие варианты заголовка\n${variants.map((t) => "• " + t).join("\n")}`);
    return blocks.join("\n\n");
  }

  async function copyPublishBundle(item, btnEl) {
    const text = buildPublishText(item);
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      showToast("✓ Текст, хэштеги и комментарий скопированы!");
      if (btnEl) {
        const prev = btnEl.textContent;
        btnEl.textContent = "✓ Скопировано";
        setTimeout(() => (btnEl.textContent = prev), 1600);
      }
    } catch (_) {
      showToast("Не удалось скопировать в буфер", "info");
    }
  }

  function updateAutoZipButton() {
    if (!els.downloadAutoZipBtn) return;
    const readyItems = (state.autopilotData?.items || []).filter((it) => it.status === "done" && it.job_id);
    const chosen = readyItems.filter((it) => state.autopilotSelectedIds.has(it.job_id));
    els.downloadAutoZipBtn.classList.toggle("hidden", readyItems.length === 0);
    els.downloadAutoZipBtn.disabled = chosen.length === 0;
    els.downloadAutoZipBtn.textContent = `📦 Скачать выбранные (${chosen.length}) ZIP`;
  }

  async function startAutopilotRun() {
    if (state.isAutopilotSubmitting) return;
    showError(els.autopilotError, "");
    showError(els.analyzeError, "");
    const count = parseInt(els.shortsCount.value, 10) || 3;
    const dur = parseInt(els.targetDuration.value, 10) || 45;

    if (state.sourceMode === "local") {
      if (!state.localFile) {
        showError(els.analyzeError, "Выберите видеофайл с диска.");
        return;
      }
    } else {
      const url = els.youtubeUrl.value.trim();
      if (!url) {
        showError(els.analyzeError, "Введите ссылку на видео с YouTube.");
        return;
      }
    }

    state.isAutopilotSubmitting = true;
    if (state.autopilotPollTimer) {
      clearInterval(state.autopilotPollTimer);
      state.autopilotPollTimer = null;
    }
    els.analyzeBtn.disabled = true;
    els.analyzeSpinner.classList.remove("hidden");
    els.analyzeBtn.querySelector(".btn-label").textContent = "Запускаем автопилот...";

    try {
      let resp;
      if (state.sourceMode === "local") {
        const fd = new FormData();
        fd.append("file", state.localFile);
        fd.append("style", state.autopilotStyle);
        fd.append("pacing_mode", getPacingMode());
        fd.append("shorts_count", String(count));
        fd.append("target_duration", String(dur));
        fd.append("niche_preset", els.nichePreset.value || "general");
        fd.append("mode", els.analysisMode.value || "auto");
        if (getSavedKey()) fd.append("gemini_api_key", getSavedKey());
        fd.append("gemini_model", getSavedModel());
        if (getSavedLocalLlmUrl()) fd.append("local_llm_url", getSavedLocalLlmUrl());
        if (getSavedLocalLlmModel()) fd.append("local_llm_model", getSavedLocalLlmModel());
        if (state.musicFile) fd.append("music_file", state.musicFile);
        if (state.watermarkFile) fd.append("watermark_file", state.watermarkFile);
        if (state.adFile) fd.append("ad_file", state.adFile);
        resp = await fetch("/api/autopilot/upload", { method: "POST", body: fd });
      } else {
        resp = await fetch("/api/autopilot", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            url: els.youtubeUrl.value.trim(),
            style: state.autopilotStyle,
            pacing_mode: getPacingMode(),
            shorts_count: count,
            target_duration: dur,
            niche_preset: els.nichePreset.value || "general",
            mode: els.analysisMode.value || "auto",
            gemini_api_key: getSavedKey() || null,
            gemini_model: getSavedModel(),
            local_llm_url: getSavedLocalLlmUrl() || null,
            local_llm_model: getSavedLocalLlmModel() || null,
            cookies_browser: getSavedCookiesBrowser() || null,
            proxy_url: getSavedProxy() || null,
            music_file: state.musicFile || null,
            watermark_file: state.watermarkFile || null,
            ad_file: state.adFile || null,
          }),
        });
      }

      const run = await resp.json();
      if (!resp.ok) throw new Error(run.detail || "Не удалось запустить автопилот.");

      state.autopilotRunId = run.run_id;
      state.autopilotData = run;
      state.autopilotSelectedIds = new Set();
      els.autopilotGrid.innerHTML = "";
      els.workspace.classList.add("hidden");
      els.autopilotGallery.classList.remove("hidden");
      try { sessionStorage.setItem(SESSION_ACTIVE_AUTOPILOT, run.run_id); } catch (_) {}

      renderAutopilotGallery(run);
      pollAutopilotRun(run.run_id);
      els.autopilotGallery.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      showError(els.analyzeError, err.message || "Ошибка автопилота.");
    } finally {
      state.isAutopilotSubmitting = false;
      els.analyzeBtn.disabled = false;
      els.analyzeSpinner.classList.add("hidden");
      syncAnalyzeBtnLabel();
    }
  }

  function renderAutopilotGallery(run) {
    if (!run) return;
    state.autopilotData = run;

    if (run.detected_scene) {
      els.autopilotSceneBadge.textContent = run.detected_scene;
      els.autopilotSceneBadge.classList.remove("hidden");
    } else {
      els.autopilotSceneBadge.classList.add("hidden");
    }

    updateAutopilotStepper(run);
    const doneCount = (run.items || []).filter((i) => i.status === "done").length;
    if (run.status === "done") {
      els.autopilotSubtitle.textContent = `Собрано ${pluralRu(doneCount, "ролик", "ролика", "роликов")} из «${run.video?.title || ""}» — посмотрите, отметьте лучшие и скачайте.`;
      els.autopilotProgressBox.classList.add("hidden");
    } else if (run.status === "cancelled") {
      els.autopilotSubtitle.textContent = "Сборка остановлена пользователем.";
      els.autopilotProgressBox.classList.add("hidden");
    } else if (run.status === "error") {
      els.autopilotProgressBox.classList.add("hidden");
      showError(els.autopilotError, run.error || "Ошибка при автоматической сборке.");
    } else {
      showError(els.autopilotError, "");
      els.autopilotProgressBox.classList.remove("hidden");
      els.autopilotStageText.textContent = run.stage || "Обработка...";
      els.autopilotPercentText.textContent = `${run.progress || 0}%`;
      els.autopilotProgressFill.style.width = `${run.progress || 0}%`;
      els.autopilotSubtitle.textContent = run.video?.title
        ? `Работаем над «${run.video.title}» — ролики появятся прямо здесь по мере готовности.`
        : "Автопилот анализирует видео и сам собирает готовые ролики к публикации...";
    }

    els.openAutoStudioBtn.classList.toggle("hidden", !run.analysis);

    const items = run.items || [];
    const maxScore = Math.max(0, ...items.map((x) => x.viral_metrics?.overall_score || 0));

    items.forEach((it, idx) => {
      let card = els.autopilotGrid.querySelector(`.auto-card[data-pack-id="${CSS.escape(it.pack_id)}"]`);
      const prevState = card ? card.dataset.state : null;
      const curState = it.status === "done" ? "done" : it.status === "error" ? "error" : it.status === "cancelled" ? "cancelled" : "rendering";

      if (!card) {
        card = document.createElement("div");
        card.className = "auto-card";
        card.dataset.packId = it.pack_id;
        card.dataset.state = curState;
        els.autopilotGrid.appendChild(card);
      }

      if (curState === "rendering") {
        if (prevState !== "rendering" || !card.querySelector(".auto-placeholder")) {
          const vm = it.viral_metrics;
          const sc = vm ? Math.round(vm.overall_score || 0) : 0;
          const tier = sc >= 80 ? "tier-high" : sc >= 65 ? "tier-mid" : "tier-low";
          card.innerHTML =
            `<div class="auto-video-frame">` +
              (vm ? `<div class="history-score-badge ${tier}">${sc}/100 • ${escapeHtml(vm.grade || "A")}</div>` : "") +
              `<div class="auto-placeholder">` +
                `<div class="auto-placeholder-pct">${it.progress || 0}%</div>` +
                `<div class="auto-placeholder-track"><div class="auto-placeholder-fill" style="width:${it.progress || 0}%"></div></div>` +
                `<div class="auto-placeholder-stage">${escapeHtml(it.stage || "Сборка...")}</div>` +
              `</div>` +
            `</div>` +
            `<div class="auto-card-body">` +
              (it.style_badge ? `<span class="auto-style-tag">${escapeHtml(it.style_badge)}</span>` : "") +
              `<div class="auto-card-title">${escapeHtml(it.short_title || `Вариант #${idx + 1}`)}</div>` +
            `</div>`;
        } else {
          const pctEl = card.querySelector(".auto-placeholder-pct");
          const fillEl = card.querySelector(".auto-placeholder-fill");
          const stgEl = card.querySelector(".auto-placeholder-stage");
          if (pctEl) pctEl.textContent = `${it.progress || 0}%`;
          if (fillEl) fillEl.style.width = `${it.progress || 0}%`;
          if (stgEl) stgEl.textContent = it.stage || "Сборка...";
        }
        card.dataset.state = "rendering";
        return;
      }

      if (curState === "error" || curState === "cancelled") {
        if (prevState !== curState) {
          card.dataset.state = curState;
          const badgeHtml = curState === "cancelled" ? `<div class="q-pill-skip">⏹ Отменено</div>` : `<div class="q-pill-err">Ошибка рендера</div>`;
          const detail = curState === "cancelled" ? "Остановлено пользователем" : (it.error || "Сбой");
          card.innerHTML =
            `<div class="auto-video-frame"><div class="auto-placeholder">${badgeHtml}<div class="auto-placeholder-stage">${escapeHtml(detail)}</div></div></div>` +
            `<div class="auto-card-body"><div class="auto-card-title">${escapeHtml(it.short_title || "")}</div></div>`;
        }
        return;
      }

      // Transition to DONE: render playable 9:16 card ONCE (never flicker existing <video>!)
      if (prevState !== "done") {
        card.dataset.state = "done";
        const vm = it.viral_metrics;
        const sc = vm ? Math.round(vm.overall_score || 0) : 0;
        const isBest = items.length > 1 && sc > 0 && sc === maxScore && idx === 0;
        if (it.job_id && (sc >= 68 || idx === 0)) {
          state.autopilotSelectedIds.add(it.job_id);
        }
        const isSel = it.job_id && state.autopilotSelectedIds.has(it.job_id);
        card.classList.toggle("selected", Boolean(isSel));

        card.innerHTML = "";
        const frame = document.createElement("div");
        frame.className = "auto-video-frame";

        const video = document.createElement("video");
        video.src = it.output_url;
        if (it.cover_url) video.poster = it.cover_url;
        video.controls = true;
        video.preload = "metadata";
        frame.appendChild(video);

        const topLeft = document.createElement("div");
        topLeft.className = "auto-card-top-left";
        if (isBest) {
          const bestPill = document.createElement("span");
          bestPill.className = "auto-best-pill";
          bestPill.textContent = "🏆 Лучший выбор";
          topLeft.appendChild(bestPill);
        }
        if (it.job_id) {
          const selBtn = document.createElement("button");
          selBtn.type = "button";
          selBtn.className = `auto-select-pill${isSel ? " is-selected" : ""}`;
          selBtn.textContent = isSel ? "✓ Выбран" : "+ Выбрать";
          selBtn.addEventListener("click", () => {
            if (state.autopilotSelectedIds.has(it.job_id)) {
              state.autopilotSelectedIds.delete(it.job_id);
              selBtn.classList.remove("is-selected");
              selBtn.textContent = "+ Выбрать";
              card.classList.remove("selected");
            } else {
              state.autopilotSelectedIds.add(it.job_id);
              selBtn.classList.add("is-selected");
              selBtn.textContent = "✓ Выбран";
              card.classList.add("selected");
            }
            updateAutoZipButton();
          });
          topLeft.appendChild(selBtn);
        }
        frame.appendChild(topLeft);

        if (vm) {
          const tier = sc >= 80 ? "tier-high" : sc >= 65 ? "tier-mid" : "tier-low";
          const scBadge = document.createElement("div");
          scBadge.className = `history-score-badge ${tier}`;
          scBadge.textContent = formatScoreBadgeText(sc);
          frame.appendChild(scBadge);
        }

        const body = document.createElement("div");
        body.className = "auto-card-body";

        if (it.style_badge) {
          const st = document.createElement("span");
          st.className = "auto-style-tag";
          st.textContent = it.style_badge;
          body.appendChild(st);
        }

        const title = document.createElement("div");
        title.className = "auto-card-title";
        title.textContent = it.short_title || "Готовый ролик";
        body.appendChild(title);

        if (vm) {
          const vline = document.createElement("div");
          vline.className = "history-viral-line";
          vline.textContent = `Шанс залёта: ${vm.viral_probability}% • ${vm.verdict}`;
          body.appendChild(vline);

          const mini = document.createElement("div");
          mini.className = "history-mini-metrics";
          mini.innerHTML =
            `<span class="hm-pill">Хук ${vm.hook_score}</span>` +
            `<span class="hm-pill">Интерес ${vm.interest_score}</span>` +
            `<span class="hm-pill">Вовлеч. ${vm.engagement_score}</span>` +
            `<span class="hm-pill">Удерж. ${vm.retention_score}</span>`;
          body.appendChild(mini);
        }

        const durMeta = document.createElement("div");
        durMeta.className = "history-meta";
        durMeta.textContent = `9:16 • ${it.duration ? it.duration.toFixed(1) + " сек" : ""} • готов к публикации`;
        body.appendChild(durMeta);
        appendAdMeta(body, it);

        const actions = document.createElement("div");
        actions.className = "auto-card-actions";

        const dl = document.createElement("a");
        dl.className = "btn btn-sm btn-primary btn-dl-main";
        dl.href = `${it.output_url}?download=1`;
        dl.setAttribute("download", it.download_filename || `short_${it.job_id}.mp4`);
        dl.textContent = "⬇ Скачать MP4";
        actions.appendChild(dl);

        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "btn btn-sm btn-secondary";
        copyBtn.title = "Копировать заголовок, описание, хэштеги и закреплённый комментарий";
        copyBtn.textContent = "📋 Текст";
        copyBtn.addEventListener("click", () => copyPublishBundle(it, copyBtn));
        actions.appendChild(copyBtn);

        const extras = document.createElement("div");
        extras.className = "card-extra-actions";

        if (it.cover_url) {
          const cov = document.createElement("a");
          cov.className = "extra-pill-btn";
          cov.href = `${it.cover_url}?download=1`;
          cov.textContent = "🖼 Обложка";
          extras.appendChild(cov);
        }

        if (it.srt_url) {
          const srt = document.createElement("a");
          srt.className = "extra-pill-btn";
          srt.href = `${it.srt_url}?download=1`;
          srt.textContent = "📄 Субтитры";
          extras.appendChild(srt);
        }

        const editBtn = document.createElement("button");
        editBtn.type = "button";
        editBtn.className = "extra-pill-btn";
        editBtn.title = "Доработать этот ролик в ручной студии";
        editBtn.textContent = "✏ Изменить";
        editBtn.addEventListener("click", () => {
          if (state.autopilotData?.analysis) {
            state.autopilotMode = false;
            syncAutopilotModeUI();
            populateWorkspace(state.autopilotData.analysis);
            const pIdx = state.packs.findIndex((p) => p.pack_id === it.pack_id);
            if (pIdx >= 0) {
              state.activePackIndex = pIdx;
              loadActivePack();
            }
            els.workspace.scrollIntoView({ behavior: "smooth", block: "start" });
          }
        });
        attachQuickRebuildControl(it, extras, body, (rebuilt) => {
          video.src = rebuilt.output_url;
          if (rebuilt.cover_url) video.poster = rebuilt.cover_url;
          title.textContent = rebuilt.short_title || title.textContent;
          dl.href = `${rebuilt.output_url}?download=1`;
          if (rebuilt.download_filename) dl.setAttribute("download", rebuilt.download_filename);
          it.job_id = rebuilt.job_id;
          it.output_url = rebuilt.output_url;
          it.short_title = rebuilt.short_title;
        });
        extras.appendChild(editBtn);

        body.appendChild(actions);
        body.appendChild(extras);
        card.append(frame, body);
      }
    });

    // When all done, ensure cards are ordered in DOM by descending viral score
    if (run.status === "done") {
      items.forEach((it) => {
        const card = els.autopilotGrid.querySelector(`.auto-card[data-pack-id="${CSS.escape(it.pack_id)}"]`);
        if (card) els.autopilotGrid.appendChild(card);
      });
    }

    updateAutoZipButton();
  }

  function pollAutopilotRun(runId) {
    if (state.autopilotPollTimer) clearInterval(state.autopilotPollTimer);
    let failCount = 0;
    const tick = async () => {
      try {
        const resp = await fetch(`/api/autopilot/${encodeURIComponent(runId)}`);
        if (!resp.ok) {
          clearInterval(state.autopilotPollTimer);
          state.autopilotPollTimer = null;
          try { sessionStorage.removeItem(SESSION_ACTIVE_AUTOPILOT); } catch (_) {}
          els.autopilotProgressBox.classList.add("hidden");
          const msg = resp.status === 404
            ? "Сессия была прервана (например, после перезапуска сервера). Нажмите «✨ Сделать готовые Shorts» ещё раз."
            : `Ошибка получения статуса (HTTP ${resp.status}). Попробуйте запустить снова.`;
          showError(els.autopilotError, msg);
          return;
        }
        failCount = 0;
        const run = await resp.json();
        renderAutopilotGallery(run);
        if (run.status === "done" || run.status === "error" || run.status === "cancelled") {
          clearInterval(state.autopilotPollTimer);
          state.autopilotPollTimer = null;
          try { sessionStorage.removeItem(SESSION_ACTIVE_AUTOPILOT); } catch (_) {}
          if (run.status === "cancelled") showToast("⏹ Автопилот остановлен", "info");
          loadHistory();
          refreshCacheStats();
        }
      } catch (_) {
        failCount++;
        if (failCount >= 5) {
          clearInterval(state.autopilotPollTimer);
          state.autopilotPollTimer = null;
          els.autopilotProgressBox.classList.add("hidden");
          showError(els.autopilotError, "Потеряна связь с локальным сервером ClipPulse. Проверьте, запущен ли сервер, и повторите.");
        }
      }
    };
    tick();
    state.autopilotPollTimer = setInterval(tick, 1100);
  }

  els.cancelAutopilotBtn?.addEventListener("click", async () => {
    if (!state.autopilotRunId) return;
    try {
      await fetch(`/api/autopilot/${encodeURIComponent(state.autopilotRunId)}/cancel`, { method: "POST" });
      showToast("⏹ Останавливаем автопилот...", "info");
    } catch (_) {}
  });

  els.downloadAutoZipBtn?.addEventListener("click", () => {
    const ids = [...state.autopilotSelectedIds];
    if (!ids.length) return;
    const base = (state.autopilotData?.video?.title || "clippulse_ready").slice(0, 34);
    downloadJobsZip(ids, base);
  });

  els.openAutoStudioBtn?.addEventListener("click", () => {
    if (!state.autopilotData?.analysis) return;
    state.autopilotMode = false;
    syncAutopilotModeUI();
    populateWorkspace(state.autopilotData.analysis);
    els.workspace.scrollIntoView({ behavior: "smooth", block: "start" });
  });

  // ===== Init =====
  async function init() {
    restoreStudioPrefs();
    syncAutopilotModeUI();
    refreshAiStatusPill();
    loadProfiles();
    try {
      const resp = await fetch("/api/health");
      if (resp.ok) {
        const data = await resp.json();
        state.hasEnvGeminiKey = Boolean(data.has_env_gemini_key);
        state.whisperAvailable = Boolean(data.whisper_available);
        if (data.whisper && data.whisper.available) {
          const dev = data.whisper.device === "cuda" ? "GPU" : "CPU";
          els.whisperStatusHint.textContent = `Whisper на ${dev} (модель по умолчанию: ${data.whisper.default_model}). Распознаётся автоматически, если у видео нет субтитров.`;
        }
        state.hasCookiesFile = Boolean(data.has_cookies_file);
        state.detectedEncoder = data.detected_encoder || "libx264";
        const isGpu = state.detectedEncoder !== "libx264";
        els.gpuBadge.textContent = isGpu ? "⚡ GPU ускорение" : "💻 Режим CPU";
        els.gpuBadge.title = isGpu ? `Активно аппаратное ускорение видеокарты (${state.detectedEncoder})` : "Кодирование на процессоре (libx264)";
        els.gpuCheckLabel.textContent = isGpu ? `Ускорение GPU (${state.detectedEncoder})` : "Кодировщик: CPU (libx264)";
        if (data.cache) {
          els.cacheStatusText.textContent = `🗑 Кэш: ${Math.round(data.cache.total_mb)} МБ`;
        }
        populateAssetSelects(data.music_files || [], data.watermark_files || []);
        populateAdSelect(data.ad_files || []);
        refreshAiStatusPill();
      }
    } catch (_) {}
    loadHistory();
    // Reconnect to any in-progress Autopilot run after page reload
    try {
      const autoId = sessionStorage.getItem(SESSION_ACTIVE_AUTOPILOT);
      if (autoId) {
        const ra = await fetch(`/api/autopilot/${encodeURIComponent(autoId)}`);
        if (ra.ok) {
          const run = await ra.json();
          els.autopilotGallery.classList.remove("hidden");
          renderAutopilotGallery(run);
          if (run.status !== "done" && run.status !== "error") {
            pollAutopilotRun(autoId);
          } else {
            sessionStorage.removeItem(SESSION_ACTIVE_AUTOPILOT);
          }
        } else {
          sessionStorage.removeItem(SESSION_ACTIVE_AUTOPILOT);
        }
      }
    } catch (_) {}
    // Reconnect to any in-progress single render job after page reload
    try {
      const pendingId = sessionStorage.getItem(SESSION_ACTIVE_JOB);
      if (pendingId) {
        const r = await fetch(`/api/jobs/${pendingId}`);
        if (r.ok) {
          const j = await r.json();
          if (j.status === "queued" || j.status === "downloading" || j.status === "rendering") {
            els.workspace.classList.remove("hidden");
            pollJob(pendingId);
          } else {
            sessionStorage.removeItem(SESSION_ACTIVE_JOB);
          }
        }
      }
    } catch (_) {}
  }

  init();
})();
