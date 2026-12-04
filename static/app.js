(() => {
  const STORAGE_KEY = "clippulse_gemini_api_key";
  const STORAGE_MODEL = "clippulse_gemini_model";
  const DEFAULT_MODEL = "gemini-4-hydrogen";
  const LEGACY_PREFIXES = ["gemini-2.5", "gemini-2.0", "gemini-1.5", "gemini-1.0"];

  const state = {
    analysis: null, // AnalyzeResponse
    packs: [], // ShortPack[]
    activePackIndex: 0,
    clips: [], // active pack clips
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
    removeSilence: false,
    silenceThresholdDb: -32.0,
    minSilenceSec: 0.55,
    partialDownload: true,
    audioCrossfade: true,
    livePreviewTimer: null,
    livePreviewWordIdx: 0,
    uniq: {
      enabled: true,
      preset: "soft",
      mirror_flip: false,
      zoom_crop: true,
      color_grade: true,
      speed: 1.04,
      audio_pitch: true,
      progress_bar: true,
      top_hook_banner: false,
      strip_metadata: true,
    },
    hasEnvGeminiKey: false,
    whisperAvailable: false,
    pollTimer: null,
    activeJobId: null,
    batchPollTimer: null,
    batchJobs: [],
    whisperPollTimer: null,
    // YouTube IFrame preview state
    ytApiReady: false,
    ytPlayer: null,
    ytPlayerVideoId: null,
    ytStopAt: null,
    ytWatchTimer: null,
  };

  const UNIQ_PRESETS = {
    off: {
      enabled: false,
      preset: "off",
      mirror_flip: false,
      zoom_crop: false,
      color_grade: false,
      speed: 1.0,
      audio_pitch: false,
      progress_bar: false,
      top_hook_banner: false,
      strip_metadata: false,
    },
    soft: {
      enabled: true,
      preset: "soft",
      mirror_flip: false,
      zoom_crop: true,
      color_grade: true,
      speed: 1.04,
      audio_pitch: true,
      progress_bar: true,
      top_hook_banner: false,
      strip_metadata: true,
    },
    strong: {
      enabled: true,
      preset: "strong",
      mirror_flip: true,
      zoom_crop: true,
      color_grade: true,
      speed: 1.08,
      audio_pitch: true,
      progress_bar: true,
      top_hook_banner: true,
      strip_metadata: true,
    },
  };

  const $ = (id) => document.getElementById(id);

  const els = {
    cacheBtn: $("cacheBtn"),
    cacheStatusText: $("cacheStatusText"),
    openSettingsBtn: $("openSettingsBtn"),
    aiStatusDot: $("aiStatusDot"),
    aiStatusText: $("aiStatusText"),
    analyzeForm: $("analyzeForm"),
    youtubeUrl: $("youtubeUrl"),
    clearUrlBtn: $("clearUrlBtn"),
    targetDuration: $("targetDuration"),
    shortsCount: $("shortsCount"),
    analysisMode: $("analysisMode"),
    analyzeBtn: $("analyzeBtn"),
    analyzeSpinner: $("analyzeSpinner"),
    analyzeError: $("analyzeError"),
    analyzeNotice: $("analyzeNotice"),

    workspace: $("workspace"),
    thumbWrap: $("thumbWrap"),
    videoThumb: $("videoThumb"),
    activatePlayerBtn: $("activatePlayerBtn"),
    ytPlayerContainer: $("ytPlayerContainer"),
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

    clipsCountBadge: $("clipsCountBadge"),
    subsCountBadge: $("subsCountBadge"),
    clipsTabPane: $("clipsTabPane"),
    subtitlesTabPane: $("subtitlesTabPane"),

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
    wordSyncBadge: $("wordSyncBadge"),
    livePreviewCanvas: $("livePreviewCanvas"),
    liveBgBlur: $("liveBgBlur"),
    liveSplitTop: $("liveSplitTop"),
    liveSplitBot: $("liveSplitBot"),
    liveMainImg: $("liveMainImg"),
    liveFaceGuide: $("liveFaceGuide"),
    liveProgressBar: $("liveProgressBar"),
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
    removeSilenceToggle: $("removeSilenceToggle"),
    silenceOptionsBox: $("silenceOptionsBox"),
    silencePresetGroup: $("silencePresetGroup"),
    uniqSummaryBadge: $("uniqSummaryBadge"),
    uniqPresetGroup: $("uniqPresetGroup"),
    uniqDetailsBox: $("uniqDetailsBox"),
    uniqColor: $("uniqColor"),
    uniqZoom: $("uniqZoom"),
    uniqFlip: $("uniqFlip"),
    uniqPitch: $("uniqPitch"),
    uniqProgress: $("uniqProgress"),
    uniqBanner: $("uniqBanner"),
    uniqMeta: $("uniqMeta"),
    uniqSpeedGroup: $("uniqSpeedGroup"),
    partialDownloadCheck: $("partialDownloadCheck"),
    audioCrossfadeCheck: $("audioCrossfadeCheck"),
    renderBtn: $("renderBtn"),
    renderBatchPanelBtn: $("renderBatchPanelBtn"),
    renderProgressBox: $("renderProgressBox"),
    renderStageText: $("renderStageText"),
    renderPercentText: $("renderPercentText"),
    renderProgressFill: $("renderProgressFill"),
    batchQueueBox: $("batchQueueBox"),
    batchQueueSummary: $("batchQueueSummary"),
    batchJobsList: $("batchJobsList"),
    renderError: $("renderError"),
    outputPreviewBox: $("outputPreviewBox"),
    outputMeta: $("outputMeta"),
    playerFrame: $("playerFrame"),
    outputVideo: $("outputVideo"),
    downloadLink: $("downloadLink"),

    historyCount: $("historyCount"),
    historyEmpty: $("historyEmpty"),
    historyGrid: $("historyGrid"),

    settingsModal: $("settingsModal"),
    closeSettingsBtn: $("closeSettingsBtn"),
    geminiKeyInput: $("geminiKeyInput"),
    toggleKeyVisibility: $("toggleKeyVisibility"),
    geminiModelSelect: $("geminiModelSelect"),
    modalCacheInfo: $("modalCacheInfo"),
    modalClearCacheBtn: $("modalClearCacheBtn"),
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

  function refreshAiStatusPill() {
    const hasKey = Boolean(getSavedKey()) || state.hasEnvGeminiKey;
    els.aiStatusDot.classList.toggle("ai-ready", hasKey);
    els.aiStatusText.textContent = hasKey ? "ИИ-режим: Gemini 4 готов" : "Локальный режим • Настроить ИИ";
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

  function saveCurrentPackState() {
    if (!state.packs.length || !state.packs[state.activePackIndex]) return;
    const pack = state.packs[state.activePackIndex];
    pack.short_title = els.shortTitleInput.value.trim() || pack.short_title;
    pack.clips = state.clips;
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
    if (!state.ytPlayer || typeof state.ytPlayer.getCurrentTime !== "function") return null;
    try {
      const t = state.ytPlayer.getCurrentTime();
      return typeof t === "number" && !Number.isNaN(t) ? Math.round(t * 10) / 10 : null;
    } catch (_) {
      return null;
    }
  }

  function previewRangeInPlayer(startSec, endSec = null, label = "") {
    if (!state.analysis || !state.analysis.video.video_id) return;
    const videoId = state.analysis.video.video_id;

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
    if (state.ytPlayer && typeof state.ytPlayer.pauseVideo === "function") {
      state.ytPlayer.pauseVideo();
    }
    els.ytPreviewLabel.textContent = "Пауза";
  });

  // ===== Cache Management =====
  async function refreshCacheStats() {
    try {
      const resp = await fetch("/api/cache");
      if (!resp.ok) return;
      const c = await resp.json();
      els.cacheStatusText.textContent = `Кэш: ${c.total_mb} МБ`;
      els.modalCacheInfo.textContent = `${c.file_count} файл(ов) • ${c.total_mb} МБ (автоочистка > ${c.max_gb} ГБ / ${c.max_days} дн.)`;
    } catch (_) {}
  }

  async function handleClearCache() {
    els.cacheStatusText.textContent = "Очистка...";
    try {
      const resp = await fetch("/api/cache", { method: "DELETE" });
      if (resp.ok) {
        const data = await resp.json();
        await refreshCacheStats();
        els.analyzeNotice.textContent = `Кэш очищен: удалено ${data.removed_files} файл(ов), освобождено ${data.freed_mb} МБ.`;
        els.analyzeNotice.classList.remove("hidden");
      }
    } catch (_) {
      await refreshCacheStats();
    }
  }

  els.cacheBtn.addEventListener("click", () => {
    if (confirm("Очистить локальный кэш скачанных видео и сегментов?")) {
      handleClearCache();
    }
  });
  els.modalClearCacheBtn.addEventListener("click", handleClearCache);

  // ===== Packs Bar =====
  function renderPacksBar() {
    els.packTabs.innerHTML = "";
    state.packs.forEach((pack, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pack-tab${idx === state.activePackIndex ? " active" : ""}`;
      const dur = (pack.clips || []).filter((c) => c.enabled !== false).reduce((s, c) => s + Math.max(0, c.end - c.start), 0);
      btn.innerHTML = `<span>Шорт #${idx + 1}</span><span class="pack-score">${dur.toFixed(0)}с • ${pack.score || 85}</span>`;
      btn.title = pack.short_title || `Шорт #${idx + 1}`;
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
    renderPacksBar();
    renderClipsList();
    renderTimeline();
    renderSubtitlesEditor();
    updateLivePreview();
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
      const widthPct = Math.max(0.8, ((clip.end - clip.start) / dur) * 100);
      const bar = document.createElement("div");
      bar.className = "timeline-clip";
      bar.style.left = `${leftPct}%`;
      bar.style.width = `${Math.min(100 - leftPct, widthPct)}%`;
      bar.title = `#${idx + 1}: ${clip.title} (${formatTime(clip.start)}–${formatTime(clip.end)}) — нажмите для превью`;
      bar.addEventListener("click", () => {
        previewRangeInPlayer(clip.start, clip.end, `#${idx + 1}: ${clip.title}`);
        const card = els.clipsList.querySelector(`[data-clip-id="${clip.id}"]`);
        if (card) {
          card.scrollIntoView({ behavior: "smooth", block: "center" });
          card.classList.add("highlight-flash");
          setTimeout(() => card.classList.remove("highlight-flash"), 1100);
        }
      });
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

      actions.append(playBtn, scorePill, upBtn, downBtn, delBtn);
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
      if (target === "subtitles") renderSubtitlesEditor();
    });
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
          model_size: els.whisperModelSelect.value || "base",
          reanalyze: els.whisperReanalyzeCheck.checked,
          target_duration: parseInt(els.targetDuration.value, 10) || 55,
          mode: els.analysisMode.value,
          shorts_count: parseInt(els.shortsCount.value, 10) || 1,
          gemini_api_key: getSavedKey() || null,
          gemini_model: getSavedModel(),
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

    const check = async () => {
      try {
        const resp = await fetch(`/api/transcribe/${jobId}`);
        if (!resp.ok) throw new Error("Не удалось получить статус Whisper.");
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
        clearInterval(state.whisperPollTimer);
        state.whisperPollTimer = null;
        els.runWhisperBtn.disabled = false;
        els.quickWhisperBtn.disabled = false;
        showError(els.whisperError, err.message);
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

    const thumb = state.analysis?.video?.thumbnail || "";
    const bgCss = thumb ? `url("${thumb}")` : "linear-gradient(135deg, #1d243b, #0e121b)";

    const isSplit = isVert && state.cropMode === "split";
    const isBlur = isVert && state.cropMode === "blur";
    const isSmart = isVert && state.cropMode === "smart";

    canvas.classList.toggle("mode-blur", isBlur);
    els.liveBgBlur.classList.toggle("hidden", !isBlur);
    els.liveSplitTop.classList.toggle("hidden", !isSplit);
    els.liveSplitBot.classList.toggle("hidden", !isSplit);
    els.liveMainImg.classList.toggle("hidden", isSplit);
    els.liveFaceGuide.classList.toggle("hidden", !isSmart);

    els.liveBgBlur.style.backgroundImage = bgCss;
    els.liveMainImg.style.backgroundImage = bgCss;
    els.liveSplitTop.style.backgroundImage = bgCss;
    els.liveSplitBot.style.backgroundImage = bgCss;

    const uniqOn = state.uniq.enabled && state.uniq.preset !== "off";
    els.liveProgressBar.classList.toggle("hidden", !(uniqOn && state.uniq.progress_bar));
    const showHook = uniqOn && state.uniq.top_hook_banner;
    els.liveHookBanner.classList.toggle("hidden", !showHook);
    if (showHook) {
      els.liveHookBanner.textContent = (els.shortTitleInput.value || state.analysis?.short_title || "Заголовок").slice(0, 46);
    }

    els.liveSubStage.classList.toggle("hidden", !state.burnSubtitles);
    els.liveSubStage.classList.remove("pos-bottom", "pos-center", "pos-top");
    els.liveSubStage.classList.add(`pos-${state.subtitlePosition}`);

    const sub = els.liveSubText;
    sub.className = `live-sub-text style-${state.subtitleStyle}`;
    sub.style.fontFamily = `"${state.subtitleFont}", Arial, sans-serif`;
    sub.style.setProperty("--sub-accent", state.subtitleAccentColor);

    const sizeMap = {
      sm: state.subtitleStyle === "hormozi" ? "0.84rem" : "0.72rem",
      md: state.subtitleStyle === "hormozi" ? "0.98rem" : "0.84rem",
      lg: state.subtitleStyle === "hormozi" ? "1.12rem" : "0.96rem",
    };
    sub.style.fontSize = sizeMap[state.subtitleScale] || "0.84rem";

    const words = getPreviewSampleWords();
    const activeIdx = words.length ? state.livePreviewWordIdx % words.length : 0;
    const isWordHighlight = state.subtitleStyle !== "classic";
    sub.innerHTML = words
      .map((w, i) => {
        const active = isWordHighlight && i === activeIdx;
        const popCls = active && state.subtitleAnimation ? " pop" : "";
        return `<span class="live-word${active ? " active-word" : ""}${popCls}">${escapeHtml(w)}</span>`;
      })
      .join(" ");
  }

  function startLivePreviewLoop() {
    if (state.livePreviewTimer) clearInterval(state.livePreviewTimer);
    state.livePreviewTimer = setInterval(() => {
      if (!state.analysis || !state.burnSubtitles) return;
      state.livePreviewWordIdx = (state.livePreviewWordIdx + 1) % 12;
      updateLivePreview();
    }, 620);
  }

  // ===== Analyze Submit =====
  els.analyzeForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const url = els.youtubeUrl.value.trim();
    if (!url) return;

    showError(els.analyzeError, "");
    els.analyzeNotice.classList.add("hidden");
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
          mode: els.analysisMode.value,
          gemini_api_key: getSavedKey() || null,
          gemini_model: getSavedModel(),
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Не удалось проанализировать видео.");
      populateWorkspace(data);
    } catch (err) {
      showError(els.analyzeError, err.message || "Ошибка при обращении к серверу.");
    } finally {
      els.analyzeBtn.disabled = false;
      els.analyzeSpinner.classList.add("hidden");
      els.analyzeBtn.querySelector(".btn-label").textContent = "Анализировать видео";
    }
  });

  // URL clear
  els.youtubeUrl.addEventListener("input", () => {
    els.clearUrlBtn.classList.toggle("hidden", !els.youtubeUrl.value.trim());
  });
  els.clearUrlBtn.addEventListener("click", () => {
    els.youtubeUrl.value = "";
    els.clearUrlBtn.classList.add("hidden");
    els.youtubeUrl.focus();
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
    updateLivePreview();
  });

  els.cropModeButtons.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.cropMode = btn.dataset.value;
    els.cropModeButtons.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    updateLivePreview();
  });

  els.burnSubtitlesToggle.addEventListener("change", () => {
    state.burnSubtitles = els.burnSubtitlesToggle.checked;
    els.subtitleOptionsBox.classList.toggle("hidden", !state.burnSubtitles);
    updateLivePreview();
  });

  els.subtitleStyleGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.subtitleStyle = btn.dataset.value;
    els.subtitleStyleGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
    // Auto-select punchy Impact + Neon Green when clicking Hormozi for instant wow look
    if (state.subtitleStyle === "hormozi" && state.subtitleFont === "Arial") {
      state.subtitleFont = "Impact";
      els.subtitleFontSelect.value = "Impact";
    }
    updateLivePreview();
  });

  els.subtitleFontSelect.addEventListener("change", () => {
    state.subtitleFont = els.subtitleFontSelect.value || "Arial";
    updateLivePreview();
  });

  els.subtitleAccentGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".swatch-btn");
    if (!btn) return;
    state.subtitleAccentColor = btn.dataset.color || "#FFE500";
    els.subtitleAccentGroup.querySelectorAll(".swatch-btn").forEach((b) => b.classList.toggle("active", b === btn));
    updateLivePreview();
  });

  els.subtitlePosGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.subtitlePosition = btn.dataset.value;
    els.subtitlePosGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
    updateLivePreview();
  });

  els.subtitleScaleGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.subtitleScale = btn.dataset.value;
    els.subtitleScaleGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
    updateLivePreview();
  });

  els.subtitleAnimCheck.addEventListener("change", () => {
    state.subtitleAnimation = els.subtitleAnimCheck.checked;
    updateLivePreview();
  });

  els.removeSilenceToggle.addEventListener("change", () => {
    state.removeSilence = els.removeSilenceToggle.checked;
    els.silenceOptionsBox.classList.toggle("hidden", !state.removeSilence);
  });

  els.silencePresetGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.minSilenceSec = parseFloat(btn.dataset.sec) || 0.55;
    state.silenceThresholdDb = parseFloat(btn.dataset.db) || -32.0;
    els.silencePresetGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
  });

  els.partialDownloadCheck.addEventListener("change", () => {
    state.partialDownload = els.partialDownloadCheck.checked;
  });

  els.audioCrossfadeCheck.addEventListener("change", () => {
    state.audioCrossfade = els.audioCrossfadeCheck.checked;
  });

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
    els.uniqFlip.checked = u.mirror_flip;
    els.uniqPitch.checked = u.audio_pitch;
    els.uniqProgress.checked = u.progress_bar;
    els.uniqBanner.checked = u.top_hook_banner;
    els.uniqMeta.checked = u.strip_metadata;

    els.uniqSpeedGroup.querySelectorAll(".chip-btn").forEach((b) => {
      b.classList.toggle("active", Math.abs(parseFloat(b.dataset.speed) - u.speed) < 0.005);
    });

    if (state.analysis) updateDurationMeter();
    updateLivePreview();
  }

  els.uniqPresetGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    const preset = btn.dataset.preset;
    if (UNIQ_PRESETS[preset]) {
      state.uniq = { ...UNIQ_PRESETS[preset] };
    } else {
      state.uniq.enabled = true;
      state.uniq.preset = "custom";
    }
    syncUniqUI();
  });

  [
    [els.uniqColor, "color_grade"],
    [els.uniqZoom, "zoom_crop"],
    [els.uniqFlip, "mirror_flip"],
    [els.uniqPitch, "audio_pitch"],
    [els.uniqProgress, "progress_bar"],
    [els.uniqBanner, "top_hook_banner"],
    [els.uniqMeta, "strip_metadata"],
  ].forEach(([el, key]) => {
    el.addEventListener("change", () => {
      state.uniq[key] = el.checked;
      state.uniq.enabled = true;
      state.uniq.preset = "custom";
      syncUniqUI();
    });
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

  // ===== Single Render =====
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
          remove_silence: state.removeSilence,
          silence_threshold_db: state.silenceThresholdDb,
          min_silence_sec: state.minSilenceSec,
          audio_crossfade: state.audioCrossfade,
          partial_download: state.partialDownload,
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

    const check = async () => {
      try {
        const resp = await fetch(`/api/jobs/${jobId}`);
        if (!resp.ok) throw new Error("Не удалось получить статус задачи.");
        const job = await resp.json();

        els.renderStageText.textContent = job.stage || "Обработка...";
        els.renderPercentText.textContent = `${job.progress || 0}%`;
        els.renderProgressFill.style.width = `${job.progress || 0}%`;

        if (job.status === "done") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          showRenderedVideo(job);
          loadHistory();
          refreshCacheStats();
          updateDurationMeter();
        } else if (job.status === "error") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          els.renderProgressBox.classList.add("hidden");
          showError(els.renderError, job.error || "Ошибка при сборке видео.");
          updateDurationMeter();
        }
      } catch (err) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        showError(els.renderError, err.message);
        updateDurationMeter();
      }
    };

    check();
    state.pollTimer = setInterval(check, 900);
  }

  // ===== Batch Render =====
  async function startBatchRender() {
    if (!state.analysis || !state.packs.length) return;
    saveCurrentPackState();

    const items = state.packs
      .map((pack, idx) => ({
        pack_id: pack.pack_id,
        short_title: pack.short_title || `Шорт #${idx + 1}`,
        clips: (pack.clips || [])
          .filter((c) => c.enabled !== false && c.end > c.start + 0.3)
          .map((c) => ({ start: c.start, end: c.end, title: c.title })),
      }))
      .filter((it) => it.clips.length > 0);

    if (!items.length) return;

    showError(els.renderError, "");
    els.batchQueueBox.classList.remove("hidden");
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
          remove_silence: state.removeSilence,
          silence_threshold_db: state.silenceThresholdDb,
          min_silence_sec: state.minSilenceSec,
          audio_crossfade: state.audioCrossfade,
          partial_download: state.partialDownload,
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
      top.innerHTML = `<span class="batch-job-title">#${idx + 1} ${escapeHtml(job.short_title || "Шорт")}</span><strong>${job.progress || 0}%</strong>`;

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

    const tick = async () => {
      let pending = 0;
      for (let i = 0; i < state.batchJobs.length; i++) {
        const cur = state.batchJobs[i];
        if (cur.status === "done" || cur.status === "error") continue;
        pending++;
        try {
          const r = await fetch(`/api/jobs/${cur.job_id}`);
          if (r.ok) state.batchJobs[i] = await r.json();
        } catch (_) {}
      }

      renderBatchQueue();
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
    els.renderProgressBox.classList.add("hidden");
    els.outputPreviewBox.classList.remove("hidden");

    const isVert = job.aspect_ratio === "9:16";
    els.playerFrame.classList.toggle("vertical", isVert);
    els.playerFrame.classList.toggle("horizontal", !isVert);

    const durLabel = job.duration ? `${job.duration.toFixed(1)} сек` : "";
    const subLabel = job.burn_subtitles ? "• субтитры" : "";
    const uniqLabel = job.uniqualized ? "• уникализация" : "";
    els.outputMeta.textContent = `${job.aspect_ratio} • ${durLabel} ${subLabel} ${uniqLabel}`.replace(/\s+/g, " ").trim();

    els.outputVideo.src = `${job.output_url}?t=${Date.now()}`;
    els.downloadLink.href = `${job.output_url}?download=1`;
    els.downloadLink.setAttribute("download", job.download_filename || `short_${job.job_id}.mp4`);
  }

  els.renderBtn.addEventListener("click", startRender);
  els.batchRenderBtn.addEventListener("click", startBatchRender);
  els.renderBatchPanelBtn.addEventListener("click", startBatchRender);

  // ===== History =====
  async function loadHistory() {
    try {
      const resp = await fetch("/api/history");
      if (!resp.ok) return;
      const items = await resp.json();
      els.historyCount.textContent = `${items.length} ролик(ов)`;
      els.historyEmpty.classList.toggle("hidden", items.length > 0);
      els.historyGrid.innerHTML = "";

      items.forEach((item) => {
        const card = document.createElement("div");
        card.className = "history-card";

        const wrap = document.createElement("div");
        wrap.className = "history-video-wrap";
        const video = document.createElement("video");
        video.src = item.output_url;
        video.controls = true;
        video.preload = "metadata";
        wrap.appendChild(video);

        const body = document.createElement("div");
        body.className = "history-body";

        const title = document.createElement("div");
        title.className = "history-title";
        title.textContent = item.short_title || item.video_title || "Короткое видео";

        const meta = document.createElement("div");
        meta.className = "history-meta";
        const durTxt = item.duration ? `${item.duration.toFixed(1)} сек` : "";
        const extra = [
          item.burn_subtitles ? "субтитры" : "",
          item.uniqualized ? "уникализация" : "",
        ].filter(Boolean).join(" • ");
        meta.textContent = `${item.aspect_ratio} • ${durTxt}${extra ? " • " + extra : ""}`;

        const actions = document.createElement("div");
        actions.className = "history-actions";

        const dl = document.createElement("a");
        dl.className = "btn btn-sm btn-secondary";
        dl.href = `${item.output_url}?download=1`;
        dl.setAttribute("download", item.download_filename || `short_${item.job_id}.mp4`);
        dl.textContent = "Скачать";

        const del = document.createElement("button");
        del.type = "button";
        del.className = "btn btn-sm btn-ghost";
        del.textContent = "Удалить";
        del.addEventListener("click", async () => {
          await fetch(`/api/history/${item.job_id}`, { method: "DELETE" });
          loadHistory();
        });

        actions.append(dl, del);
        body.append(title, meta, actions);
        card.append(wrap, body);
        els.historyGrid.appendChild(card);
      });
    } catch (_) {}
  }

  // ===== Settings Modal =====
  function openSettings() {
    els.geminiKeyInput.value = getSavedKey();
    els.geminiModelSelect.value = getSavedModel();
    els.geminiKeyInput.type = "password";
    els.toggleKeyVisibility.textContent = "Показать";
    refreshCacheStats();
    els.settingsModal.classList.remove("hidden");
  }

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

  els.saveSettingsBtn.addEventListener("click", () => {
    const key = els.geminiKeyInput.value.trim();
    if (key) localStorage.setItem(STORAGE_KEY, key);
    else localStorage.removeItem(STORAGE_KEY);
    localStorage.setItem(STORAGE_MODEL, els.geminiModelSelect.value || DEFAULT_MODEL);
    refreshAiStatusPill();
    closeSettings();
  });

  // ===== Init =====
  async function init() {
    refreshAiStatusPill();
    try {
      const resp = await fetch("/api/health");
      if (resp.ok) {
        const data = await resp.json();
        state.hasEnvGeminiKey = Boolean(data.has_env_gemini_key);
        state.whisperAvailable = Boolean(data.whisper_available);
        if (data.cache) {
          els.cacheStatusText.textContent = `Кэш: ${data.cache.total_mb} МБ`;
        }
        refreshAiStatusPill();
      }
    } catch (_) {}
    loadHistory();
  }

  init();
})();
