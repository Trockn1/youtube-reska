(() => {
  const STORAGE_KEY = "clippulse_gemini_api_key";
  const STORAGE_MODEL = "clippulse_gemini_model";

  const state = {
    analysis: null, // AnalyzeResponse
    clips: [],
    aspectRatio: "9:16",
    cropMode: "crop",
    burnSubtitles: true,
    subtitleStyle: "karaoke",
    subtitlePosition: "bottom",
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
    pollTimer: null,
    activeJobId: null,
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

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  const els = {
    openSettingsBtn: $("openSettingsBtn"),
    aiStatusDot: $("aiStatusDot"),
    aiStatusText: $("aiStatusText"),
    analyzeForm: $("analyzeForm"),
    youtubeUrl: $("youtubeUrl"),
    clearUrlBtn: $("clearUrlBtn"),
    targetDuration: $("targetDuration"),
    analysisMode: $("analysisMode"),
    analyzeBtn: $("analyzeBtn"),
    analyzeSpinner: $("analyzeSpinner"),
    analyzeError: $("analyzeError"),
    analyzeNotice: $("analyzeNotice"),

    workspace: $("workspace"),
    videoThumb: $("videoThumb"),
    modeUsedBadge: $("modeUsedBadge"),
    durationBadge: $("durationBadge"),
    transcriptBadge: $("transcriptBadge"),
    heatmapBadge: $("heatmapBadge"),
    videoTitle: $("videoTitle"),
    videoChannel: $("videoChannel"),
    overallSummary: $("overallSummary"),
    timelineLegend: $("timelineLegend"),
    heatmapSvg: $("heatmapSvg"),
    timelineClipsLayer: $("timelineClipsLayer"),
    tickMid: $("tickMid"),
    tickEnd: $("tickEnd"),

    totalDurationMeter: $("totalDurationMeter"),
    totalDurationText: $("totalDurationText"),
    shortTitleInput: $("shortTitleInput"),
    overLimitBar: $("overLimitBar"),
    autoTrimBtn: $("autoTrimBtn"),
    clipsList: $("clipsList"),
    addClipBtn: $("addClipBtn"),

    aspectRatioGroup: $("aspectRatioGroup"),
    cropModeGroup: $("cropModeGroup"),
    cropModeButtons: $("cropModeButtons"),
    burnSubtitlesToggle: $("burnSubtitlesToggle"),
    subtitlesHint: $("subtitlesHint"),
    subtitleOptionsBox: $("subtitleOptionsBox"),
    subtitleStyleGroup: $("subtitleStyleGroup"),
    subtitlePosGroup: $("subtitlePosGroup"),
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
    renderBtn: $("renderBtn"),
    renderProgressBox: $("renderProgressBox"),
    renderStageText: $("renderStageText"),
    renderPercentText: $("renderPercentText"),
    renderProgressFill: $("renderProgressFill"),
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
    if (tenths === 10) {
      return formatTime(Math.ceil(val));
    }
    if (tenths > 0) {
      return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${tenths}`;
    }
    return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}`;
  }

  function parseTimeInput(str, fallback = 0) {
    const cleaned = String(str || "").trim().replace(",", ".");
    if (!cleaned) return fallback;
    if (/^\d+(\.\d+)?$/.test(cleaned)) {
      return parseFloat(cleaned);
    }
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
    return localStorage.getItem(STORAGE_MODEL) || "gemini-2.5-flash";
  }

  function refreshAiStatusPill() {
    const hasKey = Boolean(getSavedKey()) || state.hasEnvGeminiKey;
    els.aiStatusDot.classList.toggle("ai-ready", hasKey);
    els.aiStatusText.textContent = hasKey ? "ИИ-режим: Gemini готов" : "Локальный режим • Настроить ИИ";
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

  function getTotalEnabledDuration() {
    return state.clips
      .filter((c) => c.enabled)
      .reduce((acc, c) => acc + Math.max(0, c.end - c.start), 0);
  }

  function renderTimeline() {
    const analysis = state.analysis;
    if (!analysis) return;
    const dur = Math.max(1, analysis.video.duration);

    els.tickMid.textContent = formatTime(dur / 2);
    els.tickEnd.textContent = formatTime(dur);

    // Heatmap SVG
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
      els.timelineLegend.textContent = "Выделены фрагменты для итогового ролика";
    }

    // Clip blocks
    els.timelineClipsLayer.innerHTML = "";
    state.clips.forEach((clip, idx) => {
      if (!clip.enabled) return;
      const leftPct = (clip.start / dur) * 100;
      const widthPct = Math.max(0.8, ((clip.end - clip.start) / dur) * 100);
      const bar = document.createElement("div");
      bar.className = "timeline-clip";
      bar.style.left = `${leftPct}%`;
      bar.style.width = `${Math.min(100 - leftPct, widthPct)}%`;
      bar.title = `#${idx + 1}: ${clip.title} (${formatTime(clip.start)}–${formatTime(clip.end)})`;
      bar.addEventListener("click", () => {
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
    const total = getTotalEnabledDuration();
    const enabledCount = state.clips.filter((c) => c.enabled).length;
    const isOver = total > 60.05;

    els.totalDurationText.textContent = `${total.toFixed(1)} / 60.0 сек`;
    els.totalDurationMeter.classList.toggle("over", isOver);
    els.overLimitBar.classList.toggle("hidden", !isOver);
    els.renderBtn.disabled = enabledCount === 0 || isOver || Boolean(state.pollTimer);
  }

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
      });

      actions.append(scorePill, upBtn, downBtn, delBtn);
      top.append(titleWrap, actions);

      // Times row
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
        }

        minusBtn.addEventListener("click", () => applyVal(clip[key] - 2));
        plusBtn.addEventListener("click", () => applyVal(clip[key] + 2));
        inp.addEventListener("change", () => applyVal(parseTimeInput(inp.value, clip[key])));

        wrap.append(lbl, minusBtn, inp, plusBtn);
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

  function populateWorkspace(data) {
    state.analysis = data;
    state.clips = (data.clips || []).map((c) => ({ ...c, enabled: c.enabled !== false }));

    els.videoThumb.src = data.video.thumbnail || "";
    els.videoTitle.textContent = data.video.title;
    els.videoChannel.textContent = data.video.channel;
    els.overallSummary.textContent = data.overall_summary || "";
    els.shortTitleInput.value = data.short_title || data.video.title.slice(0, 60);

    els.modeUsedBadge.textContent =
      data.analysis_mode_used === "ai" ? "ИИ-анализ (Gemini)" : "Локальный анализ";
    els.durationBadge.textContent = `Оригинал: ${formatTime(data.video.duration)}`;

    if (data.video.has_transcript) {
      els.transcriptBadge.textContent = `Субтитры: ${data.video.transcript_language || "есть"}`;
      els.burnSubtitlesToggle.disabled = false;
      els.burnSubtitlesToggle.checked = true;
      state.burnSubtitles = true;
      els.subtitleOptionsBox.classList.remove("hidden");
      els.subtitlesHint.textContent = "Динамичные подписи из транскрипта";
    } else {
      els.transcriptBadge.textContent = "Без субтитров";
      els.burnSubtitlesToggle.checked = false;
      els.burnSubtitlesToggle.disabled = true;
      state.burnSubtitles = false;
      els.subtitleOptionsBox.classList.add("hidden");
      els.subtitlesHint.textContent = "У этого видео нет субтитров на YouTube";
    }

    els.heatmapBadge.classList.toggle("hidden", !data.video.has_heatmap);

    if (data.notice) {
      els.analyzeNotice.textContent = data.notice;
      els.analyzeNotice.classList.remove("hidden");
    } else {
      els.analyzeNotice.classList.add("hidden");
    }

    els.outputPreviewBox.classList.add("hidden");
    els.renderProgressBox.classList.add("hidden");
    showError(els.renderError, "");

    els.workspace.classList.remove("hidden");
    renderClipsList();
    renderTimeline();
  }

  // Analyze submit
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
          mode: els.analysisMode.value,
          gemini_api_key: getSavedKey() || null,
          gemini_model: getSavedModel(),
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || "Не удалось проанализировать видео.");
      }
      populateWorkspace(data);
    } catch (err) {
      showError(els.analyzeError, err.message || "Ошибка при обращении к серверу.");
    } finally {
      els.analyzeBtn.disabled = false;
      els.analyzeSpinner.classList.add("hidden");
      els.analyzeBtn.querySelector(".btn-label").textContent = "Анализировать видео";
    }
  });

  // URL clear button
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
    const lastEnd = state.clips.length ? state.clips[state.clips.length - 1].end : 0;
    const start = Math.min(Math.max(0, lastEnd + 2), Math.max(0, dur - 10));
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

  // Auto-trim clips to <= 58s
  els.autoTrimBtn.addEventListener("click", () => {
    const enabled = state.clips.filter((c) => c.enabled);
    if (!enabled.length) return;
    const target = 58.0;
    const total = enabled.reduce((s, c) => s + (c.end - c.start), 0);
    if (total <= target) return;
    const ratio = target / total;
    enabled.forEach((c) => {
      const newLen = Math.max(3.0, Math.floor((c.end - c.start) * ratio * 10) / 10);
      c.end = Math.round((c.start + newLen) * 10) / 10;
    });
    renderClipsList();
    renderTimeline();
  });

  // Segmented controls
  els.aspectRatioGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.aspectRatio = btn.dataset.value;
    els.aspectRatioGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    els.cropModeGroup.classList.toggle("hidden", state.aspectRatio !== "9:16");
  });

  els.cropModeButtons.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.cropMode = btn.dataset.value;
    els.cropModeButtons.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
  });

  els.burnSubtitlesToggle.addEventListener("change", () => {
    state.burnSubtitles = els.burnSubtitlesToggle.checked;
    els.subtitleOptionsBox.classList.toggle("hidden", !state.burnSubtitles);
  });

  els.subtitleStyleGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.subtitleStyle = btn.dataset.value;
    els.subtitleStyleGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
  });

  els.subtitlePosGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-btn");
    if (!btn) return;
    state.subtitlePosition = btn.dataset.value;
    els.subtitlePosGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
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

  const uniqCheckBindings = [
    [els.uniqColor, "color_grade"],
    [els.uniqZoom, "zoom_crop"],
    [els.uniqFlip, "mirror_flip"],
    [els.uniqPitch, "audio_pitch"],
    [els.uniqProgress, "progress_bar"],
    [els.uniqBanner, "top_hook_banner"],
    [els.uniqMeta, "strip_metadata"],
  ];

  uniqCheckBindings.forEach(([el, key]) => {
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

  // Render pipeline
  async function startRender() {
    if (!state.analysis) return;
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
          short_title: els.shortTitleInput.value.trim() || state.analysis.short_title,
          clips: selected,
          aspect_ratio: state.aspectRatio,
          crop_mode: state.cropMode,
          burn_subtitles: state.burnSubtitles,
          subtitle_style: state.subtitleStyle,
          subtitle_position: state.subtitlePosition,
          uniqualization: state.uniq,
          transcript: state.analysis.transcript || [],
        }),
      });
      const job = await resp.json();
      if (!resp.ok) {
        throw new Error(job.detail || "Не удалось запустить рендер.");
      }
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

  // History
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
    } catch (_) {
      // Ignore silent history errors
    }
  }

  // Settings Modal
  function openSettings() {
    els.geminiKeyInput.value = getSavedKey();
    els.geminiModelSelect.value = getSavedModel();
    els.geminiKeyInput.type = "password";
    els.toggleKeyVisibility.textContent = "Показать";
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
    if (key) {
      localStorage.setItem(STORAGE_KEY, key);
    } else {
      localStorage.removeItem(STORAGE_KEY);
    }
    localStorage.setItem(STORAGE_MODEL, els.geminiModelSelect.value);
    refreshAiStatusPill();
    closeSettings();
  });

  // Init
  async function init() {
    refreshAiStatusPill();
    try {
      const resp = await fetch("/api/health");
      if (resp.ok) {
        const data = await resp.json();
        state.hasEnvGeminiKey = Boolean(data.has_env_gemini_key);
        refreshAiStatusPill();
      }
    } catch (_) {}
    loadHistory();
  }

  init();
})();
