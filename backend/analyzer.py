from __future__ import annotations

import json
import os
import re
import uuid
from typing import Optional

import httpx

from .models import (
    ChapterInfo,
    ClipSegment,
    HeatmapPoint,
    TranscriptCue,
    VideoMeta,
)


HOOK_WORDS = {
    # Russian
    "главное", "секрет", "почему", "ошибка", "ошибки", "факт", "факты", "важно",
    "результат", "итог", "вывод", "топ", "лучший", "лучшее", "никогда", "всегда",
    "внимание", "представьте", "оказывается", "на самом деле", "проблема", "решение",
    "работает", "миф", "правда", "шок", "удивительно", "совет", "лайфхак", "деньги",
    "история", "самый", "самое", "сразу", "быстро", "способ",
    # Ukrainian
    "головне", "чому", "помилка", "важливо", "висновок", "насправді", "порада",
    "найкращий", "ніколи", "завжди", "рішення", "історія",
    # English
    "secret", "why", "mistake", "important", "truth", "actually", "never", "always",
    "best", "worst", "crazy", "insane", "reason", "tip", "hack", "problem", "solution",
    "imagine", "remember", "surprising", "fact", "result", "lesson", "key", "stop",
    "wait", "listen", "here's", "how",
}

PENALTY_PHRASES = (
    "подписывай", "подпишись", "подпишитесь", "ставьте лайк", "поставь лайк",
    "колокольчик", "ссылка в описании", "промокод", "спонсор", "реклама",
    "підписуйтесь", "ставте лайк", "посилання в описі",
    "subscribe", "hit the bell", "like and subscribe", "sponsored by", "sponsor",
    "link in the description", "promo code", "patreon", "merch", "thanks for watching",
    "see you in the next", "увидимся в следующем",
)


def _format_ts(sec: float) -> str:
    sec = max(0, int(round(sec)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _excerpt_for_range(transcript: list[TranscriptCue], start: float, end: float, max_chars: int = 220) -> str:
    if not transcript:
        return ""
    parts = [c.text for c in transcript if c.end > start and c.start < end]
    joined = " ".join(parts).strip()
    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rstrip() + "…"
    return joined


def _heatmap_score(heatmap: list[HeatmapPoint], start: float, end: float) -> float:
    if not heatmap or end <= start:
        return 0.0
    total_w = 0.0
    weighted_sum = 0.0
    for pt in heatmap:
        ov = min(end, pt.end_time) - max(start, pt.start_time)
        if ov > 0:
            weighted_sum += ov * pt.value
            total_w += ov
    return (weighted_sum / total_w) if total_w > 0 else 0.0


def _sanitize_and_trim_clips(
    raw_clips: list[ClipSegment],
    duration: float,
    max_total: float,
    transcript: list[TranscriptCue],
) -> list[ClipSegment]:
    """Clamp timestamps, remove invalid/overlapping ranges, and cap total duration <= max_total."""
    valid: list[ClipSegment] = []
    for clip in raw_clips:
        s = max(0.0, min(duration - 1.0, float(clip.start)))
        e = max(s + 2.0, min(duration, float(clip.end)))
        if e - s < 2.5:
            continue
        clip.start = round(s, 2)
        clip.end = round(e, 2)
        if not clip.excerpt:
            clip.excerpt = _excerpt_for_range(transcript, clip.start, clip.end)
        valid.append(clip)

    # Sort chronologically and merge/skip heavy overlaps
    valid.sort(key=lambda c: c.start)
    deduped: list[ClipSegment] = []
    for clip in valid:
        if deduped and clip.start < deduped[-1].end - 1.0:
            # Keep higher-scoring clip if overlapping
            if clip.score > deduped[-1].score:
                deduped[-1] = clip
            continue
        if deduped and clip.start < deduped[-1].end:
            clip.start = round(deduped[-1].end, 2)
            if clip.end - clip.start < 2.5:
                continue
        deduped.append(clip)

    # Enforce hard cap <= max_total (<= 60s)
    total = sum(c.end - c.start for c in deduped)
    if total > max_total and deduped:
        # First drop lowest-scored clips if we have > 1 clip and total far exceeds max_total
        by_score = sorted(range(len(deduped)), key=lambda idx: deduped[idx].score)
        keep_mask = [True] * len(deduped)
        for idx in by_score:
            if sum(deduped[i].end - deduped[i].start for i in range(len(deduped)) if keep_mask[i]) <= max_total:
                break
            if sum(keep_mask) > 1:
                keep_mask[idx] = False
        deduped = [deduped[i] for i in range(len(deduped)) if keep_mask[i]]

        # Trim proportionally or from the tail if still > max_total
        total = sum(c.end - c.start for c in deduped)
        if total > max_total:
            overflow = total - max_total
            for clip in reversed(deduped):
                if overflow <= 0:
                    break
                reducible = max(0.0, (clip.end - clip.start) - 5.0)
                cut = min(reducible, overflow)
                clip.end = round(clip.end - cut, 2)
                overflow -= cut
            # Final hard clamp if single clip still > max_total
            if sum(c.end - c.start for c in deduped) > max_total and deduped:
                deduped[-1].end = round(deduped[-1].start + max(3.0, max_total - sum(c.end - c.start for c in deduped[:-1])), 2)

    return deduped


def _build_compact_transcript(transcript: list[TranscriptCue], max_chars: int = 24000) -> str:
    """Group cues into ~6-second lines with timestamps so Gemini gets rich context cheaply."""
    if not transcript:
        return ""
    lines: list[str] = []
    bucket_start = transcript[0].start
    bucket_texts: list[str] = []
    bucket_end = transcript[0].end

    for cue in transcript:
        if cue.start - bucket_start >= 6.0 and bucket_texts:
            lines.append(f"[{bucket_start:.1f}-{bucket_end:.1f}] {' '.join(bucket_texts)}")
            bucket_start = cue.start
            bucket_texts = [cue.text]
            bucket_end = cue.end
        else:
            bucket_texts.append(cue.text)
            bucket_end = cue.end
    if bucket_texts:
        lines.append(f"[{bucket_start:.1f}-{bucket_end:.1f}] {' '.join(bucket_texts)}")

    full = "\n".join(lines)
    if len(full) <= max_chars:
        return full

    # Uniformly sample lines across the whole video so long videos stay within budget
    step = max(2, len(lines) // (max_chars // 90))
    sampled = lines[::step]
    return "\n".join(sampled)[:max_chars]


async def analyze_with_gemini(
    video: VideoMeta,
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    chapters: list[ChapterInfo],
    target_duration: int,
    api_key: str,
    model: str = "gemini-2.5-flash",
) -> tuple[str, str, list[ClipSegment]]:
    max_total = min(60, max(15, target_duration))

    # Build top heatmap peaks summary
    heatmap_summary = ""
    if heatmap:
        top_pts = sorted(heatmap, key=lambda p: p.value, reverse=True)[:8]
        heatmap_summary = ", ".join(
            f"{p.start_time:.0f}-{p.end_time:.0f}s (interest {int(p.value * 100)}%)"
            for p in top_pts
        )

    chapters_summary = ""
    if chapters:
        chapters_summary = "\n".join(
            f"- [{c.start_time:.0f}s-{c.end_time:.0f}s] {c.title}" for c in chapters[:25]
        )

    compact_tx = _build_compact_transcript(transcript)

    prompt = f"""Ты опытный режиссёр монтажа YouTube Shorts / Reels / TikTok.
Проанализируй это YouTube-видео и выбери от 1 до 4 самых сильных, цепляющих фрагментов для нарезки в ролик длительностью до {max_total} секунд (строго не больше {max_total} секунд в сумме!).

Метаданные видео:
- Название: {video.title}
- Канал: {video.channel}
- Общая длительность: {video.duration:.1f} секунд ({_format_ts(video.duration)})
{f'- Пики интереса зрителей (Most Replayed): {heatmap_summary}' if heatmap_summary else ''}
{f'- Главы видео:\n{chapters_summary}' if chapters_summary else ''}

Транскрипт с таймкодами (в секундах):
{compact_tx if compact_tx else '(Субтитры отсутствуют — ориентируйся на название, главы и пики интереса.)'}

Правила выбора:
1. Первый фрагмент должен быть сильным хуком (интрига, вопрос, неожиданный факт или кульминация).
2. Выбирай завершённые мысли — не обрывай предложения на полуслове.
3. Избегай рекламы, спонсорских вставок, «подписывайтесь на канал» и пустых пауз.
4. Суммарная длительность всех фрагментов должна быть от {max(12, max_total - 15)} до {max_total} секунд (если видео само короче {max_total} сек, верни 1 фрагмент на всё лучшее видео).
5. Таймкоды start и end указывай в секундах (числа), строго в пределах от 0 до {video.duration:.1f}.
6. Все названия и пояснения пиши на русском языке (коротко и понятно).

Верни строго JSON по схеме:
{{
  "short_title": "Короткий цепляющий заголовок для Shorts (до 60 символов)",
  "overall_summary": "Краткая суть оригинального видео в 1-2 предложениях",
  "clips": [
    {{
      "start": 12.5,
      "end": 31.0,
      "title": "Короткое название фрагмента",
      "reason": "Почему этот момент цепляет зрителя",
      "score": 94
    }}
  ]
}}"""

    models_to_try = [model]
    for fallback in ("gemini-2.5-flash", "gemini-2.0-flash"):
        if fallback not in models_to_try:
            models_to_try.append(fallback)

    last_error: Optional[Exception] = None
    data: Optional[dict] = None

    async with httpx.AsyncClient(timeout=40.0) as client:
        for mdl in models_to_try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent"
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.4,
                    "responseMimeType": "application/json",
                },
            }
            try:
                resp = await client.post(url, params={"key": api_key}, json=payload)
                if resp.status_code == 200:
                    body = resp.json()
                    raw_text = (
                        body.get("candidates", [{}])[0]
                        .get("content", {})
                        .get("parts", [{}])[0]
                        .get("text", "")
                    )
                    if raw_text:
                        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip())
                        data = json.loads(cleaned)
                        break
                else:
                    err_msg = resp.text[:250]
                    last_error = RuntimeError(f"Gemini API ({mdl}) вернул {resp.status_code}: {err_msg}")
                    if resp.status_code in (400, 401, 403):
                        # Invalid key or permissions - don't retry other models
                        break
            except Exception as exc:
                last_error = exc

    if not data or not isinstance(data.get("clips"), list) or not data["clips"]:
        raise RuntimeError(str(last_error or "Gemini не вернул список фрагментов."))

    clips: list[ClipSegment] = []
    for item in data["clips"]:
        try:
            clips.append(
                ClipSegment(
                    id=uuid.uuid4().hex[:8],
                    start=float(item["start"]),
                    end=float(item["end"]),
                    title=str(item.get("title") or "Ключевой момент"),
                    reason=str(item.get("reason") or "Выбрано ИИ как сильный фрагмент"),
                    score=max(1, min(100, int(item.get("score", 85)))),
                    excerpt=_excerpt_for_range(transcript, float(item["start"]), float(item["end"])),
                )
            )
        except Exception:
            continue

    clips = _sanitize_and_trim_clips(clips, video.duration, float(max_total), transcript)
    if not clips:
        raise RuntimeError("Не удалось извлечь корректные таймкоды из ответа ИИ.")

    short_title = str(data.get("short_title") or video.title[:60]).strip()
    summary = str(data.get("overall_summary") or f"Автоматическая нарезка лучших моментов из «{video.title}».").strip()
    return short_title, summary, clips


def analyze_locally(
    video: VideoMeta,
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    chapters: list[ChapterInfo],
    target_duration: int,
) -> tuple[str, str, list[ClipSegment]]:
    """Heuristic local highlight detector using YouTube Heatmap + transcript signals."""
    duration = video.duration
    max_total = float(min(60, max(15, target_duration)))

    # If the video is already <= target_duration, return it as one clean clip
    if duration <= max_total:
        clip = ClipSegment(
            id=uuid.uuid4().hex[:8],
            start=0.0,
            end=round(duration, 2),
            title="Полное видео (уже до 1 минуты)",
            reason="Оригинальное видео уже укладывается в выбранный лимит длительности.",
            score=95,
            excerpt=_excerpt_for_range(transcript, 0.0, duration),
        )
        short_title = video.title[:60]
        summary = f"Видео «{video.title}» уже короче {int(max_total)} сек — подготовлено к формату Shorts/Reels."
        return short_title, summary, [clip]

    # Desired clip count & window duration
    desired_clips = 3 if max_total >= 40 else 2
    if duration < 90:
        desired_clips = 2
    window_len = max(12.0, min(22.0, max_total / desired_clips))

    candidates: list[dict] = []

    if transcript:
        # Build sliding windows aligned to transcript cues
        step = max(4.0, window_len / 2.5)
        cursor = 0.0 if duration < 120 else min(10.0, duration * 0.05)
        end_limit = duration - 4.0 if duration > 90 else duration

        while cursor < end_limit - 6.0:
            win_end = min(duration, cursor + window_len)
            cues_in = [c for c in transcript if c.end > cursor and c.start < win_end]
            if not cues_in:
                cursor += step
                continue

            # Snap cleanly to first and last cue boundaries
            s = max(0.0, cues_in[0].start)
            e = min(duration, cues_in[-1].end)
            if e - s < 7.0:
                e = min(duration, s + window_len)
            if e - s > window_len + 6.0:
                e = round(s + window_len, 2)

            text = " ".join(c.text for c in cues_in)
            lower = text.lower()
            words = re.findall(r"[\wа-яА-ЯёЁіїєґІЇЄҐ']+", lower)
            word_count = len(words)
            wps = word_count / max(1.0, e - s)

            # Signal 1: Speech activity & density (ideal 1.8 - 3.5 wps)
            pace_score = min(25.0, wps * 8.5)

            # Signal 2: Hook keywords & numbers & expressiveness
            hook_hits = sum(1 for w in words if w in HOOK_WORDS)
            punct_hits = text.count("?") * 2 + text.count("!") * 1.5
            num_hits = min(3, len(re.findall(r"\b\d+[.,]?\d*%?\b", text)))
            content_score = min(35.0, hook_hits * 5.0 + punct_hits * 3.0 + num_hits * 3.5)

            # Signal 3: YouTube Heatmap ("Most Replayed")
            hm = _heatmap_score(heatmap, s, e)
            hm_score = hm * 45.0

            # Signal 4: Chapter bonus (near start of a chapter)
            ch_bonus = 0.0
            ch_name = ""
            for ch in chapters:
                if abs(ch.start_time - s) <= 10.0:
                    ch_bonus = 8.0
                    ch_name = ch.title
                    break

            # Signal 5: Penalty for intro/outro/sponsor phrases
            penalty = 0.0
            for phrase in PENALTY_PHRASES:
                if phrase in lower:
                    penalty += 25.0
            if duration > 180 and s > duration * 0.9:
                penalty += 15.0

            total_score = pace_score + content_score + hm_score + ch_bonus - penalty

            reasons: list[str] = []
            if hm >= 0.55:
                reasons.append(f"Пик интереса зрителей YouTube ({int(hm * 100)}%)")
            if hook_hits >= 2:
                reasons.append("Содержит ключевые смысловые маркеры")
            if "?" in text or "!" in text:
                reasons.append("Эмоциональный акцент / сильный вопрос")
            if ch_name:
                reasons.append(f"Начало главы «{ch_name[:35]}»")
            if not reasons:
                reasons.append("Плотная и динамичная речь без пауз")

            title = ch_name[:48] if ch_name else _make_title_from_text(text, len(candidates) + 1)
            candidates.append(
                {
                    "start": round(s, 2),
                    "end": round(e, 2),
                    "raw_score": total_score,
                    "title": title,
                    "reason": " • ".join(reasons[:2]),
                    "excerpt": _excerpt_for_range(transcript, s, e),
                }
            )
            cursor += step

    elif heatmap:
        # Heatmap-only mode (no subtitles available)
        sorted_hm = sorted(heatmap, key=lambda p: p.value, reverse=True)
        for idx, pt in enumerate(sorted_hm):
            center = (pt.start_time + pt.end_time) / 2.0
            s = max(0.0, center - window_len * 0.45)
            e = min(duration, s + window_len)
            candidates.append(
                {
                    "start": round(s, 2),
                    "end": round(e, 2),
                    "raw_score": pt.value * 100.0,
                    "title": f"Пик интереса #{idx + 1}",
                    "reason": f"Момент с максимальным количеством пересмотров на YouTube ({int(pt.value * 100)}%).",
                    "excerpt": "",
                }
            )

    # Fallback if neither transcript nor heatmap gave enough candidates
    if not candidates:
        anchors = [0.12, 0.46, 0.74][:desired_clips]
        labels = ["Завязка / Хук", "Основная мысль", "Кульминация"]
        for i, frac in enumerate(anchors):
            s = max(0.0, min(duration - window_len, duration * frac))
            e = min(duration, s + window_len)
            candidates.append(
                {
                    "start": round(s, 2),
                    "end": round(e, 2),
                    "raw_score": 78.0 - i * 3.0,
                    "title": labels[i] if i < len(labels) else f"Фрагмент #{i + 1}",
                    "reason": "Сбалансированная выборка по структуре видео (субтитры и heatmap недоступны).",
                    "excerpt": "",
                }
            )

    # Greedy non-overlapping top selection up to max_total
    candidates.sort(key=lambda c: c["raw_score"], reverse=True)
    max_raw = max(c["raw_score"] for c in candidates) or 1.0
    min_raw = min(c["raw_score"] for c in candidates)
    spread = max(1.0, max_raw - min_raw)

    picked: list[ClipSegment] = []
    used_dur = 0.0
    min_gap = max(3.0, min(12.0, duration * 0.04))

    for cand in candidates:
        c_dur = cand["end"] - cand["start"]
        if any(not (cand["end"] + min_gap <= p.start or cand["start"] >= p.end + min_gap) for p in picked):
            continue
        if used_dur + c_dur > max_total + 1.5:
            remaining = max_total - used_dur
            if remaining >= 8.0 and len(picked) < desired_clips:
                cand = {**cand, "end": round(cand["start"] + remaining, 2)}
                c_dur = cand["end"] - cand["start"]
            else:
                continue

        norm_score = int(round(72 + 26 * ((cand["raw_score"] - min_raw) / spread)))
        picked.append(
            ClipSegment(
                id=uuid.uuid4().hex[:8],
                start=cand["start"],
                end=cand["end"],
                title=cand["title"],
                reason=cand["reason"],
                score=max(60, min(98, norm_score)),
                excerpt=cand["excerpt"],
            )
        )
        used_dur += c_dur
        if len(picked) >= desired_clips or used_dur >= max_total - 2.0:
            break

    picked = _sanitize_and_trim_clips(picked, duration, max_total, transcript)
    short_title = video.title[:60]

    signals = []
    if heatmap:
        signals.append("кривой пересмотров YouTube (Heatmap)")
    if transcript:
        signals.append("анализу текста субтитров")
    if chapters:
        signals.append("главам видео")
    signal_desc = " и ".join(signals) if signals else "структурной разметке ролика"
    summary = (
        f"Локальный анализ по {signal_desc}: отобрано {len(picked)} фрагм. "
        f"общей длительностью {sum(c.end - c.start for c in picked):.0f} сек."
    )
    return short_title, summary, picked


def _make_title_from_text(text: str, idx: int) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return f"Момент #{idx}"
    # Grab first clause up to punctuation or 6 words
    first = re.split(r"[.!?]", cleaned)[0].strip()
    words = first.split()
    snippet = " ".join(words[:6])
    if len(snippet) > 46:
        snippet = snippet[:45].rstrip() + "…"
    elif len(words) > 6:
        snippet += "…"
    return snippet[0].upper() + snippet[1:] if snippet else f"Момент #{idx}"


async def analyze_video(
    video: VideoMeta,
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    chapters: list[ChapterInfo],
    target_duration: int = 55,
    mode: str = "auto",
    gemini_api_key: Optional[str] = None,
    gemini_model: str = "gemini-2.5-flash",
) -> tuple[str, Optional[str], str, str, list[ClipSegment]]:
    """
    Returns: (analysis_mode_used, notice, short_title, overall_summary, clips)
    """
    effective_key = (gemini_api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()

    if mode in ("auto", "ai") and effective_key:
        try:
            short_title, summary, clips = await analyze_with_gemini(
                video=video,
                transcript=transcript,
                heatmap=heatmap,
                chapters=chapters,
                target_duration=target_duration,
                api_key=effective_key,
                model=gemini_model,
            )
            return "ai", None, short_title, summary, clips
        except Exception as exc:
            if mode == "ai":
                # Still fall back gracefully but explain why!
                short_title, summary, clips = analyze_locally(
                    video=video,
                    transcript=transcript,
                    heatmap=heatmap,
                    chapters=chapters,
                    target_duration=target_duration,
                )
                return (
                    "local",
                    f"ИИ-анализ не сработал ({exc}). Использован локальный режим.",
                    short_title,
                    summary,
                    clips,
                )
            short_title, summary, clips = analyze_locally(
                video=video,
                transcript=transcript,
                heatmap=heatmap,
                chapters=chapters,
                target_duration=target_duration,
            )
            return (
                "local",
                f"Переключение на локальный анализ (Gemini: {exc}).",
                short_title,
                summary,
                clips,
            )

    notice = None
    if mode == "ai" and not effective_key:
        notice = "API-ключ Gemini не задан — выполнен локальный анализ. Добавьте ключ в настройках для ИИ-режима."

    short_title, summary, clips = analyze_locally(
        video=video,
        transcript=transcript,
        heatmap=heatmap,
        chapters=chapters,
        target_duration=target_duration,
    )
    return "local", notice, short_title, summary, clips
