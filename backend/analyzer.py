from __future__ import annotations

import json
import os
import re
import uuid
from typing import Optional

import httpx

from .models import (
    DEFAULT_GEMINI_MODEL,
    NICHE_PRESETS,
    ChapterInfo,
    ClipSegment,
    HeatmapPoint,
    ShortPack,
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

LEGACY_MODEL_PREFIXES = ("gemini-2.5", "gemini-2.0", "gemini-1.5", "gemini-1.0")


def normalize_gemini_model(model: Optional[str]) -> tuple[str, Optional[str]]:
    raw = (model or "").strip()
    if not raw:
        return DEFAULT_GEMINI_MODEL, None
    lower = raw.lower()
    if any(lower.startswith(prefix) for prefix in LEGACY_MODEL_PREFIXES):
        return (
            DEFAULT_GEMINI_MODEL,
            f"Устаревшая модель «{raw}» автоматически заменена на {DEFAULT_GEMINI_MODEL}.",
        )
    return raw, None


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
        s = max(0.0, min(max(0.0, duration - 1.0), float(clip.start)))
        e = max(s + 2.0, min(duration, float(clip.end)))
        if e - s < 2.0:
            continue
        clip.start = round(s, 2)
        clip.end = round(e, 2)
        if not clip.excerpt:
            clip.excerpt = _excerpt_for_range(transcript, clip.start, clip.end)
        valid.append(clip)

    valid.sort(key=lambda c: c.start)
    deduped: list[ClipSegment] = []
    for clip in valid:
        if deduped and clip.start < deduped[-1].end - 1.0:
            if clip.score > deduped[-1].score:
                deduped[-1] = clip
            continue
        if deduped and clip.start < deduped[-1].end:
            clip.start = round(deduped[-1].end, 2)
            if clip.end - clip.start < 2.0:
                continue
        deduped.append(clip)

    total = sum(c.end - c.start for c in deduped)
    if total > max_total and deduped:
        by_score = sorted(range(len(deduped)), key=lambda idx: deduped[idx].score)
        keep_mask = [True] * len(deduped)
        for idx in by_score:
            if sum(deduped[i].end - deduped[i].start for i in range(len(deduped)) if keep_mask[i]) <= max_total:
                break
            if sum(keep_mask) > 1:
                keep_mask[idx] = False
        deduped = [deduped[i] for i in range(len(deduped)) if keep_mask[i]]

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
            if sum(c.end - c.start for c in deduped) > max_total and deduped:
                others = sum(c.end - c.start for c in deduped[:-1])
                deduped[-1].end = round(deduped[-1].start + max(3.0, max_total - others), 2)

    return deduped


def _build_compact_transcript(transcript: list[TranscriptCue], max_chars: int = 28000) -> str:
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

    step = max(2, len(lines) // (max_chars // 90))
    sampled = lines[::step]
    return "\n".join(sampled)[:max_chars]


def _extract_interaction_text(body: dict) -> str:
    """Extract final text output from Gemini Interactions API response (steps or outputs)."""
    steps = body.get("steps")
    if isinstance(steps, list):
        collected: list[str] = []
        for step in reversed(steps):
            if not isinstance(step, dict):
                continue
            if step.get("type") == "model_output":
                parts = step.get("content") or []
                step_texts = [
                    str(p.get("text", ""))
                    for p in parts
                    if isinstance(p, dict) and p.get("type") == "text" and p.get("text")
                ]
                if step_texts:
                    collected.append("".join(step_texts))
            elif collected:
                break
        if collected:
            return "".join(reversed(collected))

    outputs = body.get("outputs")
    if isinstance(outputs, list):
        texts = [
            str(o.get("text", ""))
            for o in outputs
            if isinstance(o, dict) and o.get("type") == "text" and o.get("text")
        ]
        if texts:
            return "".join(texts)

    # Fallback if wrapped differently
    if isinstance(body.get("output_text"), str):
        return body["output_text"]
    return ""


def _build_local_publishing_pack(
    short_title: str,
    video: VideoMeta,
    clips: list[ClipSegment],
    niche_preset: str = "general",
) -> tuple[str, list[str], str]:
    excerpt_hint = next((c.excerpt for c in clips if c.excerpt), "")
    desc = f"{short_title}\n\n{excerpt_hint[:160]}" if excerpt_hint else f"{short_title} — лучшие моменты из «{video.title}»."

    niche_tags = {
        "podcast": ["#подкаст", "#интервью", "#инсайты"],
        "humor": ["#юмор", "#смешное", "#приколы"],
        "education": ["#обучение", "#лайфхаки", "#факты"],
        "business": ["#бизнес", "#мотивация", "#деньги"],
        "general": ["#хайлайты", "#интересное", "#видео"],
        "custom": ["#хайлайты", "#контент"],
    }
    tags = ["#shorts", "#reels", "#tiktok"] + niche_tags.get(niche_preset, niche_tags["general"])
    # Extract 1-2 meaningful keywords from video title
    words = re.findall(r"[а-яА-ЯёЁa-zA-Z0-9]{4,}", video.title.lower())
    stop = {"видео", "youtube", "shorts", "очень", "просто", "этого", "через", "почему", "about", "with", "that", "this"}
    for w in words:
        if w not in stop:
            tag = f"#{w}"
            if tag not in tags:
                tags.append(tag)
            if len(tags) >= 7:
                break

    pinned = "А что вы думаете об этом моменте? Напишите в комментариях 👇"
    return desc.strip(), tags[:7], pinned


def _build_gemini_response_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "overall_summary": {"type": "string"},
            "shorts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "short_title": {"type": "string"},
                        "summary": {"type": "string"},
                        "description": {"type": "string"},
                        "hashtags": {"type": "array", "items": {"type": "string"}},
                        "pinned_comment": {"type": "string"},
                        "score": {"type": "integer"},
                        "clips": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "start": {"type": "number"},
                                    "end": {"type": "number"},
                                    "title": {"type": "string"},
                                    "reason": {"type": "string"},
                                    "score": {"type": "integer"},
                                },
                                "required": ["start", "end", "title", "reason", "score"],
                            },
                        },
                    },
                    "required": ["short_title", "summary", "description", "hashtags", "pinned_comment", "score", "clips"],
                },
            },
        },
        "required": ["overall_summary", "shorts"],
    }


async def analyze_with_gemini(
    video: VideoMeta,
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    chapters: list[ChapterInfo],
    target_duration: int,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    shorts_count: int = 1,
    niche_preset: str = "general",
    custom_prompt: Optional[str] = None,
) -> tuple[str, str, list[ClipSegment], list[ShortPack]]:
    max_total = min(60, max(15, target_duration))
    requested_packs = max(1, min(5, int(shorts_count or 1)))
    if video.duration <= max_total * 1.2:
        requested_packs = 1

    heatmap_summary = ""
    if heatmap:
        top_pts = sorted(heatmap, key=lambda p: p.value, reverse=True)[:10]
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

    pack_instruction = (
        f"Подбери ровно 1 самый сильный ролик Shorts (из 1–4 фрагментов) длительностью до {max_total} секунд."
        if requested_packs == 1
        else (
            f"Подбери {requested_packs} РАЗНЫХ, НЕПЕРЕСЕКАЮЩИХСЯ по смыслу и таймкодам роликов Shorts "
            f"(отсортируй от самого вирального к менее виральному). Каждый ролик состоит из 1–3 фрагментов "
            f"суммарной длительностью до {max_total} секунд."
        )
    )

    heatmap_line = f"- Пики интереса зрителей (Most Replayed): {heatmap_summary}" if heatmap_summary else ""
    chapters_line = f"- Главы видео:\n{chapters_summary}" if chapters_summary else ""

    preset_info = NICHE_PRESETS.get(niche_preset, NICHE_PRESETS["general"])
    niche_guidance = (custom_prompt or "").strip() if niche_preset == "custom" else preset_info.get("instruction", "")
    if custom_prompt and custom_prompt.strip() and niche_preset != "custom":
        niche_guidance = f"{niche_guidance} Дополнительно: {custom_prompt.strip()}"
    style_line = f"\nСтиль / фокус канала: {niche_guidance}" if niche_guidance else ""

    prompt = f"""Ты опытный режиссёр монтажа и SMM-продюсер YouTube Shorts / Reels / TikTok.
Проанализируй это видео. {pack_instruction}{style_line}

Метаданные видео:
- Название: {video.title}
- Канал: {video.channel}
- Общая длительность: {video.duration:.1f} секунд ({_format_ts(video.duration)})
{heatmap_line}
{chapters_line}

Транскрипт с таймкодами (в секундах):
{compact_tx if compact_tx else '(Субтитры отсутствуют — ориентируйся на название, главы и пики интереса.)'}

Правила выбора:
1. Первый фрагмент каждого ролика должен быть сильным хуком (интрига, вопрос, неожиданный факт или кульминация).
2. Выбирай завершённые мысли — не обрывай предложения на полуслове.
3. Избегай рекламы, спонсорских вставок, «подписывайтесь на канал» и пустых пауз.
4. Суммарная длительность фрагментов внутри одного ролика: от {max(12, max_total - 15)} до {max_total} секунд (если видео само короче {max_total} сек, верни 1 ролик с 1 фрагментом).
5. Таймкоды start и end указывай в секундах (числа), строго в пределах от 0 до {video.duration:.1f}.
6. Для каждого ролика напиши цепляющий short_title (до 60 символов), короткое описание (description), 4–7 релевантных хэштегов (hashtags, начиная с #) и вовлекающий закреплённый комментарий-вопрос (pinned_comment).
7. Все тексты пиши на русском языке и верни строго валидный JSON по заданной схеме."""

    models_to_try = [model]
    for fallback in (DEFAULT_GEMINI_MODEL, "gemini-3.5-flash-lite"):
        if fallback not in models_to_try:
            models_to_try.append(fallback)

    last_error: Optional[Exception] = None
    data: Optional[dict] = None
    schema = _build_gemini_response_schema()

    async with httpx.AsyncClient(timeout=55.0) as client:
        for mdl in models_to_try:
            url = "https://generativelanguage.googleapis.com/v1/interactions"
            payload = {
                "model": mdl,
                "input": prompt,
                "store": False,
                "generation_config": {"temperature": 0.4},
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema,
                },
            }
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            }
            try:
                resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code == 200:
                    body = resp.json()
                    raw_text = _extract_interaction_text(body)
                    if raw_text:
                        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip())
                        data = json.loads(cleaned)
                        break
                    last_error = RuntimeError(f"Gemini API ({mdl}) вернул пустой ответ.")
                else:
                    err_msg = resp.text[:260]
                    last_error = RuntimeError(f"Gemini API ({mdl}) вернул {resp.status_code}: {err_msg}")
                    if resp.status_code in (400, 401, 403):
                        break
            except Exception as exc:
                last_error = exc

    if not data:
        raise RuntimeError(str(last_error or "Gemini не вернул корректный ответ."))

    raw_shorts = data.get("shorts")
    if not isinstance(raw_shorts, list) or not raw_shorts:
        # Backward safety if model returned flat clips
        if isinstance(data.get("clips"), list) and data["clips"]:
            raw_shorts = [
                {
                    "short_title": data.get("short_title") or video.title[:60],
                    "summary": data.get("overall_summary") or "",
                    "score": 90,
                    "clips": data["clips"],
                }
            ]
        else:
            raise RuntimeError(str(last_error or "Gemini не вернул список шортсов."))

    packs: list[ShortPack] = []
    for idx, sh in enumerate(raw_shorts[:requested_packs]):
        if not isinstance(sh, dict):
            continue
        raw_clips = sh.get("clips") or []
        clips: list[ClipSegment] = []
        for item in raw_clips:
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

        sanitized = _sanitize_and_trim_clips(clips, video.duration, float(max_total), transcript)
        if not sanitized:
            continue

        avg_score = int(round(sum(c.score for c in sanitized) / len(sanitized)))
        p_title = str(sh.get("short_title") or f"{video.title[:48]} #{idx + 1}").strip()[:72]
        fb_desc, fb_tags, fb_pin = _build_local_publishing_pack(p_title, video, sanitized, niche_preset=niche_preset)
        raw_tags = sh.get("hashtags")
        tags = (
            [t if str(t).startswith("#") else f"#{t}" for t in raw_tags if str(t).strip()][:8]
            if isinstance(raw_tags, list) and raw_tags
            else fb_tags
        )
        packs.append(
            ShortPack(
                pack_id=f"pack_{uuid.uuid4().hex[:6]}",
                short_title=p_title,
                summary=str(sh.get("summary") or f"Подборка #{idx + 1} лучших моментов.").strip(),
                score=max(1, min(100, int(sh.get("score", avg_score)))),
                clips=sanitized,
                description=str(sh.get("description") or fb_desc).strip(),
                hashtags=tags,
                pinned_comment=str(sh.get("pinned_comment") or fb_pin).strip(),
            )
        )

    if not packs:
        raise RuntimeError("Не удалось извлечь корректные таймкоды из ответа ИИ.")

    overall_summary = str(
        data.get("overall_summary") or f"ИИ подготовил {len(packs)} вариант(ов) шортсов из «{video.title}»."
    ).strip()
    primary = packs[0]
    return primary.short_title, overall_summary, primary.clips, packs


def _score_local_candidates(
    video: VideoMeta,
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    chapters: list[ChapterInfo],
    window_len: float,
    desired_total_windows: int,
) -> list[dict]:
    duration = video.duration
    candidates: list[dict] = []

    if transcript:
        step = max(3.5, window_len / 2.8)
        cursor = 0.0 if duration < 120 else min(10.0, duration * 0.04)
        end_limit = duration - 4.0 if duration > 90 else duration

        while cursor < end_limit - 5.0:
            win_end = min(duration, cursor + window_len)
            cues_in = [c for c in transcript if c.end > cursor and c.start < win_end]
            if not cues_in:
                cursor += step
                continue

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

            pace_score = min(25.0, wps * 8.5)
            hook_hits = sum(1 for w in words if w in HOOK_WORDS)
            punct_hits = text.count("?") * 2 + text.count("!") * 1.5
            num_hits = min(3, len(re.findall(r"\b\d+[.,]?\d*%?\b", text)))
            content_score = min(35.0, hook_hits * 5.0 + punct_hits * 3.0 + num_hits * 3.5)

            hm = _heatmap_score(heatmap, s, e)
            hm_score = hm * 45.0

            ch_bonus = 0.0
            ch_name = ""
            for ch in chapters:
                if abs(ch.start_time - s) <= 10.0:
                    ch_bonus = 8.0
                    ch_name = ch.title
                    break

            penalty = 0.0
            for phrase in PENALTY_PHRASES:
                if phrase in lower:
                    penalty += 25.0
            if duration > 180 and s > duration * 0.92:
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

    if not candidates:
        count = max(3, desired_total_windows)
        labels = ["Завязка / Хук", "Основная мысль", "Кульминация", "Яркий момент", "Вывод"]
        for i in range(count):
            frac = (i + 0.5) / (count + 0.5)
            s = max(0.0, min(max(0.0, duration - window_len), duration * frac))
            e = min(duration, s + window_len)
            candidates.append(
                {
                    "start": round(s, 2),
                    "end": round(e, 2),
                    "raw_score": 80.0 - i * 2.0,
                    "title": labels[i % len(labels)] if i < len(labels) else f"Фрагмент #{i + 1}",
                    "reason": "Сбалансированная выборка по структуре видео (субтитры и heatmap недоступны).",
                    "excerpt": "",
                }
            )

    candidates.sort(key=lambda c: c["raw_score"], reverse=True)
    return candidates


def analyze_locally(
    video: VideoMeta,
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    chapters: list[ChapterInfo],
    target_duration: int,
    shorts_count: int = 1,
    niche_preset: str = "general",
) -> tuple[str, str, list[ClipSegment], list[ShortPack]]:
    """Heuristic local highlight detector supporting 1..5 non-overlapping Shorts packs."""
    duration = video.duration
    max_total = float(min(60, max(15, target_duration)))
    requested_packs = max(1, min(5, int(shorts_count or 1)))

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
        desc, tags, pin = _build_local_publishing_pack(short_title, video, [clip], niche_preset=niche_preset)
        pack = ShortPack(
            pack_id=f"pack_{uuid.uuid4().hex[:6]}",
            short_title=short_title,
            summary=summary,
            score=95,
            clips=[clip],
            description=desc,
            hashtags=tags,
            pinned_comment=pin,
        )
        return short_title, summary, [clip], [pack]

    desired_clips_per_pack = 3 if max_total >= 40 else 2
    if duration < 90:
        desired_clips_per_pack = 2
    window_len = max(12.0, min(22.0, max_total / desired_clips_per_pack))

    # Cap pack count based on video duration
    max_possible_packs = max(1, int(duration // max(18.0, max_total * 0.7)))
    effective_packs = min(requested_packs, max_possible_packs)

    candidates = _score_local_candidates(
        video=video,
        transcript=transcript,
        heatmap=heatmap,
        chapters=chapters,
        window_len=window_len,
        desired_total_windows=effective_packs * desired_clips_per_pack,
    )

    max_raw = max(c["raw_score"] for c in candidates) or 1.0
    min_raw = min(c["raw_score"] for c in candidates)
    spread = max(1.0, max_raw - min_raw)
    min_gap = max(2.5, min(10.0, duration * 0.025))

    global_used: list[tuple[float, float]] = []
    packs: list[ShortPack] = []

    for pack_idx in range(effective_packs):
        picked: list[ClipSegment] = []
        used_dur = 0.0

        for cand in candidates:
            cs, ce = cand["start"], cand["end"]
            # Avoid overlap with clips already claimed by this or previous packs
            if any(not (ce + min_gap <= us or cs >= ue + min_gap) for us, ue in global_used):
                continue
            if any(not (ce + min_gap <= p.start or cs >= p.end + min_gap) for p in picked):
                continue

            c_dur = ce - cs
            if used_dur + c_dur > max_total + 1.5:
                remaining = max_total - used_dur
                if remaining >= 8.0 and len(picked) < desired_clips_per_pack:
                    ce = round(cs + remaining, 2)
                    c_dur = ce - cs
                else:
                    continue

            norm_score = int(round(72 + 26 * ((cand["raw_score"] - min_raw) / spread)))
            picked.append(
                ClipSegment(
                    id=uuid.uuid4().hex[:8],
                    start=cs,
                    end=ce,
                    title=cand["title"],
                    reason=cand["reason"],
                    score=max(60, min(98, norm_score)),
                    excerpt=cand["excerpt"],
                )
            )
            used_dur += c_dur
            if len(picked) >= desired_clips_per_pack or used_dur >= max_total - 2.0:
                break

        picked = _sanitize_and_trim_clips(picked, duration, max_total, transcript)
        if not picked:
            break

        for p in picked:
            global_used.append((p.start, p.end))

        pack_score = int(round(sum(c.score for c in picked) / len(picked)))
        pack_dur = sum(c.end - c.start for c in picked)
        if effective_packs == 1:
            p_title = video.title[:60]
        else:
            lead = picked[0].title if picked and picked[0].title else f"Шорт #{pack_idx + 1}"
            p_title = f"{lead[:50]}" if len(lead) >= 12 else f"{video.title[:46]} — Ч.{pack_idx + 1}"

        desc, tags, pin = _build_local_publishing_pack(p_title, video, picked, niche_preset=niche_preset)
        packs.append(
            ShortPack(
                pack_id=f"pack_{uuid.uuid4().hex[:6]}",
                short_title=p_title,
                summary=f"Шорт #{pack_idx + 1}: {len(picked)} фрагм. ({pack_dur:.0f} сек) • оценка {pack_score}/100.",
                score=pack_score,
                clips=picked,
                description=desc,
                hashtags=tags,
                pinned_comment=pin,
            )
        )

    signals = []
    if heatmap:
        signals.append("кривой пересмотров YouTube (Heatmap)")
    if transcript:
        signals.append("анализу текста субтитров")
    if chapters:
        signals.append("главам видео")
    signal_desc = " и ".join(signals) if signals else "структурной разметке ролика"

    primary = packs[0]
    if len(packs) == 1:
        overall_summary = (
            f"Локальный анализ по {signal_desc}: отобрано {len(primary.clips)} фрагм. "
            f"общей длительностью {sum(c.end - c.start for c in primary.clips):.0f} сек."
        )
    else:
        overall_summary = (
            f"Локальный анализ по {signal_desc}: собрано {len(packs)} разных шортсов "
            f"(переключайтесь между вкладками ниже или соберите все пакетом)."
        )

    return primary.short_title, overall_summary, primary.clips, packs


def _make_title_from_text(text: str, idx: int) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return f"Момент #{idx}"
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
    shorts_count: int = 1,
    niche_preset: str = "general",
    custom_prompt: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
) -> tuple[str, Optional[str], str, str, list[ClipSegment], list[ShortPack]]:
    """
    Returns: (analysis_mode_used, notice, short_title, overall_summary, clips, shorts_packs)
    """
    effective_key = (gemini_api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    resolved_model, model_notice = normalize_gemini_model(gemini_model)

    if mode in ("auto", "ai") and effective_key:
        try:
            short_title, summary, clips, packs = await analyze_with_gemini(
                video=video,
                transcript=transcript,
                heatmap=heatmap,
                chapters=chapters,
                target_duration=target_duration,
                api_key=effective_key,
                model=resolved_model,
                shorts_count=shorts_count,
                niche_preset=niche_preset,
                custom_prompt=custom_prompt,
            )
            return "ai", model_notice, short_title, summary, clips, packs
        except Exception as exc:
            short_title, summary, clips, packs = analyze_locally(
                video=video,
                transcript=transcript,
                heatmap=heatmap,
                chapters=chapters,
                target_duration=target_duration,
                shorts_count=shorts_count,
                niche_preset=niche_preset,
            )
            prefix = "ИИ-анализ не сработал" if mode == "ai" else "Переключение на локальный анализ"
            return (
                "local",
                f"{prefix} ({exc}). Использован локальный режим.",
                short_title,
                summary,
                clips,
                packs,
            )

    notice = None
    if mode == "ai" and not effective_key:
        notice = "API-ключ Gemini не задан — выполнен локальный анализ. Добавьте ключ в настройках для ИИ-режима."

    short_title, summary, clips, packs = analyze_locally(
        video=video,
        transcript=transcript,
        heatmap=heatmap,
        chapters=chapters,
        target_duration=target_duration,
        shorts_count=shorts_count,
        niche_preset=niche_preset,
    )
    return "local", notice, short_title, summary, clips, packs
