from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from typing import Optional

import httpx

from .publish_text import build_publish_pack
from .highlight_engine import (
    EMOTION_RX,
    HOOK_RX,
    PAYOFF_RX,
    HighlightResult,
    MediaSignals,
    Moment,
    find_viral_moments,
    format_candidates_for_prompt,
)
from .models import (
    DEFAULT_GEMINI_MODEL,
    NICHE_PRESETS,
    ChapterInfo,
    ClipSegment,
    HeatmapPoint,
    ShortPack,
    TranscriptCue,
    VideoMeta,
    ViralMetrics,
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

BORING_INTRO_PHRASES = (
    "всем привет", "привет всем", "привет ребята", "здравствуйте", "добрый день",
    "добро пожаловать", "в этом видео мы", "сегодня мы поговорим", "с вами снова",
    "hello everyone", "hey guys", "welcome back", "in this video", "today we are going",
    "вітаю", "привіт друзі",
)

EMOTION_WORDS = {
    "шок", "удивительно", "невероятно", "жесть", "страшно", "смешно", "офигеть",
    "провал", "победа", "безумие", "катастрофа", "гениально", "опасно", "боль",
    "слёзы", "шок", "восторг", "секрет", "обман", "ловушка", "правда", "миф",
    "insane", "crazy", "shocking", "unbelievable", "terrible", "amazing", "disaster",
    "genius", "dangerous", "fail", "brutal", "wild", "wtf",
}

ENGAGEMENT_WORDS = {
    "почему", "зачем", "ошибка", "ошибки", "миф", "спорно", "совет", "лайфхак",
    "правило", "никогда", "всегда", "лучший", "худший", "топ", "деньги", "стоит",
    "представьте", "согласны", "выбор", "способ", "секрет",
    "why", "mistake", "myth", "tip", "hack", "rule", "never", "always", "best",
    "worst", "money", "opinion", "debate", "agree", "imagine",
}

PAYOFF_WORDS = {
    "итог", "вывод", "поэтому", "результат", "решение", "главное", "в итоге",
    "оказывается", "на самом деле", "вот почему", "запомните", "ответ",
    "result", "conclusion", "solution", "lesson", "key", "that's why", "turns out",
    "actually", "remember", "answer",
}


def _clamp_score(val: float, lo: int = 0, hi: int = 100) -> int:
    return max(lo, min(hi, int(round(val))))


def _score_to_grade_verdict_prob(score: int) -> tuple[str, str, int]:
    s = _clamp_score(score, 0, 100)
    if s >= 90:
        return "S", "Высокий шанс залёта 🔥", min(97, 84 + int((s - 90) * 1.2))
    if s >= 78:
        return "A", "Сильный потенциал залёта ⚡", 68 + int((s - 78) * 1.3)
    if s >= 64:
        return "B", "Хороший ролик — можно усилить 👍", 46 + int((s - 64) * 1.5)
    if s >= 50:
        return "C", "Средний потенциал — нужен сильнее хук ⚠️", 26 + int((s - 50) * 1.4)
    return "D", "Низкий шанс залёта — лучше пересобрать", max(8, int(s * 0.5))


def _text_in_range(transcript: list[TranscriptCue], start: float, end: float) -> str:
    if not transcript or end <= start:
        return ""
    return " ".join(c.text for c in transcript if c.end > start and c.start < end).strip()


def compute_local_viral_metrics(
    video: VideoMeta,
    clips: list[ClipSegment],
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    short_title: str = "",
    burn_subtitles: bool = True,
    remove_silence: bool = False,
    crop_mode: str = "smart",
    aspect_ratio: str = "9:16",
) -> ViralMetrics:
    """
    Deterministic multi-factor 0..100 viral score engine evaluating Hook, Interest,
    Engagement, Retention/Pacing, Emotion, and Payoff/Loop + actionable tips.
    """
    active = [c for c in clips if c.enabled and c.end > c.start + 0.3]
    if not active:
        return ViralMetrics(
            overall_score=10,
            viral_probability=8,
            grade="D",
            verdict="Нет выбранных фрагментов",
            hook_score=0,
            interest_score=0,
            engagement_score=0,
            retention_score=0,
            emotion_score=0,
            payoff_score=0,
            strengths=[],
            improvements=["Добавьте хотя бы один фрагмент для оценки."],
            scored_by="local",
        )

    total_dur = sum(c.end - c.start for c in active)
    full_text = " ".join(_text_in_range(transcript, c.start, c.end) for c in active).strip()
    lower_full = full_text.lower()
    all_words = re.findall(r"[\wа-яА-ЯёЁіїєґІЇЄҐ']+", lower_full)
    wps = len(all_words) / max(1.0, total_dur) if all_words else 0.0

    # Opening 4.5s hook window
    first_clip = active[0]
    hook_end = min(first_clip.end, first_clip.start + 4.5)
    hook_text = _text_in_range(transcript, first_clip.start, hook_end)
    hook_lower = hook_text.lower()
    hook_words_list = re.findall(r"[\wа-яА-ЯёЁіїєґІЇЄҐ']+", hook_lower)

    # Ending 25% payoff window
    last_clip = active[-1]
    tail_span = max(3.5, (last_clip.end - last_clip.start) * 0.35)
    tail_text = _text_in_range(transcript, max(last_clip.start, last_clip.end - tail_span), last_clip.end)
    tail_lower = tail_text.lower()
    tail_words = re.findall(r"[\wа-яА-ЯёЁіїєґІЇЄҐ']+", tail_lower)

    # Heatmap average across active clips
    hm_vals = [_heatmap_score(heatmap, c.start, c.end) for c in active]
    avg_hm = sum(hm_vals) / len(hm_vals) if hm_vals else 0.0
    peak_hm = max(hm_vals) if hm_vals else 0.0

    has_boring_intro = any(p in hook_lower for p in BORING_INTRO_PHRASES)
    has_cta_penalty = any(p in lower_full for p in PENALTY_PHRASES)

    # 1) Hook Score (0-100)
    hook_score = 58.0
    if hook_words_list:
        hook_triggers = max(
            sum(1 for w in hook_words_list if w in HOOK_WORDS),
            len(HOOK_RX.findall(hook_lower.replace("ё", "е"))),
        )
        hook_score += min(20.0, hook_triggers * 8.0)
        if "?" in hook_text or "!" in hook_text:
            hook_score += 9.0
        if re.search(r"\b\d+[.,]?\d*%?\b", hook_text):
            hook_score += 7.0
        if len(hook_words_list) >= 6:
            hook_score += 6.0  # speech starts immediately without dead air
        elif len(hook_words_list) <= 2:
            hook_score -= 12.0
    else:
        # No transcript -> lean on heatmap at opening
        hook_score = 54.0 + peak_hm * 28.0
    if has_boring_intro:
        hook_score -= 22.0
    if short_title and 10 <= len(short_title.strip()) <= 58:
        hook_score += 4.0

    # 2) Audience Interest Score (0-100)
    interest_score = 56.0
    if heatmap:
        interest_score = 46.0 + avg_hm * 34.0 + peak_hm * 18.0
    if all_words:
        info_hits = sum(1 for w in all_words if w in HOOK_WORDS)
        num_hits = len(re.findall(r"\b\d+[.,]?\d*%?\b", full_text))
        interest_score += min(18.0, info_hits * 2.8) + min(10.0, num_hits * 3.5)
    if not heatmap and not all_words:
        interest_score = 55.0

    # 3) Engagement Score (0-100)
    engagement_score = 54.0
    if all_words:
        eng_hits = sum(1 for w in all_words if w in ENGAGEMENT_WORDS)
        q_marks = full_text.count("?")
        engagement_score += min(24.0, eng_hits * 4.2) + min(14.0, q_marks * 6.5)
        if any(p in lower_full for p in ("на самом деле", "оказывается", "главная ошибка", "никогда не", "actually", "never")):
            engagement_score += 8.0
    else:
        engagement_score = 52.0 + avg_hm * 22.0
    if has_cta_penalty:
        engagement_score -= 14.0

    # 4) Retention & Pacing Score (0-100)
    retention_score = 60.0
    if 22.0 <= total_dur <= 52.0:
        retention_score += 14.0
    elif 14.0 <= total_dur < 22.0 or 52.0 < total_dur <= 59.0:
        retention_score += 7.0
    else:
        retention_score -= 8.0

    if all_words:
        if 2.1 <= wps <= 3.8:
            retention_score += 12.0
        elif 1.5 <= wps < 2.1 or 3.8 < wps <= 4.5:
            retention_score += 5.0
        else:
            retention_score -= 7.0
    if burn_subtitles and bool(transcript):
        retention_score += 7.0
    elif not transcript:
        retention_score -= 8.0
    if remove_silence:
        retention_score += 5.0
    if aspect_ratio == "9:16" and crop_mode in ("smart", "split"):
        retention_score += 4.0
    if 2 <= len(active) <= 3:
        retention_score += 3.0

    # 5) Emotion Score (0-100)
    emotion_score = 55.0
    if all_words:
        emo_hits = max(
            sum(1 for w in all_words if w in EMOTION_WORDS),
            len(EMOTION_RX.findall(lower_full.replace("ё", "е"))),
        )
        exclam = full_text.count("!") + full_text.count("?")
        emotion_score += min(26.0, emo_hits * 7.5) + min(15.0, exclam * 3.5)
    else:
        emotion_score = 54.0 + peak_hm * 24.0

    # 6) Payoff / Ending Score (0-100)
    payoff_score = 62.0
    if tail_words:
        pay_hits = max(
            sum(1 for w in tail_words if w in PAYOFF_WORDS),
            len(PAYOFF_RX.findall(tail_lower.replace("ё", "е"))),
        )
        payoff_score += min(22.0, pay_hits * 8.0)
        if tail_text.rstrip().endswith((".", "!", "?")):
            payoff_score += 8.0
    if has_cta_penalty:
        payoff_score -= 22.0
    if total_dur >= 18.0:
        payoff_score += 4.0

    # Blend in the multi-signal engine measurements (audio emotion, visual dynamics, climax, payoff)
    sig_clips = [c for c in active if c.signals]
    if sig_clips:
        def _sig(c: ClipSegment, key: str) -> float:
            return float(max(0.0, min(1.0, (c.signals or {}).get(key, 0.5))))

        dur_w = [max(0.1, c.end - c.start) for c in sig_clips]
        s_hook = _sig(sig_clips[0], "hook") if sig_clips[0] is first_clip else sum(_sig(c, "hook") for c in sig_clips) / len(sig_clips)
        s_interest = sum(_sig(c, "interest") * w for c, w in zip(sig_clips, dur_w)) / sum(dur_w)
        s_climax = max(_sig(c, "climax") for c in sig_clips)
        s_payoff = _sig(sig_clips[-1], "payoff")
        s_density = sum(_sig(c, "density") * w for c, w in zip(sig_clips, dur_w)) / sum(dur_w)
        hook_score = 0.5 * hook_score + 0.5 * (30.0 + 70.0 * s_hook)
        interest_score = 0.45 * interest_score + 0.55 * (32.0 + 68.0 * s_interest)
        emotion_score = 0.55 * emotion_score + 0.45 * (30.0 + 70.0 * s_climax)
        payoff_score = 0.55 * payoff_score + 0.45 * (30.0 + 70.0 * s_payoff)
        retention_score = 0.8 * retention_score + 0.2 * (35.0 + 65.0 * s_density)

    hook_i = _clamp_score(hook_score, 15, 99)
    interest_i = _clamp_score(interest_score, 15, 99)
    engagement_i = _clamp_score(engagement_score, 15, 99)
    retention_i = _clamp_score(retention_score, 15, 99)
    emotion_i = _clamp_score(emotion_score, 15, 99)
    payoff_i = _clamp_score(payoff_score, 15, 99)

    overall = _clamp_score(
        0.24 * hook_i
        + 0.20 * interest_i
        + 0.18 * engagement_i
        + 0.18 * retention_i
        + 0.10 * emotion_i
        + 0.10 * payoff_i,
        10,
        100,
    )
    grade, verdict, prob = _score_to_grade_verdict_prob(overall)

    strengths: list[str] = []
    improvements: list[str] = []

    if hook_i >= 78:
        strengths.append("Сильный старт (0–3 сек) сразу цепляет внимание")
    elif has_boring_intro:
        improvements.append("В начале есть приветствие/разгон — сдвиньте старт на +2–3 сек сразу к сути")
    else:
        improvements.append("Усильте первые 3 секунды: начните с вопроса, интриги или верхнего заголовка-хука")

    if heatmap and peak_hm >= 0.6:
        strengths.append(f"Попадание в пик пересмотров YouTube ({int(peak_hm * 100)}%)")
    if engagement_i >= 76:
        strengths.append("Высокий потенциал комментариев и сохранений")
    elif engagement_i < 66:
        improvements.append("Добавьте провокационный вопрос в закреплённый комментарий для комментариев")

    if retention_i >= 80:
        strengths.append(f"Отличный темп и хронометраж ({total_dur:.0f} сек) для Shorts")
    if not transcript:
        improvements.append("Распознайте речь через Whisper — субтитры поднимают удержание на 25–40%")
    elif not remove_silence and total_dur > 42:
        improvements.append("Включите «Автовырезание пауз (Jump-Cut)», чтобы ускорить динамику речи")

    if has_cta_penalty:
        improvements.append("В нарезке найдены фразы про подписку/рекламу — лучше обрезать этот кусок")
    if emotion_i >= 78 and len(strengths) < 3:
        strengths.append("Яркий эмоциональный заряд и контраст")
    if payoff_i >= 78 and len(strengths) < 3:
        strengths.append("Чёткая концовка/вывод — зрители досмотрят до конца")
    elif payoff_i < 65 and len(improvements) < 3:
        improvements.append("Подрежьте финал так, чтобы ролик заканчивался на сильной фразе или панчлайне")

    if not strengths:
        strengths.append("Ролик укладывается в формат коротких видео до 60 сек")
    if not improvements:
        improvements.append("Попробуйте стиль «Hormozi Pop» и Умный трекинг лица для максимального CTR")

    return ViralMetrics(
        overall_score=overall,
        viral_probability=prob,
        grade=grade,
        verdict=verdict,
        hook_score=hook_i,
        interest_score=interest_i,
        engagement_score=engagement_i,
        retention_score=retention_i,
        emotion_score=emotion_i,
        payoff_score=payoff_i,
        strengths=strengths[:3],
        improvements=improvements[:3],
        scored_by="local",
    )


def _parse_ai_viral_metrics(raw: object, fallback: ViralMetrics) -> ViralMetrics:
    if not isinstance(raw, dict):
        return fallback
    try:
        hook = _clamp_score(float(raw.get("hook_score", fallback.hook_score)))
        interest = _clamp_score(float(raw.get("interest_score", fallback.interest_score)))
        engagement = _clamp_score(float(raw.get("engagement_score", fallback.engagement_score)))
        retention = _clamp_score(float(raw.get("retention_score", fallback.retention_score)))
        emotion = _clamp_score(float(raw.get("emotion_score", fallback.emotion_score)))
        payoff = _clamp_score(float(raw.get("payoff_score", fallback.payoff_score)))

        overall_raw = raw.get("overall_score")
        overall = (
            _clamp_score(float(overall_raw))
            if overall_raw is not None
            else _clamp_score(
                0.24 * hook + 0.20 * interest + 0.18 * engagement + 0.18 * retention + 0.10 * emotion + 0.10 * payoff
            )
        )
        grade, default_verdict, default_prob = _score_to_grade_verdict_prob(overall)
        prob_raw = raw.get("viral_probability")
        prob = _clamp_score(float(prob_raw), 1, 99) if prob_raw is not None else default_prob
        verdict = str(raw.get("verdict") or default_verdict).strip()[:80]
        strengths = [str(x).strip() for x in (raw.get("strengths") or []) if str(x).strip()][:3] or fallback.strengths
        improvements = (
            [str(x).strip() for x in (raw.get("improvements") or []) if str(x).strip()][:3] or fallback.improvements
        )
        return ViralMetrics(
            overall_score=overall,
            viral_probability=prob,
            grade=grade,
            verdict=verdict,
            hook_score=hook,
            interest_score=interest,
            engagement_score=engagement,
            retention_score=retention,
            emotion_score=emotion,
            payoff_score=payoff,
            strengths=strengths,
            improvements=improvements,
            scored_by="ai",
        )
    except Exception:
        return fallback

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


def _snap_to_natural_boundaries(
    start: float,
    end: float,
    transcript: list[TranscriptCue],
    duration: float,
    max_shift: float = 3.6,
) -> tuple[float, float]:
    """Snap clip start/end to nearby full sentence boundaries or speech pauses so clips never cut mid-sentence."""
    if not transcript or end - start < 4.0:
        return start, end

    def _looks_sentence_start(idx: int) -> tuple[bool, float]:
        cue = transcript[idx]
        txt = (cue.text or "").strip()
        if idx == 0:
            return True, 0.5
        prev = transcript[idx - 1]
        prev_txt = (prev.text or "").rstrip()
        gap = cue.start - prev.end
        prev_sent_end = prev_txt.endswith((".", "!", "?", "…"))
        starts_upper = bool(txt) and txt[0].isupper()
        if prev_sent_end:
            return True, 0.42 if starts_upper else 0.95
        if gap >= 0.45:
            return True, 0.60 if starts_upper else 0.90
        if starts_upper and not prev_txt.endswith((",", "-", "—", ":")):
            return True, 0.85
        return False, 1.4

    best_s = start
    best_s_score = max_shift + 0.01
    for i, cue in enumerate(transcript):
        dist = abs(cue.start - start)
        if dist > max_shift:
            continue
        ok, weight = _looks_sentence_start(i)
        if ok:
            weighted_dist = dist * weight
            if weighted_dist < best_s_score and end - cue.start >= 3.0:
                best_s = cue.start
                best_s_score = weighted_dist

    best_e = end
    best_e_score = max_shift + 0.01
    for i, cue in enumerate(transcript):
        dist = abs(cue.end - end)
        if dist > max_shift:
            continue
        is_pause = (i == len(transcript) - 1) or (transcript[i + 1].start - cue.end) >= 0.40
        ends_sentence = cue.text.rstrip().endswith((".", "!", "?", "…"))
        if is_pause or ends_sentence:
            weighted_dist = dist * (0.52 if ends_sentence else 0.82)
            if weighted_dist < best_e_score and cue.end - best_s >= 3.0:
                best_e = cue.end
                best_e_score = weighted_dist

    best_s = max(0.0, min(duration - 2.0, best_s))
    best_e = max(best_s + 2.5, min(duration, best_e))
    return round(best_s, 2), round(best_e, 2)


def _sanitize_and_trim_clips(
    raw_clips: list[ClipSegment],
    duration: float,
    max_total: float,
    transcript: list[TranscriptCue],
) -> list[ClipSegment]:
    """Clamp timestamps, snap to natural speech boundaries, remove overlaps, and cap total duration <= max_total."""
    valid: list[ClipSegment] = []
    for clip in raw_clips:
        s = max(0.0, min(max(0.0, duration - 1.0), float(clip.start)))
        e = max(s + 2.0, min(duration, float(clip.end)))
        if transcript and (e - s) >= 5.0:
            s, e = _snap_to_natural_boundaries(s, e, transcript, duration)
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


def _truncate_at_word_boundary(text: str, max_len: int = 175) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[:max_len]
    # Prefer cutting at last sentence punctuation or whitespace so we never slice mid-word
    m_sent = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
    if m_sent >= int(max_len * 0.55):
        return cut[: m_sent + 1].strip()
    sp = cut.rfind(" ")
    if sp >= int(max_len * 0.5):
        cut = cut[:sp]
    return cut.rstrip(" ,;:-—") + "…"


def _build_local_publishing_pack(
    short_title: str,
    video: VideoMeta,
    clips: list[ClipSegment],
    niche_preset: str = "general",
    transcript: Optional[list[TranscriptCue]] = None,
) -> tuple[str, list[str], str]:
    pp = build_publish_pack(short_title, video, clips, niche_preset=niche_preset, transcript=transcript)
    return pp.description, pp.hashtags, pp.pinned_comment


def _finalize_publish_text(
    packs: list[ShortPack],
    video: VideoMeta,
    transcript: list[TranscriptCue],
    niche_preset: str,
) -> None:
    """Every pack gets title variants; AI packs keep their own text and only get missing parts filled."""
    for pk in packs:
        try:
            pp = build_publish_pack(pk.short_title, video, pk.clips, niche_preset=niche_preset, transcript=transcript)
        except Exception:
            continue
        if not pk.title_variants:
            pk.title_variants = pp.title_variants
        if not (pk.description or "").strip():
            pk.description = pp.description
        if not pk.hashtags:
            pk.hashtags = pp.hashtags
        if not (pk.pinned_comment or "").strip():
            pk.pinned_comment = pp.pinned_comment


def _viral_metrics_json_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "overall_score": {"type": "integer"},
            "viral_probability": {"type": "integer"},
            "verdict": {"type": "string"},
            "hook_score": {"type": "integer"},
            "interest_score": {"type": "integer"},
            "engagement_score": {"type": "integer"},
            "retention_score": {"type": "integer"},
            "emotion_score": {"type": "integer"},
            "payoff_score": {"type": "integer"},
            "strengths": {"type": "array", "items": {"type": "string"}},
            "improvements": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "overall_score",
            "viral_probability",
            "verdict",
            "hook_score",
            "interest_score",
            "engagement_score",
            "retention_score",
            "emotion_score",
            "payoff_score",
            "strengths",
            "improvements",
        ],
    }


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
                        "viral_metrics": _viral_metrics_json_schema(),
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
                    "required": [
                        "short_title",
                        "summary",
                        "description",
                        "hashtags",
                        "pinned_comment",
                        "score",
                        "viral_metrics",
                        "clips",
                    ],
                },
            },
        },
        "required": ["overall_summary", "shorts"],
    }


def _extract_json_object(raw_text: str) -> dict:
    """Robustly extract a JSON object from LLM text (handles <think> blocks and markdown code fences)."""
    txt = (raw_text or "").strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL | re.IGNORECASE).strip()
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE).strip()
    try:
        return json.loads(txt)
    except Exception:
        first_brace = txt.find("{")
        last_brace = txt.rfind("}")
        if first_brace >= 0 and last_brace > first_brace:
            return json.loads(txt[first_brace : last_brace + 1])
        raise


def _build_ai_analysis_prompt(
    video: VideoMeta,
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    chapters: list[ChapterInfo],
    max_total: int,
    requested_packs: int,
    niche_preset: str,
    custom_prompt: Optional[str],
    pacing_mode: str = "story",
    compact_limit: int = 28000,
    candidates_text: str = "",
) -> str:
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

    compact_tx = _build_compact_transcript(transcript, max_chars=compact_limit)

    if pacing_mode == "story":
        structure_hint = (
            f"Каждый ролик — это ОДНА цельная, связная сюжетная сцена (1 непрерывный фрагмент "
            f"длительностью от {max(20, max_total - 14)} до {max_total} секунд, БЕЗ рваных прыжков между разными сценами), "
            f"с сильным началом предложения и завершённой развязкой."
        )
    else:
        structure_hint = (
            f"Каждый ролик состоит из 2–3 самых ярких фрагментов суммарной длительностью "
            f"от {max(15, max_total - 15)} до {max_total} секунд."
        )

    pack_instruction = (
        f"Подбери ровно 1 самый сильный ролик Shorts. {structure_hint}"
        if requested_packs == 1
        else (
            f"Подбери {requested_packs} РАЗНЫХ, НЕПЕРЕСЕКАЮЩИХСЯ по смыслу и таймкодам роликов Shorts "
            f"(отсортируй от самого вирального к менее виральному). {structure_hint}"
        )
    )

    heatmap_line = f"- Пики интереса зрителей (Most Replayed / аудио-пики): {heatmap_summary}" if heatmap_summary else ""
    candidates_block = (
        "\nКандидаты, найденные анализом аудио-эмоций, динамики кадра, пиков пересмотров и речи "
        "(уже выровнены по границам фраз, отсортированы по баллу):\n"
        f"{candidates_text}\n"
        "Предпочтительно выбирай из этих кандидатов (можно сдвигать границы на несколько секунд, "
        "чтобы начать с хука и закончить на развязке), но если в транскрипте есть явно более сильный момент — бери его.\n"
        if candidates_text
        else ""
    )
    chapters_line = f"- Главы видео:\n{chapters_summary}" if chapters_summary else ""

    preset_info = NICHE_PRESETS.get(niche_preset, NICHE_PRESETS["general"])
    niche_guidance = (custom_prompt or "").strip() if niche_preset == "custom" else preset_info.get("instruction", "")
    if custom_prompt and custom_prompt.strip() and niche_preset != "custom":
        niche_guidance = f"{niche_guidance} Дополнительно: {custom_prompt.strip()}"
    style_line = f"\nСтиль / фокус канала: {niche_guidance}" if niche_guidance else ""

    return f"""Ты опытный режиссёр монтажа и SMM-продюсер YouTube Shorts / Reels / TikTok.
Проанализируй это видео. {pack_instruction}{style_line}

Метаданные видео:
- Название: {video.title}
- Канал: {video.channel}
- Общая длительность: {video.duration:.1f} секунд ({_format_ts(video.duration)})
{heatmap_line}
{chapters_line}
{candidates_block}
Транскрипт с таймкодами (в секундах):
{compact_tx if compact_tx else '(Субтитры отсутствуют — ориентируйся на название, главы и пики интереса.)'}

Правила выбора:
1. Начало каждого ролика должно быть сильным хуком (интрига, вопрос, конфликт, неожиданный поворот или шутка).
2. Выбирай завершённые мысли — НИКОГДА не обрывай предложения на полуслове.
3. Избегай вступлений («всем привет»), рекламы и пустых пауз.
4. Суммарная длительность фрагментов внутри одного ролика: от {max(15, max_total - 15)} до {max_total} секунд (если видео короче {max_total} сек, верни 1 ролик с 1 фрагментом).
5. Таймкоды start и end указывай в секундах (числа), строго в пределах от 0 до {video.duration:.1f}.
6. Для каждого ролика напиши цепляющий short_title (до 56 символов, как кликбейтный заголовок Shorts), короткое описание (description), 4–7 хэштегов (hashtags, начиная с #), вовлекающий закреплённый комментарий-вопрос (pinned_comment) и подробную оценку viral_metrics (0–100: overall_score, viral_probability, hook_score, interest_score, engagement_score, retention_score, emotion_score, payoff_score, verdict, strengths[], improvements[]).
7. Все тексты пиши на русском языке и верни СТРОГО валидный JSON с ключами: overall_summary, shorts: [{{short_title, summary, description, hashtags, pinned_comment, viral_metrics, clips: [{{start, end, title, reason, score}}]}}]."""


def _parse_ai_packs_from_data(
    data: dict,
    video: VideoMeta,
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    max_total: int,
    requested_packs: int,
    niche_preset: str,
) -> tuple[str, str, list[ClipSegment], list[ShortPack]]:
    raw_shorts = data.get("shorts")
    if not isinstance(raw_shorts, list) or not raw_shorts:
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
            raise RuntimeError("ИИ не вернул список шортсов.")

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

        p_title = str(sh.get("short_title") or f"{video.title[:48]} #{idx + 1}").strip()[:72]
        fb_desc, fb_tags, fb_pin = _build_local_publishing_pack(p_title, video, sanitized, niche_preset=niche_preset)
        raw_tags = sh.get("hashtags")
        tags = (
            [t if str(t).startswith("#") else f"#{t}" for t in raw_tags if str(t).strip()][:8]
            if isinstance(raw_tags, list) and raw_tags
            else fb_tags
        )
        local_vm = compute_local_viral_metrics(
            video=video,
            clips=sanitized,
            transcript=transcript,
            heatmap=heatmap,
            short_title=p_title,
        )
        vm = _parse_ai_viral_metrics(sh.get("viral_metrics"), local_vm)
        packs.append(
            ShortPack(
                pack_id=f"pack_{uuid.uuid4().hex[:6]}",
                short_title=p_title,
                summary=str(sh.get("summary") or f"Подборка #{idx + 1} лучших моментов.").strip(),
                score=vm.overall_score,
                clips=sanitized,
                description=str(sh.get("description") or fb_desc).strip(),
                hashtags=tags,
                pinned_comment=str(sh.get("pinned_comment") or fb_pin).strip(),
                viral_metrics=vm,
            )
        )

    if not packs:
        raise RuntimeError("Не удалось извлечь корректные таймкоды из ответа ИИ.")

    packs.sort(key=lambda p: p.score, reverse=True)
    overall_summary = str(
        data.get("overall_summary") or f"ИИ подготовил {len(packs)} вариант(ов) шортсов из «{video.title}»."
    ).strip()
    primary = packs[0]
    return primary.short_title, overall_summary, primary.clips, packs


def _normalize_local_llm_base(base_url: str) -> str:
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    if not cleaned.startswith(("http://", "https://")):
        cleaned = "http://" + cleaned
    if cleaned.endswith("/chat/completions"):
        cleaned = cleaned[: -len("/chat/completions")]
    if cleaned.endswith("/models"):
        cleaned = cleaned[: -len("/models")]
    if not cleaned.endswith("/v1"):
        cleaned = cleaned + "/v1"
    return cleaned


async def probe_local_llm(base_url: Optional[str] = None) -> dict:
    """
    Probe local OpenAI-compatible LLM servers (Ollama :11434 / LM Studio :1234 / custom URL)
    and return available model IDs without blocking.
    """
    candidates: list[tuple[str, str]] = []
    if base_url and base_url.strip():
        norm = _normalize_local_llm_base(base_url)
        prov = "ollama" if ":11434" in norm else ("lmstudio" if ":1234" in norm else "openai_compat")
        candidates.append((prov, norm))
    else:
        candidates = [
            ("ollama", "http://127.0.0.1:11434/v1"),
            ("lmstudio", "http://127.0.0.1:1234/v1"),
        ]

    async with httpx.AsyncClient(timeout=2.8) as client:
        for provider, v1_url in candidates:
            models: list[str] = []
            try:
                resp = await client.get(f"{v1_url}/models")
                if resp.status_code == 200:
                    payload = resp.json()
                    for item in payload.get("data") or []:
                        mid = str(item.get("id") or "").strip()
                        if mid and mid not in models:
                            models.append(mid)
            except Exception:
                pass

            if not models and provider == "ollama":
                try:
                    ollama_root = v1_url[:-3] if v1_url.endswith("/v1") else v1_url
                    resp = await client.get(f"{ollama_root}/api/tags")
                    if resp.status_code == 200:
                        for item in (resp.json().get("models") or []):
                            mid = str(item.get("name") or "").strip()
                            if mid and mid not in models:
                                models.append(mid)
                except Exception:
                    pass

            if models:
                return {
                    "available": True,
                    "provider": provider,
                    "url": v1_url,
                    "models": models,
                }

    return {
        "available": False,
        "provider": "none",
        "url": _normalize_local_llm_base(base_url or "") if base_url else "",
        "models": [],
    }


async def analyze_with_local_llm(
    video: VideoMeta,
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    chapters: list[ChapterInfo],
    target_duration: int,
    base_url: str,
    model: Optional[str] = None,
    shorts_count: int = 1,
    niche_preset: str = "general",
    custom_prompt: Optional[str] = None,
    pacing_mode: str = "story",
    candidates_text: str = "",
) -> tuple[str, str, list[ClipSegment], list[ShortPack]]:
    """Run 100% free semantic Shorts analysis on local Ollama / LM Studio (OpenAI-compatible API)."""
    v1_url = _normalize_local_llm_base(base_url)
    if not v1_url:
        raise RuntimeError("Не указан URL локального ИИ (Ollama / LM Studio).")

    chosen_model = (model or "").strip()
    if not chosen_model:
        probe = await probe_local_llm(v1_url)
        if probe["available"] and probe["models"]:
            chosen_model = probe["models"][0]
        else:
            raise RuntimeError(f"Локальный ИИ по адресу {v1_url} недоступен или нет установленных моделей.")

    max_total = min(60, max(15, target_duration))
    requested_packs = max(1, min(5, int(shorts_count or 1)))
    if video.duration <= max_total * 1.2:
        requested_packs = 1

    prompt = _build_ai_analysis_prompt(
        video=video,
        transcript=transcript,
        heatmap=heatmap,
        chapters=chapters,
        max_total=max_total,
        requested_packs=requested_packs,
        niche_preset=niche_preset,
        custom_prompt=custom_prompt,
        pacing_mode=pacing_mode,
        compact_limit=14000,
        candidates_text=candidates_text,
    )

    chat_url = f"{v1_url}/chat/completions"
    base_payload: dict = {
        "model": chosen_model,
        "messages": [
            {"role": "system", "content": "Ты режиссёр вирусных Shorts. Отвечай строго одним валидным JSON-объектом на русском языке без пояснений."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.35,
    }

    raw_text = ""
    last_err: Optional[str] = None
    async with httpx.AsyncClient(timeout=75.0) as client:
        for use_json_mode in (True, False):
            payload = dict(base_payload)
            if use_json_mode:
                payload["response_format"] = {"type": "json_object"}
            try:
                resp = await client.post(chat_url, json=payload)
                if resp.status_code == 200:
                    body = resp.json()
                    choices = body.get("choices") or []
                    if choices:
                        raw_text = str((choices[0].get("message") or {}).get("content") or "").strip()
                    if raw_text:
                        break
                    last_err = "Пустой ответ от локального ИИ."
                else:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    if resp.status_code in (400, 422) and use_json_mode:
                        continue
                    break
            except Exception as exc:
                last_err = str(exc)
                break

    if not raw_text:
        raise RuntimeError(f"Локальный ИИ ({chosen_model}) не ответил: {last_err}")

    data = _extract_json_object(raw_text)
    return _parse_ai_packs_from_data(
        data=data,
        video=video,
        transcript=transcript,
        heatmap=heatmap,
        max_total=max_total,
        requested_packs=requested_packs,
        niche_preset=niche_preset,
    )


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
    pacing_mode: str = "story",
    candidates_text: str = "",
) -> tuple[str, str, list[ClipSegment], list[ShortPack]]:
    max_total = min(60, max(15, target_duration))
    requested_packs = max(1, min(5, int(shorts_count or 1)))
    if video.duration <= max_total * 1.2:
        requested_packs = 1

    prompt = _build_ai_analysis_prompt(
        video=video,
        transcript=transcript,
        heatmap=heatmap,
        chapters=chapters,
        max_total=max_total,
        requested_packs=requested_packs,
        niche_preset=niche_preset,
        custom_prompt=custom_prompt,
        pacing_mode=pacing_mode,
        compact_limit=28000,
        candidates_text=candidates_text,
    )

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
            for attempt in range(2):
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                    if resp.status_code == 200:
                        body = resp.json()
                        raw_text = _extract_interaction_text(body)
                        if raw_text:
                            data = _extract_json_object(raw_text)
                            break
                        last_error = RuntimeError(f"Gemini API ({mdl}) вернул пустой ответ.")
                        break
                    elif resp.status_code in (429, 503) and attempt == 0:
                        await asyncio.sleep(1.5)
                        continue
                    else:
                        err_msg = resp.text[:260]
                        last_error = RuntimeError(f"Gemini API ({mdl}) вернул {resp.status_code}: {err_msg}")
                        if resp.status_code in (400, 401, 403):
                            break
                        break
                except Exception as exc:
                    last_error = exc
                    if attempt == 0:
                        await asyncio.sleep(1.0)
            if data is not None:
                break
            if isinstance(last_error, RuntimeError) and any(c in str(last_error) for c in (" 400:", " 401:", " 403:")):
                break

    if not data:
        raise RuntimeError(str(last_error or "Gemini не вернул корректный ответ."))

    return _parse_ai_packs_from_data(
        data=data,
        video=video,
        transcript=transcript,
        heatmap=heatmap,
        max_total=max_total,
        requested_packs=requested_packs,
        niche_preset=niche_preset,
    )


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
        # Skip channel intro logos / dead music intros on videos >= 45s
        min_intro_skip = min(12.0, duration * 0.06) if duration >= 120 else (6.0 if duration >= 65 else (3.0 if duration >= 40 else 0.0))
        cursor = min_intro_skip
        end_limit = duration - 6.0 if duration > 90 else duration

        while cursor < end_limit - 5.0:
            win_end = min(duration, cursor + window_len)
            cues_in = [c for c in transcript if c.end > cursor and c.start < win_end and c.text.strip()]
            if not cues_in:
                cursor += step
                continue

            s = max(min_intro_skip if duration >= 65 else 0.0, cues_in[0].start)
            e = min(duration, cues_in[-1].end)
            if e - s < 7.0:
                e = min(duration, s + window_len)
            if e - s > window_len + 6.0:
                e = round(s + window_len, 2)

            text = " ".join(c.text for c in cues_in)
            lower = text.lower()
            words = re.findall(r"[\wа-яА-ЯёЁіїєґІЇЄҐ']+", lower)
            word_count = len(words)
            if word_count < 4:
                cursor += step
                continue
            wps = word_count / max(1.0, e - s)

            pace_score = min(25.0, wps * 8.5)
            hook_hits = sum(1 for w in words if w in HOOK_WORDS)
            punct_hits = text.count("?") * 2 + text.count("!") * 1.5
            num_hits = min(3, len(re.findall(r"\b\d+[.,]?\d*%?\b", text)))
            content_score = min(35.0, hook_hits * 5.0 + punct_hits * 3.0 + num_hits * 3.5)

            # Bonus when the opening 4s of this candidate starts strongly
            open_text = " ".join(c.text for c in cues_in if c.start < s + 4.5).lower()
            open_bonus = 6.0 if any(w in open_text for w in HOOK_WORDS) or "?" in open_text or "!" in open_text else 0.0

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
                    penalty += 28.0
            for intro_p in BORING_INTRO_PHRASES:
                if intro_p in open_text:
                    penalty += 22.0
            if duration > 140 and s > duration * 0.90:
                penalty += 18.0

            total_score = pace_score + content_score + open_bonus + hm_score + ch_bonus - penalty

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
        min_hm_start = min(10.0, duration * 0.06) if duration >= 90 else (5.0 if duration >= 50 else 0.0)
        sorted_hm = sorted(heatmap, key=lambda p: p.value, reverse=True)
        for idx, pt in enumerate(sorted_hm):
            center = (pt.start_time + pt.end_time) / 2.0
            if duration >= 60 and center < min_hm_start:
                continue
            s = max(min_hm_start, center - window_len * 0.45)
            e = min(duration - (4.0 if duration > 90 else 0.0), s + window_len)
            if e - s < 8.0:
                continue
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


def _engine_layout(duration: float, max_total: float, pacing_mode: str, requested_packs: int) -> dict:
    """Clip length bounds and pack counts for story (1 coherent scene) vs montage (2-3 cuts)."""
    if pacing_mode == "montage":
        per_pack = 3 if max_total >= 40 else 2
        if duration < 90:
            per_pack = 2
        max_len = max(8.0, min(24.0, max_total / per_pack))
        min_len = max(6.0, max_len * 0.45)
        target_len = max_len * 0.85
    else:
        per_pack = 1
        max_len = max_total
        min_len = max(15.0, min(max_total - 5.0, max_total * 0.5))
        target_len = max_total * 0.85
    max_possible = max(1, int(duration // max(18.0, max_total * 0.7)))
    packs = max(1, min(requested_packs, max_possible))
    return {
        "per_pack": per_pack,
        "min_len": min_len,
        "max_len": max_len,
        "target_len": target_len,
        "packs": packs,
        "min_gap": max(4.0 if pacing_mode == "story" else 2.5, min(12.0, duration * 0.02)),
    }


def run_highlight_engine(
    video: VideoMeta,
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    chapters: list[ChapterInfo],
    target_duration: int,
    shorts_count: int = 1,
    pacing_mode: str = "story",
    signals: Optional[MediaSignals] = None,
) -> Optional[HighlightResult]:
    duration = video.duration
    max_total = float(min(60, max(15, target_duration)))
    if duration <= max_total:
        return None
    lay = _engine_layout(duration, max_total, pacing_mode, max(1, min(5, int(shorts_count or 1))))
    try:
        return find_viral_moments(
            duration=duration,
            transcript=transcript,
            heatmap=heatmap,
            chapters=chapters,
            signals=signals,
            count=lay["packs"] * lay["per_pack"],
            min_len=lay["min_len"],
            max_len=lay["max_len"],
            target_len=lay["target_len"],
            min_gap=lay["min_gap"],
            viewer_marks=[(float(m.time), float(m.weight)) for m in (video.viewer_marks or [])],
        )
    except Exception:
        return None


def _moment_to_clip(m: Moment) -> ClipSegment:
    return ClipSegment(
        id=uuid.uuid4().hex[:8],
        start=round(m.start, 2),
        end=round(m.end, 2),
        title=m.title or "Яркий момент",
        reason=m.reason,
        score=m.score100,
        excerpt=m.excerpt,
        signals={
            "hook": round(m.hook, 3),
            "interest": round(m.interest, 3),
            "climax": round(m.climax, 3),
            "payoff": round(m.payoff, 3),
            "density": round(m.density, 3),
        },
    )


def analyze_locally(
    video: VideoMeta,
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    chapters: list[ChapterInfo],
    target_duration: int,
    shorts_count: int = 1,
    niche_preset: str = "general",
    pacing_mode: str = "story",
    signals: Optional[MediaSignals] = None,
    engine_result: Optional[HighlightResult] = None,
) -> tuple[str, str, list[ClipSegment], list[ShortPack]]:
    """
    Multi-signal viral moment detector (audio emotion + visual dynamics + YouTube heatmap + speech meaning).
    Falls back to the structural legacy heuristic when no signal at all is available.
    """
    duration = video.duration
    max_total = float(min(60, max(15, target_duration)))
    requested_packs = max(1, min(5, int(shorts_count or 1)))
    if duration <= max_total:
        return _analyze_locally_legacy(video, transcript, heatmap, chapters, target_duration, shorts_count, niche_preset, pacing_mode)

    res = engine_result or run_highlight_engine(
        video, transcript, heatmap, chapters, target_duration, shorts_count, pacing_mode, signals
    )
    if res is None or not res.moments:
        return _analyze_locally_legacy(video, transcript, heatmap, chapters, target_duration, shorts_count, niche_preset, pacing_mode)

    lay = _engine_layout(duration, max_total, pacing_mode, requested_packs)
    per_pack = lay["per_pack"]
    ranked = sorted(res.moments, key=lambda m: m.score, reverse=True)
    groups: list[list[Moment]] = [ranked[i : i + per_pack] for i in range(0, len(ranked), per_pack)][: lay["packs"]]

    metrics_heatmap = heatmap or (signals.to_heatmap() if signals is not None else [])
    packs: list[ShortPack] = []
    for pack_idx, group in enumerate(groups):
        # Montage: open with the strongest hook, then keep the remaining cuts chronological
        lead = max(group, key=lambda m: (m.hook * 0.6 + m.score * 0.4))
        ordered = [lead] + sorted([m for m in group if m is not lead], key=lambda m: m.start)
        picked = [_moment_to_clip(m) for m in ordered]
        total = sum(c.end - c.start for c in picked)
        if total > max_total + 0.5:
            overflow = total - max_total
            last = picked[-1]
            last.end = round(max(last.start + 3.0, last.end - overflow), 2)
        p_title = _build_hook_short_title(picked, transcript, video, pack_idx)
        desc, tags, pin = _build_local_publishing_pack(
            p_title, video, picked, niche_preset=niche_preset, transcript=transcript
        )
        vm = compute_local_viral_metrics(
            video=video,
            clips=picked,
            transcript=transcript,
            heatmap=metrics_heatmap,
            short_title=p_title,
        )
        pack_dur = sum(c.end - c.start for c in picked)
        packs.append(
            ShortPack(
                pack_id=f"pack_{uuid.uuid4().hex[:6]}",
                short_title=p_title,
                summary=(
                    f"Шорт #{pack_idx + 1}: {len(picked)} фрагм. ({pack_dur:.0f} сек) • "
                    f"оценка {vm.overall_score}/100 ({vm.viral_probability}% шанс залёта). {picked[0].reason}"
                ),
                score=vm.overall_score,
                clips=picked,
                description=desc,
                hashtags=tags,
                pinned_comment=pin,
                viral_metrics=vm,
            )
        )

    packs.sort(key=lambda p: p.score, reverse=True)
    signal_desc = ", ".join(res.signals_used) if res.signals_used else "структуре ролика"
    primary = packs[0]
    if len(packs) == 1:
        overall_summary = (
            f"Мультисигнальный анализ ({signal_desc}): найден {len(primary.clips)} фрагм. "
            f"общей длительностью {sum(c.end - c.start for c in primary.clips):.0f} сек."
        )
    else:
        overall_summary = (
            f"Мультисигнальный анализ ({signal_desc}): собрано {len(packs)} разных шортсов, "
            f"отсортированы по шансу залёта."
        )
    return primary.short_title, overall_summary, primary.clips, packs


def _analyze_locally_legacy(
    video: VideoMeta,
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    chapters: list[ChapterInfo],
    target_duration: int,
    shorts_count: int = 1,
    niche_preset: str = "general",
    pacing_mode: str = "story",
) -> tuple[str, str, list[ClipSegment], list[ShortPack]]:
    """
    Heuristic local highlight detector supporting 1..5 non-overlapping Shorts packs.
    - pacing_mode='story' (default): 1 coherent continuous scene per Short snapped to sentence boundaries.
    - pacing_mode='montage': 2-3 fast highlight cuts combined into one Short.
    """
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
        vm = compute_local_viral_metrics(
            video=video,
            clips=[clip],
            transcript=transcript,
            heatmap=heatmap,
            short_title=short_title,
        )
        pack = ShortPack(
            pack_id=f"pack_{uuid.uuid4().hex[:6]}",
            short_title=short_title,
            summary=summary,
            score=vm.overall_score,
            clips=[clip],
            description=desc,
            hashtags=tags,
            pinned_comment=pin,
            viral_metrics=vm,
        )
        return short_title, summary, [clip], [pack]

    if pacing_mode == "montage":
        desired_clips_per_pack = 3 if max_total >= 40 else 2
        if duration < 90:
            desired_clips_per_pack = 2
        window_len = max(12.0, min(22.0, max_total / desired_clips_per_pack))
    else:
        desired_clips_per_pack = 1
        window_len = max(20.0, min(max_total - 1.5, max_total * 0.90))

    # Cap pack count based on video duration
    max_possible_packs = max(1, int(duration // max(18.0, max_total * 0.7)))
    effective_packs = min(requested_packs, max_possible_packs)

    candidates = _score_local_candidates(
        video=video,
        transcript=transcript,
        heatmap=heatmap,
        chapters=chapters,
        window_len=window_len,
        desired_total_windows=max(effective_packs * desired_clips_per_pack, effective_packs * 2),
    )

    max_raw = max(c["raw_score"] for c in candidates) or 1.0
    min_raw = min(c["raw_score"] for c in candidates)
    spread = max(1.0, max_raw - min_raw)
    min_gap = max(5.0 if pacing_mode == "story" else 2.5, min(14.0, duration * 0.028))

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
        p_title = _build_hook_short_title(picked, transcript, video, pack_idx)

        desc, tags, pin = _build_local_publishing_pack(p_title, video, picked, niche_preset=niche_preset)
        vm = compute_local_viral_metrics(
            video=video,
            clips=picked,
            transcript=transcript,
            heatmap=heatmap,
            short_title=p_title,
        )
        packs.append(
            ShortPack(
                pack_id=f"pack_{uuid.uuid4().hex[:6]}",
                short_title=p_title,
                summary=f"Шорт #{pack_idx + 1}: {len(picked)} фрагм. ({pack_dur:.0f} сек) • оценка {vm.overall_score}/100 ({vm.viral_probability}% шанс залёта).",
                score=vm.overall_score,
                clips=picked,
                description=desc,
                hashtags=tags,
                pinned_comment=pin,
                viral_metrics=vm,
            )
        )

    packs.sort(key=lambda p: p.score, reverse=True)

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


def _build_hook_short_title(
    picked: list[ClipSegment],
    transcript: list[TranscriptCue],
    video: VideoMeta,
    pack_idx: int,
) -> str:
    """Create a punchy, unique Shorts headline from the clip's best spoken hook instead of repeating 'Title — Ч.1'."""
    generic_prefixes = (
        "момент #", "пик интереса", "фрагмент #", "завязка", "основная мысль", "кульминация",
        "пик эмоций", "яркий момент",
    )
    for clip in picked:
        t = (clip.title or "").strip()
        if len(t) >= 12 and not any(t.lower().startswith(g) for g in generic_prefixes):
            return t[:56]

    # Try extracting the punchiest spoken sentence inside the picked clips
    best_line = ""
    best_rank = -1
    for clip in picked:
        raw = _text_in_range(transcript, clip.start, clip.end)
        for sent in re.split(r"[.!?\n]+", raw):
            s = re.sub(r"\s+", " ", sent).strip()
            words = s.split()
            if len(words) < 3:
                continue
            low = s.lower()
            if any(p in low for p in BORING_INTRO_PHRASES) or any(p in low for p in PENALTY_PHRASES):
                continue
            rank = sum(2 for w in re.findall(r"[\wа-яА-ЯёЁ]+", low) if w in HOOK_WORDS or w in EMOTION_WORDS)
            if "?" in sent or "!" in sent:
                rank += 2
            if re.search(r"\d", s):
                rank += 1
            if 4 <= len(words) <= 9:
                rank += 2
            if rank > best_rank:
                best_rank = rank
                best_line = " ".join(words[:7])

    if best_line and len(best_line) >= 10:
        clean = best_line[:52].rstrip(" ,;:-")
        return clean[0].upper() + clean[1:]

    hooks = ["Самый неожиданный момент", "Главный поворот ролика", "Лучший хайлайт выпуска", "Момент, который все пересматривают", "Кульминация истории"]
    base = re.sub(r"\s+", " ", video.title or "").strip()
    if len(base) > 34:
        cut = base[:34]
        sp = cut.rfind(" ")
        base = cut[:sp] if sp >= 14 else cut
    base = base.rstrip(" .,-—|:")
    tag = hooks[pack_idx % len(hooks)]
    return f"{tag}: {base}" if base else tag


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
    local_llm_url: Optional[str] = None,
    local_llm_model: Optional[str] = None,
    pacing_mode: str = "story",
    signals: Optional[MediaSignals] = None,
) -> tuple[str, Optional[str], str, str, list[ClipSegment], list[ShortPack]]:
    """
    Returns: (analysis_mode_used, notice, short_title, overall_summary, clips, shorts_packs)
    Every Short comes with ready-to-post text (title variants, description, hashtags, pinned comment).
    """
    result = await _analyze_video_impl(
        video=video,
        transcript=transcript,
        heatmap=heatmap,
        chapters=chapters,
        target_duration=target_duration,
        mode=mode,
        shorts_count=shorts_count,
        niche_preset=niche_preset,
        custom_prompt=custom_prompt,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        local_llm_url=local_llm_url,
        local_llm_model=local_llm_model,
        pacing_mode=pacing_mode,
        signals=signals,
    )
    _finalize_publish_text(result[5], video, transcript, niche_preset)
    return result


async def _analyze_video_impl(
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
    local_llm_url: Optional[str] = None,
    local_llm_model: Optional[str] = None,
    pacing_mode: str = "story",
    signals: Optional[MediaSignals] = None,
) -> tuple[str, Optional[str], str, str, list[ClipSegment], list[ShortPack]]:
    """
    Returns: (analysis_mode_used, notice, short_title, overall_summary, clips, shorts_packs)
    Priority in 'auto' mode: Gemini API key -> Local LLM (Ollama/LM Studio) -> Local multi-signal engine.
    The multi-signal engine always runs first: its top candidates are handed to the LLM as grounded
    hints and it is the fallback when no LLM is available.
    """
    effective_key = (gemini_api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    effective_local_url = (local_llm_url or "").strip() or os.environ.get("CLIPPULSE_LOCAL_LLM_URL", "").strip()
    effective_local_model = (local_llm_model or "").strip() or os.environ.get("CLIPPULSE_LOCAL_LLM_MODEL", "").strip()
    resolved_model, model_notice = normalize_gemini_model(gemini_model)

    engine = run_highlight_engine(
        video, transcript, heatmap, chapters, target_duration, shorts_count, pacing_mode, signals
    )
    candidates_text = format_candidates_for_prompt(engine.top_candidates) if engine and engine.top_candidates else ""
    llm_kwargs = dict(
        video=video,
        transcript=transcript,
        heatmap=heatmap,
        chapters=chapters,
        target_duration=target_duration,
        shorts_count=shorts_count,
        niche_preset=niche_preset,
        custom_prompt=custom_prompt,
        pacing_mode=pacing_mode,
        candidates_text=candidates_text,
    )

    def _local() -> tuple[str, str, list[ClipSegment], list[ShortPack]]:
        return analyze_locally(
            video=video,
            transcript=transcript,
            heatmap=heatmap,
            chapters=chapters,
            target_duration=target_duration,
            shorts_count=shorts_count,
            niche_preset=niche_preset,
            pacing_mode=pacing_mode,
            signals=signals,
            engine_result=engine,
        )

    errors: list[str] = []
    if mode in ("auto", "ai") and effective_key:
        try:
            short_title, summary, clips, packs = await analyze_with_gemini(
                api_key=effective_key, model=resolved_model, **llm_kwargs
            )
            return "ai", model_notice, short_title, summary, clips, packs
        except Exception as exc:
            errors.append(f"Gemini: {exc}")

    if mode in ("auto", "local_llm") and effective_local_url:
        try:
            short_title, summary, clips, packs = await analyze_with_local_llm(
                base_url=effective_local_url, model=effective_local_model or None, **llm_kwargs
            )
            note = f"Использован бесплатный локальный ИИ ({effective_local_model or effective_local_url})."
            if errors:
                note = f"Gemini недоступен — использован локальный ИИ ({effective_local_model or effective_local_url})."
            return "local_llm", note, short_title, summary, clips, packs
        except Exception as exc:
            errors.append(f"Локальный ИИ: {exc}")

    notice: Optional[str] = None
    if errors:
        notice = f"ИИ-анализ не сработал ({'; '.join(e[:160] for e in errors)}). Использован локальный мультисигнальный анализ."
    elif mode == "ai" and not effective_key:
        notice = "API-ключ Gemini не задан — выполнен локальный анализ. Добавьте ключ или локальный ИИ (Ollama) в настройках."
    elif mode == "local_llm" and not effective_local_url:
        notice = "Адрес локального ИИ (Ollama / LM Studio) не указан в настройках — выполнен локальный анализ."

    short_title, summary, clips, packs = _local()
    return "local", notice, short_title, summary, clips, packs


async def score_short_cut(
    video: VideoMeta,
    short_title: str,
    clips: list[ClipSegment],
    transcript: list[TranscriptCue],
    heatmap: list[HeatmapPoint],
    burn_subtitles: bool = True,
    remove_silence: bool = False,
    crop_mode: str = "smart",
    aspect_ratio: str = "9:16",
    mode: str = "auto",
    gemini_api_key: Optional[str] = None,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    local_llm_url: Optional[str] = None,
    local_llm_model: Optional[str] = None,
) -> ViralMetrics:
    """Evaluate any edited Short cut on a 0–100 viral scale (Gemini AI or Local LLM when available, else local engine)."""
    local_vm = compute_local_viral_metrics(
        video=video,
        clips=clips,
        transcript=transcript,
        heatmap=heatmap,
        short_title=short_title,
        burn_subtitles=burn_subtitles,
        remove_silence=remove_silence,
        crop_mode=crop_mode,
        aspect_ratio=aspect_ratio,
    )

    effective_key = (gemini_api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    effective_local_url = (local_llm_url or "").strip() or os.environ.get("CLIPPULSE_LOCAL_LLM_URL", "").strip()
    effective_local_model = (local_llm_model or "").strip() or os.environ.get("CLIPPULSE_LOCAL_LLM_MODEL", "").strip()

    use_gemini = mode in ("auto", "ai") and bool(effective_key)
    use_local_llm = (not use_gemini) and mode in ("auto", "local_llm") and bool(effective_local_url)
    if not use_gemini and not use_local_llm:
        return local_vm

    active = [c for c in clips if c.enabled and c.end > c.start + 0.3]
    if not active:
        return local_vm

    resolved_model, _ = normalize_gemini_model(gemini_model)
    total_dur = sum(c.end - c.start for c in active)
    clip_lines = []
    for idx, c in enumerate(active, start=1):
        txt = _text_in_range(transcript, c.start, c.end) or c.excerpt or "(нет текста)"
        hm = _heatmap_score(heatmap, c.start, c.end)
        hm_txt = f" | YouTube Heatmap: {int(hm * 100)}%" if heatmap else ""
        clip_lines.append(f"Фрагмент #{idx} [{c.start:.1f}–{c.end:.1f}s, {c.end - c.start:.1f}s{hm_txt}]: {txt}")
    clips_block = "\n".join(clip_lines)

    prompt = f"""Ты эксперт по алгоритмам YouTube Shorts / Reels / TikTok с опытом оценки удержания аудитории.
Оцени эту конкретную нарезку строго и честно по шкале от 0 до 100 (где 100 — гарантированный виральный хит).

Исходное видео: {video.title} ({video.channel})
Заголовок шортса: {short_title or video.title}
Длительность нарезки: {total_dur:.1f} сек | Формат: {aspect_ratio} ({crop_mode}) | Субтитры: {'Да' if burn_subtitles else 'Нет'} | Вырезание пауз: {'Да' if remove_silence else 'Нет'}

Фрагменты и текст нарезки:
{clips_block}

Выставь честные баллы 0..100:
- overall_score (итоговый балл 0–100)
- viral_probability (вероятность залёта в %, 1–99)
- hook_score (захват внимания в первые 3 сек)
- interest_score (интерес и ценность темы)
- engagement_score (потенциал комментариев, лайков, репостов)
- retention_score (динамика, темп, досматриваемость)
- emotion_score (эмоциональный отклик и драматургия)
- payoff_score (сильная концовка / развязка / пересмотр)
- verdict (короткий вердикт на русском до 60 символов)
- strengths (2–3 сильные стороны на русском)
- improvements (2–3 конкретных совета, как поднять балл на русском)

Верни строго валидный JSON по схеме."""

    try:
        if use_gemini:
            async with httpx.AsyncClient(timeout=35.0) as client:
                resp = await client.post(
                    "https://generativelanguage.googleapis.com/v1/interactions",
                    headers={"Content-Type": "application/json", "x-goog-api-key": effective_key},
                    json={
                        "model": resolved_model,
                        "input": prompt,
                        "store": False,
                        "generation_config": {"temperature": 0.3},
                        "response_format": {
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": _viral_metrics_json_schema(),
                        },
                    },
                )
                if resp.status_code == 200:
                    raw_text = _extract_interaction_text(resp.json())
                    if raw_text:
                        return _parse_ai_viral_metrics(_extract_json_object(raw_text), local_vm)
        elif use_local_llm:
            v1_url = _normalize_local_llm_base(effective_local_url)
            chosen = effective_local_model
            if not chosen:
                pr = await probe_local_llm(v1_url)
                chosen = pr["models"][0] if pr["available"] and pr["models"] else ""
            if chosen:
                async with httpx.AsyncClient(timeout=35.0) as client:
                    resp = await client.post(
                        f"{v1_url}/chat/completions",
                        json={
                            "model": chosen,
                            "messages": [
                                {"role": "system", "content": "Отвечай строго одним валидным JSON-объектом."},
                                {"role": "user", "content": prompt},
                            ],
                            "temperature": 0.3,
                        },
                    )
                    if resp.status_code == 200:
                        choices = resp.json().get("choices") or []
                        raw_text = str((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
                        if raw_text:
                            return _parse_ai_viral_metrics(_extract_json_object(raw_text), local_vm)
    except Exception:
        pass

    return local_vm
