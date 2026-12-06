"""
Ready-to-post text for every Short: title variants, description, hashtags and a pinned comment.

Built locally from what the Short actually contains (its spoken lines, names and topic words, the reactions
the engine found), so it works without any AI key. Gemini / local LLM packs keep their own text and only
get the missing pieces filled in.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from .models import ClipSegment, TranscriptCue, VideoMeta

WORD_RX = re.compile(r"[A-Za-zА-Яа-яЁёІіЇїЄєҐґ][A-Za-zА-Яа-яЁёІіЇїЄєҐґ0-9'’-]*")
SENT_SPLIT_RX = re.compile(r"(?<=[.!?…])\s+")
LATIN_RX = re.compile(r"[A-Za-z]")
CYR_RX = re.compile(r"[А-Яа-яЁёІіЇїЄєҐґ]")

STOP_WORDS = {
    # ru
    "это", "этот", "эта", "эти", "этого", "этой", "этом", "тому", "того", "такой", "такая", "такие", "такое",
    "когда", "потом", "тогда", "теперь", "сейчас", "всегда", "никогда", "очень", "просто", "можно", "нужно",
    "надо", "будет", "было", "были", "была", "быть", "есть", "который", "которая", "которые", "которого",
    "который", "чтобы", "потому", "почему", "только", "вообще", "кстати", "значит", "например", "конечно",
    "здесь", "where", "какой", "какая", "какие", "какого", "своей", "своих", "своим", "свой", "своя", "себя",
    "тебя", "меня", "него", "нему", "ними", "наши", "ваши", "всего", "всех", "всем", "вместе", "после",
    "перед", "через", "между", "самый", "самая", "самое", "другой", "другая", "другие", "ничего", "никто",
    "сразу", "опять", "снова", "давай", "давайте", "ребята", "блин", "короче", "вот", "ладно", "хорошо",
    "человек", "люди", "людей", "время", "раз", "году", "года", "лет", "день", "дней", "видео", "ролик",
    "канал", "сегодня", "вчера", "завтра", "много", "мало", "больше", "меньше", "лучше", "хуже", "сколько",
    "почти", "совсем", "много", "немного", "сначала", "довольно", "действительно", "именно", "также",
    # uk
    "який", "яка", "які", "тому", "коли", "тепер", "дуже", "просто", "можна", "треба", "буде", "було",
    # en
    "about", "after", "again", "also", "because", "before", "being", "could", "doing", "every", "going",
    "gonna", "have", "here", "just", "know", "like", "little", "really", "right", "should", "something",
    "still", "that", "their", "there", "these", "thing", "think", "this", "those", "through", "video",
    "want", "what", "when", "where", "which", "while", "with", "would", "yeah", "your", "people",
}
VERB_ENDINGS = (
    "ться", "тся", "ешь", "ете", "ают", "яют", "ить", "ать", "ять", "еть", "уть", "ыть", "ала", "ало",
    "али", "ила", "или", "ело", "ели", "ется", "ются", "ишь", "ите", "ала", "нул", "нула", "вал", "вала",
)
ADJ_ENDINGS = ("ый", "ий", "ая", "яя", "ое", "ее", "ые", "ие", "ого", "его", "ому", "ему", "ыми", "ими", "ую", "юю")
ADV_ENDINGS = ("льно", "тельно", "енно", "анно", "чно", "ше", "ще", "жно", "дно", "ено")
STOP_WORDS |= {
    "тысяч", "тысячи", "тысячу", "рублей", "рубля", "долларов", "доллара", "миллион", "миллиона", "миллионов",
    "процентов", "минут", "минуты", "секунд", "часов", "часа", "месяц", "месяца", "неделю", "проблем",
    "проблема", "вопрос", "вопросы", "ответ", "случае", "образом", "смысле", "момент", "моменте", "вариант",
}

NICHE_TAGS = {
    "podcast": ["#подкаст", "#интервью"],
    "humor": ["#юмор", "#смешно"],
    "education": ["#факты", "#обучение"],
    "business": ["#бизнес", "#деньги"],
    "aggressive_hook": ["#интересно", "#жиза"],
    "general": ["#интересно"],
    "custom": [],
}


@dataclass
class PublishPack:
    title_variants: list[str] = field(default_factory=list)
    description: str = ""
    hashtags: list[str] = field(default_factory=list)
    pinned_comment: str = ""


def _clean(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "")).strip()
    return re.sub(r"(\w) -(?=\w)", r"\1-", t)


def _cut_words(text: str, max_len: int) -> str:
    t = _clean(text)
    if len(t) <= max_len:
        return t
    cut = t[:max_len]
    sp = cut.rfind(" ")
    if sp >= max_len * 0.5:
        cut = cut[:sp]
    return cut.rstrip(" ,;:-—") + "…"


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT_RX.split(_clean(text)) if s.strip()]


def _is_english(text: str) -> bool:
    lat = len(LATIN_RX.findall(text or ""))
    cyr = len(CYR_RX.findall(text or ""))
    return lat > 40 and lat > cyr * 2


def _clip_text(clips: list[ClipSegment], transcript: Optional[list[TranscriptCue]]) -> str:
    if transcript:
        parts = [
            c.text for c in transcript
            if any(c.end > cl.start + 0.2 and c.start < cl.end - 0.2 for cl in clips)
        ]
        if parts:
            return _clean(" ".join(parts))
    return _clean(" ".join(c.excerpt for c in clips if c.excerpt))


def _stem(word: str) -> str:
    return word.lower().replace("ё", "е")[:6]


def extract_keywords(
    clip_text: str,
    full_text: str = "",
    video_title: str = "",
    limit: int = 4,
) -> list[str]:
    """Names and topic words of the clip: capitalised mid-sentence words, title words, distinctive nouns."""
    title_stems = {_stem(w) for w in WORD_RX.findall(video_title or "") if len(w) >= 4}
    proper = proper_name_stems(f"{full_text} {clip_text}", video_title)
    scores: Counter[str] = Counter()
    display: dict[str, str] = {}
    clip_counts: Counter[str] = Counter()
    for w in WORD_RX.findall(clip_text or ""):
        low = w.lower().strip("'’-")
        if len(low) < 4 or low in STOP_WORDS or low.isdigit():
            continue
        st = _stem(low)
        is_name = st in proper
        if not is_name and (
            len(low) < 5 or low.endswith(VERB_ENDINGS) or low.endswith(ADJ_ENDINGS) or low.endswith(ADV_ENDINGS)
        ):
            continue
        clip_counts[st] += 1
        if is_name or st not in display:
            display[st] = low
    full_counts: Counter[str] = Counter(_stem(w) for w in WORD_RX.findall(full_text or "") if len(w) >= 4)
    full_total = max(1, sum(full_counts.values()))
    clip_total = max(1, sum(clip_counts.values()))
    for st, cnt in clip_counts.items():
        if st in proper:
            scores[st] += 3.0
        if st in title_stems:
            scores[st] += 2.0
        if st not in proper and st not in title_stems and cnt < 2:
            continue  # a common word said once is not a topic
        scores[st] += min(3, cnt)
        if full_counts and (cnt / clip_total) > 2.5 * (full_counts.get(st, 0) / full_total):
            scores[st] += 1.0  # much more frequent here than in the rest of the video
    ranked = [display[st] for st, sc in scores.most_common() if sc >= 3.0]
    return ranked[:limit]


def proper_name_stems(text: str, video_title: str = "") -> set[str]:
    """Stems of words written with a capital letter in the middle of sentences (names, places, games)."""
    cap: Counter[str] = Counter()
    low: Counter[str] = Counter()
    for sent in _sentences(text) or [text]:
        for i, w in enumerate(WORD_RX.findall(sent)):
            if len(w) < 4 or i == 0:
                continue
            st = _stem(w)
            if w[:1].isupper() and not w.isupper():
                cap[st] += 1
            else:
                low[st] += 1
    for i, w in enumerate(WORD_RX.findall(video_title or "")):
        if len(w) >= 4 and w[:1].isupper() and not w.isupper() and w.lower() not in STOP_WORDS:
            cap[_stem(w)] += 1 if i else 0
    return {st for st, c in cap.items() if c >= 1 and c >= 2 * low.get(st, 0)}


def _tagify(word: str) -> str:
    return "#" + re.sub(r"[^0-9A-Za-zА-Яа-яЁёІіЇїЄєҐґ_]", "", word.lower())


def build_hashtags(keywords: list[str], niche_preset: str, channel: str = "", english: bool = False) -> list[str]:
    tags = ["#shorts"]
    for k in keywords[:4]:
        tags.append(_tagify(k))
    tags += NICHE_TAGS.get(niche_preset, NICHE_TAGS["general"]) if not english else []
    ch = re.sub(r"[^0-9A-Za-zА-Яа-яЁё]", "", channel or "")
    if 3 <= len(ch) <= 24:
        tags.append(f"#{ch.lower()}")
    out: list[str] = []
    for t in tags:
        if len(t) > 2 and t.lower() not in {x.lower() for x in out}:
            out.append(t)
    return out[:8]


def build_title_variants(
    short_title: str,
    clip_text: str,
    keywords: list[str],
    names: Optional[set[str]] = None,
) -> list[str]:
    variants: list[str] = []

    def norm(t: str) -> str:
        return re.sub(r"[^\w ]", "", t.lower()).strip()

    def add(t: str) -> None:
        t = _cut_words(t.strip(" \"'"), 80)
        n = norm(t)
        if len(t) < 8 or any(n == norm(v) or n in norm(v) for v in variants):
            return
        variants.append(t)

    if short_title:
        add(short_title)
    sents = _sentences(clip_text)
    question = next((s for s in sents if s.endswith("?") and 4 <= len(s.split()) <= 14), None)
    if question:
        add(question)
    strong = next((s for s in sents if s.endswith("!") and 4 <= len(s.split()) <= 12), None)
    if strong:
        add(f"«{strong}»")
    if sents:
        first_words = sents[0].split()
        if len(first_words) > 8:
            add(" ".join(first_words[:7]).rstrip(",;:—-") + "…")
    # "Булгаков: …" only for real names / places, never for an ordinary word
    topic_word = next((k for k in keywords if names and _stem(k) in names), None)
    if topic_word and short_title:
        topic = topic_word[:1].upper() + topic_word[1:]
        if _stem(topic_word) not in {_stem(w) for w in WORD_RX.findall(short_title)}:
            add(f"{topic}: {short_title[:1].lower() + short_title[1:]}")
    return variants[:4]


def _seed(text: str) -> int:
    return int(hashlib.md5((text or "").encode("utf-8")).hexdigest()[:8], 16)


def build_pinned_comment(clips: list[ClipSegment], clip_text: str, short_title: str, english: bool) -> str:
    reasons = " ".join(c.reason or "" for c in clips)
    if english:
        if "Смех" in reasons:
            return "Who else lost it at this moment? 😂"
        pool = ["Agree or not? Tell me in the comments 👇", "What would you do in his place? 👇",
                "Watched till the end? Drop a 🔥"]
        return pool[_seed(short_title) % len(pool)]
    if "Смех" in reasons:
        return "Кто тоже не сдержал смех на этом моменте? 😂"
    if "Аплодисменты" in reasons:
        return "Заслуженные овации? Пишите своё мнение 👇"
    if "Зрители отметили" in reasons:
        return "Именно этот момент зрители отмечают в комментариях. А вам как? 👇"
    if "Крик" in reasons:
        return "Как бы вы отреагировали на его месте? 😱"
    pool = [
        "Согласны? Пишите своё мнение в комментариях 👇",
        "А что бы вы сделали на его месте? 👇",
        "Досмотрели до конца? Ставьте 🔥",
        "Какой момент зацепил больше всего? Пишите 👇",
    ]
    return pool[_seed(short_title) % len(pool)]


def build_description(
    short_title: str,
    clip_text: str,
    video: VideoMeta,
    english: bool,
) -> str:
    lines = [short_title, ""] if short_title else []
    teaser = ""
    for s in _sentences(clip_text):
        if short_title and _clean(s).lower().rstrip("?!.…") == short_title.lower().rstrip("?!.…"):
            continue
        teaser = (teaser + " " + s).strip()
        if len(teaser) >= 90:
            break
    if teaser:
        lines += [_cut_words(teaser, 200), ""]
    lines.append("👉 Follow for more moments like this" if english else "👉 Подписывайтесь, чтобы не пропустить лучшие моменты")
    if video.source_type == "youtube" and (video.channel or video.title):
        src = f"{video.channel} — «{_cut_words(video.title, 90)}»" if video.channel else f"«{_cut_words(video.title, 90)}»"
        lines += ["", f"🎬 {'Source' if english else 'Источник'}: {src}"]
    return "\n".join(lines).strip()


def build_publish_pack(
    short_title: str,
    video: VideoMeta,
    clips: list[ClipSegment],
    niche_preset: str = "general",
    transcript: Optional[list[TranscriptCue]] = None,
) -> PublishPack:
    clip_text = _clip_text(clips, transcript)
    english = _is_english(clip_text or video.title)
    full_text = " ".join(c.text for c in (transcript or [])[:4000])
    keywords = extract_keywords(clip_text, full_text, video.title)
    names = proper_name_stems(f"{full_text} {clip_text}", video.title)
    hashtags = build_hashtags(keywords, niche_preset, video.channel if video.source_type == "youtube" else "", english)
    return PublishPack(
        title_variants=build_title_variants(short_title, clip_text, keywords, names),
        description=build_description(short_title, clip_text, video, english),
        hashtags=hashtags,
        pinned_comment=build_pinned_comment(clips, clip_text, short_title, english),
    )
