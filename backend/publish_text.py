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
    "ит",  # говорит, смотрит, стоит (names are checked before endings, so «Давид» stays)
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
    "education": ["#факты", "#познавательно"],
    "business": ["#бизнес", "#деньги"],
    "aggressive_hook": ["#интересно", "#жиза"],
    "general": ["#интересно"],
    "custom": [],
    # detected from the video itself (YouTube category, author tags, title)
    "gaming": ["#игры", "#гейминг"],
    "animation": ["#мультик", "#анимация"],
    "history": ["#история", "#факты"],
    "sport": ["#спорт"],
    "music": ["#музыка"],
    "news": ["#новости"],
    "howto": ["#лайфхаки"],
    "auto": ["#авто"],
    "animals": ["#животные"],
}
NICHE_TAGS_EN = {
    "podcast": ["#podcast"], "humor": ["#funny"], "education": ["#facts"], "business": ["#business"],
    "gaming": ["#gaming"], "animation": ["#animation"], "history": ["#history"], "sport": ["#sports"],
    "music": ["#music"], "news": ["#news"], "howto": ["#lifehacks"], "auto": ["#cars"], "animals": ["#animals"],
}
# Niches the user picks on purpose keep their tags; "general" / "aggressive_hook" let the video decide
USER_NICHES = {"podcast", "humor", "education", "business", "custom"}

# Games and franchises viewers search for: the canonical tag plus the spelling Russian viewers type.
# (pattern on lower-cased text, tags, is it a game)
TOPICS: list[tuple[re.Pattern[str], list[str], bool]] = [
    (re.compile(p), tags, game)
    for p, tags, game in [
        (r"\bdota|\bдот(?:а|у|е|ы|ер\w*)\b", ["#dota2", "#дота2"], True),
        (r"\bgta\s*(?:6|vi)\b|\bгта\s*6\b", ["#gta6", "#гта6"], True),
        (r"\bgta\b|\bгта\b", ["#gta", "#гта"], True),
        (r"among[\s_]*us|амонг[\s_]*ас", ["#amongus", "#амонгас"], True),
        (r"minecraft|майнкрафт", ["#minecraft", "#майнкрафт"], True),
        (r"\bcs\s*:?\s*(?:2|go)\b|counter[\s-]*strike|\bксго\b|\bкс\s*(?:2|го)\b|контр[\s-]*страйк", ["#cs2", "#кс2"], True),
        (r"fortnite|фортнайт", ["#fortnite", "#фортнайт"], True),
        (r"valorant|валорант", ["#valorant", "#валорант"], True),
        (r"roblox|роблокс", ["#roblox", "#роблокс"], True),
        (r"brawl\s*stars|бравл", ["#brawlstars", "#бравлстарс"], True),
        (r"\bpubg|\bпубг|\bпабг", ["#pubg", "#пабг"], True),
        (r"standoff|стандофф|стендофф", ["#standoff2", "#стандофф2"], True),
        (r"genshin|геншин", ["#genshinimpact", "#геншин"], True),
        (r"world\s*of\s*tanks|\bwot\b|мир\s*танков", ["#миртанков", "#worldoftanks"], True),
        (r"league\s*of\s*legends", ["#leagueoflegends"], True),
        (r"apex\s*legends|\bапекс", ["#apexlegends"], True),
        (r"call\s*of\s*duty|warzone|варзон", ["#callofduty", "#warzone"], True),
        (r"\bfifa\b|\bфифа\b|\bea\s*(?:sports\s*)?fc\b", ["#eafc", "#фифа"], True),
        (r"clash\s*royale|клеш\s*рояль", ["#clashroyale"], True),
        (r"hearthstone|хартстоун", ["#hearthstone"], True),
        (r"tarkov|тарков", ["#tarkov", "#тарков"], True),
        (r"\bfnaf\b|\bфнаф\b|five\s*nights\s*at", ["#fnaf", "#фнаф"], True),
        (r"cyberpunk|киберпанк", ["#cyberpunk2077"], True),
        (r"terraria|террари", ["#terraria"], True),
        (r"the\s*sims|\bсимс\b", ["#thesims", "#симс"], True),
        (r"skyrim|скайрим", ["#skyrim"], True),
        (r"elden\s*ring", ["#eldenring"], True),
        (r"dead\s*by\s*daylight|\bдбд\b", ["#deadbydaylight", "#дбд"], True),
        (r"witcher|ведьмак", ["#ведьмак", "#witcher"], False),
    ]
]
NICHE_WORDS: list[tuple[str, re.Pattern[str]]] = [
    (niche, re.compile(p))
    for niche, p in [
        ("animation", r"мульт|анимац|animation|cartoon|animated"),
        ("podcast", r"подкаст|podcast|интервью|interview"),
        ("history", r"уроки\s+истории|истори[яи]\s+(?:росси|ссср|мира|войн)|историческ|\bhistory\b|^история$"),
        ("sport", r"футбол|хокке|баскетбол|\bбокс\b|\bufc\b|\bmma\b|\bмма\b|^спорт|football|soccer|basketball|boxing"),
        ("business", r"бизнес|заработ|инвестиц|стартап|предприним|маркетинг|business|startup|investing"),
        ("humor", r"прикол|юмор|смешн|ржак|стендап|stand[\s-]?up|comedy|funny"),
        ("education", r"^факты|интересные\s+факты|научн|\bнаука\b|\bлекци|science|explained"),
        ("music", r"^музыка|\bпесн[яиюе]|\bmusic\b|\bsong\b"),
    ]
]
CATEGORY_NICHES = {
    "Gaming": "gaming", "Comedy": "humor", "Education": "education", "Science & Technology": "education",
    "Film & Animation": "animation", "Sports": "sport", "Music": "music", "News & Politics": "news",
    "Howto & Style": "howto", "Autos & Vehicles": "auto", "Pets & Animals": "animals",
}


def detect_niche(video: VideoMeta, full_text: str = "") -> tuple[Optional[str], list[str]]:
    """
    Niche of the video and topic tags (games, franchises) from what YouTube and the author say about it:
    category, the author's tags and hashtags, the title. A local file only has its name and its speech,
    so a game counts there when it is named several times.
    """
    sources = [s.lower().replace("ё", "е") for s in [video.title, *(video.tags or [])] if s]
    scores: Counter[str] = Counter()
    topic_tags: list[str] = []
    game_found = False
    for rx, tags, is_game in TOPICS:
        if any(rx.search(s) for s in sources):
            if not any(t in topic_tags for t in tags):
                topic_tags += tags
            game_found = game_found or is_game
        if len(topic_tags) >= 2:
            break
    if not topic_tags and full_text:
        text = full_text.lower().replace("ё", "е")
        for rx, tags, is_game in TOPICS:
            if len(rx.findall(text)) >= 4:
                topic_tags, game_found = tags[:], is_game
                break
    if game_found:
        scores["gaming"] += 1.5  # a cartoon / podcast about a game named so by its author stays that
    for niche, rx in NICHE_WORDS:
        hits = sum(1 for s in sources if rx.search(s))
        if hits:
            scores[niche] += 1.0 + 0.5 * min(4, hits - 1)
    for cat in video.categories or []:
        if cat in CATEGORY_NICHES:
            scores[CATEGORY_NICHES[cat]] += 1.5
    niche = scores.most_common(1)[0][0] if scores else None
    return niche, topic_tags[:2]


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


def canonical_forms(keywords: list[str], text: str, author_tags: list[str]) -> list[str]:
    """
    Hashtags in the form people search for, not the case the speaker used: «Булгакову» -> #булгаков.
    The author's own tag wins; otherwise the shortest form heard (usually the nominative), most frequent first.
    A form may differ only in its ending, so «Сталинграда» never becomes #сталин.
    """
    def related(form: str, k: str) -> bool:
        return (
            _stem(form) == _stem(k)
            and len(k) - len(form) <= 2
            and k.startswith(form[: max(4, len(form) - 2)])
            and not form.endswith(VERB_ENDINGS)
            and not form.endswith(ADJ_ENDINGS)
        )

    tag_words = {w for t in author_tags for w in WORD_RX.findall(t.lower().replace("ё", "е")) if len(w) >= 4}
    forms = Counter(w.lower().replace("ё", "е") for w in WORD_RX.findall(text or "") if len(w) >= 4)
    out: list[str] = []
    for k in keywords:
        kl = k.lower().replace("ё", "е")
        from_tags = sorted((w for w in tag_words if related(w, kl)), key=len)
        if from_tags:
            out.append(from_tags[0])
            continue
        heard = [(f, c) for f, c in forms.items() if related(f, kl)]
        if heard:
            shortest = min(len(f) for f, _ in heard)
            out.append(max((fc for fc in heard if len(fc[0]) == shortest), key=lambda fc: (fc[1], fc[0] == kl))[0])
        else:
            out.append(k)
    return out


def _same_tag(a: str, b: str) -> bool:
    """#дота2 ~ дота, #история ~ истории: one topic should not take two of the eight slots."""
    a, b = a.lower().lstrip("#").replace("ё", "е"), b.lower().lstrip("#").replace("ё", "е")
    if a == b:
        return True
    if min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)):
        return True
    return min(len(a), len(b)) >= 5 and _stem(a) == _stem(b)


def niche_tags_for(niche_preset: str, detected: Optional[str], english: bool = False) -> list[str]:
    table = NICHE_TAGS_EN if english else NICHE_TAGS
    if niche_preset in USER_NICHES:
        key = niche_preset
    elif detected:
        key = detected
    else:
        key = niche_preset if niche_preset in NICHE_TAGS else "general"
    return list(table.get(key, []))


def build_hashtags(
    keywords: list[str],
    niche_preset: str,
    channel: str = "",
    english: bool = False,
    topic_tags: Optional[list[str]] = None,
    detected_niche: Optional[str] = None,
) -> list[str]:
    """#shorts, the game / franchise, names and topic words of the clip, the niche, the source channel (max 8)."""
    head = ["#shorts", *(topic_tags or [])[:2]]
    niche = niche_tags_for(niche_preset, detected_niche, english)[:2]
    ch = re.sub(r"[^0-9A-Za-zА-Яа-яЁё]", "", channel or "")
    tail = niche + ([f"#{ch.lower()}"] if 3 <= len(ch) <= 24 else [])
    out: list[str] = []

    def add(t: str) -> None:
        if len(t) > 2 and not any(_same_tag(t, x) for x in out):
            out.append(t)

    for t in head:
        add(t)
    room = 8 - len(out) - len(tail)
    for k in keywords[:4]:
        if room <= 0:
            break
        before = len(out)
        add(_tagify(k))
        room -= len(out) - before
    for t in tail:
        add(t)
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
    keywords = canonical_forms(extract_keywords(clip_text, full_text, video.title), f"{full_text} {clip_text}",
                               video.tags or [])
    names = proper_name_stems(f"{full_text} {clip_text}", video.title)
    detected_niche, topic_tags = detect_niche(video, full_text)
    hashtags = build_hashtags(
        keywords,
        niche_preset,
        video.channel if video.source_type == "youtube" else "",
        english,
        topic_tags=topic_tags,
        detected_niche=detected_niche,
    )
    return PublishPack(
        title_variants=build_title_variants(short_title, clip_text, keywords, names),
        description=build_description(short_title, clip_text, video, english),
        hashtags=hashtags,
        pinned_comment=build_pinned_comment(clips, clip_text, short_title, english),
    )
