"""
Readable errors. yt-dlp, FFmpeg and CUDA fail with long English messages; the card should say in plain Russian
what happened and what to do. The technical tail is kept, shortened, for when the user asks for help.
"""
from __future__ import annotations

import re

_RULES: list[tuple[str, str]] = [
    (r"confirm (?:that )?you(?:'|’)?re not a bot|not a bot",
     "YouTube просит подтвердить, что вы не бот. В настройках включите «Cookies из браузера» (браузер, где вы "
     "вошли в YouTube) или загрузите cookies.txt, затем повторите."),
    (r"confirm your age|age[- ]restricted|inappropriate for some users",
     "Видео с ограничением по возрасту. Нужны cookies аккаунта, которому больше 18: включите «Cookies из браузера» "
     "в настройках."),
    (r"private video|video is private",
     "Видео приватное — его может смотреть только владелец."),
    (r"members[- ]only|join this channel|available to this channel's members",
     "Видео только для спонсоров канала — без подписки его не скачать."),
    (r"premieres in|live event will begin|this live event|is_live|is a live stream|live stream (?:recording )?is not available",
     "Это трансляция или премьера, которая ещё не закончилась. Попробуйте, когда запись появится на канале."),
    (r"not available in your country|blocked it in your country|geo.?restrict",
     "Видео заблокировано в вашей стране. Поможет прокси или VPN (поле «Прокси» в настройках)."),
    (r"video unavailable|has been removed|no longer available|account associated with this video has been terminated",
     "Видео недоступно: удалено, скрыто или заблокировано."),
    (r"http error 429|too many requests",
     "YouTube временно ограничил запросы с вашего IP. Подождите 10–30 минут или включите cookies/прокси."),
    (r"http error 403|403: forbidden",
     "YouTube отклонил скачивание (ошибка 403). Обычно помогает обновление yt-dlp — перезапустите программу через "
     "run.ps1 — или включение cookies."),
    (r"requested format is not available|no video formats found",
     "YouTube не отдал подходящий формат видео. Перезапустите программу (обновится yt-dlp) и повторите."),
    (r"no space left on device|errno 28|disk full|not enough space",
     "На диске закончилось место. Очистите кэш и старые ролики в настройках («Хранилище»)."),
    (r"cuda out of memory|out of memory|cudaerrormemoryallocation|cublas_status_alloc_failed",
     "Видеокарте не хватило памяти. Закройте игры и другие программы, которые используют GPU, и повторите."),
    (r"getaddrinfo failed|failed to resolve|name or service not known|temporary failure in name resolution"
     r"|unable to download webpage|connection (?:reset|refused|aborted)|timed out|read timeout|network is unreachable",
     "Нет связи с YouTube. Проверьте интернет или VPN и повторите."),
    (r"is not a valid url|unsupported url",
     "Это не похоже на ссылку на видео YouTube. Скопируйте ссылку из адресной строки ролика."),
    (r"invalid data found when processing input|moov atom not found|could not find codec parameters",
     "Видеофайл повреждён или не докачан. Загрузите его заново."),
]
_COMPILED = [(re.compile(rx, re.IGNORECASE), text) for rx, text in _RULES]
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def explain_error(exc: BaseException | str, limit: int = 180) -> str:
    """Plain-language message for a failure, with a short technical tail. Unknown errors pass through as is."""
    raw = _ANSI.sub("", str(exc) or exc.__class__.__name__ if isinstance(exc, BaseException) else str(exc)).strip()
    raw = re.sub(r"^(?:ERROR:\s*)+", "", raw)
    for rx, text in _COMPILED:
        if rx.search(raw):
            tail = re.sub(r"\s+", " ", raw)
            if len(tail) > limit:
                tail = tail[: limit - 1] + "…"
            return f"{text} (техн.: {tail})"
    return raw
