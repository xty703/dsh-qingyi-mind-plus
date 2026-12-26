"""Shared length limits for dialogue windows and prompt clues."""
import re

TRUNCATED = "（后文未载）"
# Ignore the window timestamp, speaker separators, and dots within IPs or versions.
_TIMESTAMP = re.compile(r"^\[\d\d-\d\d \d\d:\d\d\] ")
_BREAK = re.compile(r"[。！？；，!?;,]|(?<!/)\s(?!/)|\.(?=\s)")


def excerpt(text: str, limit: int, terms=()) -> str:
    """Use the normal sentence cut unless it would lose the best hit."""
    short = truncate_clue(text, limit)
    if len(text) <= limit:
        return short
    for term in terms:
        match = re.search(re.escape(term), text, re.I)
        if not match:
            continue
        if term.lower() in short.lower():
            return short
        room = limit - len(TRUNCATED) - 1
        if room < len(term):
            return short
        start = min(len(text) - room, max(0, match.start() - (room - len(term)) // 2))
        end = start + room
        return ('…' if start else '') + text[start:end] + (TRUNCATED if end < len(text) else '')
    return short


def truncate_clue(text: str, limit: int) -> str:
    """Close a shortened excerpt within its budget, leaving intact quotes alone."""
    if len(text) <= limit:
        return text
    room = limit - len(TRUNCATED)
    if room <= 0:
        return ""
    stamp = _TIMESTAMP.match(text)
    start = stamp.end() if stamp else 0
    if room <= start:
        return ""
    cut = 0
    for match in _BREAK.finditer(text, start, room + 1):
        end = match.start() if match.group().isspace() else match.end()
        if end <= room:
            cut = end
    kept = text[:cut or room].rstrip("，,；; …").removesuffix(" /")
    if kept.endswith(TRUNCATED):
        return kept
    return kept + TRUNCATED if kept else ""
