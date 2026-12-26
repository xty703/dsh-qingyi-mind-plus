"""Shared lexical features and hybrid score for write alerts and read-only review."""
import math
import re

import text_tokens as tt


_BELIEF_FILLERS = re.compile(r"用户|老公|老婆|宝宝|每天|早上|晚上|今天|现在|目前|喜欢|爱喝|爱吃")
_BELIEF_CODE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
_BELIEF_EN_STOP = frozenset("the and for from with was are has have this that now new old uses likes".split())
_BELIEF_ALERT_THRESHOLD = 0.25


def _belief_terms(text: str) -> dict[str, int]:
    # 先切掉称呼和常见时间词，避免“公早”等跨词二元组。日期、IP 碎片不作主题词。
    # 所需的中文双字词可直接枚举，面板不加载分词模型或写入分词缓存。
    blocked = tt.stopwords() | tt.QUERY_FRAME_STOP_TERMS | tt.QUERY_SOFT_INTENT_TERMS
    terms = {t: 1 for t in re.findall(r"(?=([一-龥]{2}))", _BELIEF_FILLERS.sub(" ", text))
             if t not in blocked}
    for token in _BELIEF_CODE.findall(text.casefold()):
        if len(token) < 3 or not re.search("[a-z]", token) or token in _BELIEF_EN_STOP:
            continue
        terms[token] = 6 if "_" in token or "-" in token else 3
    return terms


def _belief_similarity(query: dict[str, int], old: dict[str, int], cosine: float) -> float:
    # Weighted overlap normalized by both lengths. Keep exact compound IDs intact
    # even when a long narrative surrounds the identifier.
    common = query.keys() & old.keys()
    lexical = 0.0
    if common:
        lexical = sum(query[t] for t in common) / math.sqrt(sum(query.values()) * sum(old.values()))
        if any("_" in t or "-" in t for t in common):
            lexical = max(lexical, 0.5)
    # BGE has a high baseline. A vector alone needs cosine >= 0.8125 to alert.
    semantic = max(0.0, min(1.0, (cosine - 0.75) / 0.25))
    return lexical + (1.0 - lexical) * semantic
