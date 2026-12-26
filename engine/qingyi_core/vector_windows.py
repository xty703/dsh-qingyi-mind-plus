# -*- coding: utf-8 -*-
"""聊天事件清洗与时间滑窗拼装模块（仅内存用于向量编码与展示，不落盘原文）。"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import text_tokens as _tt
from clue_text import excerpt

_TZ_CN = timezone(timedelta(hours=8))

_DISPLAY_SHELL_PATTERNS = (
    re.compile(r"（\s*这台机器[^）]*）?"),
    re.compile(r"\(\s*这台机器[^)]*\)?"),
    re.compile(r"（\s*原文里的【】已换成[^）]*）?"),
    re.compile(r"【\s*/?QQ[^】]*】"),
    re.compile(r"\[/?QQ\]", re.IGNORECASE),
    re.compile(r"^(?:[一二两三四五六七八九十\d]+条已发出（[^）]*）[。.\s]*)+"),
)

_SESSION_GAP_SECONDS = 1800.0  # 相邻 30 分钟内视作同一场对话

# 无意义超短水词（仅在清洗后整句命中时过滤，避免噪音句窗占向量库）
_TRIVIAL_FILLERS = frozenset(
    {
        "嗯",
        "嗯嗯",
        "嗯哼",
        "哦",
        "哦哦",
        "噢",
        "啊",
        "好",
        "好的",
        "好呀",
        "好哒",
        "好嘞",
        "行",
        "行吧",
        "行呀",
        "对",
        "对呀",
        "对的",
        "是的",
        "是呀",
        "哈哈",
        "哈哈哈",
        "哈哈哈哈",
        "哈哈哈哈哈",
        "嘿嘿",
        "呵呵",
        "收到",
        "明白",
        "ok",
        "okay",
        "yes",
        "no",
        "1",
        "在吗",
        "在不在",
        "晚安",
        "早安",
        "拜拜",
        "再见",
        "谢谢",
        "谢啦",
        "没了",
        "没有",
        "没事",
        "没事儿",
    }
)

_PUNCT_WS_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def _parse_payload(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def _strip_display_shells(text: str) -> str:
    s = str(text or "").strip()
    if not s:
        return ""
    for pat in _DISPLAY_SHELL_PATTERNS:
        s = pat.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def _is_noise_chat_text(text: str, speaker: str = "") -> bool:
    s = str(text or "").strip()
    if not s:
        return True
    if _tt.is_synthetic_noise_text(s):
        return True
    if "上下文已压缩" in s and ("✂" in s or len(s) < 120):
        return True
    if s.startswith("【事实表静默收尾】"):
        return True
    if re.match(r"^\[agy\]", s, re.IGNORECASE):
        return True
    if speaker in ("ali", "assistant", "self", "agent") or not speaker:
        if _tt.is_en_bridge_noise_text(s):
            return True
    return False


def _is_trivial_filler(text: str) -> bool:
    s = str(text or "").strip()
    if not s:
        return True
    core = _PUNCT_WS_RE.sub("", s).lower()
    if len(core) <= 1:
        return True
    if core in _TRIVIAL_FILLERS:
        return True
    return False


def _content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:16]


def _assemble_window_text_for_embedding(events: list[dict[str, Any]]) -> str:
    """临时在内存中拼装句窗文本用于算向量（不落盘）。"""
    parts: list[str] = []
    per_msg_cap = 340 if len(events) >= 2 else 480
    total = 0
    for ev in events:
        t = re.sub(r"\s+", " ", str(ev.get("text") or "")).strip()
        if not t:
            continue
        if len(t) > per_msg_cap:
            t = t[:per_msg_cap]
        parts.append(t)
        total += len(t)
        if total >= 540:
            break
    return "\n".join(parts)


def _format_window_for_recall(events: list[dict[str, Any]], max_len: int = 220, query: str = "") -> str:
    """召回时从 mind.sqlite 原话动态拼装干净可读片段。"""
    if not events:
        return ""
    ts = events[0].get("ts")
    ts_tag = ""
    if ts:
        try:
            ts_tag = f"[{datetime.fromtimestamp(float(ts), _TZ_CN).strftime('%m-%d %H:%M')}] "
        except Exception:
            ts_tag = ""

    terms = _tt.display_terms(query) if query else ()
    n = len(events)
    per_cap = max(1, (max_len - len(ts_tag) - 6 * n) // max(1, n))
    pieces: list[str] = []
    for ev in events:
        raw = _strip_display_shells(str(ev.get("text") or ""))
        if not raw:
            continue
        sp = str(ev.get("speaker") or "")
        user_lbl = os.environ.get("QINGYI_USER_LABEL", "用户").strip() or "用户"
        asst_lbl = os.environ.get("QINGYI_ASSISTANT_NAME", "助手").strip() or "助手"
        prefix = f"{user_lbl}：" if sp == "owner" else (f"{asst_lbl}：" if sp in ("assistant", "ali", "self", "agent") else "")
        avail = max(40, per_cap - len(prefix))
        pieces.append(f"{prefix}{excerpt(raw, avail, terms)}")
    joined = " / ".join(pieces)
    full = f"{ts_tag}{joined}" if joined else ""
    return excerpt(full, max_len, terms)


def _build_windows_for_segment(segment: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """在同一场对话（相邻 ≤30 分钟）内构建 2~3 条、约 300~500 字、带 1 条重叠的滑窗。"""
    n = len(segment)
    if n == 0:
        return []
    if n == 1:
        ev = segment[0]
        if len(str(ev.get("text") or "")) < 6:
            return []
        txt = _assemble_window_text_for_embedding([ev])
        return [
            {
                "doc_key": f"cw:{ev['id']}:{ev['id']}",
                "item_type": "chat_window",
                "ref_ids": [ev["id"]],
                "ts": float(ev["ts"]),
                "content_hash": _content_hash(txt),
                "text": txt,
            }
        ]

    windows: list[dict[str, Any]] = []
    i = 0
    while i < n:
        win: list[dict[str, Any]] = [segment[i]]
        char_len = min(len(segment[i]["text"]), 340)
        j = i + 1
        while j < n and len(win) < 3:
            next_len = min(len(segment[j]["text"]), 340)
            # 至少尽量凑满 2 条；第 3 条若合并后在 520 字内则纳入
            if len(win) == 1 or (char_len + next_len <= 520):
                win.append(segment[j])
                char_len += next_len
                j += 1
            else:
                break

        txt = _assemble_window_text_for_embedding(win)
        if txt:
            windows.append(
                {
                    "doc_key": f"cw:{win[0]['id']}:{win[-1]['id']}",
                    "item_type": "chat_window",
                    "ref_ids": [e["id"] for e in win],
                    "ts": float(win[-1]["ts"]),
                    "content_hash": _content_hash(txt),
                    "text": txt,
                }
            )
        if j >= n:
            break
        # 带 1 条重叠滑窗：如果本窗 3 条则步进 2，如果 2 条则步进 1
        step = max(1, len(win) - 1)
        i += step
    return windows


def _window_key(ev):
    payload = _parse_payload(ev.get("payload"))
    sid = str(payload.get("session_id") or ev.get("session_id") or "").strip()
    return (ev.get("session"), sid, ev.get("kind"), ev.get("visibility"),
            ev.get("source") if not sid else None)


def build_chat_windows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把按时间排好序的干净聊天事件切成句窗列表。"""
    if not events:
        return []
    windows: list[dict[str, Any]] = []
    seg: list[dict[str, Any]] = []
    prev_ts: float | None = None
    prev_session = None
    for ev in events:
        ts = float(ev["ts"])
        sess = _window_key(ev)
        if seg and (sess != prev_session or (prev_ts is not None and ts - prev_ts > _SESSION_GAP_SECONDS)):
            windows.extend(_build_windows_for_segment(seg))
            seg = []
        seg.append(ev)
        prev_ts = ts
        prev_session = sess
    if seg:
        windows.extend(_build_windows_for_segment(seg))
    return windows


