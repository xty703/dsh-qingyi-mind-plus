# -*- coding: utf-8 -*-
"""MindService 文本清洗、线索格式化、时间工具与常量辅助模块。"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, NamedTuple

import text_tokens as tt
from clue_text import excerpt, truncate_clue

_TZ_CN = timezone(timedelta(hours=8))

# 只取开头的自述短句，避免从转述、问句或睡眠计划中推断状态。
_SLEEP_REPORT = re.compile(
    r"^(?:宝宝[，,！! ]+)?(?P<quote>我?(?:"
    r"(?P<just_woke>刚刚?(?:睡)?醒(?:来)?了?)|(?:睡)?醒(?:来)?[了啦]|"
    r"(?:刚才|刚刚|刚)?又?睡着了|睡了一觉"
    r")[啊啦呀]?)(?=$|[。！!，,~～])"
)

# 剥离 DSH / QQ 桥贴在真人原话外层的机器壳，防止干扰检索与情绪评估
_SHELL_PATTERNS = (
    re.compile(r"<tail-note>[\s\S]*?</tail-note>", re.IGNORECASE),
    re.compile(r"<心智>[\s\S]*?</心智>"),
    re.compile(r"【\s*/?QQ[^】]*】"),
    re.compile(r"（\s*这台机器[^）]*）?"),
    re.compile(r"\(\s*这台机器[^)]*\)?"),
    re.compile(r"（\s*原文里的【】已换成[^）]*）?"),
    re.compile(r"</?QQ>", re.IGNORECASE),
    re.compile(r"\[/?QQ\]", re.IGNORECASE),
)

# 兼容引用：系统遥测/提醒/子代理回报噪音前缀统一由 text_tokens 维护单一事实源
_SYNTHETIC_USER_PREFIXES = tt.SYNTHETIC_NOISE_PREFIXES
_NOISE_RECEIPT_ONLY_RE = tt.NOISE_RECEIPT_ONLY_RE
_NOISE_CONTAINS_MARKERS = tt.NOISE_CONTAINS_MARKERS
_LEADING_RECEIPT_RE = re.compile(
    r"^(?:[一二两三四五六七八九十\d]+条已发出（[^）]*）[。.\s]*)+"
)

# 同会话防刷屏冷却参数（灵枢式 Anti-Repeat）
SESSION_MAX_INJECT_COUNT = 2     # 同一条老记忆在同一 session 内最多自动完整注入 2 次
SESSION_COOLDOWN_TURNS = 2       # 刚注入后连续 2 轮进入短冷却，把坑位让给新线索
SESSION_STATE_MAX_SESSIONS = 64
SESSION_STATE_MAX_ITEMS = 256
HANDOFF_MAX_TURNS = 10
HANDOFF_MAX_CHARS = 1400

# 外部桥内部英文状态/推理摘要关键词（仅在显式开启 QINGYI_FILTER_EN_BRIDGE_NOISE=1 时生效）
_INTERNAL_EN_STATUS_RE = tt.INTERNAL_EN_STATUS_RE
# 仅剥离给主模型看时属于噪音的记忆线索内部 ID（保留承诺 cmt_ 与目标 gol_/g_ ID 供销账）
_INTERNAL_CLUE_ID_RE = re.compile(r"\[(?:event:)?(?:evt|bel)_[0-9A-Za-z_-]+\]\s*")
_TECHNICAL_BELIEF = re.compile(
    r"插件|代码|源码|端口|策略|版本|配置|脚本|工具|补丁|服务器"
    r"|(?<![a-z0-9])(?:plugins?|vps|ip(?:v[46])?|ports?|config(?:uration)?|code|"
    r"strateg(?:y|ies)|versions?|scripts?|tools?|patch(?:es)?)(?![a-z0-9])"
    r"|(?:\d{1,3}\.){3}\d{1,3}", re.IGNORECASE,
)


def _belief_boundary(has_source: bool, missing_reason: bool) -> str:
    if missing_reason:
        return "（仅记结论，前因未载）" if has_source else "（仅记结论，来源与前因未载）"
    return "" if has_source else "（来源未记录）"


_TOOL_ERROR = re.compile(
    r'(?i)^\s*(?:error\b|exception\b|traceback|failed\b|timeout\b|请求失败|获取失败|错误|异常|超时)'
    r'|(?:^|\bHTTP(?:/\d\.\d)?\s+|"(?:status|code)"\s*:\s*)"?[45]\d\d\b'
    r'|"(?:ok|success)"\s*:\s*false|"isError"\s*:\s*true|"status"\s*:\s*"error"'
    r'|"error"\s*:(?!\s*(?:""|null\b|false\b))|<心智')


def _tool_query(body: str) -> str:
    def clean(value):
        sample = re.sub(r"https?://\S+|<[^>]{1,300}>", " ", value[:3000])
        return re.sub(r"\s+", " ", sample).strip()

    title = ""
    sample = body[:3000].strip()
    if not sample or _TOOL_ERROR.search(sample):
        return ""
    if sample.startswith("{"):
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            return ""
        if not isinstance(data, dict) or _TOOL_ERROR.search(body):
            return ""
        if isinstance(data.get("title"), str):
            title = clean(data["title"])[:76]
        sample = next((data[k] for k in ("text", "content", "description", "summary")
                       if isinstance(data.get(k), str) and data[k].strip()), "")
    sample = clean(sample)
    if any(_TOOL_ERROR.search(s) or is_synthetic_user_shell(s) for s in (title, sample) if s):
        return ""
    if len(sample) <= 120:
        return " ".join(filter(None, (title, sample)))[:196]
    counts = tt.token_counts(sample)
    topics = sorted(tt.query_terms_weighted(sample),
                    key=lambda t: (-min(counts.get(t, 0), 5), -len(t), t))
    # 给后文专名和高频主题留空间，标题始终在最前。
    words = []
    names = tt.query_names(sample)
    for term in names + topics:
        if term.isdigit() or not 2 <= len(term) <= 40 or term in words:
            continue
        if len(" ".join([*words, term])) > 72:
            break
        if term not in sample[:110].lower() and (term in names or counts.get(term, 0) >= 2 or len(term) >= 3):
            words.append(term)
    return " ".join(filter(None, [title, *words, sample[:120]]))[:196].strip()


def _clean_clue_text(text: str, max_len: int | None = 160) -> str:
    """无 LLM 清洗单条记忆线索：去内部 ID 与残留机器壳噪音、规范空白、尽量在自然断句处截断。"""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if not s:
        return ""
    s = _INTERNAL_CLUE_ID_RE.sub("", s).strip()
    for pat in _SHELL_PATTERNS:
        s = pat.sub(" ", s)
    s = _LEADING_RECEIPT_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s if max_len is None else truncate_clue(s, max_len)


# 没有 scope 列的投影须以原始事件确定归属。历史证据也不能跨范围。
_COMMIT_SCOPE = """json_array_length(event_ids)>0 AND NOT EXISTS (
    SELECT 1 FROM json_each(event_ids) j LEFT JOIN event e ON e.id=j.value
    WHERE e.session IS NOT ? OR e.visibility!='private')"""
_GOAL_SCOPE = "EXISTS (SELECT 1 FROM event e WHERE e.id=parent_event AND e.session=? AND e.visibility='private')"
_BELIEF_SCOPE = """EXISTS (SELECT 1 FROM belief_evidence WHERE belief_id=b.id)
    AND NOT EXISTS (SELECT 1 FROM belief_evidence be LEFT JOIN event e ON e.id=be.event_id
                    WHERE be.belief_id=b.id AND e.session IS NOT :sc)
    AND NOT EXISTS (SELECT 1 FROM claim_span cs LEFT JOIN event e ON e.id=cs.event_id
                    WHERE cs.belief_id=b.id AND e.session IS NOT :sc)
    AND NOT EXISTS (SELECT 1 FROM belief_revision br JOIN json_each(br.event_ids) j
                    LEFT JOIN event e ON e.id=j.value WHERE br.belief_id=b.id AND e.session IS NOT :sc)"""


class _ClueFragment(NamedTuple):
    text: str
    kind: str
    suffix: str = ""
    cap: int = 160
    belief_id: str = ""
    terms: tuple = ()
    oid: str = ""
    roots: frozenset[str] = frozenset()

    @property
    def label(self) -> str:
        identifier = f"[{self.belief_id}]" if self.belief_id else ""
        return f"{identifier}[{self.kind}] "


def _join_clue_fragments(fragments: list[str | _ClueFragment], max_len: int = 220,
                         *, emitted: list[_ClueFragment] | None = None) -> str:
    """同根的事实和现场各留一份空间，短片段用不完的归另一边。"""
    parts = [f if isinstance(f, _ClueFragment) else
             _ClueFragment(_clean_clue_text(f, max_len=None), "", cap=max_len) for f in fragments]
    if len(parts) > 1:
        first = parts[0]
        other = ("vwin:", "event:") if first.oid.startswith("bel_") else ("bel_",)
        partner = next((i for i, f in enumerate(parts[1:], 1) if f.oid.startswith(other)), None)
        if partner is not None:
            second = parts.pop(partner)
            parts.insert(1, second)
            label = second.label if second.belief_id or first.kind != second.kind else ""
            available = max_len - len(label) - 1 - len(first.suffix) - len(second.suffix)
            if available >= 48:
                reserve = min(available // 2, len(second.text), second.cap - len(second.suffix))
                parts[0] = first._replace(cap=min(first.cap, available - reserve + len(first.suffix)))
    merged = ""
    previous_kind = ""
    for frag in parts:
        if not frag.text:
            continue
        base = merged.rstrip("。；，;,. ")
        if merged.endswith(("！", "？", "!", "?")):
            sep = " " if merged[-1] in ("!", "?") else ""
        else:
            sep = "；" if base else ""
        label = frag.label if merged and (frag.belief_id or frag.kind != previous_kind) else ""
        room = min(frag.cap, max_len - len(base + sep + label)) - len(frag.suffix)
        if merged and room < 16 and len(frag.text) > room:
            break
        snippet = excerpt(frag.text, room, frag.terms)
        if not snippet:
            break
        merged = base + sep + label + snippet + frag.suffix
        if emitted is not None:
            emitted.append(frag)
        previous_kind = frag.kind
    return merged

_EMOTION_SCHEMA = """
CREATE TABLE IF NOT EXISTS mind_emotion_state (
    id             INTEGER PRIMARY KEY CHECK (id = 1),
    version        TEXT NOT NULL,
    param_hash     TEXT NOT NULL,
    at             REAL NOT NULL,
    valence        REAL NOT NULL,
    arousal        REAL NOT NULL,
    control        REAL NOT NULL,
    attention      REAL NOT NULL,
    processed      INTEGER NOT NULL DEFAULT 0,
    updated_at     REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS mind_emotion_log (
    event_id       TEXT PRIMARY KEY,
    ts             REAL NOT NULL,
    rule           TEXT NOT NULL,
    confidence     REAL NOT NULL,
    ignored        INTEGER NOT NULL DEFAULT 0,
    delta_json     TEXT NOT NULL,
    state_json     TEXT NOT NULL,
    created_at     REAL NOT NULL
);
"""

# 表达门克制阈值：仅在偏离基线足够明显时输出简短 tone 标签，平时保持静默
_GATE_SILENCE_EPS = {
    "valence": 0.03,
    "arousal": 0.08,
    "control": 0.04,
}


def strip_machine_shell(text: str) -> str:
    s = str(text or "")
    for pat in _SHELL_PATTERNS:
        s = pat.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def is_synthetic_user_shell(text: str) -> bool:
    """判断剥壳后的 user 文本是否为 DSH 注入的系统遥测/提醒/屏幕/闹钟壳。"""
    return tt.is_synthetic_noise_text(text)


def is_internal_assistant_noise(text: str) -> bool:
    """判断剥壳后的 assistant 文本是否为外部桥 [agy] 内部状态、静默收尾或（可选开启的）纯英文状态摘要。"""
    s = str(text or "").lstrip()
    if not s:
        return True
    if s.startswith("【事实表静默收尾】"):
        return True
    if re.match(r"^\[agy\]", s, re.IGNORECASE):
        return True
    if tt.is_en_bridge_noise_text(s):
        return True
    return False



def _fmt_ts(ts: float | None) -> str:
    if not ts:
        return ""
    try:
        return datetime.fromtimestamp(float(ts), _TZ_CN).strftime("%m-%d %H:%M")
    except Exception:
        return ""


def _handoff_gap(seconds: float) -> str:
    minutes = int(seconds // 60)
    if minutes < 1:
        return "不到1分钟"
    if minutes < 60:
        return f"{minutes}分钟"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}小时{minutes}分钟"
    days, hours = divmod(hours, 24)
    return f"{days}天{hours}小时"


def _fmt_date(ts: float | None) -> str:
    if not ts:
        return ""
    try:
        return datetime.fromtimestamp(float(ts), _TZ_CN).strftime("%Y-%m-%d")
    except Exception:
        return ""


def _stable_id(prefix: str, *parts: Any) -> str:
    raw = "|".join(str(p or "") for p in parts)
    return f"{prefix}_{hashlib.sha1(raw.encode('utf-8', 'ignore')).hexdigest()[:14]}"


_EMOTION_SCHEMA_READY: set[tuple[str, int, int]] = set()


def _db_file_sig(path: str) -> tuple[str, int, int] | None:
    try:
        st = os.stat(path)
        return (os.path.abspath(path), int(st.st_ino), int(st.st_ctime_ns))
    except OSError:
        return None

