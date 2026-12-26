# -*- coding: utf-8 -*-
"""可选的每日实况（天气打卡防重 / 首聊时间）与跨日作息提示模块。

开源版默认关闭，通过环境变量或构造参数显式开启：
- QINGYI_ENABLE_DAILY_STATUS=1：开启今日实况（首聊时间 / 可选天气防重）
- QINGYI_ENABLE_SLEEP_STATUS=1：开启跨日近期作息提示
- QINGYI_PRIVATE_CHAT_DIR=/path/to/logs：可选外部只读聊天日志目录
"""
from __future__ import annotations

import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import self_model as sm
from service_helpers import (
    _TZ_CN,
    _fmt_date,
    _fmt_ts,
    _handoff_gap,
    is_internal_assistant_noise,
    is_synthetic_user_shell,
    strip_machine_shell,
)

# 只取开头的自述短句，避免从转述、问句或睡眠计划中推断状态。
_SLEEP_REPORT = re.compile(
    r"^(?:(?P<salutation>[\u4e00-\u9fff]{1,4})[，,！! ]+)?(?P<quote>我?(?:"
    r"(?P<just_woke>刚刚?(?:睡)?醒(?:来)?了?)|(?:睡)?醒(?:来)?[了啦]|"
    r"(?:刚才|刚刚|刚)?又?睡着了|睡了一觉"
    r")[啊啦呀]?)(?=$|[。！!，,~～])"
)

_WEATHER_LINE_RE = re.compile(r"^\[(\d{2}:\d{2}):\d{2}\]\s*([^:(]+)(?:\((p\d+)\))?:\s*(.*)$")
_WEATHER_CTX_RE = re.compile(r"天气|气温|天气预报")
_WEATHER_FACT_RE = re.compile(
    r"(?:(?:零下\s*)?\d+\s*(?:度|℃|°)|晴天|晴转|多云|转阴|雨夹雪|小雨|大雨|小雪|大雪|阴天)"
)
_WEATHER_EXCLUDE_RE = re.compile(
    r"(?:还没|未报|没报|没有报|不报|明天|昨天|引用|你说|[?？]|天亮.{0,6}(?:看|查)|明早.{0,6}(?:看|查)|等会儿.{0,6}(?:看|查)|报没报过|每日打卡防重|记在目标里|每天早上替)"
)
_WEATHER_CACHE: dict[str, Any] = {"key": None, "result": None}


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _weather_report(text: str) -> bool:
    return any(
        _WEATHER_CTX_RE.search(line)
        and _WEATHER_FACT_RE.search(line)
        and not _WEATHER_EXCLUDE_RE.search(line)
        for line in re.split(r"(?<=[。！？!?])", text)
    )


def detect_today_weather_report(
    private_chat_dir: str | None = None,
    now_ts: float | None = None,
    assistant_name: str | None = None,
) -> dict[str, Any]:
    """纯只读扫描当日 YYYY-MM-DD.txt 判断今日是否已播报天气（带轻量内存缓存，零点自动失效）。"""
    at = time.time() if now_ts is None else float(now_ts)
    today = _fmt_date(at)
    base_dir = (
        private_chat_dir
        or os.environ.get("QINGYI_PRIVATE_CHAT_DIR", "").strip()
    )
    if not base_dir:
        return {"day": today, "reported": False, "reported_at": ""}
    fpath = Path(base_dir) / f"{today}.txt"
    try:
        st = fpath.stat()
    except OSError:
        return {"day": today, "reported": False, "reported_at": ""}

    asst_name = (assistant_name or os.environ.get("QINGYI_ASSISTANT_NAME", "助手")).strip() or "助手"
    hhmm_now = _fmt_ts(at)[-5:]
    cache_key = (str(fpath), today, st.st_mtime_ns, st.st_size, hhmm_now, asst_name)
    if _WEATHER_CACHE["key"] == cache_key and _WEATHER_CACHE["result"] is not None:
        return dict(_WEATHER_CACHE["result"])

    res: dict[str, Any] = {"day": today, "reported": False, "reported_at": ""}
    try:
        with fpath.open("r", encoding="utf-8", errors="ignore") as f:
            for raw_line in f:
                m = _WEATHER_LINE_RE.match(raw_line.strip())
                if not m:
                    continue
                hhmm, speaker, role_tag, body = m.groups()
                role = role_tag or ("p2" if (asst_name in speaker or "助手" in speaker) else "p1")
                if hhmm > hhmm_now:
                    continue
                if role == "p1" and body and not is_synthetic_user_shell(body):
                    res.setdefault("first_chat", hhmm)
                if role == "p2" and not res["reported"] and _weather_report(body):
                    res.update(reported=True, reported_at=hhmm)
    except OSError:
        return {"day": today, "reported": False, "reported_at": ""}

    _WEATHER_CACHE["key"] = cache_key
    _WEATHER_CACHE["result"] = dict(res)
    return res


def build_today_line(
    service: Any,
    scope: str,
    at: float,
    received_at: float | None,
) -> str:
    """只读当天私聊，生成可选的今日实况提示行。"""
    if not getattr(service, "enable_daily_status", False):
        return ""
    if not scope.startswith("private:"):
        return ""
    start = datetime.fromtimestamp(at, _TZ_CN).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    first = _fmt_ts(min(at, received_at))[-5:] if received_at and start <= received_at <= at + 1 else ""
    reported = ""
    conn = sm._ro_db()
    if conn is None:
        return ""
    try:
        rows = conn.execute(
            """
            SELECT ts, payload FROM event e WHERE session=? AND ts BETWEEN ? AND ?
              AND kind='private_message' AND visibility='private'
              AND (source IN ('dsh_chat','history_chat_backfill') OR dedupe LIKE 'turn:%')
              AND NOT EXISTS (SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id)
            ORDER BY ts ASC""",
            (scope, start, at),
        )
        for row in rows:
            payload = sm._uj(row["payload"], {})
            if payload.get("synthetic") or payload.get("evidence_origin") == "verification":
                continue
            text = str(payload.get("text") or "").strip()
            who = payload.get("speaker")
            if not text or is_synthetic_user_shell(text):
                continue
            if who == service.owner_id:
                stamp = _fmt_ts(row["ts"])[-5:]
                first = min(first or stamp, stamp)
            elif who == service.self_id and not is_internal_assistant_noise(text) and _weather_report(text):
                reported = reported or _fmt_ts(row["ts"])[-5:]
                if first and first <= reported:
                    break
    finally:
        conn.close()

    chat_dir = os.environ.get("QINGYI_PRIVATE_CHAT_DIR", "").strip()
    if scope == service.session_scope and chat_dir and (not reported or not first):
        log = detect_today_weather_report(chat_dir, at, assistant_name=getattr(service, "assistant_name", "助手"))
        reported = reported or log["reported_at"]
        if log.get("first_chat"):
            first = min(first or log["first_chat"], log["first_chat"])

    if not first and not reported:
        return ""
    weather = reported + "已报（勿重报）" if reported else "未检出"
    return f"【今日实况 {_fmt_date(at)[5:]}】天气：{weather}" + (f"｜今日首聊：{first}" if first else "")


def build_recent_sleep_line(service: Any, scope: str, at: float) -> str:
    """跨窗口查最近一次作息自述（可选功能，默认关闭）。"""
    if not getattr(service, "enable_sleep_status", False):
        return ""
    if not scope.startswith("private:"):
        return ""
    conn = sm._ro_db()
    if conn is None:
        return ""
    try:
        rows = conn.execute(
            """
            SELECT ts, payload FROM event e WHERE session=? AND ts BETWEEN ? AND ?
              AND kind='private_message' AND visibility='private'
              AND source IN ('dsh_chat','history_chat_backfill')
              AND NOT EXISTS (SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id)
            ORDER BY ts DESC, e.rowid DESC""",
            (scope, at - 12 * 3600, at),
        )
        latest = None
        for row in rows:
            payload = sm._uj(row["payload"], {})
            if (
                not isinstance(payload, dict)
                or payload.get("speaker") != service.owner_id
                or payload.get("synthetic")
                or not isinstance(payload.get("text"), str)
                or payload.get("evidence_origin") not in (None, "live")
            ):
                continue
            raw = payload["text"].strip()
            text = strip_machine_shell(raw)
            if (
                is_synthetic_user_shell(raw)
                or is_synthetic_user_shell(text)
                or is_internal_assistant_noise(text)
            ):
                continue
            match = _SLEEP_REPORT.match(text)
            ts = row["ts"]
            if not match:
                latest = latest or ts
                continue
            stamp = datetime.fromtimestamp(ts, _TZ_CN)
            day = "今天"
            if stamp.date() != datetime.fromtimestamp(at, _TZ_CN).date():
                day = "昨晚" if stamp.hour >= 18 else "昨天"
            line = f"【近期作息】{day}{stamp:%H:%M}提到「{match['quote']}」"
            if match["just_woke"]:
                line += f"，距今约{_handoff_gap(at - ts)}" if at - ts >= 60 else "，距今不到1分钟"
            elif latest is not None and latest > ts and "睡着" in match["quote"]:
                line += "，随后恢复聊天"
            return line + "。"
        return ""
    finally:
        conn.close()
