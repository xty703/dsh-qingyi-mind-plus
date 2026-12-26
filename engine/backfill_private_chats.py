# -*- coding: utf-8 -*-
"""补齐 2026-10-31 ~ 2026-11-23 私聊逐句原话进 mind.sqlite 的 event 表（只增不改、严格幂等）。

用法：
  python backfill_private_chats.py --dry-run
  python backfill_private_chats.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

_ENGINE_DIR = str(Path(__file__).resolve().parent)
_CORE_DIR = str(Path(__file__).resolve().parent / "qingyi_core")
for _p in (_ENGINE_DIR, _CORE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mind_service import is_internal_assistant_noise, is_synthetic_user_shell, strip_machine_shell  # noqa: E402

_TZ_CN = timezone(timedelta(hours=8))
_HEADER_RE = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\]\s+([^:]+):\s*(.*)$")

# 某些早期日志文件把系统遥测/运行时上下文拼在了消息尾部，截掉尾巴保留前面的真对话
_TAIL_CUT_MARKERS = (
    "\nCurrent runtime context.",
    "\nTime sampled while preparing",
    "\n<system-reminder>",
    "\n【自己醒的】",
    "\n[SCHEDULE REMINDER BATCH]",
    "\nuser\n【QQ私聊】",
)

# 整条过滤的系统/噪音前缀或特征
_EXTRA_DROP_PREFIXES = (
    "以下是共享人格与兴趣参考资料",
    "✂️",
    "上下文已压缩",
    "[tool]",
    "【定时",
    "【闹钟",
)


def _sha(*parts: object) -> str:
    raw = "|".join(str(p or "") for p in parts)
    return hashlib.sha1(raw.encode("utf-8", "ignore")).hexdigest()[:14]


def _clean_message(raw_body: str, speaker: str) -> tuple[str, str]:
    """返回 (cleaned_text, drop_reason)。drop_reason 为空表示保留。"""
    body = str(raw_body or "").strip()
    if not body:
        return "", "empty"

    # 若整条就是压缩卡片或定时提醒
    if "上下文已压缩" in body and ("✂" in body or len(body) < 120):
        return "", "compaction_card"

    # 截掉拼在尾部的系统遥测块
    for marker in _TAIL_CUT_MARKERS:
        pos = body.find(marker)
        if pos != -1:
            body = body[:pos].strip()

    cleaned = strip_machine_shell(body)
    if not cleaned:
        return "", "empty_after_shell"

    if is_synthetic_user_shell(cleaned):
        return "", "synthetic_user_shell"

    for pref in _EXTRA_DROP_PREFIXES:
        if cleaned.startswith(pref):
            return "", f"drop_prefix:{pref[:12]}"

    if speaker == "ali" and is_internal_assistant_noise(cleaned):
        return "", "internal_assistant_noise"

    # 过滤超长纯日志/全文粘贴（如 5000+ 字的 AGENTS.md 全文或 JSONL 日志对比）
    if len(cleaned) > 3500 and (
        "```" in raw_body
        or '{"ts":' in raw_body
        or "# 这个工作区的约定" in raw_body
        or "以下是共享人格与兴趣参考资料" in raw_body
    ):
        return "", "long_dump"

    return cleaned, ""


def parse_chat_files(
    chat_dir: Path,
    *,
    start_date: str = "2026-10-31",
    end_date: str = "2026-11-23",
    cutoff_ts: float | None = None,
) -> tuple[list[dict], dict[str, int]]:
    rows: list[dict] = []
    stats: dict[str, int] = {
        "files": 0,
        "raw_messages": 0,
        "after_cutoff": 0,
        "kept": 0,
    }
    drop_counts: dict[str, int] = {}

    for path in sorted(chat_dir.glob("*.txt")):
        date_str = path.stem
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
            continue
        if not (start_date <= date_str <= end_date):
            continue
        stats["files"] += 1
        y, m, d = (int(x) for x in date_str.split("-"))

        raw_msgs: list[list[str]] = []
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                mt = _HEADER_RE.match(line)
                if mt:
                    raw_msgs.append([mt.group(1), mt.group(2).strip(), mt.group(3).rstrip("\r\n")])
                elif raw_msgs:
                    raw_msgs[-1][2] += "\n" + line.rstrip("\r\n")

        sec_counter: dict[str, int] = {}
        for seq, (hms, raw_speaker, raw_body) in enumerate(raw_msgs, start=1):
            stats["raw_messages"] += 1
            hh, mm, ss = (int(x) for x in hms.split(":"))
            dup_in_sec = sec_counter.get(hms, 0)
            sec_counter[hms] = dup_in_sec + 1
            dt = datetime(y, m, d, hh, mm, ss, tzinfo=_TZ_CN)
            ts = dt.timestamp() + dup_in_sec * 0.001

            if cutoff_ts is not None and ts >= cutoff_ts:
                stats["after_cutoff"] += 1
                continue

            if os.environ.get("QINGYI_USER_NAME", "用户") in raw_speaker:
                speaker = "owner"
            elif os.environ.get("QINGYI_ASSISTANT_NAME", "助手") in raw_speaker:
                speaker = "ali"
            else:
                drop_counts["unknown_speaker"] = drop_counts.get("unknown_speaker", 0) + 1
                continue

            cleaned, drop_reason = _clean_message(raw_body, speaker)
            if drop_reason:
                drop_counts[drop_reason] = drop_counts.get(drop_reason, 0) + 1
                continue

            text_hash = hashlib.sha1(cleaned.encode("utf-8", "ignore")).hexdigest()[:8]
            dedupe = f"hist_chat:{date_str}:{seq}:{speaker}:{text_hash}"
            eid = "evt_" + _sha("private_message", dedupe, "private:default", "", "")
            payload = {
                "text": cleaned,
                "speaker": speaker,
                "backfill_file": path.name,
                "backfill_seq": seq,
            }
            rows.append(
                {
                    "id": eid,
                    "kind": "private_message",
                    "ts": ts,
                    "session": "private:default",
                    "actor_qq": "",
                    "topic_qq": "",
                    "source": "history_chat_backfill",
                    "visibility": "private",
                    "payload": json.dumps(payload, ensure_ascii=False),
                    "dedupe": dedupe,
                }
            )
            stats["kept"] += 1

    for k, v in sorted(drop_counts.items()):
        stats[f"drop:{k}"] = v
    return rows, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill 2026-10-31~2026-11-23 private chats into mind.sqlite")
    parser.add_argument("--db", default=os.environ.get("MIND_DB_PATH", "./mind.sqlite"))
    parser.add_argument("--chat-dir", default=os.environ.get("QINGYI_PRIVATE_CHAT_DIR", ""))
    parser.add_argument("--start-date", default="2026-10-31")
    parser.add_argument("--end-date", default="2026-11-23")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    conn = sqlite3.connect(args.db, timeout=15)
    try:
        conn.execute("PRAGMA busy_timeout=15000")
        row = conn.execute("SELECT MIN(ts) FROM event WHERE source='dsh_chat'").fetchone()
        cutoff_ts = float(row[0]) if row and row[0] is not None else None
        before_total = conn.execute("SELECT COUNT(*) FROM event").fetchone()[0]
        before_backfill = conn.execute(
            "SELECT COUNT(*) FROM event WHERE source='history_chat_backfill'"
        ).fetchone()[0]

        records, stats = parse_chat_files(
            Path(args.chat_dir),
            start_date=args.start_date,
            end_date=args.end_date,
            cutoff_ts=cutoff_ts,
        )

        print(f"DB: {args.db}")
        print(f"First dsh_chat ts cutoff: {cutoff_ts} ({datetime.fromtimestamp(cutoff_ts, _TZ_CN).isoformat() if cutoff_ts else 'None'})")
        print(f"Existing event count: total={before_total}, history_chat_backfill={before_backfill}")
        print("Parse stats:", json.dumps(stats, ensure_ascii=False, indent=2))

        if args.dry_run:
            print("DRY RUN: no database writes performed.")
            return 0

        now = time.time()
        inserted = 0
        batch_size = 500
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            with conn:
                before_changes = conn.total_changes
                conn.executemany(
                    "INSERT OR IGNORE INTO event "
                    "(id, kind, ts, session, actor_qq, topic_qq, source, visibility, payload, dedupe, created) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            r["id"],
                            r["kind"],
                            r["ts"],
                            r["session"],
                            r["actor_qq"],
                            r["topic_qq"],
                            r["source"],
                            r["visibility"],
                            r["payload"],
                            r["dedupe"],
                            now,
                        )
                        for r in batch
                    ],
                )
                inserted += conn.total_changes - before_changes

        after_total = conn.execute("SELECT COUNT(*) FROM event").fetchone()[0]
        after_backfill = conn.execute(
            "SELECT COUNT(*) FROM event WHERE source='history_chat_backfill'"
        ).fetchone()[0]
        print(f"Inserted new rows: {inserted}")
        print(f"After event count: total={after_total} (delta={after_total - before_total}), history_chat_backfill={after_backfill}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
