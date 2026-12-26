# -*- coding: utf-8 -*-
"""Qingyi-Mind 常驻 stdio NDJSON worker（同时支持 --once 单次 CLI 调试）。

协议（每行一个 JSON 对象）：
  请求：{"id": "req_1", "op": "prepare_context", "params": {...}}
  响应：{"id": "req_1", "ok": true, "result": {...}}
  错误：{"id": "req_1", "ok": false, "error": "..."}

设计：
  - Node.js DSH 插件拉起一次后常驻复用，避免 Windows 上每次冷启动 Python 的 100ms 开销；
  - 每次热请求耗时 2~15ms，远低于 200ms 目标；
  - 所有异常在单条请求内捕获，不崩溃主循环。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

# 独占原 stdout 句柄写 NDJSON 协议；作为 CLI/常驻进程运行时将 sys.stdout 重定向到 stderr，
# 彻底隔离内部模块或第三方库（jieba / onnxruntime 等）的 print() 噪声。
_PROTO_OUT = sys.stdout
if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    _PROTO_OUT = sys.stdout
    sys.stdout = sys.stderr

_ENGINE_DIR = str(Path(__file__).resolve().parent)
if _ENGINE_DIR not in sys.path:
    sys.path.insert(0, _ENGINE_DIR)

from mind_service import HANDOFF_MAX_CHARS, HANDOFF_MAX_TURNS, MindService  # noqa: E402


def _dispatch(svc: MindService, op: str, params: dict[str, Any]) -> dict[str, Any]:
    p = params if isinstance(params, dict) else {}
    if op == "ping":
        return {"ok": True, "pong": True, "db_path": svc.db_path}
    if op == "stats":
        return svc.stats()
    if op == "recall_for_tool":
        return svc.recall_for_tool(
            str(p.get("body") or ""), session_scope=svc.session_scope,
            exclude_ids=p.get("exclude_ids") or (),
        )
    if op == "prepare_context":
        return svc.prepare_context(
            str(p.get("user_text") or ""),
            session_scope=p.get("session_scope"),
            session_id=p.get("session_id"),
            handoff_turns=int(p.get("handoff_turns", HANDOFF_MAX_TURNS)),
            same_session_exclude_recent_turns=p.get("same_session_exclude_recent_turns"),
            handoff_chars=int(p.get("handoff_chars", HANDOFF_MAX_CHARS)),
            user_received_at=p.get("user_received_at"),
            query_hints=p.get("query_hints"),
            compressed=p.get("compressed") is True,
            request_turn=p.get("request_turn"),
            consume_handoff=bool(p.get("consume_handoff", True)),
            now=p.get("now"),
            recall_budget=int(p.get("recall_budget", 4)),
            attention_budget=int(p.get("attention_budget", 4)),
            max_chars=int(p.get("max_chars", 1500)),
            include_emotion=bool(p.get("include_emotion", True)),
            apply_session_cooldown=bool(p.get("apply_session_cooldown", True)),
            compact_recall=bool(p.get("compact_recall", False)),
            seen_attention_ids=tuple(p.get("seen_attention_ids") or ()),
        )
    if op == "record_turn":
        return svc.record_turn(
            str(p.get("user_text") or ""),
            str(p.get("assistant_text") or ""),
            session_scope=p.get("session_scope"),
            session_id=p.get("session_id"),
            turn_id=p.get("turn_id"),
            prewrite_only=bool(p.get("prewrite_only")),
            user_received_at=p.get("user_received_at"),
            now=p.get("now"),
            source=str(p.get("source") or "dsh_chat"),
        )
    if op == "search_memory":
        return svc.search_memory(
            str(p.get("query") or ""),
            session_scope=p.get("session_scope"),
            exclude_session_id=p.get("exclude_session_id") or p.get("session_id"),
            same_session_exclude_recent_turns=p.get("same_session_exclude_recent_turns"),
            budget=int(p.get("budget", 5)),
            max_chars=int(p.get("max_chars", 1600)),
            now=p.get("now"),
        )
    if op == "commit_belief":
        return svc.commit_belief(
            str(p.get("proposition") or ""),
            supersedes_id=str(p.get("supersedes_id") or ""),
            quote=str(p.get("quote") or ""),
            source_event_id=str(p.get("source_event_id") or ""),
            source_text=str(p.get("source_text") or ""),
            subject_ref=str(p.get("subject_ref") or ""),
            epistemic_type=str(p.get("epistemic_type") or "reported"),
            session_scope=p.get("session_scope"),
            source=str(p.get("source") or "ali_tool"),
            occurred_at=p.get("occurred_at"),
            now=p.get("now"),
        )
    if op == "revise_belief":
        return svc.revise_belief(
            str(p.get("belief_id") or ""),
            str(p.get("new_text") or ""),
            str(p.get("reason") or ""),
            quote=str(p.get("quote") or ""),
            source_event_id=str(p.get("source_event_id") or ""),
            source_text=str(p.get("source_text") or ""),
            session_scope=p.get("session_scope"),
            now=p.get("now"),
        )
    if op == "explain_belief":
        return svc.explain_belief(
            str(p.get("query") or p.get("belief_id") or ""),
            session_scope=p.get('session_scope'),
            limit=int(p.get("limit", 5)),
        )
    if op == "add_commitment":
        return svc.add_commitment(
            str(p.get("text") or ""),
            due_ts=p.get("due_ts"),
            to_qq=p.get("to_qq"),
            source_event_id=str(p.get("source_event_id") or ""),
            source_text=str(p.get("source_text") or ""),
            session_scope=p.get("session_scope"),
            source=str(p.get("source") or "ali_tool"),
            now=p.get("now"),
        )
    if op == "add_goal":
        return svc.add_goal(
            str(p.get("text") or ""),
            motive=str(p.get("motive") or "好奇"),
            origin=str(p.get("origin") or ""),
            success=str(p.get("success") or ""),
            source_event_id=str(p.get("source_event_id") or ""),
            source_text=str(p.get("source_text") or ""),
            session_scope=p.get("session_scope"),
            now=p.get("now"),
        )
    if op == "complete_commitment":
        return svc.complete_commitment(
            str(p.get("id") or ""),
            status=str(p.get("status") or "kept"),
            note=str(p.get("note") or ""),
            session_scope=p.get("session_scope"),
            now=p.get("now"),
        )
    if op == "list_commitments":
        return svc.list_commitments(
            include_closed=bool(p.get("include_closed", False)),
            now=p.get("now"),
        )
    if op == "emotion_status":
        return svc.emotion_status(now=p.get("now"))
    raise ValueError(f"unknown op: {op}")


def _write_json(obj: dict[str, Any]) -> None:
    _PROTO_OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def main() -> int:
    global _PROTO_OUT
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if sys.stdout is not sys.stderr:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        _PROTO_OUT = sys.stdout
        sys.stdout = sys.stderr

    default_db = os.getenv("MIND_DB_PATH", "").strip()
    parser = argparse.ArgumentParser(description="Qingyi-Mind stdio NDJSON worker")
    parser.add_argument("--db", default=default_db, help="SQLite database path")
    parser.add_argument("--scope", default="private:default", help="Default session scope")
    parser.add_argument("--once", default="", help="Run a single JSON request ('-' to read from stdin) and exit")
    args = parser.parse_args()

    if not args.db or not Path(args.db).is_absolute() or Path(args.db).is_dir():
        parser.error("需要显式指定有效的绝对数据库路径 --db")
    svc = MindService(args.db, session_scope=args.scope)

    if args.once:
        raw_once = sys.stdin.read() if args.once == "-" else args.once
        req = json.loads(raw_once)
        if not isinstance(req, dict):
            raise ValueError("request must be a JSON object")
        res = _dispatch(svc, str(req.get("op") or ""), req.get("params") or {})
        _write_json({"id": req.get("id", "once"), "ok": True, "result": res})
        return 0

    # 发送就绪握手行，便于 Node.js 精确确认 worker 已初始化完成
    _write_json({"ready": True, "db_path": svc.db_path, "continuity_ok": svc._continuity_ok})
    # 握手后再异步预热旁路向量模型与索引矩阵，不阻塞启动超时门
    svc.warmup_vector_async()
    index = None
    try:
        import self_model
        index = self_model.start_event_index()
    except Exception:
        pass  # SQL remains available.

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("request must be a JSON object")
            req_id = req.get("id")
            op = str(req.get("op") or "")
            if op == "shutdown":
                _write_json({"id": req_id, "ok": True, "result": {"bye": True}})
                break
            res = _dispatch(svc, op, req.get("params") or {})
            _write_json({"id": req_id, "ok": True, "result": res})
        except Exception as exc:
            _write_json(
                {
                    "id": req_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "trace": traceback.format_exc(limit=3),
                }
            )
    if index:
        index.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
