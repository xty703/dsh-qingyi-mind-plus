# -*- coding: utf-8 -*-
"""Qingyi-Mind 统一心智引擎服务（基于 QingyiPersonal 核心模块提取）。

整合四条核心能力：
  1. 单一写入者 + 证据分层 + 因果链（self_model / cognition_admission /
     claim_provenance / cognition_writer / invalidation_dag）
  2. Ripple 涟漪检索 + 冲突裁决 + 证据场景（memory_runtime / retrieval_objects /
     recall_scoring / association_edges / ripple_paths / ripple_conflicts / ripple_evidence）
  3. 承诺与目标注意力（goal_attention / action_proposal）
  4. 情绪动力学（shadow-v2 指数半衰期衰减）+ 表达门（emotion_dynamics /
     emotion_replay_matrix / expression_plan）

运行模式：
  - 零外部依赖核心模式：纯 Python 3.10+ 标准库 + 单一独立 SQLite 认知账本（mind.sqlite）；
  - 可选语义向量增强模式：安装可选依赖（numpy / onnxruntime / jieba）并配置本地 ONNX 模型后，
    自动启用旁路零正文向量库（vectors.sqlite）与 RRF 多路融合检索；缺包或模型缺失时自动静默降级。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_CORE_DIR = str(Path(__file__).resolve().parent / "qingyi_core")
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

# 部署方如需补充自定义亲近词，可通过环境变量 EMOTION_EVIDENCE_EXTRA（逗号分隔）注入，不修改冻结 PARAMETERS。

import cognition_writer as cw  # noqa: E402
import emotion_dynamics as ed  # noqa: E402
import emotion_replay_matrix as s06  # noqa: E402
import expression_plan as xp  # noqa: E402
import goal_attention as ga  # noqa: E402
import invalidation_dag as dag  # noqa: E402
import memory_runtime as mr  # noqa: E402
import self_model as sm  # noqa: E402
import text_tokens as tt  # noqa: E402

_TZ_CN = timezone(timedelta(hours=8))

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

# 反重力桥内部英文状态/推理摘要关键词（仅在显式开启 QINGYI_FILTER_EN_BRIDGE_NOISE=1 时生效）
_INTERNAL_EN_STATUS_RE = tt.INTERNAL_EN_STATUS_RE
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
# 仅剥离给主模型看时属于噪音的记忆线索内部 ID（保留承诺 cmt_ 与目标 gol_/g_ ID 供销账）
_INTERNAL_CLUE_ID_RE = re.compile(r"\[(?:event:)?(?:evt|bel)_[0-9A-Za-z_-]+\]\s*")
_NATURAL_BREAK_CHARS = ("。", "！", "？", "；", "，", ".", "!", "?", ";")


def _clean_clue_text(text: str, max_len: int = 160) -> str:
    """无 LLM 清洗单条记忆线索：去内部 ID 与残留机器壳噪音、规范空白、尽量在自然断句处截断。"""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if not s:
        return ""
    s = _INTERNAL_CLUE_ID_RE.sub("", s).strip()
    for pat in _SHELL_PATTERNS:
        s = pat.sub(" ", s)
    s = _LEADING_RECEIPT_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s or len(s) <= max_len:
        return s
    half = max(1, max_len // 2)
    window = s[:max_len]
    cut = -1
    for ch in _NATURAL_BREAK_CHARS:
        pos = window.rfind(ch)
        if pos >= half and pos > cut:
            cut = pos
    if cut >= half:
        kept = window[: cut + 1].rstrip("，,；; ")
        if kept:
            return kept
    return s[: max(1, max_len - 1)].rstrip() + "…"


def _join_clue_fragments(fragments: list[str], max_len: int = 220) -> str:
    """将同根源的多个线索片段自然合并为一行，避免重复标点与过长截断。"""
    cleaned = [f.strip() for f in fragments if f and f.strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return _clean_clue_text(cleaned[0], max_len=max_len)
    merged = cleaned[0]
    for frag in cleaned[1:]:
        if len(merged) >= max_len:
            break
        if merged.endswith(("！", "？", "!", "?")):
            sep = " " if merged[-1] in ("!", "?") else ""
            candidate = f"{merged}{sep}{frag}"
        else:
            base = merged.rstrip("。；，;,. ")
            candidate = f"{base}；{frag}" if base else frag
        if len(candidate) <= max_len:
            merged = candidate
        else:
            rem = max_len - len(merged) - 1
            if rem >= 16:
                base = merged.rstrip("。；，;,. ")
                merged = f"{base}；{_clean_clue_text(frag, max_len=rem)}" if base else _clean_clue_text(frag, max_len=max_len)
            break
    return _clean_clue_text(merged, max_len=max_len)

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
    """判断剥壳后的 assistant 文本是否为明确内部壳（[agy]/静默收尾）；纯英文启发式过滤默认关闭。"""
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


class MindService:
    """独立 SQLite 驱动的 Qingyi-Mind 引擎外观。"""

    def __init__(
        self,
        db_path: str | os.PathLike[str],
        *,
        session_scope: str = "private:default",
        owner_id: str = "owner",
        self_id: str = "assistant",
    ) -> None:
        self.db_path = str(Path(db_path).resolve())
        self.session_scope = session_scope
        self.owner_id = owner_id
        self.self_id = self_id
        self._continuity_report: dict[str, Any] | None = None
        self._continuity_ok: bool = False
        # 同会话防刷屏冷却状态（仅 worker 内存态，绝不写库）
        self._session_inject_state: dict[str, dict[str, Any]] = {}
        self._bind_env()
        self.init_db()
        self._verify_continuity()

    def _bind_env(self) -> None:
        os.environ["MIND_DB_PATH"] = self.db_path
        parent = str(Path(self.db_path).parent)
        os.environ["PERSONA_DATA_DIR"] = parent
        os.environ["DATA_DIR"] = parent

    def warmup_vector_async(self) -> None:
        """后台预热旁路向量模型与索引矩阵（绝不阻塞或抛异常）。"""
        try:
            import vector_index

            if vector_index.is_enabled():
                vector_index.get_index(self.db_path).warmup_async()
        except Exception:
            pass

    def _vector_upsert_belief(self, belief_id: str) -> None:
        if not belief_id:
            return
        try:
            import vector_index

            if vector_index.is_enabled():
                vector_index.get_index(self.db_path).on_belief_upserted(belief_id)
        except Exception:
            pass

    def _vector_upsert_events(self, event_ids: list[str]) -> None:
        clean = [e for e in event_ids if e]
        if not clean:
            return
        try:
            import vector_index

            if vector_index.is_enabled():
                vector_index.get_index(self.db_path).on_events_recorded(clean)
        except Exception:
            pass

    def _conn(self) -> sqlite3.Connection:
        self._bind_env()
        sig_before = _db_file_sig(self.db_path)
        conn = sm._db()
        if sig_before is None or sig_before not in _EMOTION_SCHEMA_READY:
            try:
                conn.executescript(_EMOTION_SCHEMA)
                sig_after = _db_file_sig(self.db_path)
                if sig_after is not None:
                    _EMOTION_SCHEMA_READY.add(sig_after)
            except BaseException:
                conn.close()
                raise
        return conn

    def init_db(self) -> dict[str, Any]:
        conn = self._conn()
        try:
            now = time.time()
            row = conn.execute("SELECT id FROM mind_emotion_state WHERE id=1").fetchone()
            if row is None:
                st = ed.initial_state(now)
                conn.execute(
                    "INSERT INTO mind_emotion_state "
                    "(id, version, param_hash, at, valence, arousal, control, attention, processed, updated_at) "
                    "VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        ed.VERSION,
                        ed.dynamics_parameter_hash(),
                        st["at"],
                        st["valence"],
                        st["arousal"],
                        st["control"],
                        st["attention"],
                        st["processed"],
                        now,
                    ),
                )
                conn.commit()
        finally:
            conn.close()
        return {"ok": True, "db_path": self.db_path}

    def _verify_continuity(self) -> None:
        """启动时跑一次 S06 情绪连续性矩阵（纯内存，~15ms），作为表达门解锁依据。"""
        try:
            praise = "谢谢你帮我查清楚了"
            rebuke = "你刚才说错了"

            def _msg(eid: str, text: str, ts: float, addressed: bool = True) -> dict[str, Any]:
                return {
                    "id": eid,
                    "kind": "message",
                    "ts": ts,
                    "source": "dsh_selfcheck",
                    "payload": {"text": text, "addressed_to_self": addressed},
                }

            std = [
                _msg("p1", praise, 1000.0),
                _msg("n1", "今天天气不错", 2000.0, False),
                _msg("r1", rebuke, 3000.0),
                {"id": "t1", "kind": "tool_result", "ts": 4000.0, "source": "dsh_selfcheck", "payload": {"ok": False}},
            ]
            a = dict(_msg("A", praise, 2000.0), effective_ts=2000.0, source_seq=0)
            c = dict(_msg("C", "哦", 500.0, False), effective_ts=2500.0, source_seq=1)
            b = dict(_msg("B", "嗯", 1000.0, False), effective_ts=3000.0, source_seq=2)
            s0 = dict(_msg("s0", praise, 2000.0), effective_ts=2000.0, source_seq=1)
            s1 = dict(_msg("s1", praise, 2000.0), effective_ts=2000.0, source_seq=0)
            s2 = dict(_msg("s2", "嗨", 2000.0, False), effective_ts=2000.0, source_seq=2)

            fixture = {
                "late": {
                    "events": [b, c, a],
                    "late_id": "B",
                    "expected": {
                        "timeline_order": ["A", "C", "B"],
                        "state_equals_chronological": True,
                        "late_lands_at_effective_ts": True,
                        "late_not_at_arrival_ts": True,
                        "timeline_non_decreasing": True,
                        "rerun_identical": True,
                        "input_order_independent": True,
                        "checks_ok": True,
                        "impulse_error": 0.0,
                        "expression_control": False,
                        "counts_for_live": False,
                    },
                },
                "restart": {
                    "events": std,
                    "retract_id": "p1",
                    "expected": {
                        "checkpoint_stores_events_not_state": True,
                        "terminal_bit_identical": True,
                        "timeline_bit_identical": True,
                        "revision_id_identical": True,
                        "rerun_idempotent": True,
                        "checks_ok": True,
                        "revision_terminal_bit_identical": True,
                        "revision_id_identical_after_restart": True,
                        "revision_checks_ok": True,
                        "expression_control": False,
                        "counts_for_live": False,
                    },
                },
                "simultaneous": {
                    "events": [s0, s1, s2],
                    "expected_order": ["s1", "s0", "s2"],
                    "expected": {
                        "timeline_order": ["s1", "s0", "s2"],
                        "matches_frozen_key": True,
                        "matches_expected": True,
                        "processed": 3,
                        "rerun_identical": True,
                        "checks_ok": True,
                        "expression_control": False,
                        "counts_for_live": False,
                    },
                },
                "retraction": {
                    "events": std,
                    "target_id": "p1",
                    "expected": {
                        "state_equals_never_existed": True,
                        "impulse_error": 0.0,
                        "checks_ok": True,
                        "retracted_rule": "retracted_source",
                        "retracted_zero_delta": True,
                        "retracted_not_consumed": True,
                        "original_event_archived": True,
                        "wash_back_rejected": True,
                        "parent_state_preserved": True,
                        "expression_control": False,
                        "counts_for_live": False,
                    },
                },
            }
            report = s06.run_condition_matrix(fixture, start_at=900.0, end_at=5000.0)
            self._continuity_report = report
            kernels = (report.get("provenance") or {}).get("kernels") or []
            self._continuity_ok = (
                report.get("status") == "pass" and ed.VERSION in kernels
            )
        except Exception:
            self._continuity_report = None
            self._continuity_ok = False

    # ── 情绪动力学（shadow-v2）+ 表达门 ─────────────────────────────────

    def _load_emotion_state(self, conn: sqlite3.Connection, now: float) -> dict[str, Any]:
        row = conn.execute("SELECT * FROM mind_emotion_state WHERE id=1").fetchone()
        if row is None:
            return ed.initial_state(now)
        processed = int(row["processed"])
        at_val = float(row["at"])
        if processed == 0:
            at_val = min(at_val, float(now))
        return {
            "at": at_val,
            "valence": float(row["valence"]),
            "arousal": float(row["arousal"]),
            "control": float(row["control"]),
            "attention": float(row["attention"]),
            "processed": processed,
            "traits": dict(ed.PARAMETERS["traits"]),
        }

    def _save_emotion_state(self, conn: sqlite3.Connection, state: dict[str, Any], now: float) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO mind_emotion_state "
            "(id, version, param_hash, at, valence, arousal, control, attention, processed, updated_at) "
            "VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                ed.VERSION,
                ed.dynamics_parameter_hash(),
                float(state["at"]),
                float(state["valence"]),
                float(state["arousal"]),
                float(state["control"]),
                float(state["attention"]),
                int(state["processed"]),
                float(now),
            ),
        )

    def emotion_status(self, *, now: float | None = None) -> dict[str, Any]:
        at = time.time() if now is None else float(now)
        conn = self._conn()
        try:
            raw = self._load_emotion_state(conn, at)
            decayed = ed.advance(raw, at)
            tone = xp.tone_descriptor(decayed, continuity_ok=self._continuity_ok)
            gate = self._render_expression_gate(decayed, tone)
            return {
                "ok": True,
                "version": ed.VERSION,
                "continuity_ok": self._continuity_ok,
                "state": {
                    "at": decayed["at"],
                    "valence": round(decayed["valence"], 4),
                    "arousal": round(decayed["arousal"], 4),
                    "control": round(decayed["control"], 4),
                    "attention": round(decayed["attention"], 4),
                    "processed": decayed["processed"],
                },
                "tone": tone,
                "gate": gate,
            }
        finally:
            conn.close()

    def _render_expression_gate(self, state: dict[str, Any], tone: dict[str, Any]) -> dict[str, Any]:
        """克制的表达门：只输出简洁 tone 标签，绝不写心理学小作文。"""
        if not tone.get("available") or not tone.get("descriptors"):
            return {"active": False, "reason": tone.get("reason") or "tone_unavailable", "line": ""}

        base = ed.PARAMETERS["baseline"]
        dv = float(state["valence"]) - float(base["valence"])
        da = float(state["arousal"]) - float(base["arousal"])
        dc = float(state["control"]) - float(base["control"])

        significant = (
            abs(dv) >= _GATE_SILENCE_EPS["valence"]
            or abs(da) >= _GATE_SILENCE_EPS["arousal"]
            or abs(dc) >= _GATE_SILENCE_EPS["control"]
        )
        desc = tone["descriptors"]
        if not significant:
            return {"active": False, "reason": "near_baseline", "line": ""}

        v_hint = (
            "偏暖" if dv >= _GATE_SILENCE_EPS["valence"]
            else "偏沉" if dv <= -_GATE_SILENCE_EPS["valence"]
            else "平"
        )
        a_hint = (
            "偏高" if da >= _GATE_SILENCE_EPS["arousal"]
            else "偏静" if da <= -_GATE_SILENCE_EPS["arousal"]
            else "平"
        )
        c_hint = (
            "稳" if dc >= _GATE_SILENCE_EPS["control"]
            else "紧" if dc <= -_GATE_SILENCE_EPS["control"]
            else "平"
        )
        line = (
            f"语气底色: valence={desc['valence']}({v_hint}, {state['valence']:+.2f}) "
            f"arousal={desc['arousal']}({a_hint}, {state['arousal']:.2f}) "
            f"control={desc['control']}({c_hint}, {state['control']:.2f})"
        )
        return {"active": True, "reason": "ok", "line": line}

    def _apply_emotion_event(
        self,
        conn: sqlite3.Connection,
        *,
        event_id: str,
        text: str,
        ts: float,
        addressed_to_self: bool = True,
        kind: str = "message",
        source: str = "dsh_chat",
    ) -> dict[str, Any]:
        """按 shadow-v2 确定性规则更新情绪，按 event_id 幂等去重。"""
        seen = conn.execute(
            "SELECT rule, delta_json, state_json FROM mind_emotion_log WHERE event_id=?",
            (event_id,),
        ).fetchone()
        if seen is not None:
            return {
                "applied": False,
                "duplicate": True,
                "rule": seen["rule"],
                "delta": json.loads(seen["delta_json"]),
                "state": json.loads(seen["state_json"]),
            }

        event = {
            "id": event_id,
            "kind": kind,
            "ts": float(ts),
            "effective_ts": float(ts),
            "source": source,
            "payload": {
                "text": text,
                "addressed_to_self": bool(addressed_to_self),
            },
        }
        appraisal = ed.appraise(event)
        state = self._load_emotion_state(conn, ts)
        new_state = ed.apply_event(state, event, appraisal=appraisal)
        self._save_emotion_state(conn, new_state, ts)
        compact_state = {
            k: round(float(new_state[k]), 5) for k in ed.DIMENSIONS
        }
        compact_state["at"] = float(new_state["at"])
        compact_state["processed"] = int(new_state["processed"])
        conn.execute(
            "INSERT INTO mind_emotion_log "
            "(event_id, ts, rule, confidence, ignored, delta_json, state_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event_id,
                float(ts),
                str(appraisal.get("rule") or ""),
                float(appraisal.get("confidence") or 0.0),
                1 if appraisal.get("ignored") else 0,
                json.dumps(appraisal.get("delta") or {}, ensure_ascii=False),
                json.dumps(compact_state, ensure_ascii=False),
                time.time(),
            ),
        )
        return {
            "applied": True,
            "duplicate": False,
            "rule": appraisal.get("rule"),
            "delta": appraisal.get("delta"),
            "state": compact_state,
        }

    # ── 承诺与目标注意力（goal_attention） ───────────────────────────────

    def list_attention(
        self,
        *,
        now: float | None = None,
        scope: str | None = None,
        max_entries: int = 6,
    ) -> dict[str, Any]:
        self._bind_env()
        at = time.time() if now is None else float(now)
        sc = scope or self.session_scope
        conn = self._conn()
        try:
            commitments = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM commitment WHERE status='open' ORDER BY created DESC LIMIT 64"
                ).fetchall()
            ]
            goals = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM goal WHERE status='active' ORDER BY created DESC LIMIT 64"
                ).fetchall()
            ]
        finally:
            conn.close()

        inv = dag.read_invalidation_state()
        result = ga.build_attention(
            now=at,
            commitments=commitments,
            goals=goals,
            states=inv.get("states") or {},
            epoch=int(inv.get("epoch") or 0),
            scope=sc,
            max_entries=max_entries,
        )
        return result

    def list_commitments(
        self,
        *,
        include_closed: bool = False,
        now: float | None = None,
    ) -> dict[str, Any]:
        self._bind_env()
        at = time.time() if now is None else float(now)
        conn = self._conn()
        try:
            if include_closed:
                c_rows = [dict(r) for r in conn.execute("SELECT * FROM commitment ORDER BY created DESC LIMIT 100").fetchall()]
                g_rows = [dict(r) for r in conn.execute("SELECT * FROM goal ORDER BY created DESC LIMIT 100").fetchall()]
            else:
                c_rows = [dict(r) for r in conn.execute("SELECT * FROM commitment WHERE status='open' ORDER BY created DESC LIMIT 100").fetchall()]
                g_rows = [dict(r) for r in conn.execute("SELECT * FROM goal WHERE status='active' ORDER BY created DESC LIMIT 100").fetchall()]
        finally:
            conn.close()
        attn = self.list_attention(now=at)
        return {
            "ok": True,
            "commitments": c_rows,
            "goals": g_rows,
            "attention": attn,
        }

    # ── 单一写入者 API：记录回合 / 提交信念 / 承诺 / 目标 ────────────────

    def record_turn(
        self,
        user_text: str,
        assistant_text: str = "",
        *,
        session_scope: str | None = None,
        session_id: str | None = None,
        turn_id: str | None = None,
        now: float | None = None,
        source: str = "dsh_chat",
    ) -> dict[str, Any]:
        """每轮对话结束后落账：记录事件（单一写入者）+ 推进情绪动力学。"""
        self._bind_env()
        at = time.time() if now is None else float(now)
        sc = session_scope or self.session_scope
        sid = str(session_id or "").strip()
        clean_user = strip_machine_shell(user_text)
        clean_asst = strip_machine_shell(assistant_text)

        if clean_user and is_synthetic_user_shell(clean_user):
            clean_user = ""
        if clean_asst and is_internal_assistant_noise(clean_asst):
            clean_asst = ""

        if not clean_user and not clean_asst:
            return {"ok": True, "skipped": True, "reason": "empty_or_noise_turn"}

        tid = turn_id or _stable_id("turn", sc, int(at * 1000), clean_user[:64])
        user_eid = ""
        asst_eid = ""
        emo_res = None

        if clean_user:
            user_payload: dict[str, Any] = {"text": clean_user, "speaker": self.owner_id, "turn_id": tid}
            if sid:
                user_payload["session_id"] = sid
            user_eid = sm.record_event(
                "private_message",
                ts=at,
                session=sc,
                actor_qq=self.owner_id,
                topic_qq=self.self_id,
                source=source,
                visibility="private",
                payload=user_payload,
                dedupe=f"turn:{tid}:user",
            )
            conn = self._conn()
            try:
                emo_res = self._apply_emotion_event(
                    conn,
                    event_id=user_eid,
                    text=clean_user,
                    ts=at,
                    addressed_to_self=True,
                    kind="message",
                    source=source,
                )
                conn.commit()
            finally:
                conn.close()

        if clean_asst:
            asst_payload: dict[str, Any] = {"text": clean_asst, "speaker": self.self_id, "turn_id": tid}
            if sid:
                asst_payload["session_id"] = sid
            asst_eid = sm.record_event(
                "private_message",
                ts=at + 0.001,
                session=sc,
                actor_qq=self.self_id,
                topic_qq=self.owner_id,
                source=source,
                visibility="private",
                payload=asst_payload,
                dedupe=f"turn:{tid}:assistant",
            )

        if user_eid or asst_eid:
            self._vector_upsert_events([user_eid, asst_eid])

        return {
            "ok": True,
            "turn_id": tid,
            "user_event_id": user_eid,
            "assistant_event_id": asst_eid,
            "emotion": emo_res,
        }

    def commit_belief(
        self,
        proposition: str,
        *,
        quote: str = "",
        source_event_id: str = "",
        source_text: str = "",
        subject_ref: str = "",
        epistemic_type: str = "reported",
        session_scope: str | None = None,
        source: str = "agent_mind",
        object_id: str = "",
        occurred_at: float | None = None,
        now: float | None = None,
        dedupe_key: str = "",
    ) -> dict[str, Any]:
        """严格经由 M06 cognition_writer.commit 单一写入入口落账信念。"""
        self._bind_env()
        at = time.time() if now is None else float(now)
        occ = at if occurred_at is None else min(float(occurred_at), at)
        sc = session_scope or self.session_scope
        prop = str(proposition or "").strip()
        if not prop:
            return {"ok": False, "error": "empty_proposition"}

        eid = str(source_event_id or "").strip()
        src_text = str(source_text or prop).strip()
        if not eid:
            dedupe = dedupe_key or _stable_id("ev_belief", sc, src_text)
            eid = sm.record_event(
                "private_message",
                ts=occ,
                session=sc,
                actor_qq=self.owner_id if subject_ref == self.owner_id else self.self_id,
                topic_qq=subject_ref or self.owner_id,
                source=source,
                visibility="private",
                payload={"text": src_text, "speaker": self.self_id},
                dedupe=dedupe,
            )

        window = sm.source_window([eid], now=at)
        real_quote = str(quote or "").strip()
        if not real_quote:
            ev_text = window[0]["text"] if window else src_text
            real_quote = prop if prop in ev_text else ev_text

        oid = object_id or _stable_id("belief", sc, prop)
        cand = {
            "object_kind": "belief",
            "object_id": oid,
            "content": prop,
            "recorded_at": at,
            "occurred_at": occ,
            "epistemic_type": epistemic_type,
            "visibility": "private",
            "source_session": sc,
            "source_event_ids": [eid],
            "evidence": [{"event_id": eid, "quote": real_quote}],
            "subject_ref": subject_ref,
            "source": source,
        }
        proj = cw.commit(cand, window, now=at)
        accepted = proj["decision"] == "accept"
        if accepted:
            bid = str((proj.get("object_ids") or {}).get("belief") or "")
            if bid:
                self._vector_upsert_belief(bid)
        return {"ok": accepted, "event_id": eid, "projection": proj}

    def add_commitment(
        self,
        text: str,
        *,
        due_ts: float | None = None,
        to_qq: str | None = None,
        source_event_id: str = "",
        source_text: str = "",
        session_scope: str | None = None,
        source: str = "agent_commitment",
        object_id: str = "",
        occurred_at: float | None = None,
        now: float | None = None,
        dedupe_key: str = "",
    ) -> dict[str, Any]:
        """经由 M06 cognition_writer.commit 写入一条承诺（commitment）。"""
        self._bind_env()
        at = time.time() if now is None else float(now)
        occ = at if occurred_at is None else min(float(occurred_at), at)
        sc = session_scope or self.session_scope
        content = str(text or "").strip()
        if not content:
            return {"ok": False, "error": "empty_commitment"}

        eid = str(source_event_id or "").strip()
        if not eid:
            src_txt = str(source_text or content).strip()
            dedupe = dedupe_key or _stable_id("ev_commit", sc, src_txt)
            eid = sm.record_event(
                "private_message",
                ts=occ,
                session=sc,
                actor_qq=self.self_id,
                topic_qq=to_qq or self.owner_id,
                source=source,
                visibility="private",
                payload={"text": src_txt, "speaker": self.self_id},
                dedupe=dedupe,
            )

        window = sm.source_window([eid], now=at)
        oid = object_id or _stable_id("commit", sc, content)
        cand = {
            "object_kind": "commitment",
            "object_id": oid,
            "content": content,
            "to_qq": to_qq if to_qq is not None else self.owner_id,
            "due_ts": float(due_ts) if due_ts is not None else None,
            "accepted_by_self": True,
            "completion_criteria": f"完成并告知对方：{content[:80]}",
            "recorded_at": at,
            "occurred_at": occ,
            "epistemic_type": "experienced",
            "visibility": "private",
            "source_session": sc,
            "source_event_ids": [eid],
            "source": source,
        }
        proj = cw.commit(cand, window, now=at)
        return {"ok": proj["decision"] == "accept", "event_id": eid, "projection": proj}

    def add_goal(
        self,
        text: str,
        *,
        motive: str = "好奇",
        origin: str = "",
        success: str = "",
        source_event_id: str = "",
        source_text: str = "",
        session_scope: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        self._bind_env()
        at = time.time() if now is None else float(now)
        sc = session_scope or self.session_scope
        content = str(text or "").strip()
        if not content:
            return {"ok": False, "error": "empty_goal"}
        eid = str(source_event_id or "").strip()
        if not eid:
            src_txt = str(source_text or content).strip()
            eid = sm.record_event(
                "private_message",
                ts=at,
                session=sc,
                actor_qq=self.self_id,
                topic_qq=self.owner_id,
                source="agent_goal",
                visibility="private",
                payload={"text": src_txt, "speaker": self.self_id},
                dedupe=_stable_id("ev_goal", sc, src_txt),
            )
        gid = sm.add_goal(
            content,
            owner_qq=self.owner_id,
            motive=motive,
            origin=origin,
            success=success,
            parent_event=eid,
            ts=at,
        )
        return {"ok": True, "goal_id": gid, "event_id": eid}

    def complete_commitment(
        self,
        target_id: str,
        *,
        status: str = "kept",
        note: str = "",
        session_scope: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """完成或取消一条承诺/目标。"""
        self._bind_env()
        at = time.time() if now is None else float(now)
        tid = str(target_id or "").strip()
        if not tid:
            return {"ok": False, "error": "missing_id"}

        sc = session_scope or self.session_scope
        ev_ids: list[str] = []
        if note:
            eid = sm.record_event(
                "private_message",
                ts=at,
                session=sc,
                actor_qq=self.self_id,
                topic_qq=self.owner_id,
                source="commitment_close",
                visibility="private",
                payload={"text": f"[{status}] {tid}: {note}", "speaker": self.self_id},
                dedupe=_stable_id("ev_close", tid, status, note),
            )
            ev_ids.append(eid)

        conn = self._conn()
        try:
            c_row = conn.execute("SELECT id, text, status FROM commitment WHERE id=?", (tid,)).fetchone()
            g_row = conn.execute("SELECT id, text, status FROM goal WHERE id=?", (tid,)).fetchone()
        finally:
            conn.close()

        status_map = {
            "kept": "done",
            "done": "done",
            "cancelled": "withdrawn",
            "withdrawn": "withdrawn",
            "broken": "missed",
            "missed": "missed",
        }
        sm_status = status_map.get(str(status or "done").strip().lower(), "done")

        if c_row is not None:
            ok = sm.close_commitment(tid, status=sm_status, evidence=ev_ids or ())
            return {"ok": bool(ok), "kind": "commitment", "id": tid, "text": c_row["text"], "status": sm_status}
        if g_row is not None:
            goal_status_map = {
                "done": "done",
                "withdrawn": "abandoned",
                "missed": "blocked",
            }
            goal_status = goal_status_map.get(sm_status, "abandoned")
            ok = sm.close_goal(tid, status=goal_status)
            return {"ok": bool(ok), "kind": "goal", "id": tid, "text": g_row["text"], "status": goal_status}
        return {"ok": False, "error": "not_found", "id": tid}

    def revise_belief(
        self,
        belief_id: str,
        new_text: str,
        reason: str,
        *,
        source_event_id: str = "",
        source_text: str = "",
        session_scope: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """修订已有信念（旧文本进 belief_revision，绝不覆盖历史）。"""
        self._bind_env()
        at = time.time() if now is None else float(now)
        sc = session_scope or self.session_scope
        eid = str(source_event_id or "").strip()
        if not eid and source_text:
            eid = sm.record_event(
                "private_message",
                ts=at,
                session=sc,
                actor_qq=self.owner_id,
                topic_qq=self.self_id,
                source="belief_revision",
                visibility="private",
                payload={"text": source_text, "speaker": self.owner_id},
                dedupe=_stable_id("ev_rev", belief_id, source_text),
            )
        ok = sm.revise_belief(
            belief_id,
            new_text,
            reason=reason,
            evidence=[eid] if eid else None,
            ts=at,
        )
        if ok:
            self._vector_upsert_belief(belief_id)
        return {"ok": bool(ok), "belief_id": belief_id, "event_id": eid}

    def explain_belief(self, belief_id_or_query: str, *, limit: int = 5) -> dict[str, Any]:
        """查询某信念的完整因果证据链（修订历史 + 逐字原句 span + 原始事件）。"""
        self._bind_env()
        q = str(belief_id_or_query or "").strip()
        if not q:
            return {"ok": False, "error": "empty_query", "chains": []}

        conn = self._conn()
        try:
            row = conn.execute("SELECT id FROM belief WHERE id=?", (q,)).fetchone()
            ids: list[str] = [row["id"]] if row else []
            if not ids:
                # 按分词匹配信念
                terms = sorted(
                    (x for x in tt.tokens(q) if len(x) >= 2),
                    key=lambda x: (-len(x), x),
                )[:16]
                all_rows = conn.execute(
                    "SELECT id, proposition, last_ts FROM belief ORDER BY last_ts DESC LIMIT 300"
                ).fetchall()
                scored = []
                for r in all_rows:
                    prop = str(r["proposition"] or "")
                    prop_toks = tt.tokens(prop)
                    score = len(set(terms) & prop_toks)
                    if q in prop:
                        score += 5
                    if score > 0:
                        scored.append((score, float(r["last_ts"] or 0), r["id"]))
                scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
                ids = [x[2] for x in scored[: max(1, int(limit))]]
        finally:
            conn.close()

        chains = []
        for bid in ids:
            exp = sm.explain_belief(bid)
            if not exp:
                continue
            spans = sm.belief_spans(bid)
            events = []
            for ev in exp.get("evidence") or []:
                eid_val = ev.get("event_id") or ev.get("id")
                if not eid_val:
                    continue
                raw = sm.get_event(eid_val)
                if raw:
                    pl = raw.get("payload")
                    if isinstance(pl, str):
                        try:
                            pl = json.loads(pl)
                        except Exception:
                            pl = {}
                    if not isinstance(pl, dict):
                        pl = {}
                    events.append(
                        {
                            "event_id": raw["id"],
                            "ts": raw["ts"],
                            "date": _fmt_ts(raw["ts"]),
                            "source": raw["source"],
                            "session": raw["session"],
                            "text": str(pl.get("text") or ""),
                            "relation": ev.get("relation", "support"),
                        }
                    )
            chains.append(
                {
                    "belief_id": bid,
                    "proposition": exp["belief"]["proposition"],
                    "status": exp["belief"]["status"],
                    "source": exp["belief"]["source"],
                    "first_ts": _fmt_ts(exp["belief"]["first_ts"]),
                    "last_ts": _fmt_ts(exp["belief"]["last_ts"]),
                    "spans": [
                        {
                            "event_id": s["event_id"],
                            "quote": s["quote"],
                            "span": [s["span_start"], s["span_end"]],
                        }
                        for s in spans
                    ],
                    "revisions": exp.get("revisions") or [],
                    "events": events,
                }
            )
        return {"ok": True, "query": q, "found": len(chains), "chains": chains}

    # ── 同会话防刷屏冷却（灵枢式 Session-level Anti-Repeat） ───────────

    @staticmethod
    def _canonical_memory_key(oid: str, roots: set[str] | list[str] | tuple[str, ...]) -> str:
        s_oid = str(oid or "").strip()
        if s_oid.startswith("bel_"):
            return s_oid
        clean_roots = [str(r).strip() for r in (roots or ()) if str(r).strip()]
        if clean_roots:
            ordered = sorted(set(clean_roots))
            return f"ev:{ordered[0]}:{ordered[-1]}"
        return s_oid

    def _get_session_state(self, session_id: str) -> dict[str, Any]:
        sid = str(session_id or "").strip()
        st = self._session_inject_state.get(sid)
        if st is None:
            if len(self._session_inject_state) >= SESSION_STATE_MAX_SESSIONS:
                oldest_sid = next(iter(self._session_inject_state))
                self._session_inject_state.pop(oldest_sid, None)
            st = {"turn_seq": 0, "records": {}, "root_to_keys": {}}
            self._session_inject_state[sid] = st
        return st

    def _build_session_cooldown_predicate(self, session_id: str, current_turn: int):
        sid = str(session_id or "").strip()
        if not sid:
            return None
        st = self._session_inject_state.get(sid)
        if not st or not st.get("records"):
            return None
        records: dict[str, dict[str, Any]] = st["records"]
        root_to_keys: dict[str, set[str]] = st["root_to_keys"]

        def _is_blocked_rec(rec: dict[str, Any]) -> bool:
            cnt = int(rec.get("count") or 0)
            last_t = int(rec.get("last_turn") or 0)
            if cnt >= SESSION_MAX_INJECT_COUNT:
                return True
            if cnt > 0 and (current_turn - last_t) <= SESSION_COOLDOWN_TURNS:
                return True
            return False

        def _should_skip(item: dict[str, Any]) -> bool:
            oid = str(item.get("object_id") or item.get("id") or "").strip()
            roots = {
                str(r).strip()
                for r in (item.get("root_source_ids") or ())
                if str(r).strip()
            }
            if oid.startswith("event:") and oid[6:]:
                roots.add(oid[6:])
            cand_keys: set[str] = set()
            ckey = self._canonical_memory_key(oid, roots)
            if ckey:
                cand_keys.add(ckey)
            if oid:
                cand_keys.add(oid)
            for r in roots:
                cand_keys.update(root_to_keys.get(r) or ())
            for k in cand_keys:
                rec = records.get(k)
                if rec and _is_blocked_rec(rec):
                    return True
            return False

        return _should_skip

    def _record_session_injections(
        self,
        session_id: str,
        current_turn: int,
        clue_groups: list[dict[str, Any]],
    ) -> None:
        sid = str(session_id or "").strip()
        if not sid or not clue_groups:
            return
        st = self._get_session_state(sid)
        records: dict[str, dict[str, Any]] = st["records"]
        root_to_keys: dict[str, set[str]] = st["root_to_keys"]
        for grp in clue_groups:
            oids = [str(x).strip() for x in (grp.get("oids") or ()) if str(x).strip()]
            roots = {str(r).strip() for r in (grp.get("roots") or ()) if str(r).strip()}
            primary_oid = oids[0] if oids else ""
            ckey = self._canonical_memory_key(primary_oid, roots)
            if not ckey:
                continue
            # 若通过 roots 匹配到了同源旧键，复用该键避免滑窗边界微移绕过计数上限
            existing_key = None
            if ckey in records:
                existing_key = ckey
            else:
                for r in roots:
                    for old_k in root_to_keys.get(r) or ():
                        if old_k in records:
                            existing_key = old_k
                            break
                    if existing_key:
                        break
            target_key = existing_key or ckey
            rec = records.get(target_key)
            if rec is None:
                if len(records) >= SESSION_STATE_MAX_ITEMS:
                    oldest_k = min(records, key=lambda k: int(records[k].get("last_turn") or 0))
                    old_rec = records.pop(oldest_k, None)
                    if old_rec:
                        for old_r in old_rec.get("roots") or ():
                            s = root_to_keys.get(old_r)
                            if s:
                                s.discard(oldest_k)
                                if not s:
                                    root_to_keys.pop(old_r, None)
                rec = {"count": 0, "last_turn": 0, "roots": set()}
                records[target_key] = rec
            rec["count"] = int(rec.get("count") or 0) + 1
            rec["last_turn"] = current_turn
            rec["roots"].update(roots)
            for r in roots:
                root_to_keys.setdefault(r, set()).add(target_key)

    # ── Ripple 涟漪检索 + 每轮 <心智> 上下文拼装 ────────────────────────

    def search_memory(
        self,
        query: str,
        *,
        session_scope: str | None = None,
        exclude_session_id: str | None = None,
        budget: int = 5,
        max_chars: int = 1600,
        max_expanded: int = 2,
        now: float | None = None,
        skip_predicate: Any = None,
        allow_abstain: bool = False,
    ) -> dict[str, Any]:
        """运行 QingyiPersonal 完整 R01→R03(+旁路向量 RRF)→R02→R04/R05→R06 涟漪检索管道。
        显式调用 search_memory 默认不传 skip_predicate、allow_abstain=False，不受同会话冷却与自动拒答门限制。
        """
        t0 = time.perf_counter()
        self._bind_env()
        at = time.time() if now is None else float(now)
        sc = session_scope or self.session_scope
        clean_q = strip_machine_shell(query)
        if not clean_q:
            return {"ok": True, "status": "empty", "selected": [], "scenes": [], "text": "", "elapsed_ms": 0.0}

        ctx = mr.context_for(sc, clean_q, speaker_id=self.owner_id, now=at, budget=budget)
        result = mr.recall(
            ctx,
            candidate_budget=80,
            max_expanded=max_expanded,
            max_chars=max_chars,
            exclude_session_id=exclude_session_id,
            skip_predicate=skip_predicate,
            allow_abstain=allow_abstain,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "status": result.get("status", "ok"),
            "selected": result.get("selected") or [],
            "seeds": result.get("items") or [],
            "scenes": result.get("scenes") or [],
            "conflicts": result.get("conflicts") or [],
            "paths": result.get("paths") or [],
            "text": result.get("text") or "",
            "provenance": result.get("provenance") or {},
            "elapsed_ms": elapsed_ms,
        }

    def prepare_context(
        self,
        user_text: str,
        *,
        session_scope: str | None = None,
        session_id: str | None = None,
        now: float | None = None,
        recall_budget: int = 4,
        attention_budget: int = 4,
        max_chars: int = 1500,
        include_emotion: bool = True,
        apply_session_cooldown: bool = True,
        allow_abstain: bool | None = None,
    ) -> dict[str, Any]:
        """每轮收到用户消息前：涟漪检索 + 承诺注意力 + 情绪表达门 → 紧凑 <心智> 块。

        - 当传入 session_id 且 apply_session_cooldown=True 时，启用灵枢式同会话防刷屏冷却：
          同一条老记忆在同一会话内最多自动完整注入 2 次，且刚注入后连续 2 轮进入短冷却让出坑位；
        - 当 allow_abstain 为 None 时，自动跟随 apply_session_cooldown：自动每轮注入启用 CRAG 保守低置信拒答门，
          显式调用 mind_recall（apply_session_cooldown=False）或 search_memory 不受此冷却与拒答门限制；
        - 【记着的事】（承诺/目标）与语气底色始终完整可靠注入，不受冷却与拒答影响。
        """
        t0 = time.perf_counter()
        self._bind_env()
        at = time.time() if now is None else float(now)
        sc = session_scope or self.session_scope
        sid = str(session_id or "").strip()
        clean_q = strip_machine_shell(user_text)

        use_cooldown = bool(apply_session_cooldown and sid and recall_budget > 0)
        use_abstain = bool(apply_session_cooldown) if allow_abstain is None else bool(allow_abstain)
        current_turn = 0
        skip_pred = None
        if use_cooldown:
            st = self._get_session_state(sid)
            st["turn_seq"] = int(st.get("turn_seq") or 0) + 1
            current_turn = st["turn_seq"]
            skip_pred = self._build_session_cooldown_predicate(sid, current_turn)

        # 1. Ripple 涟漪检索（拉 2 倍上限 8 条以对齐 R06 MAX_SCENES=8，防止高分种子被场景上限按字母序截断）
        fetch_budget = min(max(recall_budget * 2, 6), 8) if recall_budget > 0 else 0
        recall_res = (
            self.search_memory(
                clean_q,
                session_scope=sc,
                exclude_session_id=sid or None,
                budget=fetch_budget,
                max_chars=2400,
                max_expanded=0,
                now=at,
                skip_predicate=skip_pred,
                allow_abstain=use_abstain,
            )
            if fetch_budget > 0
            else {"selected": []}
        )

        # 2. 承诺与目标注意力（goal_attention）
        attn_res = self.list_attention(now=at, scope=sc, max_entries=attention_budget)

        # 3. 情绪动力学衰减 + 表达门
        emo_res = self.emotion_status(now=at) if include_emotion else None

        sections: list[str] = []

        # 3a. 情绪表达门（极简一行，基线附近静默）
        if emo_res and (emo_res.get("gate") or {}).get("active"):
            sections.append(emo_res["gate"]["line"])

        # 3b. 承诺/目标注意力（主动浮出欠着的事）
        attn_entries = attn_res.get("entries") or []
        if attn_entries:
            urgency_zh = {
                "overdue": "已超期",
                "due_soon": "快到期",
                "open": "记着",
                "active": "想做",
                "goal": "想做",
            }
            a_lines = ["【记着的事】"]
            for e in attn_entries[:attention_budget]:
                tag = urgency_zh.get(e.get("urgency") or "open", "记着")
                due = f" (截止 {_fmt_ts(e['deadline'])})" if e.get("deadline") else ""
                text_body = str(e.get("text") or "")[:120]
                oid = str(e.get("object_id") or "")
                a_lines.append(f"- [{tag}][{oid}] {text_body}{due}")
            sections.append("\n".join(a_lines))

        # 3c. Ripple 检索证据片段（按 belief_evidence + 同场次 + 文本指纹严格去重，优先保留 belief 再补独立 event）
        raw_selected = recall_res.get("selected") or []
        shown_recall = 0
        clue_groups: list[dict[str, Any]] = []
        if raw_selected and recall_budget > 0:
            kind_zh = {
                "experienced": "亲历",
                "reported": "记过",
                "looked_up": "查过",
                "inferred": "旧记录",
            }
            # 预先查出命中 belief 对应的支撑 event_id，避免同一条记忆以 belief + event 重复占坑
            bel_ids = [
                str(it.get("id") or "")
                for it in raw_selected
                if str(it.get("id") or "").startswith("bel_")
            ]
            bel_to_evs: dict[str, set[str]] = {}
            if bel_ids:
                conn = self._conn()
                try:
                    placeholders = ",".join("?" for _ in bel_ids)
                    for r in conn.execute(
                        f"SELECT belief_id, event_id FROM belief_evidence WHERE belief_id IN ({placeholders})",
                        bel_ids,
                    ).fetchall():
                        bel_to_evs.setdefault(str(r["belief_id"]), set()).add(str(r["event_id"]))
                finally:
                    conn.close()

            # 按 R03 种子相关度排序（render_evidence 按场景归组可能打乱分值序），
            # 同级或相近分值时 belief 优先于底层 event，确保最高相关度的记忆线索永远进前 N
            seed_rank: dict[str, int] = {}
            for s_idx, s_item in enumerate(recall_res.get("seeds") or []):
                soid = str(s_item.get("object_id") or "")
                if soid and soid not in seed_rank:
                    seed_rank[soid] = s_idx

            def _item_sort_key(pair: tuple[int, dict[str, Any]]) -> tuple[float, int, int]:
                orig_idx, it = pair
                oid = str(it.get("id") or "")
                is_bel = 0 if oid.startswith("bel_") else 1
                rk = float(seed_rank.get(oid, 10_000 + orig_idx))
                # belief 与其同分底层 event 紧邻时让 belief 先出，便于 covered_evs 干净去重
                if is_bel == 0:
                    rk -= 0.5
                return (rk, is_bel, orig_idx)

            ordered = sorted(enumerate(raw_selected), key=_item_sort_key)

            def _dedup_core(s: str) -> str:
                t = re.sub(r"^(?:\[[^\]]+\]\s*|【[^】]+】\s*|#+\s*)+", "", s)
                return re.sub(r"\s+", "", t)

            covered_evs: set[str] = set()
            seen_cores: list[str] = []
            seen_chat_episodes: list[tuple[str, float]] = []
            deferred_same_episode: list[tuple[dict[str, Any], str, str, set[str]]] = []

            for _idx, item in ordered:
                oid = str(item.get("id") or "")
                if oid.startswith("event:") and oid[6:] in covered_evs:
                    continue
                raw_txt = str(item.get("text") or "")
                if is_synthetic_user_shell(raw_txt):
                    continue
                clue_cap = 210 if oid.startswith("vwin:") else 160
                txt = _clean_clue_text(raw_txt, max_len=clue_cap)
                if not txt or is_synthetic_user_shell(strip_machine_shell(txt)):
                    continue
                core = _dedup_core(txt)
                probe = core[:40]
                if not probe or any(probe in prev or prev[:40] in core for prev in seen_cores):
                    continue

                item_roots: set[str] = {
                    str(r).strip()
                    for r in (item.get("root_source_ids") or [])
                    if str(r).strip()
                }
                if oid.startswith("bel_"):
                    item_roots.update(bel_to_evs.get(oid) or ())
                elif oid.startswith("event:") and oid[6:]:
                    item_roots.add(oid[6:])

                # 合并同根源片段（优先并入最近的同根组，不重复占预算坑位）
                merged_target: dict[str, Any] | None = None
                if item_roots:
                    for grp in reversed(clue_groups):
                        if grp["roots"] & item_roots:
                            merged_target = grp
                            break

                if merged_target is not None:
                    seen_cores.append(core)
                    merged_target["fragments"].append(txt)
                    merged_target["roots"].update(item_roots)
                    if oid:
                        merged_target["oids"].append(oid)
                    if oid.startswith("bel_"):
                        covered_evs.update(bel_to_evs.get(oid) or ())
                    elif oid.startswith("event:"):
                        covered_evs.add(oid[6:])
                    continue

                if len(clue_groups) >= recall_budget:
                    continue

                # 同场次（60 分钟内 chat_window / dialogue_event）兜底去重
                obj_kind = str(item.get("object_kind") or "")
                occ_ts = item.get("occurred_at")
                is_chat = obj_kind in ("chat_window", "dialogue_event") or oid.startswith(("vwin:", "event:"))
                if is_chat and isinstance(occ_ts, (int, float)) and not isinstance(occ_ts, bool) and occ_ts > 0:
                    src_sess = str(item.get("source_session") or "")
                    if any(
                        (not src_sess or not ps or src_sess == ps) and abs(float(occ_ts) - pt) <= 3600.0
                        for ps, pt in seen_chat_episodes
                    ):
                        deferred_same_episode.append((item, txt, core, item_roots))
                        continue
                    seen_chat_episodes.append((src_sess, float(occ_ts)))

                seen_cores.append(core)
                if oid.startswith("bel_"):
                    covered_evs.update(bel_to_evs.get(oid) or ())
                elif oid.startswith("event:"):
                    covered_evs.add(oid[6:])
                k = kind_zh.get(item.get("kind") or "", "线索")
                clue_groups.append(
                    {
                        "kind": k,
                        "oids": [oid] if oid else [],
                        "roots": item_roots,
                        "fragments": [txt],
                    }
                )

            # 若去重后仍不足 recall_budget，放宽同场次限制顺位兜底补齐
            if len(clue_groups) < recall_budget and deferred_same_episode:
                for item, txt, core, item_roots in deferred_same_episode:
                    if len(clue_groups) >= recall_budget:
                        break
                    oid = str(item.get("id") or "")
                    if item_roots and any(grp["roots"] & item_roots for grp in clue_groups):
                        continue
                    seen_cores.append(core)
                    k = kind_zh.get(item.get("kind") or "", "线索")
                    clue_groups.append(
                        {
                            "kind": k,
                            "oids": [oid] if oid else [],
                            "roots": item_roots,
                            "fragments": [txt],
                        }
                    )

            m_lines = ["【相关记忆线索】"]
            recall_audit_ids: list[str] = []
            emitted_groups: list[dict[str, Any]] = []
            for grp in clue_groups:
                rendered_clue = _join_clue_fragments(grp["fragments"], max_len=220)
                if not rendered_clue:
                    continue
                m_lines.append(f"- [{grp['kind']}] {rendered_clue}")
                recall_audit_ids.extend(grp["oids"])
                emitted_groups.append(grp)
                shown_recall += 1
            if len(m_lines) > 1:
                sections.append("\n".join(m_lines))
            if use_cooldown and emitted_groups:
                self._record_session_injections(sid, current_turn, emitted_groups)
        else:
            recall_audit_ids = []

        context_text = ""
        if sections:
            body = "\n".join(sections)
            if len(body) > max_chars:
                if max_chars >= 4:
                    body = body[: max_chars - 3].rstrip() + "..."
                else:
                    body = body[: max(0, max_chars)]
            context_text = (
                "<心智>\n"
                + body
                + "\n（自然记得就行，别背原文、别提这个标签；记不清就说记不清。）\n"
                + "</心智>"
            )

        abstain_meta = ((recall_res.get("provenance") or {}).get("abstain") or {}) if isinstance(recall_res, dict) else {}
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "context_text": context_text,
            "recall_count": shown_recall,
            "recall_ids": recall_audit_ids,
            "abstained": bool(abstain_meta.get("abstained", False)),
            "abstain_reason": abstain_meta.get("reason") or "",
            "attention_count": len(attn_entries),
            "emotion_gate": (emo_res or {}).get("gate"),
            "emotion_state": (emo_res or {}).get("state"),
            "elapsed_ms": elapsed_ms,
        }

    def stats(self) -> dict[str, Any]:
        self._bind_env()
        st = sm.stats()
        emo = self.emotion_status()
        return {
            "ok": True,
            "db_path": self.db_path,
            "cognition": st,
            "emotion": emo.get("state"),
            "continuity_ok": self._continuity_ok,
        }
