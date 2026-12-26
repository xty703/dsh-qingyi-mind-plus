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

全部基于 Python 3.12 标准库，零外部依赖，单一独立 SQLite 库（mind.sqlite）。
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

_CORE_DIR = str(Path(__file__).resolve().parent / "qingyi_core")
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

from belief_similarity import _belief_terms, _belief_similarity, _BELIEF_ALERT_THRESHOLD  # noqa: E402
import belief_updates  # noqa: E402
import cognition_writer as cw  # noqa: E402
import claim_provenance  # noqa: E402
import emotion_dynamics as ed  # noqa: E402
import emotion_replay_matrix as s06  # noqa: E402
import expression_plan as xp  # noqa: E402
import goal_attention as ga  # noqa: E402
import invalidation_dag as dag  # noqa: E402
import memory_runtime as mr  # noqa: E402
import self_model as sm  # noqa: E402
import text_tokens as tt  # noqa: E402
from clue_text import excerpt, truncate_clue  # noqa: E402
from context_recall import ContextRecallMixin  # noqa: E402
from daily_context import (  # noqa: E402
    _SLEEP_REPORT,
    _WEATHER_CACHE,
    _env_flag,
    _weather_report,
    detect_today_weather_report,
)
from service_helpers import (  # noqa: E402
    HANDOFF_MAX_CHARS,
    HANDOFF_MAX_TURNS,
    SESSION_COOLDOWN_TURNS,
    SESSION_MAX_INJECT_COUNT,
    SESSION_STATE_MAX_ITEMS,
    SESSION_STATE_MAX_SESSIONS,
    _BELIEF_SCOPE,
    _COMMIT_SCOPE,
    _ClueFragment,
    _EMOTION_SCHEMA,
    _EMOTION_SCHEMA_READY,
    _GATE_SILENCE_EPS,
    _GOAL_SCOPE,
    _INTERNAL_CLUE_ID_RE,
    _INTERNAL_EN_STATUS_RE,
    _LEADING_RECEIPT_RE,
    _NOISE_CONTAINS_MARKERS,
    _NOISE_RECEIPT_ONLY_RE,
    _SHELL_PATTERNS,
    _SYNTHETIC_USER_PREFIXES,
    _TECHNICAL_BELIEF,
    _TOOL_ERROR,
    _TZ_CN,
    _belief_boundary,
    _clean_clue_text,
    _db_file_sig,
    _fmt_date,
    _fmt_ts,
    _handoff_gap,
    _join_clue_fragments,
    _stable_id,
    _tool_query,
    is_internal_assistant_noise,
    is_synthetic_user_shell,
    strip_machine_shell,
)

_VALID_COMMIT_SCOPE = f"{_COMMIT_SCOPE} AND {sm.VALID_COMMITMENT_SQL}"
_VALID_GOAL_SCOPE = f"{_GOAL_SCOPE} AND {sm.VALID_GOAL_SQL}"


class MindService(ContextRecallMixin):
    """独立 SQLite 驱动的 Qingyi-Mind 引擎外观。"""

    def __init__(
        self,
        db_path: str | os.PathLike[str],
        *,
        session_scope: str = "private:default",
        owner_id: str = "owner",
        self_id: str = "assistant",
        assistant_name: str | None = None,
        user_label: str | None = None,
        enable_daily_status: bool | None = None,
        enable_sleep_status: bool | None = None,
    ) -> None:
        self.db_path = str(Path(db_path).resolve())
        self.session_scope = session_scope
        self.owner_id = owner_id
        self.self_id = self_id
        self.assistant_name = (assistant_name or os.environ.get("QINGYI_ASSISTANT_NAME", "助手")).strip() or "助手"
        self.user_label = (user_label or os.environ.get("QINGYI_USER_LABEL", "用户")).strip() or "用户"
        self.enable_daily_status = _env_flag("QINGYI_ENABLE_DAILY_STATUS", False) if enable_daily_status is None else bool(enable_daily_status)
        self.enable_sleep_status = _env_flag("QINGYI_ENABLE_SLEEP_STATUS", False) if enable_sleep_status is None else bool(enable_sleep_status)
        self._continuity_report: dict[str, Any] | None = None
        self._continuity_ok: bool = False
        # 同会话防刷屏冷却状态（仅 worker 内存态，绝不写库）
        self._session_inject_state: dict[str, dict[str, Any]] = {}
        self._handoff_injected_sessions: set[str] = set()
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

    def _vector_upsert_belief(self, belief_id: str) -> bool:
        if not belief_id:
            return False
        try:
            import vector_index

            if vector_index.is_enabled():
                return vector_index.get_index(self.db_path).on_belief_upserted(belief_id)
        except Exception:
            pass
        return False

    def _similar_active_beliefs(self, bid: str, scope: str, indexed: bool) -> list[dict[str, Any]]:
        beliefs = sm.active_belief_texts(scope)
        prop = beliefs.pop(bid, None)
        if not prop or not beliefs:
            return []
        cosines = {}
        if indexed:
            try:
                import vector_index

                cosines = vector_index.get_index(self.db_path).belief_cosines(bid, list(beliefs))
            except Exception:
                pass  # The optional side index must never disable lexical alerts.
        query = _belief_terms(prop)
        hits = []
        for old_id, text in beliefs.items():
            score = _belief_similarity(query, _belief_terms(text), cosines.get(old_id, 0.0))
            if score >= _BELIEF_ALERT_THRESHOLD:
                hits.append({"id": old_id, "proposition": text, "score": round(score, 4)})
        return sorted(hits, key=lambda hit: (-hit["score"], hit["id"]))[:2]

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
        line = f"语气: {v_hint}/{a_hint}/{c_hint}"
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
                    f"SELECT * FROM commitment WHERE status='open' AND {_VALID_COMMIT_SCOPE} ORDER BY created DESC LIMIT 64", (sc,)
                ).fetchall()
            ]
            goals = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM goal WHERE status='active' AND {_VALID_GOAL_SCOPE} ORDER BY created DESC LIMIT 64", (sc,)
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
                c_rows = [dict(r) for r in conn.execute(
                    f"SELECT * FROM commitment WHERE status='open' AND {_VALID_COMMIT_SCOPE} "
                    "ORDER BY created DESC LIMIT 100", (self.session_scope,))]
                g_rows = [dict(r) for r in conn.execute(
                    f"SELECT * FROM goal WHERE status='active' AND {_VALID_GOAL_SCOPE} "
                    "ORDER BY created DESC LIMIT 100", (self.session_scope,))]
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
        prewrite_only: bool = False,
        user_received_at: float | None = None,
        now: float | None = None,
        source: str = "dsh_chat",
    ) -> dict[str, Any]:
        """每轮对话结束后落账：记录事件（单一写入者）+ 推进情绪动力学。"""
        self._bind_env()
        at = time.time() if now is None else float(now)
        sc = session_scope or self.session_scope
        sid = str(session_id or "").strip()
        if sid and not prewrite_only:
            self._handoff_injected_sessions.add(sid)
        clean_user = strip_machine_shell(user_text)
        clean_asst = "" if prewrite_only else strip_machine_shell(assistant_text)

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
                ts=min(at, user_received_at) if user_received_at else at,
                session=sc,
                actor_qq=self.owner_id,
                topic_qq=self.self_id,
                source=source,
                visibility="private",
                payload=user_payload,
                dedupe=f"turn:{tid}:user",
            )
            if not user_eid:
                return {"ok": False, "error": "event_write_failed", "turn_id": tid}
            if prewrite_only:
                # 仅固化用户证据，情绪与窗口向量统一由轮末处理。
                return {"ok": True, "user_event_id": user_eid, "turn_id": tid}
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
            if not asst_eid:
                return {"ok": False, "error": "event_write_failed", "turn_id": tid,
                        "user_event_id": user_eid}

        if user_eid or asst_eid:
            self._vector_upsert_events([user_eid, asst_eid])

        return {
            "ok": True,
            "turn_id": tid,
            "user_event_id": user_eid,
            "assistant_event_id": asst_eid,
            "emotion": emo_res,
        }

    def _belief_source(self, *, scope, event_id, quote, source_text, content,
                       occurred_at, now, note_key, subject_ref="", origin="belief_revision"):
        """Resolve provenance from stored events, never from a caller's source label."""
        eid = str(event_id or "").strip()
        quote = str(quote or "").strip()
        if not eid and quote:
            eid = sm.recent_user_event(scope, self.owner_id, quote, now)
        if not eid:
            # A note preserves the assistant's reasoning and offsets for later editing.
            # It is not a dialogue event and can only replace another unverified note.
            note = str(source_text or "").strip() or quote or content
            eid = sm.record_event(
                "assistant_note", ts=occurred_at, session=scope,
                actor_qq=self.self_id, topic_qq=subject_ref or self.owner_id,
                source=sm.ASSISTANT_INFERENCE, visibility="private",
                payload={"text": note, "speaker": self.self_id, "unverified": True, "origin": origin},
                dedupe=_stable_id("assistant_note", scope, note_key, note),
            )
        if not eid:
            raise sm.BeliefUpdateError("event_write_failed")
        window = sm.source_window([eid], now=now)
        if not window or window[0]["session"] != scope:
            raise sm.BeliefUpdateError("invalid_belief_source")
        row = window[0]
        if claim_provenance.source_reasons(row, now):
            raise sm.BeliefUpdateError("invalid_belief_source")
        if row["kind"] == "assistant_note":
            provenance = sm.ASSISTANT_INFERENCE
        elif row["user_message"] and row["speaker"] == self.owner_id:
            provenance = "user_quote"
        elif row["live_tool"]:
            provenance = "tool_verified"
        else:
            raise sm.BeliefUpdateError("invalid_belief_source")
        original = row["text"]
        evidence = {"event_id": eid, "quote": quote or (content if content in original else original)}
        # A value-only quote must not hide a conflicting assignment in the full event.
        slot = belief_updates.state_slot(content)
        source_slot = belief_updates.state_slot(original)
        if slot and source_slot and slot[:3] != source_slot[:3]:
            raise sm.BeliefUpdateError("unsupported_state_value")
        if not belief_updates.supports_value(
            content, evidence["quote"], partial=evidence["quote"] != original,
            require_value=provenance != sm.ASSISTANT_INFERENCE,
        ):
            raise sm.BeliefUpdateError("unsupported_state_value")
        return window, evidence, provenance

    def commit_belief(
        self,
        proposition: str,
        *,
        quote: str = "",
        supersedes_id: str = "",
        source_event_id: str = "",
        source_text: str = "",
        subject_ref: str = "",
        epistemic_type: str = "reported",
        session_scope: str | None = None,
        source: str = "ali_mind",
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
            return {"ok": False, "error": "empty_proposition", "superseded_ids": []}
        target = str(supersedes_id or "").strip()
        if target and not sm.active_belief_in_scope(target, sc):
            return {"ok": False, "error": "invalid_supersedes_id", "superseded_ids": []}

        try:
            window, evidence, provenance = self._belief_source(
                scope=sc, event_id=source_event_id, quote=quote, source_text=source_text,
                content=prop, occurred_at=occ, now=at, note_key=dedupe_key or subject_ref,
                subject_ref=subject_ref, origin=source,
            )
        except sm.BeliefUpdateError as exc:
            return {"ok": False, "error": str(exc), "superseded_ids": []}
        eid = evidence["event_id"]

        oid = object_id or (_stable_id("belief", sc, subject_ref, prop) if subject_ref
                            else _stable_id("belief", sc, prop))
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
            "evidence": [evidence],
            "subject_ref": subject_ref,
            "source": provenance,
        }
        source_ts = window[0]["occurred_at"]
        update = {"scope": sc, "supersedes_id": target, "occurred_at": min(occ, source_ts)}
        slot = belief_updates.state_slot(prop)
        update["source_slot"] = belief_updates.state_slot(window[0]["text"])
        if slot and isinstance(slot.value, str):
            # Inspect the whole message, so a short literal quote cannot erase a condition.
            update["confirmed"] = (provenance == "user_quote" and
                                   (not subject_ref or subject_ref.isdigit() or subject_ref.startswith("per_")) and
                                   update["source_slot"] == slot)
        elif not slot and not target and belief_updates.mentions_attribute(prop):
            update["needs_review"] = True
        try:
            proj = cw.commit(cand, window, now=at, belief_update=update)
        except sm.BeliefUpdateError as exc:
            return {"ok": False, "error": str(exc), "superseded_ids": []}
        accepted = proj["decision"] == "accept"
        superseded = proj.get("superseded_ids", [])
        similar = []
        if accepted:
            bid = str((proj.get("object_ids") or {}).get("belief") or "")
            if not bid:
                return {"ok": False, "error": "belief_write_failed", "superseded_ids": []}
            try:
                sm.dismiss_matching_claim_candidates(prop, source_session=sc, now=at)
            except sqlite3.Error:
                pass  # The belief write has already committed.
            indexed = self._vector_upsert_belief(bid)
            if proj.get("belief_inserted") and not target and not superseded:
                try:
                    similar = self._similar_active_beliefs(bid, sc, indexed)
                except sqlite3.Error:
                    pass  # The write has already committed.
        return {"ok": accepted, "event_id": eid, "provenance_kind": provenance, "projection": proj,
                "superseded_ids": superseded, "similar_active_beliefs": similar,
                "needs_review": bool(update.get("needs_review")) and not superseded}

    def add_commitment(
        self,
        text: str,
        *,
        due_ts: float | None = None,
        to_qq: str | None = None,
        source_event_id: str = "",
        source_text: str = "",
        session_scope: str | None = None,
        source: str = "ali_commitment",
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
        if eid and (sm.get_event(eid) or {}).get("session") != sc:
            return {"ok": False, "error": "invalid_source_event"}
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

        if not eid:
            return {"ok": False, "error": "event_write_failed"}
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
        if proj["decision"] == "accept" and not (proj.get("object_ids") or {}).get("commitment"):
            return {"ok": False, "error": "commitment_write_failed"}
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
        if eid and (sm.get_event(eid) or {}).get("session") != sc:
            return {"ok": False, "error": "invalid_source_event"}
        if not eid:
            src_txt = str(source_text or content).strip()
            eid = sm.record_event(
                "private_message",
                ts=at,
                session=sc,
                actor_qq=self.self_id,
                topic_qq=self.owner_id,
                source="ali_goal",
                visibility="private",
                payload={"text": src_txt, "speaker": self.self_id},
                dedupe=_stable_id("ev_goal", sc, src_txt),
            )
        if not eid:
            return {"ok": False, "error": "event_write_failed"}
        gid = sm.add_goal(
            content,
            owner_qq=self.owner_id,
            motive=motive,
            origin=origin,
            success=success,
            parent_event=eid,
            ts=at,
        )
        if not gid:
            return {"ok": False, "error": "goal_write_failed", "event_id": eid}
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
        conn = self._conn()
        try:
            c_row = conn.execute(f"SELECT id,text,status FROM commitment WHERE id=? AND {_VALID_COMMIT_SCOPE}",
                                 (tid, sc)).fetchone()
            g_row = conn.execute(f"SELECT id,text,status FROM goal WHERE id=? AND {_VALID_GOAL_SCOPE}",
                                 (tid, sc)).fetchone()
        finally:
            conn.close()
        if c_row is None and g_row is None:
            return {"ok": False, "error": "not_found", "id": tid}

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
            if not eid:
                return {"ok": False, "error": "event_write_failed"}
            ev_ids.append(eid)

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
        quote: str = "",
        source_event_id: str = "",
        source_text: str = "",
        session_scope: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """修订已有信念（旧文本进 belief_revision，绝不覆盖历史）。"""
        self._bind_env()
        at = time.time() if now is None else float(now)
        sc = session_scope or self.session_scope
        belief_id = str(belief_id or "").strip()
        new_text = str(new_text or "").strip()
        reason = str(reason or "").strip()
        if not belief_id or not new_text or not reason:
            return {"ok": False, "error": "missing_revision_fields"}
        if not sm.active_belief_in_scope(belief_id, sc):
            return {"ok": False, "error": "invalid_belief_id"}
        try:
            window, evidence, provenance = self._belief_source(
                scope=sc, event_id=source_event_id, quote=quote, source_text=source_text,
                content=new_text, occurred_at=at, now=at, note_key=belief_id,
            )
        except sm.BeliefUpdateError as exc:
            if str(exc) == "event_write_failed":
                return {"ok": False, "error": str(exc)}
            code = "unsupported_state_value" if str(exc) == "unsupported_state_value" else "invalid_belief_source"
            return {"ok": False, "error": "invalid_revision_source", "reasons": [code]}
        eid = evidence["event_id"]
        bound = claim_provenance.bind_claim(
            {"content": new_text, "evidence": [evidence]}, window, now=at,
        )
        if bound["decision"] != "accepted":
            return {"ok": False, "error": "invalid_revision_source", "reasons": bound["reasons"],
                    "decision": bound["decision"], "missing_modifiers": bound["missing_modifiers"]}
        try:
            rid = sm.revise_belief(
                belief_id, new_text, reason=reason, evidence=[eid], spans=bound["spans"],
                scope=sc, ts=at, source=provenance,
            )
        except sm.BeliefUpdateError as exc:
            return {"ok": False, "error": str(exc)}
        if not rid:
            return {"ok": False, "error": "revision_write_failed"}
        self._vector_upsert_belief(belief_id)
        return {"ok": True, "belief_id": belief_id, "revision_id": rid, "event_id": eid,
                "provenance_kind": provenance}

    def explain_belief(self, belief_id_or_query: str, *, limit: int = 5, session_scope: str | None = None) -> dict[str, Any]:
        """查询某信念的完整因果证据链（修订历史 + 逐字原句 span + 原始事件）。"""
        self._bind_env()
        q = str(belief_id_or_query or "").strip()
        if not q:
            return {"ok": False, "error": "empty_query", "chains": []}

        conn = self._conn()
        try:
            sc = session_scope or self.session_scope
            row = conn.execute(f"SELECT id FROM belief b WHERE id=:bid AND {_BELIEF_SCOPE}",
                               {"bid": q, "sc": sc}).fetchone()
            ids: list[str] = [row["id"]] if row else []
            if not ids and not q.startswith("bel_"):
                # 按分词匹配信念
                terms = sorted(
                    (x for x in tt.tokens(q) if len(x) >= 2),
                    key=lambda x: (-len(x), x),
                )[:16]
                all_rows = conn.execute(
                    f"SELECT id, proposition, last_ts FROM belief b WHERE {_BELIEF_SCOPE} ORDER BY last_ts DESC LIMIT 300",
                    {"sc": sc}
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
                if raw and raw.get("session") == sc:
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
                            "text": str(pl.get("text") or pl.get("ref") or ""),
                            "speaker": pl.get("speaker"),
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
                            "match_kind": s["match_kind"],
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
            if last_t == current_turn:
                return False  # Same-turn prefetch was refreshed before delivery.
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
            # 同根事实各自计数。窗口之间按重叠来源防刷屏，单条原始事件
            # 仍跟随已展示的事实冷却，避免下一轮又逐字复述。
            if not oid.startswith("bel_"):
                for r in roots:
                    cand_keys.update(k for k in root_to_keys.get(r, ())
                                     if not (oid.startswith("vwin:") and k.startswith("bel_")))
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
        fragments: list[_ClueFragment],
    ) -> None:
        sid = str(session_id or "").strip()
        if not sid or not fragments:
            return
        st = self._get_session_state(sid)
        records: dict[str, dict[str, Any]] = st["records"]
        root_to_keys: dict[str, set[str]] = st["root_to_keys"]
        for frag in fragments:
            roots = set(frag.roots)
            ckey = self._canonical_memory_key(frag.oid, roots)
            if not ckey:
                continue
            # 若通过 roots 匹配到了同源旧键，复用该键避免滑窗边界微移绕过计数上限
            existing_key = None
            if ckey in records:
                existing_key = ckey
            elif not frag.oid.startswith("bel_"):
                for r in roots:
                    for old_k in root_to_keys.get(r) or ():
                        if old_k in records and not old_k.startswith("bel_"):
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
            if rec["last_turn"] != current_turn:
                rec["count"] = int(rec.get("count") or 0) + 1
            rec["last_turn"] = current_turn
            rec["roots"].update(roots)
            for r in roots:
                root_to_keys.setdefault(r, set()).add(target_key)

    # ── Ripple 涟漪检索 + 每轮 <心智> 上下文拼装 ────────────────────────

    def recall_for_tool(self, body: str, *, session_scope=None, exclude_ids=()) -> dict[str, Any]:
        query = _tool_query(body)
        result = {"ok": True, "context_text": "", "recall_ids": []}
        if not query:
            return result
        self._bind_env()
        ctx = mr.context_for(session_scope or self.session_scope, query,
                             speaker_id=self.owner_id, budget=40)
        lines = []
        rows = mr.recall_tool_beliefs(ctx, set(exclude_ids))
        for row in rows:
            fact = _clean_clue_text(row["restatement"], max_len=136)
            if not fact or is_synthetic_user_shell(fact):
                continue
            label = {"reported": "对方说过", "looked_up": "查到的资料"}.get(
                row["epistemic_kind"], "推测·未核实")
            fact = fact.replace("<", "＜").replace(">", "＞")
            # Node 对整块另有 700 字节硬上限，避免两条长中文命题被一起丢弃。
            if len(rows) == 2 and len(fact.encode()) > 300:
                fact = truncate_clue(fact, len(fact.encode()[:285].decode(errors="ignore")))
            lines.append(f"- [{label}] " + fact)
            result["recall_ids"].append(row["object_id"])
        if lines:
            result["context_text"] = "<心智联想>\n" + "\n".join(lines) + "\n</心智联想>"
        return result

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
