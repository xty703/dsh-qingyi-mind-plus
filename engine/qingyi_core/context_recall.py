# -*- coding: utf-8 -*-
"""MindService 检索、跨会话交接与上下文组装 Mixin。"""
from __future__ import annotations

import re
import time
from typing import Any

import memory_runtime as mr
import self_model as sm
import text_tokens as tt
from clue_text import truncate_clue
from daily_context import build_recent_sleep_line, build_today_line
from service_helpers import (
    HANDOFF_MAX_CHARS,
    HANDOFF_MAX_TURNS,
    _ClueFragment,
    _TECHNICAL_BELIEF,
    _belief_boundary,
    _clean_clue_text,
    _fmt_ts,
    _handoff_gap,
    _join_clue_fragments,
    is_synthetic_user_shell,
    strip_machine_shell,
)


class ContextRecallMixin:
    """负责 search_memory、跨会话交接与 prepare_context 拼装。"""

    def search_memory(
        self,
        query: str,
        *,
        session_scope: str | None = None,
        exclude_session_id: str | None = None,
        same_session_exclude_recent_turns: int | None = None,
        budget: int = 5,
        max_chars: int = 1600,
        max_expanded: int = 2,
        now: float | None = None,
        skip_predicate: Any = None,
        recovery_terms=(),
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
            same_session_exclude_recent_turns=same_session_exclude_recent_turns,
            skip_predicate=skip_predicate,
            recovery_terms=recovery_terms,
            allow_abstain=allow_abstain,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "status": result.get("status", "ok"),
            "selected": result.get("selected") or [],
            "seeds": result.get("items") or [],
            "reserved_quote": result.get("reserved_quote"),
            "scenes": result.get("scenes") or [],
            "conflicts": result.get("conflicts") or [],
            "paths": result.get("paths") or [],
            "text": result.get("text") or "",
            "provenance": result.get("provenance") or {},
            "elapsed_ms": elapsed_ms,
        }


    def _today_line(self, scope: str, at: float, received_at: float | None) -> str:
        return build_today_line(self, scope, at, received_at)

    def _recent_sleep_line(self, scope: str, at: float) -> str:
        return build_recent_sleep_line(self, scope, at)

    def _session_handoff(
        self, sid: str, scope: str, now: float, turns: int, *, chars: int, consume_handoff: bool = True
    ) -> str:
        if not sid or sid in self._handoff_injected_sessions:
            return ""
        # 直接调用默认立即占位（包括无历史）；插件预取时由实际回合确认消费。
        if consume_handoff:
            self._handoff_injected_sessions.add(sid)
        if turns <= 0 or chars <= 0:
            return ""

        from vector_index import _is_noise_chat_text

        limit = min(turns, 100)
        messages: list[tuple[float, str, str]] = []
        conn = sm._ro_db()
        if conn is None:
            return ""
        try:
            # 同一快照中先查整个账本（含噪音和撤回记录），再取同范围内的历史原话。
            # 旧版只在 turn_id 或 dedupe 中保留窗口 ID。
            conn.execute("BEGIN")
            existing = conn.execute(
                """SELECT 1 FROM event WHERE kind='private_message' AND (
                    session=:sid OR CASE WHEN json_valid(payload) THEN
                        CASE WHEN trim(coalesce(json_extract(payload,'$.session_id'),'')) <> ''
                             THEN trim(json_extract(payload,'$.session_id'))=:sid
                             ELSE json_extract(payload,'$.turn_id')=:sid
                               OR instr(json_extract(payload,'$.turn_id'), :sid || ':')=1
                               OR instr(dedupe, 'turn:' || :sid || ':')=1
                        END
                    END
                ) ORDER BY rowid DESC LIMIT 1""",
                {"sid": sid},
            ).fetchone()
            if existing:
                return ""

            rows = conn.execute(
                f"""SELECT ts, source, payload FROM event e
                    WHERE kind='private_message' AND session=? AND ts<=?
                      AND e.id NOT IN ({sm.HISTORICAL_EVENTS_SQL})
                      AND NOT EXISTS (SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id)
                    ORDER BY ts DESC, e.rowid DESC""",
                (scope, now),
            )
            for row in rows:
                payload = sm._uj(row["payload"], {})
                if payload.get("synthetic") or payload.get("evidence_origin") == "verification":
                    continue
                # 承诺、目标等也用 private_message 存证，不能冒充对话。
                if not (
                    payload.get("session_id") or payload.get("turn_id")
                    or row["source"] in ("dsh_chat", "history_chat_backfill")
                ):
                    continue
                speaker = str(payload.get("speaker") or "")
                raw = str(payload.get("text") or "")
                text = _clean_clue_text(raw, max_len=None)
                if _is_noise_chat_text(raw, speaker) or _is_noise_chat_text(text, speaker):
                    continue
                stamp = _fmt_ts(row["ts"])
                if not stamp:
                    continue
                who = self.assistant_name if speaker in (self.self_id, "assistant", "self", "agent") else self.user_label
                messages.append((row["ts"], f"- [{stamp}] {who}：", text))
                if len(messages) >= limit:
                    break
        finally:
            conn.close()

        if not messages:
            return ""
        gap = _handoff_gap(now - messages[0][0])
        header = f"【上个窗口刚聊完（距上次对话 {gap}，仅首轮带入）】"
        # 预留全部时间戳与说话人，避免截断最后一条或截掉（后文未载）。
        room = min(chars, 12000) - len(header)
        while messages and room < sum(len(prefix) + 9 for _, prefix, _ in messages):
            messages.pop()
        if not messages:
            return ""
        room -= sum(len(prefix) + 1 for _, prefix, _ in messages)
        cap = min(160, room // len(messages))
        lines = [prefix + truncate_clue(text, cap) for _, prefix, text in reversed(messages)]
        return "\n".join([header, *lines])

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
        handoff_turns: int = HANDOFF_MAX_TURNS,
        handoff_chars: int = HANDOFF_MAX_CHARS,
        user_received_at: float | None = None,
        consume_handoff: bool = True,
        query_hints=None,
        compressed: bool = False,
        request_turn: str | None = None,
        include_emotion: bool = True,
        apply_session_cooldown: bool = True,
        compact_recall: bool = False,
        seen_attention_ids: tuple[str, ...] = (),
        same_session_exclude_recent_turns: int | None = None,
        allow_abstain: bool | None = None,
    ) -> dict[str, Any]:
        """每轮收到用户消息前：涟漪检索 + 承诺注意力 + 情绪表达门 → 紧凑 <心智> 块。

        - 新 session_id 仅首轮带入同范围内最近的对话原话，单独限长，不占常规 max_chars。
          预取可传 consume_handoff=False，直到 record_turn 才在本服务内标记已消费。
        - 传入 session_id 时仅排除同窗口最近的对话原文（默认 30 轮，设为 0 可关闭）。
        - 当传入 session_id 且 apply_session_cooldown=True 时，启用灵枢式同会话防刷屏冷却：
          同一条老记忆在同一会话内最多自动完整注入 2 次，且刚注入后连续 2 轮进入短冷却让出坑位；
        - 当 allow_abstain 为 None 时，自动跟随 apply_session_cooldown：自动每轮注入启用 CRAG 保守低置信拒答门，
          显式调用 mind_recall（apply_session_cooldown=False）或 search_memory 不受此冷却与拒答门限制；
        - compact_recall 供主动检索使用，保留信念 ID 和本轮尚未展示的承诺、目标。
        """
        t0 = time.perf_counter()
        self._bind_env()
        at = time.time() if now is None else float(now)
        sc = session_scope or self.session_scope
        sid = str(session_id or "").strip()
        clean_q = strip_machine_shell(user_text)
        # Hints never enter record_turn, appraisal, evidence or person referents.
        if sid and isinstance(query_hints, (list, tuple)) and not compact_recall:
            hints = [s for s in query_hints[:2] if isinstance(s, str) and
                     re.fullmatch(r'[\w-]{2,40}', s) and s.lower() not in tt._GENERIC_NAMES]
            if hints:
                clean_q = " ".join([clean_q, *dict.fromkeys(hints)])
        recovery = tt.recovery_terms(clean_q) if compressed and sid and not compact_recall else ()
        focus = tuple(tt.display_terms(clean_q))
        handoff = "" if compact_recall else self._session_handoff(
            sid, sc, at, handoff_turns, chars=handoff_chars, consume_handoff=consume_handoff)
        if compact_recall:
            apply_session_cooldown = False

        use_cooldown = bool(apply_session_cooldown and sid and recall_budget > 0)
        use_abstain = bool(apply_session_cooldown) if allow_abstain is None else bool(allow_abstain)
        current_turn = 0
        skip_pred = None
        if use_cooldown:
            st = self._get_session_state(sid)
            if not request_turn or request_turn != st.get("request_turn"):
                st["turn_seq"] = int(st.get("turn_seq") or 0) + 1
                st["request_turn"] = request_turn
            current_turn = st["turn_seq"]
            blocked = self._build_session_cooldown_predicate(sid, current_turn)
            if blocked:
                def skip_pred(item):
                    if recovery and tt.recovery_match(item.get("restatement"), recovery):
                        return False
                    return blocked(item)

        # 1. Ripple 涟漪检索（拉 2 倍上限 8 条以对齐 R06 MAX_SCENES=8，防止高分种子被场景上限按字母序截断）
        fetch_budget = min(max(recall_budget * 2, 6), 8) if recall_budget > 0 else 0
        recall_res = (
            self.search_memory(
                clean_q,
                session_scope=sc,
                exclude_session_id=sid or None,
                same_session_exclude_recent_turns=same_session_exclude_recent_turns,
                budget=fetch_budget,
                max_chars=2400,
                max_expanded=0,
                now=at,
                skip_predicate=skip_pred,
                recovery_terms=recovery,
                allow_abstain=use_abstain,
            )
            if fetch_budget > 0
            else {"selected": []}
        )

        # 2. 承诺与目标注意力（goal_attention）
        attn_res = self.list_attention(now=at, scope=sc, max_entries=attention_budget)

        # 3. 情绪动力学衰减 + 表达门
        emo_res = self.emotion_status(now=at) if include_emotion and not compact_recall else None

        sections: list[str] = []
        today = "" if compact_recall else self._today_line(sc, at, user_received_at)
        if today and len(today) <= max_chars:
            sections.append(today)
        sleep = "" if compact_recall else self._recent_sleep_line(sc, at)
        if sleep and len(sleep) + sum(len(s) + 1 for s in sections) <= max_chars:
            sections.append(sleep)

        # 3a. 情绪表达门（极简一行，基线附近静默）
        if emo_res and (emo_res.get("gate") or {}).get("active"):
            sections.append(emo_res["gate"]["line"])

        # 先为承诺和目标预留预算，渲染时把相关线索插在它们之前。
        clue_index = len(sections)
        attn_entries = (attn_res.get("entries") or [])[:attention_budget]
        if compact_recall and seen_attention_ids:
            attn_entries = [e for e in attn_entries if e.get("object_id") not in seen_attention_ids]
        if attn_entries:
            urgency_zh = {
                "overdue": "已超期",
                "due_soon": "快到期",
                "open": "记着",
                "active": "想做",
                "goal": "想做",
            }
            a_lines = ["【记着的事】"]
            tasks = []
            for e in attn_entries:
                tag = urgency_zh.get(e.get("urgency") or "open", "记着")
                due_ts = e.get("due_ts")
                if due_ts is None:
                    due_ts = e.get("deadline")
                deadline = _fmt_ts(due_ts)
                due = f" (截止 {deadline})" if deadline else ""
                text_body = str(e.get("text") or "")[:60]
                oid = str(e.get("object_id") or "")
                tasks.append((f"- [{tag}][{oid}] ", text_body, due))
            # 紧预算下先缩短长任务正文，保留可操作的 ID、截止时间和首条线索。
            reserve = 56 if recall_budget > 0 and recall_res.get("selected") else 0
            room = max_chars - sum(len(s) + 1 for s in sections) - len(a_lines[0]) - reserve
            room -= sum(len(prefix) + len(due) + 1 for prefix, _, due in tasks)
            total_text = sum(len(body) for _, body, _ in tasks)
            for i, (prefix, body, due) in enumerate(tasks):
                cap = 60 if total_text <= room else max(16, room // (len(tasks) - i))
                total_text -= len(body)
                shown = truncate_clue(body, cap)
                a_lines.append(prefix + shown + due)
                room -= len(shown)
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
                "inferred": "未核实",
            }
            # 预先查出命中 belief 对应的支撑 event_id，避免同一条记忆以 belief + event 重复占坑
            bel_ids = {it["id"] for it in raw_selected if str(it.get("id") or "").startswith("bel_")}
            technical = {
                it["id"] for it in raw_selected
                if it.get("id") in bel_ids and _TECHNICAL_BELIEF.search(str(it.get("text") or ""))
            }
            bel_to_evs: dict[str, set[str]] = {}
            assistant_notes: set[str] = set()
            missing_reason = technical.copy()
            if bel_ids:
                conn = self._conn()
                try:
                    placeholders = ",".join("?" for _ in bel_ids)
                    # 一次批查；日常线索不查修订表。只认当前结论的修订理由。
                    has_reason = "0"
                    if technical:
                        tech_params = ",".join("?" for _ in technical)
                        has_reason = f"""(b.id, b.proposition) IN (
                            SELECT belief_id, new_text FROM belief_revision
                            WHERE belief_id IN ({tech_params}) AND trim(reason) <> ''
                        )"""
                    for r in conn.execute(
                        f"""SELECT b.id, b.source, be.event_id, {has_reason} AS has_reason,
                                   (b.is_legacy=0 AND b.source <> 'assistant_inference'
                                    AND EXISTS (SELECT 1 FROM claim_span cs
                                      JOIN event e ON e.id=cs.event_id
                                      WHERE cs.belief_id=b.id AND cs.event_id=be.event_id
                                        AND trim(cs.quote) <> '' AND e.kind <> 'assistant_note'
                                        AND CASE WHEN json_valid(e.payload) THEN
                                          instr(coalesce(nullif(json_extract(e.payload,'$.text'),''),
                                                         json_extract(e.payload,'$.ref')),cs.quote)>0 END
                                        AND NOT EXISTS (SELECT 1 FROM evidence_retraction r
                                                        WHERE r.event_id=e.id))) AS has_context
                            FROM belief b LEFT JOIN belief_evidence be
                              ON be.belief_id=b.id AND be.relation='support'
                            WHERE b.id IN ({placeholders})""",
                        [*technical, *bel_ids],
                    ):
                        bid = r["id"]
                        if r["event_id"]:
                            bel_to_evs.setdefault(bid, set()).add(r["event_id"])
                        if r["source"] == sm.ASSISTANT_INFERENCE:
                            assistant_notes.add(bid)
                        if r["has_reason"] or r["has_context"]:
                            missing_reason.discard(bid)
                finally:
                    conn.close()

            # 场景归组可能打乱顺序，恢复种子名次，未排名条目沿用原序。
            seed_rank: dict[str, int] = {}
            for s_idx, s_item in enumerate(recall_res.get("seeds") or []):
                soid = str(s_item.get("object_id") or "")
                if soid and soid not in seed_rank:
                    seed_rank[soid] = s_idx

            ordered = sorted(raw_selected, key=lambda it: seed_rank.get(it.get("id"), 10_000))

            def _dedup_core(s: str) -> str:
                t = re.sub(r"^(?:\[[^\]]+\]\s*|【[^】]+】\s*|#+\s*)+", "", s)
                return re.sub(r"\s+", "", t)

            covered_evs: set[str] = set()
            seen_cores: list[str] = []
            seen_chat_episodes: list[tuple[str, float]] = []
            deferred_same_episode: list[tuple[_ClueFragment, float | None]] = []

            for item in ordered:
                oid = str(item.get("id") or "")
                if oid.startswith("event:") and oid[6:] in covered_evs:
                    continue
                raw_txt = str(item.get("text") or "")
                if is_synthetic_user_shell(raw_txt):
                    continue
                clue_cap = 210 if oid.startswith("vwin:") else 160
                txt = _clean_clue_text(raw_txt, max_len=None)
                if not txt or is_synthetic_user_shell(strip_machine_shell(txt)):
                    continue
                core = _dedup_core(txt[:clue_cap])
                probe = core[:40]
                if not probe or any(probe in prev or prev[:40] in core for prev in seen_cores):
                    continue

                item_roots: set[str] = {
                    str(r).strip()
                    for r in (item.get("root_source_ids") or [])
                    if str(r).strip()
                }
                k = kind_zh.get(item.get("kind") or "", "线索")
                suffix = ""
                if oid.startswith("bel_"):
                    # 两路检索的根事件已剔除撤回、合成及失效来源；助手笔记的自引 span 不是实据。
                    if oid in assistant_notes:
                        k = f"{self.assistant_name}推测·未核实"
                    has_source = bool(item_roots) and oid not in assistant_notes
                    suffix = _belief_boundary(has_source, oid in missing_reason)
                    item_roots.update(bel_to_evs.get(oid) or ())
                elif oid.startswith("event:") and oid[6:]:
                    item_roots.add(oid[6:])
                fragment = _ClueFragment(txt, k, suffix, clue_cap, oid if compact_recall and oid in bel_ids else "",
                                         focus, oid, frozenset(item_roots))

                # 合并同根源片段（优先并入最近的同根组，不重复占预算坑位）
                merged_target: dict[str, Any] | None = None
                if item_roots:
                    for grp in reversed(clue_groups):
                        if grp["roots"] & item_roots:
                            merged_target = grp
                            break

                if merged_target is not None:
                    seen_cores.append(core)
                    merged_target["fragments"].append(fragment)
                    merged_target["roots"].update(item_roots)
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
                        deferred_same_episode.append((fragment, float(occ_ts)))
                        continue
                    seen_chat_episodes.append((src_sess, float(occ_ts)))

                seen_cores.append(core)
                if oid.startswith("bel_"):
                    covered_evs.update(bel_to_evs.get(oid) or ())
                elif oid.startswith("event:"):
                    covered_evs.add(oid[6:])
                grp_ts = float(occ_ts) if (is_chat and isinstance(occ_ts, (int, float)) and not isinstance(occ_ts, bool) and occ_ts > 0) else None
                clue_groups.append(
                    {
                        "roots": item_roots,
                        "fragments": [fragment],
                        "ts": grp_ts,
                    }
                )

            # 若去重后仍不足 recall_budget，放宽同场次限制顺位兜底补齐
            if len(clue_groups) < recall_budget and deferred_same_episode:
                for fragment, frag_ts in deferred_same_episode:
                    if len(clue_groups) >= recall_budget:
                        break
                    if any(grp["roots"] & fragment.roots for grp in clue_groups):
                        continue
                    clue_groups.append({"roots": set(fragment.roots), "fragments": [fragment], "ts": frag_ts})

            # Reserve at most one slot, after normal ranking and episode dedup.
            reserve_id = recall_res.get("reserved_quote")
            quote = next((it for it in raw_selected if it.get("id") == reserve_id), None)
            if quote and not compact_recall:
                eid = reserve_id[6:]
                body = _clean_clue_text(quote["text"], max_len=None)
                if body and not is_synthetic_user_shell(body):
                    frag = _ClueFragment(body, "记过", terms=focus, oid=reserve_id, roots=frozenset({eid}))
                    q_ts = quote.get("occurred_at")
                    q_ts_val = float(q_ts) if isinstance(q_ts, (int, float)) and not isinstance(q_ts, bool) and q_ts > 0 else None
                    existing = next((g for g in clue_groups if eid in g["roots"]), None)
                    if existing:
                        if body not in _join_clue_fragments(existing["fragments"]):
                            existing["fragments"] = [frag] + [
                                f for f in existing["fragments"] if f.oid != reserve_id]
                    else:
                        clue_groups[recall_budget-1:] = [{"roots": {eid}, "fragments": [frag], "ts": q_ts_val}]

            # 选定最终入选的线索组后，将带时间戳的历史对话片段按时间正序排列，方便模型读出先后演进
            timed_pos = [idx for idx, grp in enumerate(clue_groups) if grp.get("ts")]
            if len(timed_pos) > 1:
                timed_sorted = sorted(
                    ((clue_groups[idx]["ts"], idx, clue_groups[idx]) for idx in timed_pos),
                    key=lambda x: (x[0], x[1]),
                )
                for pos, (_, _, grp) in zip(timed_pos, timed_sorted):
                    clue_groups[pos] = grp

            m_lines = ["【相关记忆线索】"]
            remaining = max_chars - sum(len(s) + 1 for s in sections) - len(m_lines[0])
            emitted: list[_ClueFragment] = []
            for grp in clue_groups:
                prefix = "- " + grp["fragments"][0].label
                budget = min(220, remaining - len(prefix) - 1)
                rendered_clue = _join_clue_fragments(grp["fragments"], max_len=budget, emitted=emitted)
                if not rendered_clue:
                    continue
                m_lines.append(prefix + rendered_clue)
                remaining -= len(m_lines[-1]) + 1
                shown_recall += 1
            if len(m_lines) > 1:
                boundary_note = "（核对：明确改口按最新；前后矛盾未说明时并列原话不擅定；助手推测不算确认）"
                if (
                    not compact_recall
                    and max_chars >= 300
                    and (shown_recall >= 2 or mr.is_progression_or_conflict_query(clean_q))
                    and remaining >= len(boundary_note) + 1
                ):
                    m_lines.append(boundary_note)
                sections.insert(clue_index, "\n".join(m_lines))
            recall_audit_ids = list(dict.fromkeys(f.oid for f in emitted if f.oid))
            if use_cooldown and emitted:
                self._record_session_injections(sid, current_turn, emitted)
        else:
            recall_audit_ids = []

        context_text = ""
        if sections or handoff:
            body = "\n".join(sections)
            if len(body) > max_chars:
                if max_chars >= 4:
                    body = body[: max_chars - 3].rstrip() + "..."
                else:
                    body = body[: max(0, max_chars)]
            # 首轮续接有独立预算，不挤占常规线索或被 max_chars 二次硬截。
            if handoff:
                body = body + "\n" + handoff if body else handoff
            context_text = body if compact_recall else f"<心智>\n{body}\n</心智>"

        abstain_meta = ((recall_res.get("provenance") or {}).get("abstain") or {}) if isinstance(recall_res, dict) else {}
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "context_text": context_text,
            **({"session_handoff": handoff} if handoff else {}),
            "recall_count": shown_recall,
            "recall_ids": recall_audit_ids,
            "abstained": bool(abstain_meta.get("abstained", False)),
            "abstain_reason": abstain_meta.get("reason") or "",
            "attention_count": len(attn_entries),
            "attention_ids": [e["object_id"] for e in attn_entries if e.get("object_id")
                              and f'[{e["object_id"]}]' in context_text],
            "emotion_gate": (emo_res or {}).get("gate"),
            "emotion_state": (emo_res or {}).get("state"),
            "elapsed_ms": elapsed_ms,
        }

