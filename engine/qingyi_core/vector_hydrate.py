# -*- coding: utf-8 -*-
"""向量召回结果只读回表、安全过滤、IDF 精排与余弦去重 Mixin。"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from typing import Any

import text_tokens as _tt
from clue_text import excerpt, truncate_clue
from self_model import ACTIVE_BELIEF_SQL, HISTORICAL_EVENTS_SQL, belief_epistemic_kind, recent_session_event_ids
from vector_windows import (
    _format_window_for_recall,
    _is_noise_chat_text,
    _is_trivial_filler,
    _strip_display_shells,
    _window_key,
)


class VectorHydrateMixin:
    """凭 ref_ids 回 mind.sqlite（只读）组装并精排召回命中项。"""

    def _hydrate_hits(
        self,
        raw_hits: list[dict[str, Any]],
        *,
        query: str = "",
        is_question: bool = False,
        allowed_scopes: list[str],
        as_of_time: float,
        exclude_session_id: str,
        top_k: int,
        same_session_exclude_recent_turns: int | None = None,
        recovery_terms=(),
        episode_window_seconds: float = 3600.0,
        cosine_dedup_threshold: float = 0.78,
    ) -> list[dict[str, Any]]:
        """凭 ref_ids 回 mind.sqlite（只读）取出真实文本，做安全过滤 + 加权 IDF 精排 + 同场次共振/去重 + 余弦去重。"""
        import vector_index as _vi
        conn = _vi._open_mind_ro(self.mind_db_path)
        if conn is None:
            return []

        want_beliefs: list[str] = []
        want_events: list[str] = []
        for h in raw_hits:
            if h["item_type"] == "belief":
                want_beliefs.extend(h["ref_ids"])
            elif h["item_type"] == "chat_window":
                want_events.extend(h["ref_ids"])

        want_beliefs = list(dict.fromkeys(want_beliefs))
        chat_ids = set(want_events)

        belief_map: dict[str, dict[str, Any]] = {}
        event_map: dict[str, dict[str, Any]] = {}
        retracted_events: set[str] = set()
        historical_events: set[str] = set()
        bel_ev_map: dict[str, list[str]] = {}
        bel_span_map: dict[str, list[dict[str, Any]]] = {}

        try:
            if want_beliefs:
                ph = ",".join("?" for _ in want_beliefs)
                for r in conn.execute(
                    f"SELECT b.* FROM belief b WHERE b.id IN ({ph}) AND {ACTIVE_BELIEF_SQL}",
                    want_beliefs,
                ).fetchall():
                    belief_map[str(r["id"])] = dict(r)
                for r in conn.execute(
                    f"SELECT belief_id, event_id FROM belief_evidence "
                    f"WHERE relation='support' AND belief_id IN ({ph})",
                    want_beliefs,
                ).fetchall():
                    bid = str(r["belief_id"])
                    eid = str(r["event_id"])
                    bel_ev_map.setdefault(bid, []).append(eid)
                    want_events.append(eid)
                for r in conn.execute(
                    f"SELECT * FROM claim_span WHERE belief_id IN ({ph}) ORDER BY event_id, span_start",
                    want_beliefs,
                ).fetchall():
                    bel_span_map.setdefault(str(r["belief_id"]), []).append(dict(r))

            want_events = list(dict.fromkeys(want_events))
            if want_events:
                ph = ",".join("?" for _ in want_events)
                for r in conn.execute(
                    f"SELECT id, kind, ts, session, visibility, source, payload, dedupe, created "
                    f"FROM event WHERE id IN ({ph})",
                    want_events,
                ).fetchall():
                    event_map[str(r["id"])] = dict(r)
                for r in conn.execute(
                    f"SELECT event_id FROM evidence_retraction WHERE event_id IN ({ph})",
                    want_events,
                ).fetchall():
                    retracted_events.add(str(r["event_id"]))
                historical_events.update(r["event_id"] for r in conn.execute(
                    f"SELECT event_id FROM ({HISTORICAL_EVENTS_SQL}) WHERE event_id IN ({ph})",
                    want_events,
                ))
            excluded = recent_session_event_ids(
                conn, (event_map[eid] for eid in chat_ids if eid in event_map),
                exclude_session_id, as_of_time, same_session_exclude_recent_turns, recovery_terms,
            )
        finally:
            conn.close()

        # 第一阶段：校验并构造全部有效候选对象（暂不截断，保留完整原话与向量供精排和去重）
        candidates: list[dict[str, Any]] = []
        seen_object_ids: set[str] = set()

        for h in raw_hits:
            itype = h["item_type"]
            sim = round(float(h["score"]), 4)
            vec = h.get("vec")

            if itype == "belief":
                if not h["ref_ids"]:
                    continue
                bid = h["ref_ids"][0]
                if bid in seen_object_ids:
                    continue
                brow = belief_map.get(bid)
                if not brow:
                    continue
                refs = bel_ev_map.get(bid) or []
                live_refs: list[str] = []
                sessions: list[str] = []
                visibilities: list[str] = []
                for eid in refs:
                    if eid in retracted_events:
                        continue
                    erow = event_map.get(eid)
                    if not erow:
                        continue
                    pl = _vi._parse_payload(erow.get("payload"))
                    if pl.get("synthetic") or pl.get("evidence_origin") == "verification":
                        continue
                    live_refs.append(eid)
                    if erow.get("session"):
                        sessions.append(str(erow["session"]))
                    visibilities.append(str(erow.get("visibility") or "private"))
                if refs and not live_refs:
                    continue
                uniq_sessions = sorted(set(s for s in sessions if s))
                src_sess = uniq_sessions[0] if uniq_sessions else "cognition"
                if allowed_scopes and uniq_sessions:
                    if not all(_vi._scope_matches(s, allowed_scopes) for s in uniq_sessions):
                        continue
                spans = [s for s in (bel_span_map.get(bid) or []) if str(s["event_id"]) in live_refs]
                legacy = bool(brow.get("is_legacy"))
                epistemic = belief_epistemic_kind(brow, spans)
                vis = (
                    "private"
                    if "private" in visibilities or not visibilities
                    else ("group" if "group" in visibilities else "public")
                )
                prop = _strip_display_shells(str(brow.get("proposition") or ""))
                # 已入库核验的 belief 不走聊天英文启发式过滤，仅拦截明确系统合成壳
                if not prop or _tt.is_synthetic_noise_text(prop) or re.match(r"^\[agy\]", prop, re.IGNORECASE):
                    continue
                seen_object_ids.add(bid)
                item = {
                    "object_id": bid,
                    "object_kind": "belief",
                    "store": "cognition",
                    "revision": hashlib.sha1(
                        f"{prop}|{brow.get('last_ts')}".encode("utf-8", "ignore")
                    ).hexdigest()[:14],
                    "restatement": prop,
                    "source_session": src_sess,
                    "source_sessions": uniq_sessions,
                    "visibility": vis,
                    "epistemic_kind": epistemic,
                    "occurred_at": brow.get("first_ts"),
                    "recorded_at": brow.get("last_ts"),
                    "root_source_ids": list(live_refs),
                    "evidence_spans": [
                        {
                            "event_id": s["event_id"],
                            "quote": s["quote"],
                            "span_start": s["span_start"],
                            "span_end": s["span_end"],
                            "source_revision": s["source_revision"],
                            "match_kind": s["match_kind"],
                        }
                        for s in spans
                    ],
                    "legacy": legacy,
                    "validity": "valid" if live_refs else "unknown",
                    "current": True,
                    "scope_basis": "source_event" if uniq_sessions else "archive",
                    "match": {
                        "clues": ["belief", "vector"],
                        "score_parts": {"grounded": float(epistemic != "inferred"), "vector": sim},
                        "vector_score": sim,
                    },
                }
                full_text = prop + " " + " ".join(str(s.get("quote") or "") for s in spans)
                candidates.append(
                    {
                        "sim": sim,
                        "eff": sim,
                        "ts": float(brow.get("first_ts") or brow.get("last_ts") or h.get("ts") or 0.0),
                        "session": src_sess,
                        "kind": "belief",
                        "raw_text": full_text,
                        "txt_l": full_text.lower(),
                        "events": [],
                        "vec": vec,
                        "hit_terms": set(),
                        "item": item,
                    }
                )

            elif itype == "chat_window":
                ref_ids = h["ref_ids"]
                if not ref_ids:
                    continue
                win_events: list[dict[str, Any]] = []
                for eid in ref_ids:
                    if eid in retracted_events or eid in historical_events or eid in excluded:
                        continue
                    erow = event_map.get(eid)
                    if not erow:
                        continue
                    if float(erow.get("ts") or 0.0) > as_of_time + 1.0:
                        continue
                    sess = str(erow.get("session") or "")
                    if allowed_scopes and not _vi._scope_matches(sess, allowed_scopes):
                        continue
                    pl = _vi._parse_payload(erow.get("payload"))
                    if pl.get("synthetic") or pl.get("evidence_origin") == "verification":
                        continue
                    speaker = str(pl.get("speaker") or "")
                    txt = str(pl.get("text") or "").strip()
                    if _is_noise_chat_text(txt, speaker):
                        continue
                    clean_txt = _strip_display_shells(txt)
                    if not clean_txt:
                        continue
                    win_events.append(
                        {
                            "id": eid,
                            "ts": float(erow["ts"]),
                            "created": float(erow.get("created") or erow["ts"]),
                            "session": sess, "session_id": pl.get("session_id"),
                            "kind": erow.get("kind"), "source": erow.get("source"),
                            "visibility": str(erow.get("visibility") or "private"),
                            "speaker": speaker,
                            "text": clean_txt,
                        }
                    )
                if not win_events or len({_window_key(ev) for ev in win_events}) != 1:
                    continue
                win_events.sort(key=lambda x: (x["ts"], x["id"]))
                snippet = _format_window_for_recall(win_events, max_len=200, query=query)
                if not snippet:
                    continue
                oid = (
                    f"event:{win_events[0]['id']}"
                    if len(win_events) == 1
                    else f"vwin:{h['doc_key']}"
                )
                if oid in seen_object_ids:
                    continue
                seen_object_ids.add(oid)
                first_sess = win_events[0]["session"]
                first_vis = win_events[0]["visibility"]
                item = {
                    "object_id": oid,
                    "object_kind": "chat_window",
                    "store": "event",
                    "revision": h["doc_key"],
                    "restatement": snippet,
                    "source_session": first_sess,
                    "source_sessions": sorted({e["session"] for e in win_events}),
                    "visibility": first_vis,
                    "epistemic_kind": "reported",
                    "occurred_at": win_events[-1]["ts"],
                    "recorded_at": win_events[-1]["created"],
                    "root_source_ids": [e["id"] for e in win_events],
                    "evidence_spans": [
                        {
                            "event_id": e["id"],
                            "quote": e["text"],
                            "span_start": 0,
                            "span_end": len(e["text"]),
                            "source_revision": e["id"],
                            "match_kind": "exact",
                        }
                        for e in win_events
                    ],
                    "legacy": False,
                    "validity": "valid",
                    "current": True,
                    "scope_basis": "source_event",
                    "match": {
                        "clues": ["history", "vector"],
                        "score_parts": {"vector": sim},
                        "vector_score": sim,
                    },
                }
                full_text = "\n".join(e["text"] for e in win_events)
                candidates.append(
                    {
                        "sim": sim,
                        "eff": sim,
                        "ts": float(win_events[-1]["ts"]),
                        "session": _window_key(win_events[0]),
                        "kind": "chat_window",
                        "raw_text": full_text,
                        "txt_l": full_text.lower(),
                        "events": win_events,
                        "vec": vec,
                        "hit_terms": set(),
                        "item": item,
                    }
                )

        if not candidates:
            return []

        # 第二阶段：批内加权非重叠区间 IDF 精排（过滤外壳框架词，抬高核心实体权重）+ 元测试问句轻降权
        q_spans: list[tuple[int, int, int, str, float]] = []
        if query:
            clauses = [
                c.strip()
                for c in re.split(r"[\s，,、；;。？！?!]+", str(query).lower())
                if c.strip()
            ]
            for ci, cl in enumerate(clauses):
                for m in re.finditer(r"[a-z0-9]{2,}", cl):
                    q_spans.append((ci, m.start(), m.end(), m.group(0), 1.3))
                for m in re.finditer(r"[\u4e00-\u9fff]{2,}", cl):
                    seg = m.group(0)
                    base = m.start()
                    for pos in range(len(seg) - 1):
                        bg = seg[pos : pos + 2]
                        if _tt._is_frame_noise_term(bg):
                            continue
                        rw = 0.70 if bg in _tt.QUERY_SOFT_INTENT_TERMS else 1.25
                        q_spans.append((ci, base + pos, base + pos + 2, bg, rw))

        idf: dict[str, float] = {}
        if q_spans and len(candidates) >= 8:
            n_cand = len(candidates)
            uniq_terms = sorted({sp[3] for sp in q_spans})
            df = {t: sum(1 for c in candidates if t in c["txt_l"]) for t in uniq_terms}
            max_df = max(2, int(n_cand * 0.40))
            idf = {
                t: math.log((n_cand + 1.0) / (df[t] + 1.0)) + 0.5
                for t in uniq_terms
                if 0 < df[t] <= max_df
            }
            active_clauses = {sp[0] for sp in q_spans if sp[3] in idf}
            n_active_clauses = len(active_clauses)

            for c in candidates:
                txt = c["txt_l"]
                idf_boost = 0.0
                clause_bonus = 0.0
                hit_terms: set[str] = set()
                if idf:
                    hit_spans = [
                        (idf[t] * rw, ci, s, e, t)
                        for (ci, s, e, t, rw) in q_spans
                        if t in idf and t in txt
                    ]
                    if hit_spans:
                        hit_spans.sort(key=lambda x: (-x[0], x[1], x[2]))
                        used: list[tuple[int, int, int]] = []
                        hit_idf = 0.0
                        hit_clauses: set[int] = set()
                        for w, ci, s, e, t in hit_spans:
                            if any(
                                uci == ci and not (e <= us or s >= ue)
                                for (uci, us, ue) in used
                            ):
                                continue
                            used.append((ci, s, e))
                            hit_idf += w
                            hit_clauses.add(ci)
                            hit_terms.add(t)
                        idf_boost = 0.28 * (hit_idf / (hit_idf + 6.0))
                        clause_bonus = (
                            0.08 * (len(hit_clauses) / n_active_clauses)
                            if (n_active_clauses >= 2 and len(hit_clauses) >= 2)
                            else 0.0
                        )
                penalty = 0.0
                if is_question and c["kind"] == "chat_window":
                    if _vi._META_TEST_WINDOW_RE.search(c["raw_text"]):
                        penalty += 0.12
                    elif (
                        _vi._RECALL_QUESTION_WINDOW_RE.search(c["raw_text"])
                        and (c["raw_text"].count("？") + c["raw_text"].count("?")) >= 2
                    ):
                        penalty += 0.05
                c["hit_terms"] = hit_terms
                c["eff"] = c["sim"] + idf_boost + clause_bonus - penalty

        candidates.sort(
            key=lambda c: (-c["eff"], -c["sim"], str(c["item"].get("object_id") or ""))
        )

        # 第三阶段：同场次（60 分钟内 chat_window）聚合 + 场次多维共振 + 互补陈述合并 + 余弦去重
        clusters: list[dict[str, Any]] = []
        for c in candidates:
            placed = False
            if c["kind"] == "chat_window" and episode_window_seconds > 0 and c["ts"] > 0:
                for cl in clusters:
                    if (
                        cl["kind"] == "chat_window"
                        and (not c["session"] or not cl["session"] or c["session"] == cl["session"])
                        and abs(cl["ts"] - c["ts"]) <= episode_window_seconds
                    ):
                        cl["members"].append(c)
                        cl["union_terms"].update(c["hit_terms"])
                        placed = True
                        break
            if not placed:
                clusters.append(
                    {
                        "kind": c["kind"],
                        "session": c["session"],
                        "ts": c["ts"],
                        "best": c,
                        "members": [c],
                        "union_terms": set(c["hit_terms"]),
                    }
                )

        cluster_ranked: list[tuple[float, dict[str, Any], list[dict[str, Any]]]] = []
        for cl in clusters:
            best = cl["best"]
            resonance_bonus = 0.0
            extra_terms = cl["union_terms"] - best["hit_terms"]
            # 当同一场次内另一陈述窗（<=20 分钟内）补全了主窗缺失的查询核心词时，给予共振加分并自然合并关键陈述句
            if (
                extra_terms
                and cl["kind"] == "chat_window"
                and not _vi._META_TEST_WINDOW_RE.search(best["raw_text"])
            ):
                best_comp = None
                for m in cl["members"][1:]:
                    m_extra = m["hit_terms"] & extra_terms
                    if not m_extra:
                        continue
                    if abs(m["ts"] - best["ts"]) > 1200.0:
                        continue
                    if _vi._META_TEST_WINDOW_RE.search(m["raw_text"]):
                        continue
                    has_owner_stmt = any(
                        e["speaker"] == "owner"
                        and not str(e["text"]).rstrip().endswith(("？", "?"))
                        for e in m["events"]
                    )
                    m_score = m["eff"] + (0.05 if has_owner_stmt else 0.0)
                    if best_comp is None or m_score > best_comp[0]:
                        best_comp = (m_score, m, m_extra)
                if best_comp is not None:
                    _, comp_m, m_extra = best_comp
                    extra_idf = sum(idf[t] for t in m_extra if t in idf)
                    resonance_bonus += min(0.09, 0.025 * extra_idf)
                    # 仅在主窗自身未覆盖 >= 2 个核心词时拼入互补关键陈述句，避免挤占已完整主窗的字数
                    if len(best["hit_terms"]) < 2 and comp_m["events"]:
                        picked_ev = None
                        for e in comp_m["events"]:
                            if any(t in e["text"].lower() for t in m_extra):
                                picked_ev = e
                                break
                        if picked_ev is None:
                            picked_ev = comp_m["events"][0]
                        existing_ids = set(best["item"].get("root_source_ids") or ())
                        if picked_ev["id"] not in existing_ids:
                            merged_evs = sorted(
                                [picked_ev, *best["events"][:2]],
                                key=lambda x: (x["ts"], x["id"]),
                            )
                            merged_snip = _format_window_for_recall(merged_evs, max_len=200, query=query)
                            if merged_snip:
                                best["item"]["restatement"] = merged_snip
                                best["item"]["root_source_ids"] = list(
                                    dict.fromkeys(
                                        [picked_ev["id"], *(best["item"].get("root_source_ids") or ())]
                                    )
                                )
                                best["item"]["evidence_spans"] = [
                                    {
                                        "event_id": picked_ev["id"],
                                        "quote": picked_ev["text"],
                                        "span_start": 0,
                                        "span_end": len(picked_ev["text"]),
                                        "source_revision": picked_ev["id"],
                                        "match_kind": "exact",
                                    },
                                    *(best["item"].get("evidence_spans") or []),
                                ]

            if (
                cl["kind"] == "chat_window"
                and len(cl["members"]) >= 3
                and not _vi._META_TEST_WINDOW_RE.search(best["raw_text"])
            ):
                resonance_bonus += min(0.035, 0.012 * math.log(len(cl["members"])))

            final_eff = best["eff"] + resonance_bonus
            best["eff"] = final_eff
            cluster_ranked.append((final_eff, best, cl["members"][1:]))

        cluster_ranked.sort(
            key=lambda x: (-x[0], -x[1]["sim"], str(x[1]["item"].get("object_id") or ""))
        )

        items: list[dict[str, Any]] = []
        kept_vecs: list[Any] = []
        seen_window_events: set[str] = set()
        deferred: list[dict[str, Any]] = []

        for eff, best, rest_members in cluster_ranked:
            deferred.extend(rest_members)
            if len(items) >= top_k:
                continue
            item = best["item"]
            if item.get("object_kind") == "chat_window":
                rids = item.get("root_source_ids") or []
                if any(eid in seen_window_events for eid in rids):
                    deferred.append(best)
                    continue
            vec = best.get("vec")
            if vec is not None and cosine_dedup_threshold > 0 and kept_vecs:
                if any(float(vec @ pv) >= cosine_dedup_threshold for pv in kept_vecs):
                    deferred.append(best)
                    continue
            if item.get("object_kind") == "chat_window":
                seen_window_events.update(item.get("root_source_ids") or ())
            if vec is not None:
                kept_vecs.append(vec)
            item["match"]["vector_score"] = round(min(1.0, float(eff)), 4)
            item["match"]["raw_cosine"] = best["sim"]
            item["match"]["vector_rank"] = len(items) + 1
            items.append(item)

        # 不足 top_k 时从被去重跳过的候选中按分值兜底补齐（仍遵守不共享 event_id 的硬约束）
        if len(items) < top_k and deferred:
            deferred.sort(
                key=lambda c: (-c["eff"], -c["sim"], str(c["item"].get("object_id") or ""))
            )
            used_oids = {str(it.get("object_id") or "") for it in items}
            for cand in deferred:
                if len(items) >= top_k:
                    break
                item = cand["item"]
                oid = str(item.get("object_id") or "")
                if not oid or oid in used_oids:
                    continue
                if item.get("object_kind") == "chat_window":
                    rids = item.get("root_source_ids") or []
                    if any(eid in seen_window_events for eid in rids):
                        continue
                    seen_window_events.update(rids)
                used_oids.add(oid)
                item["match"]["vector_score"] = round(min(1.0, float(cand["eff"])), 4)
                item["match"]["raw_cosine"] = cand["sim"]
                item["match"]["vector_rank"] = len(items) + 1
                items.append(item)

        return items

