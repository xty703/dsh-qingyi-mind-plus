# -*- coding: utf-8 -*-
"""清漪 · 只读可视化面板后端（升级版，向下兼容原 viewer/readonly_viewer.py 全部接口）。

安全红线：
1. 仅监听本机回环 127.0.0.1，校验 Host 头，仅接受只读 GET 请求。
2. 连接 SQLite 严格使用只读 URI（?mode=ro）+ PRAGMA query_only = ON，绝不写库、不触发 WAL 写入。
3. 内置完全脱敏的演示模式（?mode=demo），与本地只读模式（?mode=live）一键切换。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import demo_data  # noqa: E402

# 优先从插件同级 engine/qingyi_core 加载规则模块；独立预览时回退只读导入现役引擎或纯标准库实现
_CORE_CANDIDATES = [
    HERE.parent / "engine" / "qingyi_core",
]
for _cand in _CORE_CANDIDATES:
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

try:
    import claim_conflicts as rules  # type: ignore
    from belief_similarity import _belief_terms, _belief_similarity  # type: ignore
    _HAS_CORE_RULES = True
except Exception:
    rules = None
    _HAS_CORE_RULES = False

    def _belief_terms(text: str) -> set[str]:
        return demo_data._tokenize_zh(text)

    def _belief_similarity(a: set[str], b: set[str], _bonus: float = 0.0) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)


_TZ_CN = timezone(timedelta(hours=8))


def open_readonly(db_path: str | Path) -> sqlite3.Connection:
    """严格只读方式打开 SQLite，杜绝任何写入副作用。"""
    p = Path(db_path).resolve()
    uri = p.as_uri()
    conn = sqlite3.connect(f"{uri}?mode=ro", uri=True, timeout=5.0)
    conn.execute("PRAGMA query_only = ON")
    conn.row_factory = sqlite3.Row
    return conn


def rows(conn: sqlite3.Connection, sql: str, **params) -> list[dict]:
    return [dict(r) for r in conn.execute(sql, params)]


def _beliefs_sql(conn: sqlite3.Connection) -> str:
    """根据表结构兼容完整库与最小测试库。"""
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    cols = {r[1] for r in conn.execute("PRAGMA table_info(belief)")} if "belief" in tables else set()
    conf_expr = "b.confidence" if "confidence" in cols else "1.0 AS confidence"
    rev_expr = (
        "(SELECT count(*) FROM belief_revision br WHERE br.belief_id=b.id) revision_count"
        if "belief_revision" in tables
        else "0 AS revision_count"
    )
    return f"""
WITH scoped AS (
 SELECT b.id,b.proposition,b.subject_qq,b.source,{conf_expr},b.first_ts,b.last_ts,
        min(CASE WHEN be.relation='support' THEN be.event_id END) root_event_id,
        {rev_expr},
        CASE WHEN b.status!='active' THEN b.status
             WHEN max(r.event_id IS NOT NULL) OR
                  EXISTS(SELECT 1 FROM cognition_invalidation i WHERE i.kind='belief' AND i.object_id=b.id) OR
                  EXISTS(SELECT 1 FROM object_validity_state v WHERE v.object_id=b.id
                         AND v.status IN ('invalidated','superseded')) THEN 'invalidated'
             ELSE 'active' END status
 FROM belief b JOIN belief_evidence be ON be.belief_id=b.id
 LEFT JOIN event e ON e.id=be.event_id
 LEFT JOIN evidence_retraction r ON r.event_id=e.id
 GROUP BY b.id
 HAVING min(e.session IS :scope AND e.visibility IS 'private') AND max(be.relation='support')
)
SELECT * FROM scoped
"""


DIARY_SHELL_RE = re.compile(
    r"^(?:\[\d{4}-\d{2}-\d{2}[^\]]*\]\s*)+"
    r"|^(?:\d{2}-\d{2}\s*(?:凌晨|早|晚|夜|深夜|待办)\s*[：:]\s*)"
)
DIARY_TAG_RE = re.compile(
    r"^(?:手记|我看过的|热层|交接单|抽屉\\[^\s：:]+|还悬着的事|偷跑|今日记住的|今天记住的|今天的事|欠着什么|深夜补记)\s*[：:]\s*"
)


def _strip_diary_shell(text: str) -> str:
    s = str(text or "").strip()
    for _ in range(3):
        nxt = DIARY_SHELL_RE.sub("", s).strip()
        nxt = DIARY_TAG_RE.sub("", nxt).strip()
        if nxt == s:
            break
        s = nxt
    return s or str(text or "")


def _source_bucket(source: str) -> tuple[str, str]:
    s = (source or "").strip()
    if s == "user_quote":
        return ("user_quote", "用户原话")
    if s in ("tool_verified", "ali_tool"):
        return ("tool_verified", "工具验证")
    if s == "assistant_inference":
        return ("assistant_inference", "未核实推测")
    if s.startswith("diary:") or s.startswith("handnote:") or s.startswith("archive") or s.startswith("md_merge:"):
        return ("archive_import", "日记与归档导入")
    return ("other", "其他来源")


def _is_truthy_param(val: str | None) -> bool:
    return str(val or "").strip().lower() in ("1", "true", "yes")


def memories(conn: sqlite3.Connection, scope: str, args: dict) -> list[dict]:
    status = args.get("status", "active")
    filters = {
        "active": "status='active'",
        "old": "status!='active'",
        "all": "1",
        "inference": "status='active' AND source='assistant_inference'",
    }
    if status not in filters:
        raise ValueError("invalid status")
    revised_clause = " AND revision_count > 0" if _is_truthy_param(args.get("revised_only")) else ""
    sql = _beliefs_sql(conn) + " WHERE " + filters[status] + revised_clause + """
        AND instr(lower(proposition||' '||COALESCE(subject_qq,'')||' '||id||' '||COALESCE(source,'')),lower(:q))>0
        ORDER BY last_ts DESC, first_ts DESC, id"""
    return rows(conn, sql, scope=scope, q=args.get("q", "").strip())


def _normalize_event_role(speaker: str | None, kind: str | None) -> str:
    sp = (speaker or "").strip().lower()
    if sp in ("ali", "assistant", "ai", "bot", "qingyi"):
        return "assistant"
    if sp in ("owner", "user", "human"):
        return "user"
    if (kind or "").strip().lower() == "assistant_note":
        return "assistant"
    return "user"


def events_list(conn: sqlite3.Connection, scope: str, args: dict) -> dict:
    q = (args.get("q") or "").strip()
    limit = max(1, min(int(args.get("limit", 50)), 200))
    offset = max(0, int(args.get("offset", 0)))

    where = (
        "e.session = :scope AND e.visibility = 'private' "
        "AND NOT EXISTS(SELECT 1 FROM evidence_retraction r WHERE r.event_id = e.id)"
    )
    params: dict = {"scope": scope, "limit": limit, "offset": offset}
    if q:
        where += (
            " AND instr(lower("
            "COALESCE(json_extract(e.payload, '$.text'), '') || ' ' || "
            "COALESCE(json_extract(e.payload, '$.speaker'), '') || ' ' || "
            "e.id"
            "), lower(:q)) > 0"
        )
        params["q"] = q

    total = conn.execute(f"SELECT count(*) FROM event e WHERE {where}", params).fetchone()[0]
    raw_rows = rows(
        conn,
        f"""
        SELECT e.id, e.kind, e.ts, e.source,
               json_extract(e.payload, '$.speaker') AS speaker,
               json_extract(e.payload, '$.text') AS text
        FROM event e
        WHERE {where}
        ORDER BY e.ts DESC, e.id DESC
        LIMIT :limit OFFSET :offset
        """,
        **params,
    )
    items = []
    for r in raw_rows:
        text = r.get("text")
        if text is None:
            text = ""
        speaker = r.get("speaker") or ""
        role = _normalize_event_role(speaker, r.get("kind"))
        items.append({
            "id": r["id"],
            "role": role,
            "speaker": speaker or ("助手" if role == "assistant" else "用户"),
            "ts": r["ts"],
            "text": str(text),
            "source": r.get("source") or "",
            "kind": r.get("kind") or "",
        })
    return {
        "mode": "live",
        "items": items,
        "total": int(total),
        "limit": limit,
        "offset": offset,
        "has_more": offset + len(items) < int(total),
    }


def detail(conn: sqlite3.Connection, scope: str, args: dict) -> dict | None:
    bid = args.get("id", "")
    row = conn.execute(_beliefs_sql(conn) + " WHERE id=:bid", dict(scope=scope, bid=bid)).fetchone()
    if not row:
        return None
    spans = rows(conn, """
        SELECT cs.event_id,cs.quote,cs.span_start,cs.span_end,cs.match_kind,cs.ts,
               be.relation,e.source,json_extract(e.payload,'$.speaker') speaker
        FROM claim_span cs JOIN event e ON cs.event_id=e.id
        JOIN belief_evidence be ON be.belief_id=cs.belief_id AND be.event_id=cs.event_id
        WHERE cs.belief_id=:bid AND e.session=:scope AND e.visibility='private'
        AND NOT EXISTS(SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id)
        ORDER BY cs.ts,cs.span_start""", bid=bid, scope=scope)
    revisions = rows(conn, """
        SELECT id,old_text,new_text,reason,ts FROM belief_revision br WHERE belief_id=:bid
        AND NOT EXISTS(SELECT 1 FROM json_each(br.event_ids) j LEFT JOIN event e ON e.id=j.value
                       LEFT JOIN evidence_retraction r ON r.event_id=e.id
                       WHERE e.session IS NOT :scope OR e.visibility!='private' OR r.event_id IS NOT NULL)
        ORDER BY ts,rowid""", bid=bid, scope=scope)
    return {"belief": dict(row), "claim_span": spans, "belief_revision": revisions}


def tasks(conn: sqlite3.Connection, scope: str, args: dict) -> list[dict]:
    return rows(conn, """
        SELECT * FROM (
          SELECT 'commitment' kind,c.id,c.text,c.status,c.due_ts,c.created FROM commitment c
          WHERE json_array_length(c.event_ids)>0 AND NOT EXISTS (
            SELECT 1 FROM json_each(c.event_ids) j LEFT JOIN event e ON j.value=e.id
            LEFT JOIN evidence_retraction r ON r.event_id=e.id
            WHERE e.session IS NOT :scope OR e.visibility!='private' OR r.event_id IS NOT NULL)
          UNION ALL
          SELECT 'goal',g.id,g.text,g.status,NULL,g.created FROM goal g
          JOIN event e ON e.id=g.parent_event
          WHERE e.session=:scope AND e.visibility='private'
          AND NOT EXISTS(SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id)
        ) WHERE (:all OR status IN ('open','active'))
        ORDER BY status NOT IN ('open','active'),due_ts IS NULL,due_ts,created DESC,id
        """, scope=scope, all=args.get("status") == "all")


def commitments_board(conn: sqlite3.Connection, scope: str, args: dict) -> dict:
    all_items = tasks(conn, scope, {"status": "all"})
    in_progress, completed, archived = [], [], []
    for item in all_items:
        st = item["status"]
        if st in ("open", "active"):
            in_progress.append(item)
        elif st in ("done", "kept", "completed"):
            completed.append(item)
        else:
            archived.append(item)
    return {
        "in_progress": in_progress,
        "completed": completed,
        "archived": archived,
        "counts": {
            "in_progress": len(in_progress),
            "completed": len(completed),
            "archived": len(archived),
            "total": len(all_items),
        },
    }


def conflicts(conn: sqlite3.Connection, scope: str, args: dict) -> list[dict]:
    active = rows(conn, _beliefs_sql(conn) + " WHERE status='active' ORDER BY first_ts,id", scope=scope)
    pairs = {}
    terms = {}
    postings = defaultdict(list)
    for b in active:
        body = _strip_diary_shell(b["proposition"])
        prefix = re.match(r"^(用户|老公|我|他|她)?(?=不?喜欢|讨厌|住在|正在)", body)
        b["value"] = body[prefix.end():] if prefix else body
        if prefix and not b["subject_qq"]:
            b["subject_ref"] = "待核:" + (prefix.group(1) or "未知")
        terms[b["id"]] = _belief_terms(body)

    def add(a, b, method, reason):
        if (a["first_ts"], a["id"]) > (b["first_ts"], b["id"]):
            a, b = b, a
        pair = pairs.setdefault((a["id"], b["id"]), {"left": a, "right": b})
        pair[method] = reason

    if _HAS_CORE_RULES and rules is not None:
        classified = [b for b in active if rules.candidate_key(b)[1] != rules.UNCLASSIFIED]
        for a, b in rules.collect_conflict_pairs(classified):
            verdict = rules.adjudicate_pair(a, b)
            if verdict["verdict"] in ("contradiction", "disputed"):
                add(a, b, "rule", verdict["reason_code"])

    for b in active:
        features = terms[b["id"]]
        seen = set()
        for word in features:
            bucket = postings[b.get("subject_ref") or b["subject_qq"], word]
            for a in bucket:
                if a["id"] in seen:
                    continue
                seen.add(a["id"])
                score = _belief_similarity(features, terms[a["id"]], 0.0)
                if score >= 0.6:
                    add(a, b, "similarity", round(score, 3))
            bucket.append(b)
    return sorted(pairs.values(), key=lambda p: ("rule" not in p, -p.get("similarity", 0)))


def drafts(conn: sqlite3.Connection, scope: str, args: dict) -> list[dict]:
    groups = {}
    for item in rows(conn, """
        SELECT id,restatement,kind,subject_ref,decision,reasons,evidence,created
        FROM claim_candidate c WHERE state='pending_review' AND source_session=:scope
          AND visibility='private' AND NOT EXISTS (
            SELECT 1 FROM json_each(NULLIF(trim(c.evidence, char(9,10,13,32)), '')) j
            LEFT JOIN event e ON e.id=json_extract(j.value,'$.event_id')
            LEFT JOIN evidence_retraction r ON r.event_id=e.id
            WHERE (e.id IS NOT NULL AND (e.session!=:scope OR e.visibility!='private'))
               OR r.event_id IS NOT NULL)
        ORDER BY created DESC,id""", scope=scope):
        text = unicodedata.normalize("NFKC", item["restatement"]).casefold().strip()
        key = (
            item["subject_ref"],
            item["kind"],
            item["decision"],
            re.sub(r"\s+", "", text).rstrip("。！!，,"),
        )
        for field in ("reasons", "evidence"):
            value = json.loads((item[field] or "").strip() or "[]")
            item[field] = value if isinstance(value, list) else []
        group = groups.setdefault(key, {"title": item["restatement"], "items": []})
        group["items"].append(item)
    return sorted(groups.values(), key=lambda g: -len(g["items"]))


def _read_vector_stats(db_path: Path | None) -> dict:
    if not db_path:
        return {"beliefs": 0, "windows": 0, "dim": 0, "ready": False}
    vec_path = db_path.parent / "vectors.sqlite"
    if not vec_path.is_file():
        return {"beliefs": 0, "windows": 0, "dim": 0, "ready": False}
    try:
        with closing(open_readonly(vec_path)) as vconn:
            stats = {"beliefs": 0, "windows": 0, "dim": 0, "ready": True}
            for row in vconn.execute("SELECT item_type, count(*) cnt, max(dim) d FROM vec_items GROUP BY item_type"):
                if row["item_type"] == "belief":
                    stats["beliefs"] = int(row["cnt"])
                elif row["item_type"] == "chat_window":
                    stats["windows"] = int(row["cnt"])
                if row["d"]:
                    stats["dim"] = max(stats["dim"], int(row["d"]))
            return stats
    except (sqlite3.Error, OSError):
        return {"beliefs": 0, "windows": 0, "dim": 0, "ready": False}


def overview(conn: sqlite3.Connection, scope: str, db_path: Path | None) -> dict:
    all_beliefs = rows(conn, _beliefs_sql(conn), scope=scope)
    active_beliefs = [b for b in all_beliefs if b["status"] == "active"]
    superseded_beliefs = [b for b in all_beliefs if b["status"] != "active"]

    rev_count = conn.execute("""
        SELECT count(*) FROM belief_revision br
        WHERE EXISTS(
            SELECT 1 FROM belief_evidence be JOIN event e ON e.id=be.event_id
            WHERE be.belief_id=br.belief_id AND e.session=:scope AND e.visibility='private'
        )
    """, {"scope": scope}).fetchone()[0]

    task_items = tasks(conn, scope, {"status": "all"})
    open_cmt = sum(1 for t in task_items if t["kind"] == "commitment" and t["status"] in ("open", "active"))
    active_gol = sum(1 for t in task_items if t["kind"] == "goal" and t["status"] in ("open", "active"))
    done_tasks = sum(1 for t in task_items if t["status"] in ("done", "kept", "completed"))

    events_count = conn.execute(
        "SELECT count(*) FROM event WHERE session=:scope AND visibility='private'",
        {"scope": scope},
    ).fetchone()[0]

    # 体检指标：精确重复、无证据孤立信念、悬空证据引用
    norm_seen = set()
    duplicates = 0
    for b in active_beliefs:
        norm = re.sub(r"\s+", "", unicodedata.normalize("NFKC", _strip_diary_shell(b["proposition"])).casefold())
        if norm in norm_seen:
            duplicates += 1
        else:
            norm_seen.add(norm)

    orphans = conn.execute(
        "SELECT count(*) FROM belief b WHERE NOT EXISTS (SELECT 1 FROM belief_evidence be WHERE be.belief_id=b.id)"
    ).fetchone()[0]
    dangling = conn.execute(
        "SELECT count(*) FROM belief_evidence be WHERE NOT EXISTS (SELECT 1 FROM event e WHERE e.id=be.event_id)"
    ).fetchone()[0]
    pending_drafts = conn.execute(
        "SELECT count(*) FROM claim_candidate WHERE state='pending_review' AND source_session=:scope AND visibility='private'",
        {"scope": scope},
    ).fetchone()[0]

    vec = _read_vector_stats(db_path)

    # 来源分布
    bucket_counts = Counter()
    bucket_labels = {}
    for b in active_beliefs:
        k, lbl = _source_bucket(b["source"])
        bucket_counts[k] += 1
        bucket_labels[k] = lbl
    source_breakdown = [
        {"key": k, "label": bucket_labels[k], "count": c}
        for k, c in bucket_counts.most_common()
    ]

    # 近 30 天沉淀趋势（按北京时间自然日聚合）
    now_dt = datetime.now(_TZ_CN).replace(hour=0, minute=0, second=0, microsecond=0)
    start_ts = (now_dt - timedelta(days=29)).timestamp()

    day_events = Counter()
    for (ts,) in conn.execute(
        "SELECT ts FROM event WHERE session=:scope AND visibility='private' AND ts >= :start",
        {"scope": scope, "start": start_ts},
    ):
        if ts:
            day_events[datetime.fromtimestamp(ts, _TZ_CN).strftime("%Y-%m-%d")] += 1

    day_beliefs = Counter()
    for b in all_beliefs:
        ts = b.get("first_ts") or b.get("last_ts")
        if ts and ts >= start_ts:
            day_beliefs[datetime.fromtimestamp(ts, _TZ_CN).strftime("%Y-%m-%d")] += 1

    day_revs = Counter()
    for (ts,) in conn.execute("SELECT ts FROM belief_revision WHERE ts >= :start", {"start": start_ts}):
        if ts:
            day_revs[datetime.fromtimestamp(ts, _TZ_CN).strftime("%Y-%m-%d")] += 1

    trend = []
    for offset in range(29, -1, -1):
        d = now_dt - timedelta(days=offset)
        key = d.strftime("%Y-%m-%d")
        trend.append({
            "date": d.strftime("%m-%d"),
            "full_date": key,
            "events": day_events.get(key, 0),
            "beliefs": day_beliefs.get(key, 0),
            "revisions": day_revs.get(key, 0),
        })

    penalty = min(30, duplicates * 5 + orphans * 8 + dangling * 10)
    score = max(60, 100 - penalty)

    return {
        "mode": "live",
        "scope": scope,
        "db_label": db_path.name if db_path else "mind.sqlite",
        "kpi": {
            "active_beliefs": len(active_beliefs),
            "superseded_beliefs": len(superseded_beliefs),
            "revisions": int(rev_count),
            "open_commitments": open_cmt,
            "active_goals": active_gol,
            "done_tasks": done_tasks,
            "events_count": int(events_count),
            "vector_beliefs": vec["beliefs"],
            "vector_windows": vec["windows"],
            "vector_dim": vec["dim"],
            "vector_ready": vec["ready"],
        },
        "health": {
            "duplicates": duplicates,
            "orphans": int(orphans),
            "dangling": int(dangling),
            "conflicts": None,  # 冲突检测按需计算，避免概览接口慢查询
            "pending_drafts": int(pending_drafts),
            "score": score,
            "status_label": "健康 · 只读挂载" if (duplicates == 0 and orphans == 0 and dangling == 0) else "存在待核项",
        },
        "source_breakdown": source_breakdown,
        "daily_trend": trend,
    }


def _extract_topic_hub(b: dict) -> str:
    src = b.get("source") or ""
    prop = _strip_diary_shell(b.get("proposition") or "")
    if src == "assistant_inference":
        return "待核推测"
    if re.search(r"猫|狗|宠物|兽医", prop):
        return "宠物与日常"
    if re.search(r"插件|代码|工具|脚本|数据库|SQLite|向量|服务器|前端|端口|模型|Agent", prop, re.I):
        return "工程与技术"
    if re.search(r"喜欢|讨厌|吃|喝|睡|作息|游戏|电影|音乐|视频|B站|番剧", prop, re.I):
        return "偏好与生活"
    if re.search(r"约定|承诺|规则|底线|红线|习惯|原则", prop):
        return "约定与原则"
    if src.startswith("diary:") or src.startswith("handnote:") or src.startswith("archive") or src.startswith("md_merge:"):
        return "归档沉淀"
    return "长期记忆"


def graph_data(conn: sqlite3.Connection, scope: str, args: dict) -> dict:
    limit = max(12, min(int(args.get("limit", 48)), 90))
    # 优先选最近更新且有修订链的信念，保证星图信息密度高、可读性强
    items = rows(
        conn,
        _beliefs_sql(conn) + " ORDER BY (revision_count > 0) DESC, status='active' DESC, last_ts DESC LIMIT :lim",
        scope=scope,
        lim=limit,
    )

    nodes = []
    edges = []
    hub_ids = {}
    term_map = {}

    for b in items:
        clean_prop = _strip_diary_shell(b["proposition"])
        short_label = clean_prop[:15] + ("…" if len(clean_prop) > 15 else "")
        is_active = b["status"] == "active"
        ntype = "belief_active" if is_active else "belief_superseded"
        if is_active and b["source"] == "assistant_inference":
            ntype = "belief_inference"

        nodes.append({
            "id": b["id"],
            "label": short_label,
            "full_text": b["proposition"],
            "type": ntype,
            "status": b["status"],
            "source": b["source"],
            "ts": b["last_ts"],
            "revision_count": b["revision_count"],
            "weight": 1.35 if b["revision_count"] > 0 else 1.0,
        })
        term_map[b["id"]] = _belief_terms(clean_prop)

        hub = _extract_topic_hub(b)
        if hub not in hub_ids:
            hid = f"hub:{hub}"
            hub_ids[hub] = hid
            nodes.append({
                "id": hid,
                "label": hub,
                "full_text": f"主题聚类节点：{hub}",
                "type": "entity",
                "status": "active",
                "source": "topic_hub",
                "ts": b["last_ts"],
                "revision_count": 0,
                "weight": 1.65,
            })
        edges.append({
            "source": b["id"],
            "target": hub_ids[hub],
            "kind": "belongs_to",
            "label": "主题归属",
        })

    # 基于词法相似度连接高度相关的信念节点（限制每节点最多 2 条，避免蜘蛛网）
    edge_counts = Counter()
    for i in range(len(items)):
        a = items[i]
        ta = term_map[a["id"]]
        if not ta:
            continue
        for j in range(i + 1, len(items)):
            b = items[j]
            if edge_counts[a["id"]] >= 2 or edge_counts[b["id"]] >= 2:
                continue
            tb = term_map[b["id"]]
            if not tb:
                continue
            sim = _belief_similarity(ta, tb, 0.0)
            if sim >= 0.36:
                kind = "revised_to" if (a["status"] != b["status"]) else "related"
                edges.append({
                    "source": a["id"],
                    "target": b["id"],
                    "kind": kind,
                    "label": "演化关联" if kind == "revised_to" else f"语义关联 {int(sim * 100)}%",
                })
                edge_counts[a["id"]] += 1
                edge_counts[b["id"]] += 1

    return {"nodes": nodes, "edges": edges, "meta": {"node_count": len(nodes), "edge_count": len(edges)}}


def recall_live(conn: sqlite3.Connection, scope: str, args: dict) -> dict:
    """严格只读的轻量检索演示：在 active beliefs + claim_span 上执行词法召回与时间正序溯源。"""
    t0 = time.perf_counter()
    q = (args.get("q") or "").strip()
    budget = max(1, min(int(args.get("budget", 6)), 10))
    if not q:
        return {
            "mode": "live",
            "query": "",
            "elapsed_ms": 0.2,
            "matched_beliefs": [],
            "matched_quotes": [],
            "injected_snippet": "",
        }

    q_tokens = set(_belief_terms(q))
    q_words = [w for w in re.split(r"[\s，,。？！?!]+", q.lower()) if len(w) >= 2]
    active = rows(conn, _beliefs_sql(conn) + " WHERE status='active' ORDER BY last_ts DESC", scope=scope)

    scored = []
    for b in active:
        body = _strip_diary_shell(b["proposition"])
        b_tokens = set(_belief_terms(body))
        overlap = q_tokens & b_tokens
        bonus = 0.32 if any(w in body.lower() for w in q_words) else 0.0
        rev_boost = 0.04 if b["revision_count"] > 0 else 0.0
        score = (len(overlap) / max(1, len(q_tokens))) + bonus + rev_boost
        if score > 0.08:
            scored.append((min(0.99, round(score, 3)), b))

    scored.sort(key=lambda x: (-x[0], -x[1]["last_ts"]))
    top = scored[:budget]

    matched_beliefs = []
    quotes = []
    seen_evts = set()
    for score, b in top:
        matched_beliefs.append({
            "id": b["id"],
            "proposition": b["proposition"],
            "source": b["source"],
            "score": score,
            "last_ts": b["last_ts"],
            "revision_count": b["revision_count"],
        })
        spans = rows(conn, """
            SELECT cs.event_id, cs.quote, cs.ts, be.relation,
                   COALESCE(json_extract(e.payload,'$.speaker'), e.source) speaker
            FROM claim_span cs
            JOIN event e ON cs.event_id=e.id
            JOIN belief_evidence be ON be.belief_id=cs.belief_id AND be.event_id=cs.event_id
            WHERE cs.belief_id=:bid AND e.session=:scope AND e.visibility='private'
              AND NOT EXISTS(SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id)
            ORDER BY cs.ts ASC LIMIT 3
        """, bid=b["id"], scope=scope)
        for sp in spans:
            if sp["event_id"] in seen_evts:
                continue
            seen_evts.add(sp["event_id"])
            quotes.append({
                "event_id": sp["event_id"],
                "belief_id": b["id"],
                "quote": sp["quote"],
                "speaker": sp["speaker"] or "记录",
                "relation": sp["relation"],
                "ts": sp["ts"],
            })

    quotes.sort(key=lambda x: x["ts"])

    lines = ["<心智 mode=\"live\" readonly=\"true\">"]
    if matched_beliefs:
        lines.append("【命中现役信念】")
        for mb in matched_beliefs:
            rev_tag = f"（已修订 {mb['revision_count']} 次）" if mb["revision_count"] else ""
            lines.append(f"- {mb['proposition']}{rev_tag}")
    if quotes:
        lines.append("【按时间正序 · 逐字原话出处】")
        for q_item in quotes[-6:]:
            ts_str = datetime.fromtimestamp(q_item["ts"], _TZ_CN).strftime("%m-%d %H:%M")
            lines.append(f"- [{ts_str}] {q_item['speaker']}：「{q_item['quote']}」")
    lines.append("</心智>")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "mode": "live",
        "query": q,
        "elapsed_ms": elapsed_ms,
        "matched_beliefs": matched_beliefs,
        "matched_quotes": quotes,
        "injected_snippet": "\n".join(lines) if matched_beliefs else "",
    }


STATIC_MIME = {
    ".html": "text/html",
    ".css": "text/css",
    ".js": "text/javascript",
    ".svg": "image/svg+xml",
    ".json": "application/json",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # 不把搜索词和 ID 写入访问日志

    def reply(self, value, status: int = 200, mime: str = "application/json"):
        data = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        if mime.startswith("text/") or mime in ("application/json", "image/svg+xml"):
            self.send_header("Content-Type", mime + "; charset=utf-8")
        else:
            self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; base-uri 'none'",
        )
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        self.end_headers()
        self.wfile.write(data)

    def _serve_static(self, path: str) -> bool:
        dist_dir = (HERE / "dist").resolve()
        use_dist = (dist_dir / "index.html").is_file()
        root = dist_dir if use_dist else HERE.resolve()

        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        if not use_dist and rel == "viewer.css":
            rel = "style.css" if (HERE / "style.css").is_file() else "viewer.css"

        target = (root / rel).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            self.reply({"error": "forbidden"}, 403)
            return True

        if target.is_file() and target.suffix.lower() in STATIC_MIME:
            self.reply(target.read_bytes(), mime=STATIC_MIME[target.suffix.lower()])
            return True

        # SPA 路由回退到 dist/index.html（非静态扩展名路径）
        if use_dist and "." not in Path(rel).name:
            index_file = dist_dir / "index.html"
            if index_file.is_file():
                self.reply(index_file.read_bytes(), mime="text/html")
                return True
        return False

    def _resolve_mode(self, args: dict) -> str:
        req = (args.get("mode") or self.server.default_mode or "demo").strip().lower()
        if req not in ("demo", "live"):
            raise ValueError("invalid mode")
        return req

    def do_GET(self):
        port = self.server.server_port
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self.reply({}, 403)
        try:
            url = urlsplit(self.path)
            if not url.path.startswith("/api/"):
                if self._serve_static(url.path):
                    return
                return self.reply({"error": "not found"}, 404)

            args = {k: v[0] for k, v in parse_qs(url.query, max_num_fields=12).items()}
            mode = self._resolve_mode(args)
            page = max(1, min(int(args.get("page", 1)), 1000000))
            page_size = max(5, min(int(args.get("page_size", 30)), 100))

            if url.path == "/api/meta":
                return self.reply({
                    "default_mode": self.server.default_mode,
                    "live_available": bool(self.server.db_path and self.server.db_path.is_file()),
                    "scope": self.server.scope,
                    "readonly": True,
                })

            if mode == "demo":
                result = self._handle_demo(url.path, args, page, page_size)
                if result is None:
                    return self.reply({"error": "not found"}, 404)
                return self.reply(result)

            # Live 只读模式
            if not self.server.db_path or not self.server.db_path.is_file():
                return self.reply({"error": "未配置或未找到本地 mind.sqlite，可切换至演示数据（Demo）模式预览。"}, 503)

            with closing(open_readonly(self.server.db_path)) as conn:
                conn.execute("BEGIN")
                result = self._handle_live(conn, url.path, args, page, page_size)
            if result is None:
                return self.reply({"error": "not found"}, 404)
            return self.reply(result)
        except ValueError:
            self.reply({"error": "参数或记录格式异常"}, 400)
        except (sqlite3.Error, OSError):
            self.reply({"error": "无法只读查询，请检查库文件、表结构和锁状态。"}, 503)

    def _handle_demo(self, path: str, args: dict, page: int, page_size: int):
        if path == "/api/overview":
            data = demo_data.demo_overview()
            data["live_available"] = bool(self.server.db_path and self.server.db_path.is_file())
            return data
        if path == "/api/beliefs":
            return demo_data.demo_beliefs(
                q=args.get("q", ""),
                status=args.get("status", "active"),
                page=page,
                page_size=page_size,
                revised_only=_is_truthy_param(args.get("revised_only")),
            )
        if path == "/api/detail":
            return demo_data.demo_detail(args.get("id", ""))
        if path == "/api/tasks":
            return demo_data.demo_tasks(status=args.get("status", "active"), page=page, page_size=page_size)
        if path == "/api/commitments":
            return demo_data.demo_commitments()
        if path == "/api/conflicts":
            items = demo_data.DEMO_CONFLICTS
            return {"items": items[(page - 1) * page_size:page * page_size], "total": len(items), "page": page}
        if path == "/api/drafts":
            items = demo_data.DEMO_DRAFTS
            return {"items": items[(page - 1) * page_size:page * page_size], "total": len(items), "page": page}
        if path == "/api/graph":
            return demo_data.demo_graph()
        if path == "/api/recall":
            return demo_data.demo_recall(args.get("q", ""), budget=int(args.get("budget", 6)))
        if path == "/api/events":
            limit = max(1, min(int(args.get("limit", 50)), 200))
            offset = max(0, int(args.get("offset", 0)))
            return demo_data.demo_events(q=args.get("q", ""), limit=limit, offset=offset)
        return None

    def _handle_live(self, conn: sqlite3.Connection, path: str, args: dict, page: int, page_size: int):
        scope = self.server.scope
        if path == "/api/overview":
            data = overview(conn, scope, self.server.db_path)
            data["live_available"] = True
            return data
        if path == "/api/beliefs":
            res = memories(conn, scope, args)
            return {"items": res[(page - 1) * page_size:page * page_size], "total": len(res), "page": page}
        if path == "/api/detail":
            return detail(conn, scope, args)
        if path == "/api/tasks":
            res = tasks(conn, scope, args)
            return {"items": res[(page - 1) * page_size:page * page_size], "total": len(res), "page": page}
        if path == "/api/commitments":
            return commitments_board(conn, scope, args)
        if path == "/api/conflicts":
            res = conflicts(conn, scope, args)
            return {"items": res[(page - 1) * page_size:page * page_size], "total": len(res), "page": page}
        if path == "/api/drafts":
            res = drafts(conn, scope, args)
            return {"items": res[(page - 1) * page_size:page * page_size], "total": len(res), "page": page}
        if path == "/api/graph":
            return graph_data(conn, scope, args)
        if path == "/api/recall":
            return recall_live(conn, scope, args)
        if path == "/api/events":
            return events_list(conn, scope, args)
        return None


def make_server(
    db_path: str | Path | None = None,
    port: int = 8765,
    scope: str = "private:default",
    default_mode: str = "live",
) -> ThreadingHTTPServer:
    resolved = Path(db_path).resolve() if db_path else None
    if resolved and resolved.is_file():
        with closing(open_readonly(resolved)) as conn:
            conn.execute("SELECT id FROM belief LIMIT 1")
    elif default_mode == "live":
        raise FileNotFoundError(f"未找到只读数据库：{db_path}")

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.db_path = resolved
    server.scope = scope
    server.default_mode = default_mode
    return server


def main(argv=None, default_mode: str = "live"):
    parser = argparse.ArgumentParser(description="清漪 · 只读可视化记忆面板")
    default_db = os.getenv("MIND_DB_PATH") or None
    parser.add_argument("--db", default=default_db, help="指定只读 SQLite 文件，也可通过 MIND_DB_PATH 配置")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--scope", default=os.getenv("QINGYI_SESSION_SCOPE", "private:default"))
    parser.add_argument("--mode", choices=["demo", "live"], default=default_mode, help="默认界面数据模式")
    args = parser.parse_args(argv)

    mode = args.mode
    if mode == "live" and not (args.db and Path(args.db).is_file()):
        mode = "demo"

    try:
        with make_server(args.db, args.port, args.scope, default_mode=mode) as server:
            print(
                f"清漪只读面板 http://127.0.0.1:{server.server_port}/  "
                f"[默认模式: {mode} | 只读库: {'已挂载' if (server.db_path and server.db_path.is_file()) else '等待建库'}]  按 Ctrl+C 关闭",
                flush=True,
            )
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, sqlite3.Error) as exc:
        parser.exit(1, f"只读面板启动失败，检查路径、端口和数据库状态。{exc}\n")


if __name__ == "__main__":
    main()
