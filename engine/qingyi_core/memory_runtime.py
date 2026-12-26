# -*- coding: utf-8 -*-
"""统一记忆运行编排：范围过滤先于排序，召回与注入预算分离。"""
import os
import re
import time
from datetime import datetime, timedelta, timezone
try:
    from zoneinfo import ZoneInfo as _ZoneInfo
    _TZ_SHANGHAI = _ZoneInfo('Asia/Shanghai')
except Exception:
    _TZ_SHANGHAI = timezone(timedelta(hours=8))

import retrieval_objects
import recall_scoring
import association_edges
import ripple_conflicts
import ripple_evidence
import text_tokens

_TIME_HINTS = (("昨天", 86400, 172800), ("前天", 172800, 259200),
               ("上周", 604800, 1209600), ("最近", 0, 604800))
# 引用/转述过去对话中的相对日期词（如“上次提到…上周五”“按那次说的前天算”“最近…想起之前那回”）
_QUOTED_TIME_CUE_RE = re.compile(
    r"上次|那次|那回|当时|之前|以前|那天|说的是|说过的?|提到|按.{0,4}算"
)
# 进展/矛盾/变更/约定类问句：触发跨日低频共词一跳联查
_PROGRESSION_CONFLICT_RE = re.compile(
    r"后来|进展|哪一步|对不上|矛盾|更正|改过|改了|改成|变更|变化|到底|办成|讲到|现在|最新|还欠|欠|约定|之前说|本来|原本"
)
# 追问助手说过什么：保留完整助手回复，不折叠
_ASSISTANT_ASK_RE = re.compile(
    r"你说过|你当时|你上次|你的回复|你建议|你给我|你之前|你上回|你曾经|你那时|你讲过|你当初|你答应|你接|你说|你写|你提过|你那段|你当年"
    r"|助手.{0,4}(?:说过|提过|答应|回复|讲过|建议)"
)
_ROLE_TURN_SPLIT_RE = re.compile(r"\s*\|\s*")
_USER_ASST_SPLIT_RE = re.compile(r"\s+/\s+(?=(?:助手|清漪)：)")
_ASST_ONLY_PREFIX_RE = re.compile(r"^(?:\[[^\]]+\]\s*)?(?:助手|清漪)：")


def is_asking_about_assistant(query_text):
    return bool(_ASSISTANT_ASK_RE.search(str(query_text or "")))


def is_progression_or_conflict_query(query_text):
    return bool(_PROGRESSION_CONFLICT_RE.search(str(query_text or "")))


def compact_dialogue_text(text, *, keep_assistant=False, max_assistant_chars=36, drop_long_assistant=False):
    """非追问助手时折叠/精简对话窗口中的冗长助手回复，优先保住完整用户原话。

    - keep_assistant=True 时原样返回；
    - 短助手回复（<= max_assistant_chars）原样保留，维持日常聊天自然可读性；
    - 仅含助手回复的片段不清空，防止丢失必要线索。
    """
    raw = str(text or "").strip()
    if keep_assistant or not raw:
        return raw
    if " / 助手：" not in raw and " / 清漪：" not in raw:
        return raw
    parts = _ROLE_TURN_SPLIT_RE.split(raw)
    out = []
    for seg in parts:
        seg = seg.strip()
        if not seg:
            continue
        chunks = _USER_ASST_SPLIT_RE.split(seg, maxsplit=1)
        if len(chunks) != 2:
            out.append(seg)
            continue
        user_part, asst_part = chunks[0].strip(), chunks[1].strip()
        if not user_part:
            out.append(seg)
            continue
        # 提取助手正文长度（不含前缀）
        asst_body = re.sub(r"^(?:助手|清漪)：", "", asst_part).strip()
        user_body = re.sub(r"^(?:\[[^\]]+\]\s*)?(?:他|用户)：", "", user_part).strip()
        if len(asst_body) <= max_assistant_chars:
            out.append(seg)
        elif drop_long_assistant and len(user_body) >= 20:
            out.append(user_part)
        elif max_assistant_chars > 0:
            prefix = asst_part[: len(asst_part) - len(asst_body)]
            out.append(f"{user_part} / {prefix}{asst_body[:max_assistant_chars].rstrip()}…")
        else:
            out.append(user_part)
    return " | ".join(out) if out else raw


def _wrap_dialogue_event(row, *, expansion=""):
    return {
        'object_id': 'event:' + row['id'],
        'object_kind': 'dialogue_event',
        'store': 'event',
        'revision': row['id'],
        'restatement': row['text'],
        'source_session': row['session'],
        'source_sessions': [row['session']],
        'visibility': row['visibility'],
        'scope_basis': 'source_event',
        'epistemic_kind': 'reported',
        'occurred_at': row['ts'],
        'recorded_at': row['created'],
        'root_source_ids': [row['id']],
        'evidence_spans': [{
            'event_id': row['id'],
            'quote': row['text'],
            'span_start': 0,
            'span_end': len(row['text']),
            'source_revision': row['id'],
            'match_kind': 'exact',
        }],
        'validity': 'valid',
        'legacy': False,
        'current': True,
        'match': {
            'clues': ['history'] + ([expansion] if expansion else []),
            'score_parts': {},
            **({'expansion': expansion} if expansion else {}),
        },
    }


def _sort_blocks_chronologically(blocks):
    """对带有效 occurred_at 的历史片段按时间正序排列，无时间戳条目保持原有位置。"""
    if len(blocks) <= 1:
        return list(blocks)
    timed_positions = []
    timed_items = []
    for idx, b in enumerate(blocks):
        ts = b.get('_ts')
        if isinstance(ts, (int, float)) and not isinstance(ts, bool) and ts > 0:
            timed_positions.append(idx)
            timed_items.append((float(ts), idx, b))
    if len(timed_items) <= 1:
        return list(blocks)
    timed_items.sort(key=lambda x: (x[0], x[1]))
    res = list(blocks)
    for pos, (_, _, blk) in zip(timed_positions, timed_items):
        res[pos] = blk
    return res

_WORLDBOOK_MOD = False  # False=未探测，None=不存在，module=已加载


def _get_worldbook_mod():
    global _WORLDBOOK_MOD
    if _WORLDBOOK_MOD is False:
        try:
            import worldbook_store as _wb
            _WORLDBOOK_MOD = _wb
        except Exception:
            _WORLDBOOK_MOD = None
    return _WORLDBOOK_MOD


def build_queries(text, *, speaker_id="", state=None, now=None):
    text = str(text or "").strip()
    now = float(now or time.time())
    queries = [{"kind": "original", "text": text, "time_constraints": {}}]
    if not text:
        return queries
    entities = list((state or {}).get('topic',{}).get('entities') or [])
    if entities:
        queries.append({'kind':'referents','text':' '.join(entities[:8])+' '+text,'time_constraints':{}})
    for token in text_tokens.query_core_terms(text, limit=8):
        if len(token) >= 2 and token not in entities:
            entities.append(token)
    if entities:
        queries.append({"kind":"topic", "text":" ".join(([str(speaker_id)] if speaker_id else [])+entities[:8]),
                        "time_constraints":{}})
    day = datetime.fromtimestamp(now, _TZ_SHANGHAI).replace(hour=0, minute=0, second=0, microsecond=0)
    if not _QUOTED_TIME_CUE_RE.search(text):
        for word, low, high in _TIME_HINTS:
            if word in text:
                if word in ('昨天', '前天'):
                    offset = 1 if word == '昨天' else 2
                    start = day - timedelta(days=offset)
                    end = start + timedelta(days=1)
                elif word == '上周':
                    end = day - timedelta(days=day.weekday())
                    start = end - timedelta(days=7)
                else:
                    start = datetime.fromtimestamp(now-high, _TZ_SHANGHAI)
                    end = datetime.fromtimestamp(now-low, _TZ_SHANGHAI)
                queries.append({'kind':'time', 'text':text, 'soft':True,
                                'time_constraints':{'not_before':start.timestamp(), 'not_after':end.timestamp()}})
                break
    if re.search(r"还记得|记得吗|上次|以前|那次|答应|承诺", text):
        queries.append({"kind":"explicit_recall", "text":text, "time_constraints":{}})
    return queries


_PERSON_CUE_RE = re.compile(
    r"是谁|谁说|谁给|谁发|谁提|谁养|谁家|他(?:喜欢|讨厌|说|住|养|是|在)|她(?:喜欢|讨厌|说|住|养|是|在)"
)

# ── CRAG 低置信拒答门（自动每轮注入专用，显式 mind_recall 不受限） ────────
_ABSTAIN_DEFAULT_MIN_LEX = 0.80       # score_parts['lexical'] 下限（满分 3.5，0.80 约等于 22.9% 词法覆盖）
_ABSTAIN_DEFAULT_MIN_COS = 0.64       # 有弱词法佐证时的 bge-small-zh raw_cosine 下限
_ABSTAIN_DEFAULT_MIN_COS_SOLO = 0.72  # 零/极弱词法（top_lex < 0.35）时纯向量单独放行门槛
_ABSTAIN_SOLO_LEX_FLOOR = 0.35
_EXPLICIT_RECALL_CUE_RE = re.compile(r"还记得|记得吗|上次|以前|那次|答应|承诺")
_PHATIC_STRIP_RE = re.compile(r"[\s\W_~～…·—\-。，,、？！?!：:；;\"'‘’“”（）()【】\[\]《》<>]+")
_PURE_PHATIC_RE = re.compile(
    r"^(?:"
    r"(?:哈|呵|嘿|嘻|嘎|呜|嗷|哇|嗯|哦|噢|啊|呀|诶|哎|唉|哼|嘛|呢|吧|啦|咯|哒|嘞|呐)+"
    r"|好的?|好哒|好嘞|好滴|好呀|好哦|好吧|行|行吧|行呀|可以|可以呀|没问题|收到|明白|知道了|了解|懂了"
    r"|嗯嗯|嗯哼|嗯呢|哦哦|噢噢|没事儿?|没关系|不用了?|谢谢|谢啦|多谢"
    r"|晚安|早安|午安|睡了|睡啦|去睡了|拜拜|再见|回见|在吗|在不在|吃饱了|吃饱啦|回来了|回来啦|来了|来啦"
    r"|ok|okay|yes|no|gn|goodnight|goodmorning|666+|233+"
    r")[呀啊哦呢吧啦咯哒嘞嘛哈嗯]*$"
)


def _abstain_enabled():
    val = str(os.environ.get("QINGYI_ABSTAIN_ENABLED", "1")).strip().lower()
    return val not in ("0", "false", "off", "no")


def _abstain_thresholds():
    try:
        min_lex = float(os.environ.get("QINGYI_ABSTAIN_MIN_LEX", str(_ABSTAIN_DEFAULT_MIN_LEX)))
    except Exception:
        min_lex = _ABSTAIN_DEFAULT_MIN_LEX
    try:
        min_cos = float(os.environ.get("QINGYI_ABSTAIN_MIN_COS", str(_ABSTAIN_DEFAULT_MIN_COS)))
    except Exception:
        min_cos = _ABSTAIN_DEFAULT_MIN_COS
    try:
        min_cos_solo = float(os.environ.get("QINGYI_ABSTAIN_MIN_COS_SOLO", str(_ABSTAIN_DEFAULT_MIN_COS_SOLO)))
    except Exception:
        min_cos_solo = _ABSTAIN_DEFAULT_MIN_COS_SOLO
    return max(0.0, min_lex), max(0.0, min_cos), max(max(0.0, min_cos), max(0.0, min_cos_solo))


def _is_phatic_or_noise(query_text):
    """保守识别纯寒暄/口水/全停用词短句，绝不误杀带实体或明确回忆意图的查询。"""
    raw = str(query_text or "").strip()
    norm = _PHATIC_STRIP_RE.sub("", raw).lower()
    if not norm:
        return True, "empty_query"
    if _EXPLICIT_RECALL_CUE_RE.search(raw):
        return False, ""
    if len(norm) <= 10 and _PURE_PHATIC_RE.fullmatch(norm):
        return True, "phatic_chatter"
    if not text_tokens.query_terms_weighted(raw):
        return True, "stopword_only"
    return False, ""


def _abstain_response(started, queries, query_intent, *, reason, detail, candidate_budget,
                      candidate_count=0, truncated=False, filtered=None,
                      vec_enabled=False, vec_hits=0, vec_elapsed_ms=0.0):
    abstain_info = {"abstained": True, "active": True, "reason": reason}
    if isinstance(detail, dict):
        abstain_info.update(detail)
    return {
        "status": "abstained",
        "items": [],
        "paths": [],
        "conflicts": [],
        "scenes": [],
        "manifest": {},
        "selected": [],
        "dropped": [],
        "text": "",
        "degradation": [],
        "provenance": {
            "pipeline": "R01-R02-R03-R04-R05-R06",
            "queries": queries,
            "query_intent": list(query_intent),
            "candidate_budget": candidate_budget,
            "candidate_count": candidate_count,
            "candidate_truncated": truncated,
            "filtered": filtered or [],
            "vector": {"enabled": vec_enabled, "hits": vec_hits, "elapsed_ms": vec_elapsed_ms, "rrf": None},
            "abstain": abstain_info,
            "seconds": round(time.time() - started, 4),
        },
    }


def _infer_query_intent(queries, base=None):
    """纯规则推断查询意图元组，供 R04 静态「意图 × 边类型」一跳排序使用。"""
    base = base if isinstance(base, dict) else {}
    kinds = {q.get("kind") for q in (queries or []) if isinstance(q, dict)}
    query_text = str(base.get("query_text") or "")
    if not query_text:
        for q in (queries or []):
            if isinstance(q, dict) and q.get("kind") == "original":
                query_text = str(q.get("text") or "")
                break
    intents = []
    if "explicit_recall" in kinds:
        intents.append("explicit_recall")
    if "time" in kinds or bool(base.get("time_constraints")):
        intents.append("time")
    if (
        base.get("topic_person_ids")
        or base.get("recent_referents")
        or "referents" in kinds
        or bool(_PERSON_CUE_RE.search(query_text))
    ):
        intents.append("person")
    if not intents and "topic" in kinds:
        intents.append("topic")
    return tuple(intents) if intents else ("default",)


def _query_terms(queries):
    terms = set()
    for query in queries:
        q_text = query.get("text", "")
        weighted = text_tokens.query_terms_weighted(q_text)
        terms.update(weighted.keys())
    return terms


def _query_term_weights(queries):
    weights = {}
    for query in queries:
        q_text = query.get("text", "")
        for tok, w in text_tokens.query_terms_weighted(q_text).items():
            if w > weights.get(tok, 0.0):
                weights[tok] = w
    return weights


def _item_terms(item):
    parts = [str(item.get("restatement") or "")]
    parts.extend(str(s.get("quote") or "") for s in item.get("evidence_spans") or [])
    return text_tokens.tokens(" ".join(parts))


def _candidate_rank(item, terms, avgdl=None):
    itoks = _item_terms(item)
    if isinstance(terms, dict):
        overlap = sum(float(w) for tok, w in terms.items() if tok in itoks)
    else:
        overlap = float(len(terms & itoks))
    if avgdl and avgdl > 0 and overlap > 0:
        dl = max(1, len(itoks))
        overlap = overlap / (0.5 + 0.5 * (dl / avgdl))
    is_belief = 0 if item.get("object_kind") == "belief" else 1
    occurred = item.get("occurred_at")
    return (-round(overlap, 4), is_belief, -float(occurred or 0), str(item.get("object_id") or ""))


def _extract_soft_time_constraints(queries):
    constraints = [
        q['time_constraints'] for q in (queries or ())
        if isinstance(q, dict) and q.get('soft') and q.get('time_constraints')
    ]
    if not constraints:
        return {}
    out = {}
    nbs = [c['not_before'] for c in constraints if isinstance(c.get('not_before'), (int, float))]
    nas = [c['not_after'] for c in constraints if isinstance(c.get('not_after'), (int, float))]
    if nbs:
        out['not_before'] = min(nbs)
    if nas:
        out['not_after'] = max(nas)
    return out


def _in_time_window(item, constraints):
    if not constraints:
        return False
    occ = item.get('occurred_at')
    if not isinstance(occ, (int, float)) or isinstance(occ, bool):
        occ = item.get('recorded_at')
    if not isinstance(occ, (int, float)) or isinstance(occ, bool):
        return False
    nb = constraints.get('not_before')
    na = constraints.get('not_after')
    if isinstance(nb, (int, float)) and occ < nb:
        return False
    if isinstance(na, (int, float)) and occ > na:
        return False
    return True


def _prepare_context(ctx, queries, candidate_budget):
    values = dict(ctx or {})
    values["query_text"] = " ".join(q["text"] for q in queries if q.get("text"))
    values["retrieval_budget"] = max(0, int(candidate_budget))
    hard_constraints = [
        q['time_constraints'] for q in queries
        if q.get('time_constraints') and not q.get('soft')
    ]
    if isinstance(values.get("time_constraints"), dict) and values["time_constraints"]:
        hard_constraints.append(values["time_constraints"])
    if hard_constraints:
        nbs = [c["not_before"] for c in hard_constraints if isinstance(c.get("not_before"), (int, float))]
        nas = [c["not_after"] for c in hard_constraints if isinstance(c.get("not_after"), (int, float))]
        merged = {}
        if nbs:
            merged["not_before"] = min(nbs)
        if nas:
            merged["not_after"] = max(nas)
        values["time_constraints"] = merged
    return retrieval_objects.query_context(**values)


def context_for(session_id, query, *, speaker_id="", now=None, budget=4):
    import conversation_state
    scope=conversation_state.normalize_session(session_id)
    allowed=[scope]
    return retrieval_objects.query_context(query_text=query,speaker_person_id=str(speaker_id),
                                           recipient_scope=scope,allowed_source_scopes=allowed,
                                           as_of_time=float(now or time.time()),retrieval_budget=budget)


def _confirmed_use(row, name, owner):
    import self_model
    payload = self_model._uj(row["payload"], {})
    if (row["visibility"] != "private" or payload.get("speaker") != owner
            or not self_model._user_message(row, payload)):
        return False
    text = row["text"].lower()
    if re.search(r"[?？]|如果|假如|也许|可能|猜测|打算|计划|要不要|能不能|是不是|听说|据说|别人|他说|她说|吗|吧|假设|考虑|还没|不再|不用|没用|引用|[「“>]", text):
        return False
    # Require an affirmative predicate immediately governing this particular name.
    return bool(re.search(r"(?:^|[，,。！\s])(?:我|我们|我这边|我的项目|主力模型|默认模型|备用模型)"
                          r"(?:现在|已经|目前|之前|一直|实际|正在|在|主要|最后|确实|就|都|用的)*"
                          r"(?:用的是|使用的是|用过|用上了|用了|使用|采用|用|选了|切换到|改成|是)\s*"
                          + re.escape(name) + r"(?![a-z0-9_-])", text))


# bge-small-zh 实测，B 的目标为 0.739，最接近的无关项为 0.660。
_TOOL_MIN_COS = 0.70


def _tool_vector_query(query):
    # 仅在 AI 账号风控语境纠正听写，不能把普通云服务或天气里的 cloud 当成 Claude。
    if (re.search(r"风控|封号|防封", query)
            and re.search(r"(?i)claude|anthropic|codex|code叉", query)):
        query = re.sub(r"(?i)(?<![a-z0-9_-])cloud(?![a-z0-9_-])", "Claude", query)
    # 外部记忆软件常以角色名为标题。结合本地对比意图，避免只找到同角色的旧视频。
    focus = ""
    if (re.search(r"记忆(?:库|系统|插件|引擎|模块|框架)|长期记忆|共享记忆", query)
            and re.search(r"插件|开源|部署|挂载|集成|接入", query)
            and re.search(r"(?i)(?<![a-z0-9])(?:ai|agent|dsh|mcp|harness)(?![a-z0-9])|智能体|大模型", query)):
        focus = "清漪原生功能与外部记忆插件对比"
    return query, focus


def _tool_candidates(rows, ctx, excluded):
    kept, _ = retrieval_objects.hard_filter(rows, ctx)
    return [it for it in kept if it["object_kind"] == "belief" and it["validity"] == "valid"
            and it["current"] and it["object_id"] not in excluded and not it["legacy"]]


def _extra_belief_hits(idx, query, ctx, mixed, limit=6):
    """独立候选配额。按余弦取回主库核验，保留混排已有的名次和全部窗口。"""
    scores = idx.query_belief_cosines(query, as_of_time=ctx["as_of_time"])
    known = {row["object_id"] for row in mixed}
    ids = sorted((bid for bid, cos in scores.items() if bid not in known and 0.58 <= cos <= 1),
                 key=scores.get, reverse=True)
    hits = []
    for start in range(0, len(ids), limit):
        batch = ids[start:start + limit]
        rows, problem = retrieval_objects._cognition_items(ctx, belief_ids=batch)
        if problem:
            break
        valid = {row["object_id"]: row for row in _tool_candidates(rows, ctx, known)}
        for bid in batch:
            if bid in valid:
                row = valid[bid]
                row["match"].update(raw_cosine=scores[bid], vector_score=scores[bid], belief_quota=True)
                hits.append(row)
                if len(hits) == limit:
                    return hits
    return hits


def _tool_vector_hits(ctx, excluded):
    try:
        import vector_index
        if not vector_index.is_enabled():
            return []
        try:
            floor = float(os.getenv("QINGYI_TOOL_MIN_COS", _TOOL_MIN_COS))
        except ValueError:
            floor = _TOOL_MIN_COS
        if not 0 < floor <= 1:
            floor = _TOOL_MIN_COS
        query, focus = _tool_vector_query(ctx["query_text"])
        scores = vector_index.get_index().query_belief_cosines(
            query, as_of_time=ctx["as_of_time"], focus=focus)
        ids = sorted((bid for bid, score in scores.items()
                      if bid not in excluded and floor <= score <= 1.0),
                     key=scores.get, reverse=True)
        # 高分 ID 仍须回主库核验，不能信任旁路索引里的过期条目，也不能让越界项挤占名额。
        budget = int(ctx["retrieval_budget"])
        if budget <= 0:
            return []
        hits = []
        for start in range(0, len(ids), budget):
            rows, problem = retrieval_objects._cognition_items(ctx, belief_ids=ids[start:start + budget])
            if problem:
                return []
            for row in _tool_candidates(rows, ctx, excluded):
                score = scores[row["object_id"]]
                row["match"].update(raw_cosine=score, score=score)
                hits.append(row)
            if len(hits) >= 2:
                break
        return hits
    except Exception:
        # 模型、依赖或索引不可用时保留独立的严格词法结果。
        return []


def recall_tool_beliefs(ctx, excluded):
    """只读信念投影。外部文本不能声明显式回忆、时间范围或恢复冷却。"""
    query = ctx["query_text"]
    if retrieval_objects.context_problems(ctx) or _is_phatic_or_noise(query)[0]:
        return []
    # SQL 只取 24 个词，给标题、专名与产品型号预留位置，避免长段落冲淡它们。
    weights = text_tokens.query_terms_weighted(query)
    names = {n for n in text_tokens.query_names(query)
             if (len(n) >= 4 or not n.isascii()) and n not in {
                 "title", "content", "video", "subtitle", "page", "search", "result",
                 "text", "data", "this", "with", "from", "your", "that", "about"}}
    names.update(t for t in weights if len(t) >= 4 and t.isascii()
                 and re.search("[a-z]", t) and re.search("[0-9]", t))
    probe = " ".join([*sorted(names), query[:22], *text_tokens.query_core_terms(query, limit=6)])[:200]
    rows, problem = retrieval_objects._cognition_items(ctx, candidate_query=probe)
    if problem:
        return []
    candidates = _tool_candidates(rows, ctx, excluded)
    # 逐条核对命题本身，不能只靠证据引文或另一条高分结果过门。
    recall_scoring.mark_relevant_beliefs(candidates, weights)
    ranked = recall_scoring.recall(candidates, dict(ctx, rare_names=names))["items"]
    floor = max(_ABSTAIN_DEFAULT_MIN_LEX, _abstain_thresholds()[0])
    strong = {}
    scores = {}
    for row in ranked:
        match = row["match"]
        terms = text_tokens.tokens(row["restatement"])
        hits = {t for t, w in weights.items() if w >= 1 and t in terms and len(t) >= 2}
        lexical = max(match["score_parts"]["lexical"],
                      match["lex_coverage"] * recall_scoring.WEIGHTS["lexical"])
        if (match.get("direct_belief_match") and lexical >= floor
                and (len(hits) >= 2 or any(len(t) >= 3 for t in hits))):
            bid = row["object_id"]
            strong[bid] = row
            scores[bid] = min(1.0, lexical / recall_scoring.WEIGHTS["lexical"])
    vector_hits = _tool_vector_hits(ctx, excluded)
    if vector_hits:
        # 两路各自过门后再按同一 ID 的最高分排序。纯词法降级保持原来的 R03 顺序。
        known = {it["object_id"] for it in candidates}
        for row in vector_hits:
            bid = row["object_id"]
            if bid not in known:
                candidates.append(row)
            strong.setdefault(bid, row)
            scores[bid] = max(scores.get(bid, 0), row["match"]["raw_cosine"])
        ordered = [strong[bid] for bid in sorted(strong, key=scores.get, reverse=True)]
    else:
        ordered = list(strong.values())
    seeds = recall_scoring.dedup_diverse_items(ordered, budget=2)
    if not seeds:
        return []
    resolved = ripple_conflicts.resolve_ripple(seeds, [], items=candidates, max_expanded=0)
    if resolved.get("conflicts"):
        return []
    rendered = ripple_evidence.render_evidence(resolved, items=candidates, seeds=seeds,
                                               max_scenes=2, max_entries=2)
    allowed = {e["object_id"] for scene in rendered.get("scenes", [])
               for e in scene.get("entries", [])}
    return [s for s in seeds if s["object_id"] in allowed]


def recall(ctx, *, candidate_budget=80, queries=None, max_expanded=2, max_chars=2400,
           exclude_session_id=None, same_session_exclude_recent_turns=None,
           skip_predicate=None, allow_abstain=False, recovery_terms=()):
    """只读运行 R01→R03→R02→R04/R05→R06，返回可审计材料与请求清单。"""
    started=time.time()
    base=retrieval_objects.query_context(**(ctx or {}))
    queries=queries or build_queries(base["query_text"],speaker_id=base["speaker_person_id"],
                                     now=base["as_of_time"])
    candidate_budget=max(0,int(candidate_budget))
    prepared=_prepare_context(base,queries,candidate_budget)
    problems=retrieval_objects.context_problems(prepared)
    if problems:
        return {"status":"degraded","items":[],"paths":[],"conflicts":[],"scenes":[],
                "manifest":{},"selected":[],"dropped":[],"text":"","degradation":
                [{"store":"query","reason":"invalid_context","detail":",".join(problems)}],
                "provenance":{"pipeline":"R01-R02-R03-R04-R05-R06","queries":queries}}
    query_intent=_infer_query_intent(queries,base)
    soft_tc={} if prepared.get("time_constraints") else _extract_soft_time_constraints(queries)
    has_time_hint=bool(prepared.get("time_constraints") or soft_tc)
    abstain_active=bool(allow_abstain and _abstain_enabled())
    # Gate A：纯寒暄/口水/全停用词短句前置拒答（仅自动每轮注入生效，显式 mind_recall 不受限）
    if abstain_active and not has_time_hint and "explicit_recall" not in query_intent:
        is_phatic, phatic_reason = _is_phatic_or_noise(base["query_text"])
        if is_phatic:
            return _abstain_response(
                started, queries, query_intent,
                reason=phatic_reason,
                detail={"query": str(base["query_text"] or "")[:64]},
                candidate_budget=candidate_budget,
            )
    fetched=retrieval_objects.fetch_retrieval_items(prepared,candidate_query=base["query_text"])
    import self_model
    rare = {}
    confirmed = {}
    try:
        events=self_model.retrieval_events(base["query_text"],prepared['allowed_source_scopes'],
                                           limit=candidate_budget,as_of_time=prepared['as_of_time'],
                                           exclude_session_id=exclude_session_id,
                                           same_session_exclude_recent_turns=same_session_exclude_recent_turns,
                                           recovery_terms=recovery_terms)
        by_id = {r['id']: r for r in events}
        for name in text_tokens.query_names(base["query_text"]):
            hits = self_model.retrieval_events(name, prepared['allowed_source_scopes'], literal=True,
                limit=65, as_of_time=prepared['as_of_time'], exclude_session_id=exclude_session_id,
                same_session_exclude_recent_turns=same_session_exclude_recent_turns, recovery_terms=recovery_terms)
            if not 0 < len(hits) <= 64:
                continue
            rare[name] = len(hits)
            for row in hits:
                if name not in row['text'].lower():
                    continue
                by_id[row['id']] = row
                if _confirmed_use(row, name, base["speaker_person_id"]):
                    confirmed['event:' + row['id']] = name
        events = by_id.values()
        fetched['items'].extend({
            'object_id':'event:'+r['id'],'object_kind':'dialogue_event','store':'event',
            'revision':r['id'],'restatement':r['text'],'source_session':r['session'],
            'source_sessions':[r['session']],'visibility':r['visibility'],
            'scope_basis':'source_event','epistemic_kind':'reported','occurred_at':r['ts'],
            'recorded_at':r['created'],'root_source_ids':[r['id']],
            'evidence_spans':[{'event_id':r['id'],'quote':r['text'],'span_start':0,
                               'span_end':len(r['text']),'source_revision':r['id'],'match_kind':'exact'}],
            'validity':'valid','legacy':False,'current':True,
            'match':{'clues':['history'],'score_parts':{}}} for r in events)
    except Exception as exc:
        fetched['degradation'].append({'store':'event','reason':'unreadable','detail':type(exc).__name__})
    kept,filtered=retrieval_objects.hard_filter(fetched["items"],prepared)
    term_weights=_query_term_weights(queries)
    for name in rare:
        term_weights[name] = 6.0
    terms=set(term_weights.keys())
    reliable = [it for it in kept if it['object_id'] in confirmed and
                not (skip_predicate and skip_predicate(it))]
    reserve = min(reliable, key=lambda it: (rare[confirmed[it['object_id']]], -it['occurred_at']), default=None)
    cand_avgdl = (sum(max(1, len(_item_terms(it))) for it in kept) / len(kept)) if len(kept) > 1 else None
    ranked_candidates=sorted(kept,key=lambda item:(item is not reserve, _candidate_rank(item,term_weights,cand_avgdl)))
    recall_scoring.mark_relevant_beliefs(ranked_candidates,term_weights)
    candidates=recall_scoring.reserve_belief(ranked_candidates,candidate_budget)
    truncated=len(ranked_candidates)>len(candidates)
    seed_ctx=dict(prepared,retrieval_budget=max(0,int(base["retrieval_budget"])))
    relevant=[item for item in candidates if terms & _item_terms(item)]
    if soft_tc:
        rel_oids={str(it.get("object_id") or "") for it in relevant}
        cand_oids={str(it.get("object_id") or "") for it in candidates}
        win_items=sorted(
            (it for it in kept if _in_time_window(it, soft_tc)),
            key=lambda it: -float(it.get("occurred_at") or it.get("recorded_at") or 0.0),
        )[:min(candidate_budget, 24)]
        for wit in win_items:
            woid=str(wit.get("object_id") or "")
            if woid and woid not in cand_oids:
                candidates.append(wit)
                cand_oids.add(woid)
            if woid and woid not in rel_oids:
                relevant.append(wit)
                rel_oids.add(woid)

    # 旁路语义向量检索（总开关控制 + 异常静默降级回纯原版）
    vec_kept=[]
    vec_elapsed_ms=0.0
    vec_enabled=False
    try:
        import vector_index
        if vector_index.is_enabled() and seed_ctx["retrieval_budget"] > 0:
            vec_enabled=True
            vt0=time.perf_counter()
            idx=vector_index.get_index()
            vec_raw=idx.search_items(
                base["query_text"],
                allowed_scopes=prepared["allowed_source_scopes"],
                as_of_time=prepared["as_of_time"],
                exclude_session_id=exclude_session_id,
                same_session_exclude_recent_turns=same_session_exclude_recent_turns,
                time_constraints=prepared.get("time_constraints"),
                recovery_terms=recovery_terms,
                top_k=max(seed_ctx["retrieval_budget"] * 5, 28),
            )
            if vec_raw:
                vec_kept,_vec_dropped=retrieval_objects.hard_filter(vec_raw,prepared)
            if soft_tc:
                # 启发式相对时间（如“昨天聊了什么”）补拉窗口内向量候选并去重合并，既不硬砍全历史，又保证纯时间问句优先命中目标时间窗
                vec_soft_raw=idx.search_items(
                    base["query_text"],
                    allowed_scopes=prepared["allowed_source_scopes"],
                    as_of_time=prepared["as_of_time"],
                    exclude_session_id=exclude_session_id,
                    same_session_exclude_recent_turns=same_session_exclude_recent_turns,
                    time_constraints=soft_tc,
                    recovery_terms=recovery_terms,
                    top_k=min(max(seed_ctx["retrieval_budget"], 4), 12),
                )
                if vec_soft_raw:
                    soft_kept,_=retrieval_objects.hard_filter(vec_soft_raw,prepared)
                    seen_vec={str(it.get("object_id") or "") for it in vec_kept}
                    for sit in soft_kept:
                        soid=str(sit.get("object_id") or "")
                        if soid and soid not in seen_vec:
                            vec_kept.append(sit)
                            seen_vec.add(soid)
            try:
                vec_kept.extend(_extra_belief_hits(idx, base["query_text"], prepared, vec_kept))
            except Exception:
                pass  # 独立配额失败不影响已有窗口
            vec_elapsed_ms=round((time.perf_counter()-vt0)*1000.0, 2)
    except Exception:
        vec_kept=[]

    scoring_tc=prepared.get("time_constraints") or soft_tc
    if vec_kept:
        recall_scoring.mark_relevant_beliefs(vec_kept,term_weights)
        lex_pool_budget=max(seed_ctx["retrieval_budget"] * 4, 24)
        lex_ctx=dict(prepared,query_text=base["query_text"],retrieval_budget=lex_pool_budget,
                     time_constraints=scoring_tc)
        # P1(精调): 仅把向量救回且具备词法重叠的 belief 候选并入词法/实体打分，
        # 避免老 belief 因缺席 lex_pool 在 RRF 中被压低，同时避免冗长 chat_window 二次加权挤占精炼事实
        lex_input=list(relevant)
        rel_oids={str(it.get("object_id") or "") for it in lex_input}
        if soft_tc and not lex_input:
            # 纯时间问句（如“昨天聊了什么”，无实词词法命中）让落在软时间窗内的向量候选获得双路共振，优先排前
            for v_item in vec_kept:
                v_oid=str(v_item.get("object_id") or "")
                if v_oid and v_oid not in rel_oids and _in_time_window(v_item, soft_tc):
                    lex_input.append(v_item)
                    rel_oids.add(v_oid)
        for v_item in vec_kept:
            if str(v_item.get("object_kind") or "") != "belief":
                continue
            v_oid=str(v_item.get("object_id") or "")
            if v_oid and v_oid not in rel_oids and (terms & _item_terms(v_item)):
                lex_input.append(v_item)
                rel_oids.add(v_oid)
        ranked=recall_scoring.recall(lex_input,dict(lex_ctx, rare_names=rare))
    else:
        lex_pool_budget=max(seed_ctx["retrieval_budget"] * 4, 24)
        lex_ctx=dict(seed_ctx,query_text=base["query_text"],retrieval_budget=lex_pool_budget,
                     time_constraints=scoring_tc)
        ranked=recall_scoring.recall(relevant,dict(lex_ctx, rare_names=rare))

    # Gate B：CRAG 保守双门低置信拒答（词法与语义向量同时低于安全地板时返回 0 条线索）
    top_lex=max((max(float((it.get("match") or {}).get("score_parts", {}).get("lexical", 0.0)),
                     float((it.get("match") or {}).get("lex_coverage", 0.0)) * recall_scoring.WEIGHTS["lexical"])
                 for it in (ranked.get("items") or [])), default=0.0)
    top_ent=max((float((it.get("match") or {}).get("score_parts", {}).get("entity", 0.0))
                 for it in (ranked.get("items") or [])), default=0.0)
    top_cos=max((float((it.get("match") or {}).get("raw_cosine")
                       or (it.get("match") or {}).get("score_parts", {}).get("vector", 0.0))
                 for it in vec_kept), default=0.0)
    if abstain_active and not has_time_hint and "explicit_recall" not in query_intent:
        min_lex, min_cos, min_cos_solo = _abstain_thresholds()
        low_lex = (top_ent <= 0.0) and (top_lex < min_lex)
        effective_min_cos = min_cos_solo if (top_ent <= 0.0 and top_lex < _ABSTAIN_SOLO_LEX_FLOOR) else min_cos
        low_vec = (top_cos < effective_min_cos) if vec_enabled else True
        if low_lex and low_vec and not reserve:
            return _abstain_response(
                started, queries, query_intent,
                reason="low_confidence",
                detail={
                    "top_lex": round(top_lex, 4),
                    "top_cos": round(top_cos, 4),
                    "min_lex": min_lex,
                    "min_cos": effective_min_cos,
                    "vec_enabled": vec_enabled,
                },
                candidate_budget=candidate_budget,
                candidate_count=len(kept),
                truncated=truncated,
                filtered=filtered,
                vec_enabled=vec_enabled,
                vec_hits=len(vec_kept),
                vec_elapsed_ms=vec_elapsed_ms,
            )

    if vec_kept:
        fused=recall_scoring.fuse_rrf(
            ranked['items'],
            vec_kept,
            budget=seed_ctx["retrieval_budget"],
            dedup=True,
            skip_predicate=skip_predicate,
            query_text=base["query_text"],
        )
        seeds=fused['items']
        rrf_prov=fused['provenance']
        # 把向量召回的新对象补进 candidates 池，确保下游 R02/R04/R05/R06 可正常裁决与渲染
        existing_oids={c['object_id'] for c in candidates}
        for v_item in seeds:
            if v_item['object_id'] not in existing_oids:
                candidates.append(v_item)
                existing_oids.add(v_item['object_id'])
    else:
        lex_items=ranked['items']
        if callable(skip_predicate):
            lex_items=[it for it in lex_items if not skip_predicate(it)]
        seeds=recall_scoring.dedup_diverse_items(lex_items,budget=seed_ctx["retrieval_budget"])
        rrf_prov=None
    if reserve and seed_ctx['retrieval_budget']:
        rid = reserve["object_id"]
        if allow_abstain:
            # One explicit use per name in automatic prompts. Do not cool a
            # second independent quote via a redundant, overlapping window.
            redundant = {oid[6:] for oid, name in confirmed.items() if oid != rid and name == confirmed[rid]}
            seeds = [it for it in seeds if it.get("object_kind") not in ("dialogue_event", "chat_window")
                     or not redundant.intersection(it.get("root_source_ids") or ())]
        if not any(item['object_id'] == rid for item in seeds):
            seeds = seeds[:seed_ctx['retrieval_budget']-1] + [reserve]

    # 轻量扩展 1：同会话邻近轮补查（±1 轮，≤ 25 分钟）+ 进展/矛盾问句跨日低频共词一跳联查
    extra_seeds = []
    adjacent_hits = 0
    cross_day_hits = 0
    if seeds and seed_ctx["retrieval_budget"] > 0:
        existing_oids = {c['object_id'] for c in candidates}
        covered_root_ids = set()
        dialogue_seeds = []
        for s in seeds:
            covered_root_ids.update(str(e) for e in (s.get('root_source_ids') or ()) if e)
            if s.get('object_kind') in ('dialogue_event', 'chat_window') or str(s.get('object_id') or '').startswith(('event:', 'vwin:')):
                dialogue_seeds.append(s)

        extra_cap = 2 if allow_abstain else min(14, max(6, seed_ctx["retrieval_budget"] + 2))
        adj_cap = min(extra_cap, 2 if allow_abstain else seed_ctx["retrieval_budget"])
        hop_cap = min(extra_cap, 1 if allow_abstain else 6)
        adj_anchor_limit = 3 if allow_abstain else min(12, len(dialogue_seeds))
        hop_seed_limit = 2 if allow_abstain else 5

        def _accept_extra_rows(raw_rows, exp_kind, cap):
            accepted = 0
            if not raw_rows or cap <= 0:
                return 0
            wrapped = [_wrap_dialogue_event(r, expansion=exp_kind) for r in raw_rows]
            valid_extra, _ = retrieval_objects.hard_filter(wrapped, prepared)
            for ex_item in valid_extra:
                if len(extra_seeds) >= extra_cap or accepted >= cap:
                    break
                ex_oid = ex_item['object_id']
                ex_roots = {str(e) for e in (ex_item.get('root_source_ids') or ()) if e}
                if ex_oid in existing_oids or (ex_roots and ex_roots.issubset(covered_root_ids)):
                    continue
                if callable(skip_predicate) and skip_predicate(ex_item):
                    continue
                extra_seeds.append(ex_item)
                candidates.append(ex_item)
                existing_oids.add(ex_oid)
                covered_root_ids.update(ex_roots)
                accepted += 1
            return accepted

        if dialogue_seeds and adj_cap > 0:
            try:
                anchor_specs = [
                    {
                        'session': s.get('source_session', ''),
                        'occurred_at': s.get('occurred_at'),
                        'root_source_ids': s.get('root_source_ids') or [],
                    }
                    for s in dialogue_seeds[:adj_anchor_limit]
                ]
                adj_rows = self_model.adjacent_dialogue_events(
                    anchor_specs,
                    prepared['allowed_source_scopes'],
                    window_sec=1500.0,
                    radius=1,
                    max_items=adj_cap,
                    as_of_time=prepared['as_of_time'],
                    exclude_session_id=exclude_session_id,
                    same_session_exclude_recent_turns=same_session_exclude_recent_turns,
                    recovery_terms=recovery_terms,
                    exclude_event_ids=covered_root_ids,
                    require_link=allow_abstain,
                    query_terms=terms,
                )
                adjacent_hits = _accept_extra_rows(adj_rows, 'adjacent', adj_cap)
            except Exception:
                adjacent_hits = 0

        if dialogue_seeds and len(extra_seeds) < extra_cap and is_progression_or_conflict_query(base["query_text"]):
            try:
                hop_rows = self_model.cross_day_shared_term_events(
                    dialogue_seeds[:hop_seed_limit],
                    prepared['allowed_source_scopes'],
                    min_gap_sec=1500.0,
                    max_df=18,
                    min_shared=2,
                    max_items=min(hop_cap, extra_cap - len(extra_seeds)),
                    as_of_time=prepared['as_of_time'],
                    exclude_session_id=exclude_session_id,
                    same_session_exclude_recent_turns=same_session_exclude_recent_turns,
                    recovery_terms=recovery_terms,
                    exclude_event_ids=covered_root_ids,
                )
                cross_day_hits = _accept_extra_rows(hop_rows, 'cross_day_hop', hop_cap)
            except Exception:
                cross_day_hits = 0

        if extra_seeds:
            seeds = list(seeds) + extra_seeds

    edges=association_edges.project_edges(candidates)
    edge_rows=edges.get("edges",edges) if isinstance(edges,dict) else edges
    resolved=ripple_conflicts.resolve_ripple(seeds,edge_rows,items=candidates,
                                             degradation=fetched["degradation"],
                                             max_expanded=max_expanded,
                                             query_intent=query_intent)
    eff_entries = seed_ctx["retrieval_budget"] + len(extra_seeds)
    eff_scenes = max(8, eff_entries)
    rendered=ripple_evidence.render_evidence(resolved,items=candidates,seeds=seeds,
                                             context={"logical_turn_id":base["logical_turn_id"],
                                                      "request_attempt_id":base["request_attempt_id"]},
                                             max_scenes=eff_scenes,
                                             max_entries=eff_entries)
    selected=[]; lines=[]; blocks=[]
    candidate_map={item['object_id']:item for item in candidates}
    seed_rank_map={str(s.get('object_id') or ''): idx for idx, s in enumerate(seeds)}
    keep_asst = is_asking_about_assistant(base["query_text"])
    for scene in rendered.get("scenes") or []:
        entries=scene.get("entries") or []
        for entry in entries:
            text=str(entry.get("restatement") or "").strip()
            oid=entry['object_id']
            cand=candidate_map.get(oid,{})
            if not keep_asst and (cand.get('object_kind') == 'chat_window' or str(oid).startswith('vwin:')):
                text = compact_dialogue_text(
                    text,
                    keep_assistant=False,
                    max_assistant_chars=60,
                    drop_long_assistant=False,
                )
            if len(text) > 400:
                from clue_text import excerpt
                terms = sorted(rare, key=rare.get) + text_tokens.display_terms(base["query_text"])
                if any(term in text.lower() for term in terms):
                    text = excerpt(text, 400, terms)
            if not text:
                continue
            kind=str(entry.get("epistemic_kind") or "inferred")
            label={"experienced":"亲历","reported":"对方说过","looked_up":"查到的资料",
                   "inferred":"尚未证实的旧记录","imagined":"想象材料"}.get(kind,kind)
            block='- [%s] %s' % (label,text)
            score_val=float((cand.get('match') or {}).get('score') or 1.0)
            occ_ts = cand.get('occurred_at')
            blocks.append({'id':oid,'text':block,'score':score_val,'_ts':occ_ts,'_rk':seed_rank_map.get(oid, 10000 + len(blocks))})
            selected.append({"id":oid,"kind":kind,"text":text,
                             "source":"memory_runtime","score":score_val,
                             'object_kind':cand.get('object_kind',''),
                             'source_session':cand.get('source_session',''),
                             'visibility':cand.get('visibility',''),
                             'occurred_at':occ_ts,
                             "root_source_ids":entry.get("root_source_ids") or [],
                             "_rk":seed_rank_map.get(oid, 10000 + len(selected))})
    if reserve:
        for block in blocks:
            if block["id"] == reserve["object_id"]:
                block["_rk"] = min(block["_rk"], 3)
    blocks.sort(key=lambda x: x['_rk'])
    selected.sort(key=lambda x: x['_rk'])
    for b in blocks:
        b.pop('_rk', None)
    for s in selected:
        s.pop('_rk', None)
    world_rows=[]; world_text=""
    wb = _get_worldbook_mod()
    if wb is not None:
        try:
            world_rows=wb.WorldbookStore().search(base["query_text"],limit=2)
            world_text=wb.render_context(world_rows)
        except Exception:
            world_rows=[]; world_text=""
    if world_text and seed_ctx["retrieval_budget"]>0:
        blocks.append({'id':'worldbook:'+world_rows[0]['knowledge_id'],'text':world_text,'score':1})
        selected.extend({"id":r["knowledge_id"],"kind":"looked_up","text":r["content"],
                         "source":"worldbook","score":1,"source_session":"public:knowledge",
                         "visibility":"public","root_source_ids":[r["source_commit"]]}
                        for r in world_rows)
    header='\n\n【本轮主动召回的真实材料】\n'
    footer='\n只在相关时自然使用；未证实记录与助手推测不算已确认事实，明确改口按最新，前后矛盾但未说明改口时并列原话不擅自定论，缺失不补造。'
    import memory_manifest
    kept_blocks,drops=memory_manifest.compose_budget(blocks,max(0,int(max_chars))-len(header)-len(footer))
    kept_ids={x['id'] for x in kept_blocks}
    selected=[x for x in selected if x['id'] in kept_ids or (x['source']=='worldbook' and any(y['id'].startswith('worldbook:') for y in kept_blocks))]
    ordered_kept = _sort_blocks_chronologically(kept_blocks)
    for b in ordered_kept:
        b.pop('_ts', None)
    for b in blocks:
        b.pop('_ts', None)
    body=header+'\n'.join(x['text'] for x in ordered_kept)+footer if ordered_kept else ''
    provenance=dict(rendered.get("provenance") or {})
    provenance.update({"pipeline":"R01-R02-R03-R04-R05-R06","queries":queries,
                       "query_intent":list(query_intent),
                       "candidate_budget":candidate_budget,"candidate_count":len(kept),
                       "candidate_truncated":truncated,"filtered":filtered,
                       "recall":ranked["provenance"],
                       "vector":{"enabled":vec_enabled,"hits":len(vec_kept),"elapsed_ms":vec_elapsed_ms,"rrf":rrf_prov},
                       "expansion":{"adjacent_hits":adjacent_hits,"cross_day_hits":cross_day_hits,"keep_assistant":keep_asst},
                       "abstain":{"abstained":False,"active":abstain_active,"top_lex":round(top_lex,4),"top_cos":round(top_cos,4)},
                       "seconds":round(time.time()-started,4)})
    degradation=list(rendered.get("degradation") or [])
    if truncated:
        degradation.append({"store":"candidate","reason":"truncated",
                            "detail":"%d/%d"%(len(candidates),len(kept))})
    status=rendered.get("status","not_found")
    if degradation:
        status="degraded"
    return {"reserved_quote": reserve["object_id"] if reserve else "",
            "status":status,"items":seeds,"paths":rendered.get("paths",resolved.get("paths",[])),
            "conflicts":resolved.get("conflicts",[]),"scenes":rendered.get("scenes",[]),
            "manifest":rendered.get("manifest",{}),"selected":selected,"dropped":drops,
            "text":body,"degradation":degradation,"provenance":provenance}


def recall_for_turn(session_id,text,*,speaker_id="",self_id="",state=None,now=None,
                    explicit=False,budget=None):
    now=float(now or time.time())
    queries=build_queries(text,speaker_id=speaker_id,state=state,now=now)
    ctx=context_for(session_id,text,speaker_id=speaker_id,now=now,
                    budget=budget if budget is not None else (8 if explicit else 4))
    return recall(ctx,candidate_budget=160 if explicit else 80,queries=queries,
                  max_expanded=4 if explicit else 2,allow_abstain=not explicit)
