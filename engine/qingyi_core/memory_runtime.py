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
            queries.append({'kind':'time', 'text':text,
                            'time_constraints':{'not_before':start.timestamp(), 'not_after':end.timestamp()}})
            break
    if re.search(r"还记得|记得吗|上次|以前|那次|答应|承诺", text):
        queries.append({"kind":"explicit_recall", "text":text, "time_constraints":{}})
    return queries


_PERSON_CUE_RE = re.compile(
    r"是谁|谁说|谁给|谁发|谁提|谁养|谁家|他(?:喜欢|讨厌|说|住|养|是|在)|她(?:喜欢|讨厌|说|住|养|是|在)"
)

# ── CRAG 低置信拒答门（自动每轮注入专用，显式 mind_recall 不受限） ────────
_ABSTAIN_DEFAULT_MIN_LEX = 0.80   # score_parts['lexical'] 下限（满分 3.5，0.80 约等于 22.9% 词法覆盖）
_ABSTAIN_DEFAULT_MIN_COS = 0.58   # bge-small-zh raw_cosine 下限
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
    return max(0.0, min_lex), max(0.0, min_cos)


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


def _candidate_rank(item, terms):
    itoks = _item_terms(item)
    if isinstance(terms, dict):
        overlap = sum(float(w) for tok, w in terms.items() if tok in itoks)
    else:
        overlap = len(terms & itoks)
    is_belief = 0 if item.get("object_kind") == "belief" else 1
    occurred = item.get("occurred_at")
    return (-round(overlap, 4), is_belief, -float(occurred or 0), str(item.get("object_id") or ""))


def _prepare_context(ctx, queries, candidate_budget):
    values = dict(ctx or {})
    values["query_text"] = " ".join(q["text"] for q in queries if q.get("text"))
    values["retrieval_budget"] = max(0, int(candidate_budget))
    constraints = [q['time_constraints'] for q in queries if q.get('time_constraints')]
    if constraints:
        values["time_constraints"] = {"not_before":min(c["not_before"] for c in constraints),
                                      "not_after":max(c["not_after"] for c in constraints)}
    return retrieval_objects.query_context(**values)


def context_for(session_id, query, *, speaker_id="", now=None, budget=4):
    import conversation_state
    scope=conversation_state.normalize_session(session_id)
    allowed=[scope]
    return retrieval_objects.query_context(query_text=query,speaker_person_id=str(speaker_id),
                                           recipient_scope=scope,allowed_source_scopes=allowed,
                                           as_of_time=float(now or time.time()),retrieval_budget=budget)


def recall(ctx, *, candidate_budget=80, queries=None, max_expanded=2, max_chars=2400,
           exclude_session_id=None, skip_predicate=None, allow_abstain=False):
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
    abstain_active=bool(allow_abstain and _abstain_enabled())
    # Gate A：纯寒暄/口水/全停用词短句前置拒答（仅自动每轮注入生效，显式 mind_recall 不受限）
    if abstain_active and not prepared.get("time_constraints") and "explicit_recall" not in query_intent:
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
    try:
        events=self_model.retrieval_events(base["query_text"],prepared['allowed_source_scopes'],
                                           limit=candidate_budget,as_of_time=prepared['as_of_time'],
                                           exclude_session_id=exclude_session_id)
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
    terms=set(term_weights.keys())
    ranked_candidates=sorted(kept,key=lambda item:_candidate_rank(item,term_weights))
    candidates=ranked_candidates[:candidate_budget]
    truncated=len(ranked_candidates)>len(candidates)
    seed_ctx=dict(prepared,retrieval_budget=max(0,int(base["retrieval_budget"])))
    relevant=[item for item in candidates if terms & _item_terms(item)]

    # 旁路语义向量检索（总开关控制 + 异常静默降级回纯原版）
    vec_kept=[]
    vec_elapsed_ms=0.0
    vec_enabled=False
    try:
        import vector_index
        if vector_index.is_enabled() and seed_ctx["retrieval_budget"] > 0:
            vec_enabled=True
            vt0=time.perf_counter()
            vec_raw=vector_index.get_index().search_items(
                base["query_text"],
                allowed_scopes=prepared["allowed_source_scopes"],
                as_of_time=prepared["as_of_time"],
                exclude_session_id=exclude_session_id,
                time_constraints=prepared.get("time_constraints"),
                top_k=max(seed_ctx["retrieval_budget"] * 5, 28),
            )
            vec_elapsed_ms=round((time.perf_counter()-vt0)*1000.0, 2)
            if vec_raw:
                vec_kept,_vec_dropped=retrieval_objects.hard_filter(vec_raw,prepared)
    except Exception:
        vec_kept=[]

    if vec_kept:
        lex_pool_budget=max(seed_ctx["retrieval_budget"] * 4, 24)
        lex_ctx=dict(prepared,query_text=base["query_text"],retrieval_budget=lex_pool_budget)
        # P1(精调): 仅把向量救回且具备词法重叠的 belief 候选并入词法/实体打分，
        # 避免老 belief 因缺席 lex_pool 在 RRF 中被压低，同时避免冗长 chat_window 二次加权挤占精炼事实
        lex_input=list(relevant)
        rel_oids={str(it.get("object_id") or "") for it in lex_input}
        for v_item in vec_kept:
            if str(v_item.get("object_kind") or "") != "belief":
                continue
            v_oid=str(v_item.get("object_id") or "")
            if v_oid and v_oid not in rel_oids and (terms & _item_terms(v_item)):
                lex_input.append(v_item)
                rel_oids.add(v_oid)
        ranked=recall_scoring.recall(lex_input,lex_ctx)
    else:
        lex_pool_budget=max(seed_ctx["retrieval_budget"] * 4, 24)
        lex_ctx=dict(seed_ctx,query_text=base["query_text"],retrieval_budget=lex_pool_budget)
        ranked=recall_scoring.recall(relevant,lex_ctx)

    # Gate B：CRAG 保守双门低置信拒答（词法与语义向量同时低于安全地板时返回 0 条线索）
    top_lex=max((float((it.get("match") or {}).get("score_parts", {}).get("lexical", 0.0))
                 for it in (ranked.get("items") or [])), default=0.0)
    top_ent=max((float((it.get("match") or {}).get("score_parts", {}).get("entity", 0.0))
                 for it in (ranked.get("items") or [])), default=0.0)
    top_cos=max((float((it.get("match") or {}).get("raw_cosine")
                       or (it.get("match") or {}).get("score_parts", {}).get("vector", 0.0))
                 for it in vec_kept), default=0.0)
    if abstain_active and not prepared.get("time_constraints") and "explicit_recall" not in query_intent:
        min_lex, min_cos = _abstain_thresholds()
        low_lex = (top_ent <= 0.0) and (top_lex < min_lex)
        low_vec = (top_cos < min_cos) if vec_enabled else True
        if low_lex and low_vec:
            return _abstain_response(
                started, queries, query_intent,
                reason="low_confidence",
                detail={
                    "top_lex": round(top_lex, 4),
                    "top_cos": round(top_cos, 4),
                    "min_lex": min_lex,
                    "min_cos": min_cos,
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
    edges=association_edges.project_edges(candidates)
    edge_rows=edges.get("edges",edges) if isinstance(edges,dict) else edges
    resolved=ripple_conflicts.resolve_ripple(seeds,edge_rows,items=candidates,
                                             degradation=fetched["degradation"],
                                             max_expanded=max_expanded,
                                             query_intent=query_intent)
    rendered=ripple_evidence.render_evidence(resolved,items=candidates,seeds=seeds,
                                             context={"logical_turn_id":base["logical_turn_id"],
                                                      "request_attempt_id":base["request_attempt_id"]},
                                             max_scenes=max(8, seed_ctx["retrieval_budget"]),
                                             max_entries=seed_ctx["retrieval_budget"])
    selected=[]; lines=[]; blocks=[]
    candidate_map={item['object_id']:item for item in candidates}
    seed_rank_map={str(s.get('object_id') or ''): idx for idx, s in enumerate(seeds)}
    for scene in rendered.get("scenes") or []:
        entries=scene.get("entries") or []
        for entry in entries:
            text=str(entry.get("restatement") or "").strip()
            if not text:
                continue
            kind=str(entry.get("epistemic_kind") or "inferred")
            label={"experienced":"亲历","reported":"对方说过","looked_up":"查到的资料",
                   "inferred":"尚未证实的旧记录","imagined":"想象材料"}.get(kind,kind)
            block='- [%s] %s' % (label,text)
            oid=entry['object_id']
            cand=candidate_map.get(oid,{})
            score_val=float((cand.get('match') or {}).get('score') or 1.0)
            blocks.append({'id':oid,'text':block,'score':score_val,'_rk':seed_rank_map.get(oid, 10000 + len(blocks))})
            selected.append({"id":oid,"kind":kind,"text":text,
                             "source":"memory_runtime","score":score_val,
                             'object_kind':cand.get('object_kind',''),
                             'source_session':cand.get('source_session',''),
                             'visibility':cand.get('visibility',''),
                             'occurred_at':cand.get('occurred_at'),
                             "root_source_ids":entry.get("root_source_ids") or [],
                             "_rk":seed_rank_map.get(oid, 10000 + len(selected))})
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
    footer='\n只在相关时自然使用；未证实记录不能当亲历，冲突与缺失不能补造。'
    import memory_manifest
    kept_blocks,drops=memory_manifest.compose_budget(blocks,max(0,int(max_chars))-len(header)-len(footer))
    kept_ids={x['id'] for x in kept_blocks}
    selected=[x for x in selected if x['id'] in kept_ids or (x['source']=='worldbook' and any(y['id'].startswith('worldbook:') for y in kept_blocks))]
    body=header+'\n'.join(x['text'] for x in kept_blocks)+footer if kept_blocks else ''
    provenance=dict(rendered.get("provenance") or {})
    provenance.update({"pipeline":"R01-R02-R03-R04-R05-R06","queries":queries,
                       "query_intent":list(query_intent),
                       "candidate_budget":candidate_budget,"candidate_count":len(kept),
                       "candidate_truncated":truncated,"filtered":filtered,
                       "recall":ranked["provenance"],
                       "vector":{"enabled":vec_enabled,"hits":len(vec_kept),"elapsed_ms":vec_elapsed_ms,"rrf":rrf_prov},
                       "abstain":{"abstained":False,"active":abstain_active,"top_lex":round(top_lex,4),"top_cos":round(top_cos,4)},
                       "seconds":round(time.time()-started,4)})
    degradation=list(rendered.get("degradation") or [])
    if truncated:
        degradation.append({"store":"candidate","reason":"truncated",
                            "detail":"%d/%d"%(len(candidates),len(kept))})
    status=rendered.get("status","not_found")
    if degradation:
        status="degraded"
    return {"status":status,"items":seeds,"paths":rendered.get("paths",resolved.get("paths",[])),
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