# -*- coding: utf-8 -*-
"""R03 实体、人物、时间与词法的多线索融合打分初召回。

R01（retrieval_objects）把五个库投影成同一种检索描述并做硬过滤；这一层接住
**调用方传来的、已过硬过滤的统一对象**，只做打分、排序、截断。设计边界：

- 纯计算，真只读：本模块不 open 任何文件、不碰任何库，DATA_DIR 的调用时解析
  留在 R01，这里连路径都不出现，自然也没有「import 时冻路径」的问题。
  不 import retrieval_objects：R01 还在 §19.5 只观察阶段，它的静态锁禁止
  bot/ 里任何模块把它接进链路；R03 同样只观察，由调用方把 R01 的 items 喂进来。
- 词法只走系统唯一分词口径 text_tokens（jieba 载她的专属词典 + 汉字二元组 +
  停用词）。不许长第二套分词器：项目实测过统一分词器收益甚微，再长一套口径
  只会把「存了但搜不到」的老问题请回来。
- 分数只是检索排序线索，**不是命题真实性百分比**（R01 已强调）。R01 带来的
  质量信号（grounded/sourced/verified 等）原样保留在 match.source_parts，
  不混进融合分——证据质量是渲染层与矛盾判定（R05）的事，不是初召回排序的事。
- 不做联想遍历（R02/R04）：只对给定候选集打分，不扩散一条边；
  不判矛盾（R05）：不比较任何两条命题，conflicts 永远不产生。

四类线索的原始分都在 [0,1]，乘以 WEIGHTS 得到 match.score_parts 里的贡献，
融合分 = 各贡献之和。权重是排序偏好不是概率：实体最强（查询里显式给出的
指称），人物/词法次之，时间最弱（近期略占优，但旧记忆永不归零——归档不等于
假，历史仍可回顾，X16）。
"""
import math
import re
import time

import text_tokens

CLUES = ('entity', 'person', 'time', 'lexical')
# 压低时间衰减权重、抬高词法精准度，避免近期废话碾压高精准老事实
WEIGHTS = {'entity': 3.0, 'person': 2.0, 'time': 0.35, 'lexical': 3.5}
# 提炼事实（belief）在命中内容/实体时的显式加权，避免被原始流水账挤出前排
BELIEF_BOOST = 0.8
# 时间线索的半衰期：每过 7 天衰减一半，是缓坡不是悬崖。
TIME_HALF_LIFE_SECONDS = 7 * 86400.0
_DEFAULT_BUDGET = 32

# 标准 BM25 词频饱和与文档长度归一化参数
BM25_K1 = 1.2
BM25_B = 0.55

# RRF 多路融合默认参数（高置信精确词法优先 + 保留高余弦跨词语义召回）
RRF_K = 40.0
RRF_LEX_WEIGHT = 1.10
RRF_VEC_WEIGHT = 1.00
RRF_BELIEF_BONUS = 0.006

# 通用中英文否定/约束极性检测（Dense Embedding 对否定极性不敏感，融合时需显式对齐）
_NEGATION_CUE_RE = re.compile(
    r"不要|别[再给把用做吃发提说去]|禁止|严禁|切勿|避免|不可|不能|不允许|不得|禁用|忌口?|拒绝|不吃|不用|不做|不发|不再"
    r"|\b(?:never|avoid|forbid|forbidden|prohibit|prohibited|don't|do\s+not|must\s+not|cannot|can't|no\s+longer)\b",
    re.IGNORECASE,
)
_CONSTRAINT_QUERY_RE = re.compile(
    r"禁忌|忌口?|限制|禁止|严禁|不能|不要|不可|不允许|不得|避免|切勿|注意事项"
    r"|\b(?:never|avoid|forbid|forbidden|prohibit|prohibited|restrict|restriction|don't|do\s+not|must\s+not|cannot|can't)\b",
    re.IGNORECASE,
)


def _budget(ctx):
    """与 R01._budget 同口径：0 是「这条都不要」，不是「没填」。

    R03 不 import R01（只观察阶段的静态锁），口径在这里手工对齐；
    用 or 兜底会把 0 悄悄变成 32。
    """
    value = ctx.get('retrieval_budget')
    return _DEFAULT_BUDGET if value is None else int(value)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _item_text(item):
    """词法/实体匹配用的文本 = 转述 + 原文引用。

    match.clues 里是库标签（belief/group/群号/类目），不是她说的话，
    不进词法匹配，免得「group」这种标签把分数摊平；实体线索单独看标签。
    """
    parts = [str(item.get('restatement') or '')]
    for span in (item.get('evidence_spans') or []):
        if isinstance(span, dict):
            parts.append(str(span.get('quote') or ''))
    return ' '.join(p for p in parts if p)


def _referent_names(ctx):
    """recent_referents 允许是字符串，或带 name/text/aliases 的字典。"""
    names = []
    for ref in (ctx.get('recent_referents') or []):
        if isinstance(ref, dict):
            candidates = [ref.get('name'), ref.get('text')] + list(ref.get('aliases') or [])
        else:
            candidates = [ref]
        for cand in candidates:
            value = str(cand or '').strip()
            if value and value not in names:
                names.append(value)
    return names


def _entity(item, ctx, text):
    """实体线索：查询上下文显式给出的指称，在条目文本或库标签里被点名。

    用子串包含而不是分词：专名（「提弗洛斯」）一旦被切错就再也认不出来，
    显式指称值得一次字面核对。词级重叠归词法线索，不重复计分。
    """
    names = _referent_names(ctx)
    if not names:
        return 0.0
    haystack = text.casefold()
    tags = ' '.join(str(c) for c in (item.get('match') or {}).get('clues') or []).casefold()
    hit = sum(1 for name in names
              if name.casefold() in haystack or name.casefold() in tags)
    return hit / len(names)


def _person(item, ctx):
    """人物线索：speaker_person_id / topic_person_ids 对上条目的会话归属。

    R01 的投影只带会话级的人物身份（private:<QQ>）；事件级 actor 要等
    R02/R04 的边投影才拿得到，这里不假装匹配得更深。群号不是人物：
    group:<群号> 是地点不是人，不参与人物匹配。
    """
    persons = []
    speaker = str(ctx.get('speaker_person_id') or '').strip()
    if speaker:
        persons.append(speaker)
    for pid in (ctx.get('topic_person_ids') or []):
        value = str(pid or '').strip()
        if value and value not in persons:
            persons.append(value)
    if not persons:
        return 0.0
    session = str(item.get('source_session') or '')
    handles = ({seg for seg in session.split(':')[1:] if seg}
               if session.startswith('private:') else set())
    hit = sum(1 for pid in persons if pid in handles)
    return hit / len(persons)


def _time(item, ctx):
    """时间邻近：给了 time_constraints 窗口就以窗口为准，否则看离 as_of 多近。

    不知道发生时间的条目得 0，而不是被当成「刚刚发生」；
    硬过滤（R01）已挡掉未来证据与窗口外条目，这里的距离分支只是防御。
    """
    occurred = item.get('occurred_at')
    if not _is_number(occurred):
        occurred = item.get('recorded_at')
    if not _is_number(occurred):
        return 0.0
    constraints = ctx.get('time_constraints') or {}
    not_before = constraints.get('not_before')
    not_after = constraints.get('not_after')
    if _is_number(not_before) or _is_number(not_after):
        distance = 0.0
        if _is_number(not_before) and occurred < not_before:
            distance = not_before - occurred
        elif _is_number(not_after) and occurred > not_after:
            distance = occurred - not_after
        return math.pow(0.5, max(0.0, distance) / TIME_HALF_LIFE_SECONDS)
    as_of = ctx.get('as_of_time')
    if not _is_number(as_of) or as_of <= 0:
        return 0.0
    age = max(0.0, as_of - occurred)
    return math.pow(0.5, age / TIME_HALF_LIFE_SECONDS)


def _bm25_tf_factor(tf, dl, avgdl, *, k1=BM25_K1, b=BM25_B):
    if tf <= 0:
        return 0.0
    denom = tf + k1 * (1.0 - b + b * (float(dl) / max(1.0, float(avgdl))))
    return (tf * (k1 + 1.0)) / denom if denom > 0.0 else 0.0


def _build_bm25_stats(items, query_tokens):
    """基于候选批内统计文档平均长度 avgdl 与查询词文档频次 df。"""
    n_docs = len(items)
    if n_docs == 0:
        return None
    q_keys = set(query_tokens.keys()) if isinstance(query_tokens, dict) else set(query_tokens or ())
    df = {}
    total_dl = 0
    doc_counts = {}
    for idx, it in enumerate(items):
        counts = text_tokens.token_counts(_item_text(it))
        dl = sum(counts.values())
        doc_counts[idx] = (counts, dl)
        total_dl += dl
        for tok in q_keys:
            if tok in counts:
                df[tok] = df.get(tok, 0) + 1
    avgdl = max(1.0, total_dl / max(1, n_docs))
    return {'N': n_docs, 'avgdl': avgdl, 'df': df, 'doc_counts': doc_counts}


def _lexical_with_coverage(text, query_tokens, *, bm25_stats=None, doc_counts=None):
    """返回 (fused_lexical_score, raw_coverage)：
    - fused_lexical_score：查询覆盖率与标准 BM25（IDF + TF 饱和 + 文档长度归一化）融合，
      既防止长文档仅靠字多淹没精准短句，又保护完整覆盖所有查询词的精确长句不被误压；
    - raw_coverage：原始查询词加权覆盖率 [0, 1]，供 CRAG 拒答门避免因文档偏长产生误拒答。
    """
    if not query_tokens:
        return 0.0, 0.0
    if doc_counts is not None:
        counts, dl = doc_counts
    else:
        counts = text_tokens.token_counts(text)
        dl = sum(counts.values())
    if not counts or dl <= 0:
        return 0.0, 0.0

    if isinstance(query_tokens, dict):
        items_iter = [(tok, float(w)) for tok, w in query_tokens.items() if w > 0]
    else:
        items_iter = [(tok, 1.0) for tok in query_tokens]
    if not items_iter:
        return 0.0, 0.0

    if bm25_stats:
        n_docs = max(1, int(bm25_stats.get('N') or 1))
        avgdl = max(1.0, float(bm25_stats.get('avgdl') or dl))
        df_map = bm25_stats.get('df') or {}
        use_idf = n_docs >= 3
        b_param = BM25_B
    else:
        n_docs = 1
        avgdl = max(float(dl), 32.0)
        df_map = {}
        use_idf = False
        b_param = 0.35

    total_w = 0.0
    hit_w = 0.0
    cov_total = 0.0
    cov_hit = 0.0
    for tok, w in items_iter:
        cov_total += w
        if use_idf:
            df = int(df_map.get(tok, 0))
            idf = 0.25 + math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        else:
            idf = 1.0
        eff_w = w * idf
        total_w += eff_w
        tf = counts.get(tok, 0)
        if tf > 0:
            cov_hit += w
            hit_w += eff_w * _bm25_tf_factor(tf, dl, avgdl, k1=BM25_K1, b=b_param)
    raw_cov = (cov_hit / cov_total) if cov_total > 0.0 else 0.0
    bm25_norm = (hit_w / total_w) if total_w > 0.0 else 0.0
    fused = min(1.30, 0.40 * raw_cov + 0.60 * bm25_norm)
    return fused, raw_cov


def _lexical(text, query_tokens, *, bm25_stats=None, doc_counts=None):
    return _lexical_with_coverage(text, query_tokens, bm25_stats=bm25_stats, doc_counts=doc_counts)[0]


def score_item(item, ctx, *, _bm25_stats=None, _doc_counts=None, _query_tokens=None):
    """给一条 R01 统一对象打融合分。返回副本，绝不改调用方的投影。"""
    row = dict(item)
    match = dict(row.get('match') or {})
    text = _item_text(row)
    if _query_tokens is not None:
        query_tokens = _query_tokens
    else:
        query_tokens = text_tokens.query_terms_weighted(str(ctx.get('query_text') or ''))
        rare_names = ctx.get("rare_names", ())
        for name in rare_names:
            query_tokens[name] = 6.0
    rare_names = ctx.get("rare_names", ())
    lex_score, lex_cov = _lexical_with_coverage(
        text, query_tokens, bm25_stats=_bm25_stats, doc_counts=_doc_counts
    )
    raw = {'entity': _entity(row, ctx, text),
           'person': _person(row, ctx),
           'time': _time(row, ctx),
           'lexical': lex_score}
    if rare_names and any(name in text.lower() for name in rare_names):
        raw["entity"] = max(raw["entity"], 1.0)
    parts = {clue: round(WEIGHTS[clue] * raw[clue], 4) for clue in CLUES}
    clues = [str(c) for c in (match.get('clues') or [])]
    for clue in CLUES:
        if raw[clue] > 0 and clue not in clues:
            clues.append(clue)
    # R01 的质量信号原样保留供溯源，但不进融合分（分数不是真实性百分比）。
    belief_boost = (
        BELIEF_BOOST
        if row.get('object_kind') == 'belief' and (raw['lexical'] > 0 or raw['entity'] > 0)
        else 0.0
    )
    match['source_parts'] = dict(match.get('score_parts') or {})
    match['clues'] = clues
    match['score_parts'] = parts
    match['lex_coverage'] = round(lex_cov, 4)
    match['belief_boost'] = round(belief_boost, 4)
    match['score'] = round(sum(parts.values()) + belief_boost, 4)
    row['match'] = match
    return row


def _occurred(item):
    value = item.get('occurred_at')
    return float(value) if _is_number(value) else 0.0


_GENERIC_TERMS = frozenset(
    "a an and are at do for from has have in is it my of on or the to was we what when where "
    "which who with you your current latest now 当前 目前 现在 最新 "
    "其实 还是 到底 我还 我也 要不 不要 还有 实际 感觉 肯定 但是 出来 不到 这个 那个 咱这".split()
)


def mark_relevant_beliefs(items, weights):
    """Require a direct match on the fact itself, not just its source quote."""
    stop = _GENERIC_TERMS | text_tokens.QUERY_FRAME_STOP_TERMS | text_tokens.stopwords()
    useful = {t: w for t, w in weights.items() if w >= 1 and len(t) >= 2 and t not in stop}
    total = sum(useful.values())
    for item in items:
        if (item.get('object_kind') != 'belief' or item.get('validity') != 'valid'
                or item.get('legacy') or not item.get('current', True)):
            continue
        tokens = text_tokens.tokens(item.get('restatement') or '')
        hits = useful.keys() & tokens
        if not hits:
            continue
        weights_hit = [useful[t] for t in hits]
        cosine = (item.get('match') or {}).get('raw_cosine') or 0
        # 长句可由原始余弦佐证一个实词；通用名称和来源引文不能单独触发保底。
        semantic = cosine >= 0.60 and any(t not in text_tokens._GENERIC_NAMES for t in hits)
        if semantic or sum(weights_hit) >= 0.30 * total or (len(hits) >= 2 and max(weights_hit) > 1):
            item['match'] = dict(item.get('match') or {}, direct_belief_match=True)


def reserve_belief(rows, budget):
    """Keep one matching fact through truncation without altering score order."""
    selected = rows[:budget]
    if budget and len(rows) > budget:
        for i, row in enumerate(rows):
            if (row.get('match') or {}).get('direct_belief_match'):
                if i >= budget:
                    selected[-1] = row
                break
    return selected


def recall(items, ctx):
    """R03 初召回：对给定候选集融合打分、排序、按 retrieval_budget 截断。

    输入应是 R01 硬过滤后的 items（失效/越界/未来证据已在 R01 挡下）；
    这里不再过滤、不扩散、不判矛盾。排序确定性：分数降序，同分按发生时间
    降序，再同按 object_id——同样的输入永远给同样的序列。
    """
    started = time.time()
    ctx = ctx if isinstance(ctx, dict) else {}
    dict_items = [x for x in (items or []) if isinstance(x, dict)]
    query_tokens = text_tokens.query_terms_weighted(str(ctx.get('query_text') or ''))
    for name in ctx.get("rare_names", ()):
        query_tokens[name] = 6.0
    bm25_stats = _build_bm25_stats(dict_items, query_tokens) if dict_items else None
    doc_counts_map = bm25_stats['doc_counts'] if bm25_stats else {}
    rows = [
        score_item(x, ctx, _bm25_stats=bm25_stats, _doc_counts=doc_counts_map.get(idx), _query_tokens=query_tokens)
        for idx, x in enumerate(dict_items)
    ]
    rows.sort(key=lambda r: (-r['match']['score'], -_occurred(r),
                             str(r.get('object_id') or '')))
    budget = max(0, _budget(ctx))
    selected = reserve_belief(rows, budget)
    coverage = {clue: sum(1 for r in rows if r['match']['score_parts'][clue] > 0)
                for clue in CLUES}
    return {
        'items': selected,
        'provenance': {
            'candidates': len(rows), 'selected': len(selected),
            'over_budget': len(rows) - len(selected), 'budget': budget,
            'weights': dict(WEIGHTS), 'clue_coverage': coverage, 'expanded': 0,
            'seconds': round(time.time() - started, 4),
            'limitations': ('R03 只做多线索融合打分初召回：无联想遍历(R02/R04)、'
                            '无矛盾判定(R05)；分数只是检索排序线索，'
                            '不是命题真实性百分比。',),
        },
    }


def _item_root_ids(item):
    roots = {str(r).strip() for r in (item.get('root_source_ids') or ()) if str(r).strip()}
    oid = str(item.get('object_id') or '')
    if oid.startswith('event:') and oid[6:]:
        roots.add(oid[6:])
    return roots


def _text_jaccard(toks_a, toks_b):
    if not toks_a or not toks_b:
        return 0.0
    inter = len(toks_a & toks_b)
    if inter == 0:
        return 0.0
    union = len(toks_a | toks_b)
    return inter / union if union > 0 else 0.0


def dedup_diverse_items(items, *, budget=_DEFAULT_BUDGET, window_seconds=3600.0, text_sim_threshold=0.65):
    """单次检索结果的多样性去重：
    1) 共享 root_source_ids（重叠滑窗/同根源 belief 与 event）只留最高分 1 条；
    2) 同一会话 60 分钟内的 chat_window / dialogue_event 只留最高分 1 条，防止单场旧聊霸榜；
    3) 文本 2-gram Jaccard 过高（>= 0.65）的近重复候选只留最高分 1 条；
    4) 若严格去重后不足 budget 条，从被跳过候选中按原分顺位放宽补足。
    """
    budget = max(0, int(budget))
    if budget == 0 or not items:
        return []

    # Both lexical and RRF paths reach this point after cooldown filtering.
    # Promote only one fact before chat/root dedup can consume its slot.
    # 补捞的六条只竞争一个保底位，剩余候选留到常规混排不足时补位。
    if any(row.get('object_kind') == 'chat_window' for row in items):
        items = sorted(items, key=lambda row: bool((row.get('match') or {}).get('belief_quota')))
    if items[0].get('object_kind') in ('chat_window', 'dialogue_event'):
        direct = (row for row in items if (row.get('match') or {}).get('direct_belief_match'))
        best = max(direct, key=lambda row: row['match'].get('raw_cosine', 0), default=None)
        if best:
            items = [best] + [row for row in items if row is not best]

    kept = []
    deferred = []
    kept_chat_roots = set()
    kept_belief_roots = set()
    kept_episodes = []  # [(session, occurred_at)]
    kept_toks = []

    for item in items:
        if len(kept) >= budget:
            break
        kind = str(item.get('object_kind') or '')
        is_belief = kind == 'belief'
        is_chat = kind in ('chat_window', 'dialogue_event')
        roots = _item_root_ids(item)

        # 重叠滑窗/同源事件去重；belief 覆盖底层 event 去重；两条不同 belief 共享同源事件时允许并存供渲染层同根合并
        if roots:
            if is_chat and (roots & (kept_chat_roots | kept_belief_roots)):
                deferred.append(item)
                continue

        occ = _occurred(item)
        sess = str(item.get('source_session') or '')
        if is_chat and occ > 0 and window_seconds > 0:
            same_episode = any(
                (not sess or not psess or sess == psess) and abs(occ - pocc) <= window_seconds
                for psess, pocc in kept_episodes
            )
            if same_episode:
                deferred.append(item)
                continue

        itoks = text_tokens.tokens(str(item.get('restatement') or ''))
        if itoks and text_sim_threshold > 0:
            near_dup = any(_text_jaccard(itoks, ptoks) >= text_sim_threshold for ptoks in kept_toks)
            if near_dup:
                deferred.append(item)
                continue

        kept.append(item)
        if is_belief:
            kept_belief_roots.update(roots)
        else:
            kept_chat_roots.update(roots)
        if is_chat and occ > 0:
            kept_episodes.append((sess, occ))
        if itoks:
            kept_toks.append(itoks)

    # 有效结果不足 budget 时放宽兜底（仍跳过重叠 chat 滑窗）
    if len(kept) < budget and deferred:
        for item in deferred:
            if len(kept) >= budget:
                break
            kind = str(item.get('object_kind') or '')
            roots = _item_root_ids(item)
            if kind in ('chat_window', 'dialogue_event') and roots and (roots & (kept_chat_roots | kept_belief_roots)):
                continue
            kept.append(item)
            if kind == 'belief':
                kept_belief_roots.update(roots)
            else:
                kept_chat_roots.update(roots)

    return kept


def fuse_rrf(lex_items, vec_items, *, budget=_DEFAULT_BUDGET, k=RRF_K, dedup=True, skip_predicate=None, query_text=''):
    """RRF（Reciprocal Rank Fusion）多路融合：将词法/Ripple 初召回与旁路向量召回合并排序。

    原则：
      - 精确词法与实体命中享有更高权重，避免低相关语义向量反杀精确词法冠军；
      - 否定/约束极性感知：查询含否定或约束意图时，对齐候选极性并优先信任词法信号；
      - 当单个词法 event:<id> 被向量 chat_window 覆盖时合并为单条目并叠加双路排名，避免重复占坑；
      - 融合后执行同场次/重叠滑窗/高相似多样性去重（不足 budget 时放宽兜底）；
      - 纯计算无 IO，绝不修改调用方传入对象。
    """
    started = time.time()
    budget = max(0, int(budget))
    k = max(1.0, float(k))
    q_str = str(query_text or '')
    query_has_neg = bool(q_str and _NEGATION_CUE_RE.search(q_str))
    query_has_constraint = query_has_neg or bool(q_str and _CONSTRAINT_QUERY_RE.search(q_str))

    entries = {}
    event_to_key = {}

    for rank_idx, raw in enumerate(lex_items or (), start=1):
        if not isinstance(raw, dict):
            continue
        oid = str(raw.get('object_id') or '')
        if not oid or oid in entries:
            continue
        row = dict(raw)
        row['match'] = dict(raw.get('match') or {})
        entries[oid] = {
            'item': row,
            'lex_rank': rank_idx,
            'lex_score': float(row['match'].get('score') or 0.0),
            'lex_parts': dict(row['match'].get('score_parts') or {}),
            'vec_rank': None,
            'vec_score': 0.0,
        }
        if oid.startswith('event:') and oid[6:]:
            event_to_key[oid[6:]] = oid

    for rank_idx, raw in enumerate(vec_items or (), start=1):
        if not isinstance(raw, dict):
            continue
        oid = str(raw.get('object_id') or '')
        if not oid:
            continue
        vmatch = raw.get('match') or {}
        vscore = float(vmatch.get('vector_score') or (vmatch.get('score_parts') or {}).get('vector') or 0.0)
        vrank = int(vmatch.get('vector_rank') or rank_idx)

        if oid in entries:
            ent = entries[oid]
            # 同一信念在词法路已有副本，保留向量路核验过的命题命中。
            for key in ('direct_belief_match', 'raw_cosine', 'belief_quota'):
                if key in vmatch:
                    ent['item']['match'][key] = vmatch[key]
            if ent['vec_rank'] is None or vrank < ent['vec_rank']:
                ent['vec_rank'] = vrank
                ent['vec_score'] = max(ent['vec_score'], vscore)
            continue

        # 若向量 chat_window 覆盖了词法命中的单条 event，合并二者并承接最优词法排名
        matched_lex_key = None
        if raw.get('object_kind') == 'chat_window':
            for rid in (raw.get('root_source_ids') or ()):
                cand_key = event_to_key.get(str(rid))
                if cand_key and cand_key in entries:
                    if matched_lex_key is None or entries[cand_key]['lex_rank'] < entries[matched_lex_key]['lex_rank']:
                        matched_lex_key = cand_key

        row = dict(raw)
        row['match'] = dict(vmatch)
        if matched_lex_key is not None:
            lex_ent = entries.pop(matched_lex_key)
            for rid in (raw.get('root_source_ids') or ()):
                event_to_key[str(rid)] = oid
            entries[oid] = {
                'item': row,
                'lex_rank': lex_ent['lex_rank'],
                'lex_score': lex_ent['lex_score'],
                'lex_parts': lex_ent['lex_parts'],
                'vec_rank': vrank,
                'vec_score': vscore,
            }
        else:
            entries[oid] = {
                'item': row,
                'lex_rank': None,
                'lex_score': 0.0,
                'lex_parts': {},
                'vec_rank': vrank,
                'vec_score': vscore,
            }

    scored = []
    for oid, ent in entries.items():
        item = ent['item']
        is_belief = item.get('object_kind') == 'belief'
        lex_rank = ent['lex_rank']
        vec_rank = ent['vec_rank']
        vec_score = ent['vec_score']
        lex_parts = ent['lex_parts']
        lex_signal = float(lex_parts.get('lexical', 0.0)) + float(lex_parts.get('entity', 0.0))

        lex_contrib = 0.0
        if lex_rank is not None:
            if lex_signal >= 2.1:
                lex_q = 1.38
            elif lex_signal >= 1.4:
                lex_q = 1.12
            elif lex_signal >= 0.8:
                lex_q = 0.95
            else:
                lex_q = 0.65
            if query_has_neg:
                lex_q *= 1.18
            lex_contrib = (RRF_LEX_WEIGHT * lex_q) / (k + lex_rank)

        vec_contrib = 0.0
        if vec_rank is not None:
            vec_q = max(0.35, min(1.30, (vec_score - 0.25) / 0.32))
            if lex_rank is None and vec_score < 0.50:
                vec_q *= 0.80
            vec_contrib = (RRF_VEC_WEIGHT * vec_q) / (k + vec_rank)

        if query_has_constraint:
            item_has_neg = bool(_NEGATION_CUE_RE.search(_item_text(item)))
            if item_has_neg:
                lex_contrib *= 1.25
                vec_contrib *= 1.15
            elif lex_rank is None or lex_signal < 1.5:
                vec_contrib *= 0.70

        belief_bonus = 0.0
        if is_belief and (
            (lex_rank is not None and lex_signal > 0.0)
            or (vec_rank is not None and vec_score >= 0.44)
        ):
            belief_bonus = RRF_BELIEF_BONUS

        rrf_score = round(lex_contrib + vec_contrib + belief_bonus, 6)
        match = dict(item.get('match') or {})
        parts = dict(match.get('score_parts') or {})
        parts['rrf'] = rrf_score
        if vec_rank is not None:
            parts['vector'] = round(vec_score, 4)
        clues = list(match.get('clues') or [])
        if vec_rank is not None and 'vector' not in clues:
            clues.append('vector')
        match['clues'] = clues
        match['score_parts'] = parts
        match['rrf_score'] = rrf_score
        match['lex_rank'] = lex_rank
        match['vec_rank'] = vec_rank
        match['vector_score'] = round(vec_score, 4) if vec_rank is not None else 0.0
        match['score'] = rrf_score
        item['match'] = match
        scored.append((rrf_score, 0 if is_belief else 1, -_occurred(item), oid, item))

    scored.sort(key=lambda t: (-t[0], t[1], t[2], t[3]))
    ordered_items = [t[4] for t in scored]
    skipped_by_cooldown = 0
    if callable(skip_predicate):
        filtered_items = []
        for it in ordered_items:
            if skip_predicate(it):
                skipped_by_cooldown += 1
                continue
            filtered_items.append(it)
        ordered_items = filtered_items

    if dedup:
        selected = dedup_diverse_items(ordered_items, budget=budget)
    else:
        selected = ordered_items[:budget]

    return {
        'items': selected,
        'provenance': {
            'rrf_k': k,
            'lex_count': len(lex_items or ()),
            'vec_count': len(vec_items or ()),
            'merged_count': len(entries),
            'cooldown_skipped': skipped_by_cooldown,
            'selected': len(selected),
            'seconds': round(time.time() - started, 4),
        },
    }
