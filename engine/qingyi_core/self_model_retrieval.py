# -*- coding: utf-8 -*-
"""self_model 只读检索与跨日/邻近对话窗口查询模块。"""
from __future__ import annotations

import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import text_tokens as _tt


def _sm():
    import self_model as sm
    return sm


def retrieval_beliefs(limit=200, *, query="", strict=False, belief_ids=None):
    """只读取出当前有效信念及其逐命题原句，供统一检索适配器（R01）。

    不写账本、不建人物。撤回/失效的信念不返回；它的证据事件若被撤回，
    对应 span 也一并剔除——旧投影不许把已撤回的依据复活（X06）。
    """
    c = None
    try:
        c = _sm()._ro_db()
        if c is None:
            return []
        sql = f"SELECT b.* FROM belief b WHERE {_sm().ACTIVE_BELIEF_SQL}"
        params = []
        if belief_ids is not None:
            if not belief_ids:
                return []
            # Keep one global ORDER BY / LIMIT even for large candidate sets.
            sql += " AND b.id IN (SELECT value FROM json_each(?))"
            params.append(_sm()._j(list(belief_ids)))
        terms = []
        if query:
            import text_tokens
            terms = text_tokens.query_core_terms(query, limit=24)
        if terms:
            like_patterns = [
                "%" + x.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
                for x in terms
            ]
            sql += (" AND (" + " OR ".join(
                ["b.proposition LIKE ? ESCAPE '\\'"] * len(like_patterns)) + ")")
            params.extend(like_patterns)
            hit_expr = " + ".join(
                ["CASE WHEN b.proposition LIKE ? ESCAPE '\\' THEN 1 ELSE 0 END"] * len(like_patterns)
            )
            sql += f" ORDER BY ({hit_expr}) DESC, b.last_ts DESC LIMIT ?"
            params.extend(like_patterns)
        else:
            sql += " ORDER BY b.last_ts DESC LIMIT ?"
        params.append(max(0, int(limit)))
        beliefs = [dict(r) for r in c.execute(sql, params).fetchall()]
        spans = {row['id']: [] for row in beliefs}
        supports = {row['id']: [] for row in beliefs}
        batch_size = 400
        for start in range(0, len(beliefs), batch_size):
            ids = [row['id'] for row in beliefs[start:start + batch_size]]
            ph = ','.join('?' for _ in ids)
            for span in c.execute(
                    f"SELECT * FROM claim_span WHERE belief_id IN ({ph}) "
                    "ORDER BY belief_id,event_id,span_start", ids):
                spans[span['belief_id']].append(dict(span))
            # Preserve missing/withdrawn refs to distinguish invalidated from unbound.
            for ref in c.execute(
                    "SELECT be.belief_id,be.event_id,e.id,e.payload,e.session,e.visibility "
                    "FROM belief_evidence be LEFT JOIN event e ON e.id=be.event_id "
                    "AND NOT EXISTS (SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id) "
                    f"WHERE be.belief_id IN ({ph}) AND be.relation='support' "
                    "ORDER BY be.belief_id,be.event_id", ids):
                supports[ref['belief_id']].append(ref)

        out = []
        for row in beliefs:
            refs = supports[row['id']]
            live, sessions, visibilities = [], [], []
            for event in refs:
                if event['id'] is None:
                    continue
                payload = _sm()._uj(event['payload'], {})
                if payload.get('synthetic') or payload.get('evidence_origin') == 'verification':
                    continue
                live.append(str(event['event_id']))
                sessions.append(str(event['session'] or ''))
                visibilities.append(str(event['visibility'] or 'private'))
            live_ids = set(live)
            row['evidence_event_ids'] = live
            row['evidence_spans'] = [s for s in spans[row['id']] if s['event_id'] in live_ids]
            row['invalidated'] = not live and bool(refs)
            row['source_sessions'] = sorted(set(s for s in sessions if s))
            row['visibility'] = ('private' if 'private' in visibilities
                                 else 'group' if 'group' in visibilities
                                 else 'private' if not visibilities else 'public')
            out.append(row)
        return out
    except Exception:
        if strict:
            raise
        return []
    finally:
        if c is not None:
            c.close()


def _is_synthetic_noise_text(text):
    import text_tokens
    return text_tokens.is_synthetic_noise_text(text)


SAME_SESSION_EXCLUDE_RECENT_TURNS = 30


def _session_turn_key(row, sid):
    payload = _sm()._uj(row['payload'], {})
    if payload.get('synthetic') or payload.get('evidence_origin') == 'verification':
        return None
    explicit = str(payload.get('session_id') or '').strip()
    turn = str(payload.get('turn_id') or '').strip()
    dedupe = str(row['dedupe'] or '').strip()
    # 显式窗口优先，旧记录才从范围、轮次前缀或去重键识别窗口。
    if explicit:
        if explicit != sid:
            return None
    elif not (str(row['session']).strip() == sid or turn == sid
              or turn.startswith(sid + ':') or dedupe.startswith('turn:' + sid + ':')):
        return None
    if not turn and dedupe.startswith('turn:'):
        turn = re.sub(r':(?:user|assistant)$', '', dedupe[5:])
    return ('turn', turn) if turn else ('event', row['id'])


def recent_session_event_ids(conn, candidates, session_id, as_of_time, same_session_exclude_recent_turns=None,
                             recovery_terms=()):
    """只屏蔽候选中的近期原文。按全会话的轮次计数，不能只数命中查询的事件。"""
    sid = str(session_id or '').strip()
    if not sid:
        return set()
    count = same_session_exclude_recent_turns
    if count is None:
        count = os.getenv('QINGYI_SAME_SESSION_EXCLUDE_RECENT_TURNS',
                          os.getenv('SAME_SESSION_EXCLUDE_RECENT_TURNS', SAME_SESSION_EXCLUDE_RECENT_TURNS))
    try:
        count = int(count)
    except (TypeError, ValueError, OverflowError):
        count = SAME_SESSION_EXCLUDE_RECENT_TURNS
    if count <= 0:
        return set()

    matches = [(row, key) for row in candidates if (key := _session_turn_key(row, sid))]
    if not matches:
        return set()
    # 沿时间索引倒序读到第 N 个不同轮次或最早的候选即止。同轮预落账和回复共用键。
    earliest = min(row['ts'] for row, _ in matches)
    recent = set()
    for row in conn.execute("""
        SELECT id, session, payload, dedupe FROM event
        WHERE kind IN ('group_message','private_message') AND ts BETWEEN ? AND ?
        ORDER BY ts DESC, rowid DESC
    """, (earliest, as_of_time)):
        key = _session_turn_key(row, sid)
        if key:
            recent.add(key)
            if len(recent) == count:
                break
    import text_tokens
    return {row['id'] for row, key in matches if row['ts'] > as_of_time or (
        key in recent and not (recovery_terms and text_tokens.recovery_match(
            _sm()._uj(row['payload'], {}).get('text'), recovery_terms)))}




def start_event_index():
    from event_index import EventIndex
    _sm()._event_index = EventIndex(_sm()._db_path())
    _sm()._event_index.start()
    return _sm()._event_index


def retrieval_events(query, scopes, *, limit=80, as_of_time=None, exclude_session_id=None,
                     same_session_exclude_recent_turns=None, recovery_terms=(), literal=False):
    import text_tokens
    terms = [query] if literal else text_tokens.query_core_terms(query, limit=24)
    want = max(0, int(limit))
    if not terms or not scopes or want == 0:
        return []
    at = time.time() if as_of_time is None else float(as_of_time)
    sql_limit = min(max(want * 4, want + 120), 600)
    c=_sm()._ro_db()
    if c is None:
        return []
    try:
        like_patterns = [
            '%' + x.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_') + '%'
            for x in terms
        ]
        scope_sql=' OR '.join(['session=?']*len(scopes))
        text_sql=' OR '.join(["payload LIKE ? ESCAPE '\\'"]*len(like_patterns))
        valid = (" AND kind IN ('group_message','private_message') AND ts<=? "
                 f"AND e.id NOT IN ({_sm().HISTORICAL_EVENTS_SQL}) "
                 "AND NOT EXISTS (SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id) ")
        rows = None
        if _sm()._event_index is not None and _sm()._event_index.path == Path(_sm()._db_path()).resolve():
            def fetch(conn, scores):
                if not scores:
                    return []
                return conn.execute(
                    "SELECT e.* FROM json_each(?) hit CROSS JOIN event e ON e.rowid=CAST(hit.key AS INTEGER) "
                    "WHERE ("+scope_sql+")"+valid+
                    "ORDER BY hit.value DESC, e.ts DESC, e.rowid ASC LIMIT ?",
                    [_sm()._j(scores), *scopes, at, sql_limit]).fetchall()
            try:
                rows = _sm()._event_index.lookup(terms, fetch)
            except Exception:
                rows = None
        if rows is None:
            from event_index import bm25_tf_norm
            cnt_row = c.execute(
                "SELECT COUNT(*), COALESCE(SUM(LENGTH(CAST(payload AS BLOB))), 0) "
                "FROM event WHERE kind IN ('group_message','private_message')"
            ).fetchone()
            avgdl = float(cnt_row[1] or 0) / max(1, int(cnt_row[0] or 0))
            params=list(scopes)+like_patterns+[at]
            cand_rows=c.execute(
                "SELECT e.rowid AS _bm25_rowid, CAST(e.payload AS BLOB) AS _bm25_raw, e.* "
                "FROM event e WHERE ("+scope_sql+") AND ("+text_sql+") "+valid,
                params,
            ).fetchall()
            needles = [t.encode().lower() for t in terms]
            scored = []
            for r in cand_rows:
                raw_clean = r['_bm25_raw'].partition(b'\0')[0]
                lower = raw_clean.lower()
                dl = len(raw_clean)
                sc = 0.0
                for needle in needles:
                    tf = lower.count(needle)
                    if tf > 0:
                        sc += bm25_tf_norm(tf, dl, avgdl)
                scored.append((-round(sc, 6), -r['ts'], r['_bm25_rowid'], r))
            scored.sort(key=lambda t: (t[0], t[1], t[2]))
            rows = [t[3] for t in scored[:sql_limit]]
        excluded = recent_session_event_ids(c, rows, exclude_session_id, at, same_session_exclude_recent_turns, recovery_terms)
        result=[]
        for row in rows:
            if row['id'] in excluded:
                continue
            item=dict(row)
            item.pop('_bm25_rowid', None)
            item.pop('_bm25_raw', None)
            payload=_sm()._uj(item['payload'],{})
            if payload.get('synthetic') or payload.get('evidence_origin')=='verification':
                continue
            text=str(payload.get('text') or '')
            if _is_synthetic_noise_text(text):
                continue
            item['text']=text
            result.append(item)
            if len(result) >= want:
                break
        return result
    finally:
        c.close()


_ASSISTANT_SPEAKERS = frozenset({'assistant', 'self', 'agent', 'qingyi', '清漪'})
_ADJACENT_FOLLOW_RE = re.compile(
    r"^(?:后来|还有|对了|结果|不过|改成|不对|就是|我说错|她说|他说|然后|上回|补充|另外|顺便|其实|但是|可是|要是|如果)"
)


def _is_assistant_speaker(speaker):
    return str(speaker or '').strip().lower() in _ASSISTANT_SPEAKERS


def adjacent_dialogue_events(
    anchors,
    scopes,
    *,
    window_sec=1500.0,
    radius=1,
    max_items=6,
    as_of_time=None,
    exclude_session_id=None,
    same_session_exclude_recent_turns=None,
    recovery_terms=(),
    exclude_event_ids=(),
    require_link=False,
    query_terms=(),
):
    """按高分对话种子补查同会话前后相邻 ±radius 轮（时间差 ≤ window_sec），优先返回用户原话。

    只读查询，严格遵守 scope / as_of_time / 撤回 / 合成过滤 / 同会话近期轮排除。
    """
    want = max(0, int(max_items))
    rad = max(1, int(radius))
    if not anchors or not scopes or want == 0:
        return []
    at = time.time() if as_of_time is None else float(as_of_time)
    win = max(60.0, float(window_sec))
    allowed_scopes = set(scopes)
    excluded_ids = {str(x) for x in (exclude_event_ids or ()) if x}

    c = _sm()._ro_db()
    if c is None:
        return []
    try:
        valid = (
            " AND kind IN ('group_message','private_message') AND ts<=? "
            f"AND e.id NOT IN ({_sm().HISTORICAL_EVENTS_SQL}) "
            "AND NOT EXISTS (SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id) "
        )
        picked = []
        picked_ids = set(excluded_ids)
        seen_turn_keys = set()

        for anchor_rank, anchor in enumerate(anchors):
            sess = str(anchor.get('session') or '').strip()
            occ = anchor.get('occurred_at')
            anchor_eids = {str(e) for e in (anchor.get('root_source_ids') or ()) if e}
            if not sess or sess not in allowed_scopes:
                continue
            if not isinstance(occ, (int, float)) or isinstance(occ, bool) or occ <= 0:
                continue
            lo = max(0.0, float(occ) - win)
            hi = min(at, float(occ) + win)
            rows = c.execute(
                "SELECT e.rowid AS _rw, e.* FROM event e "
                "WHERE e.session=? AND e.ts BETWEEN ? AND ? " + valid +
                "ORDER BY e.ts ASC, e.rowid ASC LIMIT 120",
                (sess, lo, hi, at),
            ).fetchall()
            if not rows:
                continue
            sess_excluded = recent_session_event_ids(
                c, rows, exclude_session_id, at, same_session_exclude_recent_turns, recovery_terms
            )

            # 按轮次归组（同 turn_id 归为一轮；无 turn_id 时每条用户消息开新轮）
            turns = []
            turn_index_by_key = {}
            for row in rows:
                eid = str(row['id'])
                if eid in sess_excluded:
                    continue
                payload = _sm()._uj(row['payload'], {})
                if payload.get('synthetic') or payload.get('evidence_origin') == 'verification':
                    continue
                text = str(payload.get('text') or '').strip()
                if not text or _is_synthetic_noise_text(text):
                    continue
                tid = str(payload.get('turn_id') or '').strip()
                speaker = str(payload.get('speaker') or '')
                is_asst = _is_assistant_speaker(speaker)
                if tid:
                    tkey = f"tid:{tid}"
                else:
                    # 无 turn_id 时：助手回复尽量挂到刚过去 15 秒内的上一轮，否则独立成轮
                    if is_asst and turns and (float(row['ts']) - turns[-1]['ts']) <= 15.0:
                        tkey = turns[-1]['key']
                    else:
                        tkey = f"rw:{row['_rw']}"
                if tkey not in turn_index_by_key:
                    turn_index_by_key[tkey] = len(turns)
                    turns.append({
                        'key': tkey,
                        'ts': float(row['ts']),
                        'eids': set(),
                        'user_row': None,
                        'first_row': None,
                    })
                t_obj = turns[turn_index_by_key[tkey]]
                t_obj['eids'].add(eid)
                item_dict = dict(row)
                item_dict.pop('_rw', None)
                item_dict['text'] = text
                item_dict['_speaker'] = speaker
                if t_obj['first_row'] is None:
                    t_obj['first_row'] = item_dict
                if not is_asst and t_obj['user_row'] is None:
                    t_obj['user_row'] = item_dict

            if not turns:
                continue

            # 找出锚点覆盖的轮次下标
            anchor_indices = [
                idx for idx, t_obj in enumerate(turns)
                if t_obj['eids'] & anchor_eids
            ]
            if not anchor_indices:
                # 兜底：找最接近 occurred_at 的轮次
                best_idx = min(range(len(turns)), key=lambda i: abs(turns[i]['ts'] - float(occ)))
                if abs(turns[best_idx]['ts'] - float(occ)) <= 5.0:
                    anchor_indices = [best_idx]
            if not anchor_indices:
                continue

            anchor_idx_set = set(anchor_indices)
            # 先看 +1 后看 -1（后续补充/改口常在下一轮，跨轮指代前情常在上一轮）
            deltas = []
            for d in range(1, rad + 1):
                deltas.extend((d, -d))
            q_terms_set = {str(t).lower() for t in (query_terms or ()) if len(str(t)) >= 2}
            for a_idx in anchor_indices:
                a_ts = turns[a_idx]['ts']
                for delta in deltas:
                    n_idx = a_idx + delta
                    if not (0 <= n_idx < len(turns)) or n_idx in anchor_idx_set:
                        continue
                    nb = turns[n_idx]
                    if abs(nb['ts'] - a_ts) > win:
                        continue
                    if (sess, nb['key']) in seen_turn_keys:
                        continue
                    rep = nb['user_row'] or nb['first_row']
                    if not rep:
                        continue
                    rep_id = str(rep['id'])
                    if rep_id in picked_ids:
                        continue
                    # 过短纯应答跳过，避免补入无信息量的“好的/嗯嗯”
                    rep_text = rep['text'].strip()
                    if len(rep_text) < 4:
                        continue
                    if require_link:
                        low_nb = rep_text.lower()
                        has_follow = bool(_ADJACENT_FOLLOW_RE.search(rep_text))
                        has_q_hit = any(qt in low_nb for qt in q_terms_set)
                        if not (has_follow or has_q_hit):
                            continue
                    seen_turn_keys.add((sess, nb['key']))
                    picked_ids.add(rep_id)
                    rep['_anchor_rank'] = anchor_rank
                    rep['_delta_turn'] = delta
                    picked.append(rep)
                    if len(picked) >= want:
                        return picked
        return picked
    finally:
        c.close()


def cross_day_shared_term_events(
    seed_items,
    scopes,
    *,
    min_gap_sec=1500.0,
    max_df=15,
    min_shared=2,
    max_items=4,
    as_of_time=None,
    exclude_session_id=None,
    same_session_exclude_recent_turns=None,
    recovery_terms=(),
    exclude_event_ids=(),
):
    """进展/矛盾/变更类问句专用：对 Top 种子做跨日低频共词一跳联查。

    从高分种子抽取实词，在同授权范围内找与种子共享 >= min_shared 个低频实词
    （文档频次 <= max_df）且时间相隔 >= min_gap_sec 的历史事件，用于把旧约定与后续改口成对捞出。
    """
    import text_tokens

    want = max(0, int(max_items))
    if not seed_items or not scopes or want == 0:
        return []
    at = time.time() if as_of_time is None else float(as_of_time)
    excluded_ids = {str(x) for x in (exclude_event_ids or ()) if x}

    # 为每个种子提取实词集合（长度 >= 2 的核心词）
    seed_profiles = []
    all_terms = []
    seen_terms = set()
    for rank, s in enumerate(seed_items[:5]):
        text = str(s.get('restatement') or s.get('text') or '').strip()
        if not text:
            continue
        raw_terms = [t for t in text_tokens.query_core_terms(text, limit=16) if len(t) >= 2]
        if len(raw_terms) < min_shared:
            continue
        seed_profiles.append({
            'rank': rank,
            'ts': float(s.get('occurred_at') or 0.0),
            'terms': set(raw_terms),
            'roots': {str(e) for e in (s.get('root_source_ids') or ()) if e},
        })
        for t in raw_terms:
            if t not in seen_terms:
                seen_terms.add(t)
                all_terms.append(t)
                if len(all_terms) >= 24:
                    break
        if len(all_terms) >= 24:
            break

    if not seed_profiles or len(all_terms) < min_shared:
        return []

    c = _sm()._ro_db()
    if c is None:
        return []
    try:
        scope_sql = ' OR '.join(['session=?'] * len(scopes))
        like_patterns = [
            '%' + x.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_') + '%'
            for x in all_terms
        ]
        text_sql = ' OR '.join(["payload LIKE ? ESCAPE '\\'"] * len(like_patterns))
        valid = (
            " AND kind IN ('group_message','private_message') AND ts<=? "
            f"AND e.id NOT IN ({_sm().HISTORICAL_EVENTS_SQL}) "
            "AND NOT EXISTS (SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id) "
        )
        params = list(scopes) + like_patterns + [at]
        rows = c.execute(
            "SELECT e.* FROM event e "
            "WHERE (" + scope_sql + ") AND (" + text_sql + ") " + valid +
            "ORDER BY e.ts DESC, e.rowid DESC LIMIT 320",
            params,
        ).fetchall()
        if not rows:
            return []

        sess_excluded = recent_session_event_ids(
            c, rows, exclude_session_id, at, same_session_exclude_recent_turns, recovery_terms
        )

        # 解析候选文本并统计每个词在当前范围内的文档频次 DF
        parsed = []
        term_df = {t: 0 for t in all_terms}
        lower_terms = [(t, t.lower()) for t in all_terms]
        for row in rows:
            eid = str(row['id'])
            if eid in sess_excluded:
                continue
            payload = _sm()._uj(row['payload'], {})
            if payload.get('synthetic') or payload.get('evidence_origin') == 'verification':
                continue
            text = str(payload.get('text') or '').strip()
            if not text or _is_synthetic_noise_text(text):
                continue
            low = text.lower()
            matched = {t for t, tl in lower_terms if tl in low}
            if not matched:
                continue
            for t in matched:
                term_df[t] += 1
            parsed.append((row, payload, text, matched))

        rare_terms = {t for t, df in term_df.items() if 1 <= df <= max_df}
        if not rare_terms:
            return []

        scored = []
        for row, payload, text, matched in parsed:
            eid = str(row['id'])
            if eid in excluded_ids:
                continue
            rare_hit = matched & rare_terms
            if len(rare_hit) < min_shared:
                continue
            speaker = str(payload.get('speaker') or '')
            is_asst = _is_assistant_speaker(speaker)
            row_ts = float(row['ts'] or 0.0)
            best_score = 0.0
            best_shared = 0
            best_seed_rank = 99
            for sp in seed_profiles:
                if eid in sp['roots']:
                    continue
                if sp['ts'] > 0 and abs(row_ts - sp['ts']) < float(min_gap_sec):
                    continue
                shared = rare_hit & sp['terms']
                if len(shared) < min_shared:
                    continue
                idf_sum = sum(1.0 / max(1, term_df[t]) for t in shared)
                # 优先用户原话与更靠前的种子
                role_mult = 0.72 if is_asst else 1.0
                rank_mult = 1.0 / (1.0 + 0.25 * sp['rank'])
                sc = (len(shared) + idf_sum) * role_mult * rank_mult
                if sc > best_score:
                    best_score = sc
                    best_shared = len(shared)
                    best_seed_rank = sp['rank']
            if best_score > 0.0:
                item = dict(row)
                item['text'] = text
                item['_hop_score'] = round(best_score, 4)
                item['_shared_rare'] = best_shared
                item['_anchor_rank'] = best_seed_rank
                scored.append((best_score, row_ts, item))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [x[2] for x in scored[:want]]
    finally:
        c.close()


