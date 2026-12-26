# -*- coding: utf-8 -*-
"""self_model 单一写入者认知事务与级联失效事务模块。"""
from __future__ import annotations

import os
import sqlite3


def _sm():
    import self_model as sm
    return sm


# ── M06：单一认知写入事务（只新增，不改上面任何函数） ─────────────
def _belief_targets(c, update, prop, subject):
    import belief_updates

    target = update['supersedes_id']
    slot = belief_updates.state_slot(prop) if not target else None
    if not target and not slot:
        return []
    # A literal value alone cannot authorize retirement of a named subject.
    if not target:
        source = update.get('source_slot')
        if not source:
            update['needs_review'] = True
            return []
        if source[:3] != slot[:3]:
            raise _sm().BeliefUpdateError("unsupported_state_value")
    rows = _sm()._scoped_beliefs(c, update['scope'], target)
    if target:
        row = rows.fetchone()
        if not row:
            raise _sm().BeliefUpdateError("invalid_supersedes_id")
        return [row]
    if isinstance(slot.value, str):
        matching = []
        for row in rows:
            if row['subject_qq'] != subject or row['is_legacy']:
                continue
            old = belief_updates.state_slot(row['proposition'])
            if old and (old.field, old.subject) == (slot.field, slot.subject):
                matching.append((row, old))
        if len(matching) != 1 or not update.get('confirmed'):
            update['needs_review'] = bool(matching) or not update.get('confirmed')
            return []
        row, old = matching[0]
        if row['last_ts'] > update['occurred_at'] or old.value == slot.value:
            return []
        return [row]
    return [row for row in rows
            if row['subject_qq'] == subject and not row['is_legacy']
            and row['last_ts'] <= update['occurred_at']
            and belief_updates.replaces(slot, row['proposition'])]


def _available_belief_id(c, ident, prop, source_ids):
    # A -> B -> A needs a fresh ID. Never revive an inactive row or attach
    # evidence for the original text to a belief that has since been edited.
    bid = 'bel_' + _sm()._sha(ident)
    replay = False
    while True:
        row = c.execute(f"SELECT proposition, ({_sm().ACTIVE_BELIEF_SQL}) AS live FROM belief b WHERE b.id=?",
                        (bid,)).fetchone()
        if not row:
            if replay:
                raise _sm().BeliefUpdateError("retired_belief_replay")
            return bid
        if row['live'] and row['proposition'] == prop[:400]:
            return bid
        # A retry of an old write must not resurrect it under a fresh ID.
        if source_ids:
            prior = {r['event_id'] for r in c.execute(
                "SELECT event_id FROM belief_evidence WHERE belief_id=?", (bid,))}
            replay = replay or source_ids.issubset(prior)
        bid = 'bel_' + _sm()._sha(ident, bid)


def write_cognition_transaction(plan):
    """M06：在一个连接、一个 BEGIN IMMEDIATE 事务里写入多个认知对象。

    现有显式 API（add_belief/record_episode/…）各自开连接各自 commit，
    多对象写入中途失败会留下半条信念/半套证据。本函数是统一写入入口
    （cognition_writer.commit）的事务辅助：plan 里的对象要么全部落账，
    要么任一失败由 _sm()._transaction() 整体回滚。它不替代也不修改任何现有
    函数——旧写入器保持原样，改线接管是 M07/M08 的范围（§3.3 旁路建内核）。

    plan（dict，ts 加至少一个对象；未知键直接报错，不静默忽略）：
      ts         写入时间戳，同一事务所有行共用同一时间
      belief     {object_id, proposition, subject_ref, confidence, source, spans[]}
                 spans 必须非空：没有逐命题原句来源就不写已核验信念
                 （M02/X04）；belief_evidence 由 spans 反推，绝不收整窗事件。
      episode    {object_id, summary, event_ids[], perspective, ts(可选,发生时间)}
      commitment {object_id, to_qq, text, due_ts, event_ids[]}
      candidate  {restatement, kind, subject_ref, decision(deferred/rejected),
                  reasons[], evidence[], source_session, visibility,
                  candidate_confidence}

    幂等沿用现有口径：belief/episode/commitment 用 object_id 派生稳定 ID
    + INSERT OR IGNORE（与 episode/commitment/goal 的内容派生 ID 同一模式），
    同一候选重复提交不堆垃圾；claim_candidate 复用 quarantine_claim 的
    文本+类型+判定 dedupe 键，与旧路径写下的候选也互相去重。

    人物解析复用 person_id 的 SQL，但在事务内同一连接上执行：直接调
    _sm().person_id() 会开第二条连接，与 BEGIN IMMEDIATE 互相锁死。per_* 稳定
    ID 原样使用，不为它补建 person 行（X13/X15 的保守口径）。

    返回 {对象类型: id}。失败原样抛异常（此时已整体回滚）：沉默的写入
    路径视为故障，调用方必须能听见是哪一步关了门。
    """
    if not isinstance(plan, dict):
        raise ValueError('cognition plan must be a dict')
    known = ('belief', 'episode', 'commitment', 'candidate')
    if not any(plan.get(k) is not None for k in known):
        raise ValueError('cognition plan carries no object')
    for key in plan:
        if key not in known + ('ts',):
            raise ValueError('unknown cognition plan key: %s' % key)
    now = _sm()._now(plan.get('ts'))
    out = {}
    with _sm()._transaction() as c:
        def person(ref):
            # 与 person_id 相同的 upsert，但在本事务的连接上执行。
            ref = str(ref or '').strip()
            if ref.startswith('per_'):
                return ref
            if not ref.isdigit():
                return ''
            pid = 'per_' + _sm()._sha(ref)
            row = c.execute('SELECT aliases FROM person WHERE id=?', (pid,)).fetchone()
            aliases = _sm()._uj(row['aliases'], []) if row else []
            c.execute(
                'INSERT INTO person(id,qq,aliases,first_seen,last_seen) VALUES(?,?,?,?,?) '
                'ON CONFLICT(id) DO UPDATE SET aliases=excluded.aliases, last_seen=excluded.last_seen',
                (pid, ref, _sm()._j(aliases), now, now))
            return pid

        belief = plan.get('belief')
        if belief is not None:
            prop = str(belief.get('proposition') or '').strip()
            ident = str(belief.get('object_id') or '').strip()
            spans = [s for s in (belief.get('spans') or [])
                     if isinstance(s, dict) and s.get('event_id')]
            if not prop or not ident or not spans:
                raise ValueError('verified belief requires object_id, proposition and spans')
            update = belief.get('update')
            subject = person(belief.get('subject_ref'))
            linked = list(dict.fromkeys(str(s['event_id']) for s in spans))
            check_replay = update and not update['supersedes_id']
            bid = _available_belief_id(c, ident, prop, set(linked) if check_replay else None)
            targets = _belief_targets(c, update, prop, subject) if update else []
            if any(row['id'] == bid for row in targets):
                raise _sm().BeliefUpdateError("cannot_supersede_self")
            # Check under the same write lock as supersession and evidence attachment.
            # Unknown/legacy origins are protected too. A duplicate must not dilute support.
            source = str(belief.get('source') or '')[:24]
            existing = c.execute("SELECT source FROM belief WHERE id=?", (bid,)).fetchone()
            if source == _sm().ASSISTANT_INFERENCE:
                if any(row['source'] != _sm().ASSISTANT_INFERENCE for row in targets):
                    raise _sm().BeliefUpdateError("unverified_supersession")
                if existing and existing['source'] != _sm().ASSISTANT_INFERENCE:
                    raise _sm().BeliefUpdateError("unverified_evidence")
            elif existing and existing['source'] == _sm().ASSISTANT_INFERENCE:
                c.execute("UPDATE belief_evidence SET relation='history:unverified' "
                          "WHERE belief_id=? AND relation='support'", (bid,))
                c.execute("UPDATE belief SET source=?, last_ts=? WHERE id=?", (source, now, bid))
            confidence = belief.get('confidence')
            c.execute("INSERT OR IGNORE INTO belief(id,proposition,subject_qq,"
                      "confidence,status,source,first_ts,last_ts,is_legacy) "
                      "VALUES(?,?,?,?,?,?,?,?,?)",
                      (bid, prop[:400], subject,
                       None if confidence is None else float(confidence),
                       'active', source, now, now, 0))
            for eid in linked:
                c.execute("INSERT OR IGNORE INTO belief_evidence"
                          "(belief_id,event_id,relation,weight,ts) "
                          "VALUES(?,?,?,?,?)", (bid, eid, 'support', 1.0, now))
            _sm()._write_spans(c, bid, spans, now)
            if update:
                if not _sm()._scoped_beliefs(c, update['scope'], bid).fetchone():
                    raise _sm().BeliefUpdateError("invalid_belief_source")
                for old in targets:
                    _sm()._append_revision(c, old, prop, 'superseded_by:' + bid, linked, now)
                    c.execute("UPDATE belief SET status='superseded',last_ts=? WHERE id=?",
                              (now, old['id']))
                out['superseded_ids'] = [row['id'] for row in targets]
                out['belief_inserted'] = existing is None
            out['belief'] = bid

        episode = plan.get('episode')
        if episode is not None:
            summ = str(episode.get('summary') or '').strip()
            ident = str(episode.get('object_id') or '').strip()
            eids = [str(x) for x in (episode.get('event_ids') or []) if str(x or '').strip()]
            if not summ or not ident or not eids:
                raise ValueError('episode requires object_id, summary and real events')
            pid = 'epi_' + _sm()._sha(ident)
            occurred = episode.get('ts')
            c.execute("INSERT OR IGNORE INTO episode(id,ts,summary,event_ids,"
                      "perspective,is_legacy) VALUES(?,?,?,?,?,?)",
                      (pid, now if occurred is None else float(occurred), summ[:400],
                       _sm()._j(eids), str(episode.get('perspective') or 'self')[:12], 0))
            out['episode'] = pid

        commitment = plan.get('commitment')
        if commitment is not None:
            text = str(commitment.get('text') or '').strip()
            ident = str(commitment.get('object_id') or '').strip()
            if not text or not ident:
                raise ValueError('commitment requires object_id and text')
            cid = 'cmt_' + _sm()._sha(ident)
            due = commitment.get('due_ts')
            c.execute("INSERT OR IGNORE INTO commitment(id,to_qq,text,due_ts,status,"
                      "created,event_ids) VALUES(?,?,?,?,?,?,?)",
                      (cid, person(commitment.get('to_qq')), text[:300],
                       None if due is None else float(due), 'open', now,
                       _sm()._j([str(x) for x in (commitment.get('event_ids') or []) if x])))
            out['commitment'] = cid

        candidate = plan.get('candidate')
        if candidate is not None:
            text = str(candidate.get('restatement') or '').strip()
            if not text:
                raise ValueError('candidate requires restatement')
            verdict = candidate.get('decision')
            if verdict not in ('deferred', 'rejected'):
                raise ValueError('candidate decision must be deferred or rejected')
            kind = str(candidate.get('kind') or '')[:24]
            key = _sm()._sha(text[:80], kind, verdict)
            cid = 'clc_' + key
            visibility = candidate.get('visibility')
            confidence = candidate.get('candidate_confidence')
            c.execute("INSERT OR IGNORE INTO claim_candidate"
                      "(id,restatement,kind,subject_ref,decision,reasons,evidence,"
                      "source_session,visibility,candidate_confidence,state,created,dedupe) "
                      "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (cid, text[:400], kind, str(candidate.get('subject_ref') or '')[:40],
                       verdict, _sm()._j([str(r) for r in (candidate.get('reasons') or []) if r]),
                       _sm()._j([dict(e) for e in (candidate.get('evidence') or []) if isinstance(e, dict)]),
                       str(candidate.get('source_session') or '')[:80],
                       visibility if visibility in ('private', 'group', 'public') else 'private',
                       None if confidence is None else float(confidence),
                       'pending_review', now, key))
            out['candidate'] = cid
    # 只在主事务提交后清旁路，失败时不能把已成功的主写入报成失败。
    if out.get('superseded_ids'):
        try:
            import vector_index
            vector_index.get_index(_sm()._db_path()).remove_beliefs(out['superseded_ids'])
        except (ImportError, OSError, sqlite3.Error) as exc:
            import logging
            logging.getLogger(__name__).warning("向量退役失败: %s", exc)
    return out


# ── M05：派生失效传播事务（只新增，不改上面任何函数） ─────────────
def write_invalidation_transaction(plan):
    """M05：修正记录 + 依赖边 + 失效状态 + epoch 推进，一个事务落账。

    计算在 invalidation_dag.propagate（纯函数）里完成；本函数只负责把
    计划原子写入：要么全部落账，要么整体回滚，绝不留下「写了失效表、
    epoch 没推进」或「推进了 epoch、快照没发布」的半截状态（§20.5 第5条）。

    plan（dict；未知键直接报错）：
      ts              写入时间戳
      expected_epoch  计算计划时读到的 epoch；与账本当前值不符立即拒绝
                      （乐观并发：两个提交撞车时后到者必须重算，不许
                      拿旧计划覆盖新失效）
      edges           新注册的 derived→source 边列表；逐条过环检查，
                      任何一条被拒就整体回滚
      corrections     correction() 产出的不可变记录；同 ID 幂等不重写
      propagation     propagate() 的完整计划；有 corrections 时必填，
                      且其 epoch 必须恰好等于 expected_epoch+1

    只注册边（无 corrections）不推进 epoch。返回 {epoch, edges_added,
    correction_ids, affected}。失败原样抛异常（此时已整体回滚）。
    """
    import invalidation_dag as dag
    if not isinstance(plan, dict):
        raise ValueError('invalidation plan must be a dict')
    known = ('ts', 'expected_epoch', 'edges', 'corrections', 'propagation')
    for key in plan:
        if key not in known:
            raise ValueError('unknown invalidation plan key: %s' % key)
    edges = [e for e in (plan.get('edges') or []) if isinstance(e, dict)]
    corrections = [c for c in (plan.get('corrections') or []) if isinstance(c, dict)]
    propagation = plan.get('propagation')
    if not edges and not corrections:
        raise ValueError('invalidation plan carries no edge or correction')
    if corrections and not isinstance(propagation, dict):
        raise ValueError('corrections require a propagation plan')
    now = _sm()._now(plan.get('ts'))
    with _sm()._transaction() as c:
        row = c.execute("SELECT value FROM meta WHERE key='validity_epoch'").fetchone()
        try:
            current = int(row['value']) if row else 0
        except (TypeError, ValueError):
            current = 0
        expected = plan.get('expected_epoch')
        if expected is None:
            if corrections:
                raise ValueError('corrections require expected_epoch')
            expected = current
        if int(expected) != current:
            raise ValueError('epoch_conflict: plan expected %s, ledger at %s'
                             % (expected, current))
        combined = [dict(r) for r in c.execute(
            'SELECT derived_id,source_id,derived_kind,source_kind,basis FROM derivation_edge')]
        for edge in edges:
            checked = dag.check_edge(combined, edge.get('derived_id'), edge.get('source_id'),
                                     edge.get('derived_kind', ''), edge.get('source_kind', ''))
            if not checked['ok']:
                raise ValueError('edge rejected: %s (%s -> %s)'
                                 % (checked['reason'], edge.get('derived_id'), edge.get('source_id')))
            combined.append(edge)
            c.execute('INSERT OR IGNORE INTO derivation_edge'
                      '(derived_id,source_id,derived_kind,source_kind,basis,ts) '
                      'VALUES(?,?,?,?,?,?)',
                      (str(edge.get('derived_id') or ''), str(edge.get('source_id') or ''),
                       str(edge.get('derived_kind') or '')[:24],
                       str(edge.get('source_kind') or '')[:24],
                       str(edge.get('basis') or '')[:40], now))
        for rec in corrections:
            if rec.get('kind') not in dag.CORRECTION_KINDS:
                raise ValueError('unknown correction kind: %s' % rec.get('kind'))
            if not str(rec.get('target_id') or '').strip() or not str(rec.get('reason') or '').strip():
                raise ValueError('correction requires target_id and reason')
            c.execute('INSERT OR IGNORE INTO correction_record'
                      '(id,kind,target_id,reason,scope,new_revision_id,ts) '
                      'VALUES(?,?,?,?,?,?,?)',
                      (str(rec.get('correction_id') or ''), rec['kind'],
                       str(rec['target_id']), str(rec['reason']),
                       str(rec.get('scope') or ''), str(rec.get('new_revision_id') or ''),
                       float(rec.get('ts') or now)))
        new_epoch = current
        affected = []
        if corrections:
            new_epoch = current + 1
            if int(propagation.get('epoch', -1)) != new_epoch:
                raise ValueError('propagation epoch mismatch: plan says %s, transaction would write %s'
                                 % (propagation.get('epoch'), new_epoch))
            for entry in (propagation.get('affected') or []):
                if not isinstance(entry, dict) or not str(entry.get('object_id') or '').strip():
                    raise ValueError('propagation entry requires object_id')
                if entry.get('status') not in dag.OBJECT_STATUSES:
                    raise ValueError('unknown object status: %s' % entry.get('status'))
                c.execute('INSERT INTO object_validity_state'
                          '(object_id,status,reasons,remaining_supports,revoked_scopes,epoch,updated) '
                          'VALUES(?,?,?,?,?,?,?) '
                          'ON CONFLICT(object_id) DO UPDATE SET status=excluded.status, '
                          'reasons=excluded.reasons, remaining_supports=excluded.remaining_supports, '
                          'revoked_scopes=excluded.revoked_scopes, epoch=excluded.epoch, '
                          'updated=excluded.updated',
                          (str(entry['object_id']), entry['status'],
                           _sm()._j([str(r) for r in (entry.get('reasons') or [])]),
                           _sm()._j([str(s) for s in (entry.get('remaining_supports') or [])]),
                           _sm()._j([str(s) for s in (entry.get('revoked_scopes') or [])]),
                           new_epoch, now))
                affected.append({'object_id': str(entry['object_id']), 'status': entry['status']})
            c.execute("INSERT INTO meta(key,value) VALUES('validity_epoch',?) "
                      "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(new_epoch),))
            snapshot = propagation.get('snapshot') or {}
            c.execute('INSERT OR IGNORE INTO invalidation_snapshot'
                      '(epoch,snapshot_id,correction_ids,payload,ts) VALUES(?,?,?,?,?)',
                      (new_epoch, str(snapshot.get('snapshot_id') or ''),
                       _sm()._j([str(x) for x in (snapshot.get('correction_ids') or [])]),
                       _sm()._j(snapshot), now))
    return {'epoch': new_epoch, 'edges_added': len(edges),
            'correction_ids': [str(r.get('correction_id') or '') for r in corrections],
            'affected': affected}
