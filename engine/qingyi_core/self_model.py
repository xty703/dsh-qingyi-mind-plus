# -*- coding: utf-8 -*-
"""self_model —— Qingyi-Mind SQLite 认知账本与单一写入者核心存储层。"""
import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path

from self_model_schema import ACTION_STATES, _SCHEMA, _ALLOWED
_INITIALIZED_SCHEMAS = set()
_event_index = None


def _db_file_sig(path):
    try:
        st = os.stat(path)
        return (os.path.abspath(path), int(st.st_ino), int(st.st_ctime_ns))
    except OSError:
        return None


def _db_path():
    override = os.getenv("MIND_DB_PATH")
    if override:
        return override
    root = os.getenv("PERSONA_DATA_DIR") or os.path.join(
        os.getenv("DATA_DIR", "./data"), "persona")
    return os.path.join(root, "cognition.db")


def _db():
    path = _db_path()
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    sig_before = _db_file_sig(path)
    conn = sqlite3.connect(path, timeout=8)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=8000")
        if sig_before is None or sig_before not in _INITIALIZED_SCHEMAS:
            try:
                conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.OperationalError:
                # 冷账本转 WAL 需要独占；撞上别的连接持写锁时保持现有日志模式
                # 继续写，不能把这条观察立刻丢掉（V01-D4）。
                pass
            conn.executescript(_SCHEMA)
            sig_after = _db_file_sig(path)
            if sig_after is not None:
                _INITIALIZED_SCHEMAS.add(sig_after)
        return conn
    except BaseException:
        conn.close()
        raise


def _ro_db():
    """只读连接：账本不存在返回 None，绝不隐式建库建表（X15，V01-D1）。

    用 query_only 而不是 mode=ro：WAL 库的只读 URI 连接关闭时无法做 checkpoint，
    会留下 -wal/-shm 旁路文件；query_only 同样禁止一切写，且保持原有收尾行为。
    """
    path = _db_path()
    if not os.path.isfile(path):
        return None
    conn = sqlite3.connect(path, timeout=8)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def _sha(*parts):
    raw = "|".join(str(p or "") for p in parts)
    return hashlib.sha1(raw.encode("utf-8", "ignore")).hexdigest()[:14]


def _now(ts=None):
    return float(ts or time.time())


def _j(v):
    return json.dumps(v, ensure_ascii=False)


def _uj(s, default):
    try:
        got = json.loads(s or "")
        return got if isinstance(got, type(default)) else default
    except Exception:
        return default


# ── 人物 ──────────────────────────────────────────
def person_id(qq, alias=""):
    """QQ 号 → 稳定人物 ID。同一个人换了群名片，ID 不变。"""
    q = str(qq or "").strip()
    if not q.isdigit():
        return ""
    pid = "per_" + _sha(q)
    now = _now()
    try:
        with closing(_db()) as c:
            row = c.execute("SELECT aliases FROM person WHERE id=?", (pid,)).fetchone()
            aliases = _uj(row["aliases"], []) if row else []
            a = str(alias or "").strip()[:40]
            if a and a not in aliases:
                aliases = (aliases + [a])[-8:]
            c.execute(
                "INSERT INTO person(id,qq,aliases,first_seen,last_seen) VALUES(?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET aliases=excluded.aliases, last_seen=excluded.last_seen",
                (pid, q, _j(aliases), now, now))
            c.commit()
    except Exception as e:
        print("[认知] 人物写入失败 " + type(e).__name__, flush=True)
    return pid


def person_aliases(qq):
    pid = person_id(qq)
    if not pid:
        return []
    try:
        c = _ro_db()
        if c is None:
            return []
        with closing(c):
            row = c.execute("SELECT aliases FROM person WHERE id=?", (pid,)).fetchone()
            return _uj(row["aliases"], []) if row else []
    except Exception:
        return []


# ── 事件 ──────────────────────────────────────────
def record_event(kind, ts=None, session="", actor_qq="", topic_qq="",
                 source="", visibility="private", payload=None, dedupe=""):
    """记一件真实发生过的事。同一个 dedupe 键重复提交只算一次。

    dedupe 的用处：群里同一条消息被三条路径看到、N 次重试读到同一个工具结果，
    都不该变成多份「证据」——那会让信念凭空变牢固。
    """
    k = str(kind or "").strip()[:24]
    if not k:
        return ""
    dk = str(dedupe or "").strip()[:160] or None
    now = _now()
    occurred = now if ts is None else float(ts)
    eid = "evt_" + _sha(k, dedupe or occurred, session, actor_qq, topic_qq)
    # 前置计算 person_id，避免在持有外层写连接时嵌套再开写连接导致争锁
    actor_pid = person_id(actor_qq)
    topic_pid = person_id(topic_qq)
    try:
        with closing(_db()) as c:
            if dk:
                row = c.execute("SELECT id FROM event WHERE dedupe=?", (dk,)).fetchone()
                if row:
                    return row["id"]
            c.execute(
                "INSERT OR IGNORE INTO event(id,kind,ts,session,actor_qq,topic_qq,"
                "source,visibility,payload,dedupe,created) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (eid, k, occurred, str(session or "")[:80],
                 actor_pid, topic_pid,
                 str(source or "")[:24], str(visibility or "private")[:12],
                 _j(payload or {}), dk, now))
            c.commit()
            return eid
    except Exception as e:
        print("[认知] 事件写入失败 " + type(e).__name__, flush=True)
        return ""


_TOOL_STATUS_UNSET = object()
_TOOL_EVIDENCE_ORIGIN = ContextVar("tool_evidence_origin", default=None)
_TOOL_OUTCOMES = {"success": True, "failure": False, "unknown": None}


@contextmanager
def tool_evidence_context(evidence_origin):
    """验证任务用 with tool_evidence_context('verification')；线程池须传播上下文。"""
    if evidence_origin not in ("live", "verification"):
        raise ValueError("evidence_origin must be live or verification")
    token = _TOOL_EVIDENCE_ORIGIN.set(evidence_origin)
    try:
        yield
    finally:
        _TOOL_EVIDENCE_ORIGIN.reset(token)


def record_tool_result(tool, ref, ok=_TOOL_STATUS_UNSET, *, session="", visibility="private",
                       reason="", ts=None, run_id=None, outcome=None, evidence_origin=None):
    """提交执行结果，不评估情绪。旧 bool 调用不变；未知必须显式 outcome='unknown'。

    显式来源 > ContextVar > 有分隔符的验证 session 前缀。工具名和执行 ID 去重，
    既不把同资源的两次执行合并，也不把同一次执行的重复观察当成新证据。
    """
    if outcome is None:
        if type(ok) is not bool:
            raise ValueError("tool result requires boolean ok or an explicit outcome")
        outcome = "success" if ok else "failure"
    if not isinstance(outcome, str) or outcome not in _TOOL_OUTCOMES:
        raise ValueError("outcome must be success, failure or unknown")
    status = _TOOL_OUTCOMES[outcome]
    if ok is not _TOOL_STATUS_UNSET and ok is not status:
        raise ValueError("ok conflicts with outcome")
    if evidence_origin is not None and evidence_origin not in ("live", "verification"):
        raise ValueError("evidence_origin must be live or verification")
    origin = evidence_origin or _TOOL_EVIDENCE_ORIGIN.get()
    if origin is None:
        verifying = re.match(r"^(?:verify|test|probe)(?:$|[:/_-])", str(session or ""), re.I)
        origin = "verification" if verifying else "live"
    import uuid
    execution = str(run_id or uuid.uuid4().hex)
    payload = {"tool": str(tool)[:24], "ok": status, "outcome": outcome,
               "ref": str(ref)[:80], "run_id": execution[:80], "reason": str(reason)[:80],
               "evidence_origin": origin}
    synthetic = origin == "verification"
    if synthetic:
        payload["synthetic"] = True
    return record_event(
        "tool_result", ts=ts, session=session,
        source="synthetic:tool" if synthetic else "tool_observation",
        visibility=visibility, payload=payload,
        dedupe="tool:" + _sha(_j([str(tool), execution])))


def get_event(eid):
    try:
        c = _ro_db()
        if c is None:
            return None
        with closing(c):
            row = c.execute("SELECT * FROM event WHERE id=?", (str(eid),)).fetchone()
            return dict(row) if row else None
    except Exception:
        return None


# ── 经历 ──────────────────────────────────────────
def record_episode(summary, event_ids=(), ts=None, perspective="self",
                   is_legacy=False):
    """一段经历：她参与了什么、结果如何。必须挂真实事件。"""
    summ = str(summary or "").strip()
    if not summ:
        return ""
    eids = [str(x) for x in (event_ids or []) if str(x or "").strip()]
    if not eids and not is_legacy:
        # 没有事件支撑的「经历」就是编的，宁可不要
        print("[认知] 拒绝无事件支撑的经历: " + summ[:30], flush=True)
        return ""
    pid = "epi_" + _sha(summ[:60], _now(ts), ",".join(eids))
    try:
        with closing(_db()) as c:
            c.execute("INSERT OR IGNORE INTO episode(id,ts,summary,event_ids,"
                      "perspective,is_legacy) VALUES(?,?,?,?,?,?)",
                      (pid, _now(ts), summ[:400], _j(eids),
                       str(perspective or "self")[:12], 1 if is_legacy else 0))
            c.commit()
            return pid
    except Exception as e:
        print("[认知] 经历写入失败 " + type(e).__name__, flush=True)
        return ""


# ── 信念：只能修订，不能覆盖 ────────────────────────
def add_belief(proposition, subject_qq="", confidence=None, source="",
               evidence=(), ts=None, is_legacy=False, spans=()):
    """写一条信念。给了 spans 就只挂 spans 里的事件。

    M02/X04：整理窗口读到 8 个事件不等于每条结论都有 8 份依据。逐命题 span
    存在时，belief_evidence 由 span 反推，整窗 evidence 一律忽略——否则
    「有事件号」又会被当成「有依据」。
    """
    prop = str(proposition or "").strip()
    if not prop:
        return ""
    bid = "bel_" + _sha(prop[:80], str(subject_qq or ""), _now(ts))
    now = _now(ts)
    rows = [s for s in (spans or []) if isinstance(s, dict) and s.get('event_id')]
    if rows:
        linked, seen = [], set()
        for span in rows:
            eid = str(span['event_id'])
            if eid not in seen:
                seen.add(eid)
                linked.append(eid)
    else:
        linked = [str(e) for e in (evidence or []) if e]
    subject_pid = person_id(subject_qq)
    try:
        with closing(_db()) as c:
            c.execute("INSERT OR IGNORE INTO belief(id,proposition,subject_qq,"
                      "confidence,status,source,first_ts,last_ts,is_legacy) "
                      "VALUES(?,?,?,?,?,?,?,?,?)",
                      (bid, prop[:400], subject_pid,
                       None if confidence is None else float(confidence),
                       "active", str(source or "")[:24], now, now,
                       1 if is_legacy else 0))
            for eid in linked:
                c.execute("INSERT OR IGNORE INTO belief_evidence"
                          "(belief_id,event_id,relation,weight,ts) "
                          "VALUES(?,?,?,?,?)", (bid, eid, "support", 1.0, now))
            # 证据 quote 不截断，与 offset 保持同一口径（V01-D2）。
            for span in rows:
                c.execute("INSERT OR IGNORE INTO claim_span"
                          "(belief_id,event_id,quote,span_start,span_end,source_revision,"
                          "match_kind,subject_ref,subject_basis,ts) VALUES(?,?,?,?,?,?,?,?,?,?)",
                          (bid, str(span['event_id']), str(span.get('quote') or ''),
                           int(span.get('span_start') or 0), int(span.get('span_end') or 0),
                           str(span.get('source_revision') or '')[:40],
                           str(span.get('match_kind') or 'model_quote')[:16],
                           str(span.get('subject_ref') or '')[:40],
                           str(span.get('subject_basis') or '')[:24], now))
            c.commit()
            return bid
    except Exception as e:
        print("[认知] 信念写入失败 " + type(e).__name__, flush=True)
        return ""


def quarantine_claim(restatement, kind="", reasons=(), evidence=(), subject_ref="",
                     source_session="", visibility="private", candidate_confidence=None,
                     decision="deferred", ts=None):
    """无依据或暂缓的命题留成隔离候选，不写进已核验信念（M02 / X05）。

    同一命题反复整理只留一条：dedupe 按文本+类型+判定，重复轮次不堆垃圾。
    """
    text = str(restatement or '').strip()
    if not text:
        return ''
    verdict = decision if decision in ('deferred', 'rejected') else 'deferred'
    key = _sha(text[:80], str(kind or ''), verdict)
    cid = 'clc_' + key
    try:
        with closing(_db()) as c:
            c.execute("INSERT OR IGNORE INTO claim_candidate"
                      "(id,restatement,kind,subject_ref,decision,reasons,evidence,"
                      "source_session,visibility,candidate_confidence,state,created,dedupe) "
                      "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (cid, text[:400], str(kind or '')[:24], str(subject_ref or '')[:40],
                       verdict, _j([str(r) for r in (reasons or []) if r]),
                       _j([dict(e) for e in (evidence or []) if isinstance(e, dict)]),
                       str(source_session or '')[:80],
                       visibility if visibility in ('private', 'group', 'public') else 'private',
                       None if candidate_confidence is None else float(candidate_confidence),
                       'pending_review', _now(ts), key))
            c.commit()
            return cid
    except Exception as e:
        print("[认知] 隔离候选写入失败 " + type(e).__name__, flush=True)
        return ''


def belief_spans(belief_id):
    """一条信念的逐命题原句来源，供审计与检索复核。"""
    try:
        c = _ro_db()
        if c is None:
            return []
        with closing(c):
            return [dict(r) for r in c.execute(
                "SELECT * FROM claim_span WHERE belief_id=? ORDER BY event_id,span_start",
                (str(belief_id),)).fetchall()]
    except Exception:
        return []


def pending_claims(limit=50, state="pending_review"):
    try:
        c = _ro_db()
        if c is None:
            return []
        with closing(c):
            return [dict(r) for r in c.execute(
                "SELECT * FROM claim_candidate WHERE state=? ORDER BY created DESC LIMIT ?",
                (str(state), int(limit))).fetchall()]
    except Exception:
        return []


def _draft_overlaps_belief(draft_text, belief_text, *, jaccard_threshold=0.40, prefix_len=12):
    """判断待审草稿 restatement 与新写入正式信念是否高度重合。"""
    draft = str(draft_text or '').strip()
    belief = str(belief_text or '').strip()
    if not draft or not belief:
        return False
    d_norm = re.sub(r'\s+', '', draft)
    b_norm = re.sub(r'\s+', '', belief)
    if d_norm == b_norm:
        return True
    if prefix_len > 0 and len(d_norm) >= prefix_len and len(b_norm) >= prefix_len:
        if d_norm[:prefix_len] == b_norm[:prefix_len]:
            return True
    import text_tokens
    d_toks = text_tokens.tokens(draft)
    b_toks = text_tokens.tokens(belief)
    if not d_toks or not b_toks:
        return False
    union = len(d_toks | b_toks)
    if not union:
        return False
    return (len(d_toks & b_toks) / union) >= float(jaccard_threshold)


def dismiss_matching_claim_candidates(proposition, *, source_session="", now=None,
                                      window_sec=600.0, jaccard_threshold=0.40,
                                      prefix_len=12):
    """新信念正式落账后，自动销掉同会话近期高度重合的 pending_review 草稿。"""
    prop = str(proposition or '').strip()
    scope = str(source_session or '').strip()[:80]
    if not prop or not scope:
        return []
    at = _now(now)
    since = at - float(window_sec)
    c = _ro_db()
    if c is None:
        return []
    try:
        with closing(c):
            rows = c.execute(
                "SELECT id, restatement FROM claim_candidate "
                "WHERE state='pending_review' AND source_session=? "
                "AND kind IN ('belief', 'claim', 'preference', '') "
                "AND created >= ? AND created <= ? "
                "ORDER BY created DESC LIMIT 50",
                (scope, since, at),
            ).fetchall()
    except Exception:
        return []
    matched = [
        str(r['id']) for r in rows
        if _draft_overlaps_belief(
            r['restatement'], prop,
            jaccard_threshold=jaccard_threshold,
            prefix_len=prefix_len,
        )
    ]
    if not matched:
        return []
    with _transaction() as wc:
        wc.execute(
            "UPDATE claim_candidate SET state='dismissed' "
            "WHERE state='pending_review' AND id IN (%s)" % ','.join('?' * len(matched)),
            matched,
        )
    return matched


def _person_qq_map(refs):
    """只读把 per_* 反查成 raw QQ。查不到留空，绝不写 person 行（X13/X15）。"""
    wanted = sorted({r for r in refs if str(r).startswith('per_')})
    if not wanted:
        return {}
    try:
        c = _ro_db()
        if c is None:
            return {}
        with closing(c):
            rows = c.execute("SELECT id,qq FROM person WHERE id IN (%s)"
                             % ','.join('?' * len(wanted)), wanted).fetchall()
            return {str(r['id']): str(r['qq'] or '') for r in rows}
    except Exception:
        return {}


# Shared by the lexical reader, vector hydration and transactional updates.
ASSISTANT_INFERENCE = 'assistant_inference'


def belief_epistemic_kind(row, spans):
    if row.get('is_legacy') or not spans or row.get('source') == ASSISTANT_INFERENCE:
        return 'inferred'
    return 'looked_up' if row.get('source') == 'tool_verified' else 'reported'


ACTIVE_BELIEF_SQL = """b.status='active'
    AND NOT EXISTS (SELECT 1 FROM cognition_invalidation i
                    WHERE i.kind='belief' AND i.object_id=b.id)
    AND NOT EXISTS (SELECT 1 FROM object_validity_state v
                    WHERE v.object_id=b.id AND v.status IN ('invalidated','superseded'))"""

VALID_COMMITMENT_SQL = """NOT EXISTS (
        SELECT 1 FROM cognition_invalidation i
        WHERE i.kind='commitment' AND i.object_id=commitment.id)
    AND NOT EXISTS (SELECT 1 FROM object_validity_state v
        WHERE v.object_id=commitment.id AND v.status IN ('invalidated','superseded'))
    AND NOT EXISTS (SELECT 1 FROM json_each(commitment.event_ids) j
        JOIN evidence_retraction r ON r.event_id=j.value)"""

VALID_GOAL_SQL = """NOT EXISTS (
        SELECT 1 FROM cognition_invalidation i WHERE i.kind='goal' AND i.object_id=goal.id)
    AND NOT EXISTS (SELECT 1 FROM object_validity_state v
        WHERE v.object_id=goal.id AND v.status IN ('invalidated','superseded'))
    AND NOT EXISTS (SELECT 1 FROM evidence_retraction r WHERE r.event_id=goal.parent_event)"""

# Do not reintroduce a retired fact through its source event or vector window.
HISTORICAL_EVENTS_SQL = f"""SELECT be.event_id FROM belief_evidence be
    JOIN belief b ON b.id=be.belief_id
    WHERE be.relation LIKE 'history:%' OR (be.relation='support' AND NOT ({ACTIVE_BELIEF_SQL}))"""



from self_model_retrieval import (  # noqa: E402
    _ASSISTANT_SPEAKERS,
    _is_assistant_speaker,
    _is_synthetic_noise_text,
    _session_turn_key,
    adjacent_dialogue_events,
    cross_day_shared_term_events,
    recent_session_event_ids,
    retrieval_beliefs,
    retrieval_events,
    start_event_index,
)

def tool_receipts(tool, limit=400):
    """只读取出某个工具的真实执行回执：ref -> [event_id]（R01 用）。

    看图笔记这类资产本身不存来源 ID，它的依据是「哪次工具执行看到了它」，
    那条回执在认知库里。这里只做反查，不写账本。合成/验证样本与已撤回的
    观察一律不给：拿它们当来源等于让自检脚本冒充她的真实经历（X06）。
    """
    out = {}
    try:
        c = _ro_db()
        if c is None:
            return {}
        with closing(c):
            rows = c.execute(
                "SELECT e.id, e.payload FROM event e WHERE e.kind='tool_result' "
                "AND NOT EXISTS (SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id) "
                "ORDER BY e.created DESC LIMIT ?", (int(limit),)).fetchall()
        for row in rows:
            payload = _uj(row['payload'], {})
            if str(payload.get('tool') or '') != str(tool):
                continue
            if payload.get('synthetic') or payload.get('evidence_origin') != 'live':
                continue
            ref = str(payload.get('ref') or '')
            if ref:
                out.setdefault(ref, []).append(row['id'])
        return out
    except Exception:
        return {}


def _user_message(event, payload):
    # Old belief_revision rows could claim the owner's speaker ID. Require a chat origin.
    return event['kind'] == 'private_message' and (
        event['source'] in ('dsh_chat', 'history_chat_backfill')
        or (bool(payload.get('turn_id')) and str(event['dedupe']).endswith(':user')))


def recent_user_event(scope, speaker, quote, now, limit=200):
    """Find the latest usable chat message containing a literal quote, within scope."""
    with closing(_ro_db()) as c:
        rows = c.execute("""
            SELECT id,kind,source,dedupe,payload FROM event e
            WHERE session=? AND kind='private_message' AND ts BETWEEN 0 AND ?
              AND (source IN ('dsh_chat','history_chat_backfill') OR dedupe LIKE 'turn:%:user')
              AND NOT EXISTS (SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id)
            ORDER BY ts DESC, rowid DESC LIMIT ?
        """, (scope, now, limit))
        for row in rows:
            payload = _uj(row['payload'], {})
            if (payload.get('speaker') == speaker and _user_message(row, payload)
                    and not payload.get('synthetic') and payload.get('evidence_origin') != 'verification'
                    and quote in str(payload.get('text') or '')):
                return row['id']
    return ''


def source_window(event_ids, now=None):
    """把一轮整理读到的事件冻结成只读源记录（§20.3 的「本次冻结窗口」）。

    只读：不建人物、不写账本（X15 读路径不做隐式初始化）。event.actor_qq 列
    存的已经是 per_* 稳定 ID（X13），所以这里把它当 ref，再只读反查 raw QQ，
    两种身份形态都摆出来但不混用。她自己的回复是 action 不是 event，关于她
    自身行动的命题在这个窗口里拿不到原句，按规矩进隔离候选，等 M06/M07。
    """
    out, seen = [], set()
    for eid in (event_ids or []):
        key = str(eid or '').strip()
        if not key or key in seen:
            continue
        seen.add(key)
        event = get_event(key)
        if not event:
            continue
        payload = _uj(event['payload'], {})
        text = str(payload.get('text') or '')
        live_tool = (event['kind'] == 'tool_result' and event['source'] == 'tool_observation'
                     and payload.get('evidence_origin') == 'live' and payload.get('run_id')
                     and payload.get('ok') is True and payload.get('outcome') == 'success')
        if live_tool and not text:
            text = str(payload.get('ref') or '')
        out.append({
            'event_id': event['id'], 'kind': event['kind'], 'text': text,
            'speaker': payload.get('speaker'), 'user_message': _user_message(event, payload),
            'live_tool': bool(live_tool),
            'source_revision': _sha(text, event['created']),
            'occurred_at': event['ts'], 'session': event['session'],
            'visibility': event['visibility'],
            'actor_ref': str(event['actor_qq'] or ''),
            'topic_ref': str(event['topic_qq'] or ''),
            'synthetic': bool(payload.get('synthetic')) or payload.get('evidence_origin') == 'verification',
            'retracted': not evidence_valid('event', event['id']),
        })
    qq = _person_qq_map([r['actor_ref'] for r in out] + [r['topic_ref'] for r in out])
    for row in out:
        row['actor_qq'] = qq.get(row['actor_ref'], '')
        row['topic_qq'] = qq.get(row['topic_ref'], '')
    return out


def ingest_explicit_belief(event_id):
    """Only a literal, addressed, unquoted first-person preference; never inference."""
    event = get_event(event_id)
    if not event or event['kind'] not in ('private_message', 'group_message'):
        return ''
    payload = _uj(event['payload'], {})
    text = str(payload.get('text') or '').strip()
    if (not evidence_valid('event', event_id) or payload.get('addressed_to_self') is not True
            or payload.get('quoted') or payload.get('roleplay')
            or not re.fullmatch(r'我(?:喜欢|不喜欢)[^。！？?！\n“”"「」]{1,40}[。]? ', text + ' ')):
        return ''
    # The proposition reports what was said, not objective truth about the speaker.
    with _transaction() as c:
        prior = c.execute("SELECT belief_id FROM belief_evidence WHERE event_id=?", (event_id,)).fetchone()
        if prior:
            return prior['belief_id']
    with _transaction() as c:
        person = c.execute('SELECT qq FROM person WHERE id=?', (event['actor_qq'],)).fetchone()
    if not person:
        return ''
    return add_belief('对方明确自述：' + text, subject_qq=person['qq'],
                      source='explicit_self_report', evidence=[event_id], ts=event['ts'])


def add_evidence(belief_id, event_id, relation="support", weight=1.0, ts=None):
    rel = relation if relation in ("support", "contradict") else "support"
    try:
        with closing(_db()) as c:
            c.execute("INSERT OR IGNORE INTO belief_evidence"
                      "(belief_id,event_id,relation,weight,ts) VALUES(?,?,?,?,?)",
                      (str(belief_id), str(event_id), rel, float(weight), _now(ts)))
            c.execute("UPDATE belief SET last_ts=? WHERE id=?", (_now(ts), str(belief_id)))
            c.commit()
            return True
    except Exception as e:
        print("[认知] 证据写入失败 " + type(e).__name__, flush=True)
        return False


class BeliefUpdateError(ValueError):
    pass


def _scoped_beliefs(c, scope, target="", *, candidates=None):
    # A belief has no scope column. Require every supporting event to be in scope.
    sql = f"""SELECT b.* FROM belief b WHERE {ACTIVE_BELIEF_SQL}
              AND EXISTS (SELECT 1 FROM belief_evidence be
                          WHERE be.belief_id=b.id AND be.relation='support')
              AND NOT EXISTS (SELECT 1 FROM belief_evidence be
                  LEFT JOIN event e ON e.id=be.event_id
                  LEFT JOIN evidence_retraction r ON r.event_id=be.event_id
                  WHERE be.belief_id=b.id AND be.relation='support'
                  AND (e.session IS NOT ? OR r.event_id IS NOT NULL OR
                       CASE WHEN json_valid(e.payload) THEN
                         json_extract(e.payload,'$.synthetic') OR
                         json_extract(e.payload,'$.evidence_origin')='verification'
                       ELSE 1 END))"""
    if candidates is not None:
        return c.execute(sql + " AND b.id IN (SELECT value FROM json_each(?))",
                         (scope, _j(list(candidates))))
    if target:
        return c.execute(sql + " AND b.id=?", (scope, target))
    return c.execute(sql + " ORDER BY b.id", (scope,))


def active_belief_in_scope(belief_id, scope):
    with closing(_ro_db()) as c:
        return bool(_scoped_beliefs(c, scope, belief_id).fetchone())


def active_belief_texts(scope):
    """Use the same evidence and scope checks as explicit supersession."""
    with closing(_ro_db()) as c:
        return {row['id']: row['proposition'] for row in _scoped_beliefs(c, scope)}


def _append_revision(c, row, new, reason, eids, now):
    rid = "brev_" + _sha(row["id"], now, row["proposition"], new)
    c.execute("INSERT INTO belief_revision(id,belief_id,old_text,new_text,"
              "reason,event_ids,ts) VALUES(?,?,?,?,?,?,?)",
              (rid, row["id"], row["proposition"], new[:400],
               str(reason or "")[:200], _j(eids), now))
    return rid


def _write_spans(c, bid, spans, now):
    # 证据 quote 不截断，保留逐字核验所需的完整 offset。
    for span in spans:
        c.execute("INSERT OR IGNORE INTO claim_span"
                  "(belief_id,event_id,quote,span_start,span_end,source_revision,"
                  "match_kind,subject_ref,subject_basis,ts) VALUES(?,?,?,?,?,?,?,?,?,?)",
                  (bid, str(span['event_id']), str(span.get('quote') or ''),
                   int(span.get('span_start') or 0), int(span.get('span_end') or 0),
                   str(span.get('source_revision') or '')[:40],
                   str(span.get('match_kind') or 'model_quote')[:16],
                   str(span.get('subject_ref') or '')[:40],
                   str(span.get('subject_basis') or '')[:24], now))


def revise_belief(belief_id, new_text, reason="", evidence=(), confidence=None,
                  ts=None, *, scope=None, spans=(), source=None):
    """修订一条信念。旧文本进历史，绝不原地覆盖。

    这是「什么改变了你的想法」能回答得出来的唯一原因：
    变了什么、为什么变、依据哪几件事，都留在这里。
    """
    new = str(new_text or "").strip()
    if not new or not belief_id:
        return ""
    now = _now(ts)
    eids = [str(x) for x in (evidence or []) if str(x or "").strip()]
    try:
        with _transaction() as c:
            if scope is not None:
                row = _scoped_beliefs(c, scope, belief_id).fetchone()
            else:
                row = c.execute(f"SELECT * FROM belief b WHERE b.id=? AND {ACTIVE_BELIEF_SQL}",
                                (belief_id,)).fetchone()
            if not row:
                return ""
            if source == ASSISTANT_INFERENCE and row['source'] != ASSISTANT_INFERENCE:
                raise BeliefUpdateError("unverified_revision")
            rid = _append_revision(c, row, new, reason, eids, now)
            if eids:
                c.execute("UPDATE belief_evidence SET relation=? WHERE belief_id=? AND relation='support'",
                          ("history:" + rid, belief_id))
            c.execute("UPDATE belief SET proposition=?, last_ts=?, confidence=?, source=COALESCE(?,source)"
                      " WHERE id=?",
                      (new[:400], now,
                       None if confidence is None else float(confidence),
                       source, str(belief_id)))
            for eid in eids:
                c.execute("INSERT OR IGNORE INTO belief_evidence"
                          "(belief_id,event_id,relation,weight,ts) VALUES(?,?,?,?,?)",
                          (str(belief_id), eid, "support", 1.0, now))
            if scope is not None and not _scoped_beliefs(c, scope, belief_id).fetchone():
                raise BeliefUpdateError("invalid_revision_source")
            _write_spans(c, belief_id, spans, now)
            return rid
    except BeliefUpdateError:
        raise
    except Exception as e:
        print("[认知] 信念修订失败 " + type(e).__name__, flush=True)
        return ""


def explain_belief(belief_id, limit=20):
    """这条想法现在是什么、改过几次、每次为什么、依据哪些事件。"""
    try:
        c = _ro_db()
        if c is None:
            return None
        with closing(c):
            b = c.execute("SELECT * FROM belief WHERE id=?", (str(belief_id),)).fetchone()
            if not b:
                return None
            ev = c.execute(
                "SELECT be.relation, be.weight, be.ts, e.id, e.kind, e.ts AS event_ts,"
                " e.payload, e.actor_qq, e.topic_qq FROM belief_evidence be "
                "JOIN event e ON e.id=be.event_id WHERE be.belief_id=? "
                "AND NOT EXISTS (SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id) "
                "ORDER BY be.ts DESC LIMIT ?", (str(belief_id), int(limit))).fetchall()
            rv = c.execute("SELECT * FROM belief_revision WHERE belief_id=? "
                           "ORDER BY ts", (str(belief_id),)).fetchall()
            return {"belief": dict(b),
                    "evidence": [dict(x) for x in ev],
                    "revisions": [dict(x) for x in rv],
                    "changed_count": len(rv)}
    except Exception as e:
        print("[认知] 解释失败 " + type(e).__name__, flush=True)
        return None


# ── 承诺 ──────────────────────────────────────────
def add_commitment(to_qq, text, due_ts=None, evidence=(), ts=None):
    t = str(text or "").strip()
    if not t:
        return ""
    cid = "cmt_" + _sha(t[:60], str(to_qq or ""), _now(ts))
    to_pid = person_id(to_qq)
    try:
        with closing(_db()) as c:
            c.execute("INSERT OR IGNORE INTO commitment(id,to_qq,text,due_ts,status,"
                      "created,event_ids) VALUES(?,?,?,?,?,?,?)",
                      (cid, to_pid, t[:300],
                       None if due_ts is None else float(due_ts), "open", _now(ts),
                       _j([str(x) for x in (evidence or []) if x])))
            c.commit()
            return cid
    except Exception as e:
        print("[认知] 承诺写入失败 " + type(e).__name__, flush=True)
        return ""


def close_commitment(cid, status="done", evidence=()):
    if status not in ("done", "withdrawn", "missed"):
        return False
    try:
        with closing(_db()) as c:
            eids = _uj((c.execute("SELECT event_ids FROM commitment WHERE id=?",
                                  (str(cid),)).fetchone() or {"event_ids": "[]"})["event_ids"], [])
            eids += [str(x) for x in (evidence or []) if x]
            c.execute("UPDATE commitment SET status=?, closed=?, event_ids=? WHERE id=?",
                      (status, _now(), _j(eids[-20:]), str(cid)))
            c.commit()
            return True
    except Exception:
        return False


# ── 目标 ──────────────────────────────────────────
def add_goal(text, owner_qq="", motive="", origin="", success="",
             parent_event="", ts=None):
    t = str(text or "").strip()
    if not t:
        return ""
    gid = "gol_" + _sha(t[:60], str(owner_qq or ""), _now(ts))
    owner_pid = person_id(owner_qq)
    try:
        with closing(_db()) as c:
            c.execute("INSERT OR IGNORE INTO goal(id,owner_qq,text,motive,origin,"
                      "success,status,parent_event,created) VALUES(?,?,?,?,?,?,?,?,?)",
                      (gid, owner_pid, t[:200], str(motive or "")[:200],
                       str(origin or "")[:40], str(success or "")[:200],
                       "active", str(parent_event or ""), _now(ts)))
            c.commit()
            return gid
    except Exception as e:
        print("[认知] 目标写入失败 " + type(e).__name__, flush=True)
        return ""


def close_goal(gid, status="done"):
    if status not in ("done", "abandoned", "blocked"):
        return False
    try:
        with closing(_db()) as c:
            c.execute("UPDATE goal SET status=?, closed=? WHERE id=?",
                      (status, _now(), str(gid)))
            c.commit()
            return True
    except Exception:
        return False


def active_goals(limit=10):
    try:
        c = _ro_db()
        if c is None:
            return []
        with closing(c):
            rows = c.execute(f"SELECT * FROM goal WHERE status='active' AND {VALID_GOAL_SQL} "
                             "ORDER BY created DESC LIMIT ?", (int(limit),)).fetchall()
            return [dict(r) for r in rows]
    except Exception:
        return []


# ── 行动与回执 ────────────────────────────────────
def record_action(kind, target_qq="", topic_qq="", visibility="private",
                  scope="", text="", reason="", goal_id="", evidence=(),
                  state="submitted", ts=None):
    """一条对外动作。默认状态就是 submitted —— 调到这里时消息已经发出去了。

    真正的「接受/失败」由回执另写，见 mark_action 与 _handle_api_reply。
    """
    st = state if state in ACTION_STATES else "submitted"
    aid = "act_" + _sha(kind, str(target_qq or ""), _now(ts), text[:40])
    now = _now(ts)
    target_pid = person_id(target_qq)
    topic_pid = person_id(topic_qq)
    try:
        with closing(_db()) as c:
            c.execute("INSERT INTO action(id,kind,goal_id,target_qq,topic_qq,"
                      "visibility,scope,text,state,reason,event_ids,echo,created,updated) "
                      "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (aid, str(kind or "")[:24], str(goal_id or ""),
                       target_pid, topic_pid,
                       str(visibility or "private")[:12], str(scope or "")[:60],
                       str(text or "")[:400], st, str(reason or "")[:200],
                       _j([str(x) for x in (evidence or []) if x]), "", now, now))
            c.commit()
            return aid
    except Exception as e:
        print("[认知] 行动写入失败 " + type(e).__name__, flush=True)
        return ""


def latest_event_id(kind):
    """最近一条某类真实事件的 id（只读）。用作主动动作的生成触发证据。"""
    try:
        c = _ro_db()
        if c is None:
            return ""
        with closing(c):
            row = c.execute("SELECT id FROM event WHERE kind=? ORDER BY created DESC LIMIT 1",
                            (str(kind),)).fetchone()
            return row["id"] if row else ""
    except Exception:
        return ""


def bind_action_echo(action_id, echo):
    try:
        with closing(_db()) as c:
            c.execute("UPDATE action SET echo=? WHERE id=?", (str(echo or "")[:80],
                                                              str(action_id)))
            c.commit()
            return True
    except Exception:
        return False


def mark_action(action_id, state, result="", source="onebot_receipt"):
    """按状态机推进。乱序/倒退的回执不写，避免「失败后又变成已送达」。

    source 说的是这条终态从哪来的：QQ 的回包是 onebot_receipt，
    她自己查证的结果是 tool_result。将来接审计时，这两种可信度不一样。
    """
    st = str(state or "")
    if not action_id or st not in ACTION_STATES:
        return False
    try:
        with closing(_db()) as c:
            row = c.execute("SELECT state FROM action WHERE id=?",
                            (str(action_id),)).fetchone()
            if not row:
                return False
            cur = str(row["state"])
            if st != cur and st not in _ALLOWED.get(cur, set()):
                print("[认知] 忽略越级回执 %s: %s -> %s" % (action_id, cur, st), flush=True)
                return False
            result_row = c.execute("SELECT scope, visibility, target_qq, topic_qq FROM action WHERE id=?",
                                   (str(action_id),)).fetchone()
            now = _now()
            c.execute("UPDATE action SET state=?, updated=? WHERE id=?",
                      (st, now, str(action_id)))
            if st in ("accepted", "failed", "unknown"):
                eid = "evt_" + _sha("action_result", action_id, st)
                c.execute("INSERT OR IGNORE INTO event(id,kind,ts,session,actor_qq,topic_qq,"
                          "source,visibility,payload,dedupe,created) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                          (eid, "action_result", now, result_row["scope"], "",
                           result_row["topic_qq"], str(source or "onebot_receipt")[:24],
                           result_row["visibility"],
                           _j({"action_id": str(action_id), "state": st,
                               "result": str(result or "")[:80]}),
                           "receipt:" + str(action_id) + ":" + st, now))
            c.commit()
            return True
    except Exception:
        return False


def action_by_echo(echo):
    try:
        c = _ro_db()
        if c is None:
            return None
        with closing(c):
            row = c.execute("SELECT * FROM action WHERE echo=?", (str(echo),)).fetchone()
            return dict(row) if row else None
    except Exception:
        return None


# ── 自我认识修订 ──────────────────────────────────
def attach_action_evidence(action_id, event_ids):
    """单一写入者：给已存在的动作补挂真实证据事件。只改 event_ids。"""
    ids = [str(x) for x in (event_ids or []) if str(x or "").strip()]
    try:
        with closing(_db()) as c:
            cur = c.execute("UPDATE action SET event_ids=? WHERE id=?",
                            (_j(ids), action_id))
            c.commit()
            return cur.rowcount > 0
    except Exception:
        return False


def note_self_view(text, reason="", evidence=(), ts=None):
    t = str(text or "").strip()
    if not t:
        return ""
    rid = "svr_" + _sha(t[:60], _now(ts))
    try:
        with closing(_db()) as c:
            c.execute("INSERT OR IGNORE INTO self_view_rev(id,ts,text,reason,event_ids)"
                      " VALUES(?,?,?,?,?)",
                      (rid, _now(ts), t[:200], str(reason or "")[:200],
                       _j([str(x) for x in (evidence or []) if x])))
            c.commit()
            return rid
    except Exception:
        return ""


def self_view_history(limit=20):
    try:
        c = _ro_db()
        if c is None:
            return []
        with closing(c):
            rows = c.execute("SELECT * FROM self_view_rev WHERE NOT EXISTS "
                             "(SELECT 1 FROM cognition_invalidation i WHERE "
                             "i.kind='self_view_rev' AND i.object_id=self_view_rev.id) "
                             "ORDER BY ts DESC LIMIT ?",
                             (int(limit),)).fetchall()
            return [dict(r) for r in rows]
    except Exception:
        return []


# ── 旧档案保守迁移 ────────────────────────────────
def import_legacy(rows, self_view="", dry_run=False):
    """把人格库里已有的条目搬进来，但**不假装知道它们是怎么来的**。

    旧条目只有「文本 + 写入时间」，没有当时的事件、也没有置信度。
    所以：
      · 时间用原记录的 ts，没有就 0（未知），不拿现在补；
      · 来源标 legacy，置信度留 None（不知道多可信）；
      · 不生成任何「经历」——没有事件支撑的经历是编的。
    幂等：用 meta 标记，重复调用不会翻倍。
    """
    if not dry_run:
        try:
            with closing(_db()) as c:
                done = c.execute("SELECT value FROM meta WHERE key='legacy_import_v1'").fetchone()
                if done:
                    return {"ok": True, "skipped": True, "added": 0}
        except Exception:
            pass
    added = 0
    kind_map = {"facts": "fact", "likes": "preference", "dislikes": "preference",
                "curious": "curiosity", "experiences": "experience_text"}
    try:
        for r in (rows or []):
            text = str((r or {}).get("text") or "").strip()
            if not text:
                continue
            kind = kind_map.get(str((r or {}).get("kind") or ""), "legacy")
            ts = float((r or {}).get("ts") or 0) or None
            if dry_run:
                added += 1
                continue
            if kind == "experience_text":
                # 旧「经历」只有一句话，没有对应事件 —— 记为 legacy 事件本身，
                # 不当成已核实的经历
                eid = record_event("legacy_note", ts=ts, source="legacy",
                                   payload={"text": text[:200], "kind": "experiences"},
                                   dedupe="legacy:exp:" + text[:80])
                if not eid:
                    return {"ok": False, "added": added, "error": "event_write_failed"}
                with closing(_db()) as c2:
                    c2.execute("INSERT OR IGNORE INTO episode(id,ts,summary,"
                               "event_ids,perspective,is_legacy) VALUES(?,?,?,?,?,1)",
                               ("epi_" + _sha("legacy", text[:60]),
                                float(ts or 0), text[:400], _j([eid]), "self"))
                    c2.commit()
            elif not add_belief(text, confidence=None, source="legacy", is_legacy=True, ts=ts):
                return {"ok": False, "added": added, "error": "belief_write_failed"}
            added += 1
        if self_view and str(self_view).strip() and not dry_run:
            if not note_self_view(str(self_view).strip(), reason="legacy import"):
                return {"ok": False, "added": added, "error": "self_view_write_failed"}
        if not dry_run:
            with closing(_db()) as c:
                c.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)",
                          ("legacy_import_v1", _j({"ts": time.time(), "added": added})))
                c.commit()
    except Exception as e:
        print("[认知] 迁移失败 " + type(e).__name__ + ": " + str(e)[:80], flush=True)
        return {"ok": False, "added": added, "error": type(e).__name__}
    return {"ok": True, "added": added, "skipped": False}


def _archive_text(text):
    return " ".join(str(text or "").split())


def backfill_legacy_provenance(rows=None, apply=False):
    """给旧信念登记「这句话出自哪条旧档案」，不伪造经历、不冒充支持。

    relation='origin' 只说明文本来源；它不把旧信念变成已验证事实，
    也不改 is_legacy/source/confidence。对不上档案的旧信念保持无证据，
    并在 meta 里留下名单，等以后找到真实来源再说。
    """
    if rows is None:
        import persona_store
        rows = persona_store.all_rows(with_ids=True)
    archive = []
    for row in (rows or []):
        text = _archive_text((row or {}).get("text"))
        if text:
            archive.append({"id": (row or {}).get("id"),
                            "kind": str((row or {}).get("kind") or ""),
                            "text": text,
                            "ts": float((row or {}).get("ts") or 0)})
    exact = {}
    for row in archive:
        exact.setdefault(row["text"], []).append(row)
    try:
        with closing(_db()) as c:
            beliefs = [dict(r) for r in c.execute(
                "SELECT id, proposition, first_ts FROM belief WHERE is_legacy=1 "
                "AND NOT EXISTS (SELECT 1 FROM belief_evidence be "
                "WHERE be.belief_id=belief.id) ORDER BY id")]
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "linked": 0,
                "unmatched": [], "dry_run": not apply}
    linked = matched = 0
    matched_ids, unmatched, multi, failed = [], [], [], []
    for belief in beliefs:
        target = _archive_text(belief.get("proposition"))
        candidates = exact.get(target) or [
            row for row in archive
            if len(target) >= 6 and row["text"].startswith(target)]
        if not candidates:
            unmatched.append(belief["id"])
            continue
        candidates.sort(key=lambda row: (
            row["ts"] if row["ts"] > 0 else float("inf"),
            row["id"] if isinstance(row["id"], int) else 0))
        if len(candidates) > 1:
            multi.append(belief["id"])
        if not apply:
            matched += 1
            matched_ids.append(belief["id"])
            continue
        row = candidates[0]
        ts = row["ts"] if row["ts"] > 0 else float(belief.get("first_ts") or 0)
        eid = record_event(
            "legacy_note", ts=ts, source="legacy_archive",
            payload={"text": row["text"][:200], "kind": row["kind"],
                     "archive": "persona.db#memory:%s" % row["id"]},
            dedupe="legacy:belief:" + belief["id"])
        if not eid:
            failed.append(belief["id"])
            continue
        try:
            with _transaction() as c2:
                c2.execute("INSERT OR IGNORE INTO belief_evidence"
                           "(belief_id,event_id,relation,weight,ts) VALUES(?,?,?,?,?)",
                           (belief["id"], eid, "origin", 1.0, ts))
        except Exception:
            failed.append(belief["id"])
            continue
        linked += 1
        matched_ids.append(belief["id"])
    if apply:
        try:
            with _transaction() as c3:
                total_origin = int(c3.execute(
                    "SELECT COUNT(DISTINCT belief_id) FROM belief_evidence "
                    "WHERE relation='origin'").fetchone()[0] or 0)
                c3.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)",
                           ("legacy_provenance_v1", _j({
                               "ts": time.time(), "linked_this_run": linked,
                               "total_origin": total_origin,
                               "unmatched": unmatched, "multi": multi,
                               "failed": failed})))
        except Exception:
            pass
    return {"ok": not failed, "dry_run": not apply, "scanned": len(beliefs),
            "linked": matched if not apply else linked,
            "matched_ids": matched_ids, "unmatched": unmatched,
            "multi": multi, "failed": failed}


@contextmanager
def _transaction():
    """New controls fail loudly, roll back atomically, and always close."""
    c = _db()
    try:
        c.execute('BEGIN IMMEDIATE')
        yield c
        c.commit()
    except BaseException:
        c.rollback()
        raise
    finally:
        c.close()


def revise_layer(layer, content, reason):
    """Append content-addressed state history, without enabling expression control."""
    if layer not in ('identity', 'boundary', 'personality', 'work_state'):
        raise ValueError('unknown cognition layer')
    if not str(reason).strip():
        raise ValueError('revision reason required')
    if isinstance(content, dict):
        if layer == 'personality' and content.get('self_view'):
            content = {**content, 'self_view': consumable_self_view(content['self_view'])}
        if layer == 'identity' and content.get('text'):
            content = {**content, 'text': consumable_identity(content['text'])}
    raw = _canonical(content)
    digest = hashlib.sha256((layer + '\n' + raw).encode('utf-8')).hexdigest()
    with _transaction() as c:
        previous = c.execute('SELECT content_hash FROM layer_revision WHERE layer=? '
                             'ORDER BY seq DESC LIMIT 1', (layer,)).fetchone()
        if previous and previous['content_hash'] == digest:
            return digest
        c.execute('INSERT INTO layer_revision(layer,content_hash,content,reason,ts) '
                  'VALUES(?,?,?,?,?)', (layer, digest, raw, str(reason), time.time()))
    return digest


def layer_history(layer, limit=20):
    with _transaction() as c:
        rows = [dict(r) for r in c.execute('SELECT * FROM layer_revision WHERE layer=? '
                                          'ORDER BY seq DESC LIMIT ?', (layer, int(limit)))]
    for row in rows:
        row['content'] = json.loads(row['content'])
    return rows


def record_consent(recipient, action, decision, reason):
    """Record an explicit scoped decision; friendliness is not consent."""
    import uuid
    if decision not in ('allow', 'deny') or not all(
            str(x).strip() for x in (recipient, action, reason)):
        raise ValueError('explicit recipient, action, decision and reason required')
    ident = 'consent_' + uuid.uuid4().hex
    with _transaction() as c:
        c.execute('INSERT INTO consent_record VALUES(?,?,?,?,?,?)',
                  (ident, str(recipient), str(action), decision, str(reason), time.time()))
    return ident


def revoke_consent(consent_id, reason):
    if not str(reason).strip():
        raise ValueError('revocation reason required')
    with _transaction() as c:
        if not c.execute('SELECT 1 FROM consent_record WHERE id=?', (consent_id,)).fetchone():
            return False
        c.execute('INSERT OR IGNORE INTO consent_revocation VALUES(?,?,?)',
                  (consent_id, str(reason), time.time()))
    return True


def consent_decision(recipient, action):
    with _transaction() as c:
        decisions = {r['decision'] for r in c.execute(
            'SELECT decision FROM consent_record s WHERE recipient=? AND action=? '
            'AND NOT EXISTS (SELECT 1 FROM consent_revocation r WHERE r.consent_id=s.id)',
            (str(recipient), str(action)))}
    return 'deny' if 'deny' in decisions else 'allow' if 'allow' in decisions else 'unknown'


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def prepare_outbox(logical_key, payload, parts=1):
    """Reserve immutable logical send intent. This does NOT authorize sending."""
    if not isinstance(logical_key, str) or not logical_key.strip():
        raise ValueError('logical key required')
    if type(parts) is not int or parts < 1:
        raise ValueError('positive part count required')
    raw = _canonical(payload)
    digest = hashlib.sha256(raw.encode('utf-8')).hexdigest()
    with _transaction() as c:
        row = c.execute('SELECT * FROM action_outbox WHERE logical_key=?',
                        (logical_key,)).fetchone()
        if row:
            if row['digest'] != digest or row['parts'] != parts:
                raise ValueError('logical key payload conflict')
        else:
            c.execute('INSERT INTO action_outbox VALUES(?,?,?,?,?)',
                      (logical_key, digest, raw, parts, time.time()))
            c.executemany('INSERT INTO outbox_part(logical_key,part,state) VALUES(?,?,?)',
                          [(logical_key, n, 'pending') for n in range(parts)])
    return digest


def claim_outbox(logical_key, part=0):
    """Durably mark submitted BEFORE I/O. Ambiguous sends are never reclaimable."""
    with _transaction() as c:
        return c.execute("UPDATE outbox_part SET state='submitted' WHERE logical_key=? "
                         "AND part=? AND state='pending'", (logical_key, part)).rowcount == 1


def record_outbox_receipt(logical_key, part, state, receipt=''):
    if state not in ('accepted', 'failed', 'unknown'):
        raise ValueError('invalid receipt state')
    with _transaction() as c:
        row = c.execute('SELECT * FROM outbox_part WHERE logical_key=? AND part=?',
                        (logical_key, part)).fetchone()
        if not row:
            return False
        if row['state'] != 'submitted':
            return row['state'] == state and row['receipt'] == str(receipt)
        c.execute('UPDATE outbox_part SET state=?,receipt=? WHERE logical_key=? AND part=?',
                  (state, str(receipt), logical_key, part))
        return True


def get_outbox(logical_key):
    with _transaction() as c:
        row = c.execute('SELECT * FROM action_outbox WHERE logical_key=?',
                        (logical_key,)).fetchone()
        if not row:
            return None
        result = dict(row)
        result['receipts'] = [dict(r) for r in c.execute(
            'SELECT * FROM outbox_part WHERE logical_key=? ORDER BY part', (logical_key,))]
    states = {r['state'] for r in result['receipts']}
    result['state'] = ('pending' if 'pending' in states else
                       'submitted' if 'submitted' in states else
                       next(iter(states)) if len(states) == 1 else 'partial')
    return result


def retract_evidence(event_id, reason):
    """Withdraw evidentiary use, never rewrite the original observation."""
    if not str(reason).strip():
        raise ValueError('retraction requires reason')
    with _transaction() as c:
        if not c.execute('SELECT 1 FROM event WHERE id=?', (event_id,)).fetchone():
            return False
        c.execute('INSERT OR IGNORE INTO evidence_retraction VALUES(?,?,?)',
                  (event_id, reason, time.time()))
        for kind in ('episode', 'commitment', 'self_view_rev', 'action'):
            for row in c.execute('SELECT id,event_ids FROM ' + kind).fetchall():
                if event_id in _uj(row['event_ids'], []):
                    c.execute('INSERT OR IGNORE INTO cognition_invalidation VALUES(?,?,?)',
                              (kind, row['id'], event_id))
        c.execute("UPDATE goal SET status='invalidated' WHERE parent_event=?", (event_id,))
        for row in c.execute('SELECT id FROM goal WHERE parent_event=?', (event_id,)):
            c.execute('INSERT OR IGNORE INTO cognition_invalidation VALUES(?,?,?)',
                      ('goal', row['id'], event_id))
        c.execute("UPDATE belief SET status='invalidated', confidence=NULL WHERE id IN "
                  "(SELECT belief_id FROM belief_evidence WHERE event_id=? "
                  "AND relation NOT LIKE 'history:%')", (event_id,))
    # Append new consumed-state versions, never edit historical layer contents.
    # Repeating a retraction also repairs a previously interrupted refresh.
    for layer in ('personality', 'identity'):
        history = layer_history(layer, limit=1)
        if history:
            revise_layer(layer, history[0]['content'], 'evidence retraction')
    return True


def consumable_identity(text):
    text = str(text or '')
    with _transaction() as c:
        withdrawn = [r['text'] for r in c.execute(
            "SELECT s.text FROM self_view_rev s WHERE EXISTS (SELECT 1 FROM cognition_invalidation i "
            "WHERE i.kind='self_view_rev' AND i.object_id=s.id)")]
    # An identity summary is a derived aggregate: without field-level provenance
    # conservatively drop the aggregate rather than leave a partial assertion.
    return '' if any(view and view in text and not consumable_self_view(view)
                     for view in withdrawn) else text


def cognition_cache_token():
    """Retractions override stable daily caches, including persisted snapshots."""
    with _transaction() as c:
        rows = [tuple(r) for r in c.execute(
            'SELECT kind,object_id,event_id FROM cognition_invalidation ORDER BY kind,object_id,event_id')]
        rows.extend(tuple(r) for r in c.execute(
            'SELECT event_id,reason,ts FROM evidence_retraction ORDER BY event_id'))
    return hashlib.sha256(_canonical(rows).encode('utf-8')).hexdigest()


def consumable_self_view(text):
    """Keep raw metadata/history immutable; suppress withdrawn derived text on read/save.

    A later *valid* revision can justify the same text again. Merely restoring an
    old metadata/layer version cannot do so.
    """
    text = str(text or '')
    if not text:
        return text
    with _transaction() as c:
        rows = c.execute('SELECT id,event_ids FROM self_view_rev WHERE text=? ORDER BY rowid DESC',
                         (text,)).fetchall()
        invalid = {r['object_id'] for r in c.execute(
            "SELECT object_id FROM cognition_invalidation WHERE kind='self_view_rev'")}
        if any(row['id'] in invalid for row in rows):
            latest = rows[0]
            refs = _uj(latest['event_ids'], [])
            # A new empty revision is not recomputation from valid evidence.
            if latest['id'] in invalid or not refs or any(not c.execute(
                    'SELECT 1 FROM event WHERE id=? AND NOT EXISTS '
                    '(SELECT 1 FROM evidence_retraction WHERE event_id=event.id)',
                    (eid,)).fetchone() for eid in refs):
                return ''
    return text


def evidence_valid(kind, object_id):
    """Conservative invalidation marker; history remains available for audit."""
    # 纯读判定：走只读连接，缺库时没有任何有效证据（X15，V01-D1）。
    c = _ro_db()
    if c is None:
        return False
    try:
        if kind == 'event':
            return bool(c.execute('SELECT 1 FROM event WHERE id=? AND NOT EXISTS '
                                  '(SELECT 1 FROM evidence_retraction WHERE event_id=event.id)',
                                  (object_id,)).fetchone())
        if kind == 'belief':
            return bool(c.execute(f"SELECT 1 FROM belief b WHERE id=? AND {ACTIVE_BELIEF_SQL}",
                                  (object_id,)).fetchone())
        if kind not in ('episode', 'commitment', 'self_view_rev', 'action', 'goal'):
            return False
        if kind in ('commitment', 'goal'):
            valid = VALID_COMMITMENT_SQL if kind == 'commitment' else VALID_GOAL_SQL
            return bool(c.execute(f"SELECT 1 FROM {kind} WHERE id=? AND {valid}",
                                  (object_id,)).fetchone())
        if not c.execute('SELECT 1 FROM ' + kind + ' WHERE id=?', (object_id,)).fetchone():
            return False
        return not bool(c.execute('SELECT 1 FROM cognition_invalidation WHERE kind=? '
                                 'AND object_id=?', (kind, object_id)).fetchone())
    finally:
        c.close()


def stats():
    tables = ("person", "event", "episode", "belief", "commitment",
              "goal", "action", "self_view_rev")
    out = {t: 0 for t in tables}
    out["beliefs_legacy"] = 0
    out["actions_by_state"] = {}
    try:
        c = _ro_db()
        if c is None:
            return out
        with closing(c):
            for t in tables:
                out[t] = c.execute("SELECT COUNT(*) n FROM %s" % t).fetchone()["n"]
            out["beliefs_legacy"] = c.execute(
                "SELECT COUNT(*) n FROM belief WHERE is_legacy=1").fetchone()["n"]
            out["actions_by_state"] = {
                r["state"]: r["n"] for r in c.execute(
                    "SELECT state, COUNT(*) n FROM action GROUP BY state")}
    except Exception as e:
        out["error"] = type(e).__name__
    return out



from self_model_tx import (  # noqa: E402
    _available_belief_id,
    _belief_targets,
    write_cognition_transaction,
    write_invalidation_transaction,
)
