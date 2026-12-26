"""她自己的「认知账本」：事件、经历、信念、承诺、目标、行动。

这是《人格内核路线》阶段 0 和 1 的落地：

  阶段 0（统一证据）
    · 真实发生过的事有稳定 ID，重复观察不会记成两件事；
    · 人物有稳定身份（QQ → person），话题主体和收件人是两个字段；
    · 每一个对外动作都留一条账：为什么产生、发给谁、到哪一步了；
    · 「发出」「Bot 接受」「对方看到」必须分开写 —— 发出请求不等于送达。

  阶段 1（自传体记忆）
    · 经历 / 信念 / 承诺 / 目标彼此关联，而不是几串短文本；
    · 信念只能「修订」，不能覆盖：修订必须带理由和证据；
    · 能回答「什么改变了你的想法」—— 答案来自修订记录与真实事件；
    · 旧档案保守迁移：来源标 legacy、时间未知就留空，不补造生平。

设计边界（对应路线文档第 3.2 节）：
    本模块是状态/事实的**唯一写入者**。LLM 只能通过这里的显式 API 提交候选，
    不能直接写「发生过什么 / 我已完成 / 我的人格变了」。

不用图数据库：对象少、关系浅，SQLite 的关联表足够，而且可断点回放。
"""
import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS layer_revision (
 seq INTEGER PRIMARY KEY AUTOINCREMENT, layer TEXT NOT NULL,
 content_hash TEXT NOT NULL, content TEXT NOT NULL, reason TEXT NOT NULL,
 ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS consent_record (
 id TEXT PRIMARY KEY, recipient TEXT NOT NULL, action TEXT NOT NULL,
 decision TEXT NOT NULL, reason TEXT NOT NULL, ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS consent_revocation (
 consent_id TEXT PRIMARY KEY, reason TEXT NOT NULL, ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS action_outbox (
 logical_key TEXT PRIMARY KEY, digest TEXT NOT NULL, payload TEXT NOT NULL,
 parts INTEGER NOT NULL, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS outbox_part (
 logical_key TEXT NOT NULL, part INTEGER NOT NULL, state TEXT NOT NULL,
 receipt TEXT NOT NULL DEFAULT '', PRIMARY KEY(logical_key, part)
);
CREATE TABLE IF NOT EXISTS evidence_retraction (
 event_id TEXT PRIMARY KEY, reason TEXT NOT NULL, ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS cognition_invalidation (
 kind TEXT NOT NULL, object_id TEXT NOT NULL, event_id TEXT NOT NULL,
 PRIMARY KEY(kind, object_id, event_id)
);
CREATE TABLE IF NOT EXISTS person (
    id          TEXT PRIMARY KEY,
    qq          TEXT UNIQUE,
    aliases     TEXT NOT NULL DEFAULT '[]',
    first_seen  REAL NOT NULL,
    last_seen   REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS event (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    ts          REAL NOT NULL,
    session     TEXT NOT NULL DEFAULT '',
    actor_qq    TEXT NOT NULL DEFAULT '',
    topic_qq    TEXT NOT NULL DEFAULT '',
    source      TEXT NOT NULL DEFAULT '',
    visibility  TEXT NOT NULL DEFAULT 'private',
    payload     TEXT NOT NULL DEFAULT '{}',
    dedupe      TEXT UNIQUE,
    created     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_event_ts ON event(ts);
CREATE INDEX IF NOT EXISTS idx_event_topic ON event(topic_qq);

CREATE TABLE IF NOT EXISTS episode (
    id          TEXT PRIMARY KEY,
    ts          REAL NOT NULL,
    summary     TEXT NOT NULL,
    event_ids   TEXT NOT NULL DEFAULT '[]',
    perspective TEXT NOT NULL DEFAULT 'self',
    is_legacy   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS belief (
    id          TEXT PRIMARY KEY,
    proposition TEXT NOT NULL,
    subject_qq  TEXT NOT NULL DEFAULT '',
    confidence  REAL,
    status      TEXT NOT NULL DEFAULT 'active',
    source      TEXT NOT NULL DEFAULT '',
    first_ts    REAL NOT NULL,
    last_ts     REAL NOT NULL,
    is_legacy   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS belief_evidence (
    belief_id   TEXT NOT NULL,
    event_id    TEXT NOT NULL,
    relation    TEXT NOT NULL DEFAULT 'support',
    weight      REAL NOT NULL DEFAULT 1.0,
    ts          REAL NOT NULL,
    PRIMARY KEY (belief_id, event_id, relation)
);

CREATE TABLE IF NOT EXISTS belief_revision (
    id          TEXT PRIMARY KEY,
    belief_id   TEXT NOT NULL,
    old_text    TEXT NOT NULL DEFAULT '',
    new_text    TEXT NOT NULL,
    reason      TEXT NOT NULL DEFAULT '',
    event_ids   TEXT NOT NULL DEFAULT '[]',
    ts          REAL NOT NULL
);

-- M02：一条命题绑定一句原话。belief_evidence 只说「挂哪个事件」，
-- 这里说「挂的是那个事件里的哪一段」，quote/offset 可逐字复核。
CREATE TABLE IF NOT EXISTS claim_span (
    belief_id       TEXT NOT NULL,
    event_id        TEXT NOT NULL,
    quote           TEXT NOT NULL,
    span_start      INTEGER NOT NULL,
    span_end        INTEGER NOT NULL,
    source_revision TEXT NOT NULL DEFAULT '',
    match_kind      TEXT NOT NULL DEFAULT 'model_quote',
    subject_ref     TEXT NOT NULL DEFAULT '',
    subject_basis   TEXT NOT NULL DEFAULT '',
    ts              REAL NOT NULL,
    PRIMARY KEY (belief_id, event_id, span_start, span_end)
);
CREATE INDEX IF NOT EXISTS idx_claim_span_event ON claim_span(event_id);

-- 无依据/暂缓的命题留在这里等人工或后续证据，绝不混进已核验信念（X05）。
CREATE TABLE IF NOT EXISTS claim_candidate (
    id                   TEXT PRIMARY KEY,
    restatement          TEXT NOT NULL,
    kind                 TEXT NOT NULL DEFAULT '',
    subject_ref          TEXT NOT NULL DEFAULT '',
    decision             TEXT NOT NULL,
    reasons              TEXT NOT NULL DEFAULT '[]',
    evidence             TEXT NOT NULL DEFAULT '[]',
    source_session       TEXT NOT NULL DEFAULT '',
    visibility           TEXT NOT NULL DEFAULT 'private',
    candidate_confidence REAL,
    state                TEXT NOT NULL DEFAULT 'pending_review',
    created              REAL NOT NULL,
    dedupe               TEXT UNIQUE
);

CREATE TABLE IF NOT EXISTS commitment (
    id          TEXT PRIMARY KEY,
    to_qq       TEXT NOT NULL DEFAULT '',
    text        TEXT NOT NULL,
    due_ts      REAL,
    status      TEXT NOT NULL DEFAULT 'open',
    created     REAL NOT NULL,
    closed      REAL,
    event_ids   TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS goal (
    id          TEXT PRIMARY KEY,
    owner_qq    TEXT NOT NULL DEFAULT '',
    text        TEXT NOT NULL,
    motive      TEXT NOT NULL DEFAULT '',
    origin      TEXT NOT NULL DEFAULT '',
    success     TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'active',
    parent_event TEXT NOT NULL DEFAULT '',
    created     REAL NOT NULL,
    closed      REAL
);

CREATE TABLE IF NOT EXISTS action (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    goal_id     TEXT NOT NULL DEFAULT '',
    target_qq   TEXT NOT NULL DEFAULT '',
    topic_qq    TEXT NOT NULL DEFAULT '',
    visibility  TEXT NOT NULL DEFAULT 'private',
    scope       TEXT NOT NULL DEFAULT '',
    text        TEXT NOT NULL DEFAULT '',
    state       TEXT NOT NULL DEFAULT 'proposed',
    reason      TEXT NOT NULL DEFAULT '',
    event_ids   TEXT NOT NULL DEFAULT '[]',
    echo        TEXT NOT NULL DEFAULT '',
    created     REAL NOT NULL,
    updated     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_action_state ON action(state);

CREATE TABLE IF NOT EXISTS self_view_rev (
    id          TEXT PRIMARY KEY,
    ts          REAL NOT NULL,
    text        TEXT NOT NULL,
    reason      TEXT NOT NULL DEFAULT '',
    event_ids   TEXT NOT NULL DEFAULT '[]'
);

CREATE TRIGGER IF NOT EXISTS invalidate_reused_belief_evidence
AFTER INSERT ON belief_evidence
WHEN EXISTS (SELECT 1 FROM evidence_retraction WHERE event_id=NEW.event_id)
BEGIN
 UPDATE belief SET status='invalidated', confidence=NULL WHERE id=NEW.belief_id;
END;
CREATE TRIGGER IF NOT EXISTS invalidate_reused_goal
AFTER INSERT ON goal
WHEN EXISTS (SELECT 1 FROM evidence_retraction WHERE event_id=NEW.parent_event)
BEGIN
 UPDATE goal SET status='invalidated' WHERE id=NEW.id;
 INSERT OR IGNORE INTO cognition_invalidation VALUES('goal',NEW.id,NEW.parent_event);
END;
CREATE TRIGGER IF NOT EXISTS invalidate_reused_self_view
AFTER INSERT ON self_view_rev
BEGIN
 INSERT OR IGNORE INTO cognition_invalidation
 SELECT 'self_view_rev', NEW.id, r.event_id FROM evidence_retraction r
 JOIN json_each(NEW.event_ids) j ON j.value=r.event_id;
END;
CREATE TRIGGER IF NOT EXISTS invalidate_reused_episode
AFTER INSERT ON episode
BEGIN
 INSERT OR IGNORE INTO cognition_invalidation
 SELECT 'episode', NEW.id, r.event_id FROM evidence_retraction r
 JOIN json_each(NEW.event_ids) j ON j.value=r.event_id;
END;
CREATE TRIGGER IF NOT EXISTS invalidate_reused_commitment
AFTER INSERT ON commitment
BEGIN
 INSERT OR IGNORE INTO cognition_invalidation
 SELECT 'commitment', NEW.id, r.event_id FROM evidence_retraction r
 JOIN json_each(NEW.event_ids) j ON j.value=r.event_id;
END;
CREATE TABLE IF NOT EXISTS meta (
    key         TEXT PRIMARY KEY,
    value       TEXT
);

-- M05：派生来源 DAG 与失效传播（统一方案 §20.5）。边方向 derived→source；
-- 修正记录不可变只追加；对象状态单调（失效不洗回）；epoch 存 meta，
-- 快照与 epoch 推进在同一事务里落账。旧 cognition_invalidation 路径不动。
CREATE TABLE IF NOT EXISTS derivation_edge (
    derived_id   TEXT NOT NULL,
    source_id    TEXT NOT NULL,
    derived_kind TEXT NOT NULL DEFAULT '',
    source_kind  TEXT NOT NULL DEFAULT '',
    basis        TEXT NOT NULL DEFAULT '',
    ts           REAL NOT NULL,
    PRIMARY KEY (derived_id, source_id)
);
CREATE TABLE IF NOT EXISTS correction_record (
    id              TEXT PRIMARY KEY,
    kind            TEXT NOT NULL,
    target_id       TEXT NOT NULL,
    reason          TEXT NOT NULL,
    scope           TEXT NOT NULL DEFAULT '',
    new_revision_id TEXT NOT NULL DEFAULT '',
    ts              REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS object_validity_state (
    object_id          TEXT PRIMARY KEY,
    status             TEXT NOT NULL,
    reasons            TEXT NOT NULL DEFAULT '[]',
    remaining_supports TEXT NOT NULL DEFAULT '[]',
    revoked_scopes     TEXT NOT NULL DEFAULT '[]',
    epoch              INTEGER NOT NULL,
    updated            REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS invalidation_snapshot (
    epoch          INTEGER NOT NULL,
    snapshot_id    TEXT NOT NULL,
    correction_ids TEXT NOT NULL DEFAULT '[]',
    payload        TEXT NOT NULL DEFAULT '{}',
    ts             REAL NOT NULL,
    PRIMARY KEY (epoch, snapshot_id)
);
"""

ACTION_STATES = ("proposed", "authorized", "generated", "submitted",
                 "accepted", "failed", "unknown")
# 收到回执只能从「已提交」往前走；不允许 failed 反过来变 accepted 这种幽灵复活
_ALLOWED = {
    "proposed": {"authorized", "failed", "unknown"},
    "authorized": {"generated", "failed", "unknown"},
    "generated": {"submitted", "failed", "unknown"},
    "submitted": {"accepted", "failed", "unknown"},
    "accepted": set(),
    "failed": set(),
    "unknown": set(),
}


