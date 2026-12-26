"""审计回归。每例使用独立临时库，进程竞态使用 Node 模拟管道。"""
import builtins
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "engine", ROOT / "engine/qingyi_core"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import belief_updates
import self_model as sm
import vector_index as vi
from mind_service import MindService, _fmt_ts


class AuditFixes(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(
            os.environ, QINGYI_VECTOR_ENABLED="0", QINGYI_VECTOR_DB_PATH="",
            QINGYI_PRIVATE_CHAT_DIR=str(self.tmp),
        ))
        self.db = self.tmp / "mind.sqlite"
        self.svc = MindService(self.db)
        self.addCleanup(vi._INDICES.pop, str(self.db.resolve()), None)

    def fact(self, text):
        eid = self.svc.record_turn(text)["user_event_id"]
        result = self.svc.commit_belief(text, source_event_id=eid)
        self.assertTrue(result["ok"], result)
        return result["projection"]["object_ids"]["belief"]

    def test_conflicting_assignment_rejected_even_for_value_only_quote(self):
        old = self.fact("Atlas VPS IP: 192.0.2.1")
        prop = "Atlas VPS IP: 192.0.2.2"
        original = "Orion VPS IP: 192.0.2.2"
        eid = self.svc.record_turn(original)["user_event_id"]
        for quote in (original, "192.0.2.2"):
            kw = dict(source_event_id=eid, quote=quote)
            result = self.svc.commit_belief(prop, **kw)
            self.assertEqual("unsupported_state_value", result["error"])
            rev = self.svc.revise_belief(old, prop, "迁移", **kw)
            self.assertEqual(["unsupported_state_value"], rev["reasons"])
        self.assertFalse(self.svc.commit_belief(prop, source_text=original)["ok"])
        self.assertEqual({old: "Atlas VPS IP: 192.0.2.1"}, sm.active_belief_texts(self.svc.session_scope))

    def test_assignment_checks_field_subject_and_entire_value(self):
        for source in ("甲默认模型是Neon", "乙主力模型是Neon", "甲主力模型是NeonPlus"):
            self.assertFalse(belief_updates.supports_value("甲主力模型是Neon", source))
        self.assertTrue(belief_updates.supports_value("甲主力模型是Neon", "甲主力模型改用NEON"))

    def test_bare_value_never_retires_named_host(self):
        old = self.fact("Atlas VPS IP: 192.0.2.1")
        eid = self.svc.record_turn("192.0.2.2")["user_event_id"]
        result = self.svc.commit_belief("Atlas VPS IP: 192.0.2.2", source_event_id=eid)
        self.assertEqual([], result["superseded_ids"])
        self.assertTrue(sm.active_belief_in_scope(old, self.svc.session_scope))

    def test_failed_turn_does_not_apply_emotion(self):
        with patch.object(sm, "record_event", return_value=""), \
                patch.object(self.svc, "_apply_emotion_event") as emotion:
            for result in (self.svc.record_turn("真实消息", "收到"),
                           self.svc.record_turn("预写消息", prewrite_only=True),
                           self.svc.record_turn("", "明天一起去看花")):
                self.assertFalse(result["ok"])
                self.assertEqual("event_write_failed", result["error"])
            emotion.assert_not_called()

    def test_empty_source_ids_abort_writes(self):
        goal = self.svc.add_goal("整理照片")["goal_id"]
        bid = self.fact("家里有一只猫")
        with patch.object(sm, "record_event", return_value=""):
            for result in (self.svc.commit_belief("新事实"), self.svc.add_commitment("提醒喝水"),
                           self.svc.add_goal("整理相册"), self.svc.complete_commitment(goal, note="完成"),
                           self.svc.revise_belief(bid, "家里有两只猫", "修正"),
                           sm.import_legacy([{"kind": "experiences", "text": "旧记录"}])):
                self.assertFalse(result["ok"])
                self.assertEqual("event_write_failed", result["error"])
        self.assertEqual([goal], [g["id"] for g in sm.active_goals()])

    def test_empty_object_ids_are_failures(self):
        bid = self.fact("书架在客厅")
        with patch.object(sm, "add_goal", return_value=""):
            self.assertEqual("goal_write_failed", self.svc.add_goal("买书")["error"])
        with patch.object(sm, "revise_belief", return_value=""):
            self.assertEqual("revision_write_failed", self.svc.revise_belief(bid, "书架在卧室", "搬家")["error"])
        with patch("mind_service.cw.commit", return_value={"decision": "accept", "object_ids": {}}):
            self.assertEqual("belief_write_failed", self.svc.commit_belief("新书")["error"])
            self.assertEqual("commitment_write_failed", self.svc.add_commitment("借书")["error"])

    def test_retraction_and_invalidation_are_independent_filters(self):
        first, second, third, keep = [self.svc.add_commitment("明天帮你整理" + t)
                                      for t in ("书架", "照片", "资料", "桌面")]
        def cid(result):
            return result["projection"]["object_ids"]["commitment"]
        self.assertTrue(sm.retract_evidence(first["event_id"], "撤回"))
        goal = self.svc.add_goal("记录气温")
        with closing(sm._db()) as c, c:
            c.execute("INSERT INTO cognition_invalidation VALUES('commitment',?,?)",
                      (cid(second), second["event_id"]))
            for row in (third, goal):
                c.execute("INSERT INTO evidence_retraction VALUES(?, '撤回', 1)", (row["event_id"],))
        result = self.svc.list_commitments()
        self.assertEqual([cid(keep)], [r["id"] for r in result["commitments"]])
        self.assertEqual([], result["goals"])
        self.assertEqual([], sm.active_goals())
        self.assertEqual([cid(keep)], [r["object_id"] for r in result["attention"]["entries"]])
        self.assertFalse(sm.evidence_valid("commitment", cid(third)))
        self.assertEqual(4, len(self.svc.list_commitments(include_closed=True)["commitments"]))

    def test_attention_deadline_prefers_due_ts_and_falls_back(self):
        now = 1796000000
        self.svc.add_commitment("帮你整理书架", due_ts=now + 3600, now=now)
        def render():
            return self.svc.prepare_context("还有什么事", now=now, recall_budget=0)["context_text"]
        self.assertIn("截止 " + _fmt_ts(now + 3600), render())
        entry = {"text": "整理桌面", "object_id": "test", "deadline": now + 7200}
        with patch.object(self.svc, "list_attention", return_value={"entries": [entry]}):
            self.assertIn("截止 " + _fmt_ts(entry["deadline"]), render())
            entry["due_ts"] = now
            self.assertIn("截止 " + _fmt_ts(now), render())

    def test_cached_dependency_errors_are_fresh(self):
        vi.reset_runtime_deps_cache()
        self.addCleanup(vi.reset_runtime_deps_cache)
        original = builtins.__import__
        def fail(name, *args, **kwargs):
            if name == "numpy":
                raise ImportError("missing test package")
            return original(name, *args, **kwargs)
        errors = []
        with patch.object(builtins, "__import__", fail), patch.object(vi, "_DEPS_WARNED", True), \
                patch.object(vi, "DEFAULT_PYDEPS_CANDIDATES", ()):
            for _ in range(8):
                with self.assertRaisesRegex(ImportError, "missing test package") as ctx:
                    vi._ensure_runtime_deps()
                errors.append(ctx.exception)
        self.assertEqual(len(errors), len({id(e) for e in errors}))
        self.assertEqual((ImportError, "missing test package"), vi._DEPS_ERROR)

    def test_batched_beliefs_preserve_order_and_evidence(self):
        one = sm.record_event("private_message", session="z", visibility="group", dedupe="one")
        two = sm.record_event("private_message", session="a", dedupe="two")
        fake = sm.record_event("private_message", session="fake", payload={"synthetic": True}, dedupe="fake")
        withdrawn = sm.record_event("private_message", session="old", dedupe="old")
        ids = [f"bel_{i:04}" for i in range(805)]
        with closing(sm._db()) as c, c:
            c.executemany("INSERT INTO belief(id,proposition,first_ts,last_ts) VALUES(?,?,1,?)",
                          [(bid, "测试" + bid, i) for i, bid in enumerate(ids)])
            c.executemany("INSERT INTO belief_evidence(belief_id,event_id,ts) VALUES(?,?,1)",
                          [(bid, one) for bid in ids[2:]] +
                          [(ids[1], withdrawn), (ids[-1], two), (ids[-1], fake)])
            c.executemany("INSERT INTO claim_span(belief_id,event_id,span_start,span_end,quote,ts) "
                          "VALUES(?,?,?,10,'quote',1)", [(ids[-1], e, n) for e, n in
                                                        [(two, 5), (fake, 1), (one, 2), (two, 0)]])
            c.execute("INSERT INTO evidence_retraction VALUES(?, '撤回', 1)", (withdrawn,))
        conn = sm._ro_db()
        statements = []
        conn.set_trace_callback(statements.append)
        with patch.object(sm, "_ro_db", return_value=conn):
            rows = sm.retrieval_beliefs(limit=805, belief_ids=ids, strict=True)
        self.assertLessEqual(len(statements), 7)
        self.assertEqual(ids[::-1], [row["id"] for row in rows])
        self.assertEqual(sorted([one, two]), rows[0]["evidence_event_ids"])
        self.assertEqual(["a", "z"], rows[0]["source_sessions"])
        self.assertEqual("private", rows[0]["visibility"])
        self.assertEqual("group", rows[400]["visibility"])
        self.assertEqual(sorted([(one, 2), (two, 0), (two, 5)]),
                         [(s["event_id"], s["span_start"]) for s in rows[0]["evidence_spans"]])
        self.assertTrue(rows[-2]["invalidated"])
        self.assertFalse(rows[-1]["invalidated"])

    def test_belief_row_cache_tracks_matrix_changes(self):
        import numpy as np

        class Encoder:
            dim = 2

            def encode(self, texts, **kwargs):
                return np.tile(np.array([[1., 0.]], dtype=np.float32), (len(texts), 1))

        def item(bid, kind="belief", ts=1):
            return dict(doc_key="belief:" + bid, ref_ids=[bid], item_type=kind,
                        ts=ts, text=bid, content_hash=bid)

        idx = vi.VectorIndex(self.db)
        with patch.object(vi, "is_enabled", return_value=True), \
                patch.object(vi, "_ensure_runtime_deps", return_value=(np, None)), \
                patch.object(vi, "get_encoder", return_value=Encoder()):
            idx._upsert_rows([item("a", "chat_window"), item("b", ts=2)])
            self.assertTrue(idx._ensure_matrix_loaded())
            self.assertEqual([1], idx._belief_rows)
            idx._upsert_rows([item("a"), item("b", "chat_window"), item("c", ts=20)])
            self.assertEqual([0, 2], idx._belief_rows)
            self.assertEqual({"a": 1.}, idx.query_belief_cosines("test", as_of_time=5))
            idx.remove_beliefs(["a"])
            self.assertEqual([], idx._belief_rows)
            self.assertEqual({"c": 1.}, idx.query_belief_cosines("test", as_of_time=25))
            self.assertEqual([1], idx._belief_rows)

    def node(self, code):
        proc = subprocess.run(["node", "--input-type=module", "-e", code, str(self.db)],
                              cwd=ROOT, capture_output=True, encoding="utf8", timeout=10)
        self.assertEqual(0, proc.returncode, proc.stderr)

    def test_epipe_late_exit_and_graceful_shutdown(self):
        self.node(r"""
            import assert from 'node:assert/strict'
            import child from 'node:child_process'
            import { syncBuiltinESMExports } from 'node:module'
            import { EventEmitter } from 'node:events'
            import { PassThrough } from 'node:stream'
            child.spawn = () => {
              const p = Object.assign(new EventEmitter(), {
                stdin: new PassThrough(), stderr: new PassThrough(), stdout: new PassThrough(),
                exitCode: null, killed: false, kill() { this.killed = true },
              })
              queueMicrotask(() => p.stdout.write('{"ready":true}\n'))
              return p
            }
            syncBuiltinESMExports()
            const {MindWorkerClient} = await import('./client.js')
            const make = () => new MindWorkerClient({dbPath: process.argv[1]})
            const c = make()
            await c.ensureStarted()
            const old = c.proc
            const failed = c.call('ping')
            await new Promise(resolve => setImmediate(resolve))
            old.stdin.emit('error', new Error('EPIPE'))
            await assert.rejects(failed, /EPIPE/)
            c.lastCrashAt = 0
            await c.ensureStarted()
            const next = c.proc
            const pending = c.call('ping')
            await new Promise(resolve => setImmediate(resolve))
            old.emit('exit', 1, null)
            assert.equal(c.proc, next)
            assert.equal(next.killed, false)
            const {id} = JSON.parse(next.stdin.read())
            next.stdout.write(JSON.stringify({id, ok:true, result:42}) + '\n')
            assert.equal(await pending, 42)
            const stopped = c.stop()
            assert.equal(JSON.parse(next.stdin.read()).op, 'shutdown')
            assert.equal(next.killed, false)
            next.stdin.emit('error', new Error('EPIPE'))
            assert.equal(next.killed, false)
            next.exitCode = 0
            next.emit('exit', 0, null)
            await stopped
            assert.equal(next.killed, false)
            const blocked = make()
            await blocked.ensureStarted()
            const hung = blocked.proc
            await blocked.stop(15)
            assert.equal(hung.killed, true)
        """)

    def test_dispose_awaits_current_drain_and_checks_rpc_result(self):
        self.node(r"""
            import assert from 'node:assert/strict'
            import { dirname } from 'node:path'
            import { MindWorkerClient } from './client.js'
            import { apply } from './index.js'
            MindWorkerClient.prototype.ensureStarted = async () => {}
            const dbPath = process.argv[1], cwd = dirname(dbPath)
            const hooks = {}, local = {}, logs = [], calls = []
            const agent = {session:{id:'test', header:{cwd}}, ctx:{on(k,f){local[k]=f}}}
            const ctx = {on(k,f){hooks[k]=f}, agents:{list:()=>[agent]},
                         logger:{warn:s=>logs.push(s), info:s=>logs.push(s)}}
            const api = apply(ctx, {dbPath, scopeCwd:cwd, logFile:'', writeTimeoutMs:500})
            const gate = Promise.withResolvers()
            api.worker.call = async (op,p) => {
              if (op !== 'record_turn') return {context_text:''}
              calls.push(p.user_text)
              if (calls.length === 1) return gate.promise
              return {ok:true}
            }
            api.worker.stop = async () => calls.push('stop')
            for (const content of ['第一轮', '第二轮']) {
              local['agent/inbox/inserted']({message:{content}})
              local['agent/turn-stopping']({})
            }
            const writing = api.flushWrites()
            await new Promise(resolve => setImmediate(resolve))
            const stopped = hooks.dispose()
            await new Promise(resolve => setImmediate(resolve))
            assert.deepEqual(calls, ['第一轮'])
            gate.resolve({ok:false, error:'event_write_failed'})
            await Promise.all([writing, stopped])
            assert.deepEqual(calls, ['第一轮','第二轮','stop'])
            assert.equal(logs.filter(s=>s.includes('record_turn failed')).length,1)
            assert.equal(logs.filter(s=>s.includes('record_turn ok')).length,1)
        """)
