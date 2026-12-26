"""Revision, replacement and recall across the plugin, worker and SQLite."""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from worker import MindService, _dispatch
import self_model as sm
import vector_index


class BeliefRevisionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "mind.sqlite"
        self.enterContext(patch.dict(os.environ, QINGYI_VECTOR_ENABLED="0", QINGYI_VECTOR_DB_PATH=""))
        self.svc = MindService(self.db)
        self.addCleanup(vector_index._INDICES.pop, str(self.db.resolve()), None)

    def commit(self, text, **kwargs):
        result = _dispatch(self.svc, "commit_belief", dict(proposition=text, **kwargs))
        self.assertTrue(result["ok"], result)
        return result["projection"]["object_ids"]["belief"], result["superseded_ids"]

    def chain(self, bid):
        return self.svc.explain_belief(bid)["chains"][0]

    def run_tools(self, body):
        script = """
        import { apply } from './index.js'
        import assert from 'node:assert/strict'
        const tools = {}
        const ctx = {
          on() {},
          inject(deps, fn) {
            if (deps.includes('tools')) fn({ tools: { register(t) { tools[t.name] = t } } })
          }
        }
        const [dbPath, pythonPath] = process.argv.slice(1)
        assert.ok(dbPath && pythonPath)
        const cwd = (await import("node:path")).dirname(dbPath)
        const agent = {session:{id:'test',header:{cwd}}}
        ctx.agents = {list:()=>[agent]}
        const { worker } = apply(ctx, { dbPath, pythonPath, logFile: '', scopeCwd:cwd })
        for (const tool of Object.values(tools)) {
          const execute = tool.execute
          tool.execute = args => execute(args,{agent})
        }
        try {
          const remember = args => tools.mind_remember.execute({kind: 'belief', ...args})
        """ + body + """
        } finally { await worker.stop() }
        """
        result = subprocess.run(
            ["node", "--input-type=module", "-e", script, str(self.db), sys.executable],
            cwd=ROOT, capture_output=True, encoding="utf-8", timeout=30,
        )
        self.assertEqual(0, result.returncode, result.stderr)
        return result.stdout.strip()

    def test_natural_vps_update_reaches_remember_output(self):
        before = "2026-11-28 用户在某云主机买了海外独享 VPS（192.0.2.10，月付 5 美元）"
        bid, _ = self.commit(before)
        output = self.run_tools("""
          const call = worker.call.bind(worker)
          let hits
          worker.call = async (...args) => {
            const result = await call(...args)
            if (args[0] === 'commit_belief') hits = result.similar_active_beliefs
            return result
          }
          const result = await remember({text: '2026-12-15 换了新云主机 VPS 192.0.2.20'})
          assert.ok(result.ok, result.text)
          const rendered = tools.mind_remember.output.render({}, result)[0].text
          console.log(JSON.stringify([hits, rendered]))
        """)
        hits, rendered = json.loads(output)
        self.assertEqual(1, len(hits))
        self.assertEqual({"id", "proposition", "score"}, set(hits[0]))
        self.assertEqual((bid, before), (hits[0]["id"], hits[0]["proposition"]))
        self.assertTrue(0 < hits[0]["score"] <= 1)
        for part in ("注意：库里已有相似现役旧事实", "mind_revise", "supersedes_id", "并存", f"- [{bid}] {before}"):
            self.assertIn(part, rendered)
        self.assertEqual("active", self.chain(bid)["status"])

    def test_lexical_alert_preserves_strategy_and_plugin_identifiers(self):
        for before, after in (
            ("SC_V1 2023-2025 收益 +48%", "SC_V1 2026-12-20 聚宽八年回测证伪"),
            ("用户安装了 dsh-qq-link", "DSH-QQ-LINK 昨晚停止转发消息"),
        ):
            with self.subTest(after=after):
                bid, _ = self.commit(before)
                result = self.svc.commit_belief(after)
                self.assertEqual([bid], [h["id"] for h in result["similar_active_beliefs"]])
                self.assertEqual([], result["superseded_ids"])

    def test_coffee_alert_leaves_both_habits_active_and_skips_retry(self):
        old, _ = self.commit("用户早上爱喝咖啡")
        text = "用户戒咖啡改吃包子"
        result = self.svc.commit_belief(text)
        self.assertEqual([old], [h["id"] for h in result["similar_active_beliefs"]])
        self.assertEqual([], result["superseded_ids"])
        for bid in (old, result["projection"]["object_ids"]["belief"]):
            self.assertEqual("active", self.chain(bid)["status"])
            self.assertEqual([], self.chain(bid)["revisions"])
        self.assertEqual([], self.svc.commit_belief(text)["similar_active_beliefs"])

    def test_shared_date_and_address_do_not_trigger_unrelated_alert(self):
        self.commit("2026-12-15 用户早上爱喝咖啡")
        result = self.svc.commit_belief("2026-12-15 用户早上爱吃包子")
        self.assertEqual([], result["similar_active_beliefs"])
        result = self.svc.commit_belief("用户买了一把新的电吉他")
        self.assertEqual([], result["similar_active_beliefs"])

    def test_alert_only_ranks_two_active_same_scope_beliefs(self):
        self.commit("SC_V1 收益回测记录", session_scope="private:other")
        retired, _ = self.commit("SC_V1 回测记录")
        replacement = self.svc.commit_belief("SC_V1 收益记录", supersedes_id=retired)
        self.assertEqual([], replacement["similar_active_beliefs"])
        first = replacement["projection"]["object_ids"]["belief"]
        second, _ = self.commit("SC_V1 收益")
        self.commit("SC_V1 刚刚开始模拟交易")
        hits = self.svc.commit_belief("SC_V1 收益记录归档")["similar_active_beliefs"]
        self.assertEqual([first, second], [h["id"] for h in hits])
        self.assertGreater(hits[0]["score"], hits[1]["score"])

    def test_explicit_and_auto_replacements_skip_other_similar_matches(self):
        self.commit("Atlas VPS 在洛杉矶")
        old, _ = self.commit("Atlas VPS IP: 192.0.2.1")
        auto = self.svc.commit_belief("Atlas VPS IP: 192.0.2.2")
        self.assertEqual([old], auto["superseded_ids"])
        self.assertEqual([], auto["similar_active_beliefs"])
        current = auto["projection"]["object_ids"]["belief"]
        explicit = self.svc.commit_belief("Atlas VPS 已经停机", supersedes_id=current)
        self.assertEqual([current], explicit["superseded_ids"])
        self.assertEqual([], explicit["similar_active_beliefs"])

    def test_tools_distinguish_notes_and_forward_real_event_ids(self):
        output = self.run_tools("""
          for (const tool of [tools.mind_remember, tools.mind_revise]) {
            assert.equal(tool.parameters.properties.source_event_id.type, 'string')
            assert.ok(!tool.parameters.required.includes('source_event_id'))
          }
          const call = worker.call.bind(worker)
          worker.call = (op, args, timeout) => {
            if (op === 'commit_belief' && args.proposition === 'Orion is green') {
              assert.ok(!args.source_text && !args.quote && !args.source_event_id)
            }
            return call(op, args, timeout)
          }
          const note = await remember({text: 'Orion is green'})
          assert.ok(note.ok, note.text)
          assert.match(note.text, /未核实/)
          const explain = await tools.mind_explain.execute({query: note.belief_id})
          assert.match(explain.text, /未核实/)
          for (const kind of ['commitment', 'goal']) {
            const result = await remember({kind, text: 'Review Orion ' + kind})
            assert.ok(result.ok, result.text)
          }
          const turn = user_text => worker.call('record_turn', {user_text})
          const a = await turn('Atlas is blue')
          const b = await turn('Atlas is green')
          const first = await remember({text: 'Atlas is blue', source_event_id: a.user_event_id})
          assert.ok(first.ok, first.text)
          const revision = await tools.mind_revise.execute({
            belief_id: first.belief_id, new_text: 'Atlas is green', reason: 'correction',
            source_event_id: b.user_event_id,
          })
          assert.ok(revision.ok, revision.text)
          console.log(JSON.stringify([note.belief_id, first.belief_id, a.user_event_id, b.user_event_id]))
        """)
        note, bid, first, second = json.loads(output)
        chain = self.chain(bid)
        self.assertEqual("user_quote", chain["source"])
        self.assertEqual({first, second}, {s["event_id"] for s in chain["spans"]})
        self.assertEqual([second], json.loads(chain["revisions"][0]["event_ids"]))
        self.assertEqual("assistant_inference", self.chain(note)["source"])
        self.assertEqual(self.svc.self_id, self.chain(note)["events"][0]["speaker"])
        self.assertEqual("assistant_note", self.chain(note)["spans"][0]["match_kind"])

    def test_unmatched_revision_stays_an_assistant_note_in_storage_and_recall(self):
        bid, _ = self.commit("Orion is red")
        result = self.svc.revise_belief(bid, "Orion is green", "guess",
                                        source_text="Possibly green", quote="green")
        self.assertTrue(result["ok"], result)
        event = sm.get_event(result["event_id"])
        self.assertEqual("assistant_note", event["kind"])
        payload = json.loads(event["payload"])
        self.assertEqual(self.svc.self_id, payload["speaker"])
        self.assertTrue(payload["unverified"])
        found = self.svc.search_memory("Orion")
        self.assertEqual(["inferred"], [item["kind"] for item in found["selected"]])
        self.assertNotIn("对方说过", found["text"])
        hits = vector_index.get_index(self.db)._hydrate_hits(
            [dict(item_type="belief", ref_ids=[bid], score=0.98)],
            allowed_scopes=[self.svc.session_scope], as_of_time=2e9, exclude_session_id="", top_k=1)
        self.assertEqual("inferred", hits[0]["epistemic_kind"])

    def test_quote_only_binds_existing_user_turn_for_commit_and_revision(self):
        a = self.svc.record_turn("I chose indigo for Atlas", "indigo")
        b = self.svc.record_turn("Use purple for Atlas", "purple")
        self.svc.record_turn("I chose indigo", session_scope="private:other")
        bid, _ = self.commit("Atlas is indigo", quote="indigo", source_text="invented context")
        self.assertEqual(a["user_event_id"], self.chain(bid)["events"][0]["event_id"])
        revised = self.svc.revise_belief(bid, "Atlas is purple", "change", quote="purple")
        self.assertTrue(revised["ok"], revised)
        self.assertEqual(b["user_event_id"], revised["event_id"])
        self.assertEqual("user_quote", revised["provenance_kind"])

    def test_unverified_writes_cannot_retire_or_revise_user_or_tool_beliefs(self):
        for host in ("Atlas", "Orion"):
            old = f"{host} VPS IP: 192.0.2.1"
            guess = f"{host} VPS IP: 192.0.2.2"
            if host == "Atlas":
                eid = self.svc.record_turn(old)["user_event_id"]
            else:
                eid = sm.record_tool_result("lookup", old, True, session=self.svc.session_scope)
            bid, _ = self.commit(old, source_event_id=eid)
            for kwargs in ({}, {"source_text": guess, "quote": guess, "source": "tool_verified"},
                           {"supersedes_id": bid}, {"source_event_id": eid, "quote": host}):
                result = self.svc.commit_belief(guess, **kwargs)
                self.assertFalse(result["ok"], result)
                self.assertEqual([], result["superseded_ids"])
            self.assertFalse(self.svc.revise_belief(bid, guess, "guess", quote=guess)["ok"])
            self.assertFalse(self.svc.commit_belief(old)["ok"])
            chain = self.chain(bid)
            self.assertEqual("active", chain["status"])
            self.assertEqual(old, chain["proposition"])
            self.assertEqual([], chain["revisions"])
            self.assertEqual([eid], [s["event_id"] for s in chain["spans"]])

    def test_invalid_ids_never_fall_back_to_a_matching_quote(self):
        text = "Atlas is blue"
        turn = self.svc.record_turn(text, text)
        sc = self.svc.session_scope
        other = self.svc.record_turn(text, session_scope="private:other")
        retired = self.svc.record_turn(text, turn_id="retracted")
        self.assertTrue(sm.retract_evidence(retired["user_event_id"], "withdrawn"))
        legacy = sm.record_event("private_message", session=sc, source="belief_revision",
                                 payload={"speaker": self.svc.owner_id, "text": text})
        for eid in ("evt_missing", turn["assistant_event_id"], other["user_event_id"],
                    retired["user_event_id"], legacy,
                    sm.record_tool_result("test", text, False, session=sc),
                    sm.record_tool_result("test", text, True, session=sc, evidence_origin="verification")):
            result = self.svc.commit_belief(text, quote=text, source_event_id=eid)
            self.assertFalse(result["ok"], result)

    def test_real_confirmation_protects_a_previously_unverified_note(self):
        text = "Atlas VPS IP: 192.0.2.1"
        bid, _ = self.commit(text)
        note_id = self.chain(bid)["events"][0]["event_id"]
        turn = self.svc.record_turn(text)
        self.assertEqual((bid, []), self.commit(text, source_event_id=turn["user_event_id"]))
        self.assertEqual("user_quote", self.chain(bid)["source"])
        self.assertFalse(self.svc.commit_belief("Atlas VPS IP: 192.0.2.2", source_event_id=note_id,
                                                supersedes_id=bid)["ok"])
        self.assertFalse(self.svc.revise_belief(bid, "unverified", "guess")["ok"])

    def test_revision_preserves_text_reason_and_verbatim_spans(self):
        bid, _ = self.commit("Atlas VPS IP: 192.0.2.1")
        for i in (2, 3):
            result = _dispatch(self.svc, "revise_belief", {
                "belief_id": bid, "new_text": f"Atlas VPS IP: 192.0.2.{i}",
                "reason": f"migration {i}", "source_text": f"Assigned 192.0.2.{i} today",
                "quote": f"192.0.2.{i}",
            })
            self.assertTrue(result["ok"], result)
        chain = self.chain(bid)
        self.assertEqual("active", chain["status"])
        self.assertEqual(2, len(chain["revisions"]))
        last = chain["revisions"][-1]
        self.assertEqual(result["revision_id"], last["id"])
        self.assertEqual("Atlas VPS IP: 192.0.2.2", last["old_text"])
        self.assertEqual(chain["proposition"], last["new_text"])
        self.assertEqual("migration 3", last["reason"])
        self.assertEqual([result["event_id"]], json.loads(last["event_ids"]))
        self.assertEqual(3, len(chain["events"]))
        self.assertEqual(3, len(chain["spans"]))
        span = next(s for s in chain["spans"] if s["event_id"] == result["event_id"])
        self.assertEqual([9, 18], span["span"])
        self.assertEqual("192.0.2.3", span["quote"])
        found = self.svc.search_memory("Atlas VPS IP")
        self.assertIn("192.0.2.3", found["text"])
        for old in ("192.0.2.1", "192.0.2.2"):
            self.assertNotIn(old, json.dumps(found))
        original = next(e for e in chain["events"] if "192.0.2.1" in e["text"])
        self.assertTrue(sm.retract_evidence(original["event_id"], "historical correction"))
        self.assertTrue(sm.evidence_valid("belief", bid))

    def test_invalid_quote_target_and_scope_never_retire_active_fact(self):
        bid, _ = self.commit("VPS IP: 192.0.2.1")
        for kwargs in (dict(quote="absent", source_text="actual"),
                       dict(session_scope="private:other"), dict(reason=" ")):
            args = dict(belief_id=bid, new_text="wrong", reason="fix")
            self.assertFalse(self.svc.revise_belief(**(args | kwargs))["ok"])
        for kwargs in (dict(supersedes_id=bid, quote="absent", source_text="actual"),
                       dict(supersedes_id=bid, session_scope="private:other"),
                       dict(supersedes_id="bel_missing")):
            result = self.svc.commit_belief("VPS IP: 192.0.2.2", **kwargs)
            self.assertFalse(result["ok"])
            self.assertEqual([], result["superseded_ids"])
        self.assertEqual("active", self.chain(bid)["status"])
        self.assertEqual([], self.chain(bid)["revisions"])
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(1, conn.execute("SELECT count(*) FROM belief").fetchone()[0])

    def test_explicit_replacement_keeps_history_and_blocks_stale_targets(self):
        old, _ = self.commit("Project Atlas uses blue")
        new, retired = self.commit("Project Atlas uses green", supersedes_id=old)
        self.assertEqual([old], retired)
        chain = self.chain(old)
        self.assertEqual("superseded", chain["status"])
        self.assertEqual("Project Atlas uses blue", chain["proposition"])
        self.assertEqual("Project Atlas uses green", chain["revisions"][0]["new_text"])
        self.assertIn(new, chain["revisions"][0]["reason"])
        self.assertFalse(self.svc.revise_belief(old, "red", "wrong target")["ok"])
        self.assertFalse(self.svc.commit_belief("red", supersedes_id=old)["ok"])
        self.assertEqual((new, []), self.commit("Project Atlas uses green"))
        found = self.svc.search_memory("Project Atlas")
        self.assertEqual(new, found["selected"][0]["id"])
        self.assertNotIn("blue", json.dumps(found))
        self.assertNotIn(old, json.dumps(found))

    def test_replayed_source_cannot_revive_a_retired_or_revised_fact(self):
        text = "VPS IP: 192.0.2.1"
        old, _ = self.commit(text)
        new, retired = self.commit("VPS IP: 192.0.2.2")
        self.assertEqual([old], retired)
        retry = self.svc.commit_belief(text)
        self.assertFalse(retry["ok"])
        self.assertEqual("retired_belief_replay", retry["error"])
        self.assertTrue(self.svc.revise_belief(new, "VPS IP: 192.0.2.3", "moved")["ok"])
        self.assertFalse(self.svc.commit_belief("VPS IP: 192.0.2.2")["ok"])
        found = self.svc.search_memory("VPS IP")
        self.assertEqual([new], [item["id"] for item in found["selected"]])
        self.assertIn("192.0.2.3", found["text"])
        restored, retired = self.commit(text, supersedes_id=new)
        self.assertEqual([new], retired)
        self.assertEqual((restored, []), self.commit(text))

    def test_state_updates_and_reuse_of_retired_text(self):
        for before, after in (
            ("VPS IP: 192.0.2.1", "VPS 的 IP 已更新为 192.0.2.2"),
            ("SC_V1 策略当前版本为 v1.9", "SC_V1 策略最新版本为 v1.10"),
            ("当前策略是 SC_V1", "当前策略已升级到 SC_V2"),
            ("Atlas VPS SSH port: 2222", "Atlas VPS SSH port changed to 22"),
            ("数据库服务器 IP 是 192.0.2.8", "数据库服务器 IP 从 192.0.2.8 改为 192.0.2.9"),
            ("Atlas VPS IP is 192.0.2.3", "Atlas VPS IP changed from 192.0.2.3 to 192.0.2.4"),
        ):
            with self.subTest(after=after):
                old, _ = self.commit(before)
                new, retired = self.commit(after)
                self.assertEqual([old], retired)
                self.assertEqual("superseded", self.chain(old)["status"])
                self.assertEqual("active", self.chain(new)["status"])
                restored, retired = self.commit(before, supersedes_id=new)
                self.assertEqual([new], retired)
                self.assertNotEqual(old, restored)
                self.assertEqual("superseded", self.chain(old)["status"])
                self.assertEqual("active", self.chain(restored)["status"])

    def test_separate_preferences_hosts_fields_people_scopes_and_backfills(self):
        ids = []
        for fact in (
            "Alice likes coffee", "Alice likes tea", "他喜欢咖啡", "他喜欢茶",
            "VPS IP: 192.0.2.1", "Backup VPS IP: 192.0.2.2",
            "VPS SSH port: 2222", "VPS IP 可能改为 192.0.2.3",
            "VPS IP changed from 192.0.2.99 to 192.0.2.4",
            "SC_V1 策略版本 v2.0", "SC_V1 插件版本 v2.1",
            "SC_V1 策略版本 v1.0", "SC_V1 策略收益率为 20%",
        ):
            bid, retired = self.commit(fact)
            ids.append(bid)
            self.assertEqual([], retired, fact)
        for i, kwargs in enumerate((dict(session_scope="private:other"),
                                    dict(subject_ref="12345"), dict(subject_ref="67890"),
                                    dict(occurred_at=1700000000)), 5):
            _, retired = self.commit(f"VPS IP: 192.0.2.{i}", **kwargs)
            self.assertEqual([], retired)
        self.assertTrue(all(self.chain(bid)["status"] == "active" for bid in ids))

    def test_replacement_failure_rolls_back_both_beliefs_and_revision(self):
        old, _ = self.commit("Atlas is blue")
        with closing(sqlite3.connect(self.db)) as conn:
            conn.execute("""CREATE TRIGGER fail_update BEFORE UPDATE OF status ON belief
                            BEGIN SELECT RAISE(ABORT, 'simulated failure'); END""")
            with self.assertRaisesRegex(sqlite3.IntegrityError, "simulated failure"):
                self.svc.commit_belief("Atlas is green", supersedes_id=old)
            self.assertEqual([(old, "active")], conn.execute("SELECT id, status FROM belief").fetchall())
            self.assertEqual([], conn.execute("SELECT * FROM belief_revision").fetchall())

    def test_rrf_reserves_direct_match_after_cooldown_filtering(self):
        now = 1796000000
        query = "SC_V1 策略 最新版本 部署 运行 参数 设置"
        turn = self.svc.record_turn(query + " 旧聊天记录" * 15, "", session_id="old", now=now - 500)
        bid, _ = self.commit("SC_V1 策略版本 v1.4", now=now - 10)
        idx = vector_index.get_index(self.db)
        hit = {
            "object_id": "vwin:old", "object_kind": "chat_window", "store": "event",
            "restatement": query + " 旧聊天记录" * 15, "source_session": self.svc.session_scope,
            "source_sessions": [self.svc.session_scope], "visibility": "private",
            "scope_basis": "source_event", "epistemic_kind": "reported",
            "occurred_at": now - 500, "recorded_at": now - 500,
            "root_source_ids": [turn["user_event_id"]], "validity": "valid",
            "match": {"vector_score": 0.99, "raw_cosine": 0.99},
        }
        with (patch.object(vector_index, "is_enabled", return_value=True),
              patch.object(idx, "search_items", return_value=[hit])):
            result = self.svc.search_memory(query, now=now, budget=1)
            self.assertEqual(1, result["provenance"]["vector"]["hits"])
            self.assertEqual(bid, result["selected"][0]["id"])
            skipped = self.svc.search_memory(query, now=now, budget=1,
                                             skip_predicate=lambda it: it["object_id"] == bid)
            self.assertEqual("vwin:old", skipped["selected"][0]["id"])

    def test_invalidations_and_stale_vector_hits_are_excluded(self):
        old, _ = self.commit("Atlas VPS IP: 192.0.2.1")
        invalid, _ = self.commit("Atlas VPS IP: 192.0.2.2")
        dag, _ = self.commit("Atlas setup details")
        with closing(sqlite3.connect(self.db)) as conn:
            conn.execute("INSERT INTO cognition_invalidation VALUES('belief', ?, 'evt_invalid')", (invalid,))
            conn.execute("INSERT INTO object_validity_state(object_id,status,epoch,updated) "
                         "VALUES(?, 'superseded', 1, 1)", (dag,))
            conn.commit()
        hits = []
        for bid in (old, invalid, dag):
            eid = self.chain(bid)["events"][0]["event_id"]
            hits.append(dict(item_type="belief", ref_ids=[bid], score=0.98))
            hits.append(dict(item_type="chat_window", ref_ids=[eid], score=0.98))
            self.assertFalse(sm.evidence_valid("belief", bid))
        self.assertEqual([], vector_index.get_index(self.db)._hydrate_hits(
            hits, allowed_scopes=[self.svc.session_scope], as_of_time=2e9,
            exclude_session_id="", top_k=8))
        self.assertEqual([], self.svc.search_memory("Atlas VPS")["selected"])
        self.assertEqual([], self.svc.prepare_context("Atlas VPS")["recall_ids"])

    def test_protected_slot_survives_candidate_limit_and_prompt_budget(self):
        now = 1796000000
        query = "Atlas VPS IP deployment configuration migration notes"
        for i in range(85):
            self.svc.record_turn(query + f" #{i} " + "previous server details " * 8, "",
                                 session_id=f"old-{i}", now=now - 1000 + i)
        old, _ = self.commit("Atlas VPS IP: 192.0.2.1", now=now - 100)
        new, _ = self.commit("Atlas VPS IP: 192.0.2.2", now=now - 50)
        res = self.svc.search_memory(query, now=now, budget=1)
        self.assertTrue(res["provenance"]["candidate_truncated"])
        self.assertEqual([new], [x["id"] for x in res["selected"]])
        self.assertNotIn(old, json.dumps(res))
        ctx = self.svc.prepare_context(query, session_id="current", now=now, recall_budget=1)
        self.assertEqual([new], ctx["recall_ids"])
        self.assertIn("192.0.2.2", ctx["context_text"])
        again = self.svc.prepare_context(query, session_id="current", now=now + 1, recall_budget=1)
        self.assertNotIn(new, again["recall_ids"])
        self.assertTrue(self.svc.prepare_context("晚安", session_id="current")["abstained"])

    def test_registered_tools_call_real_worker(self):
        bid = self.run_tools("""
          for (const tool of Object.values(tools)) {
            for (const p of Object.values(tool.parameters.properties)) {
              if (p.type === 'integer') assert.equal(p.enum, undefined)
            }
          }
          const first = await remember({text: 'Atlas is blue'})
          assert.ok(first.ok, first.text)
          const revision = await tools.mind_revise.execute({
            belief_id: first.belief_id, new_text: 'Atlas is green', reason: 'correction',
            quote: 'green', source_text: 'the color is green',
          })
          assert.ok(revision.ok && revision.revision_id, revision.text)
          const last = await remember({text: 'Atlas is purple', supersedes_id: first.belief_id})
          assert.deepEqual(last.superseded_ids, [first.belief_id])
          const recall = await tools.mind_recall.execute({query: 'Atlas'})
          assert.match(recall.text, /purple/)
          assert.doesNotMatch(recall.text, /blue|green/)
          console.log(first.belief_id)
        """)
        chain = self.chain(bid)
        self.assertEqual(2, len(chain["revisions"]))
        self.assertEqual("correction", chain["revisions"][0]["reason"])
        self.assertTrue(chain["revisions"][1]["reason"].startswith("superseded_by:"))
        self.assertIn("green", [s["quote"] for s in chain["spans"]])
