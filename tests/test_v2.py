"""V2 regression tests. Each service, worker and HTTP server uses a temporary store."""
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import closing
from unittest.mock import patch
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "viewer"))
from mind_service import MindService
import readonly_viewer as viewer
import self_model as sm
import vector_index as vi


class V2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT)))
        self.db = self.tmp / "测试 #1%.sqlite"
        self.enterContext(patch.dict(os.environ, MIND_DB_PATH=str(self.db),
                                     QINGYI_VECTOR_DB_PATH="", QINGYI_VECTOR_ENABLED="0",
                                     QINGYI_ENABLE_DAILY_STATUS="1", QINGYI_ENABLE_SLEEP_STATUS="1",
                                     QINGYI_PRIVATE_CHAT_DIR=str(self.tmp)))
        os.environ.pop("QINGYI_SAME_SESSION_EXCLUDE_RECENT_TURNS", None)
        os.environ.pop("SAME_SESSION_EXCLUDE_RECENT_TURNS", None)
        self.svc = MindService(self.db, enable_daily_status=True, enable_sleep_status=True)
        self.addCleanup(vi._INDICES.pop, str(self.db.resolve()), None)

    def belief(self, text, **kw):
        eid = self.svc.record_turn(text, turn_id=os.urandom(8).hex())["user_event_id"]
        result = self.svc.commit_belief(text, source_event_id=eid, **kw)
        self.assertTrue(result["ok"], result)
        return result["projection"]["object_ids"]["belief"]

    def test_same_session_recent_30_boundary_and_cooldown(self):
        now = 1796000000
        topic = "青瓷花瓶釉色"
        first = self.svc.record_turn("青瓷花瓶釉色选了梅子青", session_id="cur", turn_id="cur:1", now=now)
        for i in range(2, 31):
            self.svc.record_turn(f"散步路线第{i}段", "途经河边公园", session_id="cur",
                                 turn_id=f"cur:{i}", now=now+i)
        self.svc.record_turn("隔壁窗口刚买了咖啡豆", session_id="other", now=now+31)

        def clues(at):
            return self.svc.prepare_context(topic, session_id="cur", now=at,
                                            include_emotion=False)["recall_ids"]

        self.assertEqual([], clues(now+32))
        self.svc.record_turn("明天去图书馆", session_id="cur", turn_id="cur:31",
                             prewrite_only=True, now=now+33)
        old = "event:" + first["user_event_id"]
        self.assertEqual([[old], [], [], [old], [], [], []], [clues(now+i) for i in range(34, 41)])
        # 回看第 30 轮时，后来才预落账的第 31 轮不能提前解禁第 1 轮。
        self.assertEqual([], self.svc.search_memory(topic, exclude_session_id="cur", now=now+32)["selected"])

    def test_same_session_override_counts_whole_turns(self):
        now = 1796000000
        topic = "海岛露营"
        first = self.svc.record_turn("海岛露营带帐篷", "海岛露营也带睡袋",
                                     turn_id="cur:1", now=now)
        # 模拟旧账本里仅 dedupe 留有窗口和轮次的记录。
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("UPDATE event SET payload=json_remove(payload, '$.turn_id') WHERE dedupe LIKE 'turn:cur:1:%'")
        second = self.svc.record_turn("海岛露营带相机", "海岛露营别忘镜头",
                                      session_id="cur", turn_id="two", now=now+1)
        params = dict(session_id="cur", turn_id="three", now=now+2)
        pending = self.svc.record_turn("海岛露营带水壶", prewrite_only=True, **params)
        other = self.svc.record_turn("海岛露营带吊床", session_id="cur:other",
                                     turn_id="cur:other:1", now=now+3)

        def hits(sid="cur", **kw):
            rows = sm.retrieval_events(topic, [self.svc.session_scope], exclude_session_id=sid,
                                       as_of_time=now+5, **kw)
            return {r["id"] for r in rows}

        expected = {first["user_event_id"], first["assistant_event_id"], other["user_event_id"]}
        self.assertEqual({other["user_event_id"]}, hits())
        self.assertEqual(expected, hits(same_session_exclude_recent_turns=2))
        self.assertEqual({other["user_event_id"]}, hits(same_session_exclude_recent_turns=3))
        complete = self.svc.record_turn("海岛露营带水壶", "海岛露营加件风衣", **params)
        self.assertEqual(pending["user_event_id"], complete["user_event_id"])
        with patch.dict(os.environ, QINGYI_SAME_SESSION_EXCLUDE_RECENT_TURNS="2"):
            self.assertEqual(expected, hits())
            self.assertEqual(hits(None), hits(same_session_exclude_recent_turns=0))
        self.assertEqual(expected | {second["user_event_id"], second["assistant_event_id"],
                                     pending["user_event_id"], complete["assistant_event_id"]}, hits(None))

    def test_same_session_worker_override_and_tied_timestamps(self):
        import worker
        for i in range(3):
            self.svc.record_turn(f"望远镜焦距记录第{i}次", turn_id=f"cur:{i}",
                                 session_id="cur", now=1796000000)
        params = dict(session_id="cur", same_session_exclude_recent_turns=2, now=1796000010)
        q = "望远镜焦距"
        result = worker._dispatch(self.svc, "search_memory", dict(params, query=q))
        self.assertEqual(["望远镜焦距记录第0次"], [item["text"] for item in result["selected"]])
        context = worker._dispatch(self.svc, "prepare_context", dict(params, user_text=q))
        self.assertIn("望远镜焦距记录第0次", context["context_text"])
        self.assertEqual(1, context["recall_count"])

    def test_same_session_vector_window_preserves_only_eligible_events(self):
        now = 1796000000
        old = self.svc.record_turn("海边拍星轨用三脚架", session_id="cur", turn_id="cur:1", now=now)
        recent = self.svc.record_turn("海边拍星轨带快门线", "记得带星轨滤镜",
                                      session_id="cur", turn_id="cur:2", now=now+1)
        self.svc.record_turn("晚上回家吃饭", session_id="cur", turn_id="cur:3", now=now+2)
        other = self.svc.record_turn("海边拍星轨用广角镜头", session_id="other", now=now+3)
        refs = [old["user_event_id"], recent["user_event_id"], recent["assistant_event_id"],
                other["user_event_id"]]
        raw = [dict(doc_key="mixed", item_type="chat_window", ref_ids=refs, score=0.92, ts=now+3)]
        items = vi.get_index(self.db)._hydrate_hits(
            raw, query="海边拍星轨", allowed_scopes=[self.svc.session_scope], as_of_time=now+4,
            exclude_session_id="cur", same_session_exclude_recent_turns=2, top_k=4)
        self.assertEqual([], items, "legacy cross-session vectors must not be hydrated")
        raw[0]["ref_ids"] = refs[:3]
        items = vi.get_index(self.db)._hydrate_hits(
            raw, query="海边拍星轨", allowed_scopes=[self.svc.session_scope], as_of_time=now+4,
            exclude_session_id="cur", same_session_exclude_recent_turns=2, top_k=4)
        self.assertEqual([[refs[0]]], [item["root_source_ids"] for item in items])
        self.assertNotIn("快门线", items[0]["restatement"])
        self.assertNotIn("滤镜", items[0]["restatement"])

    def test_real_plugin_prewrite_and_cache_invalidation(self):
        script = r"""
        import assert from 'node:assert/strict'
        import { apply } from './index.js'
        const [dbPath, pythonPath] = process.argv.slice(1)
        assert.ok(dbPath && pythonPath)
        const cwd = (await import('node:path')).dirname(dbPath)
        const hooks = {}, local = {}, tools = {}
        let mounted = ''
        const agent = {session:{id:'live',header:{cwd}}, ctx:{
          on(k,fn){local[k]=fn},
          systemPrompt:{context({text}) {mounted=text; return ()=>{mounted=''}}},
        }}
        const ctx = {
          agents:{list:()=>[agent]}, on(k,fn){hooks[k]=fn},
          inject(deps,fn){if(deps.includes('tools')) fn({tools:{register(t){tools[t.name]=t}}})},
        }
        const {worker, refreshContextFor, flushWrites} = apply(ctx, {
          pythonPath, dbPath, logFile:'', scopeCwd:cwd, recallBudget:0, includeEmotion:false,
        })
        function tail(content){
          return hooks['llm/stream'].call({stream:o=>o.messages[0].content},
            {sessionId:'live',messages:[{role:'user',content}]},()=>content)
        }
        const call = worker.call.bind(worker), events = [], prepares = []
        worker.call = async (op,p,timeout) => {
          if(op==='prepare_context') prepares.push(p)
          const r = await call(op,p,timeout)
          if(op==='record_turn') events.push([p,r])
          return r
        }
        function inbox(content) {
          const message = {content,source:{kind:'user'}}
          hooks['agent/inbox/inserted']({agent,message})
          local['agent/inbox/inserted']({message})
          hooks['session/event'](agent.session,{type:'user/message',data:message})
        }
        const ok = r => {assert.equal(r.ok,true,r.text); return r}
        try {
          const first='Atlas is blue', next='Atlas is green'
          inbox(first)
          const b=ok(await tools.mind_remember.execute({kind:'belief',text:first,quote:first},{agent}))
          assert.match(b.text,/已落账信念/)
          assert.equal(events.length,1)
          assert.equal(events[0][0].prewrite_only,true)
          assert.equal(events[0][1].emotion,undefined)
          local['agent/turn-stopping']()
          await flushWrites()
          inbox(next)
          ok(await tools.mind_revise.execute({belief_id:b.belief_id,new_text:next,quote:next,reason:'correct'},{agent}))
          for(const kind of ['commitment','goal']){
            await refreshContextFor(agent,next)
            assert.equal(mounted,'')
            assert.match(tail(next),/今日实况/)
            const text='check '+kind
            const result=ok(await tools.mind_remember.execute({kind,text},{agent}))
            assert.equal(mounted,'')
            await refreshContextFor(agent,next)
            assert.ok(tail(next).includes(text))
            const id=result.text.match(/\[([^\]]+)\]/)[1]
            ok(await tools.mind_complete.execute({id},{agent}))
            assert.equal(mounted,'')
            await refreshContextFor(agent,next)
            assert.ok(!tail(next).includes(text))
          }
          hooks['session/event'](agent.session,{type:'assistant/message',data:{content:'done'}})
          local['agent/turn-stopping']()
          await flushWrites()
          assert.equal(events.length,4)
          for(const i of [0,2]){
            assert.equal(events[i][0].turn_id,events[i+1][0].turn_id)
            assert.equal(events[i][1].user_event_id,events[i+1][1].user_event_id)
          }
          assert.notEqual(events[0][0].turn_id,events[2][0].turn_id)
          assert.equal(prepares[0].handoff_turns,10)
          assert.equal(prepares[0].handoff_chars,1400)
          assert.equal(prepares.at(-1).handoff_turns,0)
        } finally { await worker.stop() }
        """
        self.run_node(script)
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(3, conn.execute("SELECT count(*) FROM event WHERE source='dsh_chat'").fetchone()[0])
            self.assertEqual([("user_quote", "Atlas is green")],
                             conn.execute("SELECT source,proposition FROM belief").fetchall())
            self.assertEqual(2, conn.execute("SELECT count(*) FROM claim_span").fetchone()[0])

    def run_node(self, script):
        r = subprocess.run(["node", "--input-type=module", "-e", script, str(self.db), sys.executable],
                           cwd=ROOT, capture_output=True, encoding="utf-8", timeout=40)
        self.assertEqual(0, r.returncode, r.stderr)

    def test_session_cap_and_handoff_config(self):
        self.run_node(r"""
        import assert from 'node:assert/strict'
        import {apply} from './index.js'
        const [dbPath,pythonPath]=process.argv.slice(1)
        assert.ok(dbPath && pythonPath)
        const cwd = (await import('node:path')).dirname(dbPath)
        const hooks={}
        const {worker,refreshContextFor}=apply({on(k,f){hooks[k]=f},sessions:{get:id=>({id,header:{cwd}})}},{
          dbPath,pythonPath,logFile:'',scopeCwd:cwd,handoffTurns:15,handoffChars:2400,
          sameSessionExcludeRecentTurns:2})
        let params
        worker.call=async(op,p)=>{params=p;return {context_text:'sample'}}
        try {
          for(let i=0;i<=500;i++){
            const sessionId='s'+i
            const agent={session:{id:sessionId,header:{cwd}}}
            hooks['agent/created']({agent})
            await refreshContextFor(agent,'test')
            const res=hooks['llm/stream'].call({stream:()=>true},
              {sessionId,messages:[{role:'user',content:'test'}]},()=>false)
            assert.ok(res)
          }
          await refreshContextFor({session:{id:'s0',header:{cwd}}},'again')
          assert.equal(params.handoff_turns,15)
          assert.equal(params.handoff_chars,2400)
          assert.equal(params.same_session_exclude_recent_turns,2)
          await refreshContextFor({session:{id:'s1',header:{cwd}}},'again')
          assert.equal(params.handoff_turns,0)
        } finally {await worker.stop()}
        """)
        for i in range(16):
            self.svc.record_turn("旧话" * 150, session_id="old", turn_id=str(i))
        block = self.svc.prepare_context("接续", session_id="other", handoff_turns=15, handoff_chars=2400)
        self.assertEqual(15, block["session_handoff"].count("后文未载"))
        self.assertLessEqual(len(block["session_handoff"]), 2400)

    def _require_vector_runtime(self):
        model_dir = vi.resolve_model_dir()
        has_onnx = (model_dir / "onnx" / "model_quantized.onnx").is_file() or (model_dir / "model_quantized.onnx").is_file()
        if not (has_onnx and (model_dir / "vocab.txt").is_file()):
            self.skipTest(f"optional local ONNX model not found in {model_dir}")
        try:
            vi._ensure_runtime_deps()
        except Exception as exc:
            self.skipTest(f"optional onnxruntime/numpy not installed: {exc}")

    def test_dead_vector_evicted_from_disk_and_warm_matrix(self):
        self._require_vector_runtime()
        os.environ["QINGYI_VECTOR_ENABLED"] = "1"
        old = self.belief("Atlas is blue")
        idx = vi.get_index(str(self.db))
        self.assertTrue(idx._ensure_matrix_loaded())
        self.assertIn("belief:"+old, idx._key_to_idx)
        new = self.belief("Atlas is green", supersedes_id=old)
        self.assertNotIn("belief:"+old, idx._key_to_idx)
        self.assertTrue(idx._ensure_matrix_loaded())
        self.assertNotIn("belief:"+old, idx._doc_keys)
        self.assertIn("belief:"+new, idx._doc_keys)
        with closing(sqlite3.connect(idx.vec_db_path)) as conn:
            self.assertEqual([("belief:"+new,)], conn.execute(
                "SELECT doc_key FROM vec_items WHERE item_type='belief'").fetchall())

    def test_automatic_retirement_when_encoder_disabled(self):
        self._require_vector_runtime()
        os.environ["QINGYI_VECTOR_ENABLED"] = "1"
        old = self.belief("Atlas VPS IP: 192.0.2.1")
        idx = vi.get_index(str(self.db))
        self.assertTrue(idx._ensure_matrix_loaded())
        self.assertIn("belief:"+old, idx._key_to_idx)
        os.environ["QINGYI_VECTOR_ENABLED"] = "0"
        self.belief("Atlas VPS IP: 192.0.2.2")
        with closing(sqlite3.connect(idx.vec_db_path)) as conn:
            self.assertIsNone(conn.execute("SELECT 1 FROM vec_items WHERE doc_key=?", ("belief:"+old,)).fetchone())

    def test_first_technical_source_and_partial_history(self):
        bid = self.belief("Atlas VPS 采用方案甲")
        hit = {"id": bid, "text": "Atlas VPS 采用方案甲", "kind": "reported", "root_source_ids": ["e"]}
        def clue():
            with patch.object(self.svc, "search_memory", return_value={"selected": [hit]}):
                return self.svc.prepare_context("Atlas", include_emotion=False)["context_text"]
        self.assertNotIn("前因未载", clue())
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("DELETE FROM claim_span WHERE belief_id=?", (bid,))
        self.assertIn("仅记结论，前因未载", clue())

    def test_question_cannot_supply_belief_or_revision(self):
        bid = self.belief("我喜欢喝茶")
        for text, quote in [("你喜欢吃辣吗？", "喜欢吃辣"), ("是不是应该用 XX？", "应该用 XX"),
                            ("你喜不喜欢咖啡", "喜欢咖啡"), ("我喜欢喝茶。你喜欢吃辣吗？", "喜欢吃辣")]:
            eid = self.svc.record_turn(text)["user_event_id"]
            result = self.svc.commit_belief("用户喜欢吃辣", quote=quote, source_event_id=eid)
            self.assertFalse(result["ok"], result)
            self.assertIn("question_not_statement", result["projection"]["reasons"])
            self.assertFalse(self.svc.revise_belief(bid, "用户喜欢吃辣", "改口", quote=quote)["ok"])
        self.assertTrue(self.svc.commit_belief("我喜欢喝茶", quote="我喜欢喝茶", source_event_id=eid)["ok"])
        self.assertFalse(self.svc.commit_belief("喜欢咖啡", quote="你喜欢咖啡吗？")["ok"])
        self.svc.record_turn("我喜欢苹果，你呢？")
        self.assertTrue(self.svc.commit_belief("我喜欢苹果", quote="我喜欢苹果")["ok"])
        self.belief("接口地址 https://example.test/api?lang=zh")

    def today(self, now, **kw):
        return self.svc.prepare_context("继续", session_id="one", recall_budget=0, handoff_turns=0,
                                        attention_budget=0, include_emotion=False, now=now, **kw)["context_text"]

    def test_today_scoped_readonly_independent_and_midnight(self):
        at = 1735689600
        self.svc.record_turn("天气 18℃", "今天还没报天气，最低 18℃", now=at, session_id="one")
        self.svc.record_turn("你好", "今天天气多云，18℃", session_scope="private:other", now=at+60)
        self.assertIn("天气：未检出｜今日首聊：08:00", self.today(at+65))
        event = self.svc.record_turn("早", "南京天气多云，18℃", now=at+120, session_id="one")
        for i in range(5):
            line = self.today(at+130+i)
            self.assertIn("【今日实况 01-01】天气：08:02已报（勿重报）｜今日首聊：08:00", line)
            self.assertNotRegex(line, "睡|小时")
        self.assertTrue(sm.retract_evidence(event["assistant_event_id"], "撤回"))
        self.assertNotIn("已报", self.today(at+140))
        self.assertEqual("", self.today(at+16*3600))
        self.assertEqual("", self.today(at+140, session_scope="group:test"))

    def test_recent_sleep_across_midnight_and_windows(self):
        midnight = 1735689600 - 8 * 3600
        at = midnight + 2 * 3600 + 43 * 60
        self.svc.record_turn("我又睡着了。换个窗口吧宝宝", session_id="old", now=midnight - 600)
        self.assertNotIn("恢复聊天", self.today(midnight - 500))
        self.svc.record_turn("换好啦", session_id="one", now=midnight - 480)
        self.svc.record_turn("继续聊", session_id="one", now=midnight + 15)
        for i in range(35):
            self.svc.record_turn(f"继续{i}", session_id="one", now=midnight + 60 + i)
        line = self.today(at)
        self.assertIn("【今日实况 01-01】天气：未检出｜今日首聊：00:00", line)
        self.assertIn("【近期作息】昨晚23:50提到「我又睡着了」，随后恢复聊天。", line)
        self.assertNotRegex(line, "刚醒|距今")
        self.svc.record_turn("我刚醒", session_id="one", now=midnight + 3600)
        line = self.today(at)
        self.assertIn("【近期作息】今天01:00提到「我刚醒」，距今约1小时43分钟。", line)
        self.assertNotIn("睡着", line)

    def test_recent_sleep_requires_live_scoped_user_statement(self):
        at = 1735689600
        self.svc.record_turn("我刚醒", now=at - 12 * 3600 - 1)
        self.svc.record_turn("我刚醒", now=at + 1)
        self.svc.record_turn("我刚醒", now=at - 80, session_scope="private:other")
        self.svc.record_turn("我刚醒", now=at - 70, session_scope="group:test")
        self.svc.record_turn("你好", "我刚醒", now=at - 60)
        event = self.svc.record_turn("我刚醒", now=at - 50)
        self.assertTrue(sm.retract_evidence(event["user_event_id"], "撤回"))
        for i, fields in enumerate([{"synthetic": True}, {"evidence_origin": "verification"},
                                    {"text": "<system-reminder>我刚醒</system-reminder>"},
                                    {"text": "【自己醒的】我刚醒"}]):
            sm.record_event("private_message", ts=at - 40 + i, session=self.svc.session_scope,
                            source="dsh_chat", payload={"speaker": "owner", "text": "我刚醒", **fields})
        for i, text in enumerate(["我没睡着", "我准备睡觉", "他刚醒", "我刚醒吗？", "我刚醒？",
                                  "假如我睡着了", "他说我刚醒", "你是不是觉得我睡着了"]):
            self.svc.record_turn(text, now=at - 20 + i)
        self.assertNotIn("【近期作息】", self.today(at))
        self.assertNotIn("【近期作息】", self.today(at, session_scope="group:test"))

    def test_configured_weather_log(self):
        at = 1735689600
        f = self.tmp / "2025-01-01.txt"
        f.write_text("[07:40:15] 用户(p1): 城市天气 10℃\n", encoding="utf-8")
        self.assertIn("未检出", self.today(at))
        with f.open("a", encoding="utf-8") as stream:
            stream.write("[07:55:05] 助手(p2): 城市天气 10℃，晴天\n")
        self.assertIn("07:55已报（勿重报）｜今日首聊：07:40", self.today(at))
        self.assertEqual("", self.today(at, session_scope="private:other"))

    def test_viewer_hard_readonly(self):
        path = self.tmp / "missing.sqlite"
        with self.assertRaises(sqlite3.OperationalError):
            viewer.open_readonly(path)
        self.assertFalse(path.exists())
        with closing(viewer.open_readonly(self.db)) as conn:
            self.assertEqual(1, conn.execute("PRAGMA query_only").fetchone()[0])
            for query in ("CREATE TABLE forbidden(x)", "DELETE FROM event", "UPDATE belief SET status='active'"):
                with self.assertRaises(sqlite3.OperationalError):
                    conn.execute(query)
            conn.execute("PRAGMA query_only=OFF")
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("CREATE TABLE still_forbidden(x)")
        clean = subprocess.run([sys.executable, "-B", "-S", "-c",
            "import readonly_viewer,sys; assert 'mind_service' not in sys.modules and 'self_model' not in sys.modules"],
            cwd=ROOT / "viewer", capture_output=True)
        self.assertEqual(0, clean.returncode, clean.stderr)

    def test_grouping_precedes_pagination(self):
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.executemany("""INSERT INTO claim_candidate
                (id,restatement,kind,decision,source_session,created) VALUES
                (?,'同一事实','belief','deferred','private:default',1)""",
                [(str(i),) for i in range(66)])
        with closing(viewer.open_readonly(self.db)) as conn:
            groups = viewer.drafts(conn, "private:default", {})
            self.assertEqual([66], [len(g["items"]) for g in groups])

    def test_four_tabs_and_readonly_http(self):
        bid = self.belief("插件版本 v1.0")
        eid = self.svc.record_turn("插件版本 v1.1")["user_event_id"]
        self.assertTrue(self.svc.revise_belief(bid, "插件版本 v1.1", "升级", source_event_id=eid)["ok"])
        self.belief("喜欢抹茶")
        self.belief("不喜欢抹茶")
        self.belief("Atlas VPS 采用方案甲")
        self.belief("Atlas VPS 采用方案乙")
        self.belief("量化 HOLDER_GARP 策略周一调仓")
        self.belief("量化 HOLDER_GARP 策略周五调仓")
        old = self.belief("旧记录")
        self.belief("新记录", supersedes_id=old)
        self.svc.add_goal("阅读")
        self.svc.add_commitment("回访", due_ts=2000000000)
        secret = self.svc.commit_belief("隔离", session_scope="private:other")["projection"]["object_ids"]["belief"]
        self.svc.add_goal("隔离目标", session_scope="private:other")
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.executemany("""INSERT INTO claim_candidate
                (id,restatement,kind,decision,source_session,created,evidence,reasons) VALUES
                (?,?,'belief','deferred','private:default',1,'[{"quote":"原话"}]','["待核"]')""",
                [("d1","搬家计划"),("d2","搬家 计划。"),("d3","不搬家")])
        before = hashlib.sha256(self.db.read_bytes()).digest()
        self.enterContext(patch.object(MindService, "__init__", side_effect=AssertionError))
        server = self.enterContext(viewer.make_server(self.db, 0, scope=self.svc.session_scope))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        def get(url, code=200, method="GET"):
            with closing(http.client.HTTPConnection(*server.server_address, timeout=4)) as h:
                try:
                    h.connect()
                except PermissionError as exc:
                    if getattr(exc, "winerror", None) != 10013:
                        raise
                    # A locked-down Windows runner may deny even localhost TCP.
                    # Keep the real HTTP client, request handler and HTTP parser.
                    class Transport:
                        def __init__(self):
                            self.data = bytearray()

                        def sendall(self, data):
                            self.data.extend(data)

                        def makefile(self, *args):
                            return io.BytesIO(self.data)

                        def close(self):
                            pass

                    h.sock = Transport()
                    h.request(method, url)
                    viewer.Handler(h.sock, ("127.0.0.1", 0), server)
                    del h.sock.data[:h.sock.data.index(b"\r\n\r\n") + 4]
                else:
                    h.request(method, url)
                response = h.getresponse()
                body = response.read().decode()
                self.assertEqual(code, response.status, body)
                self.assertNotIn("隔离", body)
                return json.loads(body) if code == 200 and url.startswith("/api/") else body

        html = get("/")
        self.assertIn('<div id="root"></div>', html)
        self.assertIn("/assets/", html)
        self.assertIn("mode", get("/api/overview"))
        self.assertIn("items", get("/api/events"))
        self.assertIn("matched_beliefs", get("/api/recall?" + urlencode({"q": "插件"})))
        self.assertEqual(old, get("/api/beliefs?status=old")["items"][0]["id"])
        self.assertEqual(bid, get("/api/beliefs?"+urlencode({"q":"插件"}))["items"][0]["id"])
        self.assertEqual(0, get("/api/beliefs?q=%27%20OR%201=1")["total"])
        get("/api/detail?id="+secret, 404)
        detail = get("/api/detail?id="+bid)
        self.assertIn("插件版本 v1.1", [s["quote"] for s in detail["claim_span"]])
        self.assertEqual("插件版本 v1.0", detail["belief_revision"][0]["old_text"])
        self.assertEqual(["回访","阅读"], [t["text"] for t in get("/api/tasks")["items"]])
        pairs = get("/api/conflicts")["items"]
        self.assertTrue(any(p.get("rule")=="explicit_negation_opposite" for p in pairs), pairs)
        for word in ["VPS","量化"]:
            self.assertTrue(any("similarity" in p and word in p["left"]["proposition"] for p in pairs), pairs)
        drafts = get("/api/drafts")["items"]
        self.assertEqual([2,1], [len(d["items"]) for d in drafts])
        self.assertEqual("原话", drafts[0]["items"][0]["evidence"][0]["quote"])
        get("/api/sql", 404)
        for method in ("POST", "DELETE", "PUT", "PATCH"):
            get("/api/beliefs", 501, method)
        self.assertEqual(before, hashlib.sha256(self.db.read_bytes()).digest())

