"""Round four. All paths, including worker and sidecar paths, are temporary."""
import json
import os
import sqlite3
import statistics
import sys
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from worker import MindService, _dispatch
import self_model as sm
import vector_index as vi
import text_tokens as tt
import memory_runtime as mr
from event_index import EventIndex


class RoundFour(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = self.folder / "mind.sqlite"
        self.enterContext(patch.dict(os.environ, MIND_DB_PATH=str(self.db),
            QINGYI_VECTOR_ENABLED="0", QINGYI_VECTOR_DB_PATH="",
            QINGYI_PRIVATE_CHAT_DIR=str(self.folder)))
        self.svc = MindService(self.db)
        self.sc = self.svc.session_scope
        self.addCleanup(vi._INDICES.pop, str(self.db), None)
        self.now = 1796000000

    def fact(self, text, **kwargs):
        self.now += 1
        eid = self.svc.record_turn(text, session_id="old", now=self.now)["user_event_id"]
        result = self.svc.commit_belief(text, source_event_id=eid, now=self.now, **kwargs)
        self.assertTrue(result["ok"], result)
        return result

    def test_scope_read_close_and_note(self):
        foreign = "private:companion:other"
        bid = self.svc.commit_belief("Quartz秘密", session_scope=foreign)["projection"]["object_ids"]["belief"]
        for q in (bid, "Quartz"):
            self.assertFalse(_dispatch(self.svc, "explain_belief", {"query":q})["chains"])
            self.assertTrue(self.svc.explain_belief(q, session_scope=foreign)["chains"])
        goal = self.svc.add_goal("Quartz秘密目标", session_scope=foreign)
        cid = self.svc.add_commitment("Quartz秘密承诺", session_scope=foreign)["projection"]["object_ids"]["commitment"]
        self.assertFalse(self.svc.add_goal("借用来源", source_event_id=goal["event_id"])["ok"])
        self.assertNotIn("秘密", self.svc.prepare_context("Quartz")["context_text"])
        with closing(sqlite3.connect(self.db)) as db:
            before = db.execute("SELECT count(*) FROM event").fetchone()
            for tid in (goal["goal_id"], cid, "unknown"):
                self.assertFalse(self.svc.complete_commitment(tid, note="must not write")["ok"])
            self.assertEqual(before, db.execute("SELECT count(*) FROM event").fetchone())
        for tid in (goal["goal_id"], cid):
            self.assertTrue(self.svc.complete_commitment(tid, session_scope=foreign, note="confirmed")["ok"])

    def test_carbon_two_turns(self):
        quotes = ["我之前用过Carbon调试模型", "那完了，我用的不是neon，我用的是carbon"]
        for i, quote in enumerate(quotes):
            self.svc.record_turn(quote, session_id="old", now=self.now+i)
        q = "那我再下个反重力的CLI，你是不是就能调carbon模型了"
        with closing(sqlite3.connect(self.db)) as db, db:
            db.executemany("""INSERT INTO event(id,kind,ts,session,source,payload,created)
                VALUES(?, 'private_message', ?, ?, 'dsh_chat', ?, 1)""",
                [(str(i), self.now+i+10, self.sc, sm._j({"text":f"能不能再下个反重力CLI能调模型吗{i}", "speaker":"owner"}))
                 for i in range(360)])
        self.svc.add_goal("记得浇花")
        self.svc.add_commitment("带上门票", due_ts=self.now+50000)
        def prepare(text, hints):
            return _dispatch(self.svc, "prepare_context", dict(user_text=text,query_hints=hints,
                session_id="live", handoff_turns=0, now=self.now+500))
        with patch.object(mr, "_infer_query_intent", wraps=mr._infer_query_intent) as intent:
            a = prepare(q, [])
            b = prepare("为什么只能调那俩模型，是没登录吗", ["carbon","反重力"])
            self.assertNotIn("person", mr._infer_query_intent(*intent.call_args.args))
        for res, quote in zip((a,b), reversed(quotes)):
            self.assertIn(quote, res["context_text"])
            self.assertLessEqual(res["recall_count"], 4)
            self.assertIn("【记着的事】", res["context_text"])
            self.assertIn("带上门票", res["context_text"])
            self.assertIn("记得浇花", res["context_text"])
        self.assertNotIn("carbon", prepare("周末怎么种向日葵", [])["context_text"].lower())

    def test_vector_carbon_uses_independent_evidence_per_turn(self):
        os.environ["QINGYI_VECTOR_ENABLED"] = "1"
        for i, text in enumerate(["我用过Carbon测试量化","那完了，我用的不是neon，我用的是carbon"]):
            self.svc.record_turn(text,session_id="old",now=self.now+i)
        first = self.svc.prepare_context("那我再下个反重力的CLI，你是不是就能调carbon模型了",
                                         session_id="cur",handoff_turns=0)
        second = self.svc.prepare_context("为什么只能调那俩模型，是没登录吗",query_hints=["carbon","反重力"],
                                          session_id="cur",handoff_turns=0)
        self.assertIn("我用的是carbon", first["context_text"])
        self.assertIn("我用过Carbon",second["context_text"])
        self.assertFalse(set(first["recall_ids"]) & set(second["recall_ids"]))

    def test_retracted_retired_and_question_are_not_reserved(self):
        old = self.fact("我用的是Carbon")
        self.fact("我用的是Neon", supersedes_id=old["projection"]["object_ids"]["belief"])
        eid = self.svc.record_turn("我使用Carbon进行量化")["user_event_id"]
        sm.retract_evidence(eid,"withdraw")
        self.svc.record_turn("我可以使用Carbon吗？", "我用的是Carbon")
        res = self.svc.search_memory("carbon")
        self.assertFalse(res["reserved_quote"])
        self.assertNotIn("进行量化", res["text"])
        self.assertNotIn(old["event_id"], str(res["selected"]))

    def test_late_hit_and_vector_boundaries(self):
        long = "这是无关的铺垫，"*30 + "Carbon用于量化。" + "后续内容"*80
        snippet = vi._format_window_for_recall([
            dict(text="前面的句子",speaker="ali",ts=self.now),
            dict(text=long,speaker="owner",ts=self.now+1)],query="Carbon模型")
        self.assertIn("用户：…", snippet)
        self.assertIn("Carbon用于量化",snippet)
        self.assertLessEqual(len(snippet),220)
        self.svc.record_turn(long)
        self.assertIn("Carbon用于量化",self.svc.prepare_context("Carbon")["context_text"])
        events = [dict(id=str(i),session=self.sc,ts=self.now+i,text="有效聊天文本第几句",
                       payload={"session_id":sid}) for i,sid in enumerate(["a","a","b","","a"])]
        self.assertEqual([["0","1"],["2"],["3"],["4"]],[w["ref_ids"] for w in vi.build_chat_windows(events)])

    def test_incremental_and_rebuild_vector_db(self):
        model_dir = vi.resolve_model_dir()
        has_onnx = (model_dir / "onnx" / "model_quantized.onnx").is_file() or (model_dir / "model_quantized.onnx").is_file()
        if not (has_onnx and (model_dir / "vocab.txt").is_file()):
            self.skipTest(f"optional local ONNX model not found in {model_dir}")
        try:
            vi._ensure_runtime_deps()
        except Exception as exc:
            self.skipTest(f"optional onnxruntime/numpy not installed: {exc}")
        os.environ["QINGYI_VECTOR_ENABLED"]="1"
        idx = vi.get_index(self.db)
        def check():
            with closing(sqlite3.connect(self.folder/"vectors.sqlite")) as db:
                refs = [json.loads(row[0]) for row in db.execute(
                    "SELECT ref_ids_json FROM vec_items WHERE item_type='chat_window'")]
            self.assertTrue(any(len(r)>1 for r in refs))
            self.assertEqual(set(sids),{e for r in refs for e in r})
            for r in refs:
                self.assertEqual(len({sids[e] for e in r}), 1)
        sids = {}
        for i,sid in enumerate(["a","b","a"]):
            res=self.svc.record_turn("在山顶看星轨和银河","带上三脚架和相机",session_id=sid,now=self.now+i)
            for k in ("user_event_id","assistant_event_id"):
                sids[res[k]]=sid
        check()
        idx.rebuild_all(force=True)
        check()

    def test_compression_thaws_relevant_only(self):
        def run(query, compressed=False):
            return self.svc.prepare_context(query,session_id="cur",handoff_turns=0,
                compressed=compressed,now=self.now+10)["context_text"]
        self.svc.record_turn("Quartz宝石是蓝色",session_id="old",now=self.now)
        self.svc.record_turn("Jasper宝石是黄色",session_id="old",now=self.now+1)
        self.assertIn("蓝色",run("Quartz"))
        self.assertIn("黄色",run("Jasper"))
        self.assertIn("蓝色",run("Quartz", True))
        self.assertNotIn("黄色",run("Jasper"))
        self.svc.record_turn("Orchid配置代号天马",session_id="cur",now=self.now+2)
        self.svc.record_turn("Maple配置代号海棠",session_id="cur",now=self.now+3)
        self.assertNotIn("天马",run("Orchid配置"))
        thawed = run("Orchid配置",True)
        self.assertIn("天马",thawed)
        self.assertNotIn("海棠",thawed)
        self.assertNotIn("天马",run("Orchid配置"))

    def test_confirmed_attributes(self):
        for old,new in [
            ("以后主力模型用Carbon","现在主力模型改用Neon"),
            ("默认模型是Carbon","默认模型改为Neon"),
            ("备用模型用Carbon","备用模型换成Neon"),
            ("Atlas项目使用Carbon","Atlas项目改用Neon"),
            ("工作站显卡是RTX4080","工作站显卡换成RTX5090"),
            ("星河服务端口是8080","星河服务端口改为8081"),
            ("回复语言长期偏好简体中文","回复语言长期偏好改为繁体中文"),
            ("写代码时主力模型用Carbon","写代码时主力模型改用Neon")]:
            with self.subTest(new=new):
                prev=self.fact(old)["projection"]["object_ids"]["belief"]
                self.assertEqual([prev],self.fact(new)["superseded_ids"])

    def test_coexistence_and_ambiguous_updates(self):
        for text in ["主力模型用Carbon","量化时主力模型用Neon","备用模型用Neon",
                     "项目甲默认模型是Quartz","项目乙默认模型是Jasper","我喜欢咖啡","我喜欢茶"]:
            self.assertFalse(self.fact(text)["superseded_ids"])
        for text in ["主力模型用Neon做翻译", "如果下雨主力模型用Atlas", "主力模型用Neon，Carbon留给量化"]:
            result = self.fact(text)
            self.assertFalse(result["superseded_ids"])
            self.assertTrue(result["needs_review"])
        for text in ["主力模型用Orion","如果下雨主力模型用Atlas","主力模型可能改为Neon",
                     "主力模型改用Neon，Carbon留给量化","主力模型改用Neon吗"]:
            self.assertFalse(self.svc.commit_belief(text)["superseded_ids"])
        self.assertFalse(self.fact("主力模型换成Crystal")["superseded_ids"])

    def test_event_index_sql_equivalence_and_latency(self):
        terms=[f"unit{x:02d}" for x in range(24)]
        query=" ".join(terms)
        self.assertEqual(24,len(tt.query_core_terms(query,limit=24)))
        with closing(sqlite3.connect(self.db)) as db, db:
            db.executemany("""INSERT INTO event(id,kind,ts,session,source,payload,created)
                VALUES(?, 'private_message', ?, ?, 'dsh_chat', ?, 1)""",
                [(str(i),self.now+i//3,self.sc if i%13 else 'foreign',sm._j({
                    'text':('云端原话检索样本'*10)+str(i)+(' Carbon额外' if i%41==0 else '')+
                           (' '.join(terms[i%24:i%24+3]).upper() if i%5==0 else '其他记录'),
                    'speaker':'owner'})) for i in range(6000)])
        index=EventIndex(self.db)
        self.addCleanup(index.close)
        self.enterContext(patch.object(sm,"_event_index",index))
        def run(q):
            return sm.retrieval_events(q,[self.sc],limit=320,as_of_time=self.now+5000)
        queries=[query,"carb","样本 云端检索","unit23","unit02 Carbon","不存在"]
        expected=[run(q) for q in queries]
        start=time.perf_counter()
        index.build()
        build=time.perf_counter()-start
        self.assertTrue(index.ready.is_set())
        with patch.object(sm,"_j",wraps=sm._j) as encoded:
            self.assertEqual(expected,[run(q) for q in queries])
            self.assertGreaterEqual(encoded.call_count,5)
        def median():
            times=[]
            for _ in range(5):
                t=time.perf_counter()
                self.assertEqual(expected[0],run(query))
                times.append((time.perf_counter()-t)*1000)
            return statistics.median(times)
        hot=median()
        with patch.object(sm,"_event_index",None):
            sql=median()
        print(f"6000 rows: build={build:.3f}s SQL={sql:.2f}ms index={hot:.2f}ms speedup={sql/hot:.2f}x")
        self.assertLess(hot,sql)
        eid=self.svc.record_turn("NewAnchor星空原话",now=self.now+4000)["user_event_id"]
        self.assertEqual(eid,run("newanchor")[0]["id"])
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE event SET payload=replace(payload,'NewAnchor','NewPlanet') WHERE id=?",(eid,))
        self.assertFalse(run("newanchor"))
        self.assertEqual(eid,run("newplanet")[0]["id"])
        sm.retract_evidence(eid,"withdraw")
        self.assertFalse(run("newplanet"))
        with patch.object(index,"lookup",side_effect=RuntimeError):
            self.assertEqual(expected[0],run(query))

