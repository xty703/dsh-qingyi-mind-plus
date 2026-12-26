"""Automatic recall, with a temporary ledger and deterministic vector scores."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from mind_service import MindService, mr, tt
import vector_index


QUERY = ("其实我还是纠结到底要不要开源，我怕咱这套发出去。实际纯小丑。"
         "但是不发吧，我感觉现在肯定还有bug，只不过你意识不到我也感觉不出来。")


class BeliefQuotaTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, QINGYI_VECTOR_ENABLED="0",
                                     QINGYI_VECTOR_DB_PATH="", QINGYI_PRIVATE_CHAT_DIR=tmp))
        self.svc = MindService(Path(tmp) / "mind.sqlite")
        self.now = 1796000000
        self.scope = self.svc.session_scope

    def fact(self, text, **kw):
        res = self.svc.commit_belief(text, quote=text, source_text=text, **kw)
        return res["projection"]["object_ids"]["belief"]

    def test_quota_filters_before_limiting_and_preserves_cosine_order(self):
        old = self.fact("旧记录", now=self.now-20)
        other = self.fact("越界记录", now=self.now-10, session_scope="private:other")
        future = self.fact("未来记录", now=self.now+60)
        ids = [self.fact(f"第{i}条记录", now=self.now-10+i, **({"supersedes_id": old} if not i else {}))
               for i in range(8)]
        scores = {old: .99, other: .98, future: .97, "stale": .96,
                  **dict(zip(ids, [.95, .91, .90, .88, .80, .74, .60, .58]))}
        ctx = mr.context_for(self.scope, QUERY, now=self.now, budget=80)
        with patch.object(vector_index, "get_index") as get:
            idx = get.return_value
            idx.query_belief_cosines.return_value = scores
            hits = mr._extra_belief_hits(idx, QUERY, ctx, [{"object_id": ids[0]}])
            self.assertEqual(ids[1:7], [r["object_id"] for r in hits])
            idx.query_belief_cosines.return_value = {ids[0]: .5799, ids[1]: .58}
            self.assertEqual([ids[1]], [r["object_id"] for r in mr._extra_belief_hits(idx, QUERY, ctx, [])])

    def test_direct_requires_content_on_the_fact_and_validity(self):
        weights = tt.query_terms_weighted(QUERY)
        def direct(text, cosine, **kw):
            row = dict(object_kind="belief", validity="valid", restatement=text,
                       evidence_spans=[{"quote": QUERY}], match={"raw_cosine": cosine})
            row.update(kw)
            mr.recall_scoring.mark_relevant_beliefs([row], weights)
            return row["match"].get("direct_belief_match")
        self.assertTrue(direct("暂缓开源", .60))
        self.assertFalse(direct("暂缓开源", .5999))
        self.assertFalse(direct("现在", .95))
        self.assertFalse(direct("樱桃蛋糕", .95))
        for flag in [dict(legacy=True), dict(current=False), dict(validity="invalidated")]:
            self.assertFalse(direct("暂缓开源", .95, **flag))

    def test_long_followup_keeps_one_fact_and_three_live_windows(self):
        bid = self.fact("清漪暂缓开源", now=self.now-100)
        distractors = [self.fact("清漪" + name, now=self.now-50)
                       for name in ("图片工具", "语音识别", "只读面板", "检索测试", "文件目录")]
        windows = []
        for i, text in enumerate(("发出去能找出问题", "这次发布怎么打包", "周末一起试新版", "之前聊过的改动")):
            at = self.now - 5000*(i+1)
            eid = self.svc.record_turn(text, session_id="old", now=at)["user_event_id"]
            windows.append(dict(object_id=f"vwin:{i}", object_kind="chat_window", store="event",
                                restatement="他：" + text, source_session=self.scope, source_sessions=[self.scope],
                                visibility="private", scope_basis="source_event", epistemic_kind="reported",
                                occurred_at=at, recorded_at=at, root_source_ids=[eid], validity="valid",
                                match={"raw_cosine": .88, "vector_score": .88}))
        with patch.object(vector_index, "is_enabled", return_value=True), patch.object(vector_index, "get_index") as get:
            idx = get.return_value
            idx.search_items.return_value = windows
            idx.query_belief_cosines.return_value = {bid: .72, **dict.fromkeys(distractors, .62)}
            res = self.svc.prepare_context(QUERY, now=self.now, session_id="cur", handoff_turns=0,
                                           query_hints=["清漪"])
            self.assertEqual(40, idx.search_items.call_args.kwargs["top_k"])
            idx.query_belief_cosines.assert_called_once_with(QUERY + " 清漪", as_of_time=self.now)
            self.assertEqual(4, res["recall_count"])
            self.assertEqual(bid, res["recall_ids"][0])
            self.assertCountEqual(["vwin:0", "vwin:1", "vwin:2"], res["recall_ids"][1:])
            self.assertIn("他：发出去能找出问题", res["context_text"])
            again = self.svc.search_memory(QUERY + " 清漪", now=self.now, budget=1,
                                           skip_predicate=lambda row: row["object_id"] == bid)
            self.assertIn(again["selected"][0]["id"], distractors)
            idx.query_belief_cosines.side_effect = RuntimeError("offline")
            fallback = self.svc.search_memory(QUERY, now=self.now)
            self.assertEqual(len(windows), fallback["provenance"]["vector"]["hits"])

    def test_shared_root_preserves_fact_window_and_boundaries_in_either_order(self):
        fact = dict(id="bel_a", text="先保证日常稳定，暂缓开源", kind="inferred", root_source_ids=["a"])
        window = dict(id="vwin:1", text="他：这回终于能试了" + "啊"*240, kind="reported", root_source_ids=["a"])
        for items in [[window, fact], [fact, window]]:
            with patch.object(self.svc, "search_memory", return_value={"selected": items}):
                res = self.svc.prepare_context("开源", recall_budget=1, include_emotion=False)
            self.assertEqual(1, res["recall_count"])
            self.assertEqual([it["id"] for it in items], res["recall_ids"])
            self.assertIn("[未核实] " + fact["text"], res["context_text"])
            self.assertIn("[记过] 他：这回终于能试了", res["context_text"])
            self.assertLessEqual(len(next(s for s in res["context_text"].splitlines() if s.startswith("- "))), 230)

    def test_third_fragment_does_not_inherit_cooldown_from_same_root(self):
        items = [dict(id="vwin:1", text="他：" + "长"*250, kind="reported", root_source_ids=["a"]),
                 dict(id="bel_a", text="当时选择暂缓开源", kind="reported", root_source_ids=["a"]),
                 dict(id="bel_b", text="另一条同根事实没有足够的位置展示", kind="reported", root_source_ids=["a"])]
        with patch.object(self.svc, "search_memory", return_value={"selected": items}):
            res = self.svc.prepare_context("测试", session_id="cur", handoff_turns=0)
        self.assertEqual(["vwin:1", "bel_a"], res["recall_ids"])
        self.assertNotIn("另一条", res["context_text"])
        blocked = self.svc._build_session_cooldown_predicate("cur", 2)
        self.assertEqual([True, True, False], [blocked(row) for row in items])

    def test_clipped_sibling_is_not_audited_or_cooled(self):
        window = dict(id="vwin:1", text="他：" + "长"*250, kind="reported", root_source_ids=["a"])
        hidden = dict(id="bel_a", text="还有一条没展示的独立事实", kind="reported", root_source_ids=["a", "b"])
        for first, second in [(window, hidden), (hidden, window)]:
            sid = first["id"]
            with patch.object(self.svc, "search_memory", return_value={"selected": [first, second]}):
                res = self.svc.prepare_context("测试", session_id=sid, max_chars=38, handoff_turns=0,
                                               include_emotion=False)
            self.assertEqual([first["id"]], res["recall_ids"])
            blocked = self.svc._build_session_cooldown_predicate(sid, 2)
            self.assertTrue(blocked(first))
            self.assertFalse(blocked(second))
            if first is window:
                self.assertFalse(blocked({"id": "event:b"}))
                self.assertTrue(blocked({"id": "vwin:shifted", "root_source_ids": ["a", "c"]}))
