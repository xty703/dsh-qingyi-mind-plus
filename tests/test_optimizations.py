# -*- coding: utf-8 -*-
"""清漪心智零 API 消耗优化的专项单元测试（全部使用临时/内存库，绝不触碰线上库）。

覆盖：
  - 项 3：1 跳涟漪静态「意图 × 边类型」优先级排序、硬 1 跳边界、安全回退与 memory_runtime 接线
  - 项 4：无 LLM 版 <心智> 注入清洗（去内部 ID 噪音 + 同根源片段合并 + 严格保留承诺/目标 ID）
"""
from __future__ import annotations

import re
import sys
import tempfile
import unittest
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent
ENGINE_DIR = PLUGIN_DIR / "engine"
CORE_DIR = ENGINE_DIR / "qingyi_core"

for p in (str(ENGINE_DIR), str(CORE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import memory_runtime as mr  # noqa: E402
import ripple_conflicts as rc  # noqa: E402
import ripple_paths as rp  # noqa: E402
from mind_service import MindService, _clean_clue_text, _join_clue_fragments  # noqa: E402


def _item(oid: str, *, kind: str = "belief", store: str = "cognition", sources=(), validity: str = "valid", **over):
    row = {
        "object_id": oid,
        "object_kind": kind,
        "store": store,
        "root_source_ids": list(sources),
        "evidence_spans": [],
        "validity": validity,
    }
    row.update(over)
    return row


def _edge(a: str, b: str, etype: str, *, edge_id: str | None = None, a_kind: str = "belief", b_kind: str = "belief"):
    return {
        "edge_id": edge_id or f"edge_{etype}_{a}_{b}",
        "type": etype,
        "a": a,
        "a_kind": a_kind,
        "b": b,
        "b_kind": b_kind,
        "basis": {"reason": etype},
    }


class Item3IntentWeightedRippleTests(unittest.TestCase):
    """项 3：1 跳涟漪静态「意图 × 边类型」权重排序与安全回退。"""

    def _build_star_graph(self):
        seed = _item("s0", sources=["root_s0"])
        neighbors = [
            _item("n_shared_entity", sources=["r1"]),
            _item("n_shared_source", sources=["r2"]),
            _item("n_source_event", sources=["r3"]),
            _item("n_source_url", sources=["r4"]),
            _item("n_subject_ref", sources=["r5"]),
        ]
        # 故意给字典序不利的 edge_id，验证静态权重真正主导排序而非字典序截断
        edges = [
            _edge("s0", "n_shared_entity", "shared_entity", edge_id="e_01"),
            _edge("s0", "n_shared_source", "shared_source", edge_id="e_02"),
            _edge("s0", "n_source_event", "source_event", edge_id="e_03"),
            _edge("s0", "n_source_url", "source_url", edge_id="e_04"),
            _edge("s0", "n_subject_ref", "subject_ref", edge_id="e_05"),
        ]
        return [seed], [seed] + neighbors, edges

    def test_explicit_recall_prioritizes_source_event_and_shared_source(self):
        seeds, pool, edges = self._build_star_graph()
        got = rp.expand_paths(seeds, edges, items=pool, max_degree=2, query_intent="explicit_recall")
        self.assertEqual(["n_source_event", "n_shared_source"], [p["object_id"] for p in got["paths"]])
        self.assertEqual(["explicit_recall"], got["provenance"]["query_intent"])

    def test_person_intent_prioritizes_subject_ref_and_shared_entity(self):
        seeds, pool, edges = self._build_star_graph()
        got = rp.expand_paths(seeds, edges, items=pool, max_degree=2, query_intent="person")
        self.assertEqual(["n_subject_ref", "n_shared_entity"], [p["object_id"] for p in got["paths"]])
        self.assertEqual(["person"], got["provenance"]["query_intent"])

    def test_time_and_topic_intents_differentiate_edge_order(self):
        seeds, pool, edges = self._build_star_graph()
        got_time = rp.expand_paths(seeds, edges, items=pool, max_degree=2, query_intent="time")
        got_topic = rp.expand_paths(seeds, edges, items=pool, max_degree=2, query_intent="topic")
        self.assertEqual(["n_source_event", "n_shared_source"], [p["object_id"] for p in got_time["paths"]])
        self.assertEqual({"n_shared_entity", "n_shared_source"}, {p["object_id"] for p in got_topic["paths"]})

    def test_unknown_and_invalid_intents_fallback_safely_to_default(self):
        seeds, pool, edges = self._build_star_graph()
        base = rp.expand_paths(seeds, edges, items=pool, max_degree=2)
        for bad in (None, "", "nonexistent_intent", [], ["???"], 12345):
            got = rp.expand_paths(seeds, edges, items=pool, max_degree=2, query_intent=bad)
            self.assertEqual([p["object_id"] for p in base["paths"]], [p["object_id"] for p in got["paths"]])
            self.assertEqual(["default"], got["provenance"]["query_intent"])

    def test_multi_intent_is_order_independent_and_paths_remain_scoreless(self):
        seeds, pool, edges = self._build_star_graph()
        g1 = rp.expand_paths(seeds, edges, items=pool, max_degree=3, query_intent=["person", "explicit_recall"])
        g2 = rp.expand_paths(seeds, edges, items=pool, max_degree=3, query_intent=("explicit_recall", "person"))
        self.assertEqual([p["object_id"] for p in g1["paths"]], [p["object_id"] for p in g2["paths"]])
        self.assertEqual({"n_source_event", "n_subject_ref"}, {p["object_id"] for p in g1["paths"][:2]})
        for p in g1["paths"]:
            self.assertEqual(1, p["hops"])
            self.assertNotIn("score", p)
            self.assertNotIn("weight", p)
            self.assertNotIn("score", p["basis"])

    def test_hard_one_hop_preserved_with_intent(self):
        seeds = [_item("s0", sources=["r0"])]
        pool = seeds + [_item("n1", sources=["r1"]), _item("n2", sources=["r2"])]
        edges = [_edge("s0", "n1", "source_event"), _edge("n1", "n2", "source_event")]
        got = rp.expand_paths(seeds, edges, items=pool, query_intent="explicit_recall")
        self.assertEqual(["n1"], [p["object_id"] for p in got["paths"]])

    def test_resolve_ripple_and_infer_query_intent_wiring(self):
        seeds, pool, edges = self._build_star_graph()
        res = rc.resolve_ripple(seeds, edges, items=pool, max_degree=1, query_intent="person")
        self.assertEqual(["n_subject_ref"], [p["object_id"] for p in res["paths"]])

        q_exp = mr.build_queries("你还记得上次聊过的那件事吗")
        self.assertIn("explicit_recall", mr._infer_query_intent(q_exp))

        q_time = mr.build_queries("昨天聊了什么")
        self.assertIn("time", mr._infer_query_intent(q_time))

        q_person = mr.build_queries("他喜欢吃什么", state={"topic": {"entities": ["小明"]}})
        self.assertIn("person", mr._infer_query_intent(q_person))

        q_empty = mr.build_queries("")
        self.assertEqual(("default",), mr._infer_query_intent(q_empty))


class Item4ContextCleaningTests(unittest.TestCase):
    """项 4：无 LLM 版 <心智> 注入清洗与同根源片段合并。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qingyi_item4_")
        self.db_path = Path(self._tmp.name) / "mind.sqlite"
        self.svc = MindService(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_clean_clue_text_strips_internal_ids_and_trims_naturally(self):
        dirty = "[event:evt_abc123] [bel_998877] 糯米是一只白毛灰耳蓝眼的小橘猫"
        self.assertEqual("糯米是一只白毛灰耳蓝眼的小橘猫", _clean_clue_text(dirty))

        long_text = (
            "今天去城南老街逛了一大圈，顺便买了糖炒栗子和糖葫芦。"
            "路上聊到明天要早起看天气预报，还要记得带伞别淋雨，回去之后给糯米开了个罐头吃得特别香，还拍了好几张照片准备晚上整理发给你看。"
        )
        trimmed = _clean_clue_text(long_text, max_len=60)
        self.assertLessEqual(len(trimmed), 60)
        self.assertTrue(trimmed.endswith(("。", "，", "…", "！", "？")) or len(trimmed) <= 60)
        # 句末不应出现孤立的残缺逗号
        self.assertFalse(trimmed.endswith("，"))

    def test_join_clue_fragments_merges_cleanly_without_double_punctuation(self):
        joined = _join_clue_fragments(["糯米是一只白毛灰耳蓝眼的小橘猫。", "平时特别黏人爱窝在床尾"])
        self.assertEqual("糯米是一只白毛灰耳蓝眼的小橘猫；平时特别黏人爱窝在床尾", joined)
        self.assertNotIn("。；", joined)

    def test_prepare_context_strips_clue_ids_and_keeps_commitment_and_goal_ids(self):
        now = 1796000000.0
        # 写入两条由同一根源事件派生的不同信念，验证：
        # 1) <心智> 相关记忆线索中不含 [bel_...] / [event:evt_...]
        # 2) 同根源两条信念合并成一条自然线索，不重复占坑
        # 3) 【记着的事】中的 [cmt_...] 与 [gol_...] 必须原样保留
        src_text = "今天聊到糯米是一只白毛灰耳蓝眼的小橘猫，而且糯米晚上特别喜欢窝在床尾睡觉。"
        r1 = self.svc.commit_belief(
            "糯米是一只白毛灰耳蓝眼的小橘猫",
            quote="糯米是一只白毛灰耳蓝眼的小橘猫",
            source_text=src_text,
            now=now - 100,
        )
        self.assertTrue(r1["ok"])
        shared_eid = r1["event_id"]

        r2 = self.svc.commit_belief(
            "糯米晚上特别喜欢窝在床尾睡觉",
            quote="糯米晚上特别喜欢窝在床尾睡觉",
            source_event_id=shared_eid,
            source_text=src_text,
            now=now - 90,
        )
        self.assertTrue(r2["ok"])

        c1 = self.svc.add_commitment("明早提醒他带伞", due_ts=now + 7200, now=now - 50)
        g1 = self.svc.add_goal("周末整理旅行相册", motive="好玩", now=now - 40)
        self.assertTrue(c1["ok"] and g1["ok"])
        cmt_id = c1["projection"]["object_ids"]["commitment"]
        gol_id = g1["goal_id"]

        ctx = self.svc.prepare_context("糯米睡觉", now=now, recall_budget=4, attention_budget=4)
        text = ctx["context_text"]
        self.assertIn("<心智>", text)
        self.assertIn("【记着的事】", text)
        self.assertIn("【相关记忆线索】", text)

        # 承诺 ID 与目标 ID 必须保留
        self.assertIn(f"[{cmt_id}]", text)
        self.assertIn(f"[{gol_id}]", text)

        # 相关记忆线索区域不得出现 [bel_...] 或 [event:evt_...] 噪音
        clues_part = text.split("【相关记忆线索】", 1)[1]
        self.assertIsNone(re.search(r"\[(?:event:)?(?:evt|bel)_[0-9a-f]+\]", clues_part))

        # 同根源的两条信念应合并为单条 bullet，同时保留两边完整语义
        clue_bullets = [ln for ln in clues_part.splitlines() if ln.startswith("- [")]
        self.assertEqual(1, len(clue_bullets), f"同根源片段应合并为 1 条，实际: {clue_bullets}")
        self.assertIn("小橘猫", clue_bullets[0])
        self.assertIn("窝在床尾", clue_bullets[0])
        self.assertEqual(1, ctx["recall_count"])
        # 后台审计字段保留被合并的原始 ID
        self.assertGreaterEqual(len(ctx.get("recall_ids") or []), 2)

        # 验证保留下来的 cmt_id 可以直接用于销账
        done = self.svc.complete_commitment(cmt_id, status="kept", note="已提醒", now=now + 10)
        self.assertTrue(done["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
