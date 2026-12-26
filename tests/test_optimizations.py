# -*- coding: utf-8 -*-
"""清漪心智三项零 API 消耗优化的专项单元测试（全部使用临时/内存库，绝不触碰线上库）。

覆盖：
  - 项 3：1 跳涟漪静态「意图 × 边类型」优先级排序、硬 1 跳边界、安全回退与 memory_runtime 接线
  - 项 4：无 LLM 版 <心智> 注入清洗（去内部 ID 噪音 + 同根源片段合并 + 严格保留承诺/目标 ID）
  - 项 2：独立只读记忆体检脚本 qingyi_health_check.py（严格 mode=ro 防写锁 + 四类隐患检出）
"""
from __future__ import annotations

import importlib.util
import json
import re
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent
ENGINE_DIR = PLUGIN_DIR / "engine"
CORE_DIR = ENGINE_DIR / "qingyi_core"
HEALTH_SCRIPT = PLUGIN_DIR / "scripts" / "qingyi_health_check.py"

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


def _load_health_module():
    spec = importlib.util.spec_from_file_location("qingyi_health_check", HEALTH_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
        dirty = "[event:evt_abc123] [bel_998877] 团子是一只白毛灰耳蓝眼的布偶猫"
        self.assertEqual("团子是一只白毛灰耳蓝眼的布偶猫", _clean_clue_text(dirty))

        long_text = (
            "今天去北京南锣鼓巷逛了一大圈，顺便买了炸灌肠和糖葫芦。"
            "路上聊到明天要早起看天气预报，还要记得带伞别淋雨，回去之后给团子开了个罐头吃得特别香，还拍了好几张照片准备晚上整理发给你看。"
        )
        trimmed = _clean_clue_text(long_text, max_len=60)
        self.assertLessEqual(len(trimmed), 60)
        self.assertTrue(trimmed.endswith(("。", "，", "…", "！", "？")) or len(trimmed) <= 60)
        # 句末不应出现孤立的残缺逗号
        self.assertFalse(trimmed.endswith("，"))

    def test_join_clue_fragments_merges_cleanly_without_double_punctuation(self):
        joined = _join_clue_fragments(["团子是一只白毛灰耳蓝眼的布偶猫。", "平时特别黏人爱窝在床尾"])
        self.assertEqual("团子是一只白毛灰耳蓝眼的布偶猫；平时特别黏人爱窝在床尾", joined)
        self.assertNotIn("。；", joined)

    def test_four_slots_keep_commitments_then_newest_goals(self):
        now = 1796000000.0
        for i in range(2):
            self.svc.add_commitment(f"承诺{i}", now=now - 10 + i)
        goals = [self.svc.add_goal(f"目标{i}", now=now + i)["goal_id"] for i in range(5)]
        ctx = self.svc.prepare_context("继续", now=now + 10, recall_budget=0,
                                       include_emotion=False, attention_budget=4)
        self.assertEqual(4, len(ctx["attention_ids"]))
        self.assertEqual([goals[4], goals[3]], ctx["attention_ids"][2:])
        self.assertIn("目标4", ctx["context_text"])

    def test_prepare_context_strips_clue_ids_and_keeps_commitment_and_goal_ids(self):
        now = 1796000000.0
        # 写入两条由同一根源事件派生的不同信念，验证：
        # 1) <心智> 相关记忆线索中不含 [bel_...] / [event:evt_...]
        # 2) 同根源两条信念合并成一条自然线索，不重复占坑
        # 3) 【记着的事】中的 [cmt_...] 与 [gol_...] 必须原样保留
        src_text = "今天聊到团子是一只白毛灰耳蓝眼的布偶猫，而且团子晚上特别喜欢窝在床尾睡觉。"
        r1 = self.svc.commit_belief(
            "团子是一只白毛灰耳蓝眼的布偶猫",
            quote="团子是一只白毛灰耳蓝眼的布偶猫",
            source_text=src_text,
            now=now - 100,
        )
        self.assertTrue(r1["ok"])
        shared_eid = r1["event_id"]

        r2 = self.svc.commit_belief(
            "团子晚上特别喜欢窝在床尾睡觉",
            quote="团子晚上特别喜欢窝在床尾睡觉",
            source_event_id=shared_eid,
            source_text=src_text,
            now=now - 90,
        )
        self.assertTrue(r2["ok"])

        c1 = self.svc.add_commitment("明早提醒他带伞", due_ts=now + 7200, now=now - 50)
        goal = "周末整理旅行相册" + "图" * 52
        g1 = self.svc.add_goal(goal + "不展示的尾部", motive="好玩", now=now - 40)
        self.assertTrue(c1["ok"] and g1["ok"])
        cmt_id = c1["projection"]["object_ids"]["commitment"]
        gol_id = g1["goal_id"]

        ctx = self.svc.prepare_context("团子睡觉", now=now, recall_budget=4, attention_budget=4)
        text = ctx["context_text"]
        self.assertIn("<心智>", text)
        self.assertIn("【记着的事】", text)
        self.assertIn("【相关记忆线索】", text)
        self.assertLess(text.index("【相关记忆线索】"), text.index("【记着的事】"))
        self.assertIn(goal, text)
        self.assertNotIn("不展示的尾部", text)

        # 承诺 ID 与目标 ID 必须保留
        self.assertIn(f"[{cmt_id}]", text)
        self.assertIn(f"[{gol_id}]", text)
        tight = self.svc.prepare_context("团子睡觉", now=now, max_chars=180, include_emotion=False)
        self.assertIn("【相关记忆线索】", tight["context_text"])
        self.assertEqual([cmt_id, gol_id], tight["attention_ids"])

        # 相关记忆线索区域不得出现 [bel_...] 或 [event:evt_...] 噪音
        clues_part = text.split("【相关记忆线索】", 1)[1].split("【记着的事】", 1)[0]
        self.assertIsNone(re.search(r"\[(?:event:)?(?:evt|bel)_[0-9a-f]+\]", clues_part))

        # 同根源的两条信念应合并为单条 bullet，同时保留两边完整语义
        clue_bullets = [ln for ln in clues_part.splitlines() if ln.startswith("- [")]
        self.assertEqual(1, len(clue_bullets), f"同根源片段应合并为 1 条，实际: {clue_bullets}")
        self.assertIn("布偶猫", clue_bullets[0])
        self.assertIn("窝在床尾", clue_bullets[0])
        self.assertEqual(1, ctx["recall_count"])
        # 后台审计字段保留被合并的原始 ID
        self.assertGreaterEqual(len(ctx.get("recall_ids") or []), 2)

        # 验证保留下来的 cmt_id 可以直接用于销账
        done = self.svc.complete_commitment(cmt_id, status="kept", note="已提醒", now=now + 10)
        self.assertTrue(done["ok"])


class Item2ReadOnlyHealthCheckTests(unittest.TestCase):
    """项 2：独立只读体检脚本（严格 mode=ro 防写 + 四类扫描准确性）。"""

    def setUp(self) -> None:
        if not HEALTH_SCRIPT.exists():
            self.skipTest("optional health check script not bundled in release package")
        self._tmp = tempfile.TemporaryDirectory(prefix="qingyi_item2_")
        self.db_path = Path(self._tmp.name) / "mind.sqlite"
        self.svc = MindService(self.db_path)
        self.hc = _load_health_module()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_readonly_connection_blocks_all_writes_and_missing_file(self):
        missing = Path(self._tmp.name) / "does_not_exist.sqlite"
        with self.assertRaises(FileNotFoundError):
            self.hc.open_readonly(missing)
        self.assertFalse(missing.exists(), "只读打开不存在的库绝不能建新文件")

        conn = self.hc.open_readonly(self.db_path)
        try:
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("CREATE TABLE hacked (id INTEGER)")
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("DELETE FROM belief")
        finally:
            conn.close()

    def test_health_check_detects_all_four_issue_categories(self):
        now = 1796000000.0
        # 1) 两条高相似重复信念
        self.svc.commit_belief(
            "他吃饺子最喜欢茴香猪肉馅儿的",
            quote="他吃饺子最喜欢茴香猪肉馅儿的",
            source_text="今天午饭聊到他吃饺子最喜欢茴香猪肉馅儿的。",
            now=now - 500,
        )
        self.svc.commit_belief(
            "他吃饺子最喜欢茴香猪肉馅儿",
            quote="他吃饺子最喜欢茴香猪肉馅儿",
            source_text="再次确认他吃饺子最喜欢茴香猪肉馅儿！",
            now=now - 400,
        )
        # 2) 一条被来源门拦下进入 claim_candidate 的隔离/待审候选
        self.svc.commit_belief(
            "他上周去了南极看企鹅",
            quote="我上周去了南极看企鹅",
            source_text="今天在家休息。",
            now=now - 10 * 86400,
        )
        # 3) 过期承诺 + 无截止日滞留承诺 + 活跃目标
        self.svc.add_commitment("过期未销账约定：发照片", due_ts=now - 7200, now=now - 20000)
        self.svc.add_commitment("无截止日长期未销约定", due_ts=None, now=now - 12 * 86400)
        self.svc.add_goal("学做一首小曲子", motive="好玩", now=now - 20 * 86400)

        # 4) 在临时测试库中人为插入一条无证据孤立信念以验证孤立扫描
        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.execute(
                "INSERT INTO belief (id, proposition, subject_qq, confidence, status, source, first_ts, last_ts, is_legacy) "
                "VALUES ('bel_orphan_test', '一条没有证据事件的孤立信念', '', 0.5, 'active', 'test', ?, ?, 0)",
                (now - 300, now - 300),
            )
            conn.commit()
        finally:
            conn.close()

        rep = self.hc.run_health_check(self.db_path, dup_threshold=0.65, stale_days=7.0, now=now)
        self.assertTrue(rep["ok"] and rep["read_only"])
        self.assertGreaterEqual(rep["duplicates"]["count"], 1)
        self.assertEqual(1, len(rep["orphans"]["beliefs_without_evidence"]))
        self.assertEqual(1, len(rep["orphans"]["beliefs_without_claim_span"]))
        self.assertGreaterEqual(rep["candidates"]["backlog_count"], 1)
        self.assertEqual(1, len(rep["commitments"]["overdue"]))
        self.assertEqual(1, len(rep["commitments"]["stale_without_deadline"]))
        self.assertEqual(1, len(rep["commitments"]["active_goals"]))

        text = self.hc.format_report(rep)
        self.assertIn("清漪心智 · 只读记忆体检报告", text)
        self.assertIn("疑似重复信念", text)
        self.assertIn("孤立条目与引用完整性", text)
        self.assertIn("积压隔离/待审候选", text)
        self.assertIn("已过期", text)
        # JSON 序列化也必须零报错
        self.assertTrue(json.loads(json.dumps(rep, ensure_ascii=False))["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
