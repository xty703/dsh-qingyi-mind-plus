# -*- coding: utf-8 -*-
"""清漪旁路向量检索与 RRF 多路融合专项单元测试（临时隔离库，绝不触碰线上库）。"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PLUGIN_DIR = Path(__file__).resolve().parent.parent
ENGINE_DIR = PLUGIN_DIR / "engine"
CORE_DIR = ENGINE_DIR / "qingyi_core"
for p in (str(ENGINE_DIR), str(CORE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import vector_index as vi  # noqa: E402
from mind_service import MindService  # noqa: E402


class VectorIndexAndRrfTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qingyi_vec_")
        self.db_path = Path(self._tmp.name) / "mind.sqlite"
        self.vec_db_path = Path(self._tmp.name) / "vectors.sqlite"
        self._old_enabled = os.environ.get("QINGYI_VECTOR_ENABLED")
        self._old_model = os.environ.get("QINGYI_VECTOR_MODEL_DIR")
        os.environ["QINGYI_VECTOR_ENABLED"] = "1"
        self.svc = MindService(self.db_path)

    def tearDown(self) -> None:
        if self._old_enabled is None:
            os.environ.pop("QINGYI_VECTOR_ENABLED", None)
        else:
            os.environ["QINGYI_VECTOR_ENABLED"] = self._old_enabled
        if self._old_model is None:
            os.environ.pop("QINGYI_VECTOR_MODEL_DIR", None)
        else:
            os.environ["QINGYI_VECTOR_MODEL_DIR"] = self._old_model
        vi._INDICES.pop(str(self.db_path.resolve()), None)
        self._tmp.cleanup()

    def _require_vector_runtime(self) -> None:
        model_dir = vi.resolve_model_dir()
        has_onnx = (model_dir / "onnx" / "model_quantized.onnx").is_file() or (model_dir / "model_quantized.onnx").is_file()
        if not (has_onnx and (model_dir / "vocab.txt").is_file()):
            self.skipTest(f"optional local ONNX model not found in {model_dir}")
        try:
            vi._ensure_runtime_deps()
        except Exception as exc:
            self.skipTest(f"optional onnxruntime/numpy not installed: {exc}")

    def test_post_tool_paraphrase_uses_existing_index_without_chat_windows(self) -> None:
        self._require_vector_runtime()
        fact = "他家养猫"
        query = "他养了只猫咪"
        bid = self.svc.commit_belief(fact, quote=fact, source_text=fact)["projection"]["object_ids"]["belief"]
        self.svc.record_turn(query, "这条聊天记录不应被联想注入")
        index = vi.get_index(self.db_path)
        with patch.dict(os.environ, QINGYI_TOOL_MIN_COS="0.70"):
            scores = index.query_belief_cosines(query, as_of_time=1e10)
            self.assertEqual({bid}, set(scores))
            self.assertGreater(scores[bid], 0.70)
            self.assertEqual([bid], self.svc.recall_for_tool(query)["recall_ids"])
            self.assertEqual([], self.svc.recall_for_tool(query, exclude_ids=[bid])["recall_ids"])
            self.assertEqual([], self.svc.recall_for_tool("天文学 银河系 星云 宇宙红移")["recall_ids"])
        with patch.dict(os.environ, QINGYI_VECTOR_ENABLED="0"):
            self.assertEqual([], self.svc.recall_for_tool(query)["recall_ids"])

    def test_write_alert_finds_paraphrase_without_shared_bigrams(self) -> None:
        self._require_vector_runtime()
        old = self.svc.commit_belief("他家养猫")
        other = self.svc.commit_belief("周末去海边骑车")
        self.assertEqual([], other["similar_active_beliefs"])
        result = self.svc.commit_belief("他养了只猫咪")
        self.assertEqual([old["projection"]["object_ids"]["belief"]],
                         [h["id"] for h in result["similar_active_beliefs"]])
        self.assertEqual([], result["superseded_ids"])

    def test_vectors_sqlite_stores_zero_text_columns(self) -> None:
        self._require_vector_runtime()
        now = 1796000000.0
        secret_text = "秘密测试原话：我的布偶猫团子喜欢在键盘上踩奶"
        self.svc.commit_belief(
            secret_text,
            quote=secret_text,
            source_text=secret_text,
            now=now - 100,
        )
        self.svc.record_turn(
            "周末想去吃铜锅涮肉配麻酱小料",
            "太香啦我也馋麻酱小料和鲜切羊肉！",
            session_id="sess-old",
            turn_id="sess-old:1:1",
            now=now - 60,
        )
        self.assertTrue(self.vec_db_path.is_file())
        conn = sqlite3.connect(str(self.vec_db_path))
        try:
            cols = [r[1] for r in conn.execute("PRAGMA table_info(vec_items)").fetchall()]
            self.assertEqual(
                ["doc_key", "item_type", "ref_ids_json", "ts", "content_hash", "dim", "dtype", "vec", "updated_at"],
                cols,
            )
            rows = conn.execute("SELECT doc_key, item_type, ref_ids_json FROM vec_items").fetchall()
            self.assertGreaterEqual(len(rows), 2)
            for dk, itype, refs in rows:
                self.assertNotIn("团子", dk + refs)
                self.assertNotIn("铜锅涮肉", dk + refs)
        finally:
            conn.close()

    def test_semantic_zero_overlap_hit_and_toggle_switch(self) -> None:
        self._require_vector_runtime()
        now = 1796000000.0
        # 写入一段与查询几乎没有字面重叠的历史对话
        self.svc.record_turn(
            "实不相瞒，我这分体水冷里边儿液都干了，玩大作会高温降频",
            "哇你那台 9900K 配 2080Ti 显卡的老主机可别干烧啦，小心黑屏和漏液！",
            session_id="sess-hw",
            turn_id="sess-hw:1:1",
            now=now - 86400,
        )
        self.svc.record_turn(
            "今天中午点了一份酸辣鸡胗和米饭，吃得满头大汗",
            "哈哈哈哈你不能吃辣还老点酸辣鸡胗！",
            session_id="sess-food",
            turn_id="sess-food:1:1",
            now=now - 3600,
        )

        # 开启向量时，换说法提问必须精准召回 2080Ti / 水冷
        res_on = self.svc.search_memory(
            "那台跑3A游戏会发烫的旧电脑配置",
            exclude_session_id="sess-now",
            budget=4,
            now=now,
        )
        self.assertTrue(res_on["ok"])
        joined_on = "\n".join(x["text"] for x in res_on["selected"])
        self.assertIn("2080Ti", joined_on)
        self.assertGreaterEqual(res_on["provenance"]["vector"]["hits"], 1)

        # 关掉开关 QINGYI_VECTOR_ENABLED=0 后立即回退纯原版且不崩
        os.environ["QINGYI_VECTOR_ENABLED"] = "0"
        res_off = self.svc.search_memory(
            "那台跑3A游戏会发烫的旧电脑配置",
            exclude_session_id="sess-now",
            budget=4,
            now=now,
        )
        self.assertTrue(res_off["ok"])
        self.assertFalse(res_off["provenance"]["vector"]["enabled"])

    def test_graceful_degradation_on_bad_model_path(self) -> None:
        now = 1796000000.0
        self.svc.commit_belief(
            "他的猫叫团子，是一只布偶猫",
            quote="猫叫团子，是一只布偶猫",
            source_text="我的猫叫团子，是一只布偶猫",
            now=now - 100,
        )
        # 故意把模型路径指向不存在目录，验证优雅降级回原版关键词检索
        vi._INDICES.pop(str(self.db_path.resolve()), None)
        os.environ["QINGYI_VECTOR_MODEL_DIR"] = str(Path(self._tmp.name) / "nonexistent_model")
        res = self.svc.search_memory("我的猫叫什么", budget=4, now=now)
        self.assertTrue(res["ok"])
        joined = "\n".join(x["text"] for x in res["selected"])
        self.assertIn("团子", joined)


if __name__ == "__main__":
    unittest.main(verbosity=2)
