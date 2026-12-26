# -*- coding: utf-8 -*-
"""清漪三项零 LLM 轻量优化专项单元测试（全临时库隔离，绝不触碰线上库）。

覆盖：
  1. 同会话邻近轮补查（±1 轮，时间差 ≤ 25 分钟；超时不补；不跨 scope/未来/撤回）
  2. 进展/矛盾/变更类问句跨日低频共词一跳联查（成对捞出旧约定与改口；普通问句不触发）
  3. 历史证据装填优化（非追问助手折叠冗长助手回复、追问助手完整保留、时间正序输出）
  4. 核验边界提示精简升级（区分明确改口 vs 无解释矛盾，线上 <心智> 极简无噪音）
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"
CORE = ENGINE / "qingyi_core"
for p in (str(ENGINE), str(CORE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mind_service import MindService  # noqa: E402
import memory_runtime as mr  # noqa: E402


class V2LightUpgradeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "mind.sqlite"
        self.env_patch = patch.dict(
            os.environ,
            {
                "MIND_DB_PATH": str(self.db_path),
                "QINGYI_VECTOR_ENABLED": "0",
                "QINGYI_VECTOR_DB_PATH": str(Path(self._tmp.name) / "vec.sqlite"),
            },
        )
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.svc = MindService(self.db_path, session_scope="private:test_v2_up")

    def test_adjacent_turn_backfill_within_25_minutes_and_time_cutoff(self):
        t0 = 1760000000.0
        # 轮 1：铺垫前提（没有“撞上/赶过去”词）
        r1 = self.svc.record_turn(
            "平时周三晚上七点半我要去羽毛球馆训练",
            "收到，记下了周三晚上的羽毛球训练。",
            turn_id="t001",
            now=t0,
        )
        # 轮 2（6 分钟后）：跨轮指代“那事”
        r2 = self.svc.record_turn(
            "要是加班撞上那事，我就不赶过去了",
            "明白，加班撞上就别硬赶了。",
            turn_id="t002",
            now=t0 + 360.0,
        )
        # 轮 3（40 分钟后，超过 25 分钟阈值）：不应被当作同段邻近轮补查
        r3 = self.svc.record_turn(
            "顺便提醒下明天要买矿泉水",
            "好的，记下买矿泉水。",
            turn_id="t003",
            now=t0 + 2760.0,
        )

        res = self.svc.search_memory(
            "加班撞上那事我赶过去吗",
            budget=4,
            max_chars=2400,
            now=t0 + 4000.0,
        )
        selected_ids = {s["id"] for s in res["selected"]}
        self.assertIn("event:" + r2["user_event_id"], selected_ids)
        self.assertIn("event:" + r1["user_event_id"], selected_ids)
        self.assertNotIn("event:" + r3["user_event_id"], selected_ids)
        self.assertGreaterEqual(
            (res.get("provenance") or {}).get("expansion", {}).get("adjacent_hits", 0), 1
        )

    def test_cross_day_shared_rare_term_hop_for_progression_queries(self):
        day1 = 1760000000.0
        day5 = day1 + 4 * 86400.0
        # 第 1 天：旧约定（含稀有词“翠湖”“露营炉”）
        r_old = self.svc.record_turn(
            "月底去翠湖露营，我先把便携露营炉和天幕借给老周",
            "好呀，翠湖那边风大记得带防风绳。",
            turn_id="d1_t1",
            now=day1,
        )
        # 插入一些无关日常对话拉开距离
        for i in range(5):
            self.svc.record_turn(
                f"今天中午吃了面条第{i}次，天气还不错",
                "挺好呀，吃饱有力气。",
                turn_id=f"pad_{i}",
                now=day1 + (i + 1) * 3600.0,
            )
        # 第 5 天：跨日改口（共享低频词“翠湖”“露营炉”，但没有“后来/进展”）
        r_new = self.svc.record_turn(
            "老周临时出差，翠湖的便携露营炉已经原样还我了",
            "那太省心了，东西完好就行。",
            turn_id="d5_t1",
            now=day5,
        )

        # 用进展类问句查旧约定 -> 跨日低频共词一跳联查应把第 5 天归还记录一起捞出
        res = self.svc.search_memory(
            "借给老周的便携露营炉后来进展怎么样了",
            budget=4,
            max_chars=2400,
            now=day5 + 3600.0,
        )
        selected_ids = {s["id"] for s in res["selected"]}
        self.assertIn("event:" + r_old["user_event_id"], selected_ids)
        self.assertIn("event:" + r_new["user_event_id"], selected_ids)

    def test_compact_dialogue_text_folds_verbose_assistant_unless_asked(self):
        long_asst = "我给你整理了一份非常详细的出行清单，包括外套、雨伞、充电宝、备用数据线、纸巾和肠胃药，另外建议提前一小时出发避免堵车。"
        sample = f"[12-01 09:00] 用户：周六早上九点去植物园看银杏，门票我已经提前买好了 / 助手：{long_asst}"

        # 非追问助手：折叠冗长助手回复，保留完整用户原话
        folded_drop = mr.compact_dialogue_text(
            sample, keep_assistant=False, max_assistant_chars=36, drop_long_assistant=True
        )
        self.assertIn("周六早上九点去植物园看银杏", folded_drop)
        self.assertNotIn("出行清单", folded_drop)

        folded_trim = mr.compact_dialogue_text(
            sample, keep_assistant=False, max_assistant_chars=24, drop_long_assistant=False
        )
        self.assertIn("周六早上九点去植物园看银杏", folded_trim)
        self.assertLess(len(folded_trim), len(sample))

        # 追问助手：完整保留助手回复
        self.assertTrue(mr.is_asking_about_assistant("你上次给我建议植物园带什么来着？"))
        kept = mr.compact_dialogue_text(
            sample, keep_assistant=True, max_assistant_chars=36, drop_long_assistant=True
        )
        self.assertEqual(kept, sample)

        # 短助手回复：即使非追问也保留自然对话感
        short_sample = "用户：今晚吃火锅 / 助手：好呀！"
        self.assertEqual(
            mr.compact_dialogue_text(short_sample, keep_assistant=False, max_assistant_chars=36, drop_long_assistant=True),
            short_sample,
        )

    def test_chronological_order_and_upgraded_boundary_prompt(self):
        t1 = 1760000000.0
        t2 = t1 + 86400.0
        self.svc.record_turn("蓝莓芝士蛋糕第一次说订六寸的", "记下了六寸。", turn_id="c1", now=t1)
        self.svc.record_turn("蓝莓芝士蛋糕改口换成八寸的吧", "好的改成八寸。", turn_id="c2", now=t2)

        res = self.svc.search_memory("蓝莓芝士蛋糕后来改口成几寸", budget=4, max_chars=2400, now=t2 + 3600.0)
        body = res["text"]
        # 核验边界提示已升级：明确区分改口与无解释矛盾
        self.assertIn("明确改口按最新", body)
        self.assertIn("前后矛盾但未说明改口时并列原话不擅自定论", body)
        # 时间正序：早的（六寸）排在晚的（八寸）之前
        self.assertLess(body.index("订六寸"), body.index("换成八寸"))

        # 线上 <心智> 注入也保持时间正序与极简核验提示
        ctx = self.svc.prepare_context(
            "蓝莓芝士蛋糕后来改口成几寸",
            include_emotion=False,
            apply_session_cooldown=False,
            now=t2 + 3600.0,
        )
        ctx_text = ctx["context_text"]
        self.assertIn("明确改口按最新", ctx_text)
        self.assertIn("并列原话不擅定", ctx_text)
        self.assertLess(ctx_text.index("订六寸"), ctx_text.index("换成八寸"))


if __name__ == "__main__":
    unittest.main()
