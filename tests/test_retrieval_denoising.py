# -*- coding: utf-8 -*-
"""清漪心智检索去噪与排序调优专项单元测试（全临时库隔离，绝不触碰线上库）。

覆盖 3 项改动：
  1. 读写两头拦截系统噪音（【自己醒的】、[SCHEDULE REMINDER BATCH]、Agent 、Background subagent ）
  2. 检索排除当前窗口（session_id）的原始流水账（保留跨窗口历史事件及 belief/承诺/目标，兼容未传 session_id）
  3. 排序权重调优（压低 time 权重、抬高 lexical 与 belief 权重，确保高精准老 belief 不被近期蹭字流水账挤出前 4）
"""
from __future__ import annotations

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

import recall_scoring as rs  # noqa: E402
import retrieval_objects as ro  # noqa: E402
import self_model as sm  # noqa: E402
import worker  # noqa: E402
from mind_service import MindService  # noqa: E402


class NoiseInterceptionTests(unittest.TestCase):
    """改动 1：读写双端拦截系统/调度/子代理回报噪音。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qingyi_noise_")
        self.db_path = Path(self._tmp.name) / "mind.sqlite"
        self.svc = MindService(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_write_side_blocks_all_new_noise_prefixes(self) -> None:
        now = 1796000000.0
        noisy_inputs = [
            "【自己醒的】现在是早上九点，看看有什么待办",
            "[SCHEDULE REMINDER BATCH] 2 pending reminders for companion",
            "Agent sub_9981 finished: 已完成电脑配置调研并生成报告",
            "Background subagent worker-2 completed successfully with 0 errors",
        ]
        for idx, text in enumerate(noisy_inputs):
            res = self.svc.record_turn(
                text,
                "",
                session_id="sess-noise-write",
                turn_id=f"sess-noise-write:{idx}:{int(now)}",
                now=now + idx,
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res.get("skipped"), f"应拦截系统噪音写入: {text}")
        self.assertEqual(0, self.svc.stats()["cognition"]["event"])

    def test_read_side_filters_historical_noise_events_from_recall_and_context(self) -> None:
        now = 1796000000.0
        sc = self.svc.session_scope
        self.svc._bind_env()

        # 模拟历史上绕过新过滤规则直接入库的噪音事件
        historical_noise = [
            "【自己醒的】记得查一下烧饼夹里脊配豆浆的价格",
            "[SCHEDULE REMINDER BATCH] 烧饼夹里脊配豆浆 早餐提醒",
            "Agent researcher-1 汇报：烧饼夹里脊配豆浆 是附近最火的早餐",
            "Background subagent food-bot: 烧饼夹里脊配豆浆 任务完成",
        ]
        for idx, text in enumerate(historical_noise):
            sm.record_event(
                "private_message",
                ts=now - 60 + idx,
                session=sc,
                actor_qq=self.svc.owner_id,
                topic_qq=self.svc.self_id,
                source="dsh_chat",
                visibility="private",
                payload={"text": text, "speaker": self.svc.owner_id, "turn_id": f"sess-hist:{idx}:1"},
                dedupe=f"hist-noise-{idx}",
            )

        # 写入一条干净的历史真实对话
        self.svc.record_turn(
            "上次路过老街买过一次烧饼夹里脊配豆浆，特别香",
            "",
            session_id="sess-clean-old",
            turn_id="sess-clean-old:1:1",
            now=now - 3600,
        )

        # 1) self_model.retrieval_events 绝不返回噪音
        events = sm.retrieval_events("烧饼夹里脊配豆浆", [sc], limit=10, as_of_time=now)
        self.assertEqual(1, len(events))
        self.assertIn("上次路过老街", events[0]["text"])

        # 2) prepare_context 的 <心智> 中绝不含任何系统噪音前缀
        ctx = self.svc.prepare_context(
            "明天早上想吃烧饼夹里脊配豆浆",
            session_id="sess-current",
            now=now,
            recall_budget=4,
            include_emotion=False,
        )
        ctx_text = ctx["context_text"]
        self.assertIn("上次路过老街", ctx_text)
        for bad in ("【自己醒的】", "[SCHEDULE REMINDER BATCH]", "Agent researcher-1", "Background subagent"):
            self.assertNotIn(bad, ctx_text)


class SessionExclusionTests(unittest.TestCase):
    """改动 2：检索排除当前窗口 session_id 的原始流水账，保留跨窗口历史与 belief/承诺/目标。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qingyi_sess_")
        self.db_path = Path(self._tmp.name) / "mind.sqlite"
        self.svc = MindService(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_prepare_context_excludes_current_session_events_but_keeps_cross_session_and_beliefs(self) -> None:
        now = 1796000000.0

        # 当前窗口的新格式事件（带显式 session_id）
        self.svc.record_turn(
            "刚才我们在当前窗口聊了显卡显存温度测试",
            "嗯嗯我刚看到显卡显存温度数据",
            session_id="sess-cur",
            turn_id="sess-cur:1:1795999900",
            now=now - 100,
        )
        # 当前窗口的旧格式事件（未显式传 session_id，仅 turn_id 带 sess-cur: 前缀）
        self.svc.record_turn(
            "当前窗口旧格式也提了显卡显存风扇曲线",
            "",
            session_id=None,
            turn_id="sess-cur:2:1795999950",
            now=now - 50,
        )
        # 历史窗口事件（应被召回）
        self.svc.record_turn(
            "上个月换硅脂后显卡显存满载稳在七十度",
            "",
            session_id="sess-prev",
            turn_id="sess-prev:1:1793000000",
            now=now - 20 * 86400,
        )
        # 一条提炼 belief（绝不应被当前 session 排除）
        b_res = self.svc.commit_belief(
            "小明的显卡是 RTX 2080 Ti 11G 显存",
            quote="显卡是 RTX 2080 Ti 11G 显存",
            source_text="我的显卡是 RTX 2080 Ti 11G 显存，平时跑本地模型够用",
            now=now - 10 * 86400,
        )
        self.assertTrue(b_res["ok"])

        # 一条承诺与一条目标（绝不应被排除）
        c_res = self.svc.add_commitment(
            "周末提醒清理显卡灰尘",
            due_ts=now + 3600,
            source_text="周末提醒我清理显卡灰尘",
            now=now - 20,
        )
        g_res = self.svc.add_goal(
            "整理显卡超频笔记",
            source_text="想整理一份显卡超频笔记",
            now=now - 10,
        )
        self.assertTrue(c_res["ok"])
        self.assertTrue(g_res["ok"])

        # 带当前 session_id 检索
        ctx = self.svc.prepare_context(
            "看看显卡显存怎么样",
            session_id="sess-cur",
            now=now,
            recall_budget=4,
            attention_budget=4,
            include_emotion=False,
        )
        text = ctx["context_text"]
        self.assertNotIn("刚才我们在当前窗口聊了", text)
        self.assertNotIn("当前窗口旧格式也提了", text)
        self.assertIn("2080 Ti", text)
        self.assertIn("上个月换硅脂", text)
        self.assertIn("周末提醒清理显卡灰尘", text)
        self.assertIn("整理显卡超频笔记", text)

    def test_omitting_session_id_is_backward_compatible(self) -> None:
        now = 1796000000.0
        self.svc.record_turn(
            "独立脚本测试咖啡豆烘焙度",
            "",
            session_id="sess-only",
            turn_id="sess-only:1:1795999900",
            now=now - 30,
        )
        res = self.svc.prepare_context("咖啡豆烘焙度", now=now, include_emotion=False)
        self.assertTrue(res["ok"])
        self.assertIn("咖啡豆烘焙度", res["context_text"])

        sr = self.svc.search_memory("咖啡豆烘焙度", now=now)
        self.assertTrue(sr["ok"])
        self.assertGreaterEqual(len(sr["selected"]), 1)

    def test_worker_dispatch_forwards_session_id(self) -> None:
        now = 1796000000.0
        r_old = worker._dispatch(
            self.svc,
            "record_turn",
            {
                "user_text": "历史窗口聊过青藏高原徒步路线",
                "assistant_text": "",
                "session_id": "win-old",
                "turn_id": "win-old:1:1",
                "now": now - 86400,
            },
        )
        self.assertTrue(r_old["ok"])

        r_cur = worker._dispatch(
            self.svc,
            "record_turn",
            {
                "user_text": "当前窗口刚提了青藏高原装备清单",
                "assistant_text": "",
                "session_id": "win-cur",
                "turn_id": "win-cur:1:2",
                "now": now - 10,
            },
        )
        self.assertTrue(r_cur["ok"])

        ctx = worker._dispatch(
            self.svc,
            "prepare_context",
            {
                "user_text": "青藏高原",
                "session_id": "win-cur",
                "now": now,
                "include_emotion": False,
            },
        )
        self.assertTrue(ctx["ok"])
        self.assertIn("徒步路线", ctx["context_text"])
        self.assertNotIn("装备清单", ctx["context_text"])


class ScoringWeightTuningTests(unittest.TestCase):
    """改动 3：压低 time 权重、抬高词法精准度与 belief 权重加成。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qingyi_score_")
        self.db_path = Path(self._tmp.name) / "mind.sqlite"
        self.svc = MindService(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_weights_and_belief_boost_contract(self) -> None:
        self.assertLess(rs.WEIGHTS["time"], 1.0)
        self.assertGreater(rs.WEIGHTS["lexical"], 2.0)
        self.assertGreater(rs.BELIEF_BOOST, 0.0)

    def test_old_precise_belief_outranks_recent_common_word_chatter(self) -> None:
        now = 1796000000.0
        # 30 天前的老 belief
        b_res = self.svc.commit_belief(
            "小明早餐最爱吃烧饼夹里脊配豆浆",
            quote="早餐最爱吃烧饼夹里脊配豆浆",
            source_text="我早餐最爱吃烧饼夹里脊配豆浆，天天吃都不腻",
            occurred_at=now - 30 * 86400,
            now=now - 30 * 86400,
        )
        self.assertTrue(b_res["ok"])

        # 5 条刚聊过几分钟的跨窗口废话，只蹭到「已经」「点」等常用字
        recent_chatter = [
            "已经9点了，我准备出门办事",
            "现在已经10点半了怎么还没醒",
            "已经点了外卖到现在还没送到",
            "都快11点了怎么已经开始困了",
            "已经到点该去睡觉休息啦",
        ]
        for idx, txt in enumerate(recent_chatter):
            self.svc.record_turn(
                txt,
                "",
                session_id=f"sess-chatter-{idx}",
                turn_id=f"sess-chatter-{idx}:1:{int(now)}",
                now=now - 300 + idx * 30,
            )

        ctx = self.svc.prepare_context(
            "已经9点了，想吃烧饼夹里脊配豆浆",
            session_id="sess-now",
            now=now,
            recall_budget=4,
            include_emotion=False,
        )
        self.assertTrue(ctx["ok"])
        self.assertIn("烧饼夹里脊配豆浆", ctx["context_text"])
        # 老 belief 必须排在召回线索第一位
        self.assertTrue(ctx["recall_ids"], "应召回至少一条线索")
        self.assertTrue(
            ctx["recall_ids"][0].startswith("bel_"),
            f"高精准老 belief 应排第 1，实际顺序: {ctx['recall_ids']}",
        )

    def test_irrelevant_belief_gets_zero_boost(self) -> None:
        now = 1796000000.0
        ctx = ro.query_context(
            query_text="烧饼夹里脊配豆浆",
            recipient_scope="private:companion",
            allowed_source_scopes=["private:companion"],
            as_of_time=now,
        )
        irrelevant_belief = ro._item(
            "bel_irrel",
            "belief",
            "cognition",
            "今天天气晴朗微风",
            source_session="private:companion",
            visibility="private",
            occurred_at=now - 60,
            validity="valid",
        )
        relevant_event = ro._item(
            "event:evt_rel",
            "dialogue_event",
            "event",
            "刚才买了烧饼夹里脊配豆浆",
            source_session="private:companion",
            visibility="private",
            occurred_at=now - 10 * 86400,
            validity="valid",
        )
        s_bel = rs.score_item(irrelevant_belief, ctx)
        s_evt = rs.score_item(relevant_event, ctx)
        self.assertEqual(0.0, s_bel["match"]["belief_boost"])
        self.assertGreater(s_evt["match"]["score"], s_bel["match"]["score"])


if __name__ == "__main__":
    unittest.main()
