# -*- coding: utf-8 -*-
"""清漪第二波精准检索与防刷屏升级专项单元测试（全临时库隔离，绝不触碰线上库）。

覆盖 4 大改造：
  1. 查询去壳与核心实体聚焦（词法 + 向量，治撞句式霸榜）
  2. 单次检索同场次（60 分钟内）/ 重叠滑窗 / 高相似度去重及不足 top_k 兜底放宽
  3. 灵枢式同会话防刷屏冷却（同 session 最多自动注入 2 次、短冷却 2 轮、显式 recall 不受限、承诺/情绪不受影响）
  4. 新增系统噪音（小脑瞄屏/状态判断/机器壳/CURRENT REQUEST/闹钟系统提示/纯回执）与当前会话过滤
"""
from __future__ import annotations

import os
import sqlite3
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
import self_model as sm  # noqa: E402
import text_tokens as tt  # noqa: E402
import vector_index as vi  # noqa: E402
import worker  # noqa: E402
from mind_service import MindService, _clean_clue_text, is_synthetic_user_shell  # noqa: E402


class QueryDeframeAndFocusTests(unittest.TestCase):
    """改造 1：查询去壳与核心实体聚焦。"""

    def test_deframe_and_focus_strips_leading_na_and_meta_shells(self) -> None:
        self.assertEqual("最喜欢哪款手游", tt.deframe_query("那你还记得我最喜欢哪款手游吗"))
        self.assertEqual("最喜欢 手游", tt.focus_query("那你还记得我最喜欢哪款手游吗"))

        self.assertEqual("特别想看的那个电影", tt.deframe_query("那你还记得你之前特别想看的那个电影吗"))
        self.assertEqual("特别想看的 电影", tt.focus_query("那你还记得你之前特别想看的那个电影吗"))

        self.assertEqual("玩儿哪个手游 帮我查攻略", tt.deframe_query("你还记得我前段时间玩儿哪个手游，让你帮我查攻略吗"))
        self.assertEqual("玩儿 手游 帮我查攻略", tt.focus_query("你还记得我前段时间玩儿哪个手游，让你帮我查攻略吗"))

        # 非回忆外壳句原样保留语义
        self.assertEqual("那台玩 3A 会过热黑屏的老家伙", tt.deframe_query("那台玩 3A 会过热黑屏的老家伙"))

    def test_weighted_query_terms_prioritize_topic_entities_over_shells(self) -> None:
        w1 = tt.query_terms_weighted("那你还记得我最喜欢哪款手游吗")
        self.assertIn("手游", w1)
        for bad in ("那你", "你还", "还记", "记得", "哪款", "最喜", "游吗"):
            self.assertNotIn(bad, w1)
        if "喜欢" in w1:
            self.assertGreater(w1["手游"], w1["喜欢"])

        w2 = tt.query_terms_weighted("那你还记得你之前特别想看的那个电影吗")
        self.assertIn("电影", w2)
        for bad in ("那你", "你还", "记得", "之前", "那个", "特别", "影吗"):
            self.assertNotIn(bad, w2)
        if "想看" in w2:
            self.assertGreater(w2["电影"], w2["想看"])

        # 核心词列表把主题实体排在最前
        cores = tt.query_core_terms("那你还记得我最喜欢哪款手游吗")
        self.assertEqual("手游", cores[0])

    def test_lexical_scoring_rewards_entity_over_meta_shell_match(self) -> None:
        now = 1796000000.0
        ctx = {
            "query_text": "那你还记得我最喜欢哪款手游吗",
            "as_of_time": now,
            "recipient_scope": "private:companion",
            "allowed_source_scopes": ["private:companion"],
        }
        shell_decoy = {
            "object_id": "event:evt_decoy",
            "object_kind": "dialogue_event",
            "restatement": "你还记得我最喜欢哪个选手吗？我最喜欢的选手是 Chovy",
            "source_session": "private:companion",
            "occurred_at": now - 100,
            "evidence_spans": [],
            "match": {},
        }
        true_target = {
            "object_id": "event:evt_real",
            "object_kind": "dialogue_event",
            "restatement": "平时玩手游我最喜欢崩铁，回合制剧情特别好",
            "source_session": "private:companion",
            "occurred_at": now - 86400 * 10,
            "evidence_spans": [],
            "match": {},
        }
        s_decoy = rs.score_item(shell_decoy, ctx)
        s_real = rs.score_item(true_target, ctx)
        self.assertGreater(s_real["match"]["score_parts"]["lexical"], s_decoy["match"]["score_parts"]["lexical"])
        self.assertGreater(s_real["match"]["score"], s_decoy["match"]["score"])


class DiversityAndEpisodeDedupTests(unittest.TestCase):
    """改造 2：单次检索的同场次（60 分钟内）/ 重叠滑窗 / 高相似度去重及兜底放宽。"""

    def test_same_episode_60min_dedup_keeps_one_and_promotes_other_sessions(self) -> None:
        base_ts = 1796000000.0
        # 3 条都在 11-13 同一场 20 分钟内，第 4、5 条来自不同日期
        items = [
            {
                "object_id": "vwin:cw:e1:e2",
                "object_kind": "chat_window",
                "restatement": "重启好了，你还记得我最喜欢哪个选手吗",
                "source_session": "private:companion",
                "occurred_at": base_ts - 1000,
                "root_source_ids": ["e1", "e2"],
                "match": {"score": 0.9},
            },
            {
                "object_id": "vwin:cw:e3:e4",
                "object_kind": "chat_window",
                "restatement": "我最喜欢的选手是谁？Chovy 呀",
                "source_session": "private:companion",
                "occurred_at": base_ts - 1500,
                "root_source_ids": ["e3", "e4"],
                "match": {"score": 0.88},
            },
            {
                "object_id": "vwin:cw:e5:e6",
                "object_kind": "chat_window",
                "restatement": "再测一句你还记得我最喜欢哪个选手吗",
                "source_session": "private:companion",
                "occurred_at": base_ts - 2200,
                "root_source_ids": ["e5", "e6"],
                "match": {"score": 0.85},
            },
            {
                "object_id": "vwin:cw:e10:e11",
                "object_kind": "chat_window",
                "restatement": "我还特别喜欢崩铁，黄泉版本入坑剧情超顶",
                "source_session": "private:companion",
                "occurred_at": base_ts - 86400 * 5,
                "root_source_ids": ["e10", "e11"],
                "match": {"score": 0.80},
            },
            {
                "object_id": "vwin:cw:e20:e21",
                "object_kind": "chat_window",
                "restatement": "晚上去吃了铜锅涮肉配麻酱小料",
                "source_session": "private:companion",
                "occurred_at": base_ts - 86400 * 10,
                "root_source_ids": ["e20", "e21"],
                "match": {"score": 0.75},
            },
        ]
        got = rs.dedup_diverse_items(items, budget=3, window_seconds=3600.0)
        ids = [x["object_id"] for x in got]
        self.assertEqual(["vwin:cw:e1:e2", "vwin:cw:e10:e11", "vwin:cw:e20:e21"], ids)

    def test_dedup_relaxes_when_unique_episodes_fewer_than_budget(self) -> None:
        base_ts = 1796000000.0
        # 只有同一场次 3 个互不重叠滑窗，要求 budget=3 时应兜底补齐而非只返回 1 条
        items = [
            {
                "object_id": f"vwin:cw:a{i}:b{i}",
                "object_kind": "chat_window",
                "restatement": f"同一场里聊到的第 {i} 个完全不同的细节话题 {i * 111}",
                "source_session": "private:companion",
                "occurred_at": base_ts - i * 300,
                "root_source_ids": [f"a{i}", f"b{i}"],
                "match": {"score": 0.9 - i * 0.05},
            }
            for i in range(3)
        ]
        got = rs.dedup_diverse_items(items, budget=3, window_seconds=3600.0)
        self.assertEqual(3, len(got))

    def test_dedup_blocks_overlapping_sliding_windows_and_near_duplicate_text(self) -> None:
        base_ts = 1796000000.0
        items = [
            {
                "object_id": "vwin:cw:e1:e2",
                "object_kind": "chat_window",
                "restatement": "他最喜欢吃北京南锣鼓巷的炸灌肠配蒜汁",
                "source_session": "private:companion",
                "occurred_at": base_ts - 10000,
                "root_source_ids": ["e1", "e2"],
                "match": {"score": 0.9},
            },
            # 共享 e2 的重叠滑窗：绝不能同时留用
            {
                "object_id": "vwin:cw:e2:e3",
                "object_kind": "chat_window",
                "restatement": "另外他还聊了豆汁儿和焦圈",
                "source_session": "private:companion",
                "occurred_at": base_ts - 9000,
                "root_source_ids": ["e2", "e3"],
                "match": {"score": 0.85},
            },
            # 跨天但内容几乎完全重复的句子：文本相似度高应去重
            {
                "object_id": "vwin:cw:e90:e91",
                "object_kind": "chat_window",
                "restatement": "他最喜欢吃北京南锣鼓巷的炸灌肠配蒜汁儿",
                "source_session": "private:companion",
                "occurred_at": base_ts - 86400 * 3,
                "root_source_ids": ["e90", "e91"],
                "match": {"score": 0.82},
            },
            {
                "object_id": "vwin:cw:e100:e101",
                "object_kind": "chat_window",
                "restatement": "周末去颐和园划船看晚霞特别舒服",
                "source_session": "private:companion",
                "occurred_at": base_ts - 86400 * 7,
                "root_source_ids": ["e100", "e101"],
                "match": {"score": 0.70},
            },
        ]
        got = rs.dedup_diverse_items(items, budget=2, window_seconds=3600.0)
        self.assertEqual(["vwin:cw:e1:e2", "vwin:cw:e100:e101"], [x["object_id"] for x in got])


class SessionAntiRepeatCooldownTests(unittest.TestCase):
    """改造 3：灵枢式同会话防刷屏冷却 & 显式查账不受限。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qingyi_cool_")
        self.db_path = Path(self._tmp.name) / "mind.sqlite"
        self._old_enabled = os.environ.get("QINGYI_VECTOR_ENABLED")
        os.environ["QINGYI_VECTOR_ENABLED"] = "0"  # 纯词法确定性验证冷却逻辑，也更快
        self.svc = MindService(self.db_path)

    def tearDown(self) -> None:
        if self._old_enabled is None:
            os.environ.pop("QINGYI_VECTOR_ENABLED", None)
        else:
            os.environ["QINGYI_VECTOR_ENABLED"] = self._old_enabled
        vi._INDICES.pop(str(self.db_path.resolve()), None)
        self._tmp.cleanup()

    def test_cooldown_max_two_injections_and_explicit_recall_unrestricted(self) -> None:
        now = 1796000000.0
        # 写入 3 条跨天但同主题（咖啡豆）的历史信念 + 1 条未完成承诺
        b_ids = []
        facts = [
            ("他平时手冲咖啡豆偏爱浅烘耶加雪菲花香风味", now - 86400 * 10),
            ("他买过一款巴拿马瑰夏咖啡豆当周末奖励", now - 86400 * 6),
            ("他提醒磨咖啡豆时刻度不要调太细免得过萃发苦", now - 86400 * 3),
        ]
        for prop, ts in facts:
            r = self.svc.commit_belief(prop, quote=prop, source_text=prop, occurred_at=ts, now=ts)
            self.assertTrue(r["ok"])
            b_ids.append(r["projection"]["object_ids"]["belief"])

        c_res = self.svc.add_commitment("周末提醒买新滤纸冲咖啡", due_ts=now + 7200, now=now - 60)
        self.assertTrue(c_res["ok"])
        cmt_id = c_res["projection"]["object_ids"]["commitment"]

        sid = "sess-anti-repeat-1"
        q = "咖啡豆风味刻度"

        # 第 1 轮（recall_budget=1）：注入第 1 名条目 A，且承诺正常注入
        r1 = self.svc.prepare_context(q, session_id=sid, now=now, recall_budget=1, attention_budget=4, include_emotion=False)
        self.assertEqual(1, r1["recall_count"])
        id_t1 = r1["recall_ids"][0]
        self.assertIn(cmt_id, r1["context_text"])

        # 第 2 轮：A 处于短冷却（2 轮内），应让出坑位给条目 B！且承诺依然可靠注入
        r2 = self.svc.prepare_context(q, session_id=sid, now=now + 10, recall_budget=1, attention_budget=4, include_emotion=False)
        self.assertEqual(1, r2["recall_count"])
        id_t2 = r2["recall_ids"][0]
        self.assertNotEqual(id_t1, id_t2)
        self.assertIn(cmt_id, r2["context_text"])

        # 第 3 轮：A、B 均在冷却期，应让位给条目 C！
        r3 = self.svc.prepare_context(q, session_id=sid, now=now + 20, recall_budget=1, attention_budget=4, include_emotion=False)
        self.assertEqual(1, r3["recall_count"])
        id_t3 = r3["recall_ids"][0]
        self.assertNotIn(id_t3, (id_t1, id_t2))

        # 第 4 轮：距第 1 轮已过 3 轮（> 2 轮冷却），A 允许第 2 次注入！
        r4 = self.svc.prepare_context(q, session_id=sid, now=now + 30, recall_budget=1, attention_budget=4, include_emotion=False)
        self.assertEqual(1, r4["recall_count"])
        self.assertEqual(id_t1, r4["recall_ids"][0])

        # 再推进至全部 3 条 belief 都已注入满 2 次（最多再跑 6 轮）
        for step in range(5, 11):
            self.svc.prepare_context(q, session_id=sid, now=now + step * 10, recall_budget=1, attention_budget=4, include_emotion=False)

        # 第 11 轮：3 条 belief 都已达 2 次上限，绝不再自动刷屏，但【记着的事】承诺必须仍在！
        r_after = self.svc.prepare_context(q, session_id=sid, now=now + 120, recall_budget=4, attention_budget=4, include_emotion=False)
        for bid in b_ids:
            self.assertNotIn(bid, r_after["recall_ids"], f"已注满 2 次的 {bid} 不应在当前会话继续刷屏")
        self.assertIn(cmt_id, r_after["context_text"])

        # 关键验证 1：显式 mind_recall（apply_session_cooldown=False）必须完整查出全部 3 条 belief，不受限制！
        r_exp = worker._dispatch(
            self.svc,
            "prepare_context",
            {
                "user_text": q,
                "session_id": sid,
                "now": now + 130,
                "recall_budget": 4,
                "attention_budget": 4,
                "include_emotion": False,
                "apply_session_cooldown": False,
            },
        )
        self.assertGreaterEqual(r_exp["recall_count"], 3)
        for bid in b_ids:
            self.assertIn(bid, r_exp["recall_ids"])

        # 关键验证 2：显式 search_memory 同样不受限制！
        sr = self.svc.search_memory(q, exclude_session_id=sid, budget=4, now=now + 135)
        self.assertGreaterEqual(len(sr["selected"]), 3)

        # 关键验证 3：切换到新 session_id，冷却独立，重新可以自动注入！
        r_new = self.svc.prepare_context(q, session_id="sess-brand-new", now=now + 140, recall_budget=4, include_emotion=False)
        self.assertGreaterEqual(r_new["recall_count"], 3)
        for bid in b_ids:
            self.assertIn(bid, r_new["recall_ids"])


class ExtendedNoiseFilteringTests(unittest.TestCase):
    """改造 4：系统噪音全面拦截、展示剥壳、vectors.sqlite 噪音清理不动 mind.sqlite。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qingyi_noise2_")
        self.db_path = Path(self._tmp.name) / "mind.sqlite"
        self._old_enabled = os.environ.get("QINGYI_VECTOR_ENABLED")
        os.environ["QINGYI_VECTOR_ENABLED"] = "1"
        self.svc = MindService(self.db_path)

    def tearDown(self) -> None:
        if self._old_enabled is None:
            os.environ.pop("QINGYI_VECTOR_ENABLED", None)
        else:
            os.environ["QINGYI_VECTOR_ENABLED"] = self._old_enabled
        vi._INDICES.pop(str(self.db_path.resolve()), None)
        self._tmp.cleanup()

    def test_new_system_noise_patterns_blocked_everywhere(self) -> None:
        now = 1796000000.0
        bad_texts = [
            "【自己醒的】现在是 05:57，检查一下屏幕",
            "【小脑刚瞄了一眼电脑屏幕】他在看浏览器窗口",
            "【状态判断：空闲】当前未活跃",
            "（这台机器只把正文里 [QQ]…[/QQ] 发出去，块外他看不见）",
            "[CURRENT REQUEST] analyze latency metrics",
            "【定时提醒】晚上十点写日记",
            "【闹钟提醒】早上八点起床",
            "Timer fired: daily check",
            "两条已发出（100000001 / 100000002）。",
        ]
        for idx, txt in enumerate(bad_texts):
            self.assertTrue(is_synthetic_user_shell(txt), f"mind_service 应拦截: {txt}")
            self.assertTrue(sm._is_synthetic_noise_text(txt), f"self_model 应拦截: {txt}")
            self.assertTrue(vi._is_noise_chat_text(txt, "owner"), f"vector_index 应拦截: {txt}")
            res = self.svc.record_turn(txt, "", session_id="sess-n", turn_id=f"sess-n:{idx}:1", now=now + idx)
            self.assertTrue(res.get("skipped"), f"record_turn 应拦截写入: {txt}")

        # 展示清洗能剥离残留的机器壳与前导回执
        dirty = "两条已发出（111 / 222）。（这台机器只把正文里 [QQ]…[/QQ] 发出去）今晚吃酸菜鱼！"
        cleaned = _clean_clue_text(dirty)
        self.assertEqual("今晚吃酸菜鱼！", cleaned)

    def test_prune_noise_vectors_cleans_vec_db_without_touching_mind_db(self) -> None:
        model_dir = vi.resolve_model_dir()
        has_onnx = (model_dir / "onnx" / "model_quantized.onnx").is_file() or (model_dir / "model_quantized.onnx").is_file()
        if not (has_onnx and (model_dir / "vocab.txt").is_file()):
            self.skipTest(f"optional local ONNX model not found in {model_dir}")
        try:
            vi._ensure_runtime_deps()
        except Exception as exc:
            self.skipTest(f"optional onnxruntime/numpy not installed: {exc}")
        now = 1796000000.0
        # 写入一条正常对话 + 手工在 mind.sqlite 注入一条历史噪音并强行插入 vectors.sqlite
        self.svc.record_turn(
            "周末想去吃酸菜鱼配米饭",
            "太香啦我也想吃酸菜鱼！",
            session_id="sess-ok",
            turn_id="sess-ok:1:1",
            now=now - 1000,
        )
        self.svc._bind_env()
        noise_eid = sm.record_event(
            "private_message",
            ts=now - 500,
            session=self.svc.session_scope,
            actor_qq=self.svc.owner_id,
            topic_qq=self.svc.self_id,
            source="dsh_chat",
            visibility="private",
            payload={"text": "【小脑刚瞄了一眼电脑屏幕】正在吃酸菜鱼", "speaker": self.svc.owner_id},
            dedupe="noise-vec-test-1",
        )
        idx = vi.get_index(self.db_path)
        idx._upsert_rows(
            [
                {
                    "doc_key": f"cw:{noise_eid}:{noise_eid}",
                    "item_type": "chat_window",
                    "ref_ids": [noise_eid],
                    "ts": now - 500,
                    "content_hash": "deadbeef12345678",
                    "text": "【小脑刚瞄了一眼电脑屏幕】正在吃酸菜鱼",
                }
            ]
        )

        st_before = os.stat(self.db_path)
        rep = idx.prune_noise_vectors()
        st_after = os.stat(self.db_path)

        self.assertTrue(rep["ok"])
        self.assertEqual(1, rep["removed"])
        # mind.sqlite 绝未被修改
        self.assertEqual(st_before.st_size, st_after.st_size)
        self.assertEqual(st_before.st_mtime_ns, st_after.st_mtime_ns)
        # vectors.sqlite 里噪音窗已被删，正常窗仍在
        vconn = sqlite3.connect(idx.vec_db_path)
        try:
            keys = [r[0] for r in vconn.execute("SELECT doc_key FROM vec_items").fetchall()]
        finally:
            vconn.close()
        self.assertNotIn(f"cw:{noise_eid}:{noise_eid}", keys)
        self.assertGreaterEqual(len(keys), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
