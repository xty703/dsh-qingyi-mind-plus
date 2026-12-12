# -*- coding: utf-8 -*-
"""高推理代码体检修复项回归测试（全临时库隔离，兼容纯词法零依赖与完整向量两种模式）。

覆盖：
  - P0-3：正常英文对话与纯英文 Belief 不再被误杀；仅显式开启 QINGYI_FILTER_EN_BRIDGE_NOISE=1 才启用英文启发式过滤
  - P0-4 / P0-7：worker.py 支持 --once - 通过 stdin 接收超长 UTF-8/emoji 负载；sys.stdout 隔离防止内部 print 污染 NDJSON 协议流
  - P0-5：vector_index._upsert_rows 同批重复 doc_key 去重，不抛 IndexError 且矩阵与索引长度一致
  - P0-6：self_model 传纯数字 UID/QQ 前置 person_id 不死锁，schema 缓存生效且纯读走只读连接
  - P0-8：vector_index._ensure_runtime_deps 缓存缺包失败态，避免每轮重复 import
  - P1-1 / P1-2 / P1-4：单库默认不恒报 degraded；claim_conflicts & emotion_revision 接入 MIND_DB_PATH；统一噪音前缀表与扩展变量
"""
from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PLUGIN_DIR = Path(__file__).resolve().parent.parent
ENGINE_DIR = PLUGIN_DIR / "engine"
CORE_DIR = ENGINE_DIR / "qingyi_core"
WORKER_PATH = ENGINE_DIR / "worker.py"

for _p in (str(ENGINE_DIR), str(CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import claim_conflicts as cc  # noqa: E402
import emotion_revision as er  # noqa: E402
import memory_runtime as mr  # noqa: E402
import self_model as sm  # noqa: E402
import text_tokens as tt  # noqa: E402
import vector_index as vi  # noqa: E402
from mind_service import MindService, is_internal_assistant_noise, is_synthetic_user_shell  # noqa: E402


class EnglishDialogueAndBeliefTests(unittest.TestCase):
    """P0-3：英文对话与英文 Belief 默认不被误杀。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qingyi_en_")
        self.db_path = Path(self._tmp.name) / "mind.sqlite"
        self._old_flag = os.environ.get("QINGYI_FILTER_EN_BRIDGE_NOISE")
        os.environ.pop("QINGYI_FILTER_EN_BRIDGE_NOISE", None)
        self.svc = MindService(self.db_path)

    def tearDown(self) -> None:
        if self._old_flag is None:
            os.environ.pop("QINGYI_FILTER_EN_BRIDGE_NOISE", None)
        else:
            os.environ["QINGYI_FILTER_EN_BRIDGE_NOISE"] = self._old_flag
        vi._INDICES.pop(str(self.db_path.resolve()), None)
        self._tmp.cleanup()

    def test_english_assistant_reply_recorded_by_default_and_explicit_shells_blocked(self) -> None:
        en_reply = (
            "The plugin system analysis is complete. "
            "Your runtime configuration looks healthy and ready for deployment!"
        )
        self.assertFalse(is_internal_assistant_noise(en_reply))
        self.assertFalse(vi._is_noise_chat_text(en_reply, "assistant"))

        # 明确内部壳仍被拦截
        self.assertTrue(is_internal_assistant_noise("[agy] internal debug heartbeat"))
        self.assertTrue(is_internal_assistant_noise("【事实表静默收尾】已完成"))

        # 正常英文问答可落账并可检回
        now = 1796000000.0
        rec = self.svc.record_turn(
            "Can you verify the deployment architecture and latency budget?",
            en_reply,
            session_id="sess-en-1",
            turn_id="sess-en-1:1:1",
            now=now - 100,
        )
        self.assertTrue(rec["ok"])
        self.assertFalse(rec.get("skipped"))
        self.assertEqual(2, self.svc.stats()["cognition"]["event"])

        # 显式开启开关后，英文桥接状态启发式才生效
        os.environ["QINGYI_FILTER_EN_BRIDGE_NOISE"] = "1"
        self.assertTrue(is_internal_assistant_noise(en_reply))
        self.assertTrue(vi._is_noise_chat_text(en_reply, "assistant"))

    def test_english_belief_survives_even_when_en_bridge_filter_enabled(self) -> None:
        now = 1796000000.0
        en_belief = (
            "The user prefers local SQLite storage with zero external API latency. "
            "The system architecture must stay strictly offline-capable."
        )
        res = self.svc.commit_belief(
            en_belief,
            quote=en_belief,
            source_text=en_belief,
            now=now - 50,
        )
        self.assertTrue(res["ok"])

        os.environ["QINGYI_FILTER_EN_BRIDGE_NOISE"] = "1"
        got = self.svc.search_memory("offline SQLite storage architecture", budget=4, now=now)
        self.assertTrue(got["ok"])
        joined = "\n".join(x["text"] for x in got["selected"])
        self.assertIn("SQLite", joined)


class WorkerStdinAndStdoutIsolationTests(unittest.TestCase):
    """P0-4 & P0-7：--once - 支持超长 UTF-8 stdin；内部 print 不污染 stdout NDJSON。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qingyi_worker_")
        self.db_path = Path(self._tmp.name) / "mind.sqlite"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_worker_once_stdin_handles_large_utf8_payload(self) -> None:
        long_text = ("长文本压力测试🚀✨ " + ("alpha beta gamma " * 40)) * 30  # > 20KB
        payload = json.dumps(
            {
                "id": "once_large",
                "op": "prepare_context",
                "params": {
                    "user_text": long_text,
                    "session_scope": "private:default",
                    "session_id": "sess-large",
                },
            },
            ensure_ascii=False,
        )
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["QINGYI_VECTOR_ENABLED"] = "0"
        proc = subprocess.run(
            [sys.executable, "-u", str(WORKER_PATH), "--db", str(self.db_path), "--once", "-"],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=15,
            check=False,
        )
        self.assertEqual(0, proc.returncode, f"stderr={proc.stderr}")
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        self.assertEqual(1, len(lines), f"stdout 应只有 1 行纯净 NDJSON，实际: {proc.stdout!r}")
        obj = json.loads(lines[0])
        self.assertEqual("once_large", obj["id"])
        self.assertTrue(obj["ok"])
        self.assertTrue(obj["result"]["ok"])

    def test_worker_stdout_isolated_from_internal_prints(self) -> None:
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["QINGYI_VECTOR_ENABLED"] = "0"
        # 启动常驻 worker，在服务端触发一条正常请求 + shutdown，确认 stdout 每行均是严格 JSON
        reqs = (
            json.dumps({"id": "r1", "op": "ping", "params": {}}, ensure_ascii=False)
            + "\n"
            + json.dumps({"id": "r2", "op": "stats", "params": {}}, ensure_ascii=False)
            + "\n"
            + json.dumps({"id": "bye", "op": "shutdown", "params": {}}, ensure_ascii=False)
            + "\n"
        )
        proc = subprocess.run(
            [sys.executable, "-u", str(WORKER_PATH), "--db", str(self.db_path)],
            input=reqs,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=15,
            check=False,
        )
        self.assertEqual(0, proc.returncode, f"stderr={proc.stderr}")
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        self.assertEqual(4, len(lines), f"期望 handshake + 3 响应行，实际: {lines!r}")
        parsed = [json.loads(ln) for ln in lines]
        self.assertTrue(parsed[0].get("ready"))
        self.assertEqual("r1", parsed[1]["id"])
        self.assertEqual("r2", parsed[2]["id"])
        self.assertEqual("bye", parsed[3]["id"])


class VectorUpsertAndDepsCacheTests(unittest.TestCase):
    """P0-5 & P0-8：_upsert_rows 同批重复 doc_key 去重，以及缺包失败态缓存。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qingyi_vfix_")
        self.db_path = Path(self._tmp.name) / "mind.sqlite"

    def tearDown(self) -> None:
        vi._INDICES.pop(str(self.db_path.resolve()), None)
        vi.reset_runtime_deps_cache()
        self._tmp.cleanup()

    def test_upsert_rows_deduplicates_duplicate_new_doc_keys_without_index_error(self) -> None:
        try:
            np, _ = vi._ensure_runtime_deps()
        except Exception as exc:
            self.skipTest(f"optional numpy/onnxruntime not installed: {exc}")

        class _FakeEncoder:
            dim = 4

            def encode(self, texts, batch_size=32, max_length=384):
                rows = []
                for i, _ in enumerate(texts):
                    v = np.zeros(self.dim, dtype=np.float32)
                    v[i % self.dim] = 1.0
                    rows.append(v)
                return np.vstack(rows).astype(np.float32)

        idx = vi.VectorIndex(self.db_path)
        idx._dim = 4
        idx._doc_keys = ["existing:1"]
        idx._key_to_idx = {"existing:1": 0}
        idx._item_types = ["belief"]
        idx._ref_ids = [["bel_0"]]
        idx._ts_arr = np.asarray([100.0], dtype=np.float64)
        idx._mat = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

        dup_items = [
            {
                "doc_key": "bel:dup_key",
                "item_type": "belief",
                "ref_ids": ["bel_1"],
                "ts": 200.0,
                "content_hash": "hash_first",
                "text": "first version",
            },
            {
                "doc_key": "bel:dup_key",
                "item_type": "belief",
                "ref_ids": ["bel_1_v2"],
                "ts": 300.0,
                "content_hash": "hash_second",
                "text": "second version",
            },
        ]
        with mock.patch.object(vi, "_ensure_runtime_deps", return_value=(np, None)), mock.patch.object(
            vi, "get_encoder", return_value=_FakeEncoder()
        ):
            written = idx._upsert_rows(dup_items)

        self.assertEqual(1, written)
        self.assertEqual(2, len(idx._doc_keys))
        self.assertEqual(2, idx._mat.shape[0])
        self.assertEqual(2, len(idx._ts_arr))
        self.assertEqual(["bel_1_v2"], idx._ref_ids[1])
        self.assertEqual(300.0, float(idx._ts_arr[1]))

    def test_ensure_runtime_deps_caches_import_failure(self) -> None:
        vi.reset_runtime_deps_cache()
        real_import = builtins.__import__
        import_attempts = 0

        def _failing_import(name, *args, **kwargs):
            nonlocal import_attempts
            if name in ("numpy", "onnxruntime"):
                import_attempts += 1
                raise ImportError(f"simulated missing {name}")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=_failing_import):
            with self.assertRaises(ImportError):
                vi._ensure_runtime_deps()
            first_attempts = import_attempts
            self.assertEqual(1, first_attempts)
            self.assertIs(vi._DEPS_READY, False)
            # 第二次调用应直接复用缓存失败态，不再重复尝试 import
            with self.assertRaises(ImportError):
                vi._ensure_runtime_deps()
            self.assertEqual(first_attempts, import_attempts)


class SelfModelAndP1CleanupTests(unittest.TestCase):
    """P0-6 / P1-1 / P1-2 / P1-4 综合回归验证。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qingyi_p1_")
        self.db_path = Path(self._tmp.name) / "mind.sqlite"
        self._old_extra = os.environ.get("QINGYI_EXTRA_NOISE_PREFIXES")
        self.svc = MindService(self.db_path)

    def tearDown(self) -> None:
        if self._old_extra is None:
            os.environ.pop("QINGYI_EXTRA_NOISE_PREFIXES", None)
        else:
            os.environ["QINGYI_EXTRA_NOISE_PREFIXES"] = self._old_extra
        vi._INDICES.pop(str(self.db_path.resolve()), None)
        self._tmp.cleanup()

    def test_numeric_qq_writes_without_nested_lock_and_ro_reads_cleanly(self) -> None:
        self.svc._bind_env()
        now = 1796000000.0
        eid = sm.record_event(
            "private_message",
            ts=now,
            session="private:default",
            actor_qq="123456789",
            topic_qq="987654321",
            source="test",
            payload={"text": "测试纯数字 UID 写入"},
            dedupe="num-qq-evt-1",
        )
        self.assertTrue(eid.startswith("evt_"))
        bid = sm.add_belief("测试纯数字主体信念", subject_qq="123456789", evidence=[eid], ts=now)
        self.assertTrue(bid.startswith("bel_"))
        cid = sm.add_commitment("123456789", "按时同步配置", ts=now)
        self.assertTrue(cid.startswith("cmt_"))
        gid = sm.add_goal("完成单元测试", owner_qq="987654321", ts=now)
        self.assertTrue(gid.startswith("gol_"))
        aid = sm.record_action("reply", target_qq="123456789", topic_qq="987654321", text="收到", ts=now)
        self.assertTrue(aid.startswith("act_"))
        self.assertIsNotNone(sm.explain_belief(bid))
        self.assertEqual([], sm.belief_spans(bid))

    def test_single_store_search_is_not_degraded_and_mind_db_path_wired(self) -> None:
        now = 1796000000.0
        self.svc.commit_belief(
            "用户喜欢在周六下午喝手冲耶加雪菲咖啡",
            quote="周六下午喝手冲耶加雪菲咖啡",
            source_text="我喜欢在周六下午喝手冲耶加雪菲咖啡",
            now=now - 100,
        )
        res = self.svc.search_memory("手冲耶加雪菲咖啡", budget=4, now=now)
        self.assertTrue(res["ok"])
        self.assertNotEqual("degraded", res["status"])
        ctx = mr.context_for(self.svc.session_scope, "手冲耶加雪菲咖啡", speaker_id=self.svc.owner_id, now=now, budget=4)
        raw_recall = mr.recall(ctx, candidate_budget=80, max_expanded=2, allow_abstain=False)
        self.assertNotEqual("degraded", raw_recall["status"])
        self.assertEqual([], raw_recall["degradation"])

        # P1-2：claim_conflicts 和 emotion_revision 均接通 MIND_DB_PATH
        self.assertEqual(str(self.db_path.resolve()), cc._cognition_path())
        self.assertEqual(str(self.db_path.resolve()), er._cognition_path())
        cands = cc.read_all_candidates()
        self.assertGreaterEqual(len(cands), 1)

    def test_unified_noise_prefixes_and_extra_env_injection(self) -> None:
        # 原来漂移漏掉的【后台事实表巡检】现在三端一致拦截
        sample = "【后台事实表巡检】检查今日新增记录"
        self.assertTrue(is_synthetic_user_shell(sample))
        self.assertTrue(sm._is_synthetic_noise_text(sample))
        self.assertTrue(vi._is_noise_chat_text(sample, "owner"))

        # 自定义 QINGYI_EXTRA_NOISE_PREFIXES 动态生效
        custom = "【自定义巡检心跳】健康检查正常"
        self.assertFalse(tt.is_synthetic_noise_text(custom))
        os.environ["QINGYI_EXTRA_NOISE_PREFIXES"] = "【自定义巡检心跳】"
        self.assertTrue(is_synthetic_user_shell(custom))
        self.assertTrue(sm._is_synthetic_noise_text(custom))
        self.assertTrue(vi._is_noise_chat_text(custom, "owner"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
