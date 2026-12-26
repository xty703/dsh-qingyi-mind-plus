# -*- coding: utf-8 -*-
"""mind_remember 正式信念写入成功后自动清理同会话近期重合 pending_review 草稿的单元测试。"""
from __future__ import annotations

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

from mind_service import MindService  # noqa: E402


class DraftAutoDismissTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qingyi_draft_autodismiss_")
        self.db_path = Path(self._tmp.name) / "mind.sqlite"
        self.svc = MindService(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _candidate_state(self, cid: str) -> str:
        conn = sqlite3.connect(str(self.db_path))
        try:
            row = conn.execute(
                "SELECT state FROM claim_candidate WHERE id=?",
                (cid,),
            ).fetchone()
            return str(row[0]) if row else ""
        finally:
            conn.close()

    def test_retry_within_10min_auto_dismisses_matching_pending_draft(self):
        t0 = 1796000000.0
        # 1) 第一遍漏掉修饰词「可能」，被来源门拦截留成 pending_review 草稿
        first = self.svc.commit_belief(
            "他喜欢喝冰美式咖啡",
            quote="我可能喜欢喝冰美式咖啡",
            source_text="今天聊到咖啡，他说我可能喜欢喝冰美式咖啡。",
            now=t0,
        )
        self.assertFalse(first["ok"])
        draft_id = str((first.get("projection", {}).get("object_ids") or {}).get("candidate") or "")
        self.assertTrue(draft_id)
        self.assertEqual("pending_review", self._candidate_state(draft_id))

        # 2) 10 分钟内同一会话补全修饰词重试写入成功，原草稿自动转为 dismissed
        second = self.svc.commit_belief(
            "他可能喜欢喝冰美式咖啡",
            quote="我可能喜欢喝冰美式咖啡",
            source_text="今天聊到咖啡，他说我可能喜欢喝冰美式咖啡。",
            now=t0 + 180,
        )
        self.assertTrue(second["ok"])
        self.assertEqual("dismissed", self._candidate_state(draft_id))

        # 3) 前 12 字相同但尾部补全的场景也应自动 dismiss
        t1 = t0 + 1000
        prefix_first = self.svc.commit_belief(
            "他每天早上起床后都会先泡一壶龙井绿茶喝",
            quote="我每天早上起床后可能都会先泡一壶龙井绿茶喝",
            source_text="我每天早上起床后可能都会先泡一壶龙井绿茶喝。",
            now=t1,
        )
        self.assertFalse(prefix_first["ok"])
        prefix_cid = str((prefix_first.get("projection", {}).get("object_ids") or {}).get("candidate") or "")
        self.assertEqual("pending_review", self._candidate_state(prefix_cid))

        prefix_second = self.svc.commit_belief(
            "他每天早上起床后都会先泡一壶可能偏浓的红茶并且配全麦面包",
            quote="我每天早上起床后可能都会先泡一壶龙井绿茶喝",
            source_text="我每天早上起床后可能都会先泡一壶龙井绿茶喝。",
            now=t1 + 60,
        )
        self.assertTrue(prefix_second["ok"])
        self.assertEqual("dismissed", self._candidate_state(prefix_cid))

    def test_unrelated_old_or_other_scope_pending_drafts_are_not_dismissed(self):
        t0 = 1796005000.0
        # 1) 同会话 10 分钟内但不相关主题的 pending_review 草稿
        unrelated = self.svc.commit_belief(
            "他上周去了南极看企鹅",
            quote="我上周去了南极看企鹅",
            source_text="今天在家休息。",
            now=t0 - 120,
        )
        self.assertFalse(unrelated["ok"])
        unrelated_id = str((unrelated.get("projection", {}).get("object_ids") or {}).get("candidate") or "")
        self.assertEqual("pending_review", self._candidate_state(unrelated_id))

        # 2) 同会话相似主题但已超过 10 分钟窗口的旧草稿
        expired = self.svc.commit_belief(
            "他喜欢在周末去公园跑步锻炼",
            quote="我可能喜欢在周末去公园跑步锻炼",
            source_text="我可能喜欢在周末去公园跑步锻炼。",
            now=t0 - 720,
        )
        self.assertFalse(expired["ok"])
        expired_id = str((expired.get("projection", {}).get("object_ids") or {}).get("candidate") or "")
        self.assertEqual("pending_review", self._candidate_state(expired_id))

        # 3) 不同 session_scope 的 10 分钟内相似草稿
        other_scope = self.svc.commit_belief(
            "他喜欢在周末去公园跑步",
            quote="我可能喜欢在周末去公园跑步",
            source_text="我可能喜欢在周末去公园跑步。",
            session_scope="other_session_scope",
            now=t0 - 60,
        )
        self.assertFalse(other_scope["ok"])
        other_scope_id = str((other_scope.get("projection", {}).get("object_ids") or {}).get("candidate") or "")
        self.assertEqual("pending_review", self._candidate_state(other_scope_id))

        # 当前会话写入正式信念成功
        committed = self.svc.commit_belief(
            "他可能喜欢在周末去公园跑步锻炼",
            quote="我可能喜欢在周末去公园跑步锻炼",
            source_text="我可能喜欢在周末去公园跑步锻炼。",
            now=t0,
        )
        self.assertTrue(committed["ok"])

        # 三条草稿均不应被误销
        self.assertEqual("pending_review", self._candidate_state(unrelated_id))
        self.assertEqual("pending_review", self._candidate_state(expired_id))
        self.assertEqual("pending_review", self._candidate_state(other_scope_id))


if __name__ == "__main__":
    unittest.main(verbosity=2)
