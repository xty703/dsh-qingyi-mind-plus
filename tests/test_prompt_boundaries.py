"""Prompt-only boundaries, using an isolated store for every test."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from mind_service import MindService
from vector_index import _format_window_for_recall


class PromptBoundaryTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory(dir=ROOT))
        self.enterContext(patch.dict(os.environ, QINGYI_VECTOR_ENABLED="0"))
        self.svc = MindService(Path(tmp) / "mind.sqlite")

    def clue(self, query, **kwargs):
        result = self.svc.prepare_context(
            query, include_emotion=False, apply_session_cooldown=False, **kwargs
        )
        lines = result["context_text"].splitlines()
        self.assertIn("【相关记忆线索】", lines)
        return lines[lines.index("【相关记忆线索】") + 1]

    def test_dialogue_cuts_at_clause_and_closes_the_excerpt(self):
        first = "樱桃蛋糕很好吃"
        self.svc.record_turn(first + "，" + "后来又去逛了很久" * 25)
        self.assertEqual("- [记过] " + first + "（后文未载）", self.clue("樱桃蛋糕"))

    def test_overall_budget_closes_even_an_unbroken_phrase(self):
        self.svc.record_turn("月光海岸" + "浪" * 100)
        line = self.clue("月光海岸", max_chars=56)
        self.assertTrue(line.endswith("（后文未载）"), line)
        self.assertNotIn("…", line)
        self.assertLessEqual(len("【相关记忆线索】\n" + line), 56)

    def test_vector_window_closes_individual_speakers_at_whitespace(self):
        window = _format_window_for_recall([
            {"speaker": "owner", "text": "bring some cherries " + "x" * 150},
            {"speaker": "ali", "text": "好呀！"},
        ])
        self.assertEqual("用户：bring some cherries（后文未载） / 助手：好呀！", window)

    def test_second_cut_does_not_leave_only_a_window_timestamp(self):
        window = _format_window_for_recall([
            {"ts": 1796000000, "speaker": "owner", "text": "海边散步" + "浪" * 240},
        ])
        hit = {"id": "vwin:1", "kind": "reported", "text": window}
        with patch.object(self.svc, "search_memory", return_value={"selected": [hit]}):
            line = self.clue("海边散步")
        self.assertIn("用户：海边散步", line)
        self.assertTrue(line.endswith("（后文未载）"), line)
        self.assertEqual(1, line.count("（后文未载）"))

    def test_assistant_note_does_not_count_as_its_own_source(self):
        self.svc.commit_belief("Orion is green")
        self.assertEqual("- [助手推测·未核实] Orion is green（来源未记录）", self.clue("Orion"))

    def test_technical_note_combines_missing_source_and_reason(self):
        text = "Atlas VPS 的端口是 8192"
        self.svc.commit_belief(text)
        self.assertEqual("- [助手推测·未核实] " + text + "（仅记结论，来源与前因未载）",
                         self.clue("Atlas VPS"))

    def test_unlinked_belief_keeps_both_boundaries_under_budget(self):
        hit = {"id": "bel_archive", "kind": "inferred", "text": "旧版脚本已停用。" + "字" * 130}
        with patch.object(self.svc, "search_memory", return_value={"selected": [hit]}):
            line = self.clue("旧版脚本", max_chars=60)
        self.assertEqual("- [未核实] 旧版脚本已停用。（后文未载）（仅记结论，来源与前因未载）", line)

    def test_real_source_and_revision_reason_clear_independent_markers(self):
        text = "Artemis 插件版本 v1.3"
        eid = self.svc.record_turn(text)["user_event_id"]
        result = self.svc.commit_belief(text, source_event_id=eid)
        bid = result["projection"]["object_ids"]["belief"]
        self.assertEqual("- [记过] " + text, self.clue("Artemis"))
        updated = "Artemis 插件版本 v1.4"
        eid = self.svc.record_turn(updated)["user_event_id"]
        revision = self.svc.revise_belief(bid, updated, "修复启动错误", source_event_id=eid)
        self.assertTrue(revision["ok"], revision)
        self.assertEqual("- [记过] " + updated, self.clue("Artemis"))

    def test_casual_chat_keeps_its_original_punctuation_without_tags(self):
        text = "今晚想吃酸菜鱼…"
        self.svc.record_turn(text)
        self.assertEqual("- [记过] " + text, self.clue("酸菜鱼"))
