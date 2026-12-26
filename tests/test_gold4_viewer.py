"""只读面板回归测试，所有数据均为内存库内的合成记录。"""
import json
import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "viewer"))
import readonly_viewer as viewer


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE event(id, session, visibility);
            CREATE TABLE evidence_retraction(event_id);
            CREATE TABLE belief(id, proposition, subject_qq, source, first_ts, last_ts, status);
            CREATE TABLE belief_evidence(belief_id, event_id, relation);
            CREATE TABLE cognition_invalidation(kind, object_id);
            CREATE TABLE object_validity_state(object_id, status);
            CREATE TABLE claim_candidate(id, restatement, kind, subject_ref, decision,
                reasons, evidence, created, state, source_session, visibility);
            INSERT INTO event VALUES ('a','here','private'), ('b','here','private'),
                ('other','elsewhere','private'), ('public','here','public'), ('gone','here','private');
            INSERT INTO evidence_retraction VALUES ('gone');
        """)

    def belief(self, event_id, text, subject=""):
        self.db.execute("INSERT INTO belief VALUES (?,?,?,'user',1,1,'active')",
                        (event_id, text, subject))
        self.db.execute("INSERT INTO belief_evidence VALUES (?,?,'support')", (event_id, event_id))

    def test_diary_prefixes_keep_original_text_and_subject_buckets(self):
        left = "[2026-03-01 晚] 手记：我喜欢红茶"
        right = "03-02 深夜：交接单：我不喜欢红茶"
        self.belief("a", left)
        self.belief("b", right)
        self.belief("other", right)
        self.belief("gone", right)
        self.db.execute("INSERT INTO event VALUES ('c','here','private')")
        self.belief("c", "手记：她喜欢红茶")
        self.db.execute("PRAGMA query_only=ON")
        pair, = viewer.conflicts(self.db, "here", {})
        self.assertEqual("explicit_negation_opposite", pair["rule"])
        self.assertEqual(left, pair["left"]["proposition"])
        self.assertEqual(right, pair["right"]["proposition"])

    def test_diary_label_cannot_set_predicate_family(self):
        self.belief("a", "[2026-03-01 承诺] 定居于北京", "person")
        self.belief("b", "定居于上海", "person")
        self.db.execute("PRAGMA query_only=ON")
        pair, = viewer.conflicts(self.db, "here", {})
        self.assertEqual("single_valued_value_conflict", pair["rule"])

    def draft(self, key, reasons, evidence, scope="here", visibility="private"):
        self.db.execute("""
            INSERT INTO claim_candidate VALUES
                (?, '待核内容', 'belief', 'person', 'deferred', ?, ?, 1, 'pending_review', ?, ?)
        """, (key, reasons, evidence, scope, visibility))

    def test_empty_draft_arrays_and_evidence_access(self):
        for key, empty in (("a", None), ("b", ""), ("c", " \t\r\n"), ("d", "null")):
            self.draft(key, empty, empty)
        good = [{"event_id": "a", "quote": "原话"}]
        self.draft("e", '["待核"]', json.dumps(good))
        self.draft("wrong-source", None, None, scope="elsewhere")
        self.draft("wrong-visibility", None, "", visibility="public")
        for eid in ("other", "public", "gone"):
            self.draft(eid, "", json.dumps(good + [{"event_id": eid}]))
        self.db.execute("PRAGMA query_only=ON")
        group, = viewer.drafts(self.db, "here", {})
        items = group["items"]
        self.assertEqual(["a", "b", "c", "d", "e"], [d["id"] for d in items])
        for item in items[:-1]:
            self.assertEqual([], item["reasons"])
            self.assertEqual([], item["evidence"])
        self.assertEqual(["待核"], items[-1]["reasons"])
        self.assertEqual(good, items[-1]["evidence"])


if __name__ == "__main__":
    unittest.main()
