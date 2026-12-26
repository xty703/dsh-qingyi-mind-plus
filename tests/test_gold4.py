"""End-to-end hooks and worker tests. Use a fresh temporary store for each case."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from mind_service import MindService, ed


class Gold4Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = self.tmp / 'test.sqlite'
        self.enterContext(patch.dict(os.environ, MIND_DB_PATH=str(self.db),
                                     QINGYI_PRIVATE_CHAT_DIR=str(self.tmp),
                                     QINGYI_ENABLE_DAILY_STATUS='1',
                                     QINGYI_VECTOR_ENABLED='0', QINGYI_VECTOR_DB_PATH=''))

    def node(self, mode):
        r = subprocess.run(['node', 'tests/gold4_hooks.mjs', str(self.tmp), sys.executable, mode],
                           cwd=ROOT, capture_output=True, encoding='utf-8', timeout=40)
        self.assertEqual(0, r.returncode, r.stderr)

    def test_stream_races_and_cancellation(self):
        self.node('race')

    def test_scope_isolation(self):
        self.node('scope')

    def test_session_creation_with_cordis_context(self):
        self.node('cordis')

    def test_real_worker_single_prepare_and_cooldown(self):
        self.node('cooldown')

    def test_recall_and_rejection_messages(self):
        self.node('tools')

    def test_worker_failure(self):
        self.node('failure')

    def test_worker_failure_no_fallback(self):
        self.node('disabled')

    def test_revision_uses_source_day_and_safe_missing_modifiers(self):
        service = MindService(self.db)
        at = datetime(2026, 12, 21, 16, 5, tzinfo=timezone.utc).timestamp()
        first = service.commit_belief('原记录', now=at)
        bid = first['projection']['object_ids']['belief']
        quote = '今天喜欢乌龙茶'
        eid = service.record_turn(quote, now=at)['user_event_id']

        def revise(text):
            return service.revise_belief(bid, text, '修正', source_event_id=eid, quote=quote, now=at+86400)

        bad = revise('2026-12-23 喜欢乌龙茶')
        self.assertEqual('invalid_revision_source', bad['error'])
        self.assertEqual(['qualifier_dropped'], bad['reasons'])
        self.assertEqual(['今天'], bad['missing_modifiers'])
        self.assertTrue(revise('2026-12-22 喜欢乌龙茶')['ok'])
        self.assertEqual(['unsupported_state_value'], revise('Atlas VPS IP: 192.0.2.8')['reasons'])

    def test_short_tone_and_baseline(self):
        service = MindService(self.db)
        baseline = ed.PARAMETERS['baseline']
        tone = {'available': True, 'descriptors': {'valence': 'neutral'}}
        self.assertFalse(service._render_expression_gate(baseline, tone)['active'])
        line = service._render_expression_gate(dict(baseline, arousal=1), tone)['line']
        self.assertEqual('语气: 平/偏高/平', line)
        self.assertLessEqual(len(line), 15)

