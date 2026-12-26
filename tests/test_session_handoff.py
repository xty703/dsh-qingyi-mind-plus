"""First-turn continuity through the service, worker and both prompt hooks."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from mind_service import MindService, _handoff_gap
import self_model as sm


class SessionHandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory(dir=ROOT))
        self.db = Path(tmp) / "mind.sqlite"
        self.enterContext(patch.dict(os.environ, QINGYI_VECTOR_ENABLED="0",
                                     QINGYI_ENABLE_DAILY_STATUS="1",
                                     QINGYI_VECTOR_DB_PATH="", MIND_DB_PATH=str(self.db)))
        self.svc = MindService(self.db)
        self.now = 1735689600  # 01-01 08:00 UTC+8

    def prepare(self, sid="new", **kwargs):
        return self.svc.prepare_context(
            "接着说", session_id=sid, now=self.now, include_emotion=False,
            recall_budget=0, attention_budget=0, **kwargs,
        )

    def test_first_turn_chronology_scope_and_gap(self):
        self.svc.record_turn("带伞吗？", "我带了。", session_id="previous", now=self.now - 4501)
        self.svc.record_turn("去老街吧", session_id="older", now=self.now - 5100)
        self.svc.record_turn("其他范围", session_scope="private:other", session_id="other",
                             now=self.now - 60)
        result = self.prepare()
        expected = (
            "【上个窗口刚聊完（距上次对话 1小时15分钟，仅首轮带入）】\n"
            "- [01-01 06:35] 用户：去老街吧\n"
            "- [01-01 06:44] 用户：带伞吗？\n"
            "- [01-01 06:44] 助手：我带了。"
        )
        self.assertEqual(expected, result["session_handoff"])
        self.assertIn("<心智>\n【今日实况 01-01】天气：未检出｜今日首聊：06:35\n" + expected + "\n", result["context_text"])
        self.assertTrue(result["context_text"].endswith("</心智>"))
        self.assertEqual(0, result["recall_count"])

    def test_gap_units(self):
        for seconds, label in [(59, "不到1分钟"), (60, "1分钟"), (3599, "59分钟"),
                               (3600, "1小时0分钟"), (183600, "2天3小时")]:
            self.assertEqual(label, _handoff_gap(seconds))

    def test_only_once_even_before_record_turn(self):
        self.svc.record_turn("旧话", session_id="previous", now=self.now - 200)
        self.assertIn("旧话", self.prepare()["session_handoff"])
        self.assertNotIn("上个窗口刚聊完", self.prepare(" new ")["context_text"])
        self.assertIn("旧话", self.prepare("another")["session_handoff"])

    def test_preview_is_repeatable_until_record_turn(self):
        self.svc.record_turn("旧话", session_id="previous", now=self.now - 200)
        for _ in range(2):
            self.assertIn("旧话", self.prepare(consume_handoff=False)["session_handoff"])
        self.assertNotIn("new", self.svc._handoff_injected_sessions)
        self.svc.record_turn("换窗口了宝宝", session_id=" new ", now=self.now)
        self.assertIn("new", self.svc._handoff_injected_sessions)
        self.assertNotIn("上个窗口刚聊完", self.prepare(consume_handoff=False)["context_text"])
        self.svc = MindService(self.db)
        self.assertNotIn("上个窗口刚聊完", self.prepare(consume_handoff=False)["context_text"])

    def test_restart_checks_current_and_legacy_ids_even_for_old_events(self):
        self.svc.record_turn("已聊过", session_id="active", now=self.now - 4000)
        self.svc.record_turn("旧格式", turn_id="legacy:1:123", now=self.now - 3900)
        for i in range(16):
            self.svc.record_turn(f"其他窗口{i}", session_id="other", now=self.now - 30 + i)
        self.svc = MindService(self.db)
        for sid in ("active", "legacy"):
            self.assertNotIn("上个窗口刚聊完", self.prepare(sid)["context_text"])

    def test_noise_does_not_count_toward_limit_or_reset_gap(self):
        for i in range(18):
            self.svc.record_turn(f"第{i}条。" + "长" * 250, session_id="previous",
                                 now=self.now - 317 + i)
        for i, text in enumerate(["<system-reminder>巡检", "【自己醒的】提醒", "[agy] thinking",
                                  "【QQ】[TIMER] fire", "两条已发出（111 / 222）。"]):
            sm.record_event("private_message", session=self.svc.session_scope, ts=self.now - 10 + i,
                            source="dsh_chat", payload={"speaker": "ali", "text": text})
        result = self.prepare()
        block = result["session_handoff"]
        self.assertLessEqual(len(block), 1400)
        self.assertIn(block, result["context_text"])
        header, *lines = block.splitlines()
        self.assertIn("距上次对话 5分钟", header)
        self.assertEqual([f"第{i}条。（后文未载）" for i in range(8, 18)],
                         [line.split("：")[1] for line in lines])
        self.assertEqual(3, len(self.prepare("short", handoff_turns=2)["session_handoff"].splitlines()))

    def test_unbroken_long_messages_fit_inside_block(self):
        for i in range(15):
            self.svc.record_turn("字" * 350, session_id="previous", now=self.now - 100 + i)
        block = self.prepare()["session_handoff"]
        self.assertLessEqual(len(block), 1400)
        self.assertEqual(10, block.count("（后文未载）"))

    def test_retracted_events_still_identify_sessions_but_never_appear(self):
        self.svc.record_turn("原话", session_id="previous", now=self.now - 100)
        turn = self.svc.record_turn("撤回的内容", session_id="active", now=self.now - 30)
        self.assertTrue(sm.retract_evidence(turn["user_event_id"], "撤回"))
        self.assertNotIn("上个窗口刚聊完", self.prepare("active")["context_text"])
        block = self.prepare()["session_handoff"]
        self.assertIn("原话", block)
        self.assertNotIn("撤回的内容", block)

    def test_empty_history_and_missing_id(self):
        self.assertEqual("", self.prepare()["context_text"])
        self.svc.record_turn("后来才有", session_id="other", now=self.now - 100)
        for sid in (None, "", "   ", "new"):
            result = self.prepare(sid)
            self.assertNotIn("session_handoff", result)
            self.assertIn("今日实况", result["context_text"])

    def run_hooks(self, body, *, tail=True):
        self.svc.record_turn("昨天去过老街", "我还记得。", session_id="previous", now=self.now)
        script = r"""
        import assert from 'node:assert/strict'
        import { apply } from './index.js'
        const [dbPath, pythonPath, tail] = process.argv.slice(1)
        assert.ok(dbPath && pythonPath)
        const cwd = (await import('node:path')).dirname(dbPath)
        const injectIntoUserTail = tail === '1'
        const first = '换窗口了宝宝'
        const handoff = /<心智>\n(?:【今日实况.*\n)?【上个窗口刚聊完.*仅首轮带入）】\n- .*用户：昨天去过老街\n- .*助手：我还记得。\n[\s\S]*<[/]心智>$/
        const hooks = {}, local = {}
        let mounted = ''
        const agent = { session: { id: 'new', header: { cwd } }, ctx: {
          on(name, fn) { local[name] = fn },
          systemPrompt: { context({ text }) { mounted = text; return () => { mounted = '' } } },
        } }
        const ctx = {
          sessions: { get: id => id === 'fallback' ? { id, header: { cwd } } : null },
          agents: { list: () => [agent, {session:{id:'fallback',header:{cwd}}}] }, on(name, fn) { hooks[name] = fn } }
        const { worker, refreshContextFor, flushWrites } = apply(ctx, {
          // Exercise the rollback switch with this legacy synchronous stream stub.
          dbPath, pythonPath, scopeCwd: cwd, reuseAsyncContext: false, logFile: '', recallBudget: 0,
          attentionBudget: 0, includeEmotion: false, injectIntoUserTail,
        })
        function stream(sessionId, content = '接着说', send = opts => opts.messages[0].content) {
          const messages = [{ role: 'user', content }]
          const runtime = { stream: send }
          return hooks['llm/stream'].call(runtime, { sessionId, messages }, () => messages[0].content)
        }
        function inbox(content) {
          const message = { content }
          hooks['agent/inbox/inserted']({ agent, message })
          local['agent/inbox/inserted']({ message })
          hooks['session/event'](agent.session, { type: 'user/message', data: message })
        }
        try {
        """ + body + """
        } finally { await worker.stop() }
        """
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script, str(self.db), sys.executable, str(int(tail))],
            cwd=ROOT, capture_output=True, encoding="utf-8", timeout=30,
        )
        self.assertEqual(0, proc.returncode, proc.stderr)

    def test_index_mount_tail_cache_and_sync_fallback(self):
        self.run_hooks("""
          await refreshContextFor(agent, '接着说')
          assert.equal(mounted, '')
          assert.match(stream('new'), handoff)
          local['agent/turn-stopping']()
          assert.equal(mounted, '')
          // No record_turn was queued. The --once process still must not repeat the block.
          assert.equal(stream('new'), '接着说')
          await refreshContextFor(agent, '接着说')
          assert.equal(mounted, '')
          assert.equal(stream('new'), '接着说')
          assert.match(stream('fallback'), /【上个窗口刚聊完/)
          assert.equal(stream('fallback'), '接着说')
          assert.equal(stream(''), '接着说')

          const other = { ...agent, session: { id: 'inbox', header: { cwd } } }
          const payload = { agent: other, message: { content: '接着说' } }
          hooks['agent/inbox/inserted'](payload)
          local['agent/inbox/inserted'](payload)
          await worker.call('ping')
          assert.match(stream('inbox'), /【上个窗口刚聊完/)
          local['agent/turn-stopping']()
          assert.equal(mounted, '')
          assert.doesNotMatch(stream('inbox'), handoff)
          await flushWrites()
          local['agent/inbox/inserted'](payload)
          await worker.call('ping')
          assert.equal(mounted,'')
          assert.match(stream('inbox'), /今日实况/)
          assert.doesNotMatch(mounted, handoff)
        """)

    def test_settings_before_first_message_in_both_channels(self):
        for tail in (True, False):
            with self.subTest(tail=tail):
                self.run_hooks(r"""
                  const call = worker.call.bind(worker)
                  const prepares = [], records = []
                  worker.call = (op, params, timeout) => {
                    if (op === 'prepare_context') prepares.push(params)
                    // Keep the ledger empty for this session throughout the second turn.
                    if (op === 'record_turn') { records.push(params); return Promise.resolve({}) }
                    return call(op, params, timeout)
                  }
                  for (const noise of ['The user changed the app settings...',
                                       '  The user updated the model settings',
                                       '\n<USER_SETTINGS_CHANGE>theme']) {
                    inbox(noise)
                    if (injectIntoUserTail) assert.equal(stream('new', noise), noise)
                  }
                  await worker.call('ping')
                  assert.equal(prepares.length, 0)
                  assert.equal(mounted, '')
                  inbox(first)
                  await worker.call('ping')
                  assert.equal(prepares.length, 1)
                  assert.equal(prepares[0].consume_handoff, false)
                  assert.equal(mounted, '')
                  if (injectIntoUserTail) assert.match(stream('new', first), handoff)
                  local['agent/turn-stopping']()
                  assert.equal(mounted, '')
                  await flushWrites()
                  assert.equal(records.length, 1)
                  assert.equal(records[0].user_text, first)
                  assert.match(records[0].turn_id, /^new:1:/)
                  const second = 'What does "The user changed the app settings" mean?'
                  inbox(second)
                  await worker.call('ping')
                  assert.equal(prepares[1].handoff_turns, 0)
                  assert.equal(mounted,'')
                  if (injectIntoUserTail) {
                    const tail = stream('new',second)
                    assert.match(tail, /今日实况/)
                    assert.doesNotMatch(tail, handoff)
                  }
                  for (const chat of ['The user changed their mind.', 'The user updated the document.']) {
                    inbox(chat)
                    await worker.call('ping')
                    assert.equal(prepares.at(-1).user_text, chat)
                  }
                """, tail=tail)

    def test_unknown_preview_then_real_refresh_and_native_stop(self):
        self.run_hooks("""
          await refreshContextFor(agent, 'Unknown client notification')
          assert.equal(mounted,'')
          const pending = refreshContextFor(agent, first)
          assert.equal(mounted, '')
          await pending
          assert.equal(mounted,'')
          // No native mount, even when the tail is disabled.
          local['agent/turn-stopping']()
          assert.equal(mounted, '')
          await refreshContextFor(agent, '第二轮')
          assert.equal(mounted, '')
        """, tail=False)

    def test_silent_stop_does_not_consume_handoff(self):
        self.run_hooks("""
          await refreshContextFor(agent, 'Unknown client notification')
          assert.equal(mounted,'')
          local['agent/inbox/inserted']({ message: { source: { kind: 'idle-wake-fact' } } })
          local['agent/turn-stopping']()
          assert.equal(mounted, '')
          await refreshContextFor(agent, first)
          assert.equal(mounted,'')
          assert.match(stream('new',first), handoff)
        """)

    def test_unknown_preview_then_stream_without_new_inbox(self):
        self.run_hooks("""
          const unknown = 'Unknown client notification'
          await refreshContextFor(agent, unknown)
          assert.equal(mounted,'')
          assert.match(stream('new', first), handoff)
          // Even an old one-shot cache key must not replay after successful fallback.
          assert.equal(stream('new', unknown), unknown)
          await refreshContextFor(agent, '第二轮')
          assert.equal(mounted, '')
          assert.equal(stream('new', '第二轮'), '第二轮')
        """)

    def test_stream_wins_race_with_real_refresh_after_unknown_preview(self):
        self.run_hooks("""
          await refreshContextFor(agent, 'Unknown client notification')
          assert.equal(mounted,'')
          const pending = refreshContextFor(agent, first)
          assert.match(stream('new', first), handoff)
          await pending
          assert.equal(mounted, '')
          assert.equal(stream('new', first), first)
          local['agent/turn-stopping']()
          await refreshContextFor(agent, '第二轮')
          assert.equal(mounted, '')
        """)

    def test_stream_throw_allows_retry_from_fallback_and_cache(self):
        self.run_hooks("""
          await refreshContextFor(agent, first)
          for (const sid of ['new', 'fallback']) {
            let attempted
            const result = stream(sid, first, opts => {
              attempted = opts.messages[0].content
              throw new Error('re-entry failed')
            })
            assert.match(attempted, handoff)
            assert.equal(result, first)
            assert.match(stream(sid, first), handoff)
            assert.equal(stream(sid, first), first)
          }
        """)
