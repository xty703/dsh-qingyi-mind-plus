# -*- coding: utf-8 -*-
"""逐命题修饰词与问号回归。只调用纯函数，全部证据在内存中构造。"""
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine' / 'qingyi_core'))
import claim_provenance as cp  # noqa: E402


# 上海时间 2026-01-01 00:05，测试跨年及 UTC 日期不同的情形。
EVENT = datetime(2025, 12, 31, 16, 5, tzinfo=timezone.utc).timestamp()


def bind(text, restatement, quote=None, **fields):
    row = dict(event_id='e', text=text, occurred_at=EVENT, user_message=True)
    evidence = [dict(event_id='e', quote=text if quote is None else quote)]
    return cp.bind_claim(dict(restatement=restatement, evidence=evidence, **fields),
                         [row], now=EVENT + 86400)


class ModifierTests(unittest.TestCase):
    def test_compounds_preserve_original_quote_and_offsets(self):
        for quote in ('特别喜欢', '非常喜欢', '感觉不错', '没问题', '无线耳机', '未来计划', '从未来看'):
            with self.subTest(quote=quote):
                result = bind('前文。' + quote + '。', '摘述', quote)
                self.assertEqual(result['decision'], 'accepted')
                self.assertEqual(result['missing_modifiers'], [])
                span, = result['spans']
                self.assertEqual((span['quote'], span['span_start'], span['span_end']),
                                 (quote, 3, 3 + len(quote)))

    def test_compounds_do_not_hide_or_supply_negation(self):
        for quote, kept, missing in (
            ('特别不喜欢', '喜欢', '不'), ('非常不喜欢', '很喜欢', '不'),
            ('不错过比赛', '错过比赛', '不'), ('从未来过', '来过', '未'),
            ('无线索', '有线索', '无'), ('尚未来得及', '来得及', '未'),
            ('并非常见', '常见', '非'), ('并非喜欢', '非常喜欢', '非'),
            ('别买', '特别想买', '别'), ('无糖', '无线', '无'),
            ('没有', '没问题', '没'), ('不喜欢', '不错', '不'), ('未到', '未来', '未'),
        ):
            with self.subTest(quote=quote):
                result = bind(quote, kept, negation=missing)
                self.assertEqual(result['decision'], 'rejected')
                self.assertEqual(result['reasons'], ['negation_dropped'])
                self.assertEqual(result['missing_modifiers'], [missing])

    def test_equivalent_negations_count_only_once(self):
        for source in ('没', '未', '没有', '不'):
            for kept in ('没', '未', '没有', '不'):
                with self.subTest(source=source, kept=kept):
                    self.assertEqual(cp.modifiers_dropped(kept + '去', source + '去'), [])
        self.assertEqual(cp.modifiers_dropped('不喜欢', '不是不喜欢'), ['不'])
        self.assertEqual(cp.modifiers_dropped('没有喜欢', '没有不喜欢'), ['不'])
        self.assertEqual(cp.modifiers_dropped('并非喜欢', '并非不喜欢'), ['不'])
        self.assertEqual(cp.modifiers_dropped('并非未到', '并非没到'), [])
        self.assertEqual(cp.modifiers_dropped('不喜欢', '并非喜欢'), [])
        self.assertEqual(cp.modifiers_dropped('并非喜欢', '不喜欢'), [])
        self.assertEqual(cp.modifiers_dropped('不拒绝', '别拒绝'), ['别'])

    def test_short_quote_cannot_skip_a_modifier(self):
        for text, word in [('我非常不喜欢茶', '不'), ('我可能喜欢茶', '可能'), ('今天喜欢茶', '今天')]:
            result = bind(text, '喜欢茶', '喜欢茶')
            self.assertEqual([word], result['missing_modifiers'])
            self.assertEqual('喜欢茶', result['spans'][0]['quote'])
        self.assertEqual('accepted', bind('今天开会。喜欢茶', '喜欢茶', '喜欢茶')['decision'])
        self.assertEqual('accepted', bind('  我喜欢茶，你呢？', '喜欢茶', '我喜欢茶')['decision'])

    def test_relative_dates_from_event_in_shanghai(self):
        for first, second, iso in (('今天', '今日', '2026-01-01'), ('昨天', '昨日', '2025-12-31'),
                                   ('明天', '明日', '2026-01-02')):
            for word in (first, second):
                for date in (iso, iso[5:], first, second):
                    with self.subTest(word=word, date=date):
                        self.assertEqual(bind(word + '去', date + '去')['decision'], 'accepted')
                        self.assertEqual(bind(word + '去', '去', time_expression=date)['decision'],
                                         'accepted')

    def test_wrong_or_unanchored_dates(self):
        for date in ('2025-01-01', '2025-12-31', '01-02', '101-01', '01-011', '明日'):
            with self.subTest(date=date):
                result = bind('今日去', date + '去')
                self.assertEqual(result['decision'], 'deferred')
                self.assertEqual(result['reasons'], ['qualifier_dropped'])
                self.assertEqual(result['missing_modifiers'], ['今日'])
        self.assertEqual(cp.modifiers_dropped('01-01去', '今天去'), ['今天'])
        self.assertEqual(cp.modifiers_dropped('今日去', '今天去'), [])

    def test_per_event_date_and_unique_vocabulary(self):
        rows = [dict(event_id=str(i), occurred_at=EVENT + i * 86400, text='今天可能不去')
                for i in range(3)]
        claim = dict(restatement='01-01去', evidence=[dict(event_id=r['event_id'], quote=r['text'])
                                                       for r in rows])
        result = cp.bind_claim(claim, rows, now=EVENT + 2 * 86400)
        self.assertEqual(result['missing_modifiers'], ['不', '可能', '今天'])
        self.assertEqual(result['reasons'], ['negation_dropped'])
        for early in ({}, {'content': '去'}, {'content': '去', 'evidence': [{}]}):
            self.assertEqual(cp.bind_claim(early, [], now=EVENT)['missing_modifiers'], [])

    def test_url_query_and_terminal_question_mark(self):
        for url in ('https://example.org', 'https://example.org/a?q=1&b=2'):
            with self.subTest(url=url):
                self.assertEqual(bind('我看过' + url, '看过')['decision'], 'accepted')
                for suffix in ('?', '??', '?！”', '？'):
                    result = bind('你看过' + url + suffix, '看过', '看过')
                    self.assertEqual(result['reasons'], ['question_not_statement'])
                    self.assertEqual(result['missing_modifiers'], [])


if __name__ == '__main__':
    unittest.main()
