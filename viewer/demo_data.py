# -*- coding: utf-8 -*-
"""清漪记忆系统 · 脱敏演示数据集（Demo Mode）。

完全虚构的示例数据，用于公开预览、功能演示与界面截图，不含任何真实隐私记录。
"""
from __future__ import annotations

import math
import re
import time
from datetime import datetime, timedelta, timezone

_TZ_CN = timezone(timedelta(hours=8))

# 以固定基准时间生成稳定且贴近当下的时间戳
_NOW = time.time()
_DAY = 86400


def _ago(days: float, hours: float = 0.0) -> float:
    return round(_NOW - days * _DAY - hours * 3600, 2)


DEMO_BELIEFS = [
    {
        "id": "bel_demo_001",
        "proposition": "林川现在喝咖啡改成了热燕麦拿铁，不再空腹喝冰美式，因为前阵子胃不太舒服",
        "subject_qq": "user:linchuan",
        "source": "user_quote",
        "confidence": 0.96,
        "status": "active",
        "first_ts": _ago(26, 3),
        "last_ts": _ago(2, 4),
        "root_event_id": "evt_demo_101",
        "tags": ["饮食习惯", "健康"],
        "revision_count": 2,
    },
    {
        "id": "bel_demo_002",
        "proposition": "家里养着一只叫「团子」的银渐层英短，3 岁，最近换成了低敏无谷猫粮",
        "subject_qq": "pet:tuanzi",
        "source": "user_quote",
        "confidence": 0.98,
        "status": "active",
        "first_ts": _ago(28, 6),
        "last_ts": _ago(5, 2),
        "root_event_id": "evt_demo_104",
        "tags": ["宠物", "团子"],
        "revision_count": 1,
    },
    {
        "id": "bel_demo_003",
        "proposition": "开源项目「星澜记忆插件」v2.0 的发布里程碑从 1 月中旬调整为 2 月 10 日，先补完因果溯源面板",
        "subject_qq": "proj:xinglan",
        "source": "tool_verified",
        "confidence": 0.95,
        "status": "active",
        "first_ts": _ago(18, 1),
        "last_ts": _ago(1, 5),
        "root_event_id": "evt_demo_107",
        "tags": ["工程项目", "里程碑"],
        "revision_count": 1,
    },
    {
        "id": "bel_demo_004",
        "proposition": "林川主力键盘已经从红轴换成静音茶轴 75% 配列，深夜写代码不会吵到家里人",
        "subject_qq": "user:linchuan",
        "source": "user_quote",
        "confidence": 0.94,
        "status": "active",
        "first_ts": _ago(21, 7),
        "last_ts": _ago(4, 9),
        "root_event_id": "evt_demo_110",
        "tags": ["外设偏好", "工作流"],
        "revision_count": 1,
    },
    {
        "id": "bel_demo_005",
        "proposition": "SQLite 预览与审计工具必须严格以只读 URI（mode=ro + query_only=ON）挂载，禁止对主库产生写入副作用",
        "subject_qq": "proj:xinglan",
        "source": "tool_verified",
        "confidence": 0.99,
        "status": "active",
        "first_ts": _ago(14, 2),
        "last_ts": _ago(0, 6),
        "root_event_id": "evt_demo_113",
        "tags": ["架构红线", "工程项目"],
        "revision_count": 0,
    },
    {
        "id": "bel_demo_006",
        "proposition": "林川习惯每周三晚上去城西球馆打 1.5 小时羽毛球，通常 21:30 以后才回家",
        "subject_qq": "user:linchuan",
        "source": "user_quote",
        "confidence": 0.92,
        "status": "active",
        "first_ts": _ago(19, 4),
        "last_ts": _ago(6, 1),
        "root_event_id": "evt_demo_115",
        "tags": ["作息规律", "运动"],
        "revision_count": 0,
    },
    {
        "id": "bel_demo_007",
        "proposition": "林川对前端界面偏好深色极简科技风（类似 Linear / Raycast），排斥高饱和彩虹渐变和多余弹窗",
        "subject_qq": "user:linchuan",
        "source": "user_quote",
        "confidence": 0.95,
        "status": "active",
        "first_ts": _ago(11, 8),
        "last_ts": _ago(0, 3),
        "root_event_id": "evt_demo_117",
        "tags": ["审美偏好", "工程项目"],
        "revision_count": 0,
    },
    {
        "id": "bel_demo_008",
        "proposition": "林川可能最近在考虑把本地向量检索从纯内存换成 SQLite 持久化分片（尚待本人确认）",
        "subject_qq": "proj:xinglan",
        "source": "assistant_inference",
        "confidence": 0.68,
        "status": "active",
        "first_ts": _ago(3, 5),
        "last_ts": _ago(3, 5),
        "root_event_id": "evt_demo_119",
        "tags": ["架构演进", "工程项目"],
        "revision_count": 0,
    },
    {
        "id": "bel_demo_009",
        "proposition": "林川平时对香菜和折耳根完全接受不了，点外卖一定会备注不要香菜",
        "subject_qq": "user:linchuan",
        "source": "user_quote",
        "confidence": 0.97,
        "status": "active",
        "first_ts": _ago(24, 2),
        "last_ts": _ago(24, 2),
        "root_event_id": "evt_demo_121",
        "tags": ["饮食习惯"],
        "revision_count": 0,
    },
    {
        "id": "bel_demo_010",
        "proposition": "团子每年春季 4 月中旬需要预约宠物医院打猫三联加强针并做基础血常规",
        "subject_qq": "pet:tuanzi",
        "source": "user_quote",
        "confidence": 0.93,
        "status": "active",
        "first_ts": _ago(16, 4),
        "last_ts": _ago(16, 4),
        "root_event_id": "evt_demo_123",
        "tags": ["宠物", "团子", "健康"],
        "revision_count": 0,
    },
    {
        "id": "bel_demo_011",
        "proposition": "林川早起第一杯固定喝双份浓缩冰美式，从来不加奶",
        "subject_qq": "user:linchuan",
        "source": "user_quote",
        "confidence": 0.90,
        "status": "superseded",
        "first_ts": _ago(29, 2),
        "last_ts": _ago(12, 5),
        "root_event_id": "evt_demo_101",
        "tags": ["饮食习惯"],
        "revision_count": 1,
    },
    {
        "id": "bel_demo_012",
        "proposition": "开源项目「星澜记忆插件」原定 1 月 15 日直接发 v2.0 正式版",
        "subject_qq": "proj:xinglan",
        "source": "user_quote",
        "confidence": 0.88,
        "status": "superseded",
        "first_ts": _ago(20, 3),
        "last_ts": _ago(1, 5),
        "root_event_id": "evt_demo_107",
        "tags": ["工程项目", "里程碑"],
        "revision_count": 1,
    },
]

DEMO_DETAILS = {
    "bel_demo_001": {
        "claim_span": [
            {
                "event_id": "evt_demo_101",
                "quote": "每天早上不来一杯双份冰美式根本醒不过来，加奶的我都觉得太腻。",
                "span_start": 0,
                "span_end": 31,
                "match_kind": "exact",
                "ts": _ago(26, 3),
                "relation": "historical",
                "source": "chat_session",
                "speaker": "林川",
            },
            {
                "event_id": "evt_demo_102",
                "quote": "最近胃有点反酸，医生让少喝冰美式，我这周先改成温热美式试试。",
                "span_start": 0,
                "span_end": 31,
                "match_kind": "exact",
                "ts": _ago(12, 5),
                "relation": "historical",
                "source": "chat_session",
                "speaker": "林川",
            },
            {
                "event_id": "evt_demo_103",
                "quote": "热燕麦拿铁真不错，喝完胃舒坦多了，以后咖啡就固定点热燕麦拿铁啦，冰美式彻底戒了。",
                "span_start": 0,
                "span_end": 41,
                "match_kind": "exact",
                "ts": _ago(2, 4),
                "relation": "support",
                "source": "chat_session",
                "speaker": "林川",
            },
        ],
        "belief_revision": [
            {
                "id": "rev_demo_001",
                "old_text": "林川早起固定喝双份浓缩冰美式，不加奶",
                "new_text": "林川因胃反酸暂停冰美式，暂改为温热美式",
                "reason": "用户自述胃部不适并遵医嘱调整饮品温度",
                "ts": _ago(12, 5),
            },
            {
                "id": "rev_demo_002",
                "old_text": "林川因胃反酸暂停冰美式，暂改为温热美式",
                "new_text": "林川现在喝咖啡改成了热燕麦拿铁，不再空腹喝冰美式，因为前阵子胃不太舒服",
                "reason": "用户明确反馈热燕麦拿铁更护胃并作为长期固定选择",
                "ts": _ago(2, 4),
            },
        ],
    },
    "bel_demo_002": {
        "claim_span": [
            {
                "event_id": "evt_demo_104",
                "quote": "我家团子是一只三岁的银渐层，平时吃常规鸡肉味猫粮。",
                "span_start": 0,
                "span_end": 26,
                "match_kind": "exact",
                "ts": _ago(28, 6),
                "relation": "historical",
                "source": "chat_session",
                "speaker": "林川",
            },
            {
                "event_id": "evt_demo_105",
                "quote": "团子前两天有点软便，带去检查说肠胃敏感，今天已经全换成低敏无谷猫粮了。",
                "span_start": 0,
                "span_end": 36,
                "match_kind": "exact",
                "ts": _ago(5, 2),
                "relation": "support",
                "source": "chat_session",
                "speaker": "林川",
            },
        ],
        "belief_revision": [
            {
                "id": "rev_demo_003",
                "old_text": "家里养着一只叫「团子」的银渐层英短，3 岁，吃常规鸡肉味猫粮",
                "new_text": "家里养着一只叫「团子」的银渐层英短，3 岁，最近换成了低敏无谷猫粮",
                "reason": "宠物肠胃敏感后已更换主粮配方",
                "ts": _ago(5, 2),
            }
        ],
    },
    "bel_demo_003": {
        "claim_span": [
            {
                "event_id": "evt_demo_107",
                "quote": "星澜记忆插件 v2.0 先按 1 月 15 日封板来排期。",
                "span_start": 0,
                "span_end": 25,
                "match_kind": "exact",
                "ts": _ago(18, 1),
                "relation": "historical",
                "source": "chat_session",
                "speaker": "林川",
            },
            {
                "event_id": "evt_demo_108",
                "quote": "我把 v2.0 的发布里程碑挪到 2 月 10 日了，先把可视化因果溯源和星图面板打磨好再开源。",
                "span_start": 0,
                "span_end": 44,
                "match_kind": "exact",
                "ts": _ago(1, 5),
                "relation": "support",
                "source": "tool_verified",
                "speaker": "林川",
            },
        ],
        "belief_revision": [
            {
                "id": "rev_demo_004",
                "old_text": "开源项目「星澜记忆插件」原定 1 月 15 日发 v2.0 正式版",
                "new_text": "开源项目「星澜记忆插件」v2.0 的发布里程碑从 1 月中旬调整为 2 月 10 日，先补完因果溯源面板",
                "reason": "新增可视化因果溯源面板范围，里程碑顺延",
                "ts": _ago(1, 5),
            }
        ],
    },
    "bel_demo_004": {
        "claim_span": [
            {
                "event_id": "evt_demo_110",
                "quote": "原来那把红轴敲起来太响了，昨晚换了把 75% 静音茶轴，深夜写代码清静太多。",
                "span_start": 0,
                "span_end": 38,
                "match_kind": "exact",
                "ts": _ago(4, 9),
                "relation": "support",
                "source": "chat_session",
                "speaker": "林川",
            }
        ],
        "belief_revision": [
            {
                "id": "rev_demo_005",
                "old_text": "林川主力键盘使用线性红轴机械键盘",
                "new_text": "林川主力键盘已经从红轴换成静音茶轴 75% 配列，深夜写代码不会吵到家里人",
                "reason": "外设硬件已替换",
                "ts": _ago(4, 9),
            }
        ],
    },
    "bel_demo_005": {
        "claim_span": [
            {
                "event_id": "evt_demo_113",
                "quote": "任何网页预览或只读审计工具连接主库都必须带 ?mode=ro 和 PRAGMA query_only=ON，不能写脏 WAL。",
                "span_start": 0,
                "span_end": 53,
                "match_kind": "exact",
                "ts": _ago(0, 6),
                "relation": "support",
                "source": "tool_verified",
                "speaker": "林川",
            }
        ],
        "belief_revision": [],
    },
    "bel_demo_006": {
        "claim_span": [
            {
                "event_id": "evt_demo_115",
                "quote": "每周三晚上我基本都在城西球馆打羽毛球，一个半小时，九点半之后才到家。",
                "span_start": 0,
                "span_end": 35,
                "match_kind": "exact",
                "ts": _ago(6, 1),
                "relation": "support",
                "source": "chat_session",
                "speaker": "林川",
            }
        ],
        "belief_revision": [],
    },
    "bel_demo_007": {
        "claim_span": [
            {
                "event_id": "evt_demo_117",
                "quote": "UI 做成 Linear / Raycast 那种深邃暗夜极简风就行，别搞花里胡哨的彩虹渐变和乱晃动效。",
                "span_start": 0,
                "span_end": 46,
                "match_kind": "exact",
                "ts": _ago(0, 3),
                "relation": "support",
                "source": "chat_session",
                "speaker": "林川",
            }
        ],
        "belief_revision": [],
    },
    "bel_demo_008": {
        "claim_span": [
            {
                "event_id": "evt_demo_119",
                "quote": "讨论向量检索冷启动耗时，提到后续或许评估 SQLite 分片持久化方案。",
                "span_start": 0,
                "span_end": 34,
                "match_kind": "assistant_note",
                "ts": _ago(3, 5),
                "relation": "support",
                "source": "assistant_inference",
                "speaker": "清漪",
            }
        ],
        "belief_revision": [],
    },
    "bel_demo_009": {
        "claim_span": [
            {
                "event_id": "evt_demo_121",
                "quote": "香菜和折耳根我真不行，点面点麻辣烫每次第一条备注就是不要香菜。",
                "span_start": 0,
                "span_end": 32,
                "match_kind": "exact",
                "ts": _ago(24, 2),
                "relation": "support",
                "source": "chat_session",
                "speaker": "林川",
            }
        ],
        "belief_revision": [],
    },
    "bel_demo_010": {
        "claim_span": [
            {
                "event_id": "evt_demo_123",
                "quote": "团子每年 4 月中旬要打猫三联加强针，顺便查一下基础血常规。",
                "span_start": 0,
                "span_end": 30,
                "match_kind": "exact",
                "ts": _ago(16, 4),
                "relation": "support",
                "source": "chat_session",
                "speaker": "林川",
            }
        ],
        "belief_revision": [],
    },
}

DEMO_TASKS = [
    {
        "kind": "commitment",
        "id": "cmt_demo_001",
        "text": "完成清漪只读可视化面板原型，并验证 Demo / Live 双模式零写入安全",
        "status": "open",
        "due_ts": round(_NOW + 18 * 3600, 2),
        "created": _ago(1, 2),
        "progress": 85,
    },
    {
        "kind": "commitment",
        "id": "cmt_demo_002",
        "text": "周三晚羽毛球回来后整理星澜 v2.0 开源仓库的 README 与架构图",
        "status": "open",
        "due_ts": round(_NOW + 3 * _DAY, 2),
        "created": _ago(2, 5),
        "progress": 40,
    },
    {
        "kind": "goal",
        "id": "gol_demo_001",
        "text": "2 月 10 日前发布「清漪记忆系统 Plus」开源版，支持零依赖本地面板与可溯源检索",
        "status": "active",
        "due_ts": round(_NOW + 14 * _DAY, 2),
        "created": _ago(12, 0),
        "progress": 68,
    },
    {
        "kind": "goal",
        "id": "gol_demo_002",
        "text": "维持记忆库体检全绿：0 重复信念、0 孤立节点、0 悬空引用",
        "status": "active",
        "due_ts": None,
        "created": _ago(18, 4),
        "progress": 100,
    },
    {
        "kind": "commitment",
        "id": "cmt_demo_003",
        "text": "给团子网购低敏无谷猫粮并观察一周肠胃适应情况",
        "status": "done",
        "due_ts": _ago(2, 0),
        "created": _ago(8, 3),
        "progress": 100,
    },
    {
        "kind": "commitment",
        "id": "cmt_demo_004",
        "text": "为向量索引补齐 512 维量化校验脚本并通过回归验收",
        "status": "done",
        "due_ts": _ago(5, 0),
        "created": _ago(11, 2),
        "progress": 100,
    },
    {
        "kind": "goal",
        "id": "gol_demo_003",
        "text": "完成历史对话回填与 Ripple 涟漪检索延迟优化至 25ms 以内",
        "status": "done",
        "due_ts": _ago(7, 0),
        "created": _ago(25, 0),
        "progress": 100,
    },
    {
        "kind": "commitment",
        "id": "cmt_demo_005",
        "text": "测试旧版 Electron 独立桌面壳打包方案（已改用轻量化浏览器面板）",
        "status": "withdrawn",
        "due_ts": None,
        "created": _ago(20, 6),
        "progress": 0,
    },
]

DEMO_CONFLICTS = [
    {
        "rule": "single_valued_value_conflict",
        "similarity": 0.64,
        "left": {
            "id": "bel_demo_006",
            "proposition": "林川习惯每周三晚上去城西球馆打 1.5 小时羽毛球，通常 21:30 以后才回家",
            "subject_qq": "user:linchuan",
            "source": "user_quote",
            "status": "active",
            "first_ts": _ago(19, 4),
            "last_ts": _ago(6, 1),
        },
        "right": {
            "id": "bel_demo_004",
            "proposition": "林川主力键盘已经从红轴换成静音茶轴 75% 配列，深夜写代码不会吵到家里人",
            "subject_qq": "user:linchuan",
            "source": "user_quote",
            "status": "active",
            "first_ts": _ago(21, 7),
            "last_ts": _ago(4, 9),
        },
        "note": "同主体时间段相近条目示例，实际无冲突，仅演示人工复核队列。",
    }
]

DEMO_DRAFTS = [
    {
        "title": "林川计划周末整理一份 SQLite 只读隔离最佳实践笔记",
        "items": [
            {
                "id": "cand_demo_001",
                "restatement": "林川计划周末整理一份 SQLite 只读隔离最佳实践笔记",
                "kind": "plan",
                "subject_ref": "user:linchuan",
                "decision": "deferred",
                "reasons": ["尚属口头想法，待确认是否转为正式目标"],
                "evidence": [{"event_id": "evt_demo_130", "quote": "这周末要是有空，我想顺手写篇 SQLite mode=ro 避坑小记。"}],
                "created": _ago(1, 9),
            },
            {
                "id": "cand_demo_002",
                "restatement": "林川周末可能写一篇 SQLite 只读隔离避坑笔记",
                "kind": "plan",
                "subject_ref": "user:linchuan",
                "decision": "deferred",
                "reasons": ["与 cand_demo_001 语义聚组，自动去重暂缓"],
                "evidence": [{"event_id": "evt_demo_131", "quote": "写完面板就把只读踩坑整理一下放文档里吧。"}],
                "created": _ago(0, 14),
            },
        ],
    }
]


def demo_overview() -> dict:
    # 生成近 30 天平滑且有真实感的沉淀曲线
    trend = []
    now_dt = datetime.fromtimestamp(_NOW, _TZ_CN).replace(hour=0, minute=0, second=0, microsecond=0)
    for offset in range(29, -1, -1):
        d = now_dt - timedelta(days=offset)
        wave = math.sin(offset * 0.45) * 18 + math.cos(offset * 0.22) * 12
        events = max(14, int(52 + wave + (offset % 5) * 4))
        beliefs = max(1, int(3 + (offset * 7 % 5) + (2 if offset < 7 else 0)))
        revisions = max(0, int((offset % 3 == 0) + (1 if offset in (1, 2, 4, 5, 12) else 0)))
        trend.append({
            "date": d.strftime("%m-%d"),
            "full_date": d.strftime("%Y-%m-%d"),
            "events": events,
            "beliefs": beliefs,
            "revisions": revisions,
        })

    active_cnt = sum(1 for b in DEMO_BELIEFS if b["status"] == "active")
    superseded_cnt = sum(1 for b in DEMO_BELIEFS if b["status"] != "active")
    rev_cnt = sum(len(v.get("belief_revision", [])) for v in DEMO_DETAILS.values())
    open_cmt = sum(1 for t in DEMO_TASKS if t["kind"] == "commitment" and t["status"] in ("open", "active"))
    active_gol = sum(1 for t in DEMO_TASKS if t["kind"] == "goal" and t["status"] in ("open", "active"))
    done_tasks = sum(1 for t in DEMO_TASKS if t["status"] in ("done", "kept", "completed"))

    return {
        "mode": "demo",
        "scope": "demo:xinglan",
        "db_label": "内置脱敏演示集（Demo）",
        "kpi": {
            "active_beliefs": active_cnt,
            "superseded_beliefs": superseded_cnt,
            "revisions": rev_cnt,
            "open_commitments": open_cmt,
            "active_goals": active_gol,
            "done_tasks": done_tasks,
            "events_count": 1842,
            "vector_beliefs": active_cnt,
            "vector_windows": 1240,
            "vector_dim": 512,
            "vector_ready": True,
        },
        "health": {
            "duplicates": 0,
            "orphans": 0,
            "dangling": 0,
            "conflicts": len(DEMO_CONFLICTS),
            "pending_drafts": sum(len(g["items"]) for g in DEMO_DRAFTS),
            "score": 99,
            "status_label": "健康 · 零脏写",
        },
        "source_breakdown": [
            {"label": "用户原话", "key": "user_quote", "count": 7},
            {"label": "工具验证", "key": "tool_verified", "count": 2},
            {"label": "未核实推测", "key": "assistant_inference", "count": 1},
        ],
        "daily_trend": trend,
    }


def demo_beliefs(
    q: str = "",
    status: str = "active",
    page: int = 1,
    page_size: int = 30,
    revised_only: bool = False,
) -> dict:
    q_low = q.strip().lower()
    items = []
    for b in DEMO_BELIEFS:
        if status == "active" and b["status"] != "active":
            continue
        if status == "old" and b["status"] == "active":
            continue
        if status == "inference" and not (b["status"] == "active" and b["source"] == "assistant_inference"):
            continue
        if revised_only and int(b.get("revision_count", 0)) <= 0:
            continue
        hay = f"{b['proposition']} {b['subject_qq']} {b['id']} {b['source']} {' '.join(b.get('tags', []))}".lower()
        if q_low and q_low not in hay:
            continue
        items.append(dict(b))
    items.sort(key=lambda x: (-x["last_ts"], x["id"]))
    total = len(items)
    start = (page - 1) * page_size
    return {"items": items[start:start + page_size], "total": total, "page": page, "page_size": page_size}


def demo_detail(bid: str) -> dict | None:
    belief = next((b for b in DEMO_BELIEFS if b["id"] == bid), None)
    if not belief:
        return None
    det = DEMO_DETAILS.get(bid, {"claim_span": [], "belief_revision": []})
    return {
        "belief": dict(belief),
        "claim_span": list(det["claim_span"]),
        "belief_revision": list(det["belief_revision"]),
    }


def demo_tasks(status: str = "active", page: int = 1, page_size: int = 30) -> dict:
    items = [dict(t) for t in DEMO_TASKS if status == "all" or t["status"] in ("open", "active")]
    total = len(items)
    start = (page - 1) * page_size
    return {"items": items[start:start + page_size], "total": total, "page": page, "page_size": page_size}


def demo_commitments() -> dict:
    in_progress = [dict(t) for t in DEMO_TASKS if t["status"] in ("open", "active")]
    completed = [dict(t) for t in DEMO_TASKS if t["status"] in ("done", "kept", "completed")]
    archived = [dict(t) for t in DEMO_TASKS if t["status"] not in ("open", "active", "done", "kept", "completed")]
    return {
        "in_progress": in_progress,
        "completed": completed,
        "archived": archived,
        "counts": {
            "in_progress": len(in_progress),
            "completed": len(completed),
            "archived": len(archived),
            "total": len(DEMO_TASKS),
        },
    }


def demo_graph() -> dict:
    nodes = []
    edges = []
    tag_ids = {}

    for b in DEMO_BELIEFS:
        is_active = b["status"] == "active"
        node_type = "belief_active" if is_active else "belief_superseded"
        if is_active and b["source"] == "assistant_inference":
            node_type = "belief_inference"
        short_label = b["proposition"][:16] + ("…" if len(b["proposition"]) > 16 else "")
        nodes.append({
            "id": b["id"],
            "label": short_label,
            "full_text": b["proposition"],
            "type": node_type,
            "status": b["status"],
            "source": b["source"],
            "ts": b["last_ts"],
            "revision_count": b.get("revision_count", 0),
            "weight": 1.3 if b.get("revision_count", 0) > 0 else 1.0,
        })
        for tag in b.get("tags", []):
            if tag not in tag_ids:
                tid = f"tag:{tag}"
                tag_ids[tag] = tid
                nodes.append({
                    "id": tid,
                    "label": tag,
                    "full_text": f"主题 / 实体节点：{tag}",
                    "type": "entity",
                    "status": "active",
                    "source": "entity_hub",
                    "ts": b["last_ts"],
                    "revision_count": 0,
                    "weight": 1.5,
                })
            edges.append({
                "source": b["id"],
                "target": tag_ids[tag],
                "kind": "belongs_to",
                "label": "关联主题",
            })

    # 显式因果修订边
    edges.extend([
        {"source": "bel_demo_011", "target": "bel_demo_001", "kind": "revised_to", "label": "因果修订"},
        {"source": "bel_demo_012", "target": "bel_demo_003", "kind": "revised_to", "label": "里程碑修订"},
        {"source": "bel_demo_003", "target": "bel_demo_005", "kind": "related", "label": "架构约束"},
        {"source": "bel_demo_003", "target": "bel_demo_007", "kind": "related", "label": "视觉规范"},
        {"source": "bel_demo_002", "target": "bel_demo_010", "kind": "related", "label": "同一宠物"},
    ])
    return {"nodes": nodes, "edges": edges, "meta": {"node_count": len(nodes), "edge_count": len(edges)}}


def _tokenize_zh(text: str) -> set[str]:
    clean = re.sub(r"[^\w\u4e00-\u9fff]+", " ", (text or "").lower()).strip()
    tokens = set()
    for part in clean.split():
        if len(part) >= 2:
            tokens.add(part)
        if re.search(r"[\u4e00-\u9fff]", part):
            for i in range(len(part) - 1):
                tokens.add(part[i:i + 2])
    return tokens


def demo_recall(query: str, budget: int = 6) -> dict:
    t0 = time.perf_counter()
    q = (query or "").strip()
    if not q:
        return {
            "mode": "demo",
            "query": "",
            "elapsed_ms": 0.4,
            "matched_beliefs": [],
            "matched_quotes": [],
            "injected_snippet": "",
        }
    q_tokens = _tokenize_zh(q)
    scored = []
    for b in DEMO_BELIEFS:
        if b["status"] != "active":
            continue
        hay = b["proposition"] + " " + " ".join(b.get("tags", []))
        b_tokens = _tokenize_zh(hay)
        overlap = q_tokens & b_tokens
        bonus = 0.35 if any(w in hay.lower() for w in q.lower().split() if len(w) >= 2) else 0.0
        score = (len(overlap) / max(1, len(q_tokens))) + bonus
        if score > 0.05:
            scored.append((min(0.99, round(score, 3)), b))

    scored.sort(key=lambda x: (-x[0], -x[1]["last_ts"]))
    top = scored[:max(1, min(budget, 10))]

    matched_beliefs = []
    quotes = []
    for score, b in top:
        det = DEMO_DETAILS.get(b["id"], {"claim_span": [], "belief_revision": []})
        matched_beliefs.append({
            "id": b["id"],
            "proposition": b["proposition"],
            "source": b["source"],
            "score": score,
            "last_ts": b["last_ts"],
            "revision_count": len(det.get("belief_revision", [])),
        })
        for sp in det.get("claim_span", []):
            quotes.append({
                "event_id": sp["event_id"],
                "belief_id": b["id"],
                "quote": sp["quote"],
                "speaker": sp.get("speaker") or "用户",
                "relation": sp.get("relation", "support"),
                "ts": sp["ts"],
            })

    # 严格按时间正序排列原话
    quotes.sort(key=lambda x: x["ts"])

    lines = ["<心智 mode=\"demo\" readonly=\"true\">"]
    if matched_beliefs:
        lines.append("【命中现役信念】")
        for mb in matched_beliefs:
            rev_tag = f"（已修订 {mb['revision_count']} 次）" if mb["revision_count"] else ""
            lines.append(f"- {mb['proposition']}{rev_tag}")
    if quotes:
        lines.append("【按时间正序 · 逐字原话出处】")
        for q_item in quotes[-6:]:
            ts_str = datetime.fromtimestamp(q_item["ts"], _TZ_CN).strftime("%m-%d %H:%M")
            lines.append(f"- [{ts_str}] {q_item['speaker']}：「{q_item['quote']}」")
    lines.append("</心智>")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0 + 1.8, 2)
    return {
        "mode": "demo",
        "query": q,
        "elapsed_ms": elapsed_ms,
        "matched_beliefs": matched_beliefs,
        "matched_quotes": quotes,
        "injected_snippet": "\n".join(lines) if matched_beliefs else "",
    }


DEMO_EVENTS = [
    {
        "id": "evt_demo_216",
        "role": "user",
        "speaker": "林川",
        "ts": _ago(0, 1.5),
        "text": "UI 做成 Linear / Raycast 那种极简风格就行，浅色干净、暗色用哑光深灰，别搞花里胡哨的彩虹渐变和乱晃动效。",
        "source": "chat_session",
    },
    {
        "id": "evt_demo_215",
        "role": "assistant",
        "speaker": "清漪",
        "ts": _ago(0, 1.4),
        "text": "明白，整套界面统一走克制的单色层级，只留必要的状态点和轻量微交互，浅色和哑光暗色两边都对齐。",
        "source": "chat_session",
    },
    {
        "id": "evt_demo_214",
        "role": "user",
        "speaker": "林川",
        "ts": _ago(0, 6),
        "text": "任何网页预览或只读审计工具连接主库都必须带 ?mode=ro 和 PRAGMA query_only=ON，绝对不能写脏 WAL。",
        "source": "tool_verified",
    },
    {
        "id": "evt_demo_213",
        "role": "assistant",
        "speaker": "清漪",
        "ts": _ago(0, 5.9),
        "text": "已经把只读 URI 和 PRAGMA query_only=ON 写进连接封装了，所有接口只放行 GET，跑完也会校验主库文件修改时间零变化。",
        "source": "chat_session",
    },
    {
        "id": "evt_demo_212",
        "role": "user",
        "speaker": "林川",
        "ts": _ago(1, 5),
        "text": "星澜记忆插件 v2.0 改到 2 月 10 号再发吧，先把可视化因果溯源和对话流面板打磨好再开源。",
        "source": "tool_verified",
    },
    {
        "id": "evt_demo_211",
        "role": "assistant",
        "speaker": "清漪",
        "ts": _ago(1, 4.9),
        "text": "好，我把 v2.0 的发布里程碑从 1 月中旬顺延到 2 月 10 日，原来的时间线记录保留在修订历史里方便回看。",
        "source": "chat_session",
    },
    {
        "id": "evt_demo_210",
        "role": "user",
        "speaker": "林川",
        "ts": _ago(2, 4),
        "text": "最近早上不空腹喝冰美式了，胃有点扛不住，改成热燕麦拿铁舒服多了。",
        "source": "chat_session",
    },
    {
        "id": "evt_demo_209",
        "role": "assistant",
        "speaker": "清漪",
        "ts": _ago(2, 3.9),
        "text": "记下啦，以后给你推荐咖啡直接按热燕麦拿铁来，早上先垫一口再喝更稳妥。",
        "source": "chat_session",
    },
    {
        "id": "evt_demo_208",
        "role": "user",
        "speaker": "林川",
        "ts": _ago(3, 5),
        "text": "刚才测了一下本地向量冷启动，全量放内存还是有点重，回头或许可以评估下 SQLite 分片持久化。",
        "source": "chat_session",
    },
    {
        "id": "evt_demo_207",
        "role": "assistant",
        "speaker": "清漪",
        "ts": _ago(3, 4.8),
        "text": "我先把这个方向标成「待核推测」记在备忘里，等你真决定动索引架构时咱们再一起测延迟。",
        "source": "assistant_inference",
    },
    {
        "id": "evt_demo_206",
        "role": "user",
        "speaker": "林川",
        "ts": _ago(4, 9),
        "text": "原来那把红轴敲起来太响了，昨晚换了把 75% 静音茶轴，深夜写代码清静太多，不会吵到家里人。",
        "source": "chat_session",
    },
    {
        "id": "evt_demo_205",
        "role": "assistant",
        "speaker": "清漪",
        "ts": _ago(4, 8.9),
        "text": "75% 配列省桌面，静音茶轴手感也刚好，已帮你更新主力外设记录。",
        "source": "chat_session",
    },
    {
        "id": "evt_demo_204",
        "role": "user",
        "speaker": "林川",
        "ts": _ago(5, 2),
        "text": "团子换了低敏无谷猫粮这周肠胃稳多了，晚上还追着激光笔跑了二十分钟。",
        "source": "chat_session",
    },
    {
        "id": "evt_demo_203",
        "role": "assistant",
        "speaker": "清漪",
        "ts": _ago(5, 1.9),
        "text": "看来这批猫粮很合团子胃口，3 岁正是爱折腾的年纪，记得顺手记下换粮品牌方便下次复购。",
        "source": "chat_session",
    },
    {
        "id": "evt_demo_202",
        "role": "user",
        "speaker": "林川",
        "ts": _ago(6, 1),
        "text": "每周三晚上我基本都在城西球馆打羽毛球，一个半小时，九点半之后才到家。",
        "source": "chat_session",
    },
    {
        "id": "evt_demo_201",
        "role": "user",
        "speaker": "林川",
        "ts": _ago(16, 4),
        "text": "团子每年 4 月中旬要打猫三联加强针，顺便查一下基础血常规；对了，我点面和麻辣烫一律不要香菜和折耳根。",
        "source": "chat_session",
    },
]


def demo_events(q: str = "", limit: int = 50, offset: int = 0) -> dict:
    kw = (q or "").strip().lower()
    items = sorted(DEMO_EVENTS, key=lambda x: (-x["ts"], x["id"]))
    if kw:
        items = [
            e for e in items
            if kw in e["text"].lower()
            or kw in (e.get("speaker") or "").lower()
            or kw in e["id"].lower()
        ]
    total = len(items)
    sliced = items[offset:offset + limit]
    return {
        "mode": "demo",
        "items": sliced,
        "total": total,
        "limit": limit,
        "offset": offset,
        "has_more": offset + len(sliced) < total,
    }
