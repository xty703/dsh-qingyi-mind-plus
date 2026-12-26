# -*- coding: utf-8 -*-
"""清漪第二波精准检索与防刷屏升级 —— 6 题只读实测验收脚本（绝不写 mind.sqlite）。"""
from __future__ import annotations

import os
import sqlite3
import sys
import time
from pathlib import Path

_ENGINE_DIR = str(Path(__file__).resolve().parent)
_CORE_DIR = str(Path(__file__).resolve().parent / "qingyi_core")
for _p in (_ENGINE_DIR, _CORE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vector_index as vi  # noqa: E402
from mind_service import MindService  # noqa: E402

CUR_SID = "session-81a8e261-6ce4-4ead-9574-a56c77c4633b"

QUERIES = [
    ("Q1", "那你还记得我最喜欢哪款手游吗", ("崩铁",), ("11-13",)),
    ("Q2", "那你还记得你之前特别想看的那个电影吗", ("迷失东京",), ()),
    ("Q3", "你还记得你之前送我的一个小礼物吗", ("小幽灵", "五块七"), ()),
    ("Q4", "你还记得我前段时间玩儿哪个手游，让你帮我查攻略吗", ("篮球少女", "12000"), ()),
    ("Q5", "那台玩 3A 会过热黑屏的老家伙", ("2080Ti", "水冷"), ()),
    ("Q6", "咱俩之前打过一个赌", ("打赌", "11-09"), ()),
]


def main() -> int:
    mind_db = os.environ.get("MIND_DB_PATH", "./mind.sqlite")
    os.environ["QINGYI_VECTOR_ENABLED"] = "1"

    # 验证只读：记录验收前 mind.sqlite 的 mtime 和 size
    st_before = os.stat(mind_db)

    svc = MindService(mind_db)
    t_warm = time.perf_counter()
    vi.get_encoder()
    vi.get_index(mind_db)._ensure_matrix_loaded()
    vi.get_encoder().encode(["预热"], batch_size=1, max_length=32)
    print(f"Warmup: {(time.perf_counter() - t_warm) * 1000:.1f} ms")

    all_passed = True
    for tag, q, must_kws, forbid_dominate in QUERIES:
        # 每题用独立的 session 模拟独立首次提问，但排除当前真实会话 CUR_SID 的近期内容
        # 注意：prepare_context 内部用 exclude_session_id=session_id，所以我们传 CUR_SID 并关闭冷却（或每次清状态），
        # 以精确模拟线上在 CUR_SID 中首次问出这道题时的 prepare_context(session_id=CUR_SID) 自动递送 Top 4！
        svc._session_inject_state.clear()
        t0 = time.perf_counter()
        prep = svc.prepare_context(
            q,
            session_id=CUR_SID,
            recall_budget=4,
            attention_budget=0,
            include_emotion=False,
            apply_session_cooldown=True,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ctx_text = prep.get("context_text") or ""
        bullets = [ln for ln in ctx_text.splitlines() if ln.startswith("- [")]

        print(f"\n[{tag}] {q}")
        print(f"  elapsed={ms} ms | recall_count={prep.get('recall_count')} | ids={prep.get('recall_ids')}")
        for i, b in enumerate(bullets, 1):
            print(f"  #{i} {b[:140]}")

        joined = "\n".join(bullets)
        missing = [kw for kw in must_kws if kw.lower() not in joined.lower()]
        # Q6 接受 2026-11-09 或 11-09
        ok = not missing
        if tag == "Q1":
            n_1113 = sum(1 for b in bullets if "11-13" in b or "哪个选手" in b)
            if n_1113 >= 2:
                ok = False
                missing.append(f"11-13_dominate({n_1113})")
        if not ok:
            all_passed = False
        print(f"  Verdict: {'PASS' if ok else 'FAIL'} (expected={must_kws}, missing={missing})")

    # 额外验证同会话防刷屏冷却 + mind_recall 不受限
    print("\n=== 同会话防刷屏冷却 & 显式 recall 不受限实测 ===")
    svc._session_inject_state.clear()
    q_cool = "那你还记得我最喜欢哪款手游吗"
    r1 = svc.prepare_context(q_cool, session_id=CUR_SID, recall_budget=4, attention_budget=0, include_emotion=False)
    r2 = svc.prepare_context(q_cool, session_id=CUR_SID, recall_budget=4, attention_budget=0, include_emotion=False)
    r3 = svc.prepare_context(q_cool, session_id=CUR_SID, recall_budget=4, attention_budget=0, include_emotion=False)
    r4 = svc.prepare_context(q_cool, session_id=CUR_SID, recall_budget=4, attention_budget=0, include_emotion=False)
    # 再推进 3 轮（T5、T6 消耗冷却，T7 时 T1 4 条均已达 2 次上限，绝不再出现）
    r5 = svc.prepare_context(q_cool, session_id=CUR_SID, recall_budget=4, attention_budget=0, include_emotion=False)
    r6 = svc.prepare_context(q_cool, session_id=CUR_SID, recall_budget=4, attention_budget=0, include_emotion=False)
    r7 = svc.prepare_context(q_cool, session_id=CUR_SID, recall_budget=4, attention_budget=0, include_emotion=False)
    r_explicit = svc.prepare_context(
        q_cool, session_id=CUR_SID, recall_budget=4, attention_budget=0, include_emotion=False, apply_session_cooldown=False
    )
    print("  Turn 1 ids:", r1["recall_ids"])
    print("  Turn 2 ids (cooldown, no overlap with T1):", r2["recall_ids"])
    print("  Turn 3 ids (cooldown):", r3["recall_ids"])
    print("  Turn 4 ids (T1 eligible for 2nd time):", r4["recall_ids"])
    print("  Turn 7 ids (T1 exhausted >=2, never repeats):", r7["recall_ids"])
    print("  Explicit mind_recall ids (unrestricted):", r_explicit["recall_ids"])

    # 确认 T1 与 T2 零重叠、T1 在 T7 达上限后不再出现、显式 recall 仍能命中崩铁
    t1_set, t2_set, t7_set = set(r1["recall_ids"]), set(r2["recall_ids"]), set(r7["recall_ids"])
    cool_ok = (
        len(t1_set & t2_set) == 0
        and len(t1_set & t7_set) == 0
        and ("崩铁" in r_explicit["context_text"])
    )
    print("  Cooldown & Explicit Verdict:", "PASS" if cool_ok else "FAIL")
    if not cool_ok:
        all_passed = False

    st_after = os.stat(mind_db)
    print(f"\nmind.sqlite untouched check: size_same={st_before.st_size == st_after.st_size}, mtime_same={st_before.st_mtime_ns == st_after.st_mtime_ns}")
    print("ALL_PASSED:", all_passed)
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
