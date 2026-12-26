# -*- coding: utf-8 -*-
"""清漪旁路向量 + RRF 检索 4 题实测验收脚本（只读访问线上 mind.sqlite 与 vectors.sqlite）。"""
from __future__ import annotations

import os
import sqlite3
import sys
import time
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent
ENGINE_DIR = PLUGIN_DIR / "engine"
CORE_DIR = ENGINE_DIR / "qingyi_core"
for p in (str(ENGINE_DIR), str(CORE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import vector_index as vi  # noqa: E402
from mind_service import MindService  # noqa: E402

QUERIES = [
    ("Q1-篮球少女/12000分", "你还记得我前段时间玩儿哪个手游，让你帮我查攻略吗"),
    ("Q2-2080Ti/水冷干了", "那台玩 3A 会过热黑屏的老家伙"),
    ("Q3-11月9号打赌", "咱俩之前打过一个赌"),
    ("Q4-团子", "我的猫叫什么"),
]


def main() -> int:
    db_path = os.environ.get("MIND_DB_PATH", "./mind.sqlite")
    vec_path = os.environ.get("QINGYI_VECTOR_DB_PATH", "./vectors.sqlite")

    # 1. 库统计与无正文核验
    mconn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    total_events = mconn.execute("SELECT COUNT(*) FROM event").fetchone()[0]
    backfill_events = mconn.execute("SELECT COUNT(*) FROM event WHERE source='history_chat_backfill'").fetchone()[0]
    dsh_events = mconn.execute("SELECT COUNT(*) FROM event WHERE source='dsh_chat'").fetchone()[0]
    active_beliefs = mconn.execute("SELECT COUNT(*) FROM belief WHERE status='active'").fetchone()[0]
    mconn.close()

    vconn = sqlite3.connect(f"file:{vec_path}?mode=ro", uri=True)
    vcols = [r[1] for r in vconn.execute("PRAGMA table_info(vec_items)").fetchall()]
    vcounts = dict(vconn.execute("SELECT item_type, COUNT(*) FROM vec_items GROUP BY item_type").fetchall())
    vtotal = sum(vcounts.values())
    vconn.close()
    vsize_mb = round(os.path.getsize(vec_path) / (1024 * 1024), 2)

    print("=== 库统计 ===")
    print(f"mind.sqlite: active_beliefs={active_beliefs}, total_events={total_events} (dsh_chat={dsh_events}, history_chat_backfill={backfill_events})")
    print(f"vectors.sqlite: total={vtotal}, by_type={vcounts}, size={vsize_mb} MB, columns={vcols}")

    # 2. 预热模型与内存矩阵（模拟常驻 worker 热态）
    os.environ["QINGYI_VECTOR_ENABLED"] = "1"
    svc = MindService(db_path)
    t_warm0 = time.perf_counter()
    vi.get_encoder()
    vi.get_index(db_path)._ensure_matrix_loaded()
    # 跑一次空预热推理
    svc.search_memory("预热查询", budget=4, max_expanded=0)
    print(f"热态预热完成: {(time.perf_counter() - t_warm0) * 1000:.1f} ms\n")

    # 3. 逐题实测（调用真实 search_memory + prepare_context 接口）
    for label, q in QUERIES:
        t0 = time.perf_counter()
        sr = svc.search_memory(q, budget=4, max_expanded=0)
        ms_search = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        ctx = svc.prepare_context(q, recall_budget=4, attention_budget=0, include_emotion=False)
        ms_ctx = round((time.perf_counter() - t1) * 1000.0, 2)

        vprov = (sr.get("provenance") or {}).get("vector") or {}
        print(f"================ {label} ================")
        print(f"Query: {q}")
        print(f"Latency: search_memory={ms_search} ms (vector_part={vprov.get('elapsed_ms')} ms, vec_hits={vprov.get('hits')}) | prepare_context={ms_ctx} ms")
        print("--- search_memory Top-4 ---")
        for i, item in enumerate((sr.get("selected") or [])[:4], start=1):
            oid = item.get("id")
            okind = item.get("object_kind") or ("belief" if str(oid).startswith("bel_") else "event")
            score = item.get("score")
            txt = str(item.get("text") or "").replace("\n", " ")[:180]
            print(f"  #{i} [{okind}][{oid}][score={score}] {txt}")
        print("--- prepare_context 线索 ---")
        for ln in (ctx.get("context_text") or "").splitlines():
            if ln.startswith("- ["):
                print(f"  {ln}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
