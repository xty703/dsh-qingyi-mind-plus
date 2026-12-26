# -*- coding: utf-8 -*-
"""清漪本地向量检索微创升级 —— 4 题实测验收脚本（只读检索，不改写线上库）。"""
from __future__ import annotations

import json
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

QUERIES = [
    (
        "你还记得我前段时间玩儿哪个手游，让你帮我查攻略吗",
        ("篮球少女", "12000"),
    ),
    (
        "那台玩 3A 会过热黑屏的老家伙",
        ("2080Ti", "水冷"),
    ),
    (
        "咱俩之前打过一个赌",
        ("打赌", "2026-11-09"),
    ),
    (
        "我的猫叫什么",
        ("团子",),
    ),
]


def main() -> int:
    mind_db = os.environ.get("MIND_DB_PATH", "./mind.sqlite")
    vec_db = os.environ.get("QINGYI_VECTOR_DB_PATH", "./vectors.sqlite")

    print("=== 1. vectors.sqlite 索引统计与无正文审计 ===")
    vconn = sqlite3.connect(f"file:{vec_db}?mode=ro", uri=True)
    cols = [r[1] for r in vconn.execute("PRAGMA table_info(vec_items)").fetchall()]
    by_type = dict(vconn.execute("SELECT item_type, COUNT(*) FROM vec_items GROUP BY item_type").fetchall())
    total_vecs = sum(by_type.values())
    vconn.close()
    vec_size_mb = round(os.path.getsize(vec_db) / (1024 * 1024), 2)
    print(f"Path: {vec_db}")
    print(f"Columns (strictly no text): {cols}")
    print(f"Total vectors: {total_vecs} | breakdown: {by_type} | file size: {vec_size_mb} MB")

    print("\n=== 2. 预热 MindService + ONNX + 向量矩阵 ===")
    os.environ["QINGYI_VECTOR_ENABLED"] = "1"
    svc = MindService(mind_db)
    t_warm0 = time.perf_counter()
    vi.get_encoder()
    vi.get_index(mind_db)._ensure_matrix_loaded()
    # 跑一次空/预热推理消除首次 ONNX JIT 抖动
    vi.get_encoder().encode(["预热"], batch_size=1, max_length=32)
    print(f"Warmup elapsed: {(time.perf_counter() - t_warm0) * 1000:.1f} ms")

    print("\n=== 3. 4 道验收题真实检索结果（Top 4 + 单次耗时） ===")
    all_passed = True
    for idx, (q, must_keywords) in enumerate(QUERIES, start=1):
        t0 = time.perf_counter()
        res = svc.search_memory(q, budget=4, max_chars=2400, max_expanded=0)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        vec_ms = ((res.get("provenance") or {}).get("vector") or {}).get("elapsed_ms", 0.0)

        seeds = res.get("seeds") or []
        selected = res.get("selected") or []
        seed_map = {str(s.get("object_id") or ""): s for s in seeds}

        print(f"\n[Q{idx}] {q}")
        print(f"  total_elapsed_ms={elapsed_ms} ms (vector_stage_ms={vec_ms} ms) | selected={len(selected)}")
        combined_top4 = ""
        for r_idx, item in enumerate(selected[:4], start=1):
            oid = str(item.get("id") or "")
            sm_item = seed_map.get(oid) or {}
            m = sm_item.get("match") or {}
            txt = str(item.get("text") or "").replace("\n", " ")
            combined_top4 += "\n" + txt
            print(
                f"  #{r_idx} [{oid}] kind={item.get('object_kind') or item.get('kind')} "
                f"rrf={m.get('rrf_score')} lex_rk={m.get('lex_rank')} "
                f"vec_rk={m.get('vec_rank')} cos={m.get('vector_score')}"
            )
            print(f"      {txt[:190]}")

        # 也验证 prepare_context 输出的 <心智>
        p_t0 = time.perf_counter()
        prep = svc.prepare_context(q, recall_budget=4, attention_budget=2, include_emotion=False)
        prep_ms = round((time.perf_counter() - p_t0) * 1000.0, 2)
        print(f"  prepare_context elapsed={prep_ms} ms | recall_count={prep.get('recall_count')} | ids={prep.get('recall_ids')}")

        missing = [kw for kw in must_keywords if kw.lower() not in combined_top4.lower()]
        hit_any = any(kw.lower() in combined_top4.lower() for kw in must_keywords)
        # 检查是否命中核心关键词
        status = "PASS" if (not missing or (idx == 3 and "打赌" in combined_top4 and ("11-09" in combined_top4 or "11月9" in combined_top4 or "11 月 9" in combined_top4))) else "CHECK"
        if status != "PASS":
            all_passed = False
        print(f"  Verdict: {status} (expected={must_keywords}, missing={missing}, hit_any={hit_any})")

    print("\n=== 4. 开关回退测试 (QINGYI_VECTOR_ENABLED=0) ===")
    os.environ["QINGYI_VECTOR_ENABLED"] = "0"
    t0 = time.perf_counter()
    off_res = svc.search_memory("我的猫叫什么", budget=4, max_expanded=0)
    off_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(
        f"  vector.enabled={off_res['provenance']['vector']['enabled']} | "
        f"elapsed={off_ms} ms | top1={(off_res['selected'][0]['text'][:80] if off_res['selected'] else '')}"
    )
    os.environ["QINGYI_VECTOR_ENABLED"] = "1"

    print("\nALL_PASSED:", all_passed)
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
