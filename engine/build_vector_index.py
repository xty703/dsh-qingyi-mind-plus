# -*- coding: utf-8 -*-
r"""全量初始化 / 增量同步清漪旁路向量索引（vectors.sqlite）。

只读扫描 mind.sqlite，仅将 doc_key / item_type / ref_ids_json / ts / content_hash / vec(BLOB)
落盘到 vectors.sqlite，绝不存任何聊天正文或事实正文。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ENGINE_DIR = str(Path(__file__).resolve().parent)
_CORE_DIR = str(Path(__file__).resolve().parent / "qingyi_core")
for _p in (_ENGINE_DIR, _CORE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vector_index as vi  # noqa: E402


def main() -> int:
    default_db = os.getenv("MIND_DB_PATH") or str(Path(__file__).resolve().parent.parent / "data" / "mind.sqlite")
    parser = argparse.ArgumentParser(description="Build/sync Qingyi sidecar vector index")
    parser.add_argument("--db", default=default_db)
    parser.add_argument("--vec-db", default="")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    idx = vi.VectorIndex(args.db, vec_db_path=args.vec_db or None)
    rep = idx.rebuild_all(
        batch_size=args.batch_size,
        force=args.force,
        intra_threads=args.threads,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
