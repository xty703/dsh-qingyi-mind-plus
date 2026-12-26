"""Run with python -X utf8 tests/verify_post_tool.py [directory containing mind.sqlite and vectors.sqlite].

Only raw file reads touch the source. All SQLite connections target read-only temporary copies.
"""
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from mind_service import MindService, _tool_query, mr
from worker import _dispatch
import vector_index


CASES = [
    ("大肥鱼也装上记忆宫殿了！dsh-memo-brain v1.0 开源介绍",
     "今天本喵把自己的记忆宫殿正式打包送给大肥鱼了，专为DeepSeek Harness打造，零外部依赖，"
     "挂载无头MCP秒连亚毫秒级记忆库，支持反重力与DSH双端共享记忆宫殿，自动过滤闲聊只留硬事实"),
    ("Codex、Claude 防封指南（2026）：账号风控解析、KYC 验证与订阅避坑",
     "最近code叉和cloud风控又升级了，伪住宅IP容易连坐，U卡订阅导致封号，cloud风控严格千万别碰U卡"),
    ("电影里的菜都是真的吗？国宴大厨点评美食电影",
     "美食电影里眼花缭乱的刀工，国宴主厨林大厨拉片点评厨房安全，油锅遇水爆炸，拿菜刀刀背朝前，迷迭香烤火鸡和炒泡面"),
    ("", "Gemini 天文学 银河系 星球探险 望远镜 星云 宇宙红移"),
]


def snapshot(source, dest):
    # Include committed WAL pages, and let SQLite reconstruct shared memory only in the temp dir.
    def signature():
        files = [source / (db + suffix) for db in ("mind.sqlite", "vectors.sqlite") for suffix in ("", "-wal")]
        return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in files if p.exists()}

    before = signature()
    for path in before:
        shutil.copyfile(path, dest / path.name)
    if signature() != before:
        raise RuntimeError("Source changed during copy. Retry with a stable snapshot.")


def verify(db):
    with patch.object(MindService, "init_db"):
        svc = MindService(db)
    index = vector_index.get_index(db)
    ctx = mr.context_for(svc.session_scope, "calibration", budget=100000)
    rows, problem = mr.retrieval_objects._cognition_items(ctx)
    if problem:
        raise RuntimeError(problem)
    facts = {row["object_id"]: row["restatement"] for row in mr._tool_candidates(rows, ctx, set())}
    print(f"Valid beliefs {len(facts)}, default minimum cosine {mr._TOOL_MIN_COS}")
    passed = True
    for label, (title, text) in zip("ABCD", CASES):
        body = json.dumps(dict(bvid="BV1Ignored", title=title, text=text), ensure_ascii=False) if title else text
        query, focus = mr._tool_vector_query(_tool_query(body))
        scores = index.query_belief_cosines(query, as_of_time=ctx["as_of_time"], focus=focus)
        ranked = sorted(facts.keys() & scores.keys(), key=scores.get, reverse=True)
        print(f"{label}  indexed {len(ranked)}")
        for bid in ranked[:5]:
            print(f"  {bid}  {scores[bid]:.6f}  {facts[bid][:36].replace(chr(10), ' ')}")
        result = _dispatch(svc, "recall_for_tool", {"body": body})
        with patch.dict(os.environ, QINGYI_VECTOR_ENABLED="0"):
            lexical = svc.recall_for_tool(body)["recall_ids"]
        block = result["context_text"]
        ids = result["recall_ids"]
        print(f"  lexical {lexical}, combined {ids}")
        if label == "A":
            ok = "清漪" in block and "记忆插件" in block
        elif label == "B":
            ok = "Claude" in block and "风控" in block
        else:
            ok = not ids and not block
        passed &= ok and len(ranked) >= 5 and len(ids) <= 2 and len(block.encode()) <= 700
    return passed


def main(source):
    with tempfile.TemporaryDirectory(prefix="qingyi-tool-") as tmp:
        dest = Path(tmp).resolve()
        db, vec = dest / "mind.sqlite", dest / "vectors.sqlite"
        snapshot(source, dest)
        connect = sqlite3.connect

        def readonly(path, **kwargs):
            path = Path(path).resolve()
            if path not in (db, vec):
                raise ValueError("Unexpected SQLite path")
            conn = connect(path.as_uri() + "?mode=ro", uri=True, **kwargs)
            conn.execute("PRAGMA query_only=ON")
            return conn

        for path in (db, vec):
            with closing(readonly(path)) as conn:
                if conn.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise RuntimeError("Snapshot failed SQLite validation")
        with patch.object(sqlite3, "connect", readonly), patch.dict(
            os.environ, QINGYI_VECTOR_DB_PATH=str(vec), QINGYI_VECTOR_ENABLED="1",
            QINGYI_PRIVATE_CHAT_DIR=tmp, QINGYI_TOOL_MIN_COS=str(mr._TOOL_MIN_COS)
        ):
            return 0 if verify(db) else 1


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MIND_DATA_DIR", "./data"))))
