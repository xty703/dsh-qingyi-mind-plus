# -*- coding: utf-8 -*-
"""清漪纯索引旁路向量检索模块（bge-small-zh-v1.5 ONNX + numpy）。

设计底线：
  1. 旁路数据库 vectors.sqlite **严格不存任何聊天正文或事实正文**，仅存
     doc_key / item_type / ref_ids_json / ts / content_hash / dim / dtype / vec(BLOB)；
  2. 召回时凭 ref_ids 回 mind.sqlite（只读）查出对应有效 belief 或事件原话并组装；
  3. 总开关 QINGYI_VECTOR_ENABLED（默认 "1"，设 "0" 立即静默退回纯原版检索）；
  4. 任何模型/依赖/数据库异常均静默降级（Fail-Open），绝不崩或阻塞对话；
  5. 依赖加载仅探查 D 盘路径，绝不触碰 C 盘系统目录。
"""
from __future__ import annotations

from bisect import insort
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import text_tokens as _tt
from clue_text import excerpt, truncate_clue
from self_model import ACTIVE_BELIEF_SQL, HISTORICAL_EVENTS_SQL, belief_epistemic_kind, recent_session_event_ids

_TZ_CN = timezone(timedelta(hours=8))

# 兼容导出：查询去壳与聚焦统一复用 text_tokens 的单一口径
def _deframe_query(query: str) -> str:
    """去掉通用回忆客套外壳，提取真正主题短语；剥完过短则保留原句。"""
    return _tt.deframe_query(query)


def _focus_query(query: str) -> str:
    """在去壳基础上进一步去掉泛化疑问指代词，聚焦核心主题实体。"""
    return _tt.focus_query(query)


# 识别历史对话中属于「回忆测试/插件自检」的元问句窗口，避免提问撞测试问句霸榜
_META_TEST_WINDOW_RE = re.compile(
    r"(?:再说一句|拿一句试它|给你出错了题|没递[—\-]|插件翻的|重启好了|重问了一遍)"
)
_RECALL_QUESTION_WINDOW_RE = re.compile(
    r"(?:还记得.{1,18}[吗呢？?]|最喜欢哪[个款部家位].{0,8}[吗呢？?]|是谁[？?])"
)
_NOISE_RECEIPT_ONLY_RE = _tt.NOISE_RECEIPT_ONLY_RE
_NOISE_CONTAINS_MARKERS = _tt.NOISE_CONTAINS_MARKERS

DEFAULT_MODEL_DIR = os.environ.get("QINGYI_VECTOR_MODEL_DIR") or str(Path(__file__).resolve().parents[2] / "models" / "bge-small-zh")
DEFAULT_PYDEPS_CANDIDATES = (
    os.environ.get("QINGYI_VECTOR_PYDEPS", "").strip(),
)

_CHAT_SOURCES = ("dsh_chat", "history_chat_backfill")
_SYNTHETIC_NOISE_PREFIXES = _tt.SYNTHETIC_NOISE_PREFIXES
_INTERNAL_EN_STATUS_RE = _tt.INTERNAL_EN_STATUS_RE
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_VECTOR_SCHEMA = """
CREATE TABLE IF NOT EXISTS vec_items (
    doc_key       TEXT PRIMARY KEY,
    item_type     TEXT NOT NULL,
    ref_ids_json  TEXT NOT NULL,
    ts            REAL NOT NULL,
    content_hash  TEXT NOT NULL,
    dim           INTEGER NOT NULL,
    dtype         TEXT NOT NULL DEFAULT 'float16',
    vec           BLOB NOT NULL,
    updated_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vec_type_ts ON vec_items(item_type, ts);
"""

_DEPS_LOCK = threading.Lock()
_DEPS_READY: bool | None = None
_DEPS_ERROR: tuple[type[Exception], str] | None = None
_DEPS_WARNED: bool = False
_NP: Any = None
_ORT: Any = None


def reset_runtime_deps_cache() -> None:
    """重置可选依赖加载缓存（供测试或运行时装包后重试）。"""
    global _DEPS_READY, _DEPS_ERROR, _DEPS_WARNED, _NP, _ORT
    with _DEPS_LOCK:
        _DEPS_READY = None
        _DEPS_ERROR = None
        _DEPS_WARNED = False
        _NP = None
        _ORT = None


def is_enabled() -> bool:
    raw = str(os.getenv("QINGYI_VECTOR_ENABLED", "1")).strip().lower()
    return raw not in ("0", "false", "off", "no", "disabled")


def resolve_vector_db_path(mind_db_path: str | os.PathLike[str] | None = None) -> str:
    override = str(os.getenv("QINGYI_VECTOR_DB_PATH") or "").strip()
    if override:
        return str(Path(override).resolve())
    base = mind_db_path or os.getenv("MIND_DB_PATH")
    if not base:
        raise ValueError("missing mind database path")
    return str(Path(base).resolve().parent / "vectors.sqlite")


def resolve_model_dir() -> Path:
    raw = str(os.getenv("QINGYI_VECTOR_MODEL_DIR") or DEFAULT_MODEL_DIR).strip()
    return Path(raw)


def _ensure_runtime_deps() -> tuple[Any, Any]:
    """懒加载 numpy 与 onnxruntime，缺包时仅从预设站点目录补充 sys.path 并缓存失败态。"""
    global _DEPS_READY, _DEPS_ERROR, _DEPS_WARNED, _NP, _ORT
    if _DEPS_READY is True:
        return _NP, _ORT
    with _DEPS_LOCK:
        if _DEPS_READY is True:
            return _NP, _ORT
        if _DEPS_READY is False:
            assert _DEPS_ERROR is not None
            error_type, message = _DEPS_ERROR
            raise error_type(message)
        candidates: list[str] = []
        env_dir = str(os.getenv("QINGYI_PYDEPS_DIR") or "").strip()
        if env_dir:
            candidates.append(env_dir)
        pydeps = os.getenv("QINGYI_VECTOR_PYDEPS", "").strip()
        candidates.extend([pydeps] if pydeps else DEFAULT_PYDEPS_CANDIDATES)
        for cand in candidates:
            if cand and os.path.isdir(cand) and cand not in sys.path:
                sys.path.append(cand)
        try:
            import numpy as np  # type: ignore
            import onnxruntime as ort  # type: ignore
        except Exception as exc:
            _DEPS_ERROR = (type(exc), str(exc))
            _DEPS_READY = False
            if not _DEPS_WARNED:
                _DEPS_WARNED = True
                try:
                    sys.stderr.write(
                        f"[qingyi-vector] 未安装可选依赖 numpy/onnxruntime，向量路已自动降级为纯词法检索 ({exc})\n"
                    )
                    sys.stderr.flush()
                except Exception:
                    pass
            raise

        _NP = np
        _ORT = ort
        _DEPS_READY = True
        _DEPS_ERROR = None
        return _NP, _ORT



from vector_encoder import BertWordPieceTokenizer, BgeOnnxEncoder, _is_cjk_cp, _is_punct_char  # noqa: E402
from vector_windows import (  # noqa: E402
    _DISPLAY_SHELL_PATTERNS,
    _PUNCT_WS_RE,
    _SESSION_GAP_SECONDS,
    _TRIVIAL_FILLERS,
    _parse_payload,
    _assemble_window_text_for_embedding,
    _build_windows_for_segment,
    _content_hash,
    _format_window_for_recall,
    _is_noise_chat_text,
    _is_trivial_filler,
    _strip_display_shells,
    _window_key,
    build_chat_windows,
)
from vector_hydrate import VectorHydrateMixin  # noqa: E402

_ENCODER_LOCK = threading.Lock()
_ENCODERS: dict[str, BgeOnnxEncoder] = {}


def get_encoder(model_dir: str | os.PathLike[str] | None = None, *, intra_threads: int = 2) -> BgeOnnxEncoder:
    mdir = str(Path(model_dir) if model_dir else resolve_model_dir())
    enc = _ENCODERS.get(mdir)
    if enc is not None:
        return enc
    with _ENCODER_LOCK:
        enc = _ENCODERS.get(mdir)
        if enc is None:
            enc = BgeOnnxEncoder(mdir, intra_threads=intra_threads)
            _ENCODERS[mdir] = enc
        return enc


# ── 文本清洗与句窗切分（仅内存临时拼装用于算向量，绝不写进 vectors.sqlite） ────


def _open_mind_ro(mind_db_path: str) -> sqlite3.Connection | None:
    if not os.path.isfile(mind_db_path):
        return None
    conn = sqlite3.connect(mind_db_path, timeout=8)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA busy_timeout=8000")
    return conn


def _open_vec_db(vec_db_path: str, *, create: bool = True) -> sqlite3.Connection | None:
    if not create and not os.path.isfile(vec_db_path):
        return None
    parent = os.path.dirname(os.path.abspath(vec_db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(vec_db_path, timeout=8)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=8000")
    if create:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError:
            pass
        conn.executescript(_VECTOR_SCHEMA)
    else:
        conn.execute("PRAGMA query_only=ON")
    return conn


def _scope_matches(session: str, allowed_scopes: list[str]) -> bool:
    if not allowed_scopes:
        return True
    if not session:
        return False
    return session in allowed_scopes


class VectorIndex(VectorHydrateMixin):
    """单实例内存矩阵缓存 + SQLite 旁路向量索引。"""

    def __init__(
        self,
        mind_db_path: str | os.PathLike[str],
        *,
        vec_db_path: str | os.PathLike[str] | None = None,
        model_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.mind_db_path = str(Path(mind_db_path).resolve())
        self.vec_db_path = (
            str(Path(vec_db_path).resolve())
            if vec_db_path
            else resolve_vector_db_path(self.mind_db_path)
        )
        self.model_dir = str(Path(model_dir) if model_dir else resolve_model_dir())

        self._lock = threading.RLock()
        self._doc_keys: list[str] = []
        self._key_to_idx: dict[str, int] = {}
        self._item_types: list[str] = []
        self._belief_rows: list[int] = []
        self._ref_ids: list[list[str]] = []
        self._ts_arr: Any = None
        self._mat: Any = None  # float32 (N, D)
        self._dim: int = 512
        self._loaded_sig: tuple[int, int] | None = None
        self._warmup_thread: threading.Thread | None = None

    def _file_sig(self) -> tuple[int, int] | None:
        try:
            st = os.stat(self.vec_db_path)
            # WAL 模式下也把 -wal 大小纳入签名，防止外部进程写入未 checkpoint 时漏刷
            wal_path = self.vec_db_path + "-wal"
            wal_sz = os.path.getsize(wal_path) if os.path.isfile(wal_path) else 0
            return (st.st_mtime_ns, st.st_size + wal_sz)
        except OSError:
            return None

    def warmup_async(self) -> None:
        """在后台线程预热 ONNX 模型与向量矩阵，绝不阻塞 worker 握手启动。"""
        if not is_enabled():
            return
        if not os.path.isfile(self.vec_db_path):
            return
        with self._lock:
            if self._warmup_thread is not None and self._warmup_thread.is_alive():
                return

            def _job() -> None:
                try:
                    get_encoder(self.model_dir)
                    self._ensure_matrix_loaded()
                except Exception:
                    pass

            th = threading.Thread(target=_job, name="qingyi-vec-warmup", daemon=True)
            self._warmup_thread = th
            th.start()

    def _ensure_matrix_loaded(self) -> bool:
        sig = self._file_sig()
        if sig is None:
            return False
        with self._lock:
            if self._mat is not None and self._loaded_sig == sig:
                return len(self._doc_keys) > 0
            np, _ = _ensure_runtime_deps()
            conn = _open_vec_db(self.vec_db_path, create=False)
            if conn is None:
                return False
            try:
                rows = conn.execute(
                    "SELECT doc_key, item_type, ref_ids_json, ts, dim, dtype, vec FROM vec_items ORDER BY ts ASC"
                ).fetchall()
            except sqlite3.OperationalError:
                return False
            finally:
                conn.close()

            if not rows:
                self._doc_keys = []
                self._key_to_idx = {}
                self._item_types = []
                self._belief_rows.clear()
                self._ref_ids = []
                self._ts_arr = np.zeros((0,), dtype=np.float64)
                self._mat = np.zeros((0, self._dim), dtype=np.float32)
                self._loaded_sig = sig
                return False

            doc_keys: list[str] = []
            item_types: list[str] = []
            ref_ids: list[list[str]] = []
            ts_list: list[float] = []
            vecs: list[Any] = []
            dim = int(rows[0]["dim"] or 512)
            for r in rows:
                rdim = int(r["dim"] or dim)
                if rdim != dim:
                    continue
                dtype = np.float16 if str(r["dtype"] or "float16") == "float16" else np.float32
                arr = np.frombuffer(r["vec"], dtype=dtype)
                if arr.shape[0] != dim:
                    continue
                doc_keys.append(str(r["doc_key"]))
                item_types.append(str(r["item_type"]))
                try:
                    refs = json.loads(r["ref_ids_json"])
                    ref_ids.append([str(x) for x in refs] if isinstance(refs, list) else [])
                except Exception:
                    ref_ids.append([])
                ts_list.append(float(r["ts"] or 0.0))
                vecs.append(arr.astype(np.float32, copy=False))

            if not vecs:
                self._doc_keys = []
                self._key_to_idx = {}
                self._item_types = []
                self._belief_rows.clear()
                self._ref_ids = []
                self._ts_arr = np.zeros((0,), dtype=np.float64)
                self._mat = np.zeros((0, dim), dtype=np.float32)
                self._loaded_sig = sig
                return False

            mat = np.vstack(vecs).astype(np.float32, copy=False)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            mat = mat / np.clip(norms, 1e-12, None)

            self._dim = dim
            self._doc_keys = doc_keys
            self._key_to_idx = {k: i for i, k in enumerate(doc_keys)}
            self._item_types = item_types
            self._belief_rows = [i for i, kind in enumerate(item_types) if kind == "belief"]
            self._ref_ids = ref_ids
            self._ts_arr = np.asarray(ts_list, dtype=np.float64)
            self._mat = np.ascontiguousarray(mat, dtype=np.float32)
            self._loaded_sig = sig
            return True

    def _upsert_rows(self, items: list[dict[str, Any]], *, batch_size: int = 32) -> int:
        """批量计算向量并落盘（仅存索引与 float16 BLOB，绝不存正文），同步更新内存矩阵。"""
        if not items or not is_enabled():
            return 0
        # 按 doc_key 同批去重（保留最后一条），杜绝同批重复新键导致内存矩阵越界失配
        deduped: dict[str, dict[str, Any]] = {}
        for it in items:
            deduped[str(it["doc_key"])] = it
        items = list(deduped.values())
        np, _ = _ensure_runtime_deps()
        enc = get_encoder(self.model_dir)
        texts = [str(it["text"]) for it in items]
        vecs_f32 = enc.encode(texts, batch_size=batch_size, max_length=384)
        vecs_f16 = vecs_f32.astype(np.float16)
        now = time.time()

        conn = _open_vec_db(self.vec_db_path, create=True)
        assert conn is not None
        try:
            with conn:
                conn.executemany(
                    "INSERT INTO vec_items "
                    "(doc_key, item_type, ref_ids_json, ts, content_hash, dim, dtype, vec, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'float16', ?, ?) "
                    "ON CONFLICT(doc_key) DO UPDATE SET "
                    "item_type=excluded.item_type, ref_ids_json=excluded.ref_ids_json, "
                    "ts=excluded.ts, content_hash=excluded.content_hash, dim=excluded.dim, "
                    "dtype=excluded.dtype, vec=excluded.vec, updated_at=excluded.updated_at",
                    [
                        (
                            str(it["doc_key"]),
                            str(it["item_type"]),
                            json.dumps(list(it["ref_ids"]), ensure_ascii=False),
                            float(it["ts"]),
                            str(it["content_hash"]),
                            int(enc.dim),
                            sqlite3.Binary(vecs_f16[idx].tobytes()),
                            now,
                        )
                        for idx, it in enumerate(items)
                    ],
                )
        finally:
            conn.close()

        # 若内存矩阵已加载，做增量 O(1) 刷新，避免全量重载
        with self._lock:
            if self._mat is not None and self._dim == enc.dim:
                new_vecs = []
                for idx, it in enumerate(items):
                    dk = str(it["doc_key"])
                    v = vecs_f16[idx].astype(np.float32)
                    nrm = float(np.linalg.norm(v))
                    if nrm > 1e-12:
                        v = v / nrm
                    pos = self._key_to_idx.get(dk)
                    kind = str(it["item_type"])
                    if pos is not None:
                        if kind != self._item_types[pos]:
                            if kind == "belief":
                                insort(self._belief_rows, pos)
                            elif self._item_types[pos] == "belief":
                                self._belief_rows.remove(pos)
                        self._item_types[pos] = kind
                        self._ref_ids[pos] = [str(x) for x in it["ref_ids"]]
                        self._ts_arr[pos] = float(it["ts"])
                        self._mat[pos] = v
                    else:
                        if kind == "belief":
                            self._belief_rows.append(len(self._doc_keys))
                        self._key_to_idx[dk] = len(self._doc_keys)
                        self._doc_keys.append(dk)
                        self._item_types.append(kind)
                        self._ref_ids.append([str(x) for x in it["ref_ids"]])
                        self._ts_arr = np.append(self._ts_arr, float(it["ts"]))
                        new_vecs.append(v)
                if new_vecs:
                    add_mat = np.vstack(new_vecs).astype(np.float32)
                    self._mat = (
                        np.ascontiguousarray(np.vstack([self._mat, add_mat]))
                        if self._mat.shape[0] > 0
                        else np.ascontiguousarray(add_mat)
                    )
                self._loaded_sig = self._file_sig()
        return len(items)

    # ── 增量自动更新入口 ──────────────────────────────────────────────

    def remove_beliefs(self, belief_ids: list[str]) -> None:
        """同步退役旧向量。即使临时关闭编码，也清理已有旁路库。"""
        if not belief_ids or not os.path.isfile(self.vec_db_path):
            return
        with self._lock:
            conn = sqlite3.connect(Path(self.vec_db_path).as_uri() + "?mode=rw", uri=True)
            try:
                with conn:
                    conn.executemany("DELETE FROM vec_items WHERE doc_key=? AND item_type='belief'",
                                     [(f"belief:{bid}",) for bid in belief_ids])
            finally:
                conn.close()
            # 避免随后的增量 upsert 把带旧行的矩阵重新标成最新。
            self._mat = self._loaded_sig = None
            self._key_to_idx.clear()
            self._doc_keys.clear()
            self._item_types.clear()
            self._belief_rows.clear()
            self._ref_ids.clear()
            self._ts_arr = None

    def on_belief_upserted(self, belief_id: str) -> bool:
        """在 commit_belief / revise_belief 成功后轻量增量写入向量（~2ms，失败静默）。"""
        if not is_enabled() or not belief_id:
            return False
        try:
            conn = _open_mind_ro(self.mind_db_path)
            if conn is None:
                return False
            try:
                row = conn.execute(
                    f"SELECT b.* FROM belief b WHERE b.id=? AND {ACTIVE_BELIEF_SQL}",
                    (str(belief_id),),
                ).fetchone()
            finally:
                conn.close()
            if not row or str(row["status"] or "") != "active":
                return False
            prop = str(row["proposition"] or "").strip()
            if not prop:
                return False
            item = {
                "doc_key": f"belief:{row['id']}",
                "item_type": "belief",
                "ref_ids": [str(row["id"])],
                "ts": float(row["last_ts"] or time.time()),
                "content_hash": _content_hash(prop),
                "text": prop,
            }
            self._upsert_rows([item], batch_size=1)
            return True
        except Exception:
            return False

    def on_events_recorded(self, event_ids: list[str]) -> int:
        """在 record_turn 落账新事件后，顺手与同场最近 1~2 条对话拼窗并增量入向量库（失败静默）。"""
        if not is_enabled() or not event_ids:
            return 0
        try:
            clean_ids = [str(e).strip() for e in event_ids if str(e or "").strip()]
            if not clean_ids:
                return 0
            conn = _open_mind_ro(self.mind_db_path)
            if conn is None:
                return 0
            try:
                ph = ",".join("?" for _ in clean_ids)
                new_rows = conn.execute(
                    f"SELECT id, kind, ts, session, source, payload FROM event "
                    f"WHERE id IN ({ph}) ORDER BY ts ASC, id ASC",
                    clean_ids,
                ).fetchall()
                if not new_rows:
                    return 0
                sess = str(new_rows[0]["session"] or "")
                min_ts = float(new_rows[0]["ts"]) - _SESSION_GAP_SECONDS
                max_ts = float(new_rows[-1]["ts"])
                # 取该会话里当前新事件及之前最多 4 条相邻聊天事件，保证拼出完整滑窗
                src_ph = ",".join("?" for _ in _CHAT_SOURCES)
                tail_rows = conn.execute(
                    f"SELECT e.id, e.kind, e.ts, e.session, e.source, e.payload, e.visibility FROM event e "
                    f"WHERE e.session=? AND e.source IN ({src_ph}) "
                    f"AND e.kind IN ('private_message','group_message') "
                    f"AND e.ts>=? AND e.ts<=? "
                    f"AND NOT EXISTS (SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id) "
                    f"ORDER BY e.ts DESC, e.id DESC LIMIT 6",
                    [sess, *_CHAT_SOURCES, min_ts, max_ts],
                ).fetchall()
            finally:
                conn.close()

            eligible: list[dict[str, Any]] = []
            for r in reversed(tail_rows):
                pl = _parse_payload(r["payload"])
                if pl.get("synthetic") or pl.get("evidence_origin") == "verification":
                    continue
                speaker = str(pl.get("speaker") or "")
                txt = str(pl.get("text") or "").strip()
                if _is_noise_chat_text(txt, speaker) or _is_trivial_filler(txt):
                    continue
                eligible.append(
                    {
                        "id": str(r["id"]),
                        "ts": float(r["ts"]),
                        "session": str(r["session"] or ""), "session_id": pl.get("session_id"),
                        "kind": r["kind"], "visibility": r["visibility"], "source": r["source"],
                        "speaker": speaker,
                        "text": txt,
                    }
                )
            if not eligible:
                return 0

            # 只保留包含新 event_id 的句窗
            new_id_set = set(clean_ids)
            wins = [
                w
                for w in build_chat_windows(eligible)
                if any(eid in new_id_set for eid in w["ref_ids"])
            ]
            if not wins:
                return 0
            return self._upsert_rows(wins, batch_size=len(wins))
        except Exception:
            return 0

    # ── 全量初始化 / 增量同步 ─────────────────────────────────────────

    def rebuild_all(
        self,
        *,
        batch_size: int = 64,
        force: bool = False,
        intra_threads: int = 4,
    ) -> dict[str, Any]:
        """全量扫描 mind.sqlite（只读）构建/同步 vectors.sqlite（不存任何正文）。"""
        t0 = time.perf_counter()
        if not is_enabled():
            return {"ok": False, "reason": "vector_disabled"}
        mconn = _open_mind_ro(self.mind_db_path)
        if mconn is None:
            return {"ok": False, "reason": "mind_db_not_found"}

        try:
            # 1) 有效 belief
            b_rows = mconn.execute(
                "SELECT b.id, b.proposition, b.last_ts FROM belief b "
                f"WHERE {ACTIVE_BELIEF_SQL} "
                "ORDER BY b.last_ts ASC, b.id ASC"
            ).fetchall()
            desired: list[dict[str, Any]] = []
            belief_count = 0
            for r in b_rows:
                prop = str(r["proposition"] or "").strip()
                if not prop:
                    continue
                desired.append(
                    {
                        "doc_key": f"belief:{r['id']}",
                        "item_type": "belief",
                        "ref_ids": [str(r["id"])],
                        "ts": float(r["last_ts"] or 0.0),
                        "content_hash": _content_hash(prop),
                        "text": prop,
                    }
                )
                belief_count += 1

            # 2) 聊天事件（dsh_chat + history_chat_backfill）
            src_ph = ",".join("?" for _ in _CHAT_SOURCES)
            e_rows = mconn.execute(
                f"SELECT e.id, e.ts, e.session, e.source, e.payload, e.kind, e.visibility FROM event e "
                f"WHERE e.source IN ({src_ph}) AND e.kind IN ('private_message','group_message') "
                f"AND NOT EXISTS (SELECT 1 FROM evidence_retraction r WHERE r.event_id=e.id) "
                f"ORDER BY e.ts ASC, e.id ASC",
                list(_CHAT_SOURCES),
            ).fetchall()
        finally:
            mconn.close()

        eligible_events: list[dict[str, Any]] = []
        skipped_noise = 0
        skipped_filler = 0
        for r in e_rows:
            pl = _parse_payload(r["payload"])
            if pl.get("synthetic") or pl.get("evidence_origin") == "verification":
                skipped_noise += 1
                continue
            speaker = str(pl.get("speaker") or "")
            txt = str(pl.get("text") or "").strip()
            if _is_noise_chat_text(txt, speaker):
                skipped_noise += 1
                continue
            if _is_trivial_filler(txt):
                skipped_filler += 1
                continue
            eligible_events.append(
                {
                    "id": str(r["id"]),
                    "ts": float(r["ts"]),
                    "session": str(r["session"] or ""), "session_id": pl.get("session_id"),
                    "kind": r["kind"], "visibility": r["visibility"], "source": r["source"],
                    "speaker": speaker,
                    "text": txt,
                }
            )

        windows = build_chat_windows(eligible_events)
        desired.extend(windows)
        desired_map = {it["doc_key"]: it for it in desired}

        # 读取已有 content_hash，未变动的跳过，已失效的清理
        vconn = _open_vec_db(self.vec_db_path, create=True)
        assert vconn is not None
        try:
            existing = {
                str(r["doc_key"]): str(r["content_hash"])
                for r in vconn.execute("SELECT doc_key, content_hash FROM vec_items").fetchall()
            }
            stale_keys = [k for k in existing if k not in desired_map]
            if stale_keys:
                with vconn:
                    for i in range(0, len(stale_keys), 500):
                        chunk = stale_keys[i : i + 500]
                        ph = ",".join("?" for _ in chunk)
                        vconn.execute(f"DELETE FROM vec_items WHERE doc_key IN ({ph})", chunk)
        finally:
            vconn.close()

        to_embed = [
            it
            for it in desired
            if force or existing.get(it["doc_key"]) != it["content_hash"]
        ]

        # 初始化编码器（批量建索引时允许 4 线程加速）
        get_encoder(self.model_dir, intra_threads=intra_threads)
        embedded = 0
        if to_embed:
            chunk_sz = max(batch_size * 4, 256)
            for start in range(0, len(to_embed), chunk_sz):
                embedded += self._upsert_rows(
                    to_embed[start : start + chunk_sz], batch_size=batch_size
                )

        # 强制刷一次内存缓存
        with self._lock:
            self._loaded_sig = None
        self._ensure_matrix_loaded()

        file_bytes = os.path.getsize(self.vec_db_path) if os.path.isfile(self.vec_db_path) else 0
        elapsed_s = round(time.perf_counter() - t0, 2)
        return {
            "ok": True,
            "vec_db_path": self.vec_db_path,
            "belief_vectors": belief_count,
            "raw_chat_events": len(e_rows),
            "eligible_chat_events": len(eligible_events),
            "skipped_noise": skipped_noise,
            "skipped_filler": skipped_filler,
            "chat_window_vectors": len(windows),
            "total_vectors": len(desired),
            "newly_embedded": embedded,
            "stale_removed": len(stale_keys),
            "file_size_bytes": file_bytes,
            "file_size_mb": round(file_bytes / (1024 * 1024), 2),
            "elapsed_sec": elapsed_s,
        }

    def prune_noise_vectors(self) -> dict[str, Any]:
        """只读扫描 mind.sqlite，仅从 vectors.sqlite 清理系统噪音事件对应的 chat_window 索引（绝不修改 mind.sqlite）。"""
        if not os.path.isfile(self.vec_db_path) or not os.path.isfile(self.mind_db_path):
            return {"ok": False, "reason": "db_missing", "removed": 0}
        vconn = _open_vec_db(self.vec_db_path, create=False)
        mconn = _open_mind_ro(self.mind_db_path)
        if vconn is None or mconn is None:
            if vconn is not None:
                vconn.close()
            if mconn is not None:
                mconn.close()
            return {"ok": False, "reason": "open_failed", "removed": 0}
        try:
            v_rows = vconn.execute(
                "SELECT doc_key, ref_ids_json FROM vec_items WHERE item_type='chat_window'"
            ).fetchall()
        finally:
            vconn.close()

        doc_refs: list[tuple[str, list[str]]] = []
        all_eids: set[str] = set()
        for r in v_rows:
            try:
                refs = [str(x) for x in json.loads(r["ref_ids_json"] or "[]")]
            except Exception:
                refs = []
            doc_refs.append((str(r["doc_key"]), refs))
            all_eids.update(refs)

        noise_eids: set[str] = set()
        retracted_eids: set[str] = set()
        existing_eids: set[str] = set()
        eid_list = list(all_eids)
        try:
            for i in range(0, len(eid_list), 500):
                chunk = eid_list[i : i + 500]
                ph = ",".join("?" for _ in chunk)
                for er in mconn.execute(
                    f"SELECT id, payload FROM event WHERE id IN ({ph})", chunk
                ).fetchall():
                    eid = str(er["id"])
                    existing_eids.add(eid)
                    pl = _parse_payload(er["payload"])
                    if pl.get("synthetic") or pl.get("evidence_origin") == "verification":
                        noise_eids.add(eid)
                        continue
                    sp = str(pl.get("speaker") or "")
                    txt = str(pl.get("text") or "").strip()
                    if _is_noise_chat_text(txt, sp):
                        noise_eids.add(eid)
                for rr in mconn.execute(
                    f"SELECT event_id FROM evidence_retraction WHERE event_id IN ({ph})", chunk
                ).fetchall():
                    retracted_eids.add(str(rr["event_id"]))
        finally:
            mconn.close()

        bad_eids = noise_eids | retracted_eids
        remove_keys: list[str] = []
        for dk, refs in doc_refs:
            if not refs:
                remove_keys.append(dk)
                continue
            # 仅清理整窗均为噪音/已撤回/不存在事件的索引条目，不误删包含正常对话的混合窗口
            if all(eid in bad_eids or eid not in existing_eids for eid in refs):
                remove_keys.append(dk)

        if remove_keys:
            wconn = _open_vec_db(self.vec_db_path, create=True)
            assert wconn is not None
            try:
                with wconn:
                    for i in range(0, len(remove_keys), 500):
                        chunk = remove_keys[i : i + 500]
                        ph = ",".join("?" for _ in chunk)
                        wconn.execute(f"DELETE FROM vec_items WHERE doc_key IN ({ph})", chunk)
            finally:
                wconn.close()
            with self._lock:
                self._loaded_sig = None
            self._ensure_matrix_loaded()

        return {
            "ok": True,
            "checked_windows": len(doc_refs),
            "noise_events": len(noise_eids),
            "removed": len(remove_keys),
        }

    # ── 语义 Top-K 检索 + 回 mind.sqlite 水合 ─────────────────────────

    def belief_cosines(self, belief_id: str, candidate_ids: list[str]) -> dict[str, float]:
        """Compare normalized belief rows directly, without encoding again or ranking chats."""
        if not is_enabled() or not candidate_ids or not self._ensure_matrix_loaded():
            return {}
        with self._lock:
            query = self._key_to_idx.get(f"belief:{belief_id}")
            if query is None:
                return {}
            positions = {bid: self._key_to_idx[f"belief:{bid}"] for bid in candidate_ids
                         if f"belief:{bid}" in self._key_to_idx}
            if not positions:
                return {}
            scores = self._mat[list(positions.values())] @ self._mat[query]
            return dict(zip(positions, scores.tolist()))

    def query_belief_cosines(self, query: str, *, as_of_time: float, focus: str = "") -> dict[str, float]:
        """工具查询只比较 belief，沿用预热的归一化矩阵、文件水位和编码器。"""
        if not is_enabled() or not query or not self._ensure_matrix_loaded():
            return {}
        enc = get_encoder(self.model_dir)
        if focus:
            # 两个方向的单位向量取归一化中心，仍用真实余弦，不叠加词法奖励。
            np, _ = _ensure_runtime_deps()
            q = enc.encode([query, focus], batch_size=1, max_length=256).sum(axis=0)
            q /= max(float(np.linalg.norm(q)), 1e-12)
        else:
            q = enc.encode([query], batch_size=1, max_length=256)[0]
        with self._lock:
            positions = [i for i in self._belief_rows
                         if self._ref_ids[i] and self._ts_arr[i] <= as_of_time + 1.0]
            if not positions:
                return {}
            scores = self._mat[positions] @ q
            return {self._ref_ids[i][0]: min(1.0, float(score)) for i, score in zip(positions, scores)
                    if math.isfinite(score) and score <= 1.000001}

    def search_items(
        self,
        query: str,
        *,
        allowed_scopes: list[str] | None = None,
        as_of_time: float | None = None,
        exclude_session_id: str | None = None,
        same_session_exclude_recent_turns: int | None = None,
        recovery_terms=(),
        time_constraints: dict[str, Any] | None = None,
        top_k: int = 24,
        min_score: float = 0.30,
    ) -> list[dict[str, Any]]:
        """执行旁路向量 Top-K 检索并回 mind.sqlite 组装 R01 兼容检索对象。"""
        if not is_enabled():
            return []
        q = str(query or "").strip()
        if not q:
            return []
        if not os.path.isfile(self.vec_db_path):
            return []

        try:
            if not self._ensure_matrix_loaded():
                return []
            np, _ = _ensure_runtime_deps()
            enc = get_encoder(self.model_dir)
            d1 = _deframe_query(q)
            d2 = _focus_query(q)
            is_q = _tt.is_question_query(q)
            if d1 != d2:
                q_vecs = enc.encode([d1, d2], batch_size=2, max_length=256)
                use_dual = True
            else:
                q_vec = enc.encode([d1], batch_size=1, max_length=256)[0]
                use_dual = False

            with self._lock:
                mat = self._mat
                ts_arr = self._ts_arr
                doc_keys = self._doc_keys
                item_types = self._item_types
                ref_ids = self._ref_ids
                if mat is None or mat.shape[0] == 0:
                    return []
                if use_dual:
                    scores = 0.40 * (mat @ q_vecs[0]) + 0.60 * (mat @ q_vecs[1])
                else:
                    scores = mat @ q_vec

                n = scores.shape[0]
                as_of = float(as_of_time) if as_of_time is not None else time.time()
                mask = ts_arr <= (as_of + 1.0)
                if isinstance(time_constraints, dict):
                    nb = time_constraints.get("not_before")
                    na = time_constraints.get("not_after")
                    if isinstance(nb, (int, float)) and not isinstance(nb, bool):
                        mask &= ts_arr >= float(nb)
                    if isinstance(na, (int, float)) and not isinstance(na, bool):
                        mask &= ts_arr <= float(na)

                masked_scores = np.where(mask, scores, -2.0)
                # 多取候选（top ~320）供水合后做批内 IDF 精排、同场次共振与多样性去重、当前窗口排除
                raw_k = min(n, max(top_k * 10, 320))
                if raw_k < n:
                    part_idx = np.argpartition(masked_scores, -raw_k)[-raw_k:]
                    order = part_idx[np.argsort(masked_scores[part_idx])[::-1]]
                else:
                    order = np.argsort(masked_scores)[::-1]

                raw_hits: list[dict[str, Any]] = []
                for idx in order:
                    sc = float(masked_scores[idx])
                    if sc < min_score:
                        break
                    raw_hits.append(
                        {
                            "doc_key": doc_keys[idx],
                            "item_type": item_types[idx],
                            "ref_ids": ref_ids[idx],
                            "ts": float(ts_arr[idx]),
                            "score": sc,
                            "vec": mat[idx],
                        }
                    )

            if not raw_hits:
                return []

            return self._hydrate_hits(
                raw_hits,
                query=d2,
                is_question=is_q,
                allowed_scopes=list(allowed_scopes or []),
                as_of_time=as_of,
                exclude_session_id=str(exclude_session_id or "").strip(),
                same_session_exclude_recent_turns=same_session_exclude_recent_turns,
                recovery_terms=recovery_terms,
                top_k=top_k,
            )
        except Exception:
            return []



_INDEX_LOCK = threading.Lock()
_INDICES: dict[str, VectorIndex] = {}


def get_index(mind_db_path: str | os.PathLike[str] | None = None) -> VectorIndex:
    base = mind_db_path or os.getenv("MIND_DB_PATH")
    if not base:
        raise ValueError("missing mind database path")
    db = str(Path(base).resolve())
    idx = _INDICES.get(db)
    if idx is not None:
        return idx
    with _INDEX_LOCK:
        idx = _INDICES.get(db)
        if idx is None:
            idx = VectorIndex(db)
            _INDICES[db] = idx
        return idx
