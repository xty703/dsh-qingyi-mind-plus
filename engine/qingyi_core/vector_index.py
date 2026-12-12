# -*- coding: utf-8 -*-
"""清漪纯索引旁路向量检索模块（bge-small-zh-v1.5 ONNX + numpy）。

设计底线：
  1. 旁路数据库 vectors.sqlite **严格不存任何聊天正文或事实正文**，仅存
     doc_key / item_type / ref_ids_json / ts / content_hash / dim / dtype / vec(BLOB)；
  2. 召回时凭 ref_ids 回 mind.sqlite（只读）查出对应有效 belief 或事件原话并组装；
  3. 总开关 QINGYI_VECTOR_ENABLED（默认 "1"，设 "0" 立即静默退回纯原版检索）；
  4. 任何模型/依赖/数据库异常均静默降级（Fail-Open），绝不崩或阻塞对话；
  5. 依赖加载按标准 Python 环境与可选环境变量 QINGYI_PYDEPS_DIR 解析，无硬编码本机路径。
"""
from __future__ import annotations

import hashlib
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
_DISPLAY_SHELL_PATTERNS = (
    re.compile(r"（\s*这台机器[^）]*）?"),
    re.compile(r"\(\s*这台机器[^)]*\)?"),
    re.compile(r"（\s*原文里的【】已换成[^）]*）?"),
    re.compile(r"【\s*/?QQ[^】]*】"),
    re.compile(r"\[/?QQ\]", re.IGNORECASE),
    re.compile(r"^(?:[一二两三四五六七八九十\d]+条已发出（[^）]*）[。.\s]*)+"),
)
_NOISE_CONTAINS_MARKERS = _tt.NOISE_CONTAINS_MARKERS

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_DIR = str(_PLUGIN_ROOT / "models" / "bge-small-zh")
DEFAULT_PYDEPS_CANDIDATES: tuple[str, ...] = ()

_CHAT_SOURCES = ("dsh_chat", "history_chat_backfill")
_SESSION_GAP_SECONDS = 1800.0  # 相邻 30 分钟内视作同一场对话

# 无意义超短水词（仅在清洗后整句命中时过滤，避免噪音句窗占向量库）
_TRIVIAL_FILLERS = frozenset(
    {
        "嗯",
        "嗯嗯",
        "嗯哼",
        "哦",
        "哦哦",
        "噢",
        "啊",
        "好",
        "好的",
        "好呀",
        "好哒",
        "好嘞",
        "行",
        "行吧",
        "行呀",
        "对",
        "对呀",
        "对的",
        "是的",
        "是呀",
        "哈哈",
        "哈哈哈",
        "哈哈哈哈",
        "哈哈哈哈哈",
        "嘿嘿",
        "呵呵",
        "收到",
        "明白",
        "ok",
        "okay",
        "yes",
        "no",
        "1",
        "在吗",
        "在不在",
        "晚安",
        "早安",
        "拜拜",
        "再见",
        "谢谢",
        "谢啦",
        "没了",
        "没有",
        "没事",
        "没事儿",
    }
)

_PUNCT_WS_RE = re.compile(r"[\s\W_]+", re.UNICODE)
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
_DEPS_ERROR: BaseException | None = None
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
    base = str(mind_db_path or os.getenv("MIND_DB_PATH") or (_PLUGIN_ROOT / "data" / "mind.sqlite"))
    return str(Path(base).resolve().parent / "vectors.sqlite")


def resolve_model_dir() -> Path:
    raw = str(os.getenv("QINGYI_VECTOR_MODEL_DIR") or DEFAULT_MODEL_DIR).strip()
    return Path(raw)


def _ensure_runtime_deps() -> tuple[Any, Any]:
    """懒加载 numpy 与 onnxruntime，缺包时缓存失败态并静默降级为纯词法检索。"""
    global _DEPS_READY, _DEPS_ERROR, _DEPS_WARNED, _NP, _ORT
    if _DEPS_READY is True:
        return _NP, _ORT
    if _DEPS_READY is False:
        assert _DEPS_ERROR is not None
        raise _DEPS_ERROR
    with _DEPS_LOCK:
        if _DEPS_READY is True:
            return _NP, _ORT
        if _DEPS_READY is False:
            assert _DEPS_ERROR is not None
            raise _DEPS_ERROR
        candidates: list[str] = []
        env_dir = str(os.getenv("QINGYI_PYDEPS_DIR") or "").strip()
        if env_dir:
            candidates.append(env_dir)
        candidates.extend(DEFAULT_PYDEPS_CANDIDATES)
        for cand in candidates:
            if cand and os.path.isdir(cand) and cand not in sys.path:
                sys.path.append(cand)
        try:
            import numpy as np  # type: ignore
            import onnxruntime as ort  # type: ignore
        except Exception as exc:
            _DEPS_READY = False
            _DEPS_ERROR = exc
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


def _is_cjk_cp(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
    )


def _is_punct_char(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


class BertWordPieceTokenizer:
    """零二进制依赖的纯 Python BERT WordPiece 分词器（直接读 vocab.txt）。

    说明：bge-small-zh-v1.5 词表继承 bert-base-chinese（拉丁字母全为小写，如 '3a'/'ti'），
    默认 lower=True 防止英文型号（RTX/2080Ti/3A）落入 [UNK]。
    """

    def __init__(self, vocab_path: str | os.PathLike[str], *, do_lower_case: bool = True) -> None:
        self.vocab: dict[str, int] = {}
        with open(vocab_path, "r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                tok = line.rstrip("\r\n")
                if tok:
                    self.vocab[tok] = idx
        self.do_lower_case = do_lower_case
        self.pad_id = self.vocab.get("[PAD]", 0)
        self.unk_id = self.vocab.get("[UNK]", 100)
        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)
        self._wordpiece_cache: dict[str, list[int]] = {}

    def _basic_tokenize(self, text: str) -> list[str]:
        chars: list[str] = []
        lower = self.do_lower_case
        for ch in str(text or ""):
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD:
                continue
            cat = unicodedata.category(ch)
            if cat in ("Cc", "Cf"):
                continue
            if ch.isspace() or cat == "Zs":
                chars.append(" ")
            elif _is_cjk_cp(cp):
                chars.append(" ")
                chars.append(ch)
                chars.append(" ")
            else:
                chars.append(ch.lower() if lower else ch)
        tokens: list[str] = []
        for piece in "".join(chars).split():
            buf: list[str] = []
            for ch in piece:
                if _is_punct_char(ch):
                    if buf:
                        tokens.append("".join(buf))
                        buf = []
                    tokens.append(ch)
                else:
                    buf.append(ch)
            if buf:
                tokens.append("".join(buf))
        return tokens

    def _wordpiece(self, token: str) -> list[int]:
        cached = self._wordpiece_cache.get(token)
        if cached is not None:
            return cached
        if len(token) == 1:
            res = [self.vocab.get(token, self.unk_id)]
        elif token in self.vocab:
            res = [self.vocab[token]]
        elif len(token) > 100:
            res = [self.unk_id]
        else:
            start = 0
            sub_ids: list[int] = []
            bad = False
            n = len(token)
            while start < n:
                end = n
                found = None
                while start < end:
                    sub = token[start:end] if start == 0 else "##" + token[start:end]
                    tid = self.vocab.get(sub)
                    if tid is not None:
                        found = tid
                        break
                    end -= 1
                if found is None:
                    bad = True
                    break
                sub_ids.append(found)
                start = end
            res = [self.unk_id] if bad else sub_ids
        if len(self._wordpiece_cache) < 50_000:
            self._wordpiece_cache[token] = res
        return res

    def encode(self, text: str, *, max_length: int = 384) -> list[int]:
        limit = max(4, min(512, int(max_length)))
        ids = [self.cls_id]
        cap = limit - 1
        for tok in self._basic_tokenize(text):
            ids.extend(self._wordpiece(tok))
            if len(ids) >= cap:
                ids = ids[:cap]
                break
        ids.append(self.sep_id)
        return ids

    def encode_batch(self, texts: list[str], *, max_length: int = 384) -> tuple[Any, Any, Any]:
        np, _ = _ensure_runtime_deps()
        seqs = [self.encode(t, max_length=max_length) for t in texts]
        max_len = max((len(s) for s in seqs), default=2)
        n = len(seqs)
        input_ids = np.full((n, max_len), self.pad_id, dtype=np.int64)
        attention_mask = np.zeros((n, max_len), dtype=np.int64)
        token_type_ids = np.zeros((n, max_len), dtype=np.int64)
        for i, seq in enumerate(seqs):
            ln = len(seq)
            input_ids[i, :ln] = seq
            attention_mask[i, :ln] = 1
        return input_ids, attention_mask, token_type_ids


class BgeOnnxEncoder:
    """bge-small-zh-v1.5 量化 ONNX 编码器（CLS pooling + L2 归一化，512 维）。"""

    def __init__(self, model_dir: str | os.PathLike[str], *, intra_threads: int = 2) -> None:
        np, ort = _ensure_runtime_deps()
        self._np = np
        self.model_dir = Path(model_dir)
        vocab_path = self.model_dir / "vocab.txt"
        onnx_path = self.model_dir / "onnx" / "model_quantized.onnx"
        if not onnx_path.is_file():
            onnx_path = self.model_dir / "model_quantized.onnx"
        if not vocab_path.is_file():
            raise FileNotFoundError(f"vocab.txt not found: {vocab_path}")
        if not onnx_path.is_file():
            raise FileNotFoundError(f"model_quantized.onnx not found: {onnx_path}")

        self.dim = 512
        cfg_path = self.model_dir / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.dim = int(cfg.get("hidden_size") or 512)
            except Exception:
                self.dim = 512

        self.tokenizer = BertWordPieceTokenizer(vocab_path, do_lower_case=True)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_threads))
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_names = {i.name for i in self.session.get_inputs()}

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        max_length: int = 384,
    ) -> Any:
        np = self._np
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out_chunks = []
        bs = max(1, int(batch_size))
        for start in range(0, len(texts), bs):
            batch = texts[start : start + bs]
            input_ids, attention_mask, token_type_ids = self.tokenizer.encode_batch(
                batch, max_length=max_length
            )
            feeds: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = token_type_ids
            raw = self.session.run(None, feeds)[0]
            # CLS pooling + L2 normalize
            cls_vecs = np.asarray(raw[:, 0, :], dtype=np.float32)
            norms = np.linalg.norm(cls_vecs, axis=-1, keepdims=True)
            cls_vecs = cls_vecs / np.clip(norms, 1e-12, None)
            out_chunks.append(cls_vecs)
        return np.vstack(out_chunks) if len(out_chunks) > 1 else out_chunks[0]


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


def _strip_display_shells(text: str) -> str:
    s = str(text or "").strip()
    if not s:
        return ""
    for pat in _DISPLAY_SHELL_PATTERNS:
        s = pat.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def _is_noise_chat_text(text: str, speaker: str = "") -> bool:
    s = str(text or "").strip()
    if not s:
        return True
    if _tt.is_synthetic_noise_text(s):
        return True
    if "上下文已压缩" in s and ("✂" in s or len(s) < 120):
        return True
    if s.startswith("【事实表静默收尾】"):
        return True
    if re.match(r"^\[agy\]", s, re.IGNORECASE):
        return True
    if speaker in ("assistant", "self", "agent") or not speaker:
        if _tt.is_en_bridge_noise_text(s):
            return True
    return False


def _is_trivial_filler(text: str) -> bool:
    s = str(text or "").strip()
    if not s:
        return True
    core = _PUNCT_WS_RE.sub("", s).lower()
    if len(core) <= 1:
        return True
    if core in _TRIVIAL_FILLERS:
        return True
    return False


def _content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:16]


def _assemble_window_text_for_embedding(events: list[dict[str, Any]]) -> str:
    """临时在内存中拼装句窗文本用于算向量（不落盘）。"""
    parts: list[str] = []
    per_msg_cap = 340 if len(events) >= 2 else 480
    total = 0
    for ev in events:
        t = re.sub(r"\s+", " ", str(ev.get("text") or "")).strip()
        if not t:
            continue
        if len(t) > per_msg_cap:
            t = t[:per_msg_cap]
        parts.append(t)
        total += len(t)
        if total >= 540:
            break
    return "\n".join(parts)


def _format_window_for_recall(events: list[dict[str, Any]], max_len: int = 220) -> str:
    """召回时从 mind.sqlite 原话动态拼装干净可读片段。"""
    if not events:
        return ""
    ts = events[0].get("ts")
    ts_tag = ""
    if ts:
        try:
            ts_tag = f"[{datetime.fromtimestamp(float(ts), _TZ_CN).strftime('%m-%d %H:%M')}] "
        except Exception:
            ts_tag = ""

    n = len(events)
    per_cap = max(65, (max_len - len(ts_tag) - 6 * n) // max(1, n))
    pieces: list[str] = []
    for ev in events:
        raw = _strip_display_shells(str(ev.get("text") or ""))
        if not raw:
            continue
        sp = str(ev.get("speaker") or "")
        owner_label = os.getenv("QINGYI_OWNER_LABEL", "用户")
        self_label = os.getenv("QINGYI_SELF_LABEL", "助手")
        prefix = f"{owner_label}：" if sp == "owner" else (f"{self_label}：" if sp in ("assistant", "self", "agent") else "")
        avail = max(40, per_cap - len(prefix))
        if len(raw) > avail:
            raw = raw[: avail - 1].rstrip("，,；; ") + "…"
        pieces.append(f"{prefix}{raw}")
    joined = " / ".join(pieces)
    full = f"{ts_tag}{joined}" if joined else ""
    if len(full) > max_len:
        full = full[: max_len - 1].rstrip("，,；; ") + "…"
    return full


def _build_windows_for_segment(segment: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """在同一场对话（相邻 ≤30 分钟）内构建 2~3 条、约 300~500 字、带 1 条重叠的滑窗。"""
    n = len(segment)
    if n == 0:
        return []
    if n == 1:
        ev = segment[0]
        if len(str(ev.get("text") or "")) < 6:
            return []
        txt = _assemble_window_text_for_embedding([ev])
        return [
            {
                "doc_key": f"cw:{ev['id']}:{ev['id']}",
                "item_type": "chat_window",
                "ref_ids": [ev["id"]],
                "ts": float(ev["ts"]),
                "content_hash": _content_hash(txt),
                "text": txt,
            }
        ]

    windows: list[dict[str, Any]] = []
    i = 0
    while i < n:
        win: list[dict[str, Any]] = [segment[i]]
        char_len = min(len(segment[i]["text"]), 340)
        j = i + 1
        while j < n and len(win) < 3:
            next_len = min(len(segment[j]["text"]), 340)
            # 至少尽量凑满 2 条；第 3 条若合并后在 520 字内则纳入
            if len(win) == 1 or (char_len + next_len <= 520):
                win.append(segment[j])
                char_len += next_len
                j += 1
            else:
                break

        txt = _assemble_window_text_for_embedding(win)
        if txt:
            windows.append(
                {
                    "doc_key": f"cw:{win[0]['id']}:{win[-1]['id']}",
                    "item_type": "chat_window",
                    "ref_ids": [e["id"] for e in win],
                    "ts": float(win[-1]["ts"]),
                    "content_hash": _content_hash(txt),
                    "text": txt,
                }
            )
        if j >= n:
            break
        # 带 1 条重叠滑窗：如果本窗 3 条则步进 2，如果 2 条则步进 1
        step = max(1, len(win) - 1)
        i += step
    return windows


def build_chat_windows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把按时间排好序的干净聊天事件切成句窗列表。"""
    if not events:
        return []
    windows: list[dict[str, Any]] = []
    seg: list[dict[str, Any]] = []
    prev_ts: float | None = None
    prev_session: str | None = None
    for ev in events:
        ts = float(ev["ts"])
        sess = str(ev.get("session") or "")
        if seg and (sess != prev_session or (prev_ts is not None and ts - prev_ts > _SESSION_GAP_SECONDS)):
            windows.extend(_build_windows_for_segment(seg))
            seg = []
        seg.append(ev)
        prev_ts = ts
        prev_session = sess
    if seg:
        windows.extend(_build_windows_for_segment(seg))
    return windows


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


def _parse_payload(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def _event_matches_session_id(item: dict[str, Any], payload: dict[str, Any], exclude_session_id: str) -> bool:
    if not exclude_session_id:
        return False
    if str(item.get("session") or "").strip() == exclude_session_id:
        return True
    pl_sid = str(payload.get("session_id") or "").strip()
    if pl_sid and pl_sid == exclude_session_id:
        return True
    turn_id = str(payload.get("turn_id") or "").strip()
    if turn_id and (turn_id == exclude_session_id or turn_id.startswith(exclude_session_id + ":")):
        return True
    dedupe = str(item.get("dedupe") or "").strip()
    if dedupe and dedupe.startswith("turn:" + exclude_session_id + ":"):
        return True
    return False


def _scope_matches(session: str, allowed_scopes: list[str]) -> bool:
    if not allowed_scopes:
        return True
    if not session:
        return False
    return any(session == sc or session.startswith(sc.rstrip(":") + ":") for sc in allowed_scopes)


class VectorIndex:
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
                    if pos is not None:
                        self._item_types[pos] = str(it["item_type"])
                        self._ref_ids[pos] = [str(x) for x in it["ref_ids"]]
                        self._ts_arr[pos] = float(it["ts"])
                        self._mat[pos] = v
                    else:
                        self._key_to_idx[dk] = len(self._doc_keys)
                        self._doc_keys.append(dk)
                        self._item_types.append(str(it["item_type"]))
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
                    "SELECT id, proposition, last_ts, status FROM belief WHERE id=?",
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
                    f"SELECT e.id, e.kind, e.ts, e.session, e.source, e.payload FROM event e "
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
                        "session": str(r["session"] or ""),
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
                "WHERE b.status='active' AND NOT EXISTS "
                "(SELECT 1 FROM cognition_invalidation i WHERE i.kind='belief' AND i.object_id=b.id) "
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
                f"SELECT e.id, e.ts, e.session, e.source, e.payload FROM event e "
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
                    "session": str(r["session"] or ""),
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

    def search_items(
        self,
        query: str,
        *,
        allowed_scopes: list[str] | None = None,
        as_of_time: float | None = None,
        exclude_session_id: str | None = None,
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
                top_k=top_k,
            )
        except Exception:
            return []

    def _hydrate_hits(
        self,
        raw_hits: list[dict[str, Any]],
        *,
        query: str = "",
        is_question: bool = False,
        allowed_scopes: list[str],
        as_of_time: float,
        exclude_session_id: str,
        top_k: int,
        episode_window_seconds: float = 3600.0,
        cosine_dedup_threshold: float = 0.78,
    ) -> list[dict[str, Any]]:
        """凭 ref_ids 回 mind.sqlite（只读）取出真实文本，做安全过滤 + 加权 IDF 精排 + 同场次共振/去重 + 余弦去重。"""
        conn = _open_mind_ro(self.mind_db_path)
        if conn is None:
            return []

        want_beliefs: list[str] = []
        want_events: list[str] = []
        for h in raw_hits:
            if h["item_type"] == "belief":
                want_beliefs.extend(h["ref_ids"])
            elif h["item_type"] == "chat_window":
                want_events.extend(h["ref_ids"])

        want_beliefs = list(dict.fromkeys(want_beliefs))
        want_events = list(dict.fromkeys(want_events))

        belief_map: dict[str, dict[str, Any]] = {}
        event_map: dict[str, dict[str, Any]] = {}
        retracted_events: set[str] = set()
        invalidated_beliefs: set[str] = set()
        bel_ev_map: dict[str, list[str]] = {}
        bel_span_map: dict[str, list[dict[str, Any]]] = {}

        try:
            if want_beliefs:
                ph = ",".join("?" for _ in want_beliefs)
                for r in conn.execute(
                    f"SELECT * FROM belief WHERE id IN ({ph}) AND status='active'",
                    want_beliefs,
                ).fetchall():
                    belief_map[str(r["id"])] = dict(r)
                for r in conn.execute(
                    f"SELECT object_id FROM cognition_invalidation WHERE kind='belief' AND object_id IN ({ph})",
                    want_beliefs,
                ).fetchall():
                    invalidated_beliefs.add(str(r["object_id"]))
                for r in conn.execute(
                    f"SELECT belief_id, event_id FROM belief_evidence "
                    f"WHERE relation='support' AND belief_id IN ({ph})",
                    want_beliefs,
                ).fetchall():
                    bid = str(r["belief_id"])
                    eid = str(r["event_id"])
                    bel_ev_map.setdefault(bid, []).append(eid)
                    want_events.append(eid)
                for r in conn.execute(
                    f"SELECT * FROM claim_span WHERE belief_id IN ({ph}) ORDER BY event_id, span_start",
                    want_beliefs,
                ).fetchall():
                    bel_span_map.setdefault(str(r["belief_id"]), []).append(dict(r))

            want_events = list(dict.fromkeys(want_events))
            if want_events:
                ph = ",".join("?" for _ in want_events)
                for r in conn.execute(
                    f"SELECT id, kind, ts, session, visibility, source, payload, dedupe, created "
                    f"FROM event WHERE id IN ({ph})",
                    want_events,
                ).fetchall():
                    event_map[str(r["id"])] = dict(r)
                for r in conn.execute(
                    f"SELECT event_id FROM evidence_retraction WHERE event_id IN ({ph})",
                    want_events,
                ).fetchall():
                    retracted_events.add(str(r["event_id"]))
        finally:
            conn.close()

        # 第一阶段：校验并构造全部有效候选对象（暂不截断，保留完整原话与向量供精排和去重）
        candidates: list[dict[str, Any]] = []
        seen_object_ids: set[str] = set()

        for h in raw_hits:
            itype = h["item_type"]
            sim = round(float(h["score"]), 4)
            vec = h.get("vec")

            if itype == "belief":
                if not h["ref_ids"]:
                    continue
                bid = h["ref_ids"][0]
                if bid in seen_object_ids or bid in invalidated_beliefs:
                    continue
                brow = belief_map.get(bid)
                if not brow:
                    continue
                refs = bel_ev_map.get(bid) or []
                live_refs: list[str] = []
                sessions: list[str] = []
                visibilities: list[str] = []
                for eid in refs:
                    if eid in retracted_events:
                        continue
                    erow = event_map.get(eid)
                    if not erow:
                        continue
                    pl = _parse_payload(erow.get("payload"))
                    if pl.get("synthetic") or pl.get("evidence_origin") == "verification":
                        continue
                    live_refs.append(eid)
                    if erow.get("session"):
                        sessions.append(str(erow["session"]))
                    visibilities.append(str(erow.get("visibility") or "private"))
                if refs and not live_refs:
                    continue
                uniq_sessions = sorted(set(s for s in sessions if s))
                src_sess = uniq_sessions[0] if uniq_sessions else "cognition"
                if allowed_scopes and uniq_sessions:
                    if not all(_scope_matches(s, allowed_scopes) for s in uniq_sessions):
                        continue
                spans = [s for s in (bel_span_map.get(bid) or []) if str(s["event_id"]) in live_refs]
                legacy = bool(brow.get("is_legacy"))
                epistemic = "inferred" if legacy or not spans else "reported"
                vis = (
                    "private"
                    if "private" in visibilities or not visibilities
                    else ("group" if "group" in visibilities else "public")
                )
                prop = _strip_display_shells(str(brow.get("proposition") or ""))
                # 已入库核验的 belief 不走聊天英文启发式过滤，仅拦截明确系统合成壳
                if not prop or _tt.is_synthetic_noise_text(prop) or re.match(r"^\[agy\]", prop, re.IGNORECASE):
                    continue
                seen_object_ids.add(bid)
                item = {
                    "object_id": bid,
                    "object_kind": "belief",
                    "store": "cognition",
                    "revision": hashlib.sha1(
                        f"{prop}|{brow.get('last_ts')}".encode("utf-8", "ignore")
                    ).hexdigest()[:14],
                    "restatement": prop,
                    "source_session": src_sess,
                    "source_sessions": uniq_sessions,
                    "visibility": vis,
                    "epistemic_kind": epistemic,
                    "occurred_at": brow.get("first_ts"),
                    "recorded_at": brow.get("last_ts"),
                    "root_source_ids": list(live_refs),
                    "evidence_spans": [
                        {
                            "event_id": s["event_id"],
                            "quote": s["quote"],
                            "span_start": s["span_start"],
                            "span_end": s["span_end"],
                            "source_revision": s["source_revision"],
                            "match_kind": s["match_kind"],
                        }
                        for s in spans
                    ],
                    "legacy": legacy,
                    "validity": "valid" if live_refs else "unknown",
                    "current": True,
                    "scope_basis": "source_event" if uniq_sessions else "archive",
                    "match": {
                        "clues": ["belief", "vector"],
                        "score_parts": {"grounded": 1.0 if spans else 0.0, "vector": sim},
                        "vector_score": sim,
                    },
                }
                full_text = prop + " " + " ".join(str(s.get("quote") or "") for s in spans)
                candidates.append(
                    {
                        "sim": sim,
                        "eff": sim,
                        "ts": float(brow.get("first_ts") or brow.get("last_ts") or h.get("ts") or 0.0),
                        "session": src_sess,
                        "kind": "belief",
                        "raw_text": full_text,
                        "txt_l": full_text.lower(),
                        "events": [],
                        "vec": vec,
                        "hit_terms": set(),
                        "item": item,
                    }
                )

            elif itype == "chat_window":
                ref_ids = h["ref_ids"]
                if not ref_ids:
                    continue
                win_events: list[dict[str, Any]] = []
                for eid in ref_ids:
                    if eid in retracted_events:
                        continue
                    erow = event_map.get(eid)
                    if not erow:
                        continue
                    if float(erow.get("ts") or 0.0) > as_of_time + 1.0:
                        continue
                    sess = str(erow.get("session") or "")
                    if allowed_scopes and not _scope_matches(sess, allowed_scopes):
                        continue
                    pl = _parse_payload(erow.get("payload"))
                    if pl.get("synthetic") or pl.get("evidence_origin") == "verification":
                        continue
                    if exclude_session_id and _event_matches_session_id(erow, pl, exclude_session_id):
                        continue
                    speaker = str(pl.get("speaker") or "")
                    txt = str(pl.get("text") or "").strip()
                    if _is_noise_chat_text(txt, speaker):
                        continue
                    clean_txt = _strip_display_shells(txt)
                    if not clean_txt:
                        continue
                    win_events.append(
                        {
                            "id": eid,
                            "ts": float(erow["ts"]),
                            "created": float(erow.get("created") or erow["ts"]),
                            "session": sess,
                            "visibility": str(erow.get("visibility") or "private"),
                            "speaker": speaker,
                            "text": clean_txt,
                        }
                    )
                if not win_events:
                    continue
                win_events.sort(key=lambda x: (x["ts"], x["id"]))
                snippet = _format_window_for_recall(win_events, max_len=220)
                if not snippet:
                    continue
                oid = (
                    f"event:{win_events[0]['id']}"
                    if len(win_events) == 1
                    else f"vwin:{h['doc_key']}"
                )
                if oid in seen_object_ids:
                    continue
                seen_object_ids.add(oid)
                first_sess = win_events[0]["session"]
                first_vis = win_events[0]["visibility"]
                item = {
                    "object_id": oid,
                    "object_kind": "chat_window",
                    "store": "event",
                    "revision": h["doc_key"],
                    "restatement": snippet,
                    "source_session": first_sess,
                    "source_sessions": sorted({e["session"] for e in win_events}),
                    "visibility": first_vis,
                    "epistemic_kind": "reported",
                    "occurred_at": win_events[-1]["ts"],
                    "recorded_at": win_events[-1]["created"],
                    "root_source_ids": [e["id"] for e in win_events],
                    "evidence_spans": [
                        {
                            "event_id": e["id"],
                            "quote": e["text"],
                            "span_start": 0,
                            "span_end": len(e["text"]),
                            "source_revision": e["id"],
                            "match_kind": "exact",
                        }
                        for e in win_events
                    ],
                    "legacy": False,
                    "validity": "valid",
                    "current": True,
                    "scope_basis": "source_event",
                    "match": {
                        "clues": ["history", "vector"],
                        "score_parts": {"vector": sim},
                        "vector_score": sim,
                    },
                }
                full_text = "\n".join(e["text"] for e in win_events)
                candidates.append(
                    {
                        "sim": sim,
                        "eff": sim,
                        "ts": float(win_events[-1]["ts"]),
                        "session": first_sess,
                        "kind": "chat_window",
                        "raw_text": full_text,
                        "txt_l": full_text.lower(),
                        "events": win_events,
                        "vec": vec,
                        "hit_terms": set(),
                        "item": item,
                    }
                )

        if not candidates:
            return []

        # 第二阶段：批内加权非重叠区间 IDF 精排（过滤外壳框架词，抬高核心实体权重）+ 元测试问句轻降权
        q_spans: list[tuple[int, int, int, str, float]] = []
        if query:
            clauses = [
                c.strip()
                for c in re.split(r"[\s，,、；;。？！?!]+", str(query).lower())
                if c.strip()
            ]
            for ci, cl in enumerate(clauses):
                for m in re.finditer(r"[a-z0-9]{2,}", cl):
                    q_spans.append((ci, m.start(), m.end(), m.group(0), 1.3))
                for m in re.finditer(r"[\u4e00-\u9fff]{2,}", cl):
                    seg = m.group(0)
                    base = m.start()
                    for pos in range(len(seg) - 1):
                        bg = seg[pos : pos + 2]
                        if _tt._is_frame_noise_term(bg):
                            continue
                        rw = 0.70 if bg in _tt.QUERY_SOFT_INTENT_TERMS else 1.25
                        q_spans.append((ci, base + pos, base + pos + 2, bg, rw))

        idf: dict[str, float] = {}
        if q_spans and len(candidates) >= 8:
            n_cand = len(candidates)
            uniq_terms = sorted({sp[3] for sp in q_spans})
            df = {t: sum(1 for c in candidates if t in c["txt_l"]) for t in uniq_terms}
            max_df = max(2, int(n_cand * 0.40))
            idf = {
                t: math.log((n_cand + 1.0) / (df[t] + 1.0)) + 0.5
                for t in uniq_terms
                if 0 < df[t] <= max_df
            }
            active_clauses = {sp[0] for sp in q_spans if sp[3] in idf}
            n_active_clauses = len(active_clauses)

            for c in candidates:
                txt = c["txt_l"]
                idf_boost = 0.0
                clause_bonus = 0.0
                hit_terms: set[str] = set()
                if idf:
                    hit_spans = [
                        (idf[t] * rw, ci, s, e, t)
                        for (ci, s, e, t, rw) in q_spans
                        if t in idf and t in txt
                    ]
                    if hit_spans:
                        hit_spans.sort(key=lambda x: (-x[0], x[1], x[2]))
                        used: list[tuple[int, int, int]] = []
                        hit_idf = 0.0
                        hit_clauses: set[int] = set()
                        for w, ci, s, e, t in hit_spans:
                            if any(
                                uci == ci and not (e <= us or s >= ue)
                                for (uci, us, ue) in used
                            ):
                                continue
                            used.append((ci, s, e))
                            hit_idf += w
                            hit_clauses.add(ci)
                            hit_terms.add(t)
                        idf_boost = 0.28 * (hit_idf / (hit_idf + 6.0))
                        clause_bonus = (
                            0.08 * (len(hit_clauses) / n_active_clauses)
                            if (n_active_clauses >= 2 and len(hit_clauses) >= 2)
                            else 0.0
                        )
                penalty = 0.0
                if is_question and c["kind"] == "chat_window":
                    if _META_TEST_WINDOW_RE.search(c["raw_text"]):
                        penalty += 0.12
                    elif (
                        _RECALL_QUESTION_WINDOW_RE.search(c["raw_text"])
                        and (c["raw_text"].count("？") + c["raw_text"].count("?")) >= 2
                    ):
                        penalty += 0.05
                c["hit_terms"] = hit_terms
                c["eff"] = c["sim"] + idf_boost + clause_bonus - penalty

        candidates.sort(
            key=lambda c: (-c["eff"], -c["sim"], str(c["item"].get("object_id") or ""))
        )

        # 第三阶段：同场次（60 分钟内 chat_window）聚合 + 场次多维共振 + 互补陈述合并 + 余弦去重
        clusters: list[dict[str, Any]] = []
        for c in candidates:
            placed = False
            if c["kind"] == "chat_window" and episode_window_seconds > 0 and c["ts"] > 0:
                for cl in clusters:
                    if (
                        cl["kind"] == "chat_window"
                        and (not c["session"] or not cl["session"] or c["session"] == cl["session"])
                        and abs(cl["ts"] - c["ts"]) <= episode_window_seconds
                    ):
                        cl["members"].append(c)
                        cl["union_terms"].update(c["hit_terms"])
                        placed = True
                        break
            if not placed:
                clusters.append(
                    {
                        "kind": c["kind"],
                        "session": c["session"],
                        "ts": c["ts"],
                        "best": c,
                        "members": [c],
                        "union_terms": set(c["hit_terms"]),
                    }
                )

        cluster_ranked: list[tuple[float, dict[str, Any], list[dict[str, Any]]]] = []
        for cl in clusters:
            best = cl["best"]
            resonance_bonus = 0.0
            extra_terms = cl["union_terms"] - best["hit_terms"]
            # 当同一场次内另一陈述窗（<=20 分钟内）补全了主窗缺失的查询核心词时，给予共振加分并自然合并关键陈述句
            if (
                extra_terms
                and cl["kind"] == "chat_window"
                and not _META_TEST_WINDOW_RE.search(best["raw_text"])
            ):
                best_comp = None
                for m in cl["members"][1:]:
                    m_extra = m["hit_terms"] & extra_terms
                    if not m_extra:
                        continue
                    if abs(m["ts"] - best["ts"]) > 1200.0:
                        continue
                    if _META_TEST_WINDOW_RE.search(m["raw_text"]):
                        continue
                    has_owner_stmt = any(
                        e["speaker"] == "owner"
                        and not str(e["text"]).rstrip().endswith(("？", "?"))
                        for e in m["events"]
                    )
                    m_score = m["eff"] + (0.05 if has_owner_stmt else 0.0)
                    if best_comp is None or m_score > best_comp[0]:
                        best_comp = (m_score, m, m_extra)
                if best_comp is not None:
                    _, comp_m, m_extra = best_comp
                    extra_idf = sum(idf[t] for t in m_extra if t in idf)
                    resonance_bonus += min(0.09, 0.025 * extra_idf)
                    # 仅在主窗自身未覆盖 >= 2 个核心词时拼入互补关键陈述句，避免挤占已完整主窗的字数
                    if len(best["hit_terms"]) < 2 and comp_m["events"]:
                        picked_ev = None
                        for e in comp_m["events"]:
                            if any(t in e["text"].lower() for t in m_extra):
                                picked_ev = e
                                break
                        if picked_ev is None:
                            picked_ev = comp_m["events"][0]
                        existing_ids = set(best["item"].get("root_source_ids") or ())
                        if picked_ev["id"] not in existing_ids:
                            merged_evs = sorted(
                                [picked_ev, *best["events"][:2]],
                                key=lambda x: (x["ts"], x["id"]),
                            )
                            merged_snip = _format_window_for_recall(merged_evs, max_len=220)
                            if merged_snip:
                                best["item"]["restatement"] = merged_snip
                                best["item"]["root_source_ids"] = list(
                                    dict.fromkeys(
                                        [picked_ev["id"], *(best["item"].get("root_source_ids") or ())]
                                    )
                                )
                                best["item"]["evidence_spans"] = [
                                    {
                                        "event_id": picked_ev["id"],
                                        "quote": picked_ev["text"],
                                        "span_start": 0,
                                        "span_end": len(picked_ev["text"]),
                                        "source_revision": picked_ev["id"],
                                        "match_kind": "exact",
                                    },
                                    *(best["item"].get("evidence_spans") or []),
                                ]

            if (
                cl["kind"] == "chat_window"
                and len(cl["members"]) >= 3
                and not _META_TEST_WINDOW_RE.search(best["raw_text"])
            ):
                resonance_bonus += min(0.035, 0.012 * math.log(len(cl["members"])))

            final_eff = best["eff"] + resonance_bonus
            best["eff"] = final_eff
            cluster_ranked.append((final_eff, best, cl["members"][1:]))

        cluster_ranked.sort(
            key=lambda x: (-x[0], -x[1]["sim"], str(x[1]["item"].get("object_id") or ""))
        )

        items: list[dict[str, Any]] = []
        kept_vecs: list[Any] = []
        seen_window_events: set[str] = set()
        deferred: list[dict[str, Any]] = []

        for eff, best, rest_members in cluster_ranked:
            deferred.extend(rest_members)
            if len(items) >= top_k:
                continue
            item = best["item"]
            if item.get("object_kind") == "chat_window":
                rids = item.get("root_source_ids") or []
                if any(eid in seen_window_events for eid in rids):
                    deferred.append(best)
                    continue
            vec = best.get("vec")
            if vec is not None and cosine_dedup_threshold > 0 and kept_vecs:
                if any(float(vec @ pv) >= cosine_dedup_threshold for pv in kept_vecs):
                    deferred.append(best)
                    continue
            if item.get("object_kind") == "chat_window":
                seen_window_events.update(item.get("root_source_ids") or ())
            if vec is not None:
                kept_vecs.append(vec)
            item["match"]["vector_score"] = round(min(1.0, float(eff)), 4)
            item["match"]["raw_cosine"] = best["sim"]
            item["match"]["vector_rank"] = len(items) + 1
            items.append(item)

        # 不足 top_k 时从被去重跳过的候选中按分值兜底补齐（仍遵守不共享 event_id 的硬约束）
        if len(items) < top_k and deferred:
            deferred.sort(
                key=lambda c: (-c["eff"], -c["sim"], str(c["item"].get("object_id") or ""))
            )
            used_oids = {str(it.get("object_id") or "") for it in items}
            for cand in deferred:
                if len(items) >= top_k:
                    break
                item = cand["item"]
                oid = str(item.get("object_id") or "")
                if not oid or oid in used_oids:
                    continue
                if item.get("object_kind") == "chat_window":
                    rids = item.get("root_source_ids") or []
                    if any(eid in seen_window_events for eid in rids):
                        continue
                    seen_window_events.update(rids)
                used_oids.add(oid)
                item["match"]["vector_score"] = round(min(1.0, float(cand["eff"])), 4)
                item["match"]["raw_cosine"] = cand["sim"]
                item["match"]["vector_rank"] = len(items) + 1
                items.append(item)

        return items


_INDEX_LOCK = threading.Lock()
_INDICES: dict[str, VectorIndex] = {}


def get_index(mind_db_path: str | os.PathLike[str] | None = None) -> VectorIndex:
    db = str(Path(mind_db_path or os.getenv("MIND_DB_PATH") or (_PLUGIN_ROOT / "data" / "mind.sqlite")).resolve())
    idx = _INDICES.get(db)
    if idx is not None:
        return idx
    with _INDEX_LOCK:
        idx = _INDICES.get(db)
        if idx is None:
            idx = VectorIndex(db)
            _INDICES[db] = idx
        return idx
