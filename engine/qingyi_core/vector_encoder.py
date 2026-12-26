# -*- coding: utf-8 -*-
"""BGE-small-zh ONNX 编码器与纯 Python WordPiece 分词器。"""
from __future__ import annotations

import json
import os
import threading
import unicodedata
from pathlib import Path
from typing import Any


def _ensure_runtime_deps():
    import vector_index as _vi
    return _vi._ensure_runtime_deps()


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


