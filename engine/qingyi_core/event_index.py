"""Worker-local accelerator for escaped SQLite LIKE with BM25 length normalization. Never persists postings."""
import os
import sqlite3
import threading
from pathlib import Path

BM25_K1 = 1.2
BM25_B = 0.75


def bm25_tf_norm(tf, dl, avgdl, *, k1=BM25_K1, b=BM25_B):
    """Standard BM25 TF saturation + document length normalization factor."""
    if tf <= 0:
        return 0.0
    denom = tf + k1 * (1.0 - b + b * (float(dl) / max(1.0, float(avgdl))))
    return (tf * (k1 + 1.0)) / denom if denom > 0.0 else 0.0


def _grams(text):
    return {text[i:i+2] for i in range(len(text)-1)}


def _identity(path):
    st = os.stat(path)
    return st.st_dev, st.st_ino, st.st_birthtime_ns if hasattr(st, 'st_birthtime_ns') else None


class EventIndex:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.lock = threading.Lock()
        self.conn = None
        self.version = None
        self.payloads = {}
        self.doc_lens = {}
        self.total_len = 0
        self.postings = {}
        self.ready = threading.Event()

    def start(self):
        threading.Thread(target=self.build, name="event-postings", daemon=True).start()

    def close(self):
        with self.lock:
            self._reset()

    def _reset(self):
        self.ready.clear()
        if self.conn:
            self.conn.close()
        self.conn = self.version = None
        self.payloads.clear()
        self.doc_lens.clear()
        self.total_len = 0
        self.postings.clear()

    def build(self):
        with self.lock:
            try:
                self._reset()
                self.identity = _identity(self.path)
                self.conn = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True,
                                            timeout=0.2, check_same_thread=False)
                self.conn.row_factory = sqlite3.Row
                self.conn.execute("PRAGMA query_only=ON")
                self.conn.execute("BEGIN")
                self._sync()
                self.conn.rollback()
                self.ready.set()
            except Exception:
                self._reset()

    def _sync(self):
        # data_version is comparable only on this long-lived connection. Compare
        # bytes on change: external edits/deletes and backfills need no write hooks.
        version = self.conn.execute("PRAGMA data_version").fetchone()[0]
        if self.version == version:
            return
        rows = self.conn.execute("""SELECT rowid, CAST(payload AS BLOB), typeof(payload)
            FROM event WHERE kind IN ('private_message','group_message')""")
        stale = set(self.payloads)
        for rid, raw, kind in rows:
            if kind != "text":
                raise ValueError("unsupported payload type")
            stale.discard(rid)
            if self.payloads.get(rid) != raw:
                self._remove(rid)
                self.payloads[rid] = raw
                raw_clean = raw.partition(b'\0')[0]
                dl = len(raw_clean)
                self.doc_lens[rid] = dl
                self.total_len += dl
                for gram in _grams(raw_clean.lower().decode()):
                    self.postings.setdefault(gram, set()).add(rid)
        for rid in stale:
            self._remove(rid)
        self.version = version

    def _remove(self, rid):
        raw = self.payloads.pop(rid, None)
        dl = self.doc_lens.pop(rid, 0)
        self.total_len -= dl
        if raw:
            for gram in _grams(raw.partition(b'\0')[0].lower().decode()):
                ids = self.postings[gram]
                ids.remove(rid)
                if not ids:
                    del self.postings[gram]

    def lookup(self, terms, fetch):
        if not self.ready.is_set() or not self.lock.acquire(False):
            return None
        try:
            if self.identity != _identity(self.path):
                raise ValueError("database replaced")
            self.conn.execute("BEGIN")
            self._sync()
            scores = {}
            avgdl = self.total_len / max(1, len(self.doc_lens))
            for term in terms:
                if len(term) < 2 or '\0' in term:
                    return None
                # SQLite LIKE folds ASCII only. Use the rarest bigram as a
                # necessary condition, then compute exact literal TF + BM25 length norm.
                needle = term.encode().lower()
                ids = min((self.postings.get(g, ()) for g in _grams(needle.decode())), key=len)
                for rid in ids:
                    lower = self.payloads[rid].partition(b'\0')[0].lower()
                    tf = lower.count(needle)
                    if tf > 0:
                        scores[rid] = scores.get(rid, 0.0) + bm25_tf_norm(tf, self.doc_lens[rid], avgdl)
            rounded = {rid: round(sc, 6) for rid, sc in scores.items()}
            return fetch(self.conn, rounded)
        except Exception:
            self._reset()
            self.start()
            return None
        finally:
            try:
                if self.conn:
                    self.conn.rollback()
            except Exception:
                self._reset()
            finally:
                self.lock.release()

