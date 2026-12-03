"""Run-scoped SQLite content cache keyed by vector space and input text."""

import hashlib
import sqlite3
import struct
import threading
from pathlib import Path


class CachedGateway:
    def __init__(self, gateway, cache_path):
        self.gateway = gateway
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._db().execute(
            "CREATE TABLE IF NOT EXISTS vectors (k BLOB PRIMARY KEY, v BLOB NOT NULL) WITHOUT ROWID"
        )

    def __getattr__(self, key):
        return getattr(self.gateway, key)

    def _db(self):
        if not hasattr(self._local, "db"):
            self._local.db = sqlite3.connect(self.cache_path, timeout=120)
        return self._local.db

    def embed_batch(self, texts, batch_size=32):
        if not texts:
            return []
        db = self._db()
        keys = [
            hashlib.sha256((self.embedding_space + "\0" + s).encode()).digest()
            for s in texts
        ]
        uniq = dict(zip(keys, texts))
        hits = {}
        ids = list(uniq)
        for start in range(0, len(ids), 400):
            part = ids[start : start + 400]
            hits.update(
                db.execute(
                    "SELECT k,v FROM vectors WHERE k IN ("
                    + ",".join("?" for _ in part)
                    + ")",
                    part,
                )
            )
        missing = [k for k in uniq if k not in hits]
        for start in range(0, len(missing), 128):
            part = missing[start : start + 128]
            embeddings = self.gateway.embed_batch(
                [uniq[k] for k in part], batch_size=batch_size
            )
            new = {
                k: struct.pack("<256d", *v)
                for k, v in zip(part, embeddings, strict=True)
            }
            with db:
                db.executemany(
                    "INSERT OR IGNORE INTO vectors(k,v) VALUES (?,?)", new.items()
                )
            hits.update(new)
        return [struct.unpack("<256d", hits[k]) for k in keys]
