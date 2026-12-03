from citemem.schemas import CatalogLine, CitationIndexEntry, NormalizedTurn
from citemem.runtime.checkpoint_io import digest, dump, read
from .verbatim_archive import VerbatimArchive
from .timeline_catalog import SessionTimelineCatalog
from .citation_index import CitationIndexStore


def _restore(cls, row, tuples):
    return cls(**{k: tuple(v) if k in tuples else v for k, v in row.items()})


class StoreBundle:
    def __init__(self, tokenizer):
        self.archive = VerbatimArchive(tokenizer)
        self.index = CitationIndexStore(self.archive)
        self.catalog = SessionTimelineCatalog(tokenizer)
        self.native_metadata = {}

    def state(self):
        return dict(
            version=3,
            turns=list(self.archive.turns.values()),
            entries=list(self.index.entries.values()),
            reasons=self.index.reasons,
            catalog=self.catalog.lines,
            native_metadata=self.native_metadata,
        )

    def save(self, path, identity=None):
        state = self.state()
        sha = digest(state)
        dump(path, dict(state=state, sha256=sha, identity=identity))
        return sha

    def restore_entries(self, rows):
        for row in rows:
            e = _restore(
                CitationIndexEntry,
                row,
                {"embedding", "source_turn_ids", "child_memory_ids"},
            )
            if not all(i in self.archive.turns for i in e.source_turn_ids):
                raise ValueError("Dangling source pointer in checkpoint")
            if e.memory_id not in self.index.entries:
                self.index.slots[e.logical_slot_id].append(e.memory_id)
            self.index.entries[e.memory_id] = e
            self.index.revision += 1

    def restore_catalog(self, rows):
        for row in rows:
            self.catalog.upsert(_restore(CatalogLine, row, {"key_entities"}))

    @classmethod
    def load(cls, path, tokenizer, identity=None):
        saved = read(path)
        state = saved["state"]
        if (
            digest(state) != saved["sha256"]
            or state["version"] != 3
            or (identity is not None and identity != saved["identity"])
        ):
            raise ValueError("Store fingerprint or run identity mismatch")
        store = cls(tokenizer)
        for t in state["turns"]:
            store.archive.restore_turn(NormalizedTurn(**t))
        store.restore_entries(state["entries"])
        store.restore_catalog(state["catalog"])
        store.index.reasons.update(state["reasons"])
        store.native_metadata.update(state["native_metadata"])
        return store
