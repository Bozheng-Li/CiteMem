import math
from dataclasses import replace
from collections import defaultdict
from citemem.schemas import CitationIndexEntry, ToolError


class CitationIndexStore:
    def __init__(self, archive):
        self.archive = archive
        self.entries = {}
        self.slots = defaultdict(list)
        self.reasons = {}
        self.revision = 0

    def _build(self, cue, ids, chunk, vec, event, origin, mode="root", parent=None):
        if not self.archive.verify_turn_ids_in_chunk(ids, chunk)[0]:
            raise ToolError("INVALID_TURN_POINTER")
        if not cue.strip() or (
            origin == "citemem_explicit" and self.archive.tokenizer.count(cue) > 64
        ):
            raise ToolError("INVALID_CUE")
        if len(vec) != 256 or not math.isclose(math.hypot(*vec), 1.0, abs_tol=1e-5):
            raise ToolError("INVALID_EMBEDDING")
        slot = parent.logical_slot_id if parent else f"slot_{len(self.slots) + 1:04d}"
        mid = f"m_{slot[5:]}_v{len(self.slots[slot]) + 1}"
        return CitationIndexEntry(
            mid,
            slot,
            tuple(dict.fromkeys(ids)),
            chunk.chunk_id,
            chunk.session_id,
            chunk.session_index,
            chunk.session_date,
            cue,
            event,
            tuple(vec),
            mode,
            parent.memory_id if parent else None,
            valid_from=chunk.session_date,
            origin_mode=origin,
        )

    def _insert(self, entry):
        self.entries[entry.memory_id] = entry
        self.slots[entry.logical_slot_id].append(entry.memory_id)
        self.revision += 1
        return entry

    def add_cited(
        self,
        cue,
        source_turn_ids,
        chunk,
        embedding,
        event_time_resolved=None,
        origin_mode="citemem_explicit",
    ):
        return self._insert(
            self._build(
                cue, source_turn_ids, chunk, embedding, event_time_resolved, origin_mode
            )
        )

    def require(self, target_id):
        if target_id not in self.entries:
            raise ToolError("MISSING_TARGET_ID", target_id)
        return self.entries[target_id]

    def link_existing(
        self,
        target_id,
        mode,
        cue,
        source_turn_ids,
        chunk,
        embedding,
        event_time_resolved=None,
    ):
        old = self.require(target_id)
        if mode not in {"accumulate", "supersede"}:
            raise ToolError("INVALID_LINK", "mode must be supersede or accumulate")
        if old.status != "active":
            raise ToolError(
                "INVALID_LINK",
                f"{target_id} has status={old.status}; link to an active memory_id or call Add_cited_memory",
            )
        new = self._build(
            cue,
            source_turn_ids,
            chunk,
            embedding,
            event_time_resolved,
            old.origin_mode,
            mode,
            old,
        )
        changes = (
            dict(status="superseded", valid_to=chunk.session_date)
            if mode == "supersede"
            else {}
        )
        self.entries[target_id] = replace(
            old, child_memory_ids=(*old.child_memory_ids, new.memory_id), **changes
        )
        return self._insert(new)

    def archive_existing(self, target_id, reason, chunk):
        old = self.require(target_id)
        if not reason.strip() or old.status == "archived":
            raise ToolError("INVALID_ARCHIVE")
        self.entries[target_id] = replace(
            old, status="archived", valid_to=old.valid_to or chunk.session_date
        )
        self.reasons[target_id] = reason
        self.revision += 1
        return self.entries[target_id]

    def get_slot_chain(self, memory_id_or_slot_id):
        k = memory_id_or_slot_id
        slot = k if k in self.slots else self.require(k).logical_slot_id
        return sorted(
            (self.entries[x] for x in self.slots[slot]), key=lambda e: e.session_index
        )
