from collections import defaultdict
from dataclasses import replace
from types import MappingProxyType
from citemem.schemas import DereferencedSpan, ToolError


class VerbatimArchive:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._turns = {}
        self.turns = MappingProxyType(self._turns)
        self.sessions = defaultdict(list)
        self._positions = {}
        self._partial = None

    def restore_turn(self, t):
        if t.turn_id in self._turns:
            raise ValueError("Immutable turn already exists")
        self._positions[t.turn_id] = len(self.sessions[t.session_id])
        self.sessions[t.session_id].append(t.turn_id)
        self._turns[t.turn_id] = t

    def append_chunk(self, chunk):
        if not chunk.is_partial_turn:
            if any(t.turn_id in self.turns for t in chunk.turns):
                raise ValueError("Immutable turn already exists")
            self._partial = None
            for t in chunk.turns:
                self.restore_turn(t)
            return
        (t,) = chunk.turns
        start, end = chunk.char_span_start, chunk.char_span_end
        if end - start != len(t.text) or not t.text:
            raise ValueError("Invalid fragment span")
        if start == 0:
            self.restore_turn(t)
        else:
            if self._partial != (t.turn_id, start):
                raise ValueError("Fragment gap or replay")
            old = self.turns[t.turn_id]
            if replace(old, text=t.text, token_count=t.token_count) != t:
                raise ValueError("Fragment metadata changed")
            text = old.text + t.text
            self._turns[t.turn_id] = replace(
                old, text=text, token_count=self.tokenizer.count(text)
            )
        self._partial = (t.turn_id, end)

    def verify_turn_ids_in_chunk(self, turn_ids, allowed_chunk):
        allowed = {t.turn_id for t in allowed_chunk.turns}
        bad = [k for k in turn_ids if k not in allowed or k not in self.turns]
        return bool(turn_ids) and not bad, bad

    def fetch_session_window(
        self,
        center_turn_ids,
        neighbor_radius=1,
        neighbor_soft_cap_tokens=256,
        *,
        lineage_note="",
    ):
        if not center_turn_ids or any(k not in self.turns for k in center_turn_ids):
            raise ToolError("INVALID_TURN_POINTER")
        first = self.turns[center_turn_ids[0]]
        if any(self.turns[k].session_id != first.session_id for k in center_turn_ids):
            raise ToolError("MIXED_SESSION_WINDOW")
        order = self.sessions[first.session_id]
        indices = {
            i
            for k in center_turn_ids
            for i in range(
                max(0, self._positions[k] - neighbor_radius),
                min(len(order), self._positions[k] + neighbor_radius + 1),
            )
        }
        included = tuple(order[i] for i in sorted(indices))
        center = set(center_turn_ids)
        parts = [f"[Session {first.session_id} | {first.session_date}]"]
        clipped = []
        for k in included:
            t = self.turns[k]
            text = t.text
            if k not in center and t.token_count > neighbor_soft_cap_tokens:
                cap = neighbor_soft_cap_tokens
                marker = " ... [clipped non-center turn] ... "
                h = min(128, max(0, cap - self.tokenizer.count(marker)) * 2 // 3)
                s = min(64, max(0, cap - h - self.tokenizer.count(marker)))
                text = (
                    self.tokenizer.head(text, h) + marker + self.tokenizer.tail(text, s)
                )
                if self.tokenizer.count(text) > cap:
                    text = self.tokenizer.head(text, cap)
                clipped.append(k)
            parts.append(f"[{k} | {t.speaker}] {text}")
        if lineage_note:
            parts.append(lineage_note)
        render = "\n".join(parts)
        return DereferencedSpan(
            first.session_id,
            first.session_index,
            first.session_date,
            tuple(k for k in included if k in center),
            included,
            tuple(clipped),
            lineage_note,
            render,
            self.tokenizer.count(render),
        )
