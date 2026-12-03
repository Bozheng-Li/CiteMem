import re
from dataclasses import replace
from itertools import groupby
from citemem.schemas import IngestChunk


def split_text(text, tok, limit):
    """Split using character offsets from a single tokenization. Never decode sliced token IDs."""
    if limit < 1:
        raise ValueError("Nonpositive chunk size")
    offsets = tok.offsets(text)
    if len(offsets) <= limit:
        yield 0, len(text), text
        return
    from bisect import bisect_right

    ends = [b for _, b in offsets]
    stops = [
        m.end() for m in re.finditer(r"(?:[.!?。！？](?=\s|$)|[。！？]|\n+)", text)
    ]
    start = 0
    while start < len(text):
        base = bisect_right(ends, start)
        edge = ends[min(base + limit, len(ends)) - 1] if base < len(ends) else len(text)
        if edge < len(text):
            s = bisect_right(stops, edge) - 1
            if s >= 0 and stops[s] > start + (edge - start) // 2:
                edge = stops[s]
        while edge > start and tok.count(text[start:edge]) > limit:
            edge -= 1
        if edge <= start:
            raise ValueError("One Unicode character exceeds the token limit")
        yield start, edge, text[start:edge]
        start = edge


def chunk_conversation_sessions(turns, tokenizer, max_body_tokens=3072):
    if not 1 <= max_body_tokens <= 3072:
        raise ValueError("Invalid chunk size")
    chunks, seen = [], set()
    if len({t.conversation_id for t in turns}) > 1 or len(
        {t.turn_id for t in turns}
    ) != len(turns):
        raise ValueError("One history with unique turn ids required")

    def add(batch, partial=False, start=0, end=0):
        t = batch[0]
        size = sum(v.token_count for v in batch)
        if size > max_body_tokens:
            raise ValueError("Chunk overflow")
        chunks.append(
            IngestChunk(
                f"{t.conversation_id}::c{len(chunks):04d}",
                t.conversation_id,
                t.session_id,
                t.session_index,
                t.session_date,
                tuple(batch),
                partial,
                start,
                end,
                size,
            )
        )

    last = -1
    for (idx, sid, date), group in groupby(
        turns, lambda t: (t.session_index, t.session_id, t.session_date)
    ):
        if idx <= last or sid in seen:
            raise ValueError("Session order or identity changed")
        last = idx
        seen.add(sid)
        batch, size = [], 0
        for turn in group:
            n = tokenizer.count(turn.text)
            if n != turn.token_count:
                raise ValueError("Token count differs from the selected tokenizer")
            if batch and size + n > max_body_tokens:
                add(batch)
                batch, size = [], 0
            if n > max_body_tokens:
                for a, b, part in split_text(turn.text, tokenizer, max_body_tokens):
                    add(
                        [replace(turn, text=part, token_count=tokenizer.count(part))],
                        True,
                        a,
                        b,
                    )
            else:
                batch.append(turn)
                size += n
        if batch:
            add(batch)
    return chunks
