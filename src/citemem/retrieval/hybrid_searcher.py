import re
from datetime import date
from dataclasses import replace
from functools import lru_cache
import numpy as np
from citemem.schemas import CandidateCard, ToolError
from .bm25_engine import BM25, terms

# Filter conversational filler/pronouns when summarizing L0 CandidateCard routing cues
# (never used for BM25 scoring; strictly keeps compact non-verbatim keyword-bag cues).
_CUE_FILLER = frozenset(
    "i me my we our you your he him his she her its they them their "
    "this that these those there here what which who whom whose how when where why "
    "can could would should will shall may might must do does did done "
    "have has had having being not no yes yeah yep sure ok okay alright "
    "well just also really very quite too so much more most some any many few "
    "such only even still now then than about into onto over under from after before again "
    "ve m s t d ll re don didn doesn won wouldn couldn shouldn "
    "sounds sound great amazing awesome wonderful fantastic nice good glad happy "
    "thanks thank hello hi hey certainly definitely absolutely course "
    "think thought know knew like want need feel felt hope let please tell help "
    "look looking see saw hear heard say said ask asked question answer information".split()
)


def _l0_card_cue(text, tokenizer):
    raw_terms = terms(tokenizer.head(text, 192))
    salient = list(
        dict.fromkeys(
            w
            for w in raw_terms
            if w not in _CUE_FILLER
            and (len(w) > 1 or w.isdigit() or "\u3400" <= w <= "\u9fff")
        )
    )
    if not salient:
        salient = list(dict.fromkeys(terms(tokenizer.head(text, 48))))
    return tokenizer.head(" | ".join(salient[:10]), 64)


@lru_cache(maxsize=4096)
def date_span(text):
    if not text:
        return None
    hits = re.findall(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", text)
    try:
        days = [date(int(y), int(m), int(d)) for y, m, d in hits]
        if not days and not text.startswith("Chunk_"):
            from dateutil.parser import parse

            days = [
                parse(
                    text.replace(" on ", " "),
                    fuzzy=True,
                    default=__import__("datetime").datetime(2000, 1, 1),
                ).date()
            ]
        return (min(days), max(days)) if days else None
    except (ValueError, OverflowError):
        return None


def chain_hint(store, entry):
    chain = store.index.get_slot_chain(entry.memory_id)
    if len(chain) == 1:
        return ""
    return (
        "Chain: "
        + ", ".join(
            f"{e.memory_id}@{e.session_id} {e.relation_mode}/{e.status}: {store.archive.tokenizer.head(e.cue, 12)}"
            for e in chain
            if e != entry
        )[:340]
    )


class HybridSearcher:
    def __init__(self):
        self._key = None
        self._vec = {}

    def _prepare(self, store, gateway, scope, include_superseded):
        key = (
            store,
            gateway.config_hash,
            scope,
            include_superseded,
            store.index.revision,
            len(store.archive.turns) if scope != "l1_only" else 0,
        )
        if self._key == key:
            return self._prepared
        cards, texts, vectors = [], [], []
        if scope != "l0_only":
            for e in store.index.entries.values():
                if e.status == "archived" or (
                    not include_superseded and e.status != "active"
                ):
                    continue
                text = e.cue + " | " + (e.event_time_resolved or e.session_date)
                cards.append(
                    CandidateCard(
                        e.memory_id,
                        e.session_id,
                        e.session_date,
                        e.event_time_resolved,
                        chain_hint(store, e),
                        e.source_turn_ids,
                        sum(
                            store.archive.turns[k].token_count
                            for k in e.source_turn_ids
                        ),
                        store.archive.tokenizer.head(e.cue, 64),
                    )
                )
                texts.append(text)
                vectors.append(e.embedding)
        if scope != "l1_only":
            pending = []
            for t in store.archive.turns.values():
                if not t.text.strip():
                    continue
                # Full turn for BM25. Dense representations of very long turns pool bounded pieces.
                cards.append(
                    CandidateCard(
                        None,
                        t.session_id,
                        t.session_date,
                        None,
                        "",
                        (t.turn_id,),
                        t.token_count,
                        _l0_card_cue(t.text, store.archive.tokenizer),
                    )
                )
                texts.append(t.text)
                pending.append(t)
            tok = store.archive.tokenizer
            from citemem.data.chunker import split_text

            pieces = [
                (t.text, [s for _, _, s in split_text(t.text, tok, 2048) if s.strip()])
                for t in pending
                if (gateway.config_hash, t.text) not in self._vec
            ]
            flat = list(dict.fromkeys(s for _, ss in pieces for s in ss))
            if flat:
                embeddings = dict(zip(flat, gateway.embed_batch(flat), strict=True))
                for text, ss in pieces:
                    v = np.mean([embeddings[s] for s in ss], axis=0)
                    norm = np.linalg.norm(v)
                    if not norm:
                        raise ValueError("Empty dense direction")
                    self._vec[gateway.config_hash, text] = v / norm
            vectors.extend(self._vec[gateway.config_hash, t.text] for t in pending)
        self._prepared = (cards, BM25(texts), np.asarray(vectors, dtype=np.float32))
        self._key = key
        return self._prepared

    def search_candidates(
        self,
        query,
        store,
        gateway,
        scope="l1_and_l0",
        date_start=None,
        date_end=None,
        exclude_session_ids=None,
        include_superseded=True,
        top_k=10,
        rrf_k=60,
    ):
        if (
            not query.strip()
            or scope not in {"l1_only", "l0_only", "l1_and_l0"}
            or not 1 <= top_k <= 100
            or rrf_k < 1
        ):
            raise ToolError("INVALID_SEARCH")
        lo, hi = date_span(date_start), date_span(date_end)
        if (
            (date_start and not lo)
            or (date_end and not hi)
            or (lo and hi and lo[0] > hi[1])
        ):
            raise ToolError("INVALID_DATE_RANGE")
        cards, bm, vectors = self._prepare(store, gateway, scope, include_superseded)

        def allowed(c):
            if c.session_id in (exclude_session_ids or ()):
                return False
            return not (lo or hi) or any(
                s and (not lo or s[1] >= lo[0]) and (not hi or s[0] <= hi[1])
                for s in (date_span(c.session_date), date_span(c.event_time))
            )

        indices = [i for i, c in enumerate(cards) if allowed(c)]
        if not indices:
            return []
        dense = vectors @ np.asarray(gateway.embed_batch([query])[0], dtype=np.float32)
        sparse = bm.scores(query)
        scores = {i: 0.0 for i in indices}
        for ranking in (
            sorted(indices, key=lambda i: (-dense[i], i)),
            sorted((i for i in indices if i in sparse), key=lambda i: (-sparse[i], i)),
        ):
            for rank, i in enumerate(ranking, 1):
                scores[i] += 1 / (rrf_k + rank)
        ranked = [cards[i] for i in sorted(indices, key=lambda i: (-scores[i], i))]
        if scope != "l1_and_l0":
            return ranked[:top_k]
        # Deduplicate identical turn pointers and enrich L0 hits with their L1 lineage/event_time metadata.
        l1_by_turn = {}
        for c in ranked:
            if c.memory_id is not None:
                for tid in c.turn_ids:
                    l1_by_turn.setdefault(tid, c)
        deduped = []
        seen_turns = set()
        seen_mids = set()
        for c in ranked:
            key = c.turn_ids
            if key in seen_turns or (c.memory_id is not None and c.memory_id in seen_mids):
                continue
            if c.memory_id is None and len(key) == 1 and key[0] in l1_by_turn:
                l1 = l1_by_turn[key[0]]
                if l1.memory_id in seen_mids:
                    continue
                c = replace(
                    c,
                    memory_id=l1.memory_id,
                    event_time=l1.event_time,
                    relation_chain_hint=l1.relation_chain_hint,
                )
                seen_mids.add(l1.memory_id)
            elif c.memory_id is not None:
                seen_mids.add(c.memory_id)
            seen_turns.add(key)
            deduped.append(c)
            if len(deduped) >= top_k:
                break
        return deduped
