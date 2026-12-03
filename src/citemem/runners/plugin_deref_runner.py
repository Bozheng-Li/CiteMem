"""Read-only cross-framework replay using authenticated pointers to the blind source."""

from collections import defaultdict
import numpy as np
from citemem.data.blind_io import blind_turns
from citemem.runtime.checkpoint_io import rows, digest
from citemem.schemas import PackTarget
from citemem.storage.store_bundle import StoreBundle
from citemem.retrieval.evidence_packer import empty_bundle, render_bundle
from .query_runner import UnifiedReader, PUBLIC


def amem_key_fingerprint(node):
    return digest(
        [
            node[k]
            for k in ("blind_sha256", "memory_id", "turn_ids", "keywords", "context")
        ]
    )


def run_external_memory_with_citemem_deref(
    method,
    persisted_memory_jsonl,
    raw_blind_inputs_jsonl,
    questions_jsonl,
    gateway,
    packer,
    *,
    result_hook=None,
    top_k=8,
):
    if method not in {"mem0", "amem"} or top_k < 1:
        raise ValueError("Unknown framework or invalid top_k")
    nodes = defaultdict(list)
    questions = defaultdict(list)
    predictions = []
    seen = set()
    for n in rows(persisted_memory_jsonl):
        if n["method"] != method:
            raise ValueError("Mixed external memory method")
        nodes[n["conversation_id"]].append(n)
    for q in rows(questions_jsonl):
        if set(q) != PUBLIC or q["question_id"] in seen:
            raise ValueError("Expected unique public questions")
        seen.add(q["question_id"])
        questions[q["conversation_id"]].append(q)
    for row in rows(raw_blind_inputs_jsonl):
        cid = row["conversation_id"]
        if cid not in questions:
            continue
        store = StoreBundle(gateway.tokenizer)
        for turn in blind_turns(row):
            store.archive.restore_turn(turn)
        rs = nodes.pop(cid, [])
        source = digest(row)
        if not rs:
            raise ValueError(f"No persisted memory / provenance for {cid}")
        if len({n["memory_id"] for n in rs}) != len(rs):
            raise ValueError("Duplicate persisted memory IDs")
        for n in rs:
            if (
                n.get("blind_sha256") != source
                or not n.get("turn_ids")
                or not set(n["turn_ids"]) <= store.archive.turns.keys()
            ):
                raise ValueError(
                    "Missing, stale or unresolvable external source mapping"
                )
        if method == "mem0":
            # Preserve the native cosine ranking from the persisted vectors. No re-embedding of facts.
            from dataclasses import asdict

            if any(
                n.get("embedding_profile_sha256")
                != digest(asdict(gateway.models.embedding))
                for n in rs
            ):
                raise ValueError(
                    "Native vector space does not match YAML embedding profile"
                )
            vectors = np.asarray([n["embedding"] for n in rs], dtype=np.float64)
        else:
            if any(n.get("audited_key_sha256") != amem_key_fingerprint(n) for n in rs):
                raise ValueError("A-MEM keys require a matching v2.1 offline ID audit")
            keys = [" ".join(n["keywords"]) + " | " + n["context"] for n in rs]
            vectors = np.asarray(gateway.embed_batch(keys), dtype=np.float64)
        norms = np.linalg.norm(vectors, axis=1)
        if (
            vectors.shape != (len(rs), 256)
            or not np.isfinite(vectors).all()
            or np.any(norms <= 0)
        ):
            raise ValueError("Invalid native retrieval vectors")
        vectors = vectors / norms[:, None]
        for q in questions.pop(cid):
            qv = gateway.embed_batch([q["question"]])[0]
            order = np.argsort(-(vectors @ qv), kind="stable")[:top_k]
            targets = [PackTarget(tuple(rs[i]["turn_ids"])) for i in order]
            bundle, _ = packer.pack_to_budget(
                targets, store, gateway.tokenizer, empty_bundle(q["question_id"])
            )
            reader = UnifiedReader(gateway)
            pred = reader.answer(q, render_bundle(bundle))
            predictions.append(pred)
            if result_hook:
                result_hook(
                    q, pred, bundle, [rs[i]["memory_id"] for i in order], reader.trace
                )
    if questions:
        raise ValueError("Questions refer to unavailable blind histories")
    return predictions
