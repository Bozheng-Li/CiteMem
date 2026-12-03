import math
import numpy as np


def clip(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Nonfinite reward")
    return min(1.0, max(-1.0, value))


def invalid_penalty(count):
    if type(count) is not int or count < 0:
        raise ValueError("Invalid error count")
    return 0.25 * min(4, count)


def compute_write_reward(
    gold_turn_ids,
    bundle_turn_ids,
    ranked_turn_ids,
    link_score,
    time_score,
    entry_count,
    session_count,
    duplicate_rate,
    bad_calls,
    rho_max=4.0,
    lambda_den=0.05,
    lambda_dup=0.10,
):
    if (
        session_count < 1
        or entry_count < 0
        or not all(0 <= x <= 1 for x in (link_score, time_score, duplicate_rate))
    ):
        raise ValueError("Invalid reward components")
    gold = set(gold_turn_ids)
    recall = len(gold.intersection(bundle_turn_ids)) / len(gold) if gold else 0.0
    mrr = sum(
        next(
            (
                1 / i
                for i, pointers in enumerate(ranked_turn_ids[:20], 1)
                if k in pointers
            ),
            0.0,
        )
        for k in gold
    ) / max(1, len(gold))
    penalty = (
        lambda_den * max(0.0, entry_count / session_count - rho_max)
        + lambda_dup * duplicate_rate
    )
    return clip(
        0.45 * recall
        + 0.25 * mrr
        + 0.15 * link_score
        + 0.15 * time_score
        - penalty
        - invalid_penalty(bad_calls)
    )


def score_store(store, task, gateway, bad_calls):
    from citemem.retrieval.hybrid_searcher import HybridSearcher
    from citemem.retrieval.evidence_packer import EvidencePacker

    search = HybridSearcher()
    cards = search.search_candidates(
        task["question"], store, gateway, scope="l1_only", top_k=20
    )
    bundle, _ = EvidencePacker().pack_to_budget(
        [c.target() for c in cards], store, gateway.tokenizer
    )
    entries = list(store.index.entries.values())
    links = task.get("links") or []
    times = task.get("event_times") or []
    link = sum(
        any(
            e.parent_memory_id
            and e.relation_mode == r["mode"]
            and r["new"] in e.source_turn_ids
            and r["old"] in store.index.entries[e.parent_memory_id].source_turn_ids
            for e in entries
        )
        for r in links
    ) / max(1, len(links))
    time = sum(
        any(
            r["turn_id"] in e.source_turn_ids and e.event_time_resolved == r["date"]
            for e in entries
        )
        for r in times
    ) / max(1, len(times))
    vectors = np.asarray([e.embedding for e in entries], dtype=np.float32)
    dup = sum(
        bool(np.any(vectors[:i] @ v > 0.92)) for i, v in enumerate(vectors) if i
    ) / max(1, len(entries))
    included = set(bundle.all_included_turn_ids) - {
        k for s in bundle.spans for k in s.neighbor_clipped_turn_ids
    }
    return compute_write_reward(
        task["gold_turn_ids"],
        included,
        [c.turn_ids for c in cards],
        link,
        time,
        len(entries),
        len(store.archive.sessions),
        dup,
        bad_calls,
    )
