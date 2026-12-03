from collections import defaultdict


def summarize_cost(rows):
    writes = {}
    reads = defaultdict(float)
    for r in rows:
        cost = r.get("cost", {})
        cid = r["conversation_id"]
        if cost:
            writes[cid] = {
                k.removeprefix("write_"): v
                for k, v in cost.items()
                if k.startswith("write_")
            }
        for k, v in cost.items():
            if not k.startswith("write_"):
                reads[k] += v
    total = defaultdict(float)
    for item in writes.values():
        for k, v in item.items():
            total[k] += v
    n = max(len(rows), 1)
    return dict(
        histories=len(writes),
        questions=len(rows),
        write_per_history={k: v / max(1, len(writes)) for k, v in total.items()},
        read_per_question={k: v / n for k, v in reads.items()},
        amortized_tokens_per_question=sum(
            total[k] + reads[k]
            for k in ("prompt_tokens", "completion_tokens", "embedding_tokens")
        )
        / n,
        invalid_tool_rate=(total["bad_calls"] + reads["bad_calls"])
        / max(1, total["tool_calls"] + reads["tool_calls"]),
    )
