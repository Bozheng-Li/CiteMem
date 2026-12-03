"""Replay cross-framework memory using native ranking and a shared verbatim evidence budget."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import _bootstrap  # noqa: F401
from _confirm_lock import partition, claim_run
from citemem.evaluation.gates import require_gate1
from citemem.runtime.model_routes import model_yaml
from citemem.runtime.cli_common import gateway_factory, registry
from citemem.runtime.provenance import safe_output
from citemem.runtime.checkpoint_io import atomic_stream, canonical, rows, file_sha
from citemem.runners.plugin_deref_runner import run_external_memory_with_citemem_deref
from citemem.retrieval.evidence_packer import EvidencePacker


class NativeTopK:
    def __init__(self, top_k):
        self.top_k = top_k
        self.packer = EvidencePacker()

    def pack_to_budget(self, targets, store, tok, bundle):
        coverage = set()
        for hit in targets[:20]:
            grouped = defaultdict(list)
            for key in hit.turn_ids:
                grouped[store.archive.turns[key].session_id].append(key)
            for keys in grouped.values():
                span = store.archive.fetch_session_window(keys)
                coverage.update(
                    set(span.included_turn_ids) - set(span.neighbor_clipped_turn_ids)
                )
        self.searchable = sorted(coverage)
        return self.packer.pack_to_budget(targets[: self.top_k], store, tok, bundle)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", required=True, choices=["amem", "mem0"])
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--model-yaml", type=Path, default=model_yaml())
    p.add_argument("--gate1", type=Path)
    p.add_argument("--freeze", type=Path)
    for key in ("memory", "blind", "public", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    output = safe_output(a.output)
    gw = gateway_factory(a.model_yaml, output)()
    if not 1 <= a.top_k <= 100:
        p.error("top-k must be in [1,100]")
    ids = {q["question_id"] for q in rows(a.public)}
    split = partition(ids)
    arm = a.method + "_deref"
    reg = registry()
    if split:
        claim_run(
            "prediction",
            split,
            arm,
            a.freeze,
            output,
            gw.models,
            {k: file_sha(getattr(a, k)) for k in ("memory", "blind", "public")},
        )
    elif len(ids) >= 90 or (
        ids & set(reg["dev_100"]) and not ids <= set(reg["smoke_5"])
    ):
        if not a.gate1:
            p.error("Provide the five-question Gate 1 receipt for the dev experiment")
        require_gate1(a.gate1)
    strict = defaultdict(set)
    for node in rows(a.memory):
        strict[node["conversation_id"]].update(node["turn_ids"])
    ranking = NativeTopK(a.top_k)
    last = gw.usage.copy()
    with atomic_stream(output / "predictions.jsonl") as f:

        def save(q, pred, bundle, hits, trace):
            nonlocal last
            if set(pred.cited_turn_ids) - set(bundle.all_included_turn_ids):
                pred = replace(pred, error="UNGROUNDED_CITATION")
            included = set(bundle.all_included_turn_ids) - {
                k for span in bundle.spans for k in span.neighbor_clipped_turn_ids
            }
            cost = {k: v - last[k] for k, v in gw.usage.items()}
            last = gw.usage.copy()
            f.write(
                canonical(
                    dict(
                        **asdict(pred),
                        conversation_id=q["conversation_id"],
                        arm=arm,
                        applicable=True,
                        strict_turn_ids=sorted(strict[q["conversation_id"]]),
                        searchable_turn_ids=ranking.searchable,
                        bundle_turn_ids=sorted(included),
                        bundle_tokens=bundle.total_tokens,
                        bundle=bundle,
                        native_hits=hits[: a.top_k],
                        native_top20=hits[:20],
                        trace=trace,
                        cost=cost,
                        model_sha256=gw.config_hash,
                    )
                )
                + "\n"
            )

        run_external_memory_with_citemem_deref(
            a.method,
            a.memory,
            a.blind,
            a.public,
            gw,
            ranking,
            result_hook=save,
            top_k=max(20, a.top_k),
        )


if __name__ == "__main__":
    main()
