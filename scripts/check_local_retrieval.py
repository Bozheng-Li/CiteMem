"""Exercise real L1 and L0 search, exact dereference and cache reuse using synthetic facts."""

import argparse
import json
import os
from pathlib import Path

import yaml
import _bootstrap  # noqa: F401
from citemem.data.chunker import chunk_conversation_sessions
from citemem.env.citemem_write_env import CiteMemWriteEnv
from citemem.retrieval.evidence_packer import (
    EvidencePacker,
    empty_bundle,
    render_bundle,
)
from citemem.retrieval.hybrid_searcher import HybridSearcher
from citemem.runtime.checkpoint_io import dump
from citemem.runtime.cli_common import gateway_factory
from citemem.runtime.model_routes import is_loopback, model_yaml
from citemem.runtime.provenance import safe_output
from citemem.schemas import NormalizedTurn
from citemem.storage.store_bundle import StoreBundle


def exercise(gateway):
    tok = gateway.tokenizer
    store = StoreBundle(tok)
    facts = [
        "成熟的香蕉果皮通常是黄色的。",
        "The astronomer used a telescope to observe distant galaxies.",
    ]
    for i, text in enumerate(facts):
        sid = f"S{i:04d}"
        turn = NormalizedTurn(
            "synthetic-retrieval",
            sid,
            i,
            "2020-01-01",
            sid + "::t0000",
            "user",
            text,
            tok.count(text),
        )
        chunk = chunk_conversation_sessions([turn], tok)[0]
        store.archive.append_chunk(chunk)
        env = CiteMemWriteEnv(gateway)
        env.reset(chunk, store, [])
        args = [
            {
                "name": "Add_cited_memory",
                "arguments": {"cue": text, "source_turn_ids": [turn.turn_id]},
            },
            {
                "name": "Commit_session",
                "arguments": {"topic_tag": "topic", "key_entities": []},
            },
        ]
        result = env.step(
            "<think></think><tool_call>"
            + json.dumps(args, ensure_ascii=False)
            + "</tool_call>"
        )
        if not result.done or not all(x["valid"] for x in result.trace.call_outcomes):
            raise ValueError("Synthetic writer tool dispatch failed")
    search = HybridSearcher()
    query = "What color is a ripe banana?"
    hits = {}
    for scope in ("l1_only", "l0_only", "l1_and_l0"):
        cards = search.search_candidates(query, store, gateway, scope=scope, top_k=2)
        if not cards or cards[0].turn_ids != ("S0000::t0000",):
            raise ValueError("Wrong first hit for " + scope)
        hits[scope] = cards[0].turn_ids[0]
    bundle, _ = EvidencePacker().pack_to_budget(
        [cards[0].target()], store, tok, empty_bundle("probe")
    )
    if facts[0] not in render_bundle(bundle) or not 0 < bundle.total_tokens <= 4096:
        raise ValueError("Dereferenced window or evidence budget failed")
    before = gateway.usage["embedding_calls"]
    search.search_candidates(query, store, gateway, scope="l1_and_l0", top_k=2)
    if gateway.usage["embedding_calls"] != before:
        raise ValueError("Duplicate query did not hit the vector cache")
    return dict(
        model=gateway.models.embedding.model,
        embedding_space=gateway.embedding_space,
        dimensions=gateway.models.embedding.dimensions,
        first_hits=hits,
        archived=tuple(store.archive.turns),
        index_size=len(store.index.entries),
        bundle_tokens=bundle.total_tokens,
        embedding_calls=before,
        repeat_embedding_calls=gateway.usage["embedding_calls"] - before,
        policy_calls=gateway.usage["model_calls"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-yaml", type=Path, default=model_yaml())
    p.add_argument("--transport-yaml", type=Path)
    a = p.parse_args()
    output = safe_output(a.output)
    gw = gateway_factory(a.model_yaml, output)()
    if not is_loopback(gw.models.embedding.base_url):
        p.error("Select an in-node embedding service")
    if a.transport_yaml:
        env = yaml.safe_load(a.transport_yaml.read_text())["environment"]
        key = gw.models.embedding.api_key_env
        if key in env:
            os.environ.setdefault(key, str(env[key]))
    result = exercise(gw)
    dump(output / "retrieval.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
