"""Exercise the production archive and packer on real smoke histories without model calls."""

import argparse
from pathlib import Path
from _bootstrap import ROOT
from citemem.runtime.model_routes import model_yaml
from citemem.data.blind_io import blind_turns
from citemem.data.chunker import chunk_conversation_sessions
from citemem.retrieval.evidence_packer import (
    EvidencePacker,
    empty_bundle,
    render_bundle,
)
from citemem.runtime.checkpoint_io import file_sha, dump, rows
from citemem.runtime.cli_common import registry
from citemem.runtime.model_gateway import ModelGateway
from citemem.runtime.provenance import safe_output, history_dir
from citemem.runners.ingest_runner import run_history
from citemem.schemas import PackTarget

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data", type=Path, default=ROOT / "runs/data_v21/longmemeval_s/smoke_5"
    )
    p.add_argument("--model-yaml", type=Path, default=model_yaml())
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = safe_output(a.output)
    g = ModelGateway(a.model_yaml)
    records = []
    public = list(rows(a.data / "public/questions_public.jsonl"))
    by_cid = {q["conversation_id"]: q for q in public}
    if {q["question_id"] for q in public} != set(registry()["smoke_5"]):
        raise ValueError("Wrong smoke population")
    for row in rows(a.data / "blind/inputs_blind.jsonl"):
        cid = row["conversation_id"]
        turns = blind_turns(row)
        store = run_history(row, g, out / "stores", "archive")
        folder = history_dir(out / "stores", cid)
        sha = file_sha(folder / "store.json")
        resumed = run_history(row, g, out / "stores", "archive")
        if (
            sha != file_sha(folder / "store.json")
            or list(resumed.archive.turns.values()) != turns
        ):
            raise ValueError("Snapshot was not exactly reproducible")
        chunks = chunk_conversation_sessions(turns, g.tokenizer)
        targets = [PackTarget((t.turn_id,)) for t in turns[:: max(1, len(turns) // 12)]]
        bundle, _ = EvidencePacker().pack_to_budget(
            targets, store, g.tokenizer, empty_bundle(by_cid[cid]["question_id"])
        )
        if (
            bundle.total_tokens != g.tokenizer.count(render_bundle(bundle))
            or bundle.total_tokens > 4096
        ):
            raise ValueError("Invalid evidence cost")
        records.append(
            dict(
                conversation_id=cid,
                turns=len(turns),
                sessions=len(store.archive.sessions),
                body_tokens=sum(t.token_count for t in turns),
                chunks=len(chunks),
                max_chunk=max(c.body_tokens for c in chunks),
                evidence_tokens=bundle.total_tokens,
                store_sha256=sha,
            )
        )
    if g.usage["model_calls"] or g.usage["embedding_calls"] or len(records) != 5:
        raise ValueError("Expected five offline histories")
    result = dict(
        histories=records,
        total_turns=sum(r["turns"] for r in records),
        total_chunks=sum(r["chunks"] for r in records),
        total_tokens=sum(r["body_tokens"] for r in records),
        max_chunk=max(r["max_chunk"] for r in records),
        max_evidence=max(r["evidence_tokens"] for r in records),
        model_calls=0,
    )
    dump(out / "audit.json", result)
    print({k: v for k, v in result.items() if k != "histories"})
