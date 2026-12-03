"""Generate training tasks, collect SFT trajectories, freeze Stage A stores, or audit held-out tool errors."""

import argparse
import asyncio
from itertools import islice
from pathlib import Path

import _bootstrap  # noqa: F401 -- initialize the checkout before importing citemem
from citemem.runtime.model_routes import model_yaml
from _public_curriculum import passages, contextualize
from citemem.rl.training_data import synthetic_task, public_tasks
from citemem.rl.sft_builder import build
from citemem.rl.rollout import write_rollout, read_rollout
from citemem.runtime.cli_common import gateway_factory
from citemem.runtime.checkpoint_io import (
    rows,
    dump,
    canonical,
    atomic_stream,
    file_sha,
    digest,
)
from citemem.runtime.provenance import safe_output

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "operation",
        choices=["generate", "sft-reject", "freeze-writer", "heldout-audit"],
    )
    p.add_argument(
        "--source",
        choices=["synthetic_templates", "hotpotqa_train", "musique_train"],
        default="synthetic_templates",
    )
    p.add_argument("--input", type=Path)
    p.add_argument("--model-yaml", type=Path, default=model_yaml())
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sessions", type=int, choices=[8, 16, 24, 32], default=16)
    p.add_argument(
        "--distractors",
        type=Path,
        help="Original public train shard for full-length curriculum sessions",
    )
    p.add_argument("--tokens-per-session", type=int, default=2048)
    p.add_argument(
        "--reader-model-yaml",
        type=Path,
        help="Stage B model profile expected to query a frozen Stage A snapshot",
    )
    p.add_argument("--training-manifest", type=Path)
    a = p.parse_args()
    out = safe_output(a.output)
    g = gateway_factory(a.model_yaml, out)()
    if a.operation == "generate":
        data = (
            (
                synthetic_task(i, a.sessions, g.tokenizer)
                for i in range(a.seed, a.seed + a.count)
            )
            if a.source == "synthetic_templates"
            else islice(
                public_tasks(a.input, a.source, g.tokenizer, a.sessions), a.count
            )
        )
        bank = passages(a.distractors) if a.distractors else None
        generated = []
        with atomic_stream(out / "tasks.jsonl") as f:
            for task in data:
                if bank:
                    task = contextualize(task, bank, g.tokenizer, a.tokens_per_session)
                generated.append(sum(t["token_count"] for t in task["blind"]["turns"]))
                f.write(canonical(task) + "\n")
        if not generated:
            raise ValueError("No training tasks matched the requested shard")
        dump(
            out / "generation.json",
            dict(
                source=a.source,
                count=len(generated),
                sessions=a.sessions,
                token_min=min(generated),
                token_max=max(generated),
                source_sha256=file_sha(a.input) if a.input else None,
                distractors_sha256=file_sha(a.distractors) if bank else None,
                task_sha256=file_sha(out / "tasks.jsonl"),
            ),
        )
    elif a.operation == "sft-reject":
        dump(
            out / "sft_stats.json",
            asyncio.run(build(rows(a.input), g, out / "sft.jsonl")),
        )
    else:

        async def sample(messages):
            return g.chat_policy(messages)[0]

        if a.operation == "heldout-audit" and not a.training_manifest:
            p.error(
                "Provide the SFT training manifest to enforce disjoint held-out histories"
            )
        used = (
            {
                r.get("history", digest(r.get("blind")))
                for r in rows(a.training_manifest)
            }
            if a.training_manifest
            else set()
        )
        reader = g
        if a.reader_model_yaml:
            from citemem.runtime.model_gateway import ModelGateway

            reader = ModelGateway(a.reader_model_yaml)
            if reader.models.embedding != g.models.embedding:
                raise ValueError(
                    "Stage A and Stage B must use the same embedding profile"
                )
        steps = bad = 0
        with atomic_stream(out / "tasks.jsonl") as f:
            for task in rows(a.input):
                key = digest(task["blind"])
                if key in used:
                    raise ValueError("Training / held-out history overlap")
                store, w, _ = asyncio.run(write_rollout(task, g, sample))
                if a.operation == "freeze-writer":
                    dest = out / (key + ".json")
                    store.save(dest, g.config_hash)
                    task.update(
                        frozen_store=str(dest),
                        frozen_store_sha256=file_sha(dest),
                        writer_embedding_space=g.embedding_space,
                        embedding_space=reader.embedding_space,
                    )
                    f.write(canonical(task) + "\n")
                else:
                    _, r, _ = asyncio.run(read_rollout(task, store, g, sample))
                    traces = [t for _, _, t in w + r]
                    steps += len(traces)
                    bad += sum(
                        any(not c["valid"] for c in t.call_outcomes) for t in traces
                    )
        if a.operation == "heldout-audit":
            dump(
                out / "sft_evaluation.json",
                dict(
                    steps=steps,
                    invalid_or_fake_pointer=bad,
                    model_sha256=g.config_hash,
                    data_sha256=file_sha(a.input),
                    training_manifest_sha256=file_sha(a.training_manifest),
                ),
            )
