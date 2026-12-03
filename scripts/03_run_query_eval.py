import argparse
from pathlib import Path

import _bootstrap  # noqa: F401 -- initialize the checkout before importing citemem
from citemem.runtime.model_routes import model_yaml
from citemem.runtime.cli_common import gateway_factory, registry
from citemem.runtime.provenance import safe_output
from citemem.runtime.checkpoint_io import rows, file_sha
from _confirm_lock import claim_run, partition, store_manifest
from trinity.common.model_config import load_model_config
from citemem.evaluation.gates import require_gate1
from citemem.runners.query_runner import run_queries, ARMS

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-yaml", type=Path, default=model_yaml())
    for k in ("public", "stores", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--arm", choices=sorted(ARMS), required=True)
    p.add_argument("--oracle-gold", type=Path)
    p.add_argument("--gate1", type=Path)
    p.add_argument("--freeze", type=Path)
    p.add_argument("--length-condition", choices=["16K", "32K"])
    a = p.parse_args()
    questions = list(rows(a.public))
    ids = {q["question_id"] for q in questions}
    splits = registry()
    if not ids:
        p.error("Empty public stream")
    confirmation = partition(ids)
    if confirmation:
        claim_run(
            "prediction",
            confirmation,
            a.arm,
            a.freeze,
            a.output,
            load_model_config(a.model_yaml),
            dict(
                public=file_sha(a.public),
                stores=store_manifest(a.stores, questions),
                length=a.length_condition,
            ),
        )
    elif len(ids) >= 90 or (
        ids & set(splits["dev_100"]) and not ids <= set(splits["smoke_5"])
    ):
        if not a.gate1:
            p.error("Development diagnostics require Gate 1")
        require_gate1(a.gate1)
    if (a.arm == "oracle_upper") != bool(a.oracle_gold):
        p.error("Only the oracle arm takes sealed gold")
    points = (
        {r["question_id"]: r["gold_turn_ids"] for r in rows(a.oracle_gold)}
        if a.oracle_gold
        else None
    )
    if points is not None and set(points) != ids:
        raise ValueError("Oracle inputs differ from public question population")
    run_queries(
        a.public,
        a.stores,
        gateway_factory(a.model_yaml, a.output)(),
        a.arm,
        safe_output(a.output),
        oracle_pointers=points,
        length_condition=a.length_condition,
    )
