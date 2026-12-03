"""Bind a confirmation partition to one frozen model, input and output before reading answers."""

from _bootstrap import ROOT
from citemem.evaluation.gates import require_confirmation
from citemem.runtime.checkpoint_io import digest, dump, file_sha, lock, read
from citemem.runtime.cli_common import registry
from citemem.runtime.provenance import history_dir, safe_output


def partition(question_ids):
    ids = set(question_ids)
    lme = set(registry()["confirm_250"])
    if ids & lme:
        if ids != lme:
            raise ValueError(
                "Confirmation requires the entire frozen confirm_250 population"
            )
        return "confirm_250"
    if not any(
        "::q" in q and q.split("_")[0] in {"Accurate", "Conflict", "Long", "Test"}
        for q in ids
    ):
        return None
    manifest = ROOT / "configs/splits/mab_manifest_v2.json"
    if (
        file_sha(manifest)
        != read(manifest.parent / "SPLIT_FINGERPRINT.json")["mab_sha256"]
    ):
        raise ValueError("MemoryAgentBench manifest changed")
    registered = {q for h in read(manifest)["histories"] for q in h["question_ids"]}
    if ids != registered:
        raise ValueError("MemoryAgentBench confirmation requires all four capabilities")
    return "memoryagentbench"


def bind(claim, payload):
    """An interrupted run may resume only with the byte-identical plan."""
    with lock(claim.with_suffix(".lock")):
        if claim.exists():
            if read(claim) != payload:
                raise ValueError("This confirmation is already bound to another run")
        else:
            dump(claim, payload)


def claim_run(stage, split, arm, freeze, output, cfg, inputs):
    if not freeze:
        raise ValueError("Confirmation requires a frozen Gate 2 receipt")
    frozen = require_confirmation(freeze)
    if arm not in {frozen["method_arm"], frozen["baseline_arm"]}:
        raise ValueError("Confirmation arm differs from the preregistration")
    if not cfg.source_sha256.items() <= frozen["artifacts"].items():
        raise ValueError(
            "The model YAML and its chat profile must be among the frozen assets"
        )
    directory = ROOT / "runs/confirmation_registry"
    freeze_hash = file_sha(freeze)
    bind(directory / "freeze.json", {"freeze_sha256": freeze_hash})
    payload = dict(
        stage=stage,
        split=split,
        arm=arm,
        freeze_sha256=freeze_hash,
        model_yaml=cfg.source_sha256,
        output=str(safe_output(output)),
        inputs=inputs,
    )
    claim = directory / (digest([stage, split, arm]) + ".json")
    bind(claim, payload)
    return claim


def store_manifest(stores, questions):
    cids = {q["conversation_id"] for q in questions}
    return digest(
        {
            cid: file_sha(history_dir(stores, cid) / "complete.json")
            for cid in sorted(cids)
        }
    )
