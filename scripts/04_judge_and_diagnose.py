import argparse
from pathlib import Path

import _bootstrap  # noqa: F401 -- initialize the checkout before importing citemem
from citemem.runtime.model_routes import model_yaml
from _confirm_lock import partition, claim_run
from citemem.evaluation.blind_judge import score_population, paired_bootstrap, PROMPT
from citemem.evaluation.cost_tracker import summarize_cost
from citemem.evaluation.stage_diagnostics import summarize
from citemem.evaluation.gates import seal, require_gate1, decide_gate2
from citemem.runtime.cli_common import registry, gateway_factory
from citemem.runtime.provenance import safe_output
from citemem.runtime.checkpoint_io import (
    read,
    rows,
    dump,
    atomic_stream,
    canonical,
    file_sha,
)


def index(path):
    data = list(rows(path))
    by = {r["question_id"]: r for r in data}
    if len(by) != len(data):
        raise ValueError("Duplicate question IDs")
    return by


def main():
    p = argparse.ArgumentParser(
        description="Manifest JSON maps arm to {predictions, gold}. All paths are manifest-relative or absolute."
    )
    p.add_argument("--model-yaml", type=Path, default=model_yaml(judge=True))
    for k in ("manifest", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--gate1", type=Path)
    p.add_argument("--gate2", action="store_true")
    a = p.parse_args()
    out = safe_output(a.output)
    sources = read(a.manifest)
    gw = gateway_factory(a.model_yaml, out)()
    scored = {}
    reports = {}
    artifacts = [a.manifest, PROMPT, *map(Path, gw.models.source_sha256)]
    reg = registry()
    if a.gate2:
        if not a.gate1:
            p.error("--gate2 requires --gate1")
        require_gate1(a.gate1)
        artifacts.append(a.gate1)
    for arm, spec in sources.items():
        paths = [a.manifest.parent / spec[k] for k in ("gold", "predictions")]
        g, pred = map(index, paths)
        if a.gate2 and not g.keys() <= set(reg["dev_100"]):
            raise ValueError("Gate 2 accepts only frozen dev IDs")
        split = partition(g)
        if split:
            claim_run(
                "judge",
                split,
                arm,
                spec.get("freeze"),
                out,
                gw.models,
                dict(
                    gold=file_sha(paths[0]),
                    predictions=file_sha(paths[1]),
                    prompt=file_sha(PROMPT),
                ),
            )
        label = "fullctx_inwindow" if arm.startswith("fullctx_inwindow_") else arm
        if label == "fullctx_inwindow" and any(
            x.get("length_condition") != arm.rsplit("_", 1)[-1] for x in pred.values()
        ):
            raise ValueError("Wrong full-context length condition")
        records = score_population(g, pred, gw, out, label)
        scored[arm] = records
        reports[arm] = {**summarize(records), "cost": summarize_cost(records)}
        artifacts += paths
        with atomic_stream(out / (arm + ".scores.jsonl")) as f:
            for r in records:
                f.write(
                    canonical(
                        {k: v for k, v in r.items() if k not in {"trace", "bundle"}}
                    )
                    + "\n"
                )
    baseline = scored.get("rag_hybrid", [])
    for arm, records in scored.items():
        left = {
            r["question_id"]: r["score"] for r in records if r.get("applicable", True)
        }
        right = {
            x["question_id"]: x["score"] for x in baseline if x.get("applicable", True)
        }
        paired = left.keys() & right.keys()
        if paired:
            reports[arm]["paired_vs_rag"] = paired_bootstrap(
                {k: left[k] for k in paired}, {k: right[k] for k in paired}
            )
    dump(out / "diagnostics.json", reports)
    if a.gate2:
        decision = decide_gate2(scored, reports, reg["dev_100"])
        seal(
            out / "gate2.json",
            "gate2",
            dict(
                **decision,
                gate1=str(a.gate1.resolve()),
                judge_yaml_sha256=gw.config_hash,
            ),
            artifacts + [out / "diagnostics.json"],
        )
        print(decision)


if __name__ == "__main__":
    main()
