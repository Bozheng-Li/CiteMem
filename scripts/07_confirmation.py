"""Freeze method assets and compute the prespecified one-shot confirm/full-500 reports."""

import argparse
from pathlib import Path
from _bootstrap import ROOT
from citemem.runtime.checkpoint_io import rows, read, dump, file_sha
from citemem.runtime.cli_common import registry
from citemem.runtime.provenance import safe_output
from citemem.evaluation.stage_diagnostics import summarize
from citemem.evaluation.cost_tracker import summarize_cost
from citemem.evaluation.gates import (
    checked,
    require_gate1,
    require_confirmation,
    seal,
    compare_confirm,
)


def scores(path):
    records = list(rows(path))
    result = {
        r["question_id"]: r["score"] for r in records if r.get("applicable", True)
    }
    if len(result) != len(records) or any(not 0 <= v <= 1 for v in result.values()):
        raise ValueError("Expected complete applicable scores with unique IDs")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=["freeze", "report"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gate2", type=Path)
    p.add_argument("--freeze", type=Path)
    p.add_argument("--asset", type=Path, nargs="+")
    p.add_argument("--baseline-arm")
    p.add_argument("--method-arm")
    p.add_argument(
        "--scores", type=Path, help="JSON mapping arm -> split -> scored JSONL path"
    )
    a = p.parse_args()
    out = safe_output(a.output)
    splits = registry()
    if a.op == "freeze":
        if not a.gate2 or not a.asset or not a.baseline_arm or not a.method_arm:
            p.error("Register Gate 2, baseline, method and all frozen weights/configs")
        g = checked(a.gate2, "gate2")
        require_gate1(g["gate1"])
        if a.method_arm == a.baseline_arm:
            p.error("Select distinct method and baseline arms")
        assets = []
        for f in a.asset:
            assets.extend(
                sorted(x for x in f.rglob("*") if x.is_file()) if f.is_dir() else [f]
            )
        if not any(f.suffix in {".safetensors", ".pt", ".bin"} for f in assets):
            p.error("Include the selected model weights or LoRA weights")
        seal(
            out,
            "freeze",
            dict(
                gate2=str(a.gate2.resolve()),
                method_arm=a.method_arm,
                baseline_arm=a.baseline_arm,
            ),
            [
                a.gate2,
                *assets,
                *(
                    x
                    for folder in ("scripts", "plugins")
                    for x in (ROOT / folder).glob("*.py")
                ),
                *(x for x in (ROOT / "configs").rglob("*.yaml")),
                ROOT / "configs/judge_prompt.txt",
                ROOT / "configs/splits/mab_manifest_v2.json",
                ROOT / "configs/protocol_v2.yaml",
                ROOT / "configs/splits/SPLIT_FINGERPRINT.json",
            ],
        )
    else:
        if not a.freeze or not a.scores:
            p.error("The freeze receipt and score inventory are required")
        cfg = require_confirmation(a.freeze)
        files = read(a.scores)
        arms = (cfg["method_arm"], cfg["baseline_arm"])
        data = {arm: {} for arm in arms}
        reports = {arm: {} for arm in arms}
        artifacts = [a.scores, a.freeze]
        mab = read(ROOT / "configs/splits/mab_manifest_v2.json")
        populations = {
            key: set(splits[key])
            for key in ("exploratory_150", "dev_100", "confirm_250")
        }
        populations["memoryagentbench"] = {
            q for h in mab["histories"] for q in h["question_ids"]
        }
        has_mab = [("memoryagentbench" in files[arm]) for arm in arms]
        if any(has_mab) and not all(has_mab):
            p.error("Supply MemoryAgentBench scores for both registered arms")
        names = list(populations) if all(has_mab) else list(populations)[:-1]
        for arm in arms:
            full = []
            for split in names:
                src = a.scores.parent / files[arm][split]
                artifacts.append(src)
                records = list(rows(src))
                result = scores(src)
                if result.keys() != populations[split] or any(
                    r["arm"] != arm for r in records
                ):
                    raise ValueError("Incomplete or wrong frozen population: " + split)
                data[arm][split] = result
                reports[arm][split] = {
                    **summarize(records),
                    "cost": summarize_cost(records),
                }
                if split != "memoryagentbench":
                    full.extend(records)
            data[arm]["full_500"] = {r["question_id"]: r["score"] for r in full}
            reports[arm]["full_500"] = {**summarize(full), "cost": summarize_cost(full)}
        left, right = (data[arm] for arm in arms)
        summary = dict(
            confirm_250=compare_confirm(left["confirm_250"], right["confirm_250"]),
            full_500=compare_confirm(left["full_500"], right["full_500"]),
            gate3_population_complete=all(has_mab),
            reports=reports,
            freeze_sha256=file_sha(a.freeze),
            input_sha256={str(x.resolve()): file_sha(x) for x in artifacts},
        )
        if all(has_mab):
            from citemem.evaluation.blind_judge import paired_bootstrap

            summary["memoryagentbench"] = paired_bootstrap(
                left["memoryagentbench"], right["memoryagentbench"]
            )
        dump(out, summary)
