"""Execute the frozen Gate 2 arms sequentially and reuse every common blind snapshot."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml
from _bootstrap import ROOT
from citemem.evaluation.gates import require_gate1
from citemem.runtime.checkpoint_io import dump, file_sha, read, rows
from citemem.runtime.cli_common import registry
from citemem.runtime.model_routes import model_yaml
from citemem.runtime.provenance import safe_output
from trinity.common.model_config import load_model_config


def inventory(data, ids, *, condition=None):
    export = read(data / "export.json")
    blind = data / "blind/inputs_blind.jsonl"
    public = data / "public/questions_public.jsonl"
    gold = data / "sealed/gold_sealed.jsonl"
    if len(ids) != len(set(ids)) or {q["question_id"] for q in rows(public)} != set(
        ids
    ):
        raise ValueError("Population differs from the frozen Gate 2 partition")
    if (condition and export.get("length_condition") != condition) or (
        not condition and export.get("split") != "dev_100"
    ):
        raise ValueError("Incorrect dev or in-window export")
    if any(
        file_sha(p) != export[k]
        for p, k in [
            (blind, "blind_sha256"),
            (public, "public_sha256"),
            (gold, "gold_sha256"),
        ]
    ):
        raise ValueError("Export or one of its streams changed")
    return blind, public, gold


def run(a):
    gate = a.gate1.resolve()
    require_gate1(gate)
    out = safe_output(a.output)
    ids = registry()["dev_100"]
    main = inventory(a.data, ids)
    short = {
        c: inventory(
            a.variants / c, [q for q in ids if not q.endswith("_abs")], condition=c
        )
        for c in ("16K", "32K")
    }
    models = {
        name: load_model_config(path)
        for name, path in [("base", a.base), ("rl100", a.rl100), ("judge", a.judge)]
    }
    if len({m.embedding for m in models.values()}) != 1:
        raise ValueError("All arms require one embedding space")
    if models["base"].auxiliary.model == models["rl100"].auxiliary.model:
        raise ValueError("RL100 must identify its own served adapter")
    env = os.environ.copy()
    if a.transport_yaml:
        values = yaml.safe_load(a.transport_yaml.read_text())["environment"]
        for cfg in models.values():
            for p in (cfg.auxiliary, cfg.embedding):
                if p.api_key_env in values:
                    env.setdefault(p.api_key_env, str(values[p.api_key_env]))
    plan = []
    manifest = {}

    def cmd(tool, cfg, *args):
        argv = [
            sys.executable,
            str(ROOT / "scripts" / tool),
            "--model-yaml",
            str(cfg.path),
            *map(str, args),
        ]
        plan.append(argv)
        if not a.plan_only:
            child = {
                **env,
                "AGEMEM_MODEL_CONFIG": str(cfg.path),
                "AGEMEM_MODEL_CONFIG_SHA256": json.dumps(cfg.source_sha256),
            }
            subprocess.run(argv, env=child, check=True)

    def armset(writer, key, inputs, arms, condition=None):
        blind, public, gold = inputs
        cfg = models[key]
        store = out / "stores" / f"{condition or 'natural'}_{writer}_{key}"
        cmd(
            "02_run_ingest.py",
            cfg,
            "--gate1",
            gate,
            "--blind",
            blind,
            "--mode",
            writer,
            "--output",
            store,
        )
        for arm in arms:
            label = arm if not condition else arm + "_" + condition
            dest = out / "predictions" / label
            extra = (
                ["--oracle-gold", gold]
                if arm == "oracle_upper"
                else ["--length-condition", condition]
                if condition
                else []
            )
            cmd(
                "03_run_query_eval.py",
                cfg,
                "--gate1",
                gate,
                "--arm",
                arm,
                "--stores",
                store,
                "--public",
                public,
                "--output",
                dest,
                *extra,
            )
            manifest[label] = {
                "predictions": str(dest / "predictions.jsonl"),
                "gold": str(gold.resolve()),
            }

    armset("archive", "base", main, ["rag_hybrid", "oracle_upper"])
    armset("native", "base", main, ["agemem_norl_native", "agemem_norl_deref"])
    armset("native", "rl100", main, ["agemem_rl100_native", "agemem_rl100_deref"])
    armset("citemem", "base", main, ["citemem_norl"])
    for c, inputs in short.items():
        armset("archive", "base", inputs, ["fullctx_inwindow"], c)
    mf = out / "judge_manifest.json"
    dump(mf, manifest)
    cmd(
        "04_judge_and_diagnose.py",
        models["judge"],
        "--manifest",
        mf,
        "--output",
        out / "evaluation",
        "--gate1",
        gate,
        "--gate2",
    )
    dump(
        out / "plan.json",
        {
            "arms": list(manifest),
            "commands": plan,
            "gate1_sha256": file_sha(gate),
            "execution_requested": not a.plan_only,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=model_yaml())
    p.add_argument(
        "--rl100", type=Path, default=ROOT / "configs/model_rl100_local.yaml"
    )
    p.add_argument(
        "--judge", type=Path, default=ROOT / "configs/judge_local_embedding.yaml"
    )
    p.add_argument("--transport-yaml", type=Path)
    p.add_argument(
        "--data", type=Path, default=ROOT / "runs/data_v21/longmemeval_s/dev_100"
    )
    p.add_argument("--variants", type=Path, default=ROOT / "runs/data_v21/length")
    p.add_argument("--gate1", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plan-only", action="store_true")
    a = p.parse_args()
    if not a.plan_only and not os.getenv("SLURM_STEP_ID"):
        p.error("Execute model requests in an independent compute-node step")
    run(a)
