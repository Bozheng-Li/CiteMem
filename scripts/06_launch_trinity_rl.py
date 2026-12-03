"""Run one gated stage inside an existing Slurm allocation; keep all Trinity writes project-local."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import yaml
from _bootstrap import ROOT
from citemem.runtime.model_routes import model_yaml
from citemem.evaluation.gates import require_training_gate
from citemem.runtime.checkpoint_io import dump, read, rows, file_sha
from citemem.runtime.provenance import PROJECT, safe_output
from citemem.rl.training_data import validate_task
from trinity.common.model_config import load_model_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["sft", "a", "b"], required=True)
    p.add_argument("--allocation", required=True)
    p.add_argument("--model-yaml", type=Path, default=model_yaml())
    for k in ("gate2", "train", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--sft-evaluation", type=Path)
    p.add_argument("--inside-step", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    require_training_gate(a.gate2)
    output = safe_output(a.output)
    if not a.allocation.isdecimal():
        p.error("Expected an existing Slurm job ID")
    a.train = a.train.resolve()
    a.gate2 = a.gate2.resolve()
    if a.adapter:
        a.adapter = a.adapter.resolve()
    if a.sft_evaluation:
        a.sft_evaluation = a.sft_evaluation.resolve()
    cfg = load_model_config(a.model_yaml.resolve())
    env = os.environ.copy()
    env.update(
        AGEMEM_MODEL_CONFIG=str(cfg.path),
        AGEMEM_MODEL_CONFIG_SHA256=json.dumps(cfg.source_sha256),
        TRINITY_MODEL_PATH=cfg.main_model_path,
        TRINITY_CHECKPOINT_ROOT_DIR=str(output / "checkpoints"),
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    if not a.inside_step:
        name = subprocess.check_output(
            ["squeue", "-h", "-j", a.allocation, "-o", "%j|%T"], text=True
        ).strip()
        if name != "llm-train|RUNNING":
            p.error("Existing allocation must be a running llm-train")
        subprocess.run(
            [
                "srun",
                "--jobid=" + a.allocation,
                "--overlap",
                "--ntasks=1",
                sys.executable,
                str(Path(__file__).resolve()),
                *sys.argv[1:],
                "--inside-step",
            ],
            env=env,
            check=True,
        )
        return
    if os.environ.get("SLURM_JOB_ID") != a.allocation or not os.environ.get(
        "SLURM_STEP_ID"
    ):
        p.error("Training requires the requested independent job step")
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(output)
    os.environ.update(env)
    if a.stage == "sft":
        from citemem.rl.sft_builder import train_sft

        s = yaml.safe_load((ROOT / "configs/trinity/sft_coldstart.yaml").read_text())
        train_sft(cfg.path, a.train.resolve(), output, s)
        return
    if (
        not a.adapter
        or not (a.adapter / "adapter_config.json").is_file()
        or not a.sft_evaluation
    ):
        p.error("GRPO requires the previous adapter and held-out SFT tool evaluation")
    evaluation = read(a.sft_evaluation)
    if (
        evaluation["steps"] <= 0
        or evaluation["invalid_or_fake_pointer"] / evaluation["steps"] >= 0.01
    ):
        p.error("Held-out SFT invalid/fake-pointer rate must be below 1%")
    stage = "a_write" if a.stage == "a" else "b_read"
    s = yaml.safe_load((ROOT / f"configs/trinity/grpo_stage_{stage}.yaml").read_text())
    train = a.train.resolve()
    task_rows = []
    last = 0
    for task in rows(train):
        validate_task(task)
        n = len({v["session_index"] for v in task["blind"]["turns"]})
        if n not in s["sessions"] or n < last:
            p.error("Invalid curriculum order or window size")
        last = n
        if a.stage == "b" and (
            not task.get("frozen_store")
            or file_sha(task["frozen_store"]) != task["frozen_store_sha256"]
        ):
            p.error("Read training requires frozen Stage A stores")
        task_rows.append(
            {
                "episode": json.dumps(task, ensure_ascii=False),
                "question": task["question"],
                "answer": task["reference_answers"][0],
            }
        )
    if not task_rows:
        p.error("Empty training set")
    import pyarrow as pa
    import pyarrow.parquet as pq

    shard = output / "taskset" / "train.parquet"
    shard.parent.mkdir(exist_ok=True)
    pq.write_table(pa.Table.from_pylist(task_rows), shard)
    config = yaml.safe_load((PROJECT / s["upstream"]).read_text())
    config.update(
        project="CiteMem",
        name="grpo_" + stage,
        checkpoint_root_dir=str(output / "checkpoints"),
    )
    config["algorithm"].update(
        repeat_times=s["repeat_times"],
        algorithm_type="grpo",
        kl_loss_fn="k2",
        kl_loss_fn_args={"kl_coef": s["kl_coef"], "adaptive": False},
    )
    config["model"].update(
        model_path=cfg.main_model_path,
        max_prompt_tokens=s["max_prompt_tokens"],
        max_response_tokens=s["max_response_tokens"],
        lora_configs=[
            dict(
                name="lora",
                lora_rank=s["rank"],
                lora_alpha=s["alpha"],
                path=str(a.adapter.resolve()),
            )
        ],
    )
    inputs = config["buffer"]["explorer_input"]
    inputs["default_workflow_type"] = s["workflow"]
    inputs["taskset"].update(
        name="citemem_public_train",
        path=str(shard.parent),
        split="train",
        workflow_args={},
        rollout_args={"temperature": s["temperature"]},
    )
    config["buffer"]["trainer_input"]["experience_buffer"].update(
        name="citemem_" + stage, path="sqlite:///" + str(output / "experience.db")
    )
    # Trinity's plugin loader copies files into its package. Make a private code copy instead of mutating Code/trinity.
    runtime = output / "runtime"
    runtime.mkdir(exist_ok=True)
    if not (runtime / "trinity").exists():
        shutil.copytree(
            PROJECT / "Code/trinity",
            runtime / "trinity",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    shutil.copy2(
        ROOT / "plugins/citemem_workflows.py",
        runtime / "trinity/plugins/citemem_workflows.py",
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(runtime),
            str(ROOT / "src"),
            str(PROJECT / "Code"),
            env.get("PYTHONPATH", ""),
        ]
    )
    env["TRINITY_MODEL_PATH"] = cfg.main_model_path
    runtime_keys = {
        "PYTHONPATH",
        "AGEMEM_MODEL_CONFIG",
        "AGEMEM_MODEL_CONFIG_SHA256",
        cfg.embedding.api_key_env,
        cfg.auxiliary.api_key_env,
    }
    # Keep credential values in process environment, never in materialized YAML or manifests.
    config["explorer"]["env_vars"] = {
        k: v
        for k, v in env.items()
        if k in runtime_keys
        and k not in {cfg.embedding.api_key_env, cfg.auxiliary.api_key_env}
    }
    plan = output / "trinity.yaml"
    plan.write_text(yaml.safe_dump(config, sort_keys=False))
    dump(
        output / "launch.json",
        dict(
            stage=stage,
            gate2_sha256=file_sha(a.gate2),
            model_yaml=cfg.source_sha256,
            data_sha256=file_sha(train),
            yaml_sha256=file_sha(plan),
        ),
    )
    subprocess.run(
        [sys.executable, "-m", "trinity.cli.launcher", "run", "--config", str(plan)],
        cwd=output,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
