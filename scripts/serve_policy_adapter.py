"""Expose the YAML-selected frozen adapter through vLLM inside an existing allocation."""

import argparse
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

import yaml
from _bootstrap import ROOT
from citemem.runtime.checkpoint_io import dump, file_sha
from citemem.runtime.model_routes import is_loopback
from citemem.runtime.provenance import safe_output
from trinity.common.model_config import load_model_config


def command(settings_file):
    s = yaml.safe_load(settings_file.read_text())
    base = settings_file.resolve().parent
    cfg = load_model_config(base / s["model_yaml"])
    base_cfg = load_model_config(base / s["base_yaml"])
    profile = cfg.auxiliary
    adapter = (base / s["adapter"]).resolve()
    conf = adapter / "adapter_config.json"
    weights = adapter / "adapter_model.safetensors"
    meta = json.loads(conf.read_text())
    rank = meta["r"]
    if (
        cfg.main_model_path != base_cfg.main_model_path
        or cfg.embedding != base_cfg.embedding
        or not is_loopback(profile.base_url)
        or not 0 < rank <= s["max_lora_rank"]
        or not weights.stat().st_size
    ):
        raise ValueError(
            "Incompatible base model, adapter rank, weights or embedding configuration"
        )
    target = urlsplit(profile.base_url)
    if (
        target.scheme != "http"
        or target.port is None
        or target.path.rstrip("/") != "/v1"
        or profile.model == base_cfg.auxiliary.model
    ):
        raise ValueError(
            "Expected distinct base and adapter model IDs on a local chat route"
        )
    args = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        cfg.main_model_path,
        "--served-model-name",
        base_cfg.auxiliary.model,
        "--host",
        target.hostname,
        "--port",
        str(target.port),
        "--max-model-len",
        str(s["max_model_len"]),
        "--gpu-memory-utilization",
        str(s["gpu_memory_utilization"]),
        "--enable-lora",
        "--max-lora-rank",
        str(s["max_lora_rank"]),
        "--lora-modules",
        json.dumps(
            {
                "name": profile.model,
                "path": str(adapter),
                "base_model_name": base_cfg.auxiliary.model,
            }
        ),
    ]
    record = dict(
        model_yaml=cfg.source_sha256,
        served_adapter=profile.model,
        adapter=str(adapter),
        weight_sha256=file_sha(weights),
        adapter_config_sha256=file_sha(conf),
        rank=rank,
        endpoint=profile.base_url,
    )
    return cfg, args, record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/serve_rl100.yaml")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--transport-yaml", type=Path)
    a = p.parse_args()
    cfg, args, result = command(a.config)
    out = safe_output(a.output)
    dump(out / "plan.json", result)
    print(json.dumps(result), flush=True)
    if not a.plan_only:
        if not os.getenv("SLURM_STEP_ID") or not os.getenv("SLURM_JOB_ID"):
            p.error("Use an existing allocation step")
        env = os.environ.copy()
        profile = cfg.auxiliary
        if a.transport_yaml:
            creds = yaml.safe_load(a.transport_yaml.read_text())["environment"]
            if profile.api_key_env in creds:
                os.environ.setdefault(
                    profile.api_key_env, str(creds[profile.api_key_env])
                )
        env.update(
            VLLM_API_KEY=profile.api_key(), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
        )
        os.execvpe(sys.executable, args, env)
