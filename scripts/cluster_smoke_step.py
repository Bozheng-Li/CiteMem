"""Check live in-node routes and optionally run the five-history gate inside an allocation."""

import argparse
import json
import math
import os
import socket
import subprocess
import sys
from pathlib import Path

import yaml
from _bootstrap import ROOT
from citemem.runtime.model_routes import is_loopback, model_yaml
from citemem.runtime.provenance import safe_output
from citemem.runtime.model_gateway import ModelGateway
from citemem.runtime.checkpoint_io import dump


def probe(gw):
    query = "What color is a ripe banana?"
    related = "成熟的香蕉果皮通常是黄色的。"
    distractor = "A telescope uses a mirror to observe distant stars and galaxies."
    q, good, other = gw.embed_batch([query, related, distractor])
    single = gw.embed_batch([related])[0]
    parity = sum(x * y for x, y in zip(good, single, strict=True))
    if parity < 0.999:
        raise ValueError("Batched and individual local pooling disagree")
    norms = [math.hypot(*v) for v in (q, good, other)]
    scores = [sum(x * y for x, y in zip(q, v, strict=True)) for v in (good, other)]
    if (
        any(len(v) != gw.models.embedding.dimensions for v in (q, good, other))
        or not all(math.isclose(n, 1.0, abs_tol=1e-5) for n in norms)
        or not scores[0] > scores[1]
    ):
        raise ValueError(
            f"Local retrieval preflight failed: norms={norms}, cosines={scores}"
        )
    text, *_ = gw.chat_policy(
        [{"role": "user", "content": "Reply with OK."}], max_tokens=8
    )
    if not text.strip():
        raise ValueError("Local chat readiness request returned empty text")
    return dict(
        model_sha256=gw.config_hash,
        embedding_space_sha256=gw.embedding_space,
        embedding_model=gw.models.embedding.model,
        embedding_url=gw.models.embedding.base_url,
        embedding_dimensions=len(q),
        norms=norms,
        batch_vs_single_cosine=parity,
        same_topic_cosine=scores[0],
        unrelated_cosine=scores[1],
        embedding_calls=gw.usage["embedding_calls"],
        chat_model=gw.models.auxiliary.model,
        chat_url=gw.models.auxiliary.base_url,
        node=socket.gethostname(),
        slurm_step=os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transport-yaml",
        type=Path,
        help="Optional credential source for the two loopback services",
    )
    parser.add_argument("--model-yaml", type=Path, default=model_yaml())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tests-receipt", type=Path)
    args = parser.parse_args()
    if not os.getenv("SLURM_STEP_ID") or not os.getenv("SLURM_JOB_ID"):
        parser.error("Run in an existing allocation step")
    out = safe_output(args.output)
    out.mkdir(parents=True, exist_ok=True)
    gw = ModelGateway(
        args.model_yaml, request_audit_jsonl=out / "preflight_requests.jsonl"
    )
    profiles = (gw.models.embedding, gw.models.auxiliary)
    if not all(is_loopback(profile.base_url) for profile in profiles):
        parser.error("Smoke testing requires in-node embedding and chat services")
    if args.transport_yaml:
        transport = yaml.safe_load(args.transport_yaml.read_text(encoding="utf-8"))[
            "environment"
        ]
        for profile in profiles:
            key = profile.api_key_env
            if key in transport:
                os.environ.setdefault(key, str(transport[key]))
    for profile in profiles:
        profile.api_key()
    os.environ.update(
        AGEMEM_MODEL_CONFIG=str(gw.models.path),
        AGEMEM_MODEL_CONFIG_SHA256=json.dumps(gw.models.source_sha256),
    )
    result = probe(gw)
    dump(out / "preflight.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.tests_receipt:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/01_run_gate1_smoke5.py"),
                "--model-yaml",
                str(gw.models.path),
                "--tests-receipt",
                str(args.tests_receipt.resolve()),
                "--output",
                str(out),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
