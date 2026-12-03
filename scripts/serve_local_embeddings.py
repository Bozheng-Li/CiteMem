"""Serve CiteMem's frozen embedding weights on the YAML-selected compute-node loopback route."""

import argparse
import hmac
import json
import os
import socket
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from _bootstrap import ROOT
from citemem.runtime.checkpoint_io import dump, file_sha
from citemem.runtime.model_routes import is_loopback
from citemem.runtime.provenance import safe_output
from trinity.common.model_config import load_model_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=ROOT / "configs/embedding_service.yaml"
    )
    p.add_argument("--transport-yaml", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device-index", type=int, default=0)
    a = p.parse_args()
    if not os.getenv("SLURM_STEP_ID") or not os.getenv("SLURM_JOB_ID"):
        p.error("Use an existing allocation step")
    limits = yaml.safe_load(a.config.read_text())
    root = a.config.resolve().parent
    cfg = load_model_config(root / limits["model_yaml"])
    profile = cfg.embedding
    url = urlsplit(profile.base_url)
    if not is_loopback(profile.base_url) or url.scheme != "http" or url.port is None:
        p.error("Select an explicit loopback HTTP port in the embedding model YAML")
    if a.transport_yaml:
        env = yaml.safe_load(a.transport_yaml.read_text())["environment"]
        if profile.api_key_env in env:
            os.environ.setdefault(profile.api_key_env, str(env[profile.api_key_env]))
    auth = ("Bearer " + profile.api_key()).encode()
    weights = (root / limits["weights"]).resolve()
    sha = file_sha(weights / limits["weights_file"])
    if sha != limits["weights_sha256"]:
        raise ValueError(
            "Local weight fingerprint differs from the service configuration"
        )
    route = url.path.rstrip("/")
    out = safe_output(a.output)
    out.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def reply(self, status, body):
            raw = json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def authorized(self):
            return hmac.compare_digest(
                self.headers.get("Authorization", "").encode(), auth
            )

        def do_GET(self):
            if self.path == "/health":
                return self.reply(
                    200,
                    {
                        "status": "ok",
                        "model": profile.model,
                        "dimensions": profile.dimensions,
                        "weights_sha256": sha,
                    },
                )
            if self.path != route + "/models":
                return self.reply(404, {"error": {"message": "Unknown route"}})
            if not self.authorized():
                return self.reply(401, {"error": {"message": "Unauthorized"}})
            self.reply(
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": profile.model, "object": "model", "owned_by": "local"}
                    ],
                },
            )

        def do_POST(self):
            if self.path != route + "/embeddings":
                return self.reply(404, {"error": {"message": "Unknown route"}})
            if not self.authorized():
                return self.reply(401, {"error": {"message": "Unauthorized"}})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= limits["max_request_bytes"]:
                    return self.reply(
                        413, {"error": {"message": "Request size exceeds local limit"}}
                    )
                req = json.loads(self.rfile.read(size))
                if (
                    not isinstance(req, dict)
                    or req.get("model") != profile.model
                    or req.get("dimensions", profile.dimensions) != profile.dimensions
                    or req.get("encoding_format", "float") != "float"
                ):
                    raise ValueError(
                        "Select the frozen model, dimensions and float encoding"
                    )
                texts = req.get("input")
                texts = [texts] if isinstance(texts, str) else texts
                if (
                    not isinstance(texts, list)
                    or not 0 < len(texts) <= limits["max_batch"]
                    or not all(isinstance(t, str) and t.strip() for t in texts)
                ):
                    raise ValueError("Expected a bounded batch of nonempty texts")
                vectors, n = encoder.encode(texts)
            except (ValueError, UnicodeError):
                return self.reply(
                    400,
                    {"error": {"message": "Invalid embedding request or token budget"}},
                )
            except RuntimeError as exc:
                print("Embedding request failed: " + type(exc).__name__, flush=True)
                return self.reply(503, {"error": {"message": "Local encoder failed"}})
            self.reply(
                200,
                {
                    "object": "list",
                    "model": profile.model,
                    "data": [
                        {"object": "embedding", "index": i, "embedding": v}
                        for i, v in enumerate(vectors)
                    ],
                    "usage": {"prompt_tokens": n, "total_tokens": n},
                },
            )

    from citemem.runtime.local_encoder import LocalEncoder
    import torch

    # Bind before loading GPU weights so duplicate starts fail cheaply.
    with HTTPServer((url.hostname, url.port), Handler) as server:
        if not torch.cuda.is_available():
            p.error("Allocated CUDA device required")
        torch.cuda.set_device(a.device_index)
        encoder = LocalEncoder(
            weights, profile.dimensions, limits, torch.device("cuda", a.device_index)
        )
        vectors, _ = encoder.encode(["CiteMem readiness"])
        if len(vectors[0]) != profile.dimensions:
            raise ValueError("Encoder readiness failed")
        ready = dict(
            node=socket.gethostname(),
            step=os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"],
            device=a.device_index,
            model=profile.model,
            base_url=profile.base_url,
            dimensions=profile.dimensions,
            weights_sha256=sha,
            model_yaml=cfg.source_sha256,
            service_sha256=file_sha(a.config),
            encoder_sha256=file_sha(ROOT / "src/citemem/runtime/local_encoder.py"),
        )
        dump(out / "ready.json", ready)
        print(json.dumps(ready), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
