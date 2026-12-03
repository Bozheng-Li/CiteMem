#!/usr/bin/env python3
"""Capture exact argv, code/test/data identity and raw stdout/stderr, including on failure."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import time
from _bootstrap import ROOT
from citemem.runtime.checkpoint_io import digest, dump, file_sha, lock
from citemem.runtime.provenance import safe_output, tree_hash


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--cwd", type=Path, default=ROOT)
    p.add_argument("--fixture", type=Path, action="append", default=[])
    p.add_argument("argv", nargs=argparse.REMAINDER)
    a = p.parse_args()
    argv = a.argv[1:] if a.argv[:1] == ["--"] else a.argv
    if not argv:
        p.error("command required")
    identity = dict(
        cwd=str(a.cwd.resolve()),
        argv=argv,
        runtime=[sys.executable, sys.version],
        source=tree_hash(ROOT / "src"),
        scripts=tree_hash(ROOT / "scripts"),
        tests=tree_hash(ROOT / "tests"),
        config={
            str(x.relative_to(ROOT)): file_sha(x)
            for x in (ROOT / "configs").rglob("*")
            if x.is_file() and "splits" not in x.parts
        },
        fixtures={str(x): file_sha(x) for x in a.fixture},
        env={
            k: os.getenv(k)
            for k in (
                "PYTHONPATH",
                "HF_HUB_OFFLINE",
                "CUDA_VISIBLE_DEVICES",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
                "AGEMEM_MODEL_CONFIG",
            )
        },
    )
    out = safe_output(ROOT / "verification" / a.name / digest(identity)[:18])
    out.mkdir(parents=True, exist_ok=True)
    with lock(out / "run.lock"):
        if (out / "result.json").exists():
            raise SystemExit("Command fingerprint already executed: " + str(out))
        dump(out / "fingerprint.json", identity)
        print("receipt", out, flush=True)
        start = time()
        with (out / "stdout.log").open("wb") as o, (out / "stderr.log").open("wb") as e:
            rc = subprocess.run(argv, cwd=a.cwd, stdout=o, stderr=e).returncode
        dump(
            out / "result.json",
            dict(
                exit_code=rc,
                seconds=time() - start,
                stdout_sha256=file_sha(out / "stdout.log"),
                stderr_sha256=file_sha(out / "stderr.log"),
            ),
        )
        for log in ("stdout.log", "stderr.log"):
            print((out / log).read_text(errors="replace")[-2800:])
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
