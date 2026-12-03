#!/usr/bin/env python3
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401 -- initialize the checkout before importing citemem
from citemem.runtime.model_routes import model_yaml
from citemem.runtime.cli_common import gateway_factory
from citemem.runtime.provenance import safe_output
from citemem.runners.ingest_runner import run_ingest


def main():
    p = argparse.ArgumentParser(
        description="Streaming blind ingestion. The only data input is the blind stream."
    )
    p.add_argument("--blind", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-yaml", type=Path, default=model_yaml())
    p.add_argument(
        "--mode", choices=["native", "archive", "citemem"], default="citemem"
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--gate1", type=Path, help="Required for a hundred-history evaluation workload"
    )
    a = p.parse_args()
    # Count complete histories without loading gold or questions into the writer.
    with a.blind.open("rb") as stream:
        count = sum(bool(line.strip()) for line in stream)
    if count >= 90:
        if not a.gate1:
            p.error("Provide --gate1 for large data runs")
        from citemem.evaluation.gates import require_gate1

        require_gate1(a.gate1)
    run_ingest(
        a.blind,
        safe_output(a.output),
        gateway_factory(a.model_yaml, a.output),
        a.mode,
        a.workers,
    )


if __name__ == "__main__":
    main()
