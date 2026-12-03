#!/usr/bin/env python3
import argparse
from dataclasses import asdict
from pathlib import Path
from _bootstrap import ROOT
from citemem.runtime.model_routes import model_yaml
from citemem.runtime.checkpoint_io import dump
from citemem.runtime.provenance import PROJECT, safe_output
from citemem.data.splitter import freeze_aligned_splits, freeze_mab
from citemem.data.normalizer import export_isolated_datasets
from citemem.runtime.tokenizer_budget import TokenizerBudget
from trinity.common.model_config import load_model_config


def main():
    p = argparse.ArgumentParser(
        description="Freeze both official benchmarks; optionally export isolated data."
    )
    p.add_argument(
        "--dataset",
        choices=["longmemeval_s", "memoryagentbench", "locomo"],
        default="longmemeval_s",
    )
    p.add_argument(
        "--export",
        choices=["smoke_5", "dev_100", "exploratory_150", "confirm_250", "all"],
    )
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--freeze", type=Path, help="Required to export a confirmation benchmark"
    )
    p.add_argument("--model-yaml", type=Path, default=model_yaml())
    a = p.parse_args()
    lme = PROJECT / "data/longmemeval/cleaned/longmemeval_s_cleaned.json"
    mab = PROJECT / "data/memoryagentbench/data"
    pilot = PROJECT / "baseline_longctx_pilot_20261201"
    dest = ROOT / "configs/splits"
    registry = freeze_aligned_splits(
        lme,
        pilot / "SAMPLE_MANIFEST.json",
        pilot / "mechanism_diagnosis_20261202/inputs/natural_100/SAMPLE_MANIFEST.json",
        dest,
    )
    manifest = freeze_mab(mab, dest)
    print(
        {k: len(v) for k, v in asdict(registry).items()},
        "MAB histories:",
        len(manifest),
        flush=True,
    )
    if a.export:
        if (a.dataset == "longmemeval_s") == (a.export == "all"):
            p.error("Select a frozen LME split or all for another benchmark")
        if a.export == "confirm_250" or a.dataset == "memoryagentbench":
            from citemem.evaluation.gates import require_confirmation

            if not a.freeze:
                p.error("Provide --freeze before exporting confirmation data")
            require_confirmation(a.freeze)
        source = {
            "longmemeval_s": lme,
            "memoryagentbench": mab,
            "locomo": PROJECT / "data/locomo/locomo10.json",
        }[a.dataset]
        ids = getattr(registry, a.export) if a.dataset == "longmemeval_s" else None
        out = safe_output(a.output or ROOT / "runs/data_v21" / a.dataset / a.export)
        stats = export_isolated_datasets(
            source,
            a.dataset,
            ids,
            out / "blind/inputs_blind.jsonl",
            out / "sealed/gold_sealed.jsonl",
            TokenizerBudget.from_models(load_model_config(a.model_yaml)),
        )
        # The public question file has a separate directory from the sealed labels.
        public = out / "public/questions_public.jsonl"
        public.parent.mkdir(parents=True, exist_ok=True)
        (out / "sealed/questions_public.jsonl").replace(public)
        from citemem.runtime.checkpoint_io import file_sha

        dump(
            out / "export.json",
            dict(
                dataset=a.dataset,
                split=a.export,
                registry_sha256=file_sha(dest / "longmemeval_splits_v2.json"),
                public_sha256=file_sha(public),
                **asdict(stats),
            ),
        )
        print(asdict(stats))


if __name__ == "__main__":
    main()
