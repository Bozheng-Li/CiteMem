import argparse
from pathlib import Path
from _bootstrap import ROOT
from citemem.runtime.model_routes import model_yaml
from citemem.runtime.provenance import PROJECT, safe_output
from citemem.runtime.tokenizer_budget import TokenizerBudget
from citemem.data.length_variants import export_variants
from trinity.common.model_config import load_model_config

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True, choices=["16K", "32K", "64K"])
    p.add_argument("--model-yaml", type=Path, default=model_yaml())
    a = p.parse_args()
    export_variants(
        PROJECT / "data/longmemeval/cleaned/longmemeval_s_cleaned.json",
        PROJECT
        / "baseline_longctx_pilot_20261201/mechanism_diagnosis_20261202/inputs/diagnostic_370",
        safe_output(ROOT / "runs/data_v21/length" / a.condition),
        a.condition,
        TokenizerBudget.from_models(load_model_config(a.model_yaml)),
    )
