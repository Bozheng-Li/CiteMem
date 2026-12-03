"""The v2 protocol manifest is validated before opening any production clients."""

from functools import lru_cache
import yaml
from .provenance import ROOT


@lru_cache(maxsize=1)
def load_protocol():
    values = yaml.safe_load((ROOT / "configs/protocol_v2.yaml").read_text())
    frozen = dict(
        version=2,
        chunk_tokens=3072,
        prompt_tokens=8192,
        context_tokens=10240,
        evidence_tokens=4096,
        completion_tokens=2048,
        neighbor_tokens=256,
        catalog_line_tokens=32,
        catalog_tokens=1024,
        cue_tokens=64,
        write_steps=5,
        query_steps=4,
        seed=42,
        bootstrap_seed=20261130,
        bootstrap_samples=5000,
        smoke_seed=20261202,
    )
    if values != frozen:
        raise ValueError("Protocol constants differ from registered v2 implementation")
    return values
