from citemem.runtime.provenance import ROOT, safe_output
from citemem.runtime.model_gateway import ModelGateway
from citemem.runtime.embedding_cache import CachedGateway
from citemem.runtime.checkpoint_io import read, file_sha


def gateway_factory(model_yaml, output):
    from threading import local

    state = local()
    output = safe_output(output)

    def get():
        if not hasattr(state, "gateway"):
            base = ModelGateway(
                model_yaml, request_audit_jsonl=output / "requests.jsonl"
            )
            state.gateway = CachedGateway(base, output / "embeddings.sqlite")
        return state.gateway

    return get


def registry():
    root = ROOT / "configs/splits"
    fp = read(root / "SPLIT_FINGERPRINT.json")
    if fp["registry_sha256"] != file_sha(root / "longmemeval_splits_v2.json"):
        raise ValueError("Split registry fingerprint mismatch")
    return read(root / "longmemeval_splits_v2.json")
