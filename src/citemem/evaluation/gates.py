from pathlib import Path
from citemem.runtime.checkpoint_io import file_sha, read, dump, digest
from citemem.runtime.provenance import implementation_hash
from .blind_judge import paired_bootstrap

ARMS = (
    "rag_hybrid",
    "agemem_norl_native",
    "agemem_norl_deref",
    "agemem_rl100_native",
    "agemem_rl100_deref",
    "citemem_norl",
    "oracle_upper",
)


def seal(path, gate, payload, artifacts):
    data = dict(
        gate=gate,
        code_sha256=implementation_hash(),
        artifacts={str(Path(p).resolve()): file_sha(p) for p in artifacts},
        **payload,
    )
    dump(path, dict(data=data, sha256=digest(data)))
    return data


def checked(path, gate):
    value = read(path)
    data = value["data"]
    if (
        data["gate"] != gate
        or digest(data) != value["sha256"]
        or data["code_sha256"] != implementation_hash()
    ):
        raise ValueError(f"Stale or invalid {gate} receipt")
    if not data["artifacts"] or any(
        file_sha(p) != h for p, h in data["artifacts"].items()
    ):
        raise ValueError("Receipt artifacts changed")
    return data


def require_gate1(path):
    data = checked(path, "gate1")
    if not data.get("passed") or len(data.get("question_ids", [])) != 5:
        raise ValueError("Gate 1 has not passed")
    return data


def decide_gate2(scored, reports, expected):
    if set(scored) != set(ARMS) | {"fullctx_inwindow_16K", "fullctx_inwindow_32K"}:
        raise ValueError("Incomplete Gate 2 arms / length conditions")
    expected = set(expected)
    for arm, rows in scored.items():
        keys = [r["question_id"] for r in rows]
        wanted = (
            {q for q in expected if not q.endswith("_abs")}
            if arm.startswith("fullctx")
            else expected
        )
        if (
            set(keys) != wanted
            or len(keys) != len(wanted)
            or any(r.get("error") == "MISSING_PREDICTION" for r in rows)
        ):
            raise ValueError(f"Incomplete frozen population for {arm}")
    for name in ("agemem_norl", "agemem_rl100"):
        a, b = [
            [
                (r["question_id"], r["store_sha256"], r["writer_identity"])
                for r in scored[name + "_" + view]
            ]
            for view in ("native", "deref")
        ]
        if sorted(a) != sorted(b):
            raise ValueError("Native dual views did not replay the same writes")
    if {r["writer_identity"] for r in scored["agemem_norl_native"]} & {
        r["writer_identity"] for r in scored["agemem_rl100_native"]
    }:
        raise ValueError("RL100 and No-RL used the same writer identity")
    diffs = []
    for name in ("agemem_norl", "agemem_rl100"):
        diffs.append(
            reports[name + "_deref"]["overall"]["judge"]
            - reports[name + "_native"]["overall"]["judge"]
        )
    rag = reports["rag_hybrid"]
    oracle = reports["oracle_upper"]
    ex = reports["citemem_norl"]
    gaps = []
    gains = []
    for arm in ("agemem_norl_deref", "agemem_rl100_deref", "citemem_norl"):
        rep = reports[arm]
        for k in ("multi-session", "temporal-reasoning"):
            ref = oracle["by_type"][k]["deref_recall4k"]
            cur = rep["by_type"][k]["deref_recall4k"]
            if ref is not None and cur is not None:
                gaps.append(ref - cur)
        coverage = rep["overall"]["searchable_index_cov20"]
        upper = oracle["overall"]["all_gold_in_4k"]
        if coverage is not None and upper is not None:
            gaps.append(upper - coverage)
        for k in rag["by_type"]:
            cur = rep["by_type"][k]["deref_recall4k"]
            ref = rag["by_type"][k]["deref_recall4k"]
            if cur is not None and ref is not None:
                gains.append(cur - ref)
        gains.append(
            rag["cost"]["amortized_tokens_per_question"]
            - rep["cost"]["amortized_tokens_per_question"]
        )
    benefit = max(diffs + [ex["overall"]["judge"] - rag["overall"]["judge"]])
    return dict(
        unlock_training=bool(
            max(gaps, default=0) >= 5 and benefit > 0 and max(gains, default=0) > 0
        ),
        largest_gap_pp=max(gaps, default=0),
        deref_judge_benefit_pp=benefit,
        arm_advantage=any(g > 0 for g in gains),
    )


def require_training_gate(path):
    data = checked(path, "gate2")
    require_gate1(data["gate1"])
    if not data["unlock_training"]:
        raise ValueError("Gate 2 did not unlock training")
    return data


def require_confirmation(path):
    frozen = checked(path, "freeze")
    gate2 = checked(frozen["gate2"], "gate2")
    require_gate1(gate2["gate1"])
    return frozen


def compare_confirm(left, right):
    result = paired_bootstrap(left, right)
    return {**result, "success": result["delta"] >= 3.0 and result["lower"] > 0}
