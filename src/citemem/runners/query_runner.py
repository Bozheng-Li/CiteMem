"""Run a frozen store against public questions. Only the separate oracle arm accepts gold pointers."""

from dataclasses import asdict, replace
from pathlib import Path
from citemem.env.citemem_read_env import CiteMemReadEnv
from citemem.env.native_agemem_env import NativeAgeMemEnv
from citemem.retrieval.evidence_packer import (
    EvidencePacker,
    empty_bundle,
    render_bundle,
)
from citemem.retrieval.hybrid_searcher import HybridSearcher
from citemem.runtime.checkpoint_io import (
    digest,
    read,
    rows,
    atomic_stream,
    canonical,
    dump,
    lock,
    file_sha,
)
from citemem.runtime.provenance import history_dir, implementation_hash
from citemem.runtime.read_prompt import context_first
from citemem.runtime.tool_parser import strict_json
from citemem.schemas import AnswerPrediction, PackTarget, ToolError
from citemem.storage.store_bundle import StoreBundle

PUBLIC = {"conversation_id", "question_id", "question", "question_date"}
ARMS = {
    "rag_hybrid",
    "agemem_norl_native",
    "agemem_norl_deref",
    "agemem_rl100_native",
    "agemem_rl100_deref",
    "citemem_norl",
    "citemem_rl",
    "oracle_upper",
    "fullctx_inwindow",
}


class UnifiedReader:
    def __init__(self, gateway):
        self.gateway = gateway
        self.trace = []

    def answer(self, question_record, evidence_text, *, max_prompt_tokens=8192):
        q = question_record
        messages = [
            {
                "role": "system",
                "content": 'Answer the question using the supplied evidence. Return ONLY a single raw JSON object with keys answer (non-empty string), abstain (boolean), cited_turn_ids (list of strings), and cited_dates (list of strings). Do NOT wrap the JSON in markdown code fences or add any text outside the JSON object. Example: {"answer":"Noon","abstain":false,"cited_turn_ids":["S0000::t0000"],"cited_dates":["2023-05-20"]}. If evidence is insufficient, set abstain to true and explain briefly in answer.', 
            },
            {
                "role": "user",
                "content": context_first(
                    "Evidence:\n" + evidence_text, q["question"], q["question_date"]
                ),
            },
        ]
        raw, n, m, ms = self.gateway.chat_policy(
            messages, max_prompt_tokens=max_prompt_tokens
        )
        self.trace = [
            dict(
                phase="reader",
                raw_response=raw,
                prompt_tokens=n,
                completion_tokens=m,
                latency_ms=ms,
                call_outcomes=[],
            )
        ]
        try:
            d = strict_json(raw)
            if (
                not isinstance(d, dict)
                or set(d) != {"answer", "abstain", "cited_turn_ids", "cited_dates"}
                or type(d["abstain"]) is not bool
                or not isinstance(d["answer"], str)
                or not d["answer"].strip()
            ):
                raise ValueError("Unknown fields or invalid answer")
            for k in ("cited_turn_ids", "cited_dates"):
                if not isinstance(d[k], list) or not all(
                    isinstance(v, str) for v in d[k]
                ):
                    raise ValueError("Invalid citations")
            return AnswerPrediction(
                q["question_id"],
                d["answer"],
                d["abstain"],
                tuple(d["cited_turn_ids"]),
                tuple(d["cited_dates"]),
            )
        except ValueError:
            return AnswerPrediction(
                q["question_id"], "", False, error="INVALID_READER_ANSWER"
            )


def _cost(traces):
    calls = [c for t in traces for c in t.get("call_outcomes", ())]
    return dict(
        prompt_tokens=sum(t["prompt_tokens"] for t in traces),
        completion_tokens=sum(t["completion_tokens"] for t in traces),
        model_calls=len(traces),
        latency_ms=sum(t["latency_ms"] for t in traces),
        tool_calls=len(calls),
        bad_calls=sum(not c["valid"] for c in calls),
    )


def _history_cost(directory):
    from collections import Counter

    result = Counter()
    for p in sorted((directory / "chunks").glob("*.json")):
        block = read(p)["block"]
        result.update({**_cost(block["trace"]), **block.get("usage", {})})
    return {"write_" + key: val for key, val in result.items()}


def _run_agent(env, q, store, gateway, native):
    if native:
        env.reset_read(q["question"], q["question_date"], store)
    else:
        env.reset(q["question"], q["question_date"], store)
    trace = []
    while not env.done:
        raw, n, m, ms = gateway.chat_policy(
            env.messages, stop=("</tool_call>", "</answer>")
        )
        result = env.step(raw)
        trace.append(
            asdict(
                replace(
                    result.trace, prompt_tokens=n, completion_tokens=m, latency_ms=ms
                )
            )
        )
    pred = env.prediction or AnswerPrediction(
        q["question_id"], "", False, error="NO_FINAL_ANSWER"
    )
    return pred, env.bundle, trace


def _fulltext(store):
    lines = []
    for sid, order in store.archive.sessions.items():
        first = store.archive.turns[order[0]]
        lines.append(f"[Session {first.session_id} | {first.session_date}]")
        lines.extend(
            f"[{k} | {store.archive.turns[k].speaker}] {store.archive.turns[k].text}"
            for k in order
        )
    return "\n".join(lines)


def query_one(
    q,
    store,
    gateway,
    arm,
    *,
    gold_turn_ids=None,
    searcher=None,
    packer=None,
    length_condition=None,
):
    if set(q) != PUBLIC or arm not in ARMS:
        raise ValueError("Invalid public query schema or arm")
    if (gold_turn_ids is not None) != (arm == "oracle_upper"):
        raise ValueError("Only oracle accepts gold pointers")
    searcher = searcher or HybridSearcher()
    packer = packer or EvidencePacker()
    bundle = empty_bundle(q["question_id"])
    trace = []
    applicable = True
    usage_start = getattr(gateway, "usage", {}).copy()
    if arm.startswith(("agemem_", "citemem_")):
        native = arm.startswith("agemem_")
        env = (
            NativeAgeMemEnv(
                gateway,
                view="native_summary_view"
                if arm.endswith("_native")
                else "deref_archive_view",
                question_id=q["question_id"],
            )
            if native
            else CiteMemReadEnv(
                gateway, question_id=q["question_id"], searcher=searcher, packer=packer
            )
        )
        pred, bundle, trace = _run_agent(env, q, store, gateway, native)
    else:
        reader = UnifiedReader(gateway)
        if arm == "fullctx_inwindow":
            if length_condition not in {"16K", "32K"}:
                raise ValueError(
                    "Full-context control requires a frozen 16K/32K variant"
                )
            try:
                pred = reader.answer(
                    q,
                    _fulltext(store),
                    max_prompt_tokens=gateway.tokenizer.context_limit - 2048,
                )
            except ToolError as err:
                if err.code != "PROMPT_OVERFLOW":
                    raise
                pred = AnswerPrediction(
                    q["question_id"], "", False, error="INAPPLICABLE_CONTEXT_LIMIT"
                )
                applicable = False
        else:
            targets = (
                [PackTarget(tuple(gold_turn_ids))]
                if arm == "oracle_upper"
                else [
                    c.target()
                    for c in searcher.search_candidates(
                        q["question"], store, gateway, scope="l0_only", top_k=15
                    )
                ]
            )
            bundle, _ = packer.pack_to_budget(targets, store, gateway.tokenizer, bundle)
            pred = reader.answer(q, render_bundle(bundle))
            if set(pred.cited_turn_ids) - set(bundle.all_included_turn_ids):
                pred = replace(pred, error="UNGROUNDED_CITATION")
        trace = reader.trace
    usage = {k: v - usage_start[k] for k, v in getattr(gateway, "usage", {}).items()}
    # These diagnostics are computed AFTER answering. Their cards never reach the agent.
    l1 = arm.startswith(("agemem_", "citemem_"))
    native_summary = arm.endswith("_native")
    entries = [
        e
        for e in store.index.entries.values()
        if e.status != "archived" and (not native_summary or e.status == "active")
    ]
    cards = (
        searcher.search_candidates(
            q["question"],
            store,
            gateway,
            scope="l1_only",
            top_k=20,
            include_superseded=not native_summary,
        )
        if l1 and entries
        else []
    )
    searchable = set()
    for card in cards:
        # Top-20 dereference is uncapped here. The 4K readout is measured separately.
        for sid in {store.archive.turns[k].session_id for k in card.turn_ids}:
            center = [
                k for k in card.turn_ids if store.archive.turns[k].session_id == sid
            ]
            span = store.archive.fetch_session_window(center)
            searchable.update(
                set(span.included_turn_ids) - set(span.neighbor_clipped_turn_ids)
            )
    included = set(bundle.all_included_turn_ids) - {
        k for s in bundle.spans for k in s.neighbor_clipped_turn_ids
    }
    if applicable and arm == "fullctx_inwindow":
        included = set(store.archive.turns)
    return dict(
        **asdict(pred),
        conversation_id=q["conversation_id"],
        arm=arm,
        applicable=applicable,
        length_condition=length_condition,
        strict_turn_ids=sorted({k for e in entries for k in e.source_turn_ids})
        if l1
        else [],
        searchable_turn_ids=sorted(searchable),
        bundle_turn_ids=sorted(included),
        bundle_tokens=bundle.total_tokens,
        bundle=asdict(bundle),
        trace=trace,
        cost={**_cost(trace), **usage},
    )


def run_queries(
    public_path,
    stores_dir,
    gateway,
    arm,
    output,
    *,
    oracle_pointers=None,
    length_condition=None,
):
    if arm not in ARMS or (arm == "oracle_upper") != (oracle_pointers is not None):
        raise ValueError("Invalid arm or oracle inputs")
    output = Path(output)
    with lock(output / "query.lock"):
        return _run_queries(
            public_path,
            stores_dir,
            gateway,
            arm,
            output,
            oracle_pointers,
            length_condition,
        )


def _run_queries(
    public_path, stores_dir, gateway, arm, output, oracle_pointers, length_condition
):
    from trinity.common.model_config import ModelRoutingError

    grouped = {}
    all_ids = set()
    for q in rows(public_path):
        if set(q) != PUBLIC or q["question_id"] in all_ids:
            raise ValueError("Public stream contains extra fields or duplicate IDs")
        grouped.setdefault(q["conversation_id"], []).append(q)
        all_ids.add(q["question_id"])
    count = fail = 0
    with atomic_stream(output / "predictions.jsonl") as combined:
        for cid, questions in grouped.items():
            directory = history_dir(stores_dir, cid)
            receipt = read(directory / "complete.json")
            required_mode = (
                "native"
                if arm.startswith("agemem_")
                else "citemem"
                if arm.startswith("citemem_")
                else "archive"
            )
            if (
                receipt["mode"] != required_mode
                or receipt["conversation_id"] != cid
                or file_sha(directory / "store.json") != receipt["store_file_sha256"]
            ):
                raise ValueError("Wrong store mode, history or fingerprint")
            if required_mode != "archive" and receipt.get("embedding_space") != getattr(
                gateway, "embedding_space", gateway.config_hash
            ):
                raise ValueError(
                    "Vector space mismatch: rebuild the blind store with the selected embedding YAML"
                )
            store = StoreBundle.load(
                directory / "store.json", gateway.tokenizer, receipt["identity"]
            )
            searcher = HybridSearcher()
            cost = _history_cost(directory)
            for q in questions:
                gold = (
                    oracle_pointers[q["question_id"]]
                    if oracle_pointers is not None
                    else None
                )
                ident = digest(
                    [
                        q,
                        arm,
                        receipt["identity"],
                        gateway.config_hash,
                        implementation_hash(),
                        gold,
                        length_condition,
                    ]
                )
                path = output / "questions" / (digest(q["question_id"]) + ".json")
                if path.exists():
                    cached = read(path)
                    if (
                        cached["identity"] != ident
                        or digest(cached["row"]) != cached["sha256"]
                    ):
                        raise ValueError("Stale or corrupt query checkpoint")
                    row = cached["row"]
                else:
                    try:
                        row = query_one(
                            q,
                            store,
                            gateway,
                            arm,
                            gold_turn_ids=gold,
                            searcher=searcher,
                            length_condition=length_condition,
                        )
                    except ModelRoutingError:
                        raise
                    except ToolError as err:
                        row = dict(
                            **asdict(
                                AnswerPrediction(
                                    q["question_id"], "", False, error=err.code
                                )
                            ),
                            conversation_id=cid,
                            arm=arm,
                            applicable=True,
                            length_condition=length_condition,
                            trace=[],
                            cost=_cost([]),
                            strict_turn_ids=[],
                            searchable_turn_ids=[],
                            bundle_turn_ids=[],
                            bundle_tokens=0,
                        )
                    row.update(
                        store_sha256=receipt["store_sha256"],
                        writer_identity=receipt["identity"],
                        model_sha256=gateway.config_hash,
                    )
                    row["cost"].update(cost)
                    dump(path, dict(identity=ident, row=row, sha256=digest(row)))
                combined.write(canonical(row) + "\n")
                count += 1
                fail += bool(row.get("error"))
    dump(
        output / "query.json",
        dict(
            arm=arm,
            rows=count,
            errors=fail,
            questions_sha256=file_sha(public_path),
            predictions_sha256=file_sha(output / "predictions.jsonl"),
            code_sha256=implementation_hash(),
        ),
    )
