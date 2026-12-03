"""Execute and audit the frozen smoke sample in physically separate processes."""

import argparse
from collections import Counter
import subprocess
import sys
from pathlib import Path
from _bootstrap import ROOT
from citemem.runtime.model_routes import model_yaml
from citemem.data.blind_io import blind_turns
from citemem.runtime.cli_common import registry
from citemem.runtime.read_prompt import context_first
from citemem.runtime.checkpoint_io import read, rows, file_sha, digest
from citemem.runtime.provenance import (
    safe_output,
    history_dir,
    tree_hash,
    implementation_hash,
)
from citemem.evaluation.gates import seal


def verify_anchored_query_order(pred, qs, request_rows):
    """Verify every query chat request matches its exact question & step in execution order."""
    q_by_id = {q["question_id"]: q for q in qs}
    all_anchors = {
        q["question_id"]: digest(context_first("", q["question"], q["question_date"]))
        for q in qs
    }
    known_anchor_set = set(all_anchors.values())
    chat_reqs = [req for req in request_rows if req.get("role") == "chat"]
    expected_total = sum(len(r["trace"]) for r in pred)
    if len(chat_reqs) != expected_total:
        raise ValueError(
            f"Number of anchored query requests ({len(chat_reqs)}) differs from traces ({expected_total})"
        )
    cursor = 0
    for r in pred:
        qid = r["question_id"]
        if qid not in q_by_id:
            raise ValueError(f"Unknown question_id in predictions: {qid}")
        want_anchor = all_anchors[qid]
        for step_trace in r["trace"]:
            req = chat_reqs[cursor]
            cursor += 1
            seen = known_anchor_set & set(req.get("question_anchor_sha256") or ())
            if seen != {want_anchor} or not req.get("messages_sha256"):
                raise ValueError(
                    f"Out-of-order or mismatched wire question anchor at request {cursor - 1} for {qid}"
                )
            if (
                req.get("prompt_tokens") != step_trace["prompt_tokens"]
                or req.get("completion_tokens") != step_trace["completion_tokens"]
            ):
                raise ValueError(
                    f"Wire request token accounting disagrees with trace at request {cursor - 1} for {qid}"
                )
    return cursor


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data", type=Path, default=ROOT / "runs/data_v21/longmemeval_s/smoke_5"
    )
    p.add_argument("--model-yaml", type=Path, default=model_yaml())
    for name in ("tests-receipt", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    out = safe_output(a.output)
    data = a.data
    off = a.tests_receipt
    fp = read(off.parent / "fingerprint.json")
    if (
        read(off)["exit_code"]
        or fp["source"] != implementation_hash()
        or fp["tests"] != tree_hash(ROOT / "tests")
        or "pytest" not in " ".join(fp["argv"])
        or "CiteMem/tests" not in fp["argv"]
    ):
        raise ValueError("Current complete offline pytest receipt required")
    public = data / "public/questions_public.jsonl"
    blind = data / "blind/inputs_blind.jsonl"
    frozen = registry()["smoke_5"]
    export = read(data / "export.json")
    qs = list(rows(public))
    histories = {b["conversation_id"]: b for b in rows(blind)}
    if (
        export["split"] != "smoke_5"
        or export["blind_sha256"] != file_sha(blind)
        or export["public_sha256"] != file_sha(public)
        or set(frozen) != {q["question_id"] for q in qs}
        or len(qs) != len(histories)
        or len(qs) != 5
    ):
        raise ValueError("Smoke inputs differ from frozen export")
    for row in histories.values():
        blind_turns(row)
    stores = out / "stores"
    preds = out / "citemem_norl"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/02_run_ingest.py"),
            "--blind",
            str(blind),
            "--output",
            str(stores),
            "--mode",
            "citemem",
            "--model-yaml",
            str(a.model_yaml),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/03_run_query_eval.py"),
            "--public",
            str(public),
            "--stores",
            str(stores),
            "--arm",
            "citemem_norl",
            "--output",
            str(preds),
            "--model-yaml",
            str(a.model_yaml),
        ],
        check=True,
    )
    pred = list(rows(preds / "predictions.jsonl"))
    artifacts = [
        off,
        off.parent / "fingerprint.json",
        public,
        blind,
        preds / "predictions.jsonl",
        data / "export.json",
        ROOT / "configs/splits/longmemeval_splits_v2.json",
    ]
    chunks = steps = max_prompt = max_body = max_evidence = 0
    tool_errors = Counter()
    answer_errors = {}
    read_terminal_states = Counter()
    for r in pred:
        h = histories[r["conversation_id"]]
        directory = history_dir(stores, r["conversation_id"])
        done = read(directory / "complete.json")
        chain = done["identity"]
        blocks = sorted((directory / "chunks").glob("*.json"))
        traces = list(r["trace"])
        # Preserve separate evidence for the operational and answer-format checks.
        if not traces or any(t.get("phase") != "query" for t in traces):
            raise ValueError("Missing query trajectory")
        read_terminal_states[traces[-1]["action_type"]] += 1
        if (
            len(blocks) != done["chunks"]
            or read(directory / "store.json")["state"]["turns"] != h["turns"]
            or r["bundle_tokens"] > 4096
        ):
            raise ValueError("Lossy history, missing block or over-budget evidence")
        max_evidence = max(max_evidence, r["bundle_tokens"])
        for f in blocks:
            entry = read(f)
            b = entry["block"]
            if (
                entry["sha256"] != digest(b)
                or b["previous"] != chain
                or b["body_tokens"] > 3072
                or not b["trace"]
            ):
                raise ValueError("Corrupt chunk trace or oversized blind chunk")
            max_body = max(max_body, b["body_tokens"])
            chain = entry["sha256"]
            traces += b["trace"]
        if chain != done["last_block_sha256"] or any(
            t["prompt_tokens"] > 8192 or t["prompt_tokens"] < 1 for t in traces
        ):
            raise ValueError("Prompt accounting failed")
        max_prompt = max(max_prompt, *(t["prompt_tokens"] for t in traces))
        tool_errors.update(
            c["error_code"]
            for t in traces
            for c in t.get("call_outcomes", [])
            if not c["valid"]
        )
        if r["error"]:
            answer_errors[r["question_id"]] = r["error"]
        if r["error"] and not (
            r["error"] == "NO_FINAL_ANSWER"
            and len(r["trace"]) == 4
            and any(
                c.get("error_code") == "STEP_LIMIT"
                for c in r["trace"][-1]["call_outcomes"]
            )
        ):
            raise ValueError("A query ended without an auditable terminal state")
        chunks += len(blocks)
        steps += len(traces)
        artifacts.extend(
            [directory / "complete.json", directory / "store.json", *blocks]
        )
    anchored_count = verify_anchored_query_order(
        pred, qs, list(rows(preds / "requests.jsonl"))
    )
    audited_population = sorted(x["question_id"] for x in pred) == sorted(frozen)
    # Handbook §9.2 evaluates operational integrity here. Model failures stay in the accuracy denominator.
    passed = audited_population
    seal(
        out / "gate1.json",
        "gate1",
        dict(
            passed=passed,
            operational_audit_passed=audited_population,
            audited_population=audited_population,
            anchored_query_requests=anchored_count,
            valid_answers=len(pred) - len(answer_errors),
            terminal_states=dict(read_terminal_states),
            question_ids=frozen,
            histories=5,
            chunks=chunks,
            model_steps=steps,
            max_prompt_tokens=max_prompt,
            max_chunk_tokens=max_body,
            max_evidence_tokens=max_evidence,
            tool_errors=dict(tool_errors),
            answer_errors=answer_errors,
        ),
        artifacts + [stores / "requests.jsonl", preds / "requests.jsonl", a.model_yaml],
    )
    print(dict(passed=passed, chunks=chunks, steps=steps))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
