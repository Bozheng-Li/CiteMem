"""Rebuild preregistered, nested short controls from the sealed selection and verify source text hashes."""

import hashlib
from pathlib import Path
from .normalizer import (
    _turn,
    _answers,
    answer_sessions,
    isolated_outputs,
    session_mapping,
)
from ..schemas import EvalGoldRecord
from ..runtime.checkpoint_io import (
    file_sha,
    read,
    rows,
    digest,
    dump,
)


def selected_occurrences(row, ordered_ids, frozen_text):
    """Resolve the ordered manifest against the exact frozen bytes, including duplicate source IDs."""
    pos = kept = 0
    for sid, day, session in zip(
        row["haystack_session_ids"],
        row["haystack_dates"],
        row["haystack_sessions"],
        strict=True,
    ):
        if kept == len(ordered_ids) or sid != ordered_ids[kept]:
            continue
        block = f"[session={sid} date={day}]\n" + "\n".join(
            f"{t['role']}: {t['content']}" for t in session
        )
        if kept:
            block = "\n" + block
        end = pos + len(block)
        if not frozen_text.startswith(block, pos):
            continue
        if kept + 1 < len(ordered_ids) and not frozen_text.startswith(
            f"\n[session={ordered_ids[kept + 1]} date=", end
        ):
            continue
        if kept + 1 == len(ordered_ids) and end != len(frozen_text):
            continue
        yield day, session
        pos = end
        kept += 1
    if kept != len(ordered_ids) or pos != len(frozen_text):
        raise ValueError("Selected sessions differ from the frozen history")


def export_variants(source, manifest_dir, output, condition, tokenizer):
    if condition not in {"16K", "32K", "64K"}:
        raise ValueError("Unknown frozen length")
    d = Path(manifest_dir)
    m = read(d / "SAMPLE_MANIFEST.json")
    labels = d / "eval_only/diagnostic_labels.jsonl"
    histories = d / "shared/histories.jsonl"
    for p, k in (
        (source, "source_sha256"),
        (labels, "evaluation_labels_sha256"),
        (histories, "histories_sha256"),
    ):
        if file_sha(p) != m[k]:
            raise ValueError("Paired control fingerprint mismatch")
    selected = {
        r["original_question_id"]: r
        for r in rows(labels)
        if r.get("condition") == condition
    }
    if len(selected) != 90:
        raise ValueError("Expected 90 answerable length controls")
    frozen = {
        r["group_id"]: (r["source_text_sha256"], r["history_text"])
        for r in rows(histories)
        if m["input_length_condition_by_group"][r["group_id"]] == "length_" + condition
    }
    out = Path(output)
    found = set()
    with isolated_outputs(
        out / "blind/inputs_blind.jsonl",
        out / "sealed/gold_sealed.jsonl",
        out / "public/questions_public.jsonl",
    ) as write:
        for row in read(source):
            qid = row["question_id"]
            if qid not in selected:
                continue
            item = selected[qid]
            cid = "h" + digest([condition, qid])[:20]
            ids = item["included_session_ids"]
            mapping = session_mapping(ids)
            expected_sha, text = frozen[item["group_id"]]
            if hashlib.sha256(text.encode()).hexdigest() != expected_sha:
                raise ValueError("Frozen history text fingerprint mismatch")
            turns, pointers = [], []
            for i, (day, session) in enumerate(selected_occurrences(row, ids, text)):
                for j, t in enumerate(session):
                    turn = _turn(cid, i, j, day, t["role"], t["content"], tokenizer)
                    turns.append(turn)
                    if t.get("has_answer") is True:
                        pointers.append(turn.turn_id)
            gold = EvalGoldRecord(
                qid,
                cid,
                "longmemeval_s",
                row["question_type"],
                False,
                row["question"],
                row["question_date"],
                _answers(row["answer"]),
                answer_sessions(row["answer_session_ids"], mapping, pointers),
                tuple(pointers),
            )
            write(cid, turns, [gold], mapping, all_raw_ids=row["haystack_session_ids"])
            found.add(qid)
        if found != selected.keys():
            raise ValueError("Missing variant")
    dump(
        out / "export.json",
        dict(
            length_condition=condition,
            histories=len(found),
            source_manifest=file_sha(d / "SAMPLE_MANIFEST.json"),
            blind_sha256=file_sha(out / "blind/inputs_blind.jsonl"),
            public_sha256=file_sha(out / "public/questions_public.jsonl"),
            gold_sha256=file_sha(out / "sealed/gold_sealed.jsonl"),
        ),
    )
