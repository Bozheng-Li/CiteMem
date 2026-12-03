"""Offline exporter. No writer or ordinary reader imports this module."""

import json
import re
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from .blind_io import anonymous_session_id, blind_turns
from .chunker import split_text
from citemem.runtime.checkpoint_io import (
    atomic_stream,
    canonical,
    digest,
    file_sha,
    read,
)
from citemem.schemas import EvalGoldRecord, NormalizedTurn


@dataclass(frozen=True)
class DatasetExportStats:
    histories: int
    questions: int
    blind_sha256: str
    gold_sha256: str


def _turn(cid, i, j, date, role, text, tok):
    if not isinstance(text, str):
        raise ValueError("Turn must be text")
    sid = anonymous_session_id(i)
    return NormalizedTurn(
        cid, sid, i, str(date), f"{sid}::t{j:04d}", role, text, tok.count(text)
    )


def _answers(val):
    if isinstance(val, list):
        return tuple(str(x) for x in val)
    return (str(val),)


def session_mapping(raw_ids):
    mapping = {}
    for i, sid in enumerate(raw_ids):
        if not isinstance(sid, str) or not sid:
            raise ValueError("Missing original session ID")
        mapping.setdefault(sid, []).append(anonymous_session_id(i))
    return mapping


def answer_sessions(raw_support, mapping, gold_turn_ids):
    """Keep distinct occurrences. Exact turn labels disambiguate repeated source IDs when available."""
    marked = {tid.split("::", 1)[0] for tid in gold_turn_ids}
    resolved = []
    for raw in dict.fromkeys(raw_support):
        occurrences = mapping.get(raw, ())
        resolved.extend([sid for sid in occurrences if sid in marked] or occurrences)
    return tuple(resolved)


def _lme(source, selected, tok):
    if "oracle" in source.stem.lower():
        raise ValueError("Oracle input forbidden")
    for r in read(source):
        q = r["question_id"]
        if selected is not None and q not in selected:
            continue
        cid = "h" + digest(["longmemeval_s", q])[:20]
        turns, evidence = [], []
        mapping = session_mapping(r["haystack_session_ids"])
        for i, (_, date, session) in enumerate(
            zip(
                r["haystack_session_ids"],
                r["haystack_dates"],
                r["haystack_sessions"],
                strict=True,
            )
        ):
            for j, t in enumerate(session):
                turn = _turn(cid, i, j, date, t["role"], t["content"], tok)
                turns.append(turn)
                if t.get("has_answer") is True:
                    evidence.append(turn.turn_id)
        if set(r["answer_session_ids"]) - mapping.keys():
            raise ValueError("Gold pointer references an unknown original session")
        g = EvalGoldRecord(
            q,
            cid,
            "longmemeval_s",
            r["question_type"],
            q.endswith("_abs"),
            r["question"],
            r["question_date"],
            _answers(r["answer"]),
            answer_sessions(r["answer_session_ids"], mapping, evidence),
            tuple(evidence),
        )
        yield cid, turns, [g], mapping


def _mab(source, selected, tok):
    import pyarrow.parquet as pq

    paths = sorted(source.glob("*.parquet")) if source.is_dir() else [source]
    for p in paths:
        kind = p.name.split("-")[0]
        for i, batch in enumerate(pq.ParquetFile(p).iter_batches(batch_size=1)):
            r = batch.to_pylist()[0]
            cid = f"{kind}_{i:03d}"
            ids = [f"{cid}::q{j:04d}" for j in range(len(r["questions"]))]
            if (
                selected is not None
                and cid not in selected
                and not selected.intersection(ids)
            ):
                continue
            turns = [
                _turn(cid, j // 6, j % 6, f"Chunk_{j // 6:04d}", "document", piece, tok)
                for j, (_, _, piece) in enumerate(split_text(r["context"], tok, 512))
            ]
            dates = (r.get("metadata") or {}).get("question_dates") or [""] * len(ids)
            gold = [
                EvalGoldRecord(
                    q,
                    cid,
                    "memoryagentbench",
                    kind,
                    False,
                    text,
                    str(dates[j] or ""),
                    _answers(ans),
                    (),
                    (),
                )
                for j, (q, text, ans) in enumerate(
                    zip(ids, r["questions"], r["answers"], strict=True)
                )
                if selected is None or cid in selected or q in selected
            ]
            yield cid, turns, gold, {}


def _locomo(source, selected, tok):
    if source.is_dir():
        source = source / "locomo10.json"
    for r in read(source):
        cid = r["sample_id"]
        conv = r["conversation"]
        turns, links, gold = [], {}, []
        for i in sorted(
            int(k[8:]) for k in conv if k.startswith("session_") and k[8:].isdigit()
        ):
            for j, t in enumerate(conv[f"session_{i}"]):
                who = t["speaker"]
                role = {conv["speaker_a"]: "user", conv["speaker_b"]: "assistant"}[who]
                body = t["text"]
                if who and not body.startswith(f"{who}:"):
                    body = f"{who}: {body}"
                turn = _turn(
                    cid, i - 1, j, conv[f"session_{i}_date_time"], role, body, tok
                )
                turns.append(turn)
                links[t["dia_id"]] = turn
        for j, qa in enumerate(r["qa"]):
            q = f"{cid}::q{j:04d}"
            if qa["category"] not in (1, 2, 3, 4) or (
                selected is not None and cid not in selected and q not in selected
            ):
                continue
            evidence_ids = []
            for raw_ev in qa.get("evidence", []):
                if raw_ev in links:
                    evidence_ids.append(raw_ev)
                else:
                    evidence_ids.extend(
                        k for k in re.findall(r"D\d+:\d+", str(raw_ev)) if k in links
                    )
            matched = [links[k] for k in dict.fromkeys(evidence_ids)]
            gold.append(
                EvalGoldRecord(
                    q,
                    cid,
                    "locomo",
                    str(qa["category"]),
                    False,
                    qa["question"],
                    "",
                    _answers(qa["answer"]),
                    tuple(dict.fromkeys(t.session_id for t in matched)),
                    tuple(t.turn_id for t in matched),
                )
            )
        if gold:
            yield cid, turns, gold, {}


PUBLIC_FIELDS = ("conversation_id", "question_id", "question", "question_date")


@contextmanager
def isolated_outputs(blind, gold, public):
    """Check the actual JSONL bytes before any of the three temporary files is published."""
    seen, all_ids = set(), set()
    with ExitStack() as stack:
        b, g, u = [stack.enter_context(atomic_stream(p)) for p in (blind, gold, public)]

        def write(cid, turns, records, mapping, *, all_raw_ids=None):
            if cid in seen:
                raise ValueError("Duplicate history")
            ids = mapping if all_raw_ids is None else all_raw_ids
            seen.add(cid)
            all_ids.update(canonical(sid)[1:-1] for sid in ids)
            b.write(canonical(dict(conversation_id=cid, turns=turns)) + "\n")
            for record in records:
                sealed = asdict(record)
                if mapping:
                    sealed["raw_to_anonymous_session_ids"] = mapping
                g.write(canonical(sealed) + "\n")
                u.write(
                    canonical({k: getattr(record, k) for k in PUBLIC_FIELDS}) + "\n"
                )

        yield write
        # Match exact IDs across histories; first characters cheaply rule out most text.
        by_prefix = {}
        for sid in sorted(all_ids):
            by_prefix.setdefault(sid[:4], []).append(re.escape(sid[4:]))
        alternatives = [
            re.escape(prefix) + "(?:" + "|".join(tails) + ")"
            for prefix, tails in by_prefix.items()
        ]
        raw_pattern = re.compile("|".join(alternatives)) if alternatives else None
        for stream in (b, u):
            stream.flush()
            stream.seek(0)
            for line in stream:
                row = json.loads(line)
                if stream is b:
                    blind_turns(row)
                    if any(
                        k in line
                        for k in ("has_answer", "answer_session_ids", "ground_truth")
                    ):
                        raise ValueError("Reserved gold marker in blind stream")
                elif set(row) != set(PUBLIC_FIELDS):
                    raise ValueError("Unexpected public question fields")
                if raw_pattern and raw_pattern.search(line):
                    raise ValueError("Original session ID in model-visible stream")


def export_isolated_datasets(
    raw_source_path, dataset_name, split_ids, blind_out_path, gold_out_path, tokenizer
):
    source, blind, gold = map(Path, (raw_source_path, blind_out_path, gold_out_path))
    query = gold.with_name("questions_public.jsonl")
    if len({p.resolve() for p in (blind, gold, query, source)}) != 4:
        raise ValueError("Input and output files must be physically distinct")
    loader = {"longmemeval_s": _lme, "memoryagentbench": _mab, "locomo": _locomo}[
        dataset_name
    ]
    seen, found = set(), set()
    selected = None if split_ids is None else set(split_ids)
    with isolated_outputs(blind, gold, query) as write:
        for cid, turns, records, mapping in loader(source, selected, tokenizer):
            write(cid, turns, records, mapping)
            seen.add(cid)
            for record in records:
                if record.question_id in found:
                    raise ValueError("Duplicate question")
                found.add(record.question_id)
        if selected and selected - seen - found:
            raise ValueError(f"{len(selected - seen - found)} requested IDs absent")
    return DatasetExportStats(len(seen), len(found), file_sha(blind), file_sha(gold))
