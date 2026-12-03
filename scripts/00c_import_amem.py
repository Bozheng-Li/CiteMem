"""Convert a frozen A-MEM dump to authenticated CiteMem pointers without interpreting summaries."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import _bootstrap  # noqa: F401
from citemem.data.blind_io import blind_turns
from citemem.runners.plugin_deref_runner import amem_key_fingerprint
from citemem.runtime.checkpoint_io import (
    atomic_stream,
    canonical,
    digest,
    dump,
    file_sha,
    rows,
)
from citemem.runtime.provenance import safe_output


def group_identity(group):
    m = re.fullmatch(r"longmemeval:([^@]+)(?:@L(16K|32K|64K))?", group)
    if not m:
        raise ValueError("Unrecognized historical group ID")
    qid, condition = m.groups()
    return "h" + digest([condition or "longmemeval_s", qid])[:20]


def source_spans(row, raw):
    # Consume the complete source in order. Matching by speaker text alone conflates repeated turns.
    result = []
    original_ids = []
    pos = 0
    session = None
    for turn in blind_turns(row):
        if pos:
            if raw[pos : pos + 1] != "\n":
                raise ValueError("Different source separator")
            pos += 1
        if turn.session_id != session:
            marker = re.compile(
                r"\[session=([^\s\]]+) date=" + re.escape(turn.session_date) + r"\]\n"
            ).match(raw, pos)
            if not marker:
                raise ValueError(
                    "Source date or session order differs from the blind export"
                )
            original_ids.append(marker[1])
            pos = marker.end()
            session = turn.session_id
        line = turn.speaker + ": " + turn.text
        if not raw.startswith(line, pos):
            raise ValueError("Historical source differs from the blind turn")
        result.append((pos, pos + len(line), turn.turn_id))
        pos += len(line)
    if pos != len(raw):
        raise ValueError("Unmapped characters in historical source")
    return result, original_ids


def _compile_raw_id_pattern(raw_ids):
    by_prefix = {}
    for sid in sorted({canonical(s)[1:-1] for s in raw_ids if isinstance(s, str) and s}):
        by_prefix.setdefault(sid[:4], []).append(re.escape(sid[4:]))
    if not by_prefix:
        return None
    alternatives = [
        re.escape(prefix) + "(?:" + "|".join(tails) + ")"
        for prefix, tails in by_prefix.items()
    ]
    return re.compile("|".join(alternatives))


def convert(memory, histories, blind, output):
    wanted = {r["conversation_id"]: r for r in rows(blind)}
    sources = {}
    all_original_ids = set()
    session_hdr = re.compile(r"(?:^|\n)\[session=([^\s\]]+) date=")
    for r in rows(histories):
        text = r["history_text"]
        all_original_ids.update(session_hdr.findall(text))
        cid = group_identity(r["group_id"])
        if cid not in wanted:
            continue
        sha = hashlib.sha256(text.encode()).hexdigest()
        if sha != r["source_text_sha256"] or cid in sources:
            raise ValueError("Duplicate or corrupt historical source")
        spans, original_ids = source_spans(wanted[cid], text)
        all_original_ids.update(original_ids)
        sources[cid] = (text, spans, original_ids, sha, digest(wanted[cid]))
    raw_id_pattern = _compile_raw_id_pattern(all_original_ids)
    seen = set()
    count = 0
    with atomic_stream(output) as stream:
        for row in rows(memory):
            cid = group_identity(row["group_id"])
            if cid not in wanted:
                continue
            if row["method"] != "amem" or cid not in sources or cid in seen:
                raise ValueError(
                    "Wrong framework, duplicate snapshot or missing aligned source"
                )
            seen.add(cid)
            raw, spans, _original_ids, sha, blind_sha = sources[cid]
            parsed_notes = [
                json.loads(encoded) if isinstance(encoded, str) else encoded
                for encoded in row["memories"]
            ]
            cursor = 0
            contiguous_spans = []
            for note in parsed_notes:
                content = note.get("content")
                if isinstance(content, str) and content and raw.startswith(content, cursor):
                    contiguous_spans.append((cursor, cursor + len(content)))
                    cursor += len(content)
                else:
                    contiguous_spans = None
                    break
            if contiguous_spans is not None and cursor != len(raw):
                contiguous_spans = None
            ids = set()
            for idx, note in enumerate(parsed_notes):
                meta = note["metadata"]
                mid = meta["id"]
                content = note["content"]
                if not isinstance(content, str) or not content or mid in ids:
                    raise ValueError("Empty or duplicate node")
                if contiguous_spans is not None:
                    start, stop = contiguous_spans[idx]
                else:
                    start = raw.find(content)
                    if start < 0 or raw.find(content, start + 1) >= 0:
                        raise ValueError(
                            "Node content does not have a unique exact source span"
                        )
                    stop = start + len(content)
                turns = [tid for a, b, tid in spans if a < stop and b > start]
                keys = meta["keywords"]
                keys = json.loads(keys) if isinstance(keys, str) else keys
                context = meta["context"]
                if (
                    not turns
                    or not isinstance(keys, list)
                    or not all(isinstance(k, str) for k in keys)
                    or not isinstance(context, str)
                    or not (" ".join(keys) + context).strip()
                ):
                    raise ValueError("Missing pointer or keyword/context retrieval key")
                visible = canonical([mid, keys, context])
                if raw_id_pattern and raw_id_pattern.search(visible):
                    raise ValueError(
                        "Original session ID in historical A-MEM retrieval fields"
                    )
                node = dict(
                    method="amem",
                    memory_id=mid,
                    conversation_id=cid,
                    turn_ids=turns,
                    blind_sha256=blind_sha,
                    keywords=keys,
                    context=context,
                    source_text_sha256=sha,
                    source_span=[start, stop],
                )
                node["audited_key_sha256"] = amem_key_fingerprint(node)
                stream.write(canonical(node) + "\n")
                ids.add(mid)
                count += 1
            if len(ids) != row["memory_count"]:
                raise ValueError("Snapshot length changed")
        if seen != wanted.keys():
            raise ValueError("Incomplete snapshot population for this blind export")
    return dict(
        histories=len(seen),
        nodes=count,
        inputs={str(p): file_sha(p) for p in (memory, histories, blind)},
        output_sha256=file_sha(output),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("memory", "histories", "blind", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    out = safe_output(a.output)
    result = convert(a.memory, a.histories, a.blind, out / "nodes.jsonl")
    dump(out / "mapping.json", result)
    print(json.dumps(result))
