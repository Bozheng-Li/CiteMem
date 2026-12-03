"""Fill contiguous sessions with distinct distractor paragraphs from a public training shard."""

import json
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from citemem.data.normalizer import _turn
from citemem.rl.training_data import validate_task
from citemem.runtime.checkpoint_io import digest, rows


def passages(path, cap=8192):
    path = Path(path)
    if "train" not in path.name.lower():
        raise ValueError("Select a public training shard for contextual distractors")
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        source = (
            r
            for batch in pq.ParquetFile(path).iter_batches(64)
            for r in batch.to_pylist()
        )
    elif path.suffix == ".jsonl":
        source = rows(path)
    else:
        source = json.loads(path.read_text())
    bank = {}
    for i, row in enumerate(source):
        if "context" in row and "supporting_facts" in row:
            ctx = row["context"]
            docs = (
                zip(ctx["title"], ctx["sentences"], strict=True)
                if isinstance(ctx, dict)
                else ctx
            )
            candidates = (title + ": " + "".join(sents) for title, sents in docs)
            owner = "hotpotqa_train_" + str(row.get("id", i))
        elif "paragraphs" in row and "question" in row:
            candidates = (
                p["title"] + ": " + p["paragraph_text"] for p in row["paragraphs"]
            )
            owner = "musique_train_" + str(row.get("id", i))
        else:
            raise ValueError("Expected original HotpotQA or MuSiQue training schema")
        for text in candidates:
            if text.strip() and text not in bank:
                bank[text] = owner
        if len(bank) >= cap:
            break
    if not bank:
        raise ValueError("The training distractor bank is empty")
    return list(bank.items())


def contextualize(task, bank, tokenizer, per_session=2048):
    if not 1 <= per_session <= 2304:
        raise ValueError("Invalid per-session curriculum target")
    base = task["blind"]
    cid = base["conversation_id"]
    source = defaultdict(list)
    for turn in base["turns"]:
        source[turn["session_index"]].append(turn)
    docs = [text for text, owner in bank if owner != cid]
    random.Random(digest([cid, per_session])).shuffle(docs)
    stream = iter(docs)
    turns = []
    for i, group in sorted(source.items()):
        turns.extend(group)
        size = sum(t["token_count"] for t in group)
        j = len(group)
        while size < per_session:
            text = next(stream, None)
            if text is None:
                raise ValueError(
                    "Insufficient distinct distractor passages for the requested length"
                )
            text = tokenizer.head(text, per_session - size)
            if not text.strip():
                continue
            new = _turn(
                cid, i, j, group[0]["session_date"], "document", text, tokenizer
            )
            turns.append(asdict(new))
            size += new.token_count
            j += 1
    return validate_task(
        {
            **task,
            "blind": {**base, "turns": turns},
            "curriculum": {
                "per_session": per_session,
                "tokens": sum(t["token_count"] for t in turns),
            },
        }
    )
