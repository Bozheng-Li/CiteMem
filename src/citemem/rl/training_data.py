"""Only public training sources or locally generated template histories enter the trainer."""

from dataclasses import asdict
from datetime import date, timedelta
import json
import random
from pathlib import Path
from citemem.data.normalizer import _turn
from citemem.runtime.checkpoint_io import digest, rows

SOURCES = {"hotpotqa_train", "musique_train", "synthetic_templates"}


def validate_task(task):
    if task.get("source") not in SOURCES or task.get("split") != "train":
        raise ValueError("Training source/split is not allowed")
    turns = task["blind"]["turns"]
    ids = {t["turn_id"] for t in turns}
    sessions = {t["session_index"] for t in turns}
    if (
        len(ids) != len(turns)
        or not 8 <= len(sessions) <= 32
        or sessions != set(range(len(sessions)))
    ):
        raise ValueError("Training window must contain 8–32 contiguous sessions")
    if sum(t["token_count"] for t in turns) > 80000:
        raise ValueError("Training length outside frozen curriculum")
    if not set(task["gold_turn_ids"]) <= ids or bool(task["gold_turn_ids"]) == bool(
        task["is_abstention"]
    ):
        raise ValueError("Invalid gold pointers in training episode")
    return task


def synthetic_task(seed, n, tok):
    rng = random.Random(seed)
    cid = "template_" + digest([seed, n])[:12]
    old, new = rng.sample(
        ["Lisbon", "Oslo", "Perth", "Lima", "Kyoto", "Cairo", "Tallinn", "Bristol"], 2
    )
    first, last = sorted(rng.sample(range(n), 2))
    start = date(2024, 1, 1) + timedelta(days=seed % 300)
    acc = bool(seed % 2)
    absent = seed % 10 == 0
    seen = []
    turns = []
    times = []
    for i in range(n):
        day = start + timedelta(days=i)
        previous = day - timedelta(days=1)
        filler = [
            "I cooked lentil soup.",
            "The repair shop fixed my clock.",
            "I watered the plants.",
            "I borrowed a library book.",
        ]
        text = rng.choice(filler)
        if i in (first, last):
            city = old if i == first else new
            text = (
                ("Yesterday I visited " if acc else "Yesterday I moved to ")
                + city
                + "."
            )
        t = _turn(cid, i, 0, str(day), "user", text, tok)
        turns.append(asdict(t))
        if i in (first, last):
            seen.append(t.turn_id)
            times.append(dict(turn_id=t.turn_id, date=str(previous)))
    q = (
        "What is my flight number?"
        if absent
        else "Which two cities did I visit?"
        if acc
        else "Where do I live now?"
    )
    return validate_task(
        dict(
            source="synthetic_templates",
            split="train",
            blind={"conversation_id": cid, "turns": turns},
            question=q,
            question_date=str(start + timedelta(days=n)),
            reference_answers=[
                "Insufficient information"
                if absent
                else old + " and " + new
                if acc
                else new
            ],
            gold_turn_ids=[] if absent else seen,
            is_abstention=absent,
            links=[
                dict(
                    old=seen[0], new=seen[1], mode="accumulate" if acc else "supersede"
                )
            ],
            event_times=times,
        )
    )


def public_tasks(path, source, tok, n=16):
    path = Path(path)
    if (
        source not in {"hotpotqa_train", "musique_train"}
        or "train" not in path.name.lower()
        or n not in {8, 16, 24, 32}
    ):
        raise ValueError("Expected an explicit public training shard")
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        data = (r for b in pq.ParquetFile(path).iter_batches(64) for r in b.to_pylist())
    elif path.suffix == ".jsonl":
        data = rows(path)
    else:
        data = json.loads(path.read_text())
    for idx, row in enumerate(data):
        parts = []
        if source == "hotpotqa_train":
            ctx = row["context"]
            facts = row["supporting_facts"]
            facts = (
                set(zip(facts["title"], facts["sent_id"], strict=True))
                if isinstance(facts, dict)
                else set(map(tuple, facts))
            )
            for title, ss in (
                zip(ctx["title"], ctx["sentences"], strict=True)
                if isinstance(ctx, dict)
                else ctx
            ):
                parts.append(
                    [(title + ": " + s, (title, i) in facts) for i, s in enumerate(ss)]
                )
        else:
            if not row.get("answerable", True):
                continue
            for p in row["paragraphs"]:
                parts.append(
                    [(p["title"] + ": " + p["paragraph_text"], p["is_supporting"])]
                )
        # Retain all supporting paragraphs. Drop only unlabelled distractors to fit.
        positives = [x for x in parts if any(flag for _, flag in x)]
        distract = [x for x in parts if not any(flag for _, flag in x)]
        if not 1 <= len(positives) <= 3:
            continue
        picked = positives + distract[: n - len(positives)]
        picked += [[("I recorded a routine reminder for my household.", False)]] * (
            n - len(picked)
        )
        random.Random(idx).shuffle(picked)
        cid = source + "_" + str(row.get("id", idx))
        turns = []
        gold = []
        for i, paragraph in enumerate(picked):
            for j, (text, flag) in enumerate(paragraph):
                t = _turn(cid, i, j, f"Chunk_{i:04d}", "document", text, tok)
                turns.append(asdict(t))
                if flag:
                    gold.append(t.turn_id)
        yield validate_task(
            dict(
                source=source,
                split="train",
                blind={"conversation_id": cid, "turns": turns},
                question=row["question"],
                question_date="",
                reference_answers=[row["answer"]],
                gold_turn_ids=gold,
                is_abstention=False,
                links=[],
                event_times=[],
            )
        )
