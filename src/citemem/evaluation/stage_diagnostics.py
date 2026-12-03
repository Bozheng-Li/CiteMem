from collections import Counter
import re
import string
from statistics import mean


def tokens(text):
    return re.sub(
        r"\b(a|an|the)\b",
        " ",
        text.casefold().translate(str.maketrans("", "", string.punctuation)),
    ).split()


def item_f1(a, b):
    a, b = Counter(a), Counter(b)
    count = sum((a & b).values())
    total = sum(a.values()) + sum(b.values())
    return 2 * count / total if total else 1.0


def summarize(scored):
    def group(data):
        answerable = [r for r in data if not r["is_abstention"]]
        abs_rows = [r for r in data if r["is_abstention"]]
        supported = [r for r in answerable if r["gold_turn_ids"]]

        def pct(v):
            return 100 * mean(v) if v else None

        def recall(r, field):
            gold = set(r["gold_turn_ids"])
            return len(gold.intersection(r[field])) / len(gold)

        full = [r for r in supported if recall(r, "bundle_turn_ids") == 1]
        success = [r for r in data if not r["error"] and not r.get("judge_error")]
        return dict(
            n=len(data),
            answerable=len(answerable),
            abstentions=len(abs_rows),
            pointer_denominator=len(supported),
            missing_gold_pointers=len(answerable) - len(supported),
            all_gold_count=len(full),
            failures=len(data) - len(success),
            judge=pct([r["score"] for r in data]),
            judge_success_only=pct([r["score"] for r in success]),
            strict_pointer_cov=pct(
                [recall(r, "strict_turn_ids") == 1 for r in supported]
            ),
            searchable_index_cov20=pct(
                [recall(r, "searchable_turn_ids") == 1 for r in supported]
            ),
            deref_recall4k=pct([recall(r, "bundle_turn_ids") for r in supported]),
            all_gold_in_4k=pct([recall(r, "bundle_turn_ids") == 1 for r in supported]),
            conditional_judge=pct([r["score"] for r in full]),
            abstention_accuracy=pct(
                [r["abstain"] and not r["error"] for r in abs_rows]
            ),
            false_refusal=pct([r["abstain"] for r in answerable]),
            em=pct(
                [
                    not r["error"]
                    and any(
                        tokens(r["answer"]) == tokens(a) for a in r["reference_answers"]
                    )
                    for r in data
                ]
            ),
            f1=pct(
                [
                    0
                    if r["error"]
                    else max(
                        (
                            item_f1(tokens(r["answer"]), tokens(a))
                            for a in r["reference_answers"]
                        ),
                        default=0,
                    )
                    for r in data
                ]
            ),
        )

    rows = [r for r in scored if r.get("applicable", True)]
    return dict(
        overall=group(rows),
        by_type={
            k: group([r for r in rows if r["question_type"] == k])
            for k in sorted({r["question_type"] for r in rows})
        },
        inapplicable=len(scored) - len(rows),
    )
