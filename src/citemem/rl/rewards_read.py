from citemem.evaluation.stage_diagnostics import item_f1, tokens
from .rewards_write import clip, invalid_penalty


def compute_read_reward(
    is_abstention,
    prediction,
    reference_answers,
    gold_turn_ids,
    bundle_turn_ids,
    n_search,
    bad_calls,
):
    if n_search < 0:
        raise ValueError("Invalid search count")
    invalid = invalid_penalty(bad_calls)
    valid = prediction is not None and not prediction.error
    if is_abstention:
        return clip((1.0 if valid and prediction.abstain else -0.5) - invalid)
    gold = set(gold_turn_ids)
    recall = len(gold.intersection(bundle_turn_ids)) / max(1, len(gold))
    f1 = cite = 0.0
    if valid and not prediction.abstain:
        f1 = max(
            (item_f1(tokens(prediction.answer), tokens(a)) for a in reference_answers),
            default=0.0,
        )
        cite = item_f1(set(prediction.cited_turn_ids), gold) if gold else 0.0
    return clip(
        0.40 * recall + 0.45 * f1 + 0.15 * cite - 0.03 * max(0, n_search - 2) - invalid
    )
