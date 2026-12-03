from collections import OrderedDict
from citemem.schemas import EvidenceBundle, ToolError


def empty_bundle(question_id=""):
    return EvidenceBundle(question_id, (), 0, (), (), ())


def render_bundle(bundle):
    return "\n\n".join(s.rendered_text for s in bundle.spans)


class EvidencePacker:
    def pack_to_budget(
        self,
        requested_targets,
        store,
        tokenizer,
        existing_bundle=None,
        total_budget_tokens=4096,
        neighbor_radius=1,
        neighbor_soft_cap=256,
    ):
        if not 0 <= total_budget_tokens <= 4096:
            raise ValueError("Invalid evidence budget")
        base = existing_bundle or empty_bundle()
        if base.total_tokens > total_budget_tokens:
            raise ValueError("Existing bundle exceeds new budget")
        spans = OrderedDict((s.session_id, s) for s in base.spans)
        candidates = []
        for target in requested_targets:
            for k in target.turn_ids:
                turn = store.archive.turns.get(k)
                if not turn:
                    raise ToolError("INVALID_TURN_POINTER", k)
                candidates.append((turn.session_id, k, target.lineage_note))
        seen = set(spans)
        first, extra = [], []
        for item in candidates:
            (extra if item[0] in seen else first).append(item)
            seen.add(item[0])
        changed = {}
        for sid, k, note in first + extra:
            prev = spans.get(sid)
            if prev and k in prev.center_turn_ids:
                continue
            centers = (*(prev.center_turn_ids if prev else ()), k)
            notes = "\n".join(
                dict.fromkeys(
                    x for x in ((prev.lineage_note if prev else ""), note) if x
                )
            )
            span = store.archive.fetch_session_window(
                centers, neighbor_radius, neighbor_soft_cap, lineage_note=notes
            )
            proposed = spans.copy()
            proposed[sid] = span
            ordered = sorted(proposed.values(), key=lambda x: x.session_index)
            if (
                tokenizer.count("\n\n".join(x.rendered_text for x in ordered))
                <= total_budget_tokens
            ):
                spans = proposed
                changed[sid] = span
        values = tuple(sorted(spans.values(), key=lambda x: x.session_index))
        total = tokenizer.count("\n\n".join(s.rendered_text for s in values))
        if total > total_budget_tokens:
            raise AssertionError("Evidence budget exceeded")
        return EvidenceBundle(
            base.question_id,
            values,
            total,
            tuple(s.session_id for s in values),
            tuple(k for s in values for k in s.center_turn_ids),
            tuple(k for s in values for k in s.included_turn_ids),
        ), list(changed.values())
