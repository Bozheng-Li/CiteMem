import re
from pathlib import Path
import numpy as np
from trinity.common.model_config import ModelRoutingError
from citemem.runtime.provenance import ROOT
from citemem.runtime.checkpoint_io import digest, file_sha, dump, read

PROMPT = ROOT / "configs/judge_prompt.txt"


def paired_bootstrap(left, right, repeats=5000, seed=20261130):
    if set(left) != set(right) or not left:
        raise ValueError("Paired bootstrap needs a nonempty identical population")
    delta = np.array([left[k] - right[k] for k in sorted(left)]) * 100
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite scores")
    rng = np.random.default_rng(seed)
    means = np.concatenate(
        [
            delta[
                rng.integers(len(delta), size=(min(100, repeats - i), len(delta)))
            ].mean(axis=1)
            for i in range(0, repeats, 100)
        ]
    )
    return dict(
        delta=float(delta.mean()),
        lower=float(np.quantile(means, 0.025)),
        upper=float(np.quantile(means, 0.975)),
        pairs=len(delta),
        samples=repeats,
        seed=seed,
    )


def judge_one(gateway, question, refs, answer, out):
    template = PROMPT.read_text(encoding="utf8").rstrip("\n")
    values = {
        "QUESTION": question,
        "GROUND_TRUTH": " / ".join(refs),
        "AGENT_ANSWER": answer,
    }
    prompt = re.sub(
        r"\[(QUESTION|GROUND_TRUTH|AGENT_ANSWER)\]", lambda m: values[m[1]], template
    )
    judge_extra_body = {"thinking": {"type": "disabled"}}
    key = digest([file_sha(PROMPT), gateway.config_hash, prompt, judge_extra_body])
    path = Path(out) / "anonymous" / (key + ".json")
    if path.exists():
        return read(path)
    attempts = []
    score = None
    for _ in range(2):
        try:
            raw, *_ = gateway.chat_policy(
                [{"role": "user", "content": prompt}],
                max_tokens=128,
                temperature=0.0,
                seed=42,
                extra_body=judge_extra_body,
            )
            attempts.append(raw)
            if not re.fullmatch(r"(?:0(?:\.\d+)?|1(?:\.0+)?|\.\d+)", raw.strip()):
                continue
            score = float(raw.strip())
            break
        except ModelRoutingError:
            raise
        except (TimeoutError, ConnectionError) as exc:
            attempts.append(type(exc).__name__)
        except Exception as exc:
            from openai import APIError

            if not isinstance(exc, APIError):
                raise
            attempts.append(type(exc).__name__)
    result = dict(
        score=score if score is not None else 0.0,
        judge_error=score is None,
        attempts=attempts,
        id=key,
    )
    dump(path, result)
    return result


def score_population(gold, pred, gateway, out, arm):
    extra = set(pred) - set(gold)
    if extra:
        raise ValueError("Predictions outside the preregistered population")
    result = []
    for q, g in gold.items():
        r = pred.get(
            q,
            dict(
                question_id=q,
                conversation_id=g["conversation_id"],
                arm=arm,
                error="MISSING_PREDICTION",
                answer="",
                abstain=False,
                strict_turn_ids=[],
                searchable_turn_ids=[],
                bundle_turn_ids=[],
                cost={},
            ),
        )
        if r["arm"] != arm or r["conversation_id"] != g["conversation_id"]:
            raise ValueError("Arm or conversation mismatch")
        judged = (
            dict(score=0.0, judge_error=False)
            if r["error"] or not r.get("applicable", True) or not r["answer"].strip()
            else judge_one(
                gateway, g["question"], g["reference_answers"], r["answer"], out
            )
        )
        # The original-to-anonymous ID map is sealed even in exported score tables.
        metrics_gold = {
            k: v for k, v in g.items() if k != "raw_to_anonymous_session_ids"
        }
        result.append({**metrics_gold, **r, **judged})
    return result
