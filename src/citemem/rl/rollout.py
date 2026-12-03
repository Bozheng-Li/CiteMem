from citemem.data.blind_io import blind_turns
from citemem.data.chunker import chunk_conversation_sessions
from citemem.env.citemem_write_env import CiteMemWriteEnv
from citemem.env.citemem_read_env import CiteMemReadEnv
from citemem.retrieval.hybrid_searcher import HybridSearcher
from citemem.runners.ingest_runner import _hints
from citemem.storage.store_bundle import StoreBundle
from .rewards_write import score_store
from .rewards_read import compute_read_reward
from .training_data import validate_task


async def episode(env, sample):
    steps = []
    while not env.done:
        env.gateway.tokenizer.assert_prompt_fits(env.messages)
        messages = list(env.messages)
        raw = await sample(messages)
        result = env.step(raw)
        steps.append((messages, raw, result.trace))
    return steps


async def write_rollout(task, gateway, sample):
    validate_task(task)
    store = StoreBundle(gateway.tokenizer)
    search = HybridSearcher()
    steps = []
    for chunk in chunk_conversation_sessions(
        blind_turns(task["blind"]), gateway.tokenizer
    ):
        store.archive.append_chunk(chunk)
        env = CiteMemWriteEnv(gateway)
        env.reset(chunk, store, _hints(chunk, store, search, gateway))
        steps += await episode(env, sample)
    bad = sum(not c["valid"] for _, _, t in steps for c in t.call_outcomes)
    return store, steps, score_store(store, task, gateway, bad)


async def read_rollout(task, store, gateway, sample):
    validate_task(task)
    env = CiteMemReadEnv(gateway, question_id=task["blind"]["conversation_id"])
    env.reset(task["question"], task["question_date"], store)
    steps = await episode(env, sample)
    bad = sum(not c["valid"] for _, _, t in steps for c in t.call_outcomes)
    searches = sum(
        c["name"] == "Search_index" for _, _, t in steps for c in t.parsed_calls
    )
    included = set(env.bundle.all_included_turn_ids) - {
        k for s in env.bundle.spans for k in s.neighbor_clipped_turn_ids
    }
    score = compute_read_reward(
        task["is_abstention"],
        env.prediction,
        task["reference_answers"],
        task["gold_turn_ids"],
        included,
        searches,
        bad,
    )
    return env, steps, score
