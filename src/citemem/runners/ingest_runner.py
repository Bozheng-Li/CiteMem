"""Stage I accepts only a blind history and a model gateway. Each chunk is a transaction."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, replace
from pathlib import Path
from citemem.data.blind_io import blind_turns
from citemem.data.chunker import chunk_conversation_sessions
from citemem.env.citemem_write_env import CiteMemWriteEnv
from citemem.env.native_agemem_env import NativeAgeMemEnv
from citemem.retrieval.hybrid_searcher import HybridSearcher
from citemem.runtime.checkpoint_io import digest, dump, lock, read, rows, file_sha
from citemem.runtime.provenance import history_dir, implementation_hash
from citemem.storage.store_bundle import StoreBundle


def _hints(chunk, store, searcher, gateway):
    if not store.index.entries:
        return []
    text = "\n".join(t.text for t in chunk.turns)
    if not text.strip():
        return []
    cards = searcher.search_candidates(
        gateway.tokenizer.head(text, 2048),
        store,
        gateway,
        scope="l1_only",
        top_k=5,
        include_superseded=False,
    )
    return [store.index.entries[c.memory_id] for c in cards]


def _execute(chunk, store, gateway, mode, searcher):
    if mode == "archive":
        return []
    hints = _hints(chunk, store, searcher, gateway)
    if mode == "native":
        env = NativeAgeMemEnv(gateway)
        env.reset_write(chunk, store, hints)
    else:
        env = CiteMemWriteEnv(gateway)
        env.reset(chunk, store, hints)
    trace = []
    while not env.done:
        raw, n, m, ms = gateway.chat_policy(
            env.messages, stop=("</tool_call>", "</answer>")
        )
        step = env.step(raw)
        trace.append(
            asdict(
                replace(step.trace, prompt_tokens=n, completion_tokens=m, latency_ms=ms)
            )
        )
    return trace


def run_history(row, gateway, output_dir, mode="citemem", max_body_tokens=3072):
    if mode not in {"native", "citemem", "archive"}:
        raise ValueError(f"Unknown writer mode {mode}")
    turns = blind_turns(row)
    cid = row["conversation_id"]
    directory = history_dir(output_dir, cid)
    identity = digest(
        dict(
            source=digest(row),
            code=implementation_hash(),
            model=gateway.config_hash,
            mode=mode,
            chunk_tokens=max_body_tokens,
        )
    )
    chunks = chunk_conversation_sessions(turns, gateway.tokenizer, max_body_tokens)
    with lock(directory / "write.lock"):
        final = directory / "store.json"
        if final.exists() and (directory / "complete.json").exists():
            receipt = read(directory / "complete.json")
            if receipt["identity"] != identity or receipt[
                "store_file_sha256"
            ] != file_sha(final):
                raise ValueError("Incompatible completed store")
            return StoreBundle.load(final, gateway.tokenizer, identity)
        key = directory / "identity.json"
        if key.exists() and read(key) != identity:
            raise ValueError("Checkpoint inputs, model, or code changed")
        dump(key, identity)
        store = StoreBundle(gateway.tokenizer)
        searcher = HybridSearcher()
        steps = 0
        chain = identity
        for i, chunk in enumerate(chunks):
            store.archive.append_chunk(chunk)
            journal = directory / "chunks" / f"{i:06d}.json"
            if journal.exists():
                record = read(journal)
                saved = record["block"]
                if (
                    record["sha256"] != digest(saved)
                    or saved["previous"] != chain
                    or saved["chunk_id"] != chunk.chunk_id
                ):
                    raise ValueError("Corrupt or out-of-sequence chunk journal")
                store.restore_entries(saved["entries"])
                store.restore_catalog(saved["catalog"])
                store.index.reasons.update(saved["reasons"])
                store.native_metadata.update(saved["metadata"])
            else:
                before = store.index.entries.copy()
                before_catalog = {x.session_id: x for x in store.catalog.lines}
                previous_meta = store.native_metadata.copy()
                usage = getattr(gateway, "usage", {}).copy()
                trace = _execute(chunk, store, gateway, mode, searcher)
                cost = {
                    k: v - usage[k] for k, v in getattr(gateway, "usage", {}).items()
                }
                saved = dict(
                    usage=cost,
                    previous=chain,
                    chunk_id=chunk.chunk_id,
                    body_tokens=chunk.body_tokens,
                    entries=[
                        v
                        for k, v in store.index.entries.items()
                        if before.get(k) is not v
                    ],
                    catalog=[
                        x
                        for x in store.catalog.lines
                        if before_catalog.get(x.session_id) != x
                    ],
                    reasons=dict(store.index.reasons),
                    metadata={
                        k: v
                        for k, v in store.native_metadata.items()
                        if previous_meta.get(k) != v
                    },
                    trace=trace,
                )
                record = dict(block=saved, sha256=digest(saved))
                dump(journal, record)
            steps += len(saved["trace"])
            chain = record["sha256"]
        if list(store.archive.turns.values()) != turns:
            raise ValueError("Verbatim reconstruction differs from blind source")
        sha = store.save(final, identity)
        dump(
            directory / "complete.json",
            dict(
                identity=identity,
                code_sha256=implementation_hash(),
                model_sha256=gateway.config_hash,
                embedding_space=getattr(
                    gateway, "embedding_space", gateway.config_hash
                ),
                mode=mode,
                conversation_id=cid,
                source_sha256=digest(row),
                store_sha256=sha,
                store_file_sha256=file_sha(final),
                chunks=len(chunks),
                turns=len(turns),
                tool_steps=steps,
                last_block_sha256=chain,
            ),
        )
        return store


def run_ingest(blind_path, output_dir, gateway_factory, mode="citemem", workers=1):
    if not 1 <= workers <= 32:
        raise ValueError("workers must be in [1,32]")

    def one(row):
        run_history(row, gateway_factory(), output_dir, mode)
        return row["conversation_id"]

    seen = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        for row in rows(blind_path):
            cid = row["conversation_id"]
            if cid in seen:
                raise ValueError("Duplicate blind history")
            seen.add(cid)
            pending.add(pool.submit(one, row))
            if len(pending) >= workers:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for job in finished:
                    job.result()
        for job in pending:
            job.result()
    dump(
        Path(output_dir) / "ingest.json",
        dict(
            histories=len(seen),
            blind_sha256=file_sha(blind_path),
            mode=mode,
            code_sha256=implementation_hash(),
        ),
    )
