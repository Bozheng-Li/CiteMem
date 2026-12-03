from citemem.env.base import Environment, upstream, system_prompt
from citemem.env.citemem_read_env import CiteMemReadEnv
from citemem.retrieval.evidence_packer import empty_bundle
from citemem.runtime.checkpoint_io import canonical
from citemem.runtime.read_prompt import context_first
from citemem.schemas import ToolError, AnswerPrediction


class NativeAgeMemEnv(CiteMemReadEnv):
    """Version-preserving backend; the native front end sees only current slot aliases."""

    def __init__(self, gateway, view="native_summary_view", question_id=""):
        super().__init__(gateway, question_id)
        if view not in {"native_summary_view", "deref_archive_view"}:
            raise ValueError("Unknown native view")
        self.view = view

    def _reset(self, phase, episode, user, limit):
        self.bundle = empty_bundle(self.question_id)
        self.navigation = []
        self.summary_tokens = 0
        tools = upstream("utils.py")["TOOL_SCHEMA"]
        instruction = (
            "Store useful information for future queries. Finish this block with DONE."
            if phase == "ingest"
            else "Use existing memory to answer. This is a frozen read-only snapshot."
        )
        return self.start(
            phase, episode, tools, system_prompt(tools, instruction), user, limit
        )

    def reset_write(self, chunk, store, pre_retrieved_l1=()):
        self.chunk, self.store = chunk, store
        return self._reset(
            "ingest",
            chunk.chunk_id,
            "Current block | "
            + chunk.session_date
            + "\n"
            + "\n".join(t.speaker + ": " + t.text for t in chunk.turns),
            5,
        )

    def reset_read(self, question, question_date, store):
        self.store = store
        self.question, self.question_date = question, question_date
        self.read_context = (
            "Frozen memory snapshot. Use Retrieve_memory to inspect the evidence."
        )
        return self._reset(
            "query",
            self.question_id,
            context_first(self.read_context, question, question_date),
            4,
        )

    def accept_answer(self, text):
        if self.phase == "query":
            if not text.strip():
                raise ToolError("EMPTY_ANSWER")
            refusal = any(
                s in text.casefold()
                for s in (
                    "i don't know",
                    "not enough information",
                    "insufficient information",
                    "cannot determine",
                    "not mentioned",
                )
            )
            self.prediction = AnswerPrediction(self.question_id, text, refusal)

    def evolve(self, raw, observation):
        if self.phase != "query":
            return Environment.evolve(self, raw, observation)
        if self.view == "deref_archive_view":
            return super().evolve(raw, observation)
        # Keep native Summary_context/Clear_context semantics and one live question at the end.
        self.messages = self._context_only(self.messages)
        observation = context_first(observation, self.question, self.question_date)
        Environment.evolve(self, raw, observation)
        self.messages = self._context_only(self.messages[:-1]) + self.messages[-1:]

    def _context_only(self, messages):
        suffix = context_first("", self.question, self.question_date)
        return [
            {**m, "content": m["content"].removesuffix(suffix)}
            if m["role"] == "user"
            else m
            for m in messages
        ]

    def _current(self, alias):
        chain = self.store.index.get_slot_chain(alias)
        current = [e for e in chain if e.status == "active"]
        if not current:
            raise ToolError("MISSING_TARGET_ID", alias)
        return current[-1]

    def dispatch(self, name, a):
        index = self.store.index
        if name in {"Add_memory", "Update_memory", "Delete_memory"}:
            if self.phase != "ingest":
                raise ToolError("READ_ONLY_SNAPSHOT")
            old = None if name == "Add_memory" else self._current(a["memory_id"])
            if name == "Delete_memory":
                if not a["confirmation"]:
                    raise ToolError("CONFIRMATION_REQUIRED")
                index.archive_existing(old.memory_id, "native delete", self.chunk)
                return "Deleted " + old.logical_slot_id
            content = a["content"]
            if not content.strip():
                raise ToolError("INVALID_CUE")
            vec = self.gateway.embed_batch([content])[0]
            ids = [t.turn_id for t in self.chunk.turns]
            entry = (
                index.add_cited(
                    content, ids, self.chunk, vec, origin_mode="agemem_native_implicit"
                )
                if old is None
                else index.link_existing(
                    old.memory_id, "supersede", content, ids, self.chunk, vec
                )
            )
            self.store.native_metadata[entry.memory_id] = {
                **(self.store.native_metadata.get(old.memory_id, {}) if old else {}),
                **a.get("metadata", {}),
                **({"memory_type": a["memory_type"]} if "memory_type" in a else {}),
            }
            return {"memory_id": entry.logical_slot_id}
        if name == "Retrieve_memory":
            k = a.get("top_k", 3)
            if not 1 <= k <= 15 or not a["query"].strip():
                raise ToolError("INVALID_SEARCH")
            include_old = self.phase == "query" and self.view == "deref_archive_view"
            vec = self.gateway.embed_batch([a["query"]])[0]
            import numpy as np

            filtered = [
                e
                for e in index.entries.values()
                if e.status != "archived"
                and (include_old or e.status == "active")
                and all(
                    self.store.native_metadata.get(e.memory_id, {}).get(key) == val
                    for key, val in a.get("metadata_filter", {}).items()
                )
            ]
            ranked = sorted(filtered, key=lambda e: -float(np.dot(vec, e.embedding)))[
                :k
            ]
            if include_old and ranked:
                return super().dispatch(
                    "Read_verbatim", {"memory_ids": [e.memory_id for e in ranked]}
                )
            items = []
            for e in ranked:
                item = {
                    "memory_id": e.logical_slot_id,
                    "content": e.cue,
                    "metadata": self.store.native_metadata.get(e.memory_id, {}),
                }
                n = self.gateway.tokenizer.count(canonical(item))
                if self.phase == "query" and self.summary_tokens + n > 4096:
                    break
                self.summary_tokens += n
                items.append(item)
            return {
                "items": items,
                "status": "BUDGET_PARTIAL_OR_FULL"
                if len(items) < len(ranked)
                else "OK",
            }
        if name == "Summary_context":
            span = a["span"]
            if span != "all" and (
                not span.isdigit() or not 1 <= int(span) <= len(self.messages)
            ):
                raise ToolError("INVALID_CONTEXT_SPAN")
            chosen = self.messages[1:] if span == "all" else self.messages[-int(span) :]
            template = upstream("workflow_prompt.py")["SUMMARY_CONTEXT_SYS_PROMPT"]
            if self.phase == "query":
                chosen = self._context_only(chosen)
            prompt = template.format(conversation_text=canonical(chosen))
            if self.phase == "query":
                prompt = context_first(prompt, self.question, self.question_date)
            summary, *_ = self.gateway.chat_policy(
                [{"role": "user", "content": prompt}],
                max_tokens=512,
            )
            self.messages = [self.messages[0], {"role": "user", "content": summary}]
            return summary
        if name == "Clear_context":
            key = a["criteria"].casefold().strip()
            if not key:
                raise ToolError("INVALID_ARGUMENTS")
            self.messages = self.messages[:2] + [
                m
                for m in self.messages[2:]
                if key != "all" and key not in m["content"].casefold()
            ]
            return "Context cleared"
        raise ToolError("UNKNOWN_TOOL", name)


NativeCompatAdapter = NativeAgeMemEnv
