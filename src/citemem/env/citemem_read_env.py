from dataclasses import asdict
from citemem.schemas import AnswerPrediction, PackTarget, ToolError
from citemem.retrieval.hybrid_searcher import HybridSearcher, chain_hint
from citemem.retrieval.evidence_packer import (
    EvidencePacker,
    empty_bundle,
    render_bundle,
)
from citemem.runtime.read_prompt import context_first
from citemem.runtime.tool_parser import strict_json
from .base import Environment, params, system_prompt

READ = [
    params(
        "Search_index",
        "Find compact routing cards ranked by BM25 + dense relevance. Never returns full evidence. Returns ranked cards plus ready-to-pass top_turn_ids and top_memory_ids. IMPORTANT: Omit date_start and date_end on your first search to cover the full history; only filter by date on a follow-up search if an explicit calendar range is required. Default top_k=12 (max 15).",
        query="string",
        date_start_opt="date",
        date_end_opt="date",
        exclude_session_ids_opt="strings",
        top_k_opt="integer",
    ),
    params(
        "Read_verbatim",
        "Read full original turns within the remaining 4096-token verbatim budget (extra targets are safely trimmed in priority order). Pass the full top_turn_ids list (and any top_memory_ids) from Search_index together in a single call rather than cherry-picking only 1-3 IDs. Put Sxxxx::txxxx pointers in turn_ids; put ONLY m_xxxx_v1 pointers in memory_ids (never pass Sxxxx::txxxx in memory_ids).",
        turn_ids_opt="strings",
        memory_ids_opt="strings",
    ),
]


# A fixed domain-agnostic toy history teaches multi-card dereference and grounded single-line JSON syntax.
READ_DEMO = (
    {
        "role": "user",
        "content": "Format example. Find the current time of the fictional appointment.",
    },
    {
        "role": "assistant",
        "content": '<think>Search the full history without date filters first.</think>\n<tool_call>\n[{"name":"Search_index","arguments":{"query":"appointment time"}}]\n</tool_call>',
    },
    {
        "role": "user",
        "content": 'Example search result: top_turn_ids=["S0000::t0000","S0002::t0003","S0004::t0001","S0001::t0002"], top_memory_ids=[]',
    },
    {
        "role": "assistant",
        "content": '<think>Read all top-ranked candidate turns together in one call so no relevant or updated session is missed.</think>\n<tool_call>\n[{"name":"Read_verbatim","arguments":{"turn_ids":["S0000::t0000","S0002::t0003","S0004::t0001","S0001::t0002"]}}]\n</tool_call>',
    },
    {
        "role": "user",
        "content": "Example evidence:\n[S0000::t0000 | user] The appointment starts at noon.\n[S0002::t0003 | user] Actually we moved the appointment to 2 PM.",
    },
    {
        "role": "assistant",
        "content": '<think>The later session moved the appointment to 2 PM.</think>\n<answer>{"answer":"2 PM","abstain":false,"cited_turn_ids":["S0002::t0003"],"cited_dates":[]}</answer>',
    },
)


class CiteMemReadEnv(Environment):
    def __init__(self, gateway, question_id="", searcher=None, packer=None):
        self.gateway, self.question_id = gateway, question_id
        self.searcher = searcher or HybridSearcher()
        self.packer = packer or EvidencePacker()

    def reset(self, question, question_date, store, include_l2_catalog=True):
        self.store = store
        self.bundle = empty_bundle(self.question_id)
        self.navigation = []
        self.question, self.question_date = question, question_date
        timeline = store.catalog.render_for_query() if include_l2_catalog else ""
        self.read_context = f"Timeline:\n{timeline}\nVerbatim token budget: 4096"
        return self.start(
            "query",
            self.question_id,
            READ,
            system_prompt(
                READ,
                'STRICT SINGLE-TURN FORMAT: output ONLY ONE <think>...</think> block followed by EITHER one <tool_call>[...]</tool_call> block OR one <answer>{...}</answer> block, then STOP IMMEDIATELY. NEVER emit a second <think> or <answer> after </tool_call>. Always call Search_index first WITHOUT date_start or date_end so you search the full conversation history. Then call Read_verbatim passing ALL returned top_turn_ids (and any top_memory_ids) together in one call to utilize the 4096-token verbatim budget. Never answer from memory alone without reading verbatim evidence. Final <answer> must be a single-line raw JSON object (no markdown fences, no literal line breaks inside string values) with exact keys answer (concise string), abstain (boolean), cited_turn_ids (array of read turn IDs), and cited_dates (array of strings). Answer ONLY from facts explicitly stated in the verbatim evidence; if the evidence does not contain the answer, do NOT guess—set abstain to true and explain briefly that the conversations do not contain that information. You have four responses total, including the final answer.',
                single_turn_clean=True,
            ),
            context_first(self.read_context, question, question_date),
            4,
            demo=READ_DEMO,
        )

    def accept_answer(self, text):
        try:
            d = strict_json(text)
            if (
                not isinstance(d, dict)
                or set(d) != {"answer", "abstain", "cited_turn_ids", "cited_dates"}
                or type(d["abstain"]) is not bool
                or not isinstance(d["answer"], str)
                or not d["answer"].strip()
            ):
                raise ValueError()
            if not all(
                isinstance(d[k], list) and all(isinstance(v, str) for v in d[k])
                for k in ("cited_turn_ids", "cited_dates")
            ):
                raise ValueError()
        except ValueError:
            raise ToolError(
                "INVALID_ANSWER_JSON",
                'answer must be a valid single-line raw JSON object (escape newlines as \\n; no literal line breaks inside strings) with exact keys {"answer": str, "abstain": bool, "cited_turn_ids": list[str], "cited_dates": list[str]}',
            ) from None
        if not d["abstain"] and not self.bundle.spans:
            raise ToolError(
                "EVIDENCE_NOT_READ",
                "You have not read any verbatim evidence yet. Call Search_index and Read_verbatim first before giving a non-abstention answer.",
            )
        ungrounded = sorted(
            set(d["cited_turn_ids"]) - set(self.bundle.all_included_turn_ids)
        )
        if ungrounded:
            raise ToolError(
                "UNGROUNDED_CITATION",
                f"cited_turn_ids {ungrounded} were not read via Read_verbatim",
            )
        if any(not item.strip() for item in d["cited_dates"]):
            raise ToolError(
                "INVALID_CITED_DATE", "cited_dates entries must be non-empty strings"
            )
        self.prediction = AnswerPrediction(
            self.question_id,
            d["answer"],
            d["abstain"],
            tuple(d["cited_turn_ids"]),
            tuple(d["cited_dates"]),
        )

    def dispatch(self, name, a):
        if name == "Search_index":
            top_k = a.get("top_k", 12)
            if not 1 <= top_k <= 15:
                raise ToolError("TOP_K_OUT_OF_RANGE")
            cards = self.searcher.search_candidates(
                a["query"],
                self.store,
                self.gateway,
                date_start=a.get("date_start"),
                date_end=a.get("date_end"),
                exclude_session_ids=set(a.get("exclude_session_ids", [])),
                top_k=top_k,
            )
            top_turn_ids = []
            top_memory_ids = []
            seen_t, seen_m = set(), set()
            for c in cards:
                if c.memory_id and c.memory_id not in seen_m:
                    seen_m.add(c.memory_id)
                    top_memory_ids.append(c.memory_id)
                for tid in c.turn_ids:
                    if tid not in seen_t:
                        seen_t.add(tid)
                        top_turn_ids.append(tid)
            payload = dict(
                cards=[{"rank": i, **asdict(c)} for i, c in enumerate(cards, 1)],
                top_turn_ids=top_turn_ids,
                top_memory_ids=top_memory_ids,
                remaining_verbatim_tokens=4096 - self.bundle.total_tokens,
            )
            if (a.get("date_start") or a.get("date_end")) and len(cards) < top_k:
                payload["filter_warning"] = (
                    f"Date filter returned only {len(cards)} cards; retry Search_index WITHOUT date_start and date_end to search the full history."
                )
            return payload
        targets = [PackTarget((k,)) for k in a.get("turn_ids", ())]
        for k in a.get("memory_ids", ()):
            if k not in self.store.index.entries:
                if "::t" in k or k in self.store.archive.turns:
                    raise ToolError(
                        "MISSING_TARGET_ID",
                        f"{k} is a turn_id, not a memory_id; pass it in turn_ids and omit it from memory_ids",
                    )
                raise ToolError(
                    "MISSING_TARGET_ID",
                    f"{k} not found in L1 memory index; use turn_ids for Sxxxx::txxxx pointers",
                )
            e = self.store.index.entries[k]
            targets.append(PackTarget(e.source_turn_ids, k, chain_hint(self.store, e)))
        if not targets:
            raise ToolError("INVALID_TURN_POINTER")
        updated, _ = self.packer.pack_to_budget(
            targets, self.store, self.gateway.tokenizer, self.bundle
        )
        self.bundle = updated
        partial = any(
            k not in updated.all_center_turn_ids for t in targets for k in t.turn_ids
        )
        return dict(
            included_turn_ids=updated.all_included_turn_ids,
            remaining_verbatim_tokens=4096 - updated.total_tokens,
            status="BUDGET_PARTIAL_OR_FULL"
            if partial or updated.total_tokens == 4096
            else "OK",
        )

    def evolve(self, raw, observation):
        # Use genuine multi-turn assistant/user chat roles while keeping one deduplicated verbatim evidence section
        # and one terminal Question_Date/Question anchor at the very end.
        self.navigation.append((raw, observation))
        history = self.navigation.copy()
        rendered_evidence = (
            render_bundle(self.bundle)
            if self.bundle.spans
            else "(none read yet; call Read_verbatim with top_turn_ids before answering)"
        )
        rem = self.limit - self.number
        if rem == 1:
            step_hint = 'Responses left including final answer: 1 (FINAL RESPONSE). Output <think>...</think><answer>{...}</answer> now as a single-line raw JSON object (no literal line breaks inside strings). Answer ONLY using facts explicitly stated in the verbatim evidence below; if the evidence does not state the answer, do NOT guess—set abstain to true and state briefly that the provided conversations do not contain that information. Do NOT call any more tools.'
        else:
            step_hint = f"Responses left including final answer: {rem}. If you have not yet read the top_turn_ids/top_memory_ids from Search_index, call Read_verbatim with ALL of them together in one call now. If the verbatim evidence below already gives a grounded answer (or confirms the information is missing), output <think>...</think><answer>{{...}}</answer>; otherwise call Search_index without date filters (or with exclude_session_ids) to explore further."
        while True:
            msgs = list(self.initial[:-1])
            if history:
                msgs.append({"role": "user", "content": self.read_context})
                for prev_raw, prev_obs in history[:-1]:
                    msgs.append({"role": "assistant", "content": prev_raw})
                    msgs.append({"role": "user", "content": "Tool result: " + prev_obs})
                last_raw, last_obs = history[-1]
                msgs.append({"role": "assistant", "content": last_raw})
                final_context = (
                    "Tool result: "
                    + last_obs
                    + f"\n{step_hint}\nAvailable verbatim evidence:\n"
                    + rendered_evidence
                )
            else:
                final_context = (
                    self.read_context
                    + "\nTool result: "
                    + self.gateway.tokenizer.head(observation, 700)
                    + f"\n{step_hint}\nAvailable verbatim evidence:\n"
                    + rendered_evidence
                )
            msgs.append(
                {
                    "role": "user",
                    "content": context_first(
                        final_context, self.question, self.question_date
                    ),
                }
            )
            self.messages = msgs
            try:
                self.gateway.tokenizer.assert_prompt_fits(self.messages)
                return
            except ToolError:
                if not history:
                    raise
                history.pop(0)
