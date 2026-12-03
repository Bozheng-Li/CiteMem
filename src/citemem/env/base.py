import ast
from functools import lru_cache

from citemem.runtime.provenance import PROJECT
from citemem.runtime.tool_parser import parse_agent_step
from citemem.runtime.checkpoint_io import canonical
from citemem.schemas import EnvStepResult, ToolError, ToolStepTrace


@lru_cache(maxsize=2)
def upstream(filename):
    # Load the exact prompt/schema constants without importing the distributed training stack.
    source = (
        PROJECT / "Code/trinity/common/workflows/memory_context" / filename
    ).read_text(encoding="utf8")
    names = {"TOOL_CALL_SYS_PROMPT", "SUMMARY_CONTEXT_SYS_PROMPT", "TOOL_SCHEMA"}
    return {
        target.id: ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name) and target.id in names
    }


def system_prompt(tools, instructions, *, single_turn_clean=False):
    base = upstream("workflow_prompt.py")["TOOL_CALL_SYS_PROMPT"].format(
        tools=canonical(tools)
    )
    if single_turn_clean:
        # Remove the upstream example that concatenates <tool_call> and <answer> in one message
        # and references legacy AgeMem tool names; CiteMem supplies clean multi-turn demos instead.
        import re as _re

        base = _re.sub(
            r"   - Example:\n     <tool_call>.*?</tool_call>\n",
            "",
            base,
            flags=_re.S,
        )
        base = _re.sub(
            r"\n## Example\n.*?(?=\n## Guidelines)",
            "",
            base,
            flags=_re.S,
        )
        base = base.replace(
            "`<think>` → `<tool_call>` → `<think>` → `<tool_call>` … → `<think>` → `<answer>`",
            "one `<think>` + `<tool_call>` per assistant turn, stopping right after `</tool_call>`",
        )
        base = base.replace(
            "- The final solution must be wrapped in <answer> tags.",
            "- Output EITHER one <tool_call>[...]</tool_call> block OR one <answer>...</answer> block per turn, never both and never multiple <tool_call> blocks.",
        )
        base = base.replace(
            "- Manage memory actively: retrieve, add, update, summarize, filter, or delete as needed.\n",
            "",
        )
        base = base.replace(
            "- Use <answer> only once when the final solution is ready.",
            "- Put all tool calls for a turn inside ONE <tool_call>[...]</tool_call> JSON array, then stop immediately after </tool_call>.",
        )
    return base + "\n" + instructions


def params(name, description, **fields):
    props = {}
    required = []
    for key, typ in fields.items():
        optional = key.endswith("_opt")
        key = key.removesuffix("_opt")
        if not optional:
            required.append(key)
        props[key] = (
            {"type": "array", "items": {"type": "string"}}
            if typ == "strings"
            else {"type": ["string", "null"]}
            if typ == "date"
            else {"type": typ}
        )
    return dict(
        name=name,
        description=description,
        parameters=dict(
            type="object",
            properties=props,
            required=required,
            additionalProperties=False,
        ),
    )


def validate(schema, args):
    spec = schema["parameters"]
    props = spec["properties"]
    if set(args) - props.keys() or set(spec.get("required", ())) - args.keys():
        raise ToolError("INVALID_ARGUMENTS", "missing or unexpected field")
    for k, v in args.items():
        typ = props[k]["type"]
        if isinstance(typ, list) and v is None:
            continue
        typ = "string" if isinstance(typ, list) else typ
        types = {
            "string": str,
            "integer": int,
            "boolean": bool,
            "array": list,
            "object": dict,
            "dict": dict,
        }
        if type(v) is not types[typ] or (
            typ == "array" and not all(isinstance(x, str) for x in v)
        ):
            raise ToolError("INVALID_ARGUMENTS", k)


class Environment:
    def start(self, phase, episode, tools, system, user, limit, *, demo=()):
        self.phase, self.episode, self.limit = phase, episode, limit
        self.tools = {t["name"]: t for t in tools}
        self.initial = [
            {"role": "system", "content": system},
            *demo,
            {"role": "user", "content": user},
        ]
        self.messages = self.initial.copy()
        self.done = False
        self.number = 0
        self.prediction = None
        return self.messages

    def finish(self):
        self.done = True

    def evolve(self, raw, observation):
        self.messages = self.messages + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": observation},
        ]
        try:
            self.gateway.tokenizer.assert_prompt_fits(self.messages)
        except ToolError:
            # Discard stale dialogue, keeping the original task and the newest observation intact.
            self.messages = self.initial + [
                {"role": "user", "content": "Earlier actions folded. " + observation}
            ]
            self.gateway.tokenizer.assert_prompt_fits(self.messages)

    def step(self, raw_model_output):
        if self.done:
            raise ToolError("EPISODE_CLOSED")
        parsed = parse_agent_step(raw_model_output)
        outcomes = []
        self.number += 1

        def outcome(value=None, err=None):
            return dict(
                valid=err is None,
                error_code=err.code if err else None,
                output=str(err) if err else value,
            )

        if not parsed.is_well_formed:
            outcomes.append(
                outcome(err=ToolError(parsed.error_code, parsed.error_detail))
            )
        elif parsed.mode == "answer":
            try:
                self.accept_answer(parsed.answer_text)
                self.finish()
            except ToolError as err:
                outcomes.append(outcome(err=err))
        else:
            for call in parsed.tool_calls:
                try:
                    if self.done:
                        raise ToolError("EPISODE_CLOSED")
                    name = call["name"]
                    if name not in self.tools:
                        raise ToolError("UNKNOWN_TOOL", name)
                    validate(self.tools[name], call["arguments"])
                    value = self.dispatch(name, call["arguments"])
                    outcomes.append(outcome(value))
                except ToolError as err:
                    outcomes.append(outcome(err=err))
        if self.number >= self.limit and not self.done:
            outcomes.append(outcome(err=ToolError("STEP_LIMIT")))
            self.finish()
        obs = canonical(outcomes)
        if not self.done:
            self.evolve(raw_model_output, obs)
        trace = ToolStepTrace(
            self.phase,
            self.episode,
            self.number,
            0,
            0,
            raw_model_output,
            parsed.think,
            {
                "answer": "final_answer",
                "tool_call": "tool_call",
                "malformed": "malformed",
            }[parsed.mode],
            tuple(parsed.tool_calls),
            tuple(outcomes),
            0.0,
        )
        return EnvStepResult(self.done, trace, obs)
