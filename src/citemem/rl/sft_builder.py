"""Filter complete public-data tool trajectories and train only their assistant tokens."""

from pathlib import Path
from citemem.evaluation.stage_diagnostics import tokens, item_f1
from citemem.runtime.checkpoint_io import atomic_stream, canonical, rows, digest
from citemem.runtime.tool_parser import parse_agent_step
from .rollout import write_rollout, read_rollout
from citemem.runtime.model_routes import is_loopback


def accepts(task, store, env, wsteps, rsteps, max_entries_per_session=4.0):
    if not rsteps or len(rsteps) > 3 or not env.prediction or env.prediction.error:
        return False
    all_steps = wsteps + rsteps
    gold = set(task["gold_turn_ids"])
    for _, raw, t in all_steps:
        if not parse_agent_step(raw).is_well_formed or any(
            not c["valid"] for c in t.call_outcomes
        ):
            return False
        if t.parsed_calls and not raw.split("<tool_call>", 1)[-1].lstrip().startswith(
            "["
        ):
            return False
        for call in t.parsed_calls:
            a = call["arguments"]
            if call["name"] in {"Add_cited_memory", "Link_memory"}:
                ids = set(a["source_turn_ids"])
                if not ids or not ids <= store.archive.turns.keys():
                    return False
    entries = list(store.index.entries.values())
    live_entries = [e for e in entries if e.status != "archived"]
    indexed = {tid for e in live_entries for tid in e.source_turn_ids}
    if len(live_entries) / max(1, len(store.archive.sessions)) > max_entries_per_session:
        return False
    for label in task.get("links", []):
        if not any(
            e.relation_mode == label["mode"]
            and e.parent_memory_id
            and store.index.entries[e.parent_memory_id].status != "archived"
            and label["new"] in e.source_turn_ids
            and label["old"] in store.index.entries[e.parent_memory_id].source_turn_ids
            for e in live_entries
        ):
            return False
    for rule in task.get("event_times", []):
        if gold and not any(
            rule["turn_id"] in e.source_turn_ids
            and e.event_time_resolved == rule["date"]
            for e in live_entries
        ):
            return False
    pred = env.prediction
    if task["is_abstention"]:
        return pred.abstain
    names = [c["name"] for _, _, t in rsteps for c in t.parsed_calls]
    cited = set(pred.cited_turn_ids)
    return (
        "Search_index" in names
        and "Read_verbatim" in names
        and names.index("Search_index") < names.index("Read_verbatim")
        and gold <= indexed
        and gold <= set(env.bundle.all_included_turn_ids)
        and gold <= cited <= set(env.bundle.all_included_turn_ids)
        and not pred.abstain
        and any(
            item_f1(tokens(pred.answer), tokens(s)) >= 0.8
            for s in task["reference_answers"]
        )
    )


async def build(tasks, gateway, output, max_attempts=4):
    if not is_loopback(gateway.models.auxiliary.base_url):
        raise ValueError("SFT rejection sampling requires a local policy YAML")
    accepted = total = 0
    with atomic_stream(output) as f:
        for task in tasks:
            total += 1
            for attempt in range(max_attempts):

                async def sample(messages):
                    return gateway.chat_policy(
                        messages, temperature=0.6, seed=42 + attempt
                    )[0]

                store, w, _ = await write_rollout(task, gateway, sample)
                env, r, _ = await read_rollout(task, store, gateway, sample)
                if accepts(task, store, env, w, r):
                    f.write(
                        canonical(
                            dict(
                                source=task["source"],
                                split="train",
                                history=digest(task["blind"]),
                                examples=[
                                    dict(messages=m, completion=raw)
                                    for m, raw, _ in w + r
                                ],
                            )
                        )
                        + "\n"
                    )
                    accepted += 1
                    break
    return dict(total=total, accepted=accepted)


def train_sft(model_config, data_path, output_dir, settings):
    import torch
    from datasets import Dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        Trainer,
        TrainingArguments,
    )
    from peft import get_peft_model, LoraConfig
    from trinity.common.model_config import load_model_config

    cfg = load_model_config(model_config)
    tok = AutoTokenizer.from_pretrained(cfg.main_model_path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dataset = []
    for row in rows(data_path):
        from .training_data import SOURCES

        if row["source"] not in SOURCES or row["split"] != "train":
            raise ValueError("Unexpected SFT training source")
        for example in row["examples"]:
            m = example["messages"]
            prompt = tok.apply_chat_template(
                m, tokenize=True, add_generation_prompt=True
            )
            full = tok.apply_chat_template(
                m + [{"role": "assistant", "content": example["completion"]}],
                tokenize=True,
                add_generation_prompt=False,
            )
            if (
                full[: len(prompt)] != prompt
                or len(prompt) > 8192
                or len(full) - len(prompt) > 2048
            ):
                raise ValueError("Invalid chat template mask or token budget")
            dataset.append(
                dict(input_ids=full, labels=[-100] * len(prompt) + full[len(prompt) :])
            )
    if not dataset:
        raise ValueError("SFT rejection filter accepted zero examples")

    def collate(batch):
        size = max(len(r["input_ids"]) for r in batch)
        return {
            k: torch.tensor([r[k] + [pad] * (size - len(r[k])) for r in batch])
            for k, pad in [("input_ids", tok.pad_token_id), ("labels", -100)]
        } | {
            "attention_mask": torch.tensor(
                [
                    [1] * len(r["input_ids"]) + [0] * (size - len(r["input_ids"]))
                    for r in batch
                ]
            )
        }

    model = AutoModelForCausalLM.from_pretrained(
        cfg.main_model_path, local_files_only=True, torch_dtype=torch.bfloat16
    )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=settings["rank"],
            lora_alpha=settings["alpha"],
            target_modules="all-linear",
        ),
    )
    model.enable_input_require_grads()
    model.config.use_cache = False
    args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        bf16=True,
        gradient_checkpointing=True,
        num_train_epochs=settings["epochs"],
        learning_rate=settings["learning_rate"],
        report_to=[],
        save_strategy="epoch",
        seed=42,
    )
    Trainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(dataset),
        data_collator=collate,
    ).train()
    model.save_pretrained(Path(output_dir) / "adapter")
    tok.save_pretrained(Path(output_dir) / "adapter")
