from pathlib import Path
import json
import os
import tempfile
import threading
from trinity.common.workflows.workflow import MultiTurnWorkflow, WORKFLOWS
from citemem.runtime.embedding_cache import CachedGateway
from citemem.runtime.model_gateway import ModelGateway
from citemem.runtime.model_routes import model_yaml
from citemem.runtime.checkpoint_io import file_sha
from citemem.storage.store_bundle import StoreBundle
from .rollout import write_rollout, read_rollout
from .training_data import validate_task

_GATEWAY_LOCK = threading.Lock()
_GATEWAY_CACHE = {}


def _shared_gateway():
    cfg_path = model_yaml()
    cache_root = Path(
        os.environ.get("TRINITY_CHECKPOINT_ROOT_DIR") or tempfile.gettempdir()
    )
    key = (str(cfg_path), str(cache_root))
    with _GATEWAY_LOCK:
        gw = _GATEWAY_CACHE.get(key)
        if gw is None:
            gw = CachedGateway(
                ModelGateway(cfg_path), cache_root / "citemem_rl_embeddings.sqlite"
            )
            _GATEWAY_CACHE[key] = gw
        return gw


class CiteMemWorkflow(MultiTurnWorkflow):
    @property
    def asynchronous(self):
        return True

    async def run_async(self):
        task = self.task.raw_task
        if "episode" in task:
            task = json.loads(task["episode"])
        validate_task(task)
        gateway = _shared_gateway()
        experiences = []
        for i in range(getattr(self, "repeat_times", self.task.repeat_times)):
            captured = []

            async def sample(messages):
                items = await self.model.chat_async(messages, n=1)
                raw = items[0].response_text
                history = self.model.extract_experience_from_history(clear_history=True)
                if not history:
                    raise RuntimeError(
                        "Trinity rollout returned no trainable experience"
                    )
                for item in history:
                    item.eid.step = len(captured)
                    captured.append(item)
                return raw

            if self.stage == "A":
                n = len({t["session_index"] for t in task["blind"]["turns"]})
                if n not in (8, 16, 24):
                    raise ValueError("Stage A expects 8/16/24 sessions")
                _, _, reward = await write_rollout(task, gateway, sample)
            else:
                p = Path(task["frozen_store"])
                if task.get("embedding_space") != gateway.embedding_space:
                    raise ValueError(
                        "Stage B store and query use different embedding models"
                    )
                if file_sha(p) != task["frozen_store_sha256"]:
                    raise ValueError("Stage B writer snapshot changed")
                store = StoreBundle.load(p, gateway.tokenizer)
                if list(store.archive.turns) != [
                    t["turn_id"] for t in task["blind"]["turns"]
                ] or any(
                    store.archive.turns[t["turn_id"]].text != t["text"]
                    for t in task["blind"]["turns"]
                ):
                    raise ValueError("Stage B store refers to a different history")
                _, _, reward = await read_rollout(task, store, gateway, sample)
            for exp in captured:
                exp.reward = reward
                exp.eid.run = self.run_id_base + i
                exp.info = {"source": task["source"], "citemem_stage": self.stage}
                exp.metrics = {"rule_reward": reward}
            experiences.extend(captured)
        return experiences


@WORKFLOWS.register_module("CiteMemWriteWorkflow")
class CiteMemWriteWorkflow(CiteMemWorkflow):
    stage = "A"


@WORKFLOWS.register_module("CiteMemReadWorkflow")
class CiteMemReadWorkflow(CiteMemWorkflow):
    stage = "B"
