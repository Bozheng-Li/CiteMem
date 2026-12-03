import math
import os
import time
from functools import cached_property
from pathlib import Path
from openai import OpenAI
from trinity.common.model_config import load_model_config, validate_response_model
from .checkpoint_io import append, digest
from .tokenizer_budget import TokenizerBudget
from .model_routes import is_loopback, model_yaml
from .read_prompt import question_anchor_hashes


class ModelGateway:
    def __init__(
        self,
        config_yaml_path=None,
        lora_path=None,
        request_audit_jsonl=None,
        *,
        transport=None,
        tokenizer=None,
    ):
        conflicts = {
            "OPENAI_MODEL",
            "AGENT_MODEL_NAME",
            "DASHSCOPE_BASE_URL",
            "OPENAI_BASE_URL",
            "OPENAI_API_BASE",
            "EMBEDDING_MODEL",
            "JUDGE_MODEL",
        } & os.environ.keys()
        if conflicts:
            raise ValueError(f"Model overrides forbidden: {sorted(conflicts)}")
        from .protocol import load_protocol

        self.protocol = load_protocol()
        self.models = load_model_config(model_yaml(config_yaml_path))
        if self.models.embedding.dimensions != 256:
            raise ValueError("CiteMem protocol requires 256 embedding dimensions")
        if lora_path and Path(lora_path).resolve() != Path(self.models.main_model_path):
            raise ValueError(
                "Select the deployed checkpoint using a separate model YAML"
            )
        self.config_hash = digest(self.models.source_sha256)
        emb = self.models.embedding
        from .provenance import ROOT
        import yaml

        limits = yaml.safe_load((ROOT / "configs/embedding_service.yaml").read_text())
        managed_ref = load_model_config(
            (ROOT / "configs" / limits["model_yaml"]).resolve()
        ).embedding
        managed = (
            emb.model == managed_ref.model
            and emb.base_url == managed_ref.base_url
            and emb.dimensions == managed_ref.dimensions
        )
        # Unknown loopback deployments can have length-dependent pooling. Use singleton requests there.
        self._embedding_batch_limit = (
            limits["max_batch"] if managed else (1 if is_loopback(emb.base_url) else 10)
        )
        self.embedding_space = digest(
            [
                emb.model,
                emb.base_url,
                emb.dimensions,
                "last-nonpadding-l2-v1",
                limits["weights_sha256"] if managed else None,
            ]
        )
        self.audit = request_audit_jsonl
        self.transport = transport
        self._tok = tokenizer
        self._clients = {}
        self.usage = dict(
            model_calls=0,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=0.0,
            embedding_calls=0,
            embedding_tokens=0,
        )

    @cached_property
    def tokenizer(self):
        return self._tok or TokenizerBudget.from_models(self.models)

    def _client(self, profile):
        import httpx

        if profile not in self._clients:
            kwargs = {
                "http_client": httpx.Client(
                    transport=self.transport,
                    trust_env=not is_loopback(profile.base_url),
                    follow_redirects=False,
                    timeout=120.0,
                )
            }
            self._clients[profile] = OpenAI(
                api_key=profile.api_key(),
                base_url=profile.base_url,
                max_retries=0,
                timeout=120,
                **kwargs,
            )
        return self._clients[profile]

    def _record(self, role, profile, start, **values):
        elapsed = (time.monotonic() - start) * 1000
        if role == "chat":
            self.usage["model_calls"] += 1
            for key in ("prompt_tokens", "completion_tokens"):
                self.usage[key] += values.get(key, 0)
        else:
            self.usage["embedding_calls"] += 1
            self.usage["embedding_tokens"] += values.get("prompt_tokens", 0)
        self.usage["latency_ms"] += elapsed
        if self.audit:
            append(
                self.audit,
                dict(
                    role=role,
                    yaml=str(self.models.path),
                    sha256=self.config_hash,
                    model=profile.model,
                    base_url=profile.base_url,
                    latency_ms=elapsed,
                    **values,
                ),
            )
        return elapsed

    def chat_policy(
        self,
        messages,
        temperature=0.0,
        top_p=1.0,
        max_tokens=2048,
        seed=42,
        *,
        max_prompt_tokens=8192,
        stop=None,
        extra_body=None,
    ):
        self.tokenizer.assert_prompt_fits(messages, max_prompt_tokens, max_tokens)
        p = self.models.auxiliary
        start = time.monotonic()
        try:
            req_kwargs = dict(
                model=p.model,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                seed=seed,
            )
            merged_extra = dict(extra_body) if extra_body is not None else None
            if stop:
                req_kwargs["stop"] = list(stop)
                if is_loopback(p.base_url):
                    merged_extra = dict(merged_extra or {})
                    merged_extra.setdefault("include_stop_str_in_output", True)
            if merged_extra is not None:
                req_kwargs["extra_body"] = merged_extra
            response = self._client(p).chat.completions.create(**req_kwargs)
            validate_response_model(response, p)
            text = response.choices[0].message.content
            if not isinstance(text, str) or response.usage is None:
                raise ValueError("Incomplete model response or token usage")
            n, m = response.usage.prompt_tokens, response.usage.completion_tokens
            if n > max_prompt_tokens or n + max_tokens > self.tokenizer.context_limit:
                raise ValueError("Server token accounting exceeds budget")
        except Exception as exc:
            self._record("chat", p, start, error=type(exc).__name__)
            raise
        elapsed = self._record(
            "chat",
            p,
            start,
            returned=response.model,
            prompt_tokens=n,
            completion_tokens=m,
            **(
                {
                    "messages_sha256": digest(messages),
                    "question_anchor_sha256": question_anchor_hashes(messages),
                }
                if self.audit
                else {}
            ),
        )
        return text, n, m, elapsed

    def embed_batch(self, texts, batch_size=32):
        if batch_size < 1 or not all(isinstance(t, str) and t.strip() for t in texts):
            raise ValueError("Embeddings require nonempty text and positive batch size")
        p = self.models.embedding
        batch_size = min(batch_size, self._embedding_batch_limit)
        out = []
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset : offset + batch_size]
            start = time.monotonic()
            try:
                res = self._client(p).embeddings.create(
                    model=p.model,
                    input=batch,
                    dimensions=p.dimensions,
                    encoding_format="float",
                )
                validate_response_model(res, p)
                data = sorted(res.data, key=lambda x: x.index)
                if [x.index for x in data] != list(range(len(batch))):
                    raise ValueError("Embedding response indices differ from input")
                for item in data:
                    v = item.embedding
                    norm = math.hypot(*v)
                    if len(v) != p.dimensions or not math.isfinite(norm) or norm == 0:
                        raise ValueError("Invalid embedding dimension, norm or value")
                    out.append(tuple(x / norm for x in v))
            except Exception as exc:
                self._record("embedding", p, start, error=type(exc).__name__)
                raise
            self._record(
                "embedding",
                p,
                start,
                returned=res.model,
                dimensions=p.dimensions,
                count=len(batch),
                **({"input_sha256": digest(batch)} if self.audit else {}),
                prompt_tokens=getattr(res.usage, "prompt_tokens", 0),
            )
        return out
