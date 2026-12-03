from functools import lru_cache
from citemem.schemas import ToolError


class TokenizerBudget:
    def __init__(self, tokenizer, context_limit=8192):
        self.tokenizer = tokenizer
        self.context_limit = context_limit
        self.count = lru_cache(maxsize=2048)(self._count)

    @classmethod
    def from_models(cls, models):
        from transformers import AutoConfig, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            models.main_model_path, local_files_only=True, use_fast=True
        )
        cfg = AutoConfig.from_pretrained(models.main_model_path, local_files_only=True)
        return cls(tok, int(cfg.max_position_embeddings))

    def _count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def offsets(self, text):
        return self.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )["offset_mapping"]

    def head(self, text, n):
        if n <= 0:
            return ""
        offsets = self.offsets(text)
        if len(offsets) <= n:
            return text
        end = offsets[n - 1][1]
        while end and self.count(text[:end]) > n:
            end -= 1
        return text[:end]

    def tail(self, text, n):
        if n <= 0:
            return ""
        offsets = self.offsets(text)
        if len(offsets) <= n:
            return text
        start = offsets[-n][0]
        while start < len(text) and self.count(text[start:]) > n:
            start += 1
        return text[start:]

    def assert_prompt_fits(
        self, messages, max_prompt_tokens=8192, reserve_output_tokens=2048
    ):
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        if (
            len(ids) > max_prompt_tokens
            or len(ids) + reserve_output_tokens > self.context_limit
        ):
            raise ToolError(
                "PROMPT_OVERFLOW", f"{len(ids)} input, {reserve_output_tokens} reserved"
            )
        return len(ids)
