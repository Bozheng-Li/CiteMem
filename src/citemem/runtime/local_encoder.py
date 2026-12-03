"""A local Matryoshka encoder with bounded, length-sorted microbatches."""

import torch
from torch.nn import functional as F


def last_token_vectors(hidden, mask, dimensions):
    if not 0 < dimensions <= hidden.shape[-1]:
        raise ValueError("Invalid vector dimensions")
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    last = positions.masked_fill(mask == 0, -1).amax(dim=1)
    if (last < 0).any():
        raise ValueError("Input has no real tokens")
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    pooled = hidden[rows, last, :dimensions].float()
    if not torch.isfinite(pooled).all() or (pooled.norm(dim=1) == 0).any():
        raise RuntimeError("Invalid local model output")
    return F.normalize(pooled, p=2, dim=1)


class LocalEncoder:
    def __init__(self, weights, dimensions, limits, device):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            weights, local_files_only=True, padding_side="left", use_fast=True
        )
        self.model = (
            AutoModel.from_pretrained(
                weights,
                local_files_only=True,
                attn_implementation="sdpa",
                torch_dtype=torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16,
            )
            .to(device)
            .eval()
        )
        self.device, self.dimensions, self.limits = device, dimensions, limits

    @torch.inference_mode()
    def encode(self, texts):
        seqs = self.tokenizer(
            texts, padding=False, truncation=False, return_attention_mask=False
        )["input_ids"]
        sizes = [len(ids) for ids in seqs]
        if not sizes or min(sizes) < 1 or max(sizes) > self.limits["max_input_tokens"]:
            raise ValueError("Input falls outside the local embedding token budget")
        ordered = sorted(range(len(texts)), key=sizes.__getitem__)
        result = [None] * len(texts)
        start = 0
        while start < len(ordered):
            end = start + 1
            while (
                end < len(ordered)
                and (end - start + 1) * sizes[ordered[end]]
                <= self.limits["max_padded_tokens"]
            ):
                end += 1
            group = ordered[start:end]
            batch = self.tokenizer.pad(
                {"input_ids": [seqs[i] for i in group]},
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**batch, use_cache=False).last_hidden_state
            values = (
                last_token_vectors(hidden, batch["attention_mask"], self.dimensions)
                .cpu()
                .tolist()
            )
            for i, v in zip(group, values, strict=True):
                result[i] = v
            start = end
        return result, sum(sizes)
