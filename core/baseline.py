# Copyright 2025-2026 Ramon Gougis
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# EXARCH
# core/baseline.py — the parameter-matched nanoGPT token baseline of the Phase 2 gate

"""Plain next-token language model built from the same blocks as model E (README §6, Phase 2:
"total bits/char within 10% of a parameter-matched nanoGPT token baseline"). It predicts
tokens of a tokenizer (bytes or GPT-2 BPE); code length is returned in summed nats so the
trainer divides by the source text's characters, the same currency E reports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import Block, LayerNorm, init_gpt_weights, scale_residual_projections


@dataclass
class TokenLMConfig:
    vocab_size: int
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    block_size: int = 1024
    dropout: float = 0.0
    bias: bool = False


class TokenLM(nn.Module):
    def __init__(self, cfg: TokenLMConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg.n_embd, cfg.n_head, cfg.dropout, cfg.bias) for _ in range(cfg.n_layer))
        self.ln_f = LayerNorm(cfg.n_embd, cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        self.apply(init_gpt_weights)
        scale_residual_projections(self, cfg.n_layer)

    def num_params(self, non_embedding: bool = False) -> int:
        """Total parameters (tied head counted once); non_embedding excludes both embedding tables."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wte.weight.numel() + self.wpe.weight.numel()
        return n

    def forward(self, x: torch.Tensor, y: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        B, T = x.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        pos = torch.arange(T, device=x.device)
        h = self.drop(self.wte(x) + self.wpe(pos)[None])
        for blk in self.blocks:
            h = blk(h)
        logits = self.lm_head(self.ln_f(h))
        out = {"logits": logits}
        if y is not None:
            nats = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1), ignore_index=-100, reduction="sum")
            n = (y >= 0).sum()
            out.update(nats=nats.detach(), n_targets=n, loss=nats / n.clamp(min=1))
        return out


def body_params(n_layer: int, n_embd: int, bias: bool = False) -> int:
    """Closed-form parameter count of the transformer body (blocks + final LayerNorm), no embeddings."""
    per_block = 12 * n_embd * n_embd + 2 * n_embd           # attn 4n² + mlp 8n² + two LN weights
    if bias:
        per_block += 3 * n_embd + n_embd + 4 * n_embd + n_embd + 2 * n_embd
    return n_layer * per_block + n_embd + (n_embd if bias else 0)


def pick_width(target_params: int, vocab_size: int, block_size: int, n_layer: int, n_head: int,
               match_non_embedding: bool, bias: bool = False) -> Tuple[int, int]:
    """Smallest-error width (multiple of n_head) whose parameter count matches `target_params`.
    Returns (n_embd, predicted count under the chosen matching rule)."""
    best = None
    for n in range(n_head, 4097, n_head):
        body = body_params(n_layer, n, bias)
        count = body if match_non_embedding else body + vocab_size * n + block_size * n
        err = abs(count - target_params)
        if best is None or err < best[0]:
            best = (err, n, count)
        if count > target_params and best[1] != n:
            break
    return best[1], best[2]
