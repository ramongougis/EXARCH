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
# model.py — the generative model E over Merge derivations (coder and sampler)

"""EXARCH model E (README §3.E).

Per statement, given discourse state D (Phase 4; here a conditioning tag slot):

    P(s | D) = P(derivation | D) · P(externalization | derivation, D) · P(residue | ...)

* derivation       one causal transformer (nanoGPT layout) over the action sequence of
                   `core/actions.py`, with valid-action masks applied to the logits so every
                   sample is a well-formed tree (or forest); masks are tensor gathers.
* externalization  an insertion-index head on the same hidden states, one decision per
                   created internal node (fragments: several per step).
* residue          not modeled here; it is the text-side receipt layer of Phase 0.
* φ (optional)     the Merge combiner of `core/phi.py` feeds φ(stack top) back as a composition
                   input and adds a bracketing margin loss. Removable by config
                   (`use_phi=false`), as README §3.F requires.

Relation to the Hopf algebra Markov chain (Marcolli–Skigin 2025): the untrained model
is a context-free kernel on the Merge graph; training fits a context-dependent kernel
whose code length is the bits/char the Phase 2 gate measures. All code lengths are
returned in nats, summed, so bits/char is a trainer-side division by text bytes.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.actions import (
    ActionLayout, ActionSpaceConfig, FragmentInventory, TransitionState, build_class_valid_table, n_states,
)
from core.merge import SO
from core.phi import CompositionPlan, LexicalWavelets, MergeCombiner, bracketing_margin_loss, compose, compose_so, interior_fraction


# ==============================================================================
# 1. CONFIG
# ==============================================================================

@dataclass
class EXARCHConfig:
    # action space (README §3.E: vocabulary capped at ~32–64k)
    n_lemma_actions: int = 32768
    n_feats_actions: int = 1024
    n_closed_fragments: int = 8192
    n_context_fragments: int = 8192
    max_internal_merge_index: int = 8
    max_stack_depth: int = 64
    max_spell_bytes: int = 32
    allow_internal_merge: bool = True
    require_single_tree: bool = True
    # externalization head
    max_insert_index: int = 32
    max_nodes_per_action: int = 8
    ext_loss_weight: float = 1.0
    # fragment inventory (capped DOP extraction, README §3.B)
    fragment_max_depth: int = 3
    fragment_min_count: int = 5
    # transformer
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    block_size: int = 512
    dropout: float = 0.0
    bias: bool = False
    n_cond_tags: int = 0
    # φ composition input (README §3.F) — speculative, removable
    use_phi: bool = False
    phi_dim: int = 2048
    phi_combiner: str = "renyi2"
    phi_beta: float = 1.0
    phi_learn_beta: bool = False
    phi_init_std: float = 1.0
    phi_margin: float = 0.1
    phi_margin_weight: float = 0.1
    phi_margin_max_triples: int = 1024

    def action_space(self) -> ActionSpaceConfig:
        return ActionSpaceConfig(
            n_lemma_actions=self.n_lemma_actions, n_feats_actions=self.n_feats_actions,
            n_closed_fragments=self.n_closed_fragments, n_context_fragments=self.n_context_fragments,
            max_internal_merge_index=self.max_internal_merge_index, max_stack_depth=self.max_stack_depth,
            max_spell_bytes=self.max_spell_bytes, allow_internal_merge=self.allow_internal_merge,
            require_single_tree=self.require_single_tree, max_insert_index=self.max_insert_index,
            max_nodes_per_action=self.max_nodes_per_action,
        )

    @classmethod
    def from_json(cls, path: Union[str, Path], overrides: Optional[Dict] = None) -> "EXARCHConfig":
        with open(path, encoding="utf-8") as fh:
            d = {k: v for k, v in json.load(fh).items() if not k.startswith("_")}
        d.update(overrides or {})
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    def to_json(self, path: Union[str, Path]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)


# ==============================================================================
# 2. TRANSFORMER BLOCKS (nanoGPT layout)
# ==============================================================================

class LayerNorm(nn.Module):
    def __init__(self, ndim: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: EXARCHConfig):
        super().__init__()
        if cfg.n_embd % cfg.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: EXARCHConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: EXARCHConfig):
        super().__init__()
        self.ln_1 = LayerNorm(cfg.n_embd, cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = LayerNorm(cfg.n_embd, cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


# ==============================================================================
# 3. THE MODEL
# ==============================================================================

@dataclass
class GenerationResult:
    actions: List[int]
    workspace: List[SO]
    yields: List[List[Tuple[int, int, Optional[bytes]]]]
    ended: bool


class EXARCH(nn.Module):
    def __init__(self, cfg: EXARCHConfig):
        super().__init__()
        self.cfg = cfg
        self.acfg = cfg.action_space()
        self.layout = ActionLayout(self.acfg)
        V, C = self.layout.vocab_size, cfg.n_embd
        self.wte = nn.Embedding(V, C)
        self.wpe = nn.Embedding(cfg.block_size, C)
        self.cond_emb = nn.Embedding(cfg.n_cond_tags, C) if cfg.n_cond_tags > 0 else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = LayerNorm(C, cfg.bias)
        self.lm_head = nn.Linear(C, V, bias=False)
        self.lm_head.weight = self.wte.weight  # tied action embedding / action head
        self.node_pos = nn.Embedding(cfg.max_nodes_per_action, C)
        self.ext_head = nn.Linear(C, cfg.max_insert_index + 1, bias=True)
        if cfg.use_phi:
            self.lexical = LexicalWavelets(cfg.n_lemma_actions + 1, cfg.n_feats_actions, cfg.phi_dim, cfg.phi_init_std)
            self.combiner = MergeCombiner(cfg.phi_combiner, cfg.phi_dim, cfg.phi_beta, cfg.phi_learn_beta)
            self.phi_proj = nn.Linear(cfg.phi_dim, C, bias=False)
        self.register_buffer("class_of_action", self.layout.class_of_action_tensor(), persistent=False)
        self.register_buffer("class_valid", build_class_valid_table(self.acfg, self.layout), persistent=False)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wpe.weight.numel()
        return n

    # ---- masks ----------------------------------------------------------------------

    def valid_mask(self, state_ids: torch.Tensor) -> torch.Tensor:
        """[..., V] bool from [...] state ids: two gathers, no Python per step."""
        return self.class_valid[state_ids][..., self.class_of_action]

    # ---- forward --------------------------------------------------------------------

    def _hidden(self, x: torch.Tensor, cond: Optional[torch.Tensor], phi_feats: Optional[torch.Tensor]) -> torch.Tensor:
        B, T = x.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        pos = torch.arange(T, device=x.device)
        h = self.wte(x) + self.wpe(pos)[None]
        if cond is not None and self.cond_emb is not None:
            h = h + self.cond_emb(cond)[:, None, :]
        if phi_feats is not None:
            h = h + self.phi_proj(phi_feats.float()).to(h.dtype)
        h = self.drop(h)
        for blk in self.blocks:
            h = blk(h)
        return self.ln_f(h)

    def _phi_table(self, plan: Optional[CompositionPlan]) -> Optional[torch.Tensor]:
        if not self.cfg.use_phi or plan is None:
            return None
        with torch.autocast(device_type=self.wte.weight.device.type, enabled=False):
            return compose(plan, self.lexical, self.combiner)

    def forward(self, x: torch.Tensor, state_ids: torch.Tensor, y: Optional[torch.Tensor] = None,
                ext_targets: Optional[torch.Tensor] = None, ext_head_len: Optional[torch.Tensor] = None,
                cond: Optional[torch.Tensor] = None, phi_plan: Optional[CompositionPlan] = None,
                phi_top: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        phi_table = self._phi_table(phi_plan)
        phi_feats = None
        if phi_table is not None and phi_top is not None:
            phi_feats = phi_table[phi_top.clamp(min=0)] * (phi_top >= 0).unsqueeze(-1).to(phi_table.dtype)
        h = self._hidden(x, cond, phi_feats)
        logits = self.lm_head(h)
        mask = self.valid_mask(state_ids)
        logits = logits.masked_fill(~mask, float("-inf"))
        out: Dict[str, torch.Tensor] = {"logits": logits, "hidden": h}
        if y is None:
            return out
        zero = logits.new_zeros((), dtype=torch.float32)
        # derivation code length
        has_t = y >= 0
        if has_t.any():
            picked = mask.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            if not bool(picked[has_t].all()):
                raise ValueError("a target action is invalid under its state mask (linearizer/model config mismatch)")
        nats_action = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1), ignore_index=-100, reduction="sum")
        n_action = has_t.sum()
        loss_action = nats_action / n_action.clamp(min=1)
        # externalization code length
        nats_ext, n_ext, loss_ext = zero, torch.zeros((), dtype=torch.long, device=x.device), zero
        if ext_targets is not None:
            sel = ext_targets >= 0
            if sel.any():
                b_i, t_i, j_i = sel.nonzero(as_tuple=True)
                hsel = h[b_i, t_i] + self.node_pos(j_i)
                el = self.ext_head(hsel).float()
                cap = torch.minimum(ext_head_len[b_i, t_i, j_i], torch.full_like(j_i, cfg.max_insert_index))
                ar = torch.arange(cfg.max_insert_index + 1, device=x.device)
                el = el.masked_fill(ar[None] > cap[:, None], float("-inf"))
                nats_ext = F.cross_entropy(el, ext_targets[b_i, t_i, j_i], reduction="sum")
                n_ext = sel.sum()
                loss_ext = nats_ext / n_ext
        # φ bracketing margin
        loss_phi, phi_sep, phi_int = zero, zero, zero
        if phi_table is not None and phi_plan.rot_triples.numel():
            tri = phi_plan.rot_triples
            if tri.size(0) > cfg.phi_margin_max_triples:
                tri = tri[torch.randperm(tri.size(0), device=tri.device)[:cfg.phi_margin_max_triples]]
            loss_phi, phi_sep = bracketing_margin_loss(phi_table, self.combiner, tri, cfg.phi_margin)
            if phi_plan.levels and self.combiner.kind == "renyi2":
                a_rows, b_rows = phi_plan.levels[0]
                phi_int = interior_fraction(phi_table[a_rows], phi_table[b_rows], self.combiner.beta).detach()
        loss = loss_action + cfg.ext_loss_weight * loss_ext + (cfg.phi_margin_weight * loss_phi if cfg.use_phi else 0.0)
        out.update(loss=loss, loss_action=loss_action, loss_ext=loss_ext, loss_phi=loss_phi,
                   nats_action=nats_action.detach(), nats_ext=nats_ext.detach(),
                   n_action_targets=n_action, n_ext_targets=n_ext, phi_sep=phi_sep, phi_interior=phi_int)
        return out

    # ---- sampling -------------------------------------------------------------------

    @torch.no_grad()
    def generate(self, fragments: Optional[FragmentInventory] = None, lexicon=None, max_steps: int = 512,
                 temperature: float = 1.0, top_k: Optional[int] = None, cond: Optional[int] = None,
                 novelty_penalty: float = 0.0, known_hashes: Optional[Set[int]] = None, novelty_top_k: int = 32,
                 seed: Optional[int] = None) -> GenerationResult:
        """Sample one derivation. Masks guarantee well-formedness; `novelty_penalty` lowers the
        logit of any structural action whose resulting content hash is in `known_hashes`
        (README operating mode "Generation")."""
        was_training = self.training
        self.eval()
        cfg, layout = self.cfg, self.layout
        device = self.wte.weight.device
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)
        state = TransitionState(self.acfg, layout, fragments=fragments, lexicon=lexicon, class_valid=self.class_valid.cpu())
        tokens: List[int] = [layout.BOS]
        phis: List[Optional[torch.Tensor]] = [None]
        cache: Dict[int, torch.Tensor] = {}
        cond_t = torch.tensor([cond], device=device) if (cond is not None and self.cond_emb is not None) else None
        temp = max(float(temperature), 1e-6)

        def last_hidden() -> torch.Tensor:
            x = torch.tensor([tokens[-cfg.block_size:]], device=device)
            feats = None
            if cfg.use_phi:
                window = phis[-cfg.block_size:]
                feats = torch.stack([p if p is not None else torch.zeros(cfg.phi_dim, device=device) for p in window])[None]
            return self._hidden(x, cond_t, feats)[0, -1]

        h = last_hidden()

        def after_structure(top: Optional[SO]) -> None:
            nonlocal h
            phis.append(compose_so(top, self.lexical, self.combiner, cache, cfg.n_lemma_actions, cfg.n_feats_actions)
                        if (cfg.use_phi and top is not None) else None)
            h = last_hidden()

        def chooser(j: int, node, head_len: int) -> int:
            el = self.ext_head(h + self.node_pos.weight[j]).float()
            cap = min(head_len, cfg.max_insert_index)
            el[cap + 1:] = float("-inf")
            p = F.softmax(el / temp, dim=-1).cpu()
            return int(torch.multinomial(p, 1, generator=gen))

        for _ in range(max_steps):
            logits = self.lm_head(h).float()
            valid = self.class_valid[state.state_id()][self.class_of_action]
            logits = logits.masked_fill(~valid, float("-inf"))
            if novelty_penalty > 0 and known_hashes:
                k = min(novelty_top_k, int(valid.sum()))
                for a in torch.topk(logits, k).indices.tolist():
                    hsh = state.would_create_hash(a)
                    if hsh is not None and hsh in known_hashes:
                        logits[a] -= novelty_penalty
            logits = logits / temp
            if top_k is not None:
                kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            a = int(torch.multinomial(F.softmax(logits, dim=-1).cpu(), 1, generator=gen))
            tokens.append(a)
            state.apply(a, chooser=chooser, after_structure=after_structure)
            if state.done:
                break
        if was_training:
            self.train()
        return GenerationResult(actions=tokens[1:], workspace=list(state.stack),
                                yields=[[state.tokens[i] for i in o] for o in state.orders], ended=state.done)


def bits_per_char(nats_total: float, n_chars: int) -> float:
    """Code length in bits per character of the source text (Phase 2 gate currency)."""
    return nats_total / math.log(2) / max(1, n_chars)
