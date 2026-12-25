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
                   sample is a well-formed tree (or forest); masks are tensor gathers. With
                   `factorized_leaf` the lemma-completing action also predicts the feature
                   bundle (a small head over the FEATS embedding rows), so no FEATS step follows.
* externalization  a planar embedding (MCB §1.12–1.13): one order bit per vertex created by
                   REDUCE / IM, predicted by a 2-way head on the same hidden states; ordered
                   fragments carry their own bits.
* residue          not modeled here; it is the text-side receipt layer of Phase 0.
* discourse        a story is one sequence: each statement ends with NEXT (workspace reset,
                   context kept) and the story with END, so D is the preceding derivation.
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
    ActionLayout, ActionSpaceConfig, FragmentInventory, PieceTable, TransitionState, build_class_valid_table, n_states,
)
from core.merge import SO
from core.phi import CompositionPlan, LexicalWavelets, MergeCombiner, bracketing_margin_loss, compose, compose_so, interior_fraction
from core.transformer import Block, LayerNorm, init_gpt_weights, scale_residual_projections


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
    # externalization: one order bit per created vertex; fragments carry their own bits
    max_nodes_per_action: int = 8
    # rare-word path (README §3.E "subword/character path"): BPE pieces for spelling, and COPY(j) of a
    # lemma spelled earlier in the same sequence; 0 / 0 = byte spelling only
    n_spell_pieces: int = 0
    max_copy: int = 0
    # factorized leaf: the action completing a lemma (LEMMA / BYTE_END / COPY) also predicts the feature
    # bundle from a head conditioned on that action, so no FEATS step follows (~⅓ fewer positions)
    factorized_leaf: bool = False
    # Internal Merge for crossing dependents: built in base position, moved by IM(k ≤ max_internal_merge_index)
    # to the edge of a constituent (core.merge.plan_movement); off = their word order is residue
    im_movement: bool = False
    ext_loss_weight: float = 1.0
    # True: optimize true joint NLL over (actions + feats + ext bits) rather than averaging ext separately
    # (defaults False so legacy 2026-10-04 config.json files retain exact historical behavior)
    joint_nll_loss: bool = False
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
    phi_centered: bool = False         # True: add +ln(2)/β centering in renyi2_add (prevents depth-drift collapse)
    phi_init_std: float = 1.0
    phi_margin: float = 0.1
    phi_margin_weight: float = 0.1
    phi_margin_max_triples: int = 1024
    phi_shuffle_seed: int = -1         # ≥ 0: random lemma → function assignment (README Phase 3 control)

    def action_space(self) -> ActionSpaceConfig:
        return ActionSpaceConfig(
            n_lemma_actions=self.n_lemma_actions, n_feats_actions=self.n_feats_actions,
            n_closed_fragments=self.n_closed_fragments, n_context_fragments=self.n_context_fragments,
            max_internal_merge_index=self.max_internal_merge_index, max_stack_depth=self.max_stack_depth,
            max_spell_bytes=self.max_spell_bytes, allow_internal_merge=self.allow_internal_merge,
            require_single_tree=self.require_single_tree, max_nodes_per_action=self.max_nodes_per_action,
            n_spell_pieces=self.n_spell_pieces, max_copy=self.max_copy, factorized_leaf=self.factorized_leaf,
            im_movement=self.im_movement,
        )

    @property
    def movement_index(self) -> int:
        """What the residue coder needs to rebuild E's word order: the IM index bound when crossing
        dependents are derived by IM, else 0."""
        return self.max_internal_merge_index if self.im_movement else 0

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
# 2. THE MODEL (transformer blocks live in core/transformer.py, shared with the baseline)
# ==============================================================================

@dataclass
class GenerationResult:
    actions: List[int]
    workspace: List[SO]                                   # components still on the stack at the end
    yields: List[List[Tuple[int, int, Optional[bytes]]]]  # their yields, surface order
    ended: bool
    statements: List[List[SO]]                            # statements closed by NEXT, in order
    statement_yields: List[List[List[Tuple[int, int, Optional[bytes]]]]]
    feats: List[int]                                      # bundle carried by each action (factorized leaves; −1 none)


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
        self.blocks = nn.ModuleList(Block(C, cfg.n_head, cfg.dropout, cfg.bias) for _ in range(cfg.n_layer))
        self.ln_f = LayerNorm(C, cfg.bias)
        self.lm_head = nn.Linear(C, V, bias=False)
        self.lm_head.weight = self.wte.weight  # tied action embedding / action head
        self.ext_head = nn.Linear(C, 2, bias=True)  # order bit: dependent before / after the head's block
        if cfg.factorized_leaf:
            # feature bundle given the hidden state and the lemma-completing action: one residual GELU layer
            # (width C, 2C² weights) for lemma × context interactions, read out against the FEATS embedding rows
            self.feats_ln_in = LayerNorm(C, cfg.bias)
            self.feats_fc = nn.Linear(C, C, bias=cfg.bias)
            self.feats_proj = nn.Linear(C, C, bias=cfg.bias)
            self.feats_ln = LayerNorm(C, cfg.bias)
        if cfg.use_phi:
            self.lexical = LexicalWavelets(cfg.n_lemma_actions + 1, cfg.n_feats_actions, cfg.phi_dim, cfg.phi_init_std)
            self.combiner = MergeCombiner(cfg.phi_combiner, cfg.phi_dim, cfg.phi_beta, cfg.phi_learn_beta,
                                          centered=cfg.phi_centered)
            self.phi_proj = nn.Linear(cfg.phi_dim, C, bias=False)
        self.register_buffer("class_of_action", self.layout.class_of_action_tensor(), persistent=False)
        self.register_buffer("class_valid", build_class_valid_table(self.acfg, self.layout), persistent=False)
        self.register_buffer("action_enabled", torch.ones(V, dtype=torch.bool), persistent=False)
        self.apply(init_gpt_weights)
        scale_residual_projections(self, cfg.n_layer)
        if cfg.use_phi and cfg.phi_shuffle_seed >= 0:
            self.lexical.shuffle_assignment(cfg.phi_shuffle_seed)

    def set_fragment_counts(self, n_closed: int, n_contexts: int) -> None:
        """Disable FRAG/CTX action ids beyond the inventory actually in use, so a configured
        action space larger than the inventory can never sample an empty slot."""
        L = self.layout
        if n_closed > self.acfg.n_closed_fragments or n_contexts > self.acfg.n_context_fragments:
            raise ValueError("inventory larger than the configured action space")
        en = torch.ones(L.vocab_size, dtype=torch.bool)
        en[L.FRAG_BASE + n_closed:L.CTX_BASE] = False
        en[L.CTX_BASE + n_contexts:L.COPY_BASE] = False          # COPY actions follow the contexts
        self.action_enabled.copy_(en.to(self.action_enabled.device))

    def num_params(self, non_embedding: bool = True) -> int:
        """Total parameters (tied action head counted once); non_embedding excludes the action
        and position embedding tables, the count the token baseline is matched against."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wte.weight.numel() + self.wpe.weight.numel()
        return n

    # ---- masks ----------------------------------------------------------------------

    def valid_mask(self, state_ids: torch.Tensor) -> torch.Tensor:
        """[..., V] bool from [...] state ids: two gathers and one AND, no Python per step."""
        return self.class_valid[state_ids][..., self.class_of_action] & self.action_enabled

    def completes_lemma(self, actions: torch.Tensor) -> torch.Tensor:
        """Bool mask of the actions that complete a lemma (LEMMA, BYTE_END, COPY)."""
        L = self.layout
        return (((actions >= L.LEMMA_BASE) & (actions < L.FEATS_BASE)) | (actions == L.BYTE_END)
                | ((actions >= L.COPY_BASE) & (actions < L.vocab_size)))

    def feats_logits(self, h: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """[N, n_feats] logits of the feature bundle carried by `actions` [N] (factorized leaves), from
        the hidden states [N, C] that predicted them."""
        L = self.layout
        z = h + self.wte(actions)
        z = z + self.feats_proj(F.gelu(self.feats_fc(self.feats_ln_in(z))))
        return self.feats_ln(z) @ self.wte.weight[L.FEATS_BASE:L.FEATS_BASE + self.cfg.n_feats_actions].T

    # ---- forward --------------------------------------------------------------------

    def _hidden(self, x: torch.Tensor, cond: Optional[torch.Tensor], phi_feats: Optional[torch.Tensor],
                feats_in: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T = x.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        pos = torch.arange(T, device=x.device)
        h = self.wte(x) + self.wpe(pos)[None]
        if feats_in is not None:
            # factorized leaves: an input action that completed a lemma also carries its bundle's embedding
            has = feats_in >= 0
            h = h + self.wte(self.layout.FEATS_BASE + feats_in.clamp(min=0)) * has.unsqueeze(-1).to(h.dtype)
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
                ext_targets: Optional[torch.Tensor] = None, cond: Optional[torch.Tensor] = None,
                phi_plan: Optional[CompositionPlan] = None, phi_top: Optional[torch.Tensor] = None,
                feats_in: Optional[torch.Tensor] = None, feats_y: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        if cfg.use_phi and y is not None and (phi_plan is None or phi_top is None):
            raise ValueError("use_phi=true needs phi_plan and phi_top in every training/eval batch; without them φ "
                             "would silently be inactive (collate_arrays builds both from a ConstituentTable)")
        if cfg.factorized_leaf and (feats_in is None or (y is not None and feats_y is None)):
            raise ValueError("factorized_leaf=true needs feats_in (and feats_y with targets) in every batch; the "
                             "feature bundles live there, not in the action sequence")
        phi_table = self._phi_table(phi_plan)
        phi_feats = None
        if phi_table is not None and phi_top is not None:
            phi_feats = phi_table[phi_top.clamp(min=0)] * (phi_top >= 0).unsqueeze(-1).to(phi_table.dtype)
        h = self._hidden(x, cond, phi_feats, feats_in if cfg.factorized_leaf else None)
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
        # feature bundles (factorized leaves): one more choice at each lemma-completing target, weighted
        # like the FEATS positions it replaces (the mean runs over actions + bundles)
        nats_feats, n_feats = zero, torch.zeros((), dtype=torch.long, device=x.device)
        if cfg.factorized_leaf:
            sel_f = feats_y >= 0
            if not bool((sel_f == (self.completes_lemma(y) & has_t)).all()):
                raise ValueError("feature bundles must sit exactly on the lemma-completing targets")
            if sel_f.any():
                fl = self.feats_logits(h[sel_f], y[sel_f]).float()
                nats_feats = F.cross_entropy(fl, feats_y[sel_f], reduction="sum")
                n_feats = sel_f.sum()
        loss_action = (nats_action + nats_feats) / (n_action + n_feats).clamp(min=1)
        # externalization code length: one order bit per vertex created by REDUCE / IM
        nats_ext, n_ext, loss_ext = zero, torch.zeros((), dtype=torch.long, device=x.device), zero
        if ext_targets is not None:
            sel = ext_targets >= 0
            if sel.any():
                el = self.ext_head(h[sel]).float()
                nats_ext = F.cross_entropy(el, ext_targets[sel], reduction="sum")
                n_ext = sel.sum()
                loss_ext = nats_ext / n_ext
        # φ bracketing margin + all-depth interior-chamber telemetry
        loss_phi, phi_sep, phi_int, phi_int_deep = zero, zero, zero, zero
        if phi_table is not None and phi_plan.rot_triples.numel():
            tri = phi_plan.rot_triples
            if tri.size(0) > cfg.phi_margin_max_triples:
                tri = tri[torch.randperm(tri.size(0), device=tri.device)[:cfg.phi_margin_max_triples]]
            loss_phi, phi_sep = bracketing_margin_loss(phi_table, self.combiner, tri, cfg.phi_margin)
            if phi_plan.levels and self.combiner.kind == "renyi2":
                lvl_ints = [interior_fraction(phi_table[a_r], phi_table[b_r], self.combiner.beta).detach()
                            for a_r, b_r in phi_plan.levels if a_r.numel() > 0]
                if lvl_ints:
                    phi_int = torch.stack(lvl_ints).mean()
                    phi_int_deep = torch.stack(lvl_ints[1:]).mean() if len(lvl_ints) > 1 else lvl_ints[0]
        if cfg.joint_nll_loss:
            total_targets = (n_action + n_feats + n_ext).clamp(min=1)
            base_loss = (nats_action + nats_feats + cfg.ext_loss_weight * nats_ext) / total_targets
        else:
            base_loss = loss_action + cfg.ext_loss_weight * loss_ext
        loss = base_loss + (cfg.phi_margin_weight * loss_phi if cfg.use_phi else 0.0)
        out.update(loss=loss, loss_action=loss_action, loss_ext=loss_ext, loss_phi=loss_phi,
                   nats_action=nats_action.detach(), nats_ext=nats_ext.detach(), nats_feats=nats_feats.detach(),
                   n_action_targets=n_action, n_ext_targets=n_ext, n_feats_targets=n_feats,
                   phi_sep=phi_sep, phi_interior=phi_int, phi_interior_deep=phi_int_deep)
        return out

    # ---- sampling -------------------------------------------------------------------

    @torch.no_grad()
    def generate(self, fragments: Optional[FragmentInventory] = None, lexicon=None, max_steps: int = 512,
                 temperature: float = 1.0, top_k: Optional[int] = None, cond: Optional[int] = None,
                 novelty_penalty: float = 0.0, known_hashes: Optional[Set[int]] = None, novelty_top_k: int = 32,
                 seed: Optional[int] = None, ext_temperature: Optional[float] = None,
                 pieces: Optional[PieceTable] = None,
                 prefix_actions: Optional[Sequence[int]] = None,
                 prefix_ext: Optional[Sequence[Optional[int]]] = None,
                 prefix_feats: Optional[Sequence[int]] = None) -> GenerationResult:
        """Sample one derivation. Masks guarantee well-formedness; `novelty_penalty` lowers the
        logit of any structural action whose resulting content hash is in `known_hashes`
        (README operating mode "Generation"). Order bits are sampled at `ext_temperature`
        (default: `temperature`; 0 = most likely side), independently of the structure.
        `pieces` is the run's PieceTable when spelling uses BPE pieces (n_spell_pieces > 0). With
        factorized leaves the bundle of a lemma-completing action is sampled right after it, at `temperature`.
        Optional `prefix_actions` (with optional `prefix_ext` / `prefix_feats`) seeds the discourse
        context with one or more prompt statements before sampling continuations."""
        was_training = self.training
        self.eval()
        cfg, layout = self.cfg, self.layout
        device = self.wte.weight.device
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)
        state = TransitionState(self.acfg, layout, fragments=fragments, lexicon=lexicon, class_valid=self.class_valid.cpu(),
                                pieces=pieces)
        tokens: List[int] = [layout.BOS]
        feats_hist: List[int] = [-1]                 # bundle carried by each token (factorized leaves)
        phis: List[Optional[torch.Tensor]] = [None]
        cache: Dict[int, torch.Tensor] = {}
        cond_t = torch.tensor([cond], device=device) if (cond is not None and self.cond_emb is not None) else None
        temp = max(float(temperature), 1e-6)
        ext_temp = temperature if ext_temperature is None else ext_temperature

        def last_hidden() -> torch.Tensor:
            x = torch.tensor([tokens[-cfg.block_size:]], device=device)
            feats = None
            if cfg.use_phi:
                window = phis[-cfg.block_size:]
                feats = torch.stack([p if p is not None else torch.zeros(cfg.phi_dim, device=device) for p in window])[None]
            f_in = torch.tensor([feats_hist[-cfg.block_size:]], device=device) if cfg.factorized_leaf else None
            return self._hidden(x, cond_t, feats, f_in)[0, -1]

        # Teacher-force optional prompt prefix before sampling
        if prefix_actions:
            p_ext = list(prefix_ext) if prefix_ext is not None else [None] * len(prefix_actions)
            p_feats = list(prefix_feats) if prefix_feats is not None else [-1] * len(prefix_actions)
            for idx_p, a_p in enumerate(prefix_actions):
                if state.done:
                    break
                f_p = int(p_feats[idx_p]) if idx_p < len(p_feats) else -1
                e_p = p_ext[idx_p] if idx_p < len(p_ext) else None
                tokens.append(int(a_p))
                feats_hist.append(f_p)

                def _pf_after(top: Optional[SO]) -> None:
                    phis.append(
                        compose_so(top, self.lexical, self.combiner, cache, cfg.n_lemma_actions, cfg.n_feats_actions)
                        if (cfg.use_phi and top is not None) else None
                    )

                def _pf_chooser(node, _bit=e_p) -> int:
                    return 0 if _bit is None or int(_bit) < 0 else int(_bit)

                state.apply(int(a_p), chooser=_pf_chooser, after_structure=_pf_after,
                            feats=(None if f_p < 0 else f_p))

        h = last_hidden()

        def after_structure(top: Optional[SO]) -> None:
            nonlocal h
            phis.append(compose_so(top, self.lexical, self.combiner, cache, cfg.n_lemma_actions, cfg.n_feats_actions)
                        if (cfg.use_phi and top is not None) else None)
            h = last_hidden()

        def chooser(node) -> int:
            el = self.ext_head(h).float()
            if ext_temp <= 0:
                return int(el.argmax())
            p = F.softmax(el / ext_temp, dim=-1).cpu()
            return int(torch.multinomial(p, 1, generator=gen))

        for _ in range(max_steps):
            logits = self.lm_head(h).float()
            valid = self.class_valid[state.state_id()][self.class_of_action] & self.action_enabled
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
            f: Optional[int] = None
            if cfg.factorized_leaf and bool(self.completes_lemma(torch.tensor(a))):
                fl = self.feats_logits(h[None], torch.tensor([a], device=device))[0].float() / temp
                f = int(torch.multinomial(F.softmax(fl, dim=-1).cpu(), 1, generator=gen))
            tokens.append(a)
            feats_hist.append(-1 if f is None else f)
            state.apply(a, chooser=chooser, after_structure=after_structure, feats=f)
            if state.done:
                break
        if was_training:
            self.train()
        return GenerationResult(
            actions=tokens[1:], workspace=list(state.stack),
            yields=[[state.tokens[i] for i in o] for o in state.orders], ended=state.done,
            statements=[list(s) for s in state.statements],
            statement_yields=[[[state.tokens[i] for i in o] for o in orders] for orders in state.statement_orders],
            feats=feats_hist[1:])


def bits_per_char(nats_total: float, n_chars: int) -> float:
    """Code length in bits per character of the source text (Phase 2 gate currency)."""
    return nats_total / math.log(2) / max(1, n_chars)
