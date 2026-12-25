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
# core/phi.py — lexical functions and the Merge combiner φ (README §3.F; speculative, removable)

"""Lexical wavelets over SO_0 and the thermodynamic-semiring Merge combiner.

Marcolli–Berwick, *Encoding syntactic objects and Merge operations in function
spaces* (2025, arXiv:2507.13501): φ: SO_0 → F assigns each lexical item a function
(here: D samples synthesized from a Haar-wavelet coefficient table), extended to all
syntactic objects pointwise by

    φ({a, b}) = φ(a) ⊕_{S,β} φ(b),
    x ⊕_{S,β} y = min_{p ∈ [0,1]} { p·x + (1 − p)·y − β⁻¹·S(p) }        (their eq. 3.2)

The operation is associative iff S is the Shannon entropy (then it is the soft-min /
log-sum-exp). With the second Rényi entropy S = Ry₂(p) = −log(p² + (1 − p)²) it is a
commutative, non-associative magma operation, so different bracketings of the same
leaves get different images — the property a composition input for Merge needs.

Closed form for Ry₂ (f(p) is convex on [0, 1], so the stationary point is the minimum):

    d = |x − y|,  c = 1/β,  u = 2c − d
    d < 2c :  p* = u / (u + sqrt(u·(2c + d)))                 (interior, p* ∈ (0, 1/2])
              x ⊕ y = min(x, y) + p*·d + c·log(p*² + (1 − p*)²)
    d ≥ 2c :  x ⊕ y = min(x, y)                               (boundary chamber)

The wall |x − y| = 2/β separates the smooth chamber from the tropical one, where ⊕
degenerates to min — associative, hence bracketing-blind. Near d = 0,

    x ⊕ y = (x + y)/2 − (ln 2)/β − β·(x − y)²/16 + O(β³ d⁴),

so the bracketing signal is second order in the leaf difference and scales with β
(README §3.F: "≈ β·Δ²"). Everything here runs in fp32 regardless of autocast.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .merge import SO

INV_SQRT2 = 1.0 / math.sqrt(2.0)


# ==============================================================================
# 1. THERMODYNAMIC SEMIRING ADDITIONS (elementwise, fused per tree level)
# ==============================================================================

def renyi2_add(x: torch.Tensor, y: torch.Tensor, beta, eps: float = 1e-12, centered: bool = True) -> torch.Tensor:
    """x ⊕_{Ry₂,β} y, elementwise, exactly commutative (computed from min/max).

    When `centered=True` (default), adds +ln(2)/β across both chambers so the diagonal
    evaluates to (x + y)/2 rather than (x + y)/2 − ln(2)/β. This preserves exact C¹
    continuity across |x − y| = 2/β, exact commutativity, and the full non-associative
    bracketing curvature −β(x − y)²/16, while preventing multi-level trees from sliding
    downhill into the associative tropical boundary min(x, y).
    """
    c = 1.0 / beta
    lo = torch.minimum(x, y)
    hi = torch.maximum(x, y)
    d = hi - lo
    two_c = 2.0 * c
    u = (two_c - d).clamp_min(0.0)
    s = torch.sqrt((u * (two_c + d)).clamp_min(eps))
    p = u / (u + s)
    val = lo + p * d + c * torch.log(p * p + (1.0 - p) * (1.0 - p))
    out = torch.where(d < two_c, val, lo)
    if centered:
        out = out + c * math.log(2.0)
    return out


def shannon_add(x: torch.Tensor, y: torch.Tensor, beta) -> torch.Tensor:
    """x ⊕_{Sh,β} y = −β⁻¹ log(e^{−βx} + e^{−βy}): the associative (bracketing-blind) control."""
    c = 1.0 / beta
    return -c * torch.logsumexp(torch.stack([-x / c, -y / c], dim=0), dim=0)


def interior_fraction(x: torch.Tensor, y: torch.Tensor, beta) -> torch.Tensor:
    """Fraction of coordinates inside the smooth chamber |x − y| < 2/β (margin monitoring)."""
    return ((x - y).abs() < 2.0 / beta).float().mean()


# ==============================================================================
# 2. HAAR SYNTHESIS / ANALYSIS (lexical wavelets)
# ==============================================================================

def _check_pow2(D: int) -> None:
    if D < 1 or (D & (D - 1)):
        raise ValueError(f"phi_dim must be a power of two, got {D}")


def haar_synthesis(coef: torch.Tensor) -> torch.Tensor:
    """Orthonormal inverse Haar transform. Coefficient layout: [a | d₀(1) | d₁(2) | d₂(4) | ...], coarse → fine."""
    D = coef.shape[-1]
    _check_pow2(D)
    x = coef[..., :1]
    n = 1
    while n < D:
        det = coef[..., n:2 * n]
        even = (x + det) * INV_SQRT2
        odd = (x - det) * INV_SQRT2
        x = torch.stack([even, odd], dim=-1).reshape(*coef.shape[:-1], 2 * n)
        n *= 2
    return x


def haar_analysis(samples: torch.Tensor) -> torch.Tensor:
    """Orthonormal forward Haar transform (inverse of `haar_synthesis`)."""
    D = samples.shape[-1]
    _check_pow2(D)
    x = samples
    dets: List[torch.Tensor] = []
    n = D
    while n > 1:
        pair = x.reshape(*x.shape[:-1], n // 2, 2)
        dets.append((pair[..., 0] - pair[..., 1]) * INV_SQRT2)
        x = (pair[..., 0] + pair[..., 1]) * INV_SQRT2
        n //= 2
    return torch.cat([x] + dets[::-1], dim=-1)


def scale_band_energy(vec: torch.Tensor) -> torch.Tensor:
    """Energy per wavelet scale band, coarse → fine: shape [..., log2(D) + 1].

    Applied to φ(T₁) − φ(T₂) this measures how much bracketing separation each scale
    carries (README Phase 3: decides whether coarse-to-fine retrieval is worth building).
    """
    coef = haar_analysis(vec)
    D = coef.shape[-1]
    bands = [coef[..., :1].pow(2).sum(-1)]
    n = 1
    while n < D:
        bands.append(coef[..., n:2 * n].pow(2).sum(-1))
        n *= 2
    return torch.stack(bands, dim=-1)


# ==============================================================================
# 3. MODULES
# ==============================================================================

class LexicalWavelets(nn.Module):
    """φ on SO_0: per-lemma and per-feature-bundle Haar coefficient tables, synthesized to D samples.

    Row n_lemma_rows − 1 is the shared row for rare lemmas (those outside the action
    vocabulary). `shuffle_assignment` installs a random lemma → function permutation,
    the shuffled-assignment control of README Phase 3.
    """

    def __init__(self, n_lemma_rows: int, n_feats_rows: int, dim: int, init_std: float = 1.0):
        super().__init__()
        _check_pow2(dim)
        self.dim = dim
        self.lemma_coef = nn.Parameter(torch.randn(n_lemma_rows, dim) * init_std)
        self.feats_coef = nn.Parameter(torch.randn(n_feats_rows, dim) * (0.1 * init_std))
        self.register_buffer("lemma_perm", torch.arange(n_lemma_rows), persistent=True)

    def shuffle_assignment(self, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        self.lemma_perm.copy_(torch.randperm(self.lemma_perm.numel(), generator=g).to(self.lemma_perm.device))

    def forward(self, lemma_rows: torch.Tensor, feats_rows: torch.Tensor) -> torch.Tensor:
        coef = self.lemma_coef[self.lemma_perm[lemma_rows]] + self.feats_coef[feats_rows]
        return haar_synthesis(coef.float())


class MergeCombiner(nn.Module):
    """Binary composition Γ with φ(M(T, T')) = Γ(φ(T), φ(T')).

    kind = "renyi2"   x ⊕_{Ry₂,β} y          commutative, non-associative (the hypothesis)
           "shannon"  x ⊕_{Sh,β} y           commutative, associative (control)
           "learned"  gelu(W(x + y))         commutative, learned (control; README's σ(W(x+y)))
    """

    KINDS = ("renyi2", "shannon", "learned")

    def __init__(self, kind: str = "renyi2", dim: Optional[int] = None, beta: float = 1.0,
                 learn_beta: bool = False, centered: bool = True):
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(f"combiner kind {kind!r} not in {self.KINDS}")
        self.kind = kind
        self.centered = bool(centered)
        log_beta = torch.tensor(math.log(beta), dtype=torch.float32)
        if learn_beta:
            self.log_beta = nn.Parameter(log_beta)
        else:
            self.register_buffer("log_beta", log_beta, persistent=True)
        if kind == "learned":
            if dim is None:
                raise ValueError("learned combiner needs dim")
            self.lin = nn.Linear(dim, dim)

    @property
    def beta(self) -> torch.Tensor:
        return self.log_beta.exp()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.float()
        y = y.float()
        if self.kind == "renyi2":
            return renyi2_add(x, y, self.beta, centered=self.centered)
        if self.kind == "shannon":
            return shannon_add(x, y, self.beta)
        return F.gelu(self.lin(x + y))


# ==============================================================================
# 4. LEVEL-WISE COMPOSITION PLANS
# ==============================================================================

@dataclass
class CompositionPlan:
    """All distinct constituents of a batch, deduplicated by decorated hash, ordered leaves
    first and then by height, so each level is one fused elementwise combiner call.

    rot_triples rows (v, a, b, c) mark nodes v = {a, {b, c}}; the alternative bracketing
    {{a, b}, c} is the contrast for the bracketing margin loss.
    """

    leaf_lemma: torch.Tensor
    leaf_feats: torch.Tensor
    levels: List[Tuple[torch.Tensor, torch.Tensor]]
    rot_triples: torch.Tensor
    n_rows: int
    rows: Dict[int, int] = field(default_factory=dict, repr=False)

    def to(self, device) -> "CompositionPlan":
        return CompositionPlan(
            self.leaf_lemma.to(device), self.leaf_feats.to(device),
            [(a.to(device), b.to(device)) for a, b in self.levels],
            self.rot_triples.to(device), self.n_rows, self.rows,
        )

    @staticmethod
    def build(sos: Iterable[SO], n_lemma_actions: int, n_feats_actions: int) -> "CompositionPlan":
        seen: Dict[int, SO] = {}
        for root in sos:
            stack = [root]
            while stack:
                s = stack.pop()
                if s.dhash in seen:
                    continue
                if s.is_hole:
                    raise ValueError("holes cannot be composed; fill the context first")
                seen[s.dhash] = s
                if not s.is_leaf:
                    stack.append(s.left)
                    stack.append(s.right)
        leaf_list = [s for s in seen.values() if s.is_leaf]
        internal = sorted((s for s in seen.values() if not s.is_leaf), key=lambda s: s.depth)
        rows: Dict[int, int] = {}
        for i, l in enumerate(leaf_list):
            rows[l.dhash] = i
        leaf_lemma = torch.tensor([min(l.lemma, n_lemma_actions) for l in leaf_list], dtype=torch.long)
        leaf_feats = torch.tensor([l.feats if l.feats < n_feats_actions else 0 for l in leaf_list], dtype=torch.long)
        levels: List[Tuple[torch.Tensor, torch.Tensor]] = []
        next_row = len(leaf_list)
        i = 0
        while i < len(internal):
            d = internal[i].depth
            j = i
            while j < len(internal) and internal[j].depth == d:
                j += 1
            group = internal[i:j]
            a_rows = torch.tensor([rows[n.left.dhash] for n in group], dtype=torch.long)
            b_rows = torch.tensor([rows[n.right.dhash] for n in group], dtype=torch.long)
            for k, n in enumerate(group):
                rows[n.dhash] = next_row + k
            next_row += len(group)
            levels.append((a_rows, b_rows))
            i = j
        triples = []
        for n in internal:
            w = n.right if not n.right.is_leaf else (n.left if not n.left.is_leaf else None)
            if w is None:
                continue
            a = n.left if w is n.right else n.right
            triples.append((rows[n.dhash], rows[a.dhash], rows[w.left.dhash], rows[w.right.dhash]))
        rot = torch.tensor(triples, dtype=torch.long) if triples else torch.zeros((0, 4), dtype=torch.long)
        return CompositionPlan(leaf_lemma, leaf_feats, levels, rot, next_row, rows)


class ConstituentTable:
    """Corpus-wide hash-consed constituents as flat integer columns (README §3.B), so a trainer
    keeps one int32 id per action instead of trees. Interning is by decorated hash, as in
    `CompositionPlan.build`; `plan(ids)` builds the same plan (rows leaves first, then by height)
    for the closure of the ids, without touching any tree object."""

    def __init__(self):
        self.index: Optional[Dict[int, int]] = {}
        self._cols: Optional[Tuple[List[int], ...]] = ([], [], [], [], [])   # lemma, feats, left, right, height
        self._frozen: Optional[Tuple[np.ndarray, ...]] = None

    def __len__(self) -> int:
        return len(self.index) if self.index is not None else len(self._frozen[0])

    def freeze(self) -> None:
        """Columns → numpy, and drop the hash index and Python lists (gigabytes on a corpus): no more
        interning after this, only `plan`."""
        if self._frozen is None:
            lemma, feats, left, right, height = (np.asarray(c, dtype=np.int64) for c in self._cols)
            # scratch columns reused across calls (reset after each), so a batch costs O(its closure)
            self._frozen = (lemma, feats, left, right, height, np.zeros(len(lemma), dtype=bool), np.full(len(lemma), -1, dtype=np.int64))
            self.index, self._cols = None, None

    def intern(self, so: SO) -> int:
        if self.index is None:
            raise RuntimeError("ConstituentTable is frozen: intern every sequence before the first plan()")
        i = self.index.get(so.dhash)
        if i is not None:
            return i
        if so.is_hole:
            raise ValueError("holes cannot be composed; fill the context first")
        row = (so.lemma, so.feats, -1, -1, 0) if so.is_leaf else (-1, -1, self.intern(so.left), self.intern(so.right), so.depth)
        i = len(self.index)
        for col, v in zip(self._cols, row):
            col.append(v)
        self.index[so.dhash] = i
        return i

    def plan(self, ids: np.ndarray, n_lemma_actions: int, n_feats_actions: int) -> Tuple[CompositionPlan, np.ndarray]:
        """Plan of every constituent reachable from `ids` (−1 entries ignored), and the plan row
        of each entry of `ids` (−1 where the id is −1)."""
        self.freeze()
        lemma, feats, left, right, height, mark, local = self._frozen
        frontier = np.unique(ids[ids >= 0])
        while frontier.size:
            mark[frontier] = True
            inner = frontier[left[frontier] >= 0]
            kids = np.unique(np.concatenate([left[inner], right[inner]]))
            frontier = kids[~mark[kids]]
        sel = np.flatnonzero(mark)
        mark[sel] = False
        sel = sel[np.argsort(height[sel], kind="stable")]
        local[sel] = np.arange(sel.size)
        n_leaf = int((height[sel] == 0).sum())
        leaves, inner = sel[:n_leaf], sel[n_leaf:]
        leaf_lemma = torch.from_numpy(np.minimum(lemma[leaves], n_lemma_actions))
        leaf_feats = torch.from_numpy(np.where(feats[leaves] < n_feats_actions, feats[leaves], 0))
        levels = [(torch.from_numpy(local[left[g]]), torch.from_numpy(local[right[g]]))
                  for g in np.split(inner, np.flatnonzero(np.diff(height[inner])) + 1) if g.size]
        # rotation triples v = {a, w}, w = {b, c} internal (right child preferred, as in CompositionPlan.build)
        r_int = left[right[inner]] >= 0
        l_int = left[left[inner]] >= 0
        has = r_int | l_int
        w = np.where(r_int, right[inner], left[inner])[has]
        a = np.where(r_int, left[inner], right[inner])[has]
        rot = (torch.from_numpy(np.stack([local[inner[has]], local[a], local[left[w]], local[right[w]]], axis=1))
               if w.size else torch.zeros((0, 4), dtype=torch.long))
        rows = np.full(ids.shape, -1, dtype=np.int64)
        rows[ids >= 0] = local[ids[ids >= 0]]
        local[sel] = -1
        return CompositionPlan(leaf_lemma, leaf_feats, levels, rot, int(sel.size)), rows


def compose(plan: CompositionPlan, lexical: LexicalWavelets, combiner: MergeCombiner) -> torch.Tensor:
    """φ for every row of the plan: [n_rows, D] fp32, one fused combiner call per level."""
    table = lexical(plan.leaf_lemma, plan.leaf_feats)
    for a_rows, b_rows in plan.levels:
        table = torch.cat([table, combiner(table[a_rows], table[b_rows])], dim=0)
    return table


def compose_so(so: SO, lexical: LexicalWavelets, combiner: MergeCombiner, cache: Dict[int, torch.Tensor],
               n_lemma_actions: int, n_feats_actions: int) -> torch.Tensor:
    """φ(so) for a single syntactic object (generation path), memoized by decorated hash."""
    v = cache.get(so.dhash)
    if v is not None:
        return v
    if so.is_leaf:
        device = lexical.lemma_coef.device
        lemma = torch.tensor([min(so.lemma, n_lemma_actions)], device=device)
        feats = torch.tensor([so.feats if so.feats < n_feats_actions else 0], device=device)
        v = lexical(lemma, feats)[0]
    else:
        l = compose_so(so.left, lexical, combiner, cache, n_lemma_actions, n_feats_actions)
        r = compose_so(so.right, lexical, combiner, cache, n_lemma_actions, n_feats_actions)
        v = combiner(l[None], r[None])[0]
    cache[so.dhash] = v
    return v


def bracketing_margin_loss(table: torch.Tensor, combiner: MergeCombiner, triples: torch.Tensor,
                           margin: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Contrastive margin between φ(a ⊕ (b ⊕ c)) and φ((a ⊕ b) ⊕ c): pattern separation for
    trees differing by one bracketing. Returns (loss, mean RMS separation)."""
    if triples.numel() == 0:
        z = table.sum() * 0.0
        return z, z.detach()
    v = table[triples[:, 0]]
    a = table[triples[:, 1]]
    b = table[triples[:, 2]]
    c = table[triples[:, 3]]
    alt = combiner(combiner(a, b), c)
    sep = (v - alt).pow(2).mean(-1).clamp_min(1e-12).sqrt()
    loss = F.relu(margin - sep).mean()
    return loss, sep.mean().detach()
