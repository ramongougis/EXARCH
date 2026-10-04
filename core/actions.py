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
# core/actions.py — derivations as action sequences: vocabulary, transition system, masks, fragments

"""Linearization of Merge derivations (README §3.E).

A derivation is a walk on the Merge graph of Marcolli–Skigin: states are workspaces,
edges are Merge operations. The model E parameterizes a context-dependent transition
kernel on that graph; this module fixes the discrete side:

Action classes (one softmax over all of them, valid-action masks keep outputs well formed)

    LEMMA(i)    start a lexical item with lemma rank i (< n_lemma_actions)
    UNK_LEMMA   start a rare lexical item, spelled out as BYTE(b)... BYTE_END (UTF-8)
    FEATS(j)    finish the lexical item with feature bundle j → push leaf (SO_0)
    REDUCE      External Merge of the two topmost components; the lower one is the head
    IM(k)       Internal Merge on the top component with its k-th movable term (proper
                descendants of the root's children, most recently built first:
                core.merge.recent_movable_terms; moving a root child is a content no-op),
                head = remainder. With im_movement the linearizer derives crossing dependents
                this way (core.merge.plan_movement); otherwise IM appears only in samples
    FRAG(f)     push ordered fragment f (a stored subtree T_v with its planar embedding)
    CTX(c)      wrap the top component in ordered context c (a stored T/^c T_v with its
                planar embedding, the hole included)
    NEXT        close the completed statement and start the next one of the same story; the
                workspace resets, the preceding actions stay as discourse context
    END         stop (NEXT and END are valid exactly when a statement is complete: with
                require_single_tree, when one component remains)

Head-first linearization makes the head function implicit: in every REDUCE the head is
the element pushed earlier, so no head bit is spent.

Externalization (README §3.E; MCB §1.12–1.13, §3.4) is a planar embedding of the Merge tree:
one bit per internal vertex, placing the dependent's block before or after the head's block.
REDUCE and IM create one vertex each, and the model's externalization head predicts its bit.
Fragments are stored ORDERED (planar), so FRAG/CTX carry their own bits and need no decision —
the locality of word order that Marcolli–Skigin assume ("σ_L determined on small accessible and
quotient terms"). Vertices whose surface order interleaves the two blocks are residue (bit −1).

Masks are tensors: `class_of_action` [V] and `class_valid` [n_states, n_classes]; the
per-token mask is one gather, no per-step Python (README §3.E).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .merge import (
    DEP_AFTER, DEP_BEFORE, SO, Leaf, Node, accessible_terms, internal_postorder, leaf_spans, leaves,
    n_movable, order_bit, order_bit_excluding, pair_hash, plan_movement, planar_bits, planar_key, quotient_contraction,
    quotient_deletion, recent_movable_terms, so_from_json, so_to_json, substitute, subtree_at,
)
from .phi import CompositionPlan, ConstituentTable

MODE_TREE, MODE_FEATS, MODE_SPELL = 0, 1, 2


@dataclass
class ActionSpaceConfig:
    n_lemma_actions: int = 32768
    n_feats_actions: int = 1024
    n_closed_fragments: int = 8192
    n_context_fragments: int = 8192
    max_internal_merge_index: int = 8     # K: IM(1..K)
    max_stack_depth: int = 64             # Dmax: workspace components held at once
    max_spell_bytes: int = 32             # Lmax: UTF-8 bytes of a spelled-out lemma
    allow_internal_merge: bool = True
    require_single_tree: bool = True      # END only with one component (False: forests)
    max_nodes_per_action: int = 8         # J_max: internal nodes a fragment may create
    n_spell_pieces: int = 0               # BPE merges on top of the 256 bytes for spelling (README §3.E subword path)
    max_copy: int = 0                     # COPY(1..max_copy): reuse a recently spelled lemma of the same piece
    factorized_leaf: bool = False         # the lemma-completing action also predicts the feature bundle (no FEATS step)
    im_movement: bool = False             # derive crossing dependents in base position + IM (else their order is residue)


# ==============================================================================
# 1. SPELLING PIECES AND ACTION LAYOUT
# ==============================================================================

class PieceTable:
    """Byte-level BPE for spelling lemmas outside the lemma cap. Piece ids 0–255 are single bytes,
    256 + r is the r-th merge, so every byte string stays spellable; `encode` applies merges by rank
    (deterministic), `piece_bytes[p]` is the bytes piece p stands for."""

    def __init__(self, merges: Sequence[Tuple[int, int]]):
        self.merges = [tuple(m) for m in merges]
        self.rank = {m: r for r, m in enumerate(self.merges)}
        self.piece_bytes: List[bytes] = [bytes([b]) for b in range(256)]
        for a, b in self.merges:
            self.piece_bytes.append(self.piece_bytes[a] + self.piece_bytes[b])
        self._cache: Dict[bytes, List[int]] = {}

    def __len__(self) -> int:
        return len(self.piece_bytes)

    @classmethod
    def train(cls, words: Iterable[bytes], n_merges: int) -> "PieceTable":
        """Classic BPE over distinct words (each weighted once), ties broken by the smaller pair."""
        import heapq
        seqs = [list(w) for w in sorted(set(words)) if w]
        counts: Counter = Counter()
        where: Dict[Tuple[int, int], set] = {}
        for i, s in enumerate(seqs):
            for p in zip(s, s[1:]):
                counts[p] += 1
                where.setdefault(p, set()).add(i)
        heap = [(-c, p) for p, c in counts.items()]
        heapq.heapify(heap)
        merges: List[Tuple[int, int]] = []
        while heap and len(merges) < n_merges:
            c, p = heapq.heappop(heap)
            if -c != counts.get(p, 0) or c == 0:
                continue                                        # stale heap entry
            new = 256 + len(merges)
            merges.append(p)
            touched: Counter = Counter()
            for i in where.pop(p, ()):
                s, out, k = seqs[i], [], 0
                for q in zip(s, s[1:]):
                    counts[q] -= 1
                    touched[q] += 0
                while k < len(s):
                    if k + 1 < len(s) and (s[k], s[k + 1]) == p:
                        out.append(new)
                        k += 2
                    else:
                        out.append(s[k])
                        k += 1
                seqs[i] = out
                for q in zip(out, out[1:]):
                    counts[q] += 1
                    where.setdefault(q, set()).add(i)
                    touched[q] += 0
            counts.pop(p, None)
            for q in touched:
                if counts.get(q, 0) > 0:
                    heapq.heappush(heap, (-counts[q], q))
        return cls(merges)

    def encode(self, b: bytes) -> List[int]:
        out = self._cache.get(b)
        if out is None:
            out = list(b)
            while len(out) > 1:
                best = min(((self.rank.get(q, len(self.rank)), k) for k, q in enumerate(zip(out, out[1:]))), default=None)
                if best is None or best[0] == len(self.rank):
                    break
                k = best[1]
                out[k:k + 2] = [256 + best[0]]
            self._cache[b] = out
        return list(out)

    def save(self, path: Union[str, Path]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"merges": self.merges}, fh)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "PieceTable":
        with open(path, encoding="utf-8") as fh:
            return cls([tuple(m) for m in json.load(fh)["merges"]])


class ActionLayout:
    """Integer layout of the action vocabulary and the class of every action."""

    PAD, BOS, END, REDUCE, UNK_LEMMA, BYTE_END, NEXT, IM_BASE = 0, 1, 2, 3, 4, 5, 6, 7
    C_PAD, C_BOS, C_END, C_REDUCE, C_UNK, C_BYTE_END, C_LEMMA, C_FEATS, C_BYTE, C_FRAG, C_CTX, C_NEXT = range(12)
    C_IM_BASE = 12

    def __init__(self, cfg: ActionSpaceConfig):
        self.cfg = cfg
        self.K = cfg.max_internal_merge_index
        self.LEMMA_BASE = self.IM_BASE + self.K
        self.FEATS_BASE = self.LEMMA_BASE + cfg.n_lemma_actions
        self.BYTE_BASE = self.FEATS_BASE + cfg.n_feats_actions
        self.FRAG_BASE = self.BYTE_BASE + 256 + cfg.n_spell_pieces      # BYTE(p): bytes, then BPE pieces
        self.CTX_BASE = self.FRAG_BASE + cfg.n_closed_fragments
        self.COPY_BASE = self.CTX_BASE + cfg.n_context_fragments
        self.vocab_size = self.COPY_BASE + cfg.max_copy
        self.C_COPY_BASE = self.C_IM_BASE + self.K
        self.n_classes = self.C_COPY_BASE + cfg.max_copy

    def im(self, k: int) -> int:
        if not 1 <= k <= self.K:
            raise ValueError(f"IM index {k} outside 1..{self.K}")
        return self.IM_BASE + k - 1

    def lemma(self, i: int) -> int:
        return self.LEMMA_BASE + i

    def feats(self, j: int) -> int:
        return self.FEATS_BASE + j

    def byte(self, b: int) -> int:
        return self.BYTE_BASE + b

    def frag(self, f: int) -> int:
        return self.FRAG_BASE + f

    def ctx(self, c: int) -> int:
        return self.CTX_BASE + c

    def copy(self, j: int) -> int:
        if not 1 <= j <= self.cfg.max_copy:
            raise ValueError(f"COPY index {j} outside 1..{self.cfg.max_copy}")
        return self.COPY_BASE + j - 1

    def kind(self, a: int) -> Tuple[str, int]:
        if a == self.PAD:
            return "PAD", 0
        if a == self.BOS:
            return "BOS", 0
        if a == self.END:
            return "END", 0
        if a == self.REDUCE:
            return "REDUCE", 0
        if a == self.UNK_LEMMA:
            return "UNK", 0
        if a == self.BYTE_END:
            return "BYTE_END", 0
        if a == self.NEXT:
            return "NEXT", 0
        if a < self.LEMMA_BASE:
            return "IM", a - self.IM_BASE + 1
        if a < self.FEATS_BASE:
            return "LEMMA", a - self.LEMMA_BASE
        if a < self.BYTE_BASE:
            return "FEATS", a - self.FEATS_BASE
        if a < self.FRAG_BASE:
            return "BYTE", a - self.BYTE_BASE
        if a < self.CTX_BASE:
            return "FRAG", a - self.FRAG_BASE
        if a < self.COPY_BASE:
            return "CTX", a - self.CTX_BASE
        if a < self.vocab_size:
            return "COPY", a - self.COPY_BASE + 1
        raise ValueError(f"action {a} outside vocabulary of size {self.vocab_size}")

    _CLASS_OF_KIND = {
        "PAD": C_PAD, "BOS": C_BOS, "END": C_END, "REDUCE": C_REDUCE, "UNK": C_UNK, "BYTE_END": C_BYTE_END,
        "LEMMA": C_LEMMA, "FEATS": C_FEATS, "BYTE": C_BYTE, "FRAG": C_FRAG, "CTX": C_CTX, "NEXT": C_NEXT,
    }

    def class_of(self, a: int) -> int:
        kind, arg = self.kind(a)
        if kind == "IM":
            return self.C_IM_BASE + arg - 1
        if kind == "COPY":
            return self.C_COPY_BASE + arg - 1
        return self._CLASS_OF_KIND[kind]

    def class_of_action_tensor(self) -> torch.Tensor:
        return torch.tensor([self.class_of(a) for a in range(self.vocab_size)], dtype=torch.long)

    def describe(self, a: int, lexicon=None) -> str:
        kind, arg = self.kind(a)
        if kind == "LEMMA" and lexicon is not None:
            return f"LEMMA({lexicon.lemma_string(arg)})"
        if kind == "FEATS" and lexicon is not None:
            return f"FEATS({lexicon.feats_string(arg)})"
        if kind == "BYTE":
            return f"BYTE({bytes([arg])!r})" if arg < 256 else f"PIECE({arg})"
        return kind if kind in ("PAD", "BOS", "END", "REDUCE", "UNK", "BYTE_END", "NEXT") else f"{kind}({arg})"


# ==============================================================================
# 2. STATE ENCODING AND MASK TABLE
# ==============================================================================

def n_tree_states(cfg: ActionSpaceConfig) -> int:
    return (cfg.max_stack_depth + 1) * (cfg.max_internal_merge_index + 1) * (cfg.max_copy + 1)


def n_states(cfg: ActionSpaceConfig) -> int:
    return n_tree_states(cfg) + 1 + (cfg.max_spell_bytes + 1)


def encode_state(cfg: ActionSpaceConfig, mode: int, depth: int, acc_top: int, spell_len: int, copy_avail: int = 0) -> int:
    """Tree states are (depth, movable terms of the top, copy-cache entries); with max_copy = 0 the
    ids are exactly those of the copy-less layout."""
    K, C = cfg.max_internal_merge_index, cfg.max_copy
    if mode == MODE_TREE:
        return (min(depth, cfg.max_stack_depth) * (K + 1) + min(acc_top, K)) * (C + 1) + min(copy_avail, C)
    if mode == MODE_FEATS:
        return n_tree_states(cfg)
    return n_tree_states(cfg) + 1 + min(spell_len, cfg.max_spell_bytes)


_VALID_ROWS_CACHE: Dict[tuple, List[List[bool]]] = {}


def _valid_table_key(cfg: ActionSpaceConfig, layout: ActionLayout) -> tuple:
    return (cfg.max_stack_depth, cfg.max_internal_merge_index, cfg.max_spell_bytes, cfg.allow_internal_merge,
            cfg.require_single_tree, cfg.n_closed_fragments > 0, cfg.n_context_fragments > 0, cfg.max_copy, layout.n_classes)


def build_class_valid_rows(cfg: ActionSpaceConfig, layout: ActionLayout) -> List[List[bool]]:
    """[n_states][n_classes] bool rows: which action classes are valid in which state. Cached per
    action-space shape (the table was 74% of linearization time when rebuilt per story)."""
    key = _valid_table_key(cfg, layout)
    rows = _VALID_ROWS_CACHE.get(key)
    if rows is not None:
        return rows
    L = layout
    K = cfg.max_internal_merge_index
    rows = [[False] * L.n_classes for _ in range(n_states(cfg))]
    for depth in range(cfg.max_stack_depth + 1):
        for acc in range(K + 1):
            for avail in range(cfg.max_copy + 1):
                r = rows[encode_state(cfg, MODE_TREE, depth, acc, 0, avail)]
                can_push = depth < cfg.max_stack_depth
                r[L.C_LEMMA] = can_push
                r[L.C_UNK] = can_push
                r[L.C_FRAG] = can_push and cfg.n_closed_fragments > 0
                r[L.C_REDUCE] = depth >= 2
                r[L.C_CTX] = depth >= 1 and cfg.n_context_fragments > 0
                closes = (depth == 1) if cfg.require_single_tree else (depth >= 1)
                r[L.C_END] = closes
                r[L.C_NEXT] = closes
                if cfg.allow_internal_merge and depth >= 1:
                    for k in range(1, K + 1):
                        r[L.C_IM_BASE + k - 1] = k <= acc
                for j in range(1, cfg.max_copy + 1):
                    r[L.C_COPY_BASE + j - 1] = can_push and j <= avail
    rows[encode_state(cfg, MODE_FEATS, 0, 0, 0)][L.C_FEATS] = True
    for ln in range(cfg.max_spell_bytes + 1):
        r = rows[encode_state(cfg, MODE_SPELL, 0, 0, ln)]
        r[L.C_BYTE] = ln < cfg.max_spell_bytes
        r[L.C_BYTE_END] = ln >= 1
    _VALID_ROWS_CACHE[key] = rows
    return rows


def build_class_valid_table(cfg: ActionSpaceConfig, layout: ActionLayout) -> torch.Tensor:
    """[n_states, n_classes] bool tensor of `build_class_valid_rows` (a fresh tensor each call)."""
    return torch.tensor(build_class_valid_rows(cfg, layout), dtype=torch.bool)


# ==============================================================================
# 3. FRAGMENT INVENTORY (capped DOP extraction over ORDERED fragments; README §3.B)
# ==============================================================================

Planar = Tuple[SO, Tuple[int, ...]]   # (fragment template, order bits in head-first post-order)


class _ExactCounter:
    """Exact fragment counting: every distinct key keeps its count and one representative."""

    def __init__(self):
        self.counts: Counter = Counter()
        self.objs: Dict[int, Planar] = {}

    def add(self, key: int, item: Planar, min_count: int) -> None:
        self.counts[key] += 1
        self.objs.setdefault(key, item)

    def frequent(self, min_count: int):
        return [(h, c) for h, c in self.counts.items() if c >= min_count]

    def obj(self, key: int) -> Planar:
        return self.objs[key]


class _SketchCounter:
    """Two-row count-min sketch over 128-bit keys (rows indexed by disjoint bit ranges of the xxh3
    hash); a representative is kept only once its estimate reaches min_count. Deterministic."""

    def __init__(self, bits: int):
        self.bits = bits
        self.mask = (1 << bits) - 1
        self.rows = (np.zeros(1 << bits, dtype=np.uint32), np.zeros(1 << bits, dtype=np.uint32))
        self.objs: Dict[int, Planar] = {}

    def _idx(self, key: int) -> Tuple[int, int]:
        return key & self.mask, (key >> 64) & self.mask

    def add(self, key: int, item: Planar, min_count: int) -> None:
        i, j = self._idx(key)
        r0, r1 = self.rows
        r0[i] += 1
        r1[j] += 1
        if key not in self.objs and min(int(r0[i]), int(r1[j])) >= min_count:
            self.objs[key] = item

    def estimate(self, key: int) -> int:
        i, j = self._idx(key)
        return min(int(self.rows[0][i]), int(self.rows[1][j]))

    def frequent(self, min_count: int):
        return [(h, self.estimate(h)) for h in self.objs]

    def obj(self, key: int) -> Planar:
        return self.objs[key]


class FragmentInventory:
    """Ordered closed fragments (subtrees T_v) and ordered one-hole contexts (T/^c T_v), each a
    template plus its order bits, keyed by `planar_key(decorated hash, bits)`. The same unordered
    fragment in two different word orders is two entries."""

    def __init__(self, closed: Sequence[SO] = (), contexts: Sequence[SO] = (),
                 closed_bits: Sequence[Sequence[int]] = (), context_bits: Sequence[Sequence[int]] = (),
                 closed_counts: Optional[Sequence[int]] = None, context_counts: Optional[Sequence[int]] = None):
        self.closed: List[SO] = list(closed)
        self.contexts: List[SO] = list(contexts)
        self.closed_bits: List[Tuple[int, ...]] = [tuple(b) for b in closed_bits]
        self.context_bits: List[Tuple[int, ...]] = [tuple(b) for b in context_bits]
        if len(self.closed_bits) != len(self.closed) or len(self.context_bits) != len(self.contexts):
            raise ValueError("every fragment needs its order bits")
        self.closed_counts = list(closed_counts) if closed_counts is not None else [0] * len(self.closed)
        self.context_counts = list(context_counts) if context_counts is not None else [0] * len(self.contexts)
        for f, b in zip(self.closed, self.closed_bits):
            if f.n_holes != 0 or f.n_internal < 1 or len(b) != f.n_internal:
                raise ValueError("closed fragments must be hole-free internal nodes with one bit per internal vertex")
        for c, b in zip(self.contexts, self.context_bits):
            if c.n_holes != 1 or c.n_internal < 1 or len(b) != c.n_internal:
                raise ValueError("contexts must have exactly one hole, internal nodes, and one bit per internal vertex")
        self._closed_ids = {planar_key(f.dhash, b): i for i, (f, b) in enumerate(zip(self.closed, self.closed_bits))}
        self._ctx_ids = {planar_key(c.dhash, b): i for i, (c, b) in enumerate(zip(self.contexts, self.context_bits))}
        self.max_depth = max((f.depth for f in self.closed + self.contexts), default=0)
        self._cover_cache: Dict[Tuple[int, Tuple[int, ...]], Optional[Tuple]] = {}

    def __len__(self) -> int:
        return len(self.closed) + len(self.contexts)

    @classmethod
    def build(cls, trees: Iterable[SO], max_depth: int = 3, min_count: int = 5, max_closed: int = 8192,
              max_contexts: int = 8192, max_internal: int = 8, sketch_bits: int = 0) -> "FragmentInventory":
        """Capped DOP extraction over ordered fragments: subtrees of depth ≤ max_depth and their
        one-hole contexts, keyed with their order bits, seen at least min_count times, most
        frequent first (ties by key, so the result is reproducible). Occurrences whose order is not
        a planar embedding (any bit −1) are not counted; those nodes stay compositional and residue.
        Trees must carry occurrence indices (corpus trees from `dependency_to_merge`).

        sketch_bits = 0 counts exactly (one Python object per distinct key: fine for thousands of
        sentences). sketch_bits = b counts in a two-row count-min sketch of 2^b buckets per row
        (deterministic, 8·2^b bytes per fragment kind) and materializes a fragment only when its
        estimated count reaches min_count, so memory is bounded by the number of frequent fragments;
        reported counts are then sketch estimates (upper bounds).
        With both caps 0 nothing is kept, so nothing is counted.
        """
        if max_closed <= 0 and max_contexts <= 0:
            return cls()
        counters = (_ExactCounter(), _ExactCounter()) if sketch_bits <= 0 else (_SketchCounter(sketch_bits), _SketchCounter(sketch_bits))
        closed_c, ctx_c = counters
        for root in trees:
            spans = leaf_spans(root)
            for node in internal_postorder(root):
                if node.depth > max_depth or node.n_internal > max_internal:
                    continue
                bits = planar_bits(node, spans)
                if -1 not in bits:
                    closed_c.add(planar_key(node.dhash, bits), (node, bits), min_count)
                for path, sub in accessible_terms(node):
                    ctx = quotient_contraction(node, path)
                    if not 1 <= ctx.n_internal <= max_internal:
                        continue
                    cbits = planar_bits(node, spans, exclude=sub)
                    if -1 not in cbits:
                        ctx_c.add(planar_key(ctx.dhash, cbits), (ctx, cbits), min_count)

        def select(counter, cap: int):
            items = [(h, c) for h, c in counter.frequent(min_count)]
            items.sort(key=lambda hc: (-hc[1], hc[0]))
            items = items[:cap]
            # strip occurrence indices so templates are pure content; bits carry the order
            templates = [so_from_json(so_to_json(counter.obj(h)[0])) for h, _ in items]
            return templates, [counter.obj(h)[1] for h, _ in items], [c for _, c in items]

        closed, cb, cc = select(closed_c, max_closed)
        contexts, xb, xc = select(ctx_c, max_contexts)
        return cls(closed, contexts, cb, xb, cc, xc)

    @staticmethod
    def _hole_candidates(s: SO, path: Tuple[int, ...], budget: int) -> List[Tuple[int, ...]]:
        """Paths u below `s` such that depth(s[u → □]) ≤ budget; exact, and for deep nodes it
        visits only the deep branch, so covering a long sentence costs little."""
        out: List[Tuple[int, ...]] = []
        for idx in (0, 1):
            c, other = s.child(idx), s.child(1 - idx)
            if other.depth + 1 > budget:
                continue
            out.append(path + (idx,))
            if not c.is_leaf:
                out.extend(FragmentInventory._hole_candidates(c, path + (idx,), budget - 1))
        return out

    def best_cover(self, node: SO, spans: Dict[int, Tuple[int, int]]) -> Optional[Tuple]:
        """For an occurrence-indexed corpus node: ("FRAG", f) if the node in its surface order is a
        stored ordered fragment; else the stored ordered context covering the most internal nodes
        as ("CTX", c, hole_path); else None. `spans` = leaf_spans of the node's sentence tree.
        Deterministic; memoized by (decorated hash, all order bits of the node)."""
        if node.is_leaf:
            return None
        key = (node.dhash, planar_bits(node, spans))
        if key in self._cover_cache:
            return self._cover_cache[key]
        if len(self._cover_cache) > 500_000:
            self._cover_cache.clear()
        result = None
        if node.depth <= self.max_depth and -1 not in key[1]:
            f = self._closed_ids.get(planar_key(node.dhash, key[1]))
            if f is not None:
                result = ("FRAG", f)
        if result is None and self._ctx_ids:
            best = None
            for path in self._hole_candidates(node, (), self.max_depth):
                cbits = planar_bits(node, spans, exclude=subtree_at(node, path))
                if -1 in cbits:
                    continue
                ctx = quotient_contraction(node, path)
                c = self._ctx_ids.get(planar_key(ctx.dhash, cbits))
                if c is not None and (best is None or ctx.n_internal > best[3]):
                    best = ("CTX", c, path, ctx.n_internal)
            result = best[:3] if best is not None else None
        self._cover_cache[key] = result
        return result

    def save(self, path: Union[str, Path]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({
                "closed": [so_to_json(f) for f in self.closed],
                "contexts": [so_to_json(c) for c in self.contexts],
                "closed_bits": [list(b) for b in self.closed_bits],
                "context_bits": [list(b) for b in self.context_bits],
                "closed_counts": self.closed_counts,
                "context_counts": self.context_counts,
            }, fh)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FragmentInventory":
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        if "closed_bits" not in d:
            raise ValueError(f"{path} is an unordered (pre-planarization) inventory; rebuild it")
        return cls([so_from_json(j) for j in d["closed"]], [so_from_json(j) for j in d["contexts"]],
                   d["closed_bits"], d["context_bits"], d.get("closed_counts"), d.get("context_counts"))


# ==============================================================================
# 4. TRANSITION SYSTEM
# ==============================================================================

Chooser = Callable[[Node], int]                      # node -> order bit (DEP_BEFORE / DEP_AFTER)
AfterStructure = Callable[[Optional[SO]], None]      # called once per action with the new stack top


class TransitionState:
    """Workspace-as-stack with externalization yields. Shared by linearization and generation.

    Yields are lists of leaf occurrence ids in surface order; `tokens` maps each id to
    (lemma rank, feats rank, spelled bytes or None). NEXT moves the finished statement's
    components into `statements` (one list per statement) and empties the stack; the last
    statement stays on the stack when END arrives.
    """

    def __init__(self, cfg: ActionSpaceConfig, layout: ActionLayout, fragments: Optional[FragmentInventory] = None,
                 lexicon=None, class_valid: Optional[torch.Tensor] = None, pieces: Optional[PieceTable] = None):
        self.cfg = cfg
        self.layout = layout
        self.fragments = fragments
        self.lexicon = lexicon
        self.pieces = pieces
        self.copy_cache: List[bytes] = []      # spelled lemmas of this sequence, most recent first, distinct
        if fragments is not None:
            if len(fragments.closed) > cfg.n_closed_fragments or len(fragments.contexts) > cfg.n_context_fragments:
                raise ValueError("fragment inventory exceeds the configured action space")
        self._valid = class_valid.tolist() if class_valid is not None else build_class_valid_rows(cfg, layout)
        self.stack: List[SO] = []
        self.orders: List[List[int]] = []
        self.statements: List[List[SO]] = []
        self.statement_orders: List[List[List[int]]] = []
        self.tokens: Dict[int, Tuple[int, int, Optional[bytes]]] = {}
        self.mode = MODE_TREE
        self._pending: Optional[Tuple[Optional[int], Optional[bytes]]] = None
        self._spell = bytearray()
        self.done = False
        self.n_actions = 0
        self._next_inst = 0

    # ---- inspection -----------------------------------------------------------------

    @property
    def depth(self) -> int:
        return len(self.stack)

    @property
    def top(self) -> Optional[SO]:
        return self.stack[-1] if self.stack else None

    @property
    def acc_top(self) -> int:
        """Number of movable terms of the top component (what IM(k) may index)."""
        return n_movable(self.stack[-1]) if self.stack else 0

    def state_id(self) -> int:
        return encode_state(self.cfg, self.mode, self.depth, self.acc_top, len(self._spell), len(self.copy_cache))

    def copy_index(self, spelled: bytes) -> int:
        """COPY index (1-based) of a spelled lemma in the cache, or 0 when it is not there."""
        return self.copy_cache.index(spelled) + 1 if spelled in self.copy_cache else 0

    def is_valid(self, a: int) -> bool:
        return (not self.done) and self._valid[self.state_id()][self.layout.class_of(a)]

    def would_create_hash(self, a: int) -> Optional[int]:
        """Content hash of the constituent action `a` would create (novelty control), or None."""
        kind, arg = self.layout.kind(a)
        if kind == "REDUCE":
            return pair_hash(self.stack[-2].hash, self.stack[-1].hash)
        if kind == "IM":
            T = self.stack[-1]
            path, tv = recent_movable_terms(T)[arg - 1]
            return pair_hash(quotient_deletion(T, path).hash, tv.hash)
        if kind == "FRAG":
            return self.fragments.closed[arg].hash
        if kind == "CTX":
            return substitute(self.fragments.contexts[arg], self.stack[-1]).hash
        return None

    # ---- transitions ----------------------------------------------------------------

    def _fresh_inst(self) -> int:
        i = self._next_inst
        self._next_inst += 1
        return i

    @staticmethod
    def _choose(chooser: Optional[Chooser], node: Node) -> int:
        bit = DEP_AFTER if chooser is None else int(chooser(node))
        if bit not in (DEP_BEFORE, DEP_AFTER):
            raise ValueError(f"order bit {bit} is not DEP_BEFORE/DEP_AFTER")
        return bit

    @staticmethod
    def _place(o_head: List[int], o_dep: List[int], bit: int) -> List[int]:
        return o_dep + o_head if bit == DEP_BEFORE else o_head + o_dep

    @staticmethod
    def _after(hook: Optional[AfterStructure], top: Optional[SO]) -> None:
        if hook is not None:
            hook(top)

    def apply(self, a: int, chooser: Optional[Chooser] = None, after_structure: Optional[AfterStructure] = None,
              leaf_override: Optional[Tuple[int, int, int]] = None, instance: Optional[SO] = None,
              feats: Optional[int] = None) -> List[Tuple[Node, int]]:
        """Apply one action. Returns the created internal nodes as (node, order bit).

        REDUCE and IM ask `chooser(node)` for the new vertex's order bit (default DEP_AFTER);
        FRAG and CTX take their bits from the stored ordered fragment. after_structure(top) runs
        after the structural update and before the chooser, so callers can compute φ(top) and the
        hidden state the chooser needs. leaf_override=(lemma rank, feats rank, inst) and
        instance=<corpus node> let the linearizer run the real corpus objects through the same
        machinery. With factorized leaves, the action that completes a lemma (LEMMA, BYTE_END,
        COPY) carries the feature bundle in `feats` and pushes the leaf; otherwise FEATS follows.
        """
        if self.done:
            raise RuntimeError("derivation already ended")
        if not self.is_valid(a):
            raise ValueError(f"invalid action {self.layout.describe(a)} in state (mode={self.mode}, depth={self.depth}, acc={self.acc_top}, spell={len(self._spell)})")
        kind, arg = self.layout.kind(a)
        created: List[Tuple[Node, int]] = []
        if kind == "LEMMA":
            self._pending = (arg, None)
            self._lemma_done(feats, leaf_override, after_structure)
        elif kind == "UNK":
            self._spell = bytearray()
            self.mode = MODE_SPELL
            self._after(after_structure, self.top)
        elif kind == "BYTE":
            if arg < 256:
                self._spell.append(arg)
            elif self.pieces is None:
                raise ValueError(f"piece {arg} needs the PieceTable the action space was built with")
            else:
                self._spell += self.pieces.piece_bytes[arg]
            self._after(after_structure, self.top)
        elif kind == "BYTE_END":
            self._pending = (None, bytes(self._spell))
            self._spell = bytearray()
            self._lemma_done(feats, leaf_override, after_structure)
        elif kind == "COPY":
            self._pending = (None, self.copy_cache[arg - 1])
            self._lemma_done(feats, leaf_override, after_structure)
        elif kind == "FEATS":
            self._push_leaf(arg, leaf_override, after_structure)
        elif kind == "REDUCE":
            X, oX = self.stack.pop(), self.orders.pop()
            H, oH = self.stack.pop(), self.orders.pop()
            node = Node(H, X)
            self.stack.append(node)
            self.orders.append(oH)
            self._after(after_structure, node)
            bit = self._choose(chooser, node)
            self.orders[-1] = self._place(oH, oX, bit)
            created = [(node, bit)]
        elif kind == "IM":
            T, oT = self.stack.pop(), self.orders.pop()
            path, tv = recent_movable_terms(T)[arg - 1]
            node = Node(quotient_deletion(T, path), tv)
            ids_v = {l.inst for l in leaves(tv)}
            oV = [i for i in oT if i in ids_v]
            oR = [i for i in oT if i not in ids_v]
            self.stack.append(node)
            self.orders.append(oR)
            self._after(after_structure, node)
            bit = self._choose(chooser, node)
            self.orders[-1] = self._place(oR, oV, bit)
            created = [(node, bit)]
        elif kind == "FRAG":
            created = self._build(self.fragments.closed[arg], self.fragments.closed_bits[arg], None, None,
                                  after_structure, instance)
        elif kind == "CTX":
            X, oX = self.stack.pop(), self.orders.pop()
            created = self._build(self.fragments.contexts[arg], self.fragments.context_bits[arg], X, oX,
                                  after_structure, instance)
        elif kind == "NEXT":
            self.statements.append(list(self.stack))
            self.statement_orders.append(list(self.orders))
            self.stack.clear()
            self.orders.clear()
            self._after(after_structure, self.top)
        elif kind == "END":
            self.done = True
            self._after(after_structure, self.top)
        else:
            raise ValueError(kind)
        self.n_actions += 1
        return created

    def _lemma_done(self, feats: Optional[int], leaf_override: Optional[Tuple[int, int, int]],
                    after_structure: Optional[AfterStructure]) -> None:
        """The lemma is known: with factorized leaves the same action carries the feature bundle and
        pushes the leaf; otherwise a FEATS action follows."""
        if self.cfg.factorized_leaf:
            if feats is None and leaf_override is None:
                raise ValueError("factorized leaves: the action completing a lemma needs its feature bundle")
            self._push_leaf(feats, leaf_override, after_structure)
        else:
            self.mode = MODE_FEATS
            self._after(after_structure, self.top)

    def _push_leaf(self, feats: Optional[int], leaf_override: Optional[Tuple[int, int, int]],
                   after_structure: Optional[AfterStructure]) -> None:
        lemma, spelled = self._pending
        if leaf_override is not None:
            lemma, feats, inst = leaf_override
        else:
            inst = self._fresh_inst()
            if lemma is None:
                lemma = self.lexicon.add_lemma(spelled.decode("utf-8", "replace")) if self.lexicon is not None else 0
        leaf = Leaf(lemma, feats, inst=inst)
        self.tokens[inst] = (lemma, feats, spelled)
        self.stack.append(leaf)
        self.orders.append([inst])
        self._pending = None
        self.mode = MODE_TREE
        if spelled is not None and self.cfg.max_copy > 0:
            if spelled in self.copy_cache:
                self.copy_cache.remove(spelled)
            self.copy_cache.insert(0, spelled)
            del self.copy_cache[self.cfg.max_copy:]
        self._after(after_structure, self.top)

    def _build(self, template: SO, bits: Sequence[int], filler: Optional[SO], filler_order: Optional[List[int]],
               after_structure: Optional[AfterStructure], instance: Optional[SO]) -> List[Tuple[Node, int]]:
        """Instantiate an ordered fragment (fresh leaves) or re-walk a corpus `instance` of it,
        filling the hole with `filler`; word order comes from the fragment's stored bits, aligned
        with the head-first post-order of its internal vertices."""
        fresh = instance is None
        src = template if fresh else instance
        post: List[Tuple[Node, SO, SO]] = []

        def rec(s: SO, t: SO) -> SO:
            if t.is_hole:
                return filler
            if t.is_leaf:
                if fresh:
                    inst = self._fresh_inst()
                    self.tokens[inst] = (t.lemma, t.feats, None)
                    return Leaf(t.lemma, t.feats, inst=inst)
                self.tokens[s.inst] = (s.lemma, s.feats, None)
                return s
            hs = rec(s.head, t.head)
            ds = rec(s.dep, t.dep)
            node = s if (not fresh and hs is s.head and ds is s.dep) else Node(hs, ds)
            post.append((node, hs, ds))
            return node

        root = rec(src, template)
        if not post or len(post) > self.cfg.max_nodes_per_action or len(post) != len(bits):
            raise ValueError(f"fragment creates {len(post)} nodes with {len(bits)} bits; allowed 1..{self.cfg.max_nodes_per_action}")
        orders: Dict[int, List[int]] = {}

        def order_of(x: SO) -> List[int]:
            if filler is not None and x is filler:
                return filler_order
            if x.is_leaf:
                return [x.inst]
            return orders[id(x)]

        created: List[Tuple[Node, int]] = []
        for (node, hs, ds), bit in zip(post, bits):
            orders[id(node)] = self._place(order_of(hs), order_of(ds), bit)
            created.append((node, bit))
        self.stack.append(root)
        self.orders.append(order_of(root))
        self._after(after_structure, root)
        return created


# ==============================================================================
# 5. LINEARIZATION (tree → actions) AND COLLATION
# ==============================================================================

class LinearizationError(ValueError):
    pass


@dataclass
class ActionSequence:
    actions: List[int] = field(default_factory=list)
    state_ids: List[int] = field(default_factory=list)       # state before each action
    ext: List[Optional[int]] = field(default_factory=list)   # per action: order bit to predict, −1 residue, None no decision
    top: List[Optional[SO]] = field(default_factory=list)    # stack top after each action
    feats: List[int] = field(default_factory=list)           # factorized leaves: bundle carried by the action, −1 none
    n_nodes: int = 0                  # internal nodes created (REDUCE + fragment nodes)
    n_fragment_nodes: int = 0         # of which created by ordered FRAG / CTX actions
    n_inexpressible: int = 0          # REDUCE / IM vertices whose order is not a planar embedding (residue)
    n_moves: int = 0                  # IM actions deriving crossing dependents (im_movement)
    n_spell_truncated: int = 0
    n_feats_overflow: int = 0
    n_statements: int = 0
    n_statements_exact: int = 0       # statements whose rebuilt order equals the surface order

    def __len__(self) -> int:
        return len(self.actions)


def linearize(roots: Union[SO, Sequence[SO]], cfg: ActionSpaceConfig, layout: ActionLayout, lexicon=None,
              fragments: Optional[FragmentInventory] = None, pieces: Optional[PieceTable] = None,
              use_copy: bool = True, last_action: Optional[int] = None) -> ActionSequence:
    """Deterministic derivation of one tree, or of a story given as a sequence of trees
    (statements separated by NEXT, the last closed by END, or by `last_action` = NEXT for a piece
    of a longer story): head-first, largest stored fragment first. A lemma outside the cap is
    COPY(j) when it was spelled earlier in this sequence (max_copy > 0 and use_copy), else spelled
    in pieces (bytes without a PieceTable). Trees must carry occurrence indices. Every statement's
    word order is rebuilt through the transition system and compared with the surface order
    (`n_statements_exact`). With cfg.im_movement a statement with crossing dependents follows
    `plan_movement`: the displaced terms are built in base position (their leaves left out of the
    order bits of the vertices above them until they move; a vertex the move contracts decides
    nothing) and IM(k) fires right after the landing site; such a statement uses no fragments."""
    state = TransitionState(cfg, layout, fragments=fragments, pieces=pieces)
    seq = ActionSequence()
    pending: List[Optional[int]] = []
    waiting: List[frozenset] = []                   # moved terms (occurrence ids) not yet moved

    def teacher(node: Node) -> int:
        bit = order_bit_excluding(node, waiting) if waiting else order_bit(node)
        pending.append(bit)
        if bit is None:                             # contracted by a later move: no decision
            return DEP_AFTER
        if bit < 0:
            seq.n_inexpressible += 1
            return DEP_AFTER
        return bit

    def emit(a: int, feats: Optional[int] = None, **kw) -> None:
        pending.clear()
        if not state.is_valid(a):
            raise LinearizationError(f"{layout.describe(a)} invalid at depth {state.depth} (max_stack_depth={cfg.max_stack_depth})")
        seq.state_ids.append(state.state_id())
        seq.actions.append(a)
        seq.feats.append(-1 if feats is None else feats)
        created = state.apply(a, chooser=teacher, feats=feats, **kw)
        seq.n_nodes += len(created)
        if layout.kind(a)[0] in ("FRAG", "CTX"):
            seq.n_fragment_nodes += len(created)
        seq.ext.append(pending[0] if pending else None)
        seq.top.append(state.top)

    def emit_leaf(leaf: Leaf) -> None:
        rank = leaf.lemma
        feats_action = leaf.feats
        if feats_action >= cfg.n_feats_actions:
            feats_action = 0
            seq.n_feats_overflow += 1
        override = (rank, leaf.feats, leaf.inst)
        # with factorized leaves the lemma-completing action carries the bundle and pushes the leaf
        done = {"feats": feats_action, "leaf_override": override} if cfg.factorized_leaf else {}
        if rank < cfg.n_lemma_actions:
            emit(layout.lemma(rank), **done)
        else:
            if lexicon is None:
                raise LinearizationError("a lemma outside the action vocabulary needs a lexicon for spell-out")
            b = lexicon.lemma_string(rank).encode("utf-8")
            if len(b) > cfg.max_spell_bytes:
                b = b[:cfg.max_spell_bytes]
                seq.n_spell_truncated += 1
            if not b:
                b = b"?"
            j = state.copy_index(b) if use_copy else 0
            if j:
                emit(layout.copy(j), **done)
            else:
                emit(layout.UNK_LEMMA)
                for p in (pieces.encode(b) if pieces is not None else b):
                    emit(layout.byte(p))
                emit(layout.BYTE_END, **done)
        if not cfg.factorized_leaf:
            emit(layout.feats(feats_action), leaf_override=override)

    def build(node: SO, spans: Dict[int, Tuple[int, int]], frags: Optional[FragmentInventory],
              moves_at: Dict[int, List[frozenset]]) -> None:
        if node.is_leaf:
            emit_leaf(node)
            return
        cov = frags.best_cover(node, spans) if frags is not None else None
        if cov is not None and cov[0] == "FRAG":
            emit(layout.frag(cov[1]), instance=node)
            return
        if cov is not None and cov[0] == "CTX":
            _, cid, path = cov
            build(subtree_at(node, path), spans, frags, moves_at)
            emit(layout.ctx(cid), instance=node)
            return
        build(node.head, spans, frags, moves_at)
        build(node.dep, spans, frags, moves_at)
        emit(layout.REDUCE)
        for moved in moves_at.get(id(node), ()):
            waiting.remove(moved)
            k = next((j for j, (_, t) in enumerate(recent_movable_terms(state.top), 1)
                      if frozenset(l.inst for l in leaves(t)) == moved), 0)
            if not 0 < k <= cfg.max_internal_merge_index:
                raise LinearizationError(f"planned move not reachable as IM(1..{cfg.max_internal_merge_index}) (index {k})")
            emit(layout.im(k))
            seq.n_moves += 1

    roots_list = [roots] if isinstance(roots, SO) else list(roots)
    if not roots_list:
        raise LinearizationError("nothing to linearize")
    for i, root in enumerate(roots_list):
        moves = plan_movement(root, cfg.max_internal_merge_index)[1] if cfg.im_movement else []
        moves_at: Dict[int, List[frozenset]] = {}
        for site, moved in moves:
            moves_at.setdefault(id(site), []).append(moved)
            waiting.append(moved)
        build(root, leaf_spans(root), fragments if not moves else None, moves_at)
        close = (layout.END if last_action is None else last_action) if i == len(roots_list) - 1 else layout.NEXT
        emit(close)
        rebuilt = state.orders if close == layout.END else state.statement_orders[-1]
        if [p for o in rebuilt for p in o] == sorted(l.inst for l in leaves(root)):
            seq.n_statements_exact += 1
    seq.n_statements = len(roots_list)
    return seq


def replay(actions: Sequence[int], cfg: ActionSpaceConfig, layout: ActionLayout,
           fragments: Optional[FragmentInventory] = None, lexicon=None, pieces: Optional[PieceTable] = None,
           feats: Optional[Sequence[int]] = None) -> TransitionState:
    """Rebuild the workspace from an action sequence (the generation-side path); with factorized
    leaves `feats` gives the bundle each action carries (−1 none)."""
    state = TransitionState(cfg, layout, fragments=fragments, lexicon=lexicon, pieces=pieces)
    for i, a in enumerate(actions):
        f = feats[i] if feats is not None else -1
        state.apply(a, feats=f if f >= 0 else None)
    return state


def statement_groups(seq: ActionSequence, max_len: int) -> Tuple[List[List[int]], int]:
    """The statement indices `split_at_statements` puts into each piece (same greedy packing; a
    statement longer than `max_len` is dropped and closes the current piece), and the number dropped.
    Used to re-linearize each piece from the fresh state when COPY must not reach across a cut."""
    groups: List[List[int]] = []
    cur: List[int] = []
    cur_len = dropped = start = k = 0
    for i, a in enumerate(seq.actions):
        if a not in (ActionLayout.NEXT, ActionLayout.END):
            continue
        n = i + 1 - start
        start = i + 1
        if n > max_len:
            if cur:
                groups.append(cur)
            cur, cur_len = [], 0
            dropped += 1
        else:
            if cur and cur_len + n > max_len:
                groups.append(cur)
                cur, cur_len = [], 0
            cur.append(k)
            cur_len += n
        k += 1
    if cur:
        groups.append(cur)
    return groups, dropped


def split_at_statements(seq: ActionSequence, max_len: int) -> Tuple[List[ActionSequence], int]:
    """Cut a story sequence into pieces of at most `max_len` actions, only at statement
    boundaries (after NEXT / END). Every piece starts in the fresh state (empty workspace), so it
    trains and evaluates on its own; the discourse context before a cut is lost. A single statement
    longer than `max_len` is dropped. Returns (pieces, number of dropped statements). Per-story
    counters (nodes, residue, exact statements) stay on the first piece."""
    layout_end = {ActionLayout.NEXT, ActionLayout.END}
    bounds: List[Tuple[int, int]] = []
    start = 0
    for i, a in enumerate(seq.actions):
        if a in layout_end:
            bounds.append((start, i + 1))
            start = i + 1
    pieces: List[ActionSequence] = []
    dropped = 0
    cur_start = cur_end = None
    cur_n = 0

    def flush() -> None:
        if cur_start is None:
            return
        p = ActionSequence(actions=seq.actions[cur_start:cur_end], state_ids=seq.state_ids[cur_start:cur_end],
                           ext=seq.ext[cur_start:cur_end], top=seq.top[cur_start:cur_end],
                           feats=seq.feats[cur_start:cur_end], n_statements=cur_n)
        if not pieces:
            p.n_nodes, p.n_fragment_nodes, p.n_inexpressible = seq.n_nodes, seq.n_fragment_nodes, seq.n_inexpressible
            p.n_moves = seq.n_moves
            p.n_spell_truncated, p.n_feats_overflow = seq.n_spell_truncated, seq.n_feats_overflow
            p.n_statements_exact = seq.n_statements_exact
        pieces.append(p)

    for s, e in bounds:
        if e - s > max_len:
            flush()
            cur_start = cur_end = None
            cur_n = 0
            dropped += 1
            continue
        if cur_start is not None and e - cur_start > max_len:
            flush()
            cur_start = None
        if cur_start is None:
            cur_start, cur_n = s, 0
        cur_end = e
        cur_n += 1
    flush()
    return pieces, dropped


def sequence_to_arrays(seq: ActionSequence, table: Optional[ConstituentTable] = None) -> Dict[str, np.ndarray]:
    """Compact storage of one sequence (what the trainer keeps for a whole corpus):
    actions int32 [L], state_ids int32 [L], ext_targets int8 [L] (order bit 0/1; −1 = no decision
    or residue); all aligned to the ACTION index, shifted by `collate_arrays`. With a constituent
    table, also top int32 [L]: the table id of the stack top after each action (−1: none), for φ.
    feats int16 [L]: the feature bundle a lemma-completing action carries (factorized leaves; −1 none)."""
    ext = np.array([-1 if e is None or e < 0 else e for e in seq.ext], dtype=np.int8)
    out = {"actions": np.asarray(seq.actions, dtype=np.int32), "state_ids": np.asarray(seq.state_ids, dtype=np.int32),
           "ext_targets": ext, "feats": np.asarray(seq.feats if seq.feats else [-1] * len(seq.actions), dtype=np.int16)}
    if table is not None:
        out["top"] = np.array([-1 if t is None else table.intern(t) for t in seq.top], dtype=np.int32)
    return out


def collate_arrays(items: Sequence[Dict[str, np.ndarray]], layout: ActionLayout, table: Optional[ConstituentTable] = None,
                   n_lemma_actions: int = 0, n_feats_actions: int = 0) -> Dict[str, object]:
    """Batch of `sequence_to_arrays` records → the same tensors as `collate`; with the constituent
    table the records were stored against, also phi_plan and phi_top (as `collate(build_phi=True)`)."""
    B = len(items)
    T = max(int(it["actions"].shape[0]) for it in items)
    x = torch.full((B, T), layout.PAD, dtype=torch.long)
    y = torch.full((B, T), -100, dtype=torch.long)
    state_ids = torch.zeros((B, T), dtype=torch.long)
    ext_targets = torch.full((B, T), -100, dtype=torch.long)
    feats_in = torch.full((B, T), -1, dtype=torch.long)     # bundle carried by the INPUT action (factorized leaves)
    feats_y = torch.full((B, T), -1, dtype=torch.long)      # bundle to predict with the TARGET action
    for b, it in enumerate(items):
        a = torch.from_numpy(it["actions"].astype(np.int64))
        n = a.shape[0]
        x[b, 0] = layout.BOS
        x[b, 1:n] = a[:-1]
        y[b, :n] = a
        state_ids[b, :n] = torch.from_numpy(it["state_ids"].astype(np.int64))
        if n > 1:
            et = torch.from_numpy(it["ext_targets"][:n - 1].astype(np.int64))
            ext_targets[b, 1:n] = torch.where(et >= 0, et, torch.full_like(et, -100))
        if "feats" in it:
            f = torch.from_numpy(it["feats"].astype(np.int64))
            feats_y[b, :n] = f
            feats_in[b, 1:n] = f[:-1]
    out: Dict[str, object] = {"x": x, "y": y, "state_ids": state_ids, "ext_targets": ext_targets,
                              "feats_in": feats_in, "feats_y": feats_y}
    if table is not None:
        plan, rows = table.plan(np.concatenate([it["top"] for it in items]).astype(np.int64), n_lemma_actions, n_feats_actions)
        phi_top = torch.full((B, T), -1, dtype=torch.long)
        off = 0
        for b, it in enumerate(items):
            n = int(it["top"].shape[0])
            if n > 1:
                phi_top[b, 1:n] = torch.from_numpy(rows[off:off + n - 1])
            off += n
        out.update(phi_plan=plan, phi_top=phi_top)
    return out


def collate(seqs: Sequence[ActionSequence], cfg: ActionSpaceConfig, layout: ActionLayout,
            n_feats_actions: Optional[int] = None, build_phi: bool = False) -> Dict[str, object]:
    """Pad action sequences into model tensors.

    x [B,T] inputs (BOS + actions[:-1]), y [B,T] targets (−100 pad), state_ids [B,T] state before
    each target, ext_targets [B,T] order bit aligned to the INPUT position holding the creating
    action (−100 none), phi_top [B,T] row of the stack top after the input action (−1: none).
    """
    B = len(seqs)
    T = max(len(s.actions) for s in seqs)
    x = torch.full((B, T), layout.PAD, dtype=torch.long)
    y = torch.full((B, T), -100, dtype=torch.long)
    state_ids = torch.zeros((B, T), dtype=torch.long)
    ext_targets = torch.full((B, T), -100, dtype=torch.long)
    phi_top = torch.full((B, T), -1, dtype=torch.long)
    feats_in = torch.full((B, T), -1, dtype=torch.long)
    feats_y = torch.full((B, T), -1, dtype=torch.long)
    for b, s in enumerate(seqs):
        n = len(s.actions)
        toks = [layout.BOS] + s.actions
        x[b, :n] = torch.tensor(toks[:n])
        y[b, :n] = torch.tensor(s.actions)
        state_ids[b, :n] = torch.tensor(s.state_ids)
        for i in range(n - 1):
            e = s.ext[i]
            if e is not None and e >= 0:
                ext_targets[b, i + 1] = e
        if s.feats:
            feats_y[b, :n] = torch.tensor(s.feats)
            feats_in[b, 1:n] = torch.tensor(s.feats[:n - 1])
    out: Dict[str, object] = {"x": x, "y": y, "state_ids": state_ids, "ext_targets": ext_targets,
                              "phi_top": phi_top, "phi_plan": None, "feats_in": feats_in, "feats_y": feats_y}
    if build_phi:
        tops = [t for s in seqs for t in s.top if t is not None]
        plan = CompositionPlan.build(tops, cfg.n_lemma_actions, n_feats_actions or cfg.n_feats_actions)
        for b, s in enumerate(seqs):
            n = len(s.actions)
            for t in range(1, n):
                top = s.top[t - 1]
                if top is not None:
                    phi_top[b, t] = plan.rows[top.dhash]
        out["phi_plan"] = plan
    return out
