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
    IM(k)       Internal Merge on the top component with its k-th movable term
                (canonical enumeration of core.merge.movable_terms: proper descendants of the
                root's children; moving a root child is a content no-op), head = remainder
    FRAG(f)     push closed fragment f (a stored subtree T_v, left side of Δ)
    CTX(c)      wrap the top component in context c (a stored T/^c T_v, right side of Δ)
    NEXT        close the completed statement and start the next one of the same story; the
                workspace resets, the preceding actions stay as discourse context
    END         stop (NEXT and END are valid exactly when a statement is complete: with
                require_single_tree, when one component remains)

Head-first linearization makes the head function implicit: in every REDUCE the head is
the element pushed earlier, so no head bit is spent.

Externalization is a separate head on the same model (README §3.E): for every internal
node an action creates, an insertion index i ∈ [0, len(yield(head))] says where the
dependent's yield goes into the head's yield. Nodes whose true surface order is not
expressible that way are residue (counted, target −1). Fragment actions create several
nodes at once; their decisions are taken in `core.merge.internal_postorder` order.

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
    SO, Leaf, Node, accessible_terms, internal_postorder, leaves, movable_terms, n_movable, pair_hash,
    positions, quotient_contraction, quotient_deletion, so_from_json, so_to_json, substitute,
    subtree_at,
)
from .phi import CompositionPlan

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
    max_insert_index: int = 32            # externalization insertion indices 0..I_max
    max_nodes_per_action: int = 8         # J_max: internal nodes a fragment may create


# ==============================================================================
# 1. ACTION LAYOUT
# ==============================================================================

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
        self.FRAG_BASE = self.BYTE_BASE + 256
        self.CTX_BASE = self.FRAG_BASE + cfg.n_closed_fragments
        self.vocab_size = self.CTX_BASE + cfg.n_context_fragments
        self.n_classes = self.C_IM_BASE + self.K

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
        if a < self.vocab_size:
            return "CTX", a - self.CTX_BASE
        raise ValueError(f"action {a} outside vocabulary of size {self.vocab_size}")

    _CLASS_OF_KIND = {
        "PAD": C_PAD, "BOS": C_BOS, "END": C_END, "REDUCE": C_REDUCE, "UNK": C_UNK, "BYTE_END": C_BYTE_END,
        "LEMMA": C_LEMMA, "FEATS": C_FEATS, "BYTE": C_BYTE, "FRAG": C_FRAG, "CTX": C_CTX, "NEXT": C_NEXT,
    }

    def class_of(self, a: int) -> int:
        kind, arg = self.kind(a)
        if kind == "IM":
            return self.C_IM_BASE + arg - 1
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
            return f"BYTE({bytes([arg])!r})"
        return kind if kind in ("PAD", "BOS", "END", "REDUCE", "UNK", "BYTE_END", "NEXT") else f"{kind}({arg})"


# ==============================================================================
# 2. STATE ENCODING AND MASK TABLE
# ==============================================================================

def n_tree_states(cfg: ActionSpaceConfig) -> int:
    return (cfg.max_stack_depth + 1) * (cfg.max_internal_merge_index + 1)


def n_states(cfg: ActionSpaceConfig) -> int:
    return n_tree_states(cfg) + 1 + (cfg.max_spell_bytes + 1)


def encode_state(cfg: ActionSpaceConfig, mode: int, depth: int, acc_top: int, spell_len: int) -> int:
    K = cfg.max_internal_merge_index
    if mode == MODE_TREE:
        return min(depth, cfg.max_stack_depth) * (K + 1) + min(acc_top, K)
    if mode == MODE_FEATS:
        return n_tree_states(cfg)
    return n_tree_states(cfg) + 1 + min(spell_len, cfg.max_spell_bytes)


_VALID_ROWS_CACHE: Dict[tuple, List[List[bool]]] = {}


def _valid_table_key(cfg: ActionSpaceConfig, layout: ActionLayout) -> tuple:
    return (cfg.max_stack_depth, cfg.max_internal_merge_index, cfg.max_spell_bytes, cfg.allow_internal_merge,
            cfg.require_single_tree, cfg.n_closed_fragments > 0, cfg.n_context_fragments > 0, layout.n_classes)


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
            r = rows[encode_state(cfg, MODE_TREE, depth, acc, 0)]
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
# 3. FRAGMENT INVENTORY (capped DOP extraction; README §3.B)
# ==============================================================================

class _ExactCounter:
    """Exact fragment counting: every distinct key keeps its count and one representative object."""

    def __init__(self):
        self.counts: Counter = Counter()
        self.objs: Dict[int, SO] = {}

    def add(self, key: int, so: SO, min_count: int) -> None:
        self.counts[key] += 1
        self.objs.setdefault(key, so)

    def frequent(self, min_count: int):
        return [(h, c) for h, c in self.counts.items() if c >= min_count]

    def obj(self, key: int) -> SO:
        return self.objs[key]


class _SketchCounter:
    """Two-row count-min sketch over 128-bit keys (rows indexed by disjoint bit ranges of the xxh3
    hash); an object is kept only once its estimate reaches min_count. Deterministic."""

    def __init__(self, bits: int):
        self.bits = bits
        self.mask = (1 << bits) - 1
        self.rows = (np.zeros(1 << bits, dtype=np.uint32), np.zeros(1 << bits, dtype=np.uint32))
        self.objs: Dict[int, SO] = {}

    def _idx(self, key: int) -> Tuple[int, int]:
        return key & self.mask, (key >> 64) & self.mask

    def add(self, key: int, so: SO, min_count: int) -> None:
        i, j = self._idx(key)
        r0, r1 = self.rows
        r0[i] += 1
        r1[j] += 1
        if key not in self.objs and min(int(r0[i]), int(r1[j])) >= min_count:
            self.objs[key] = so

    def estimate(self, key: int) -> int:
        i, j = self._idx(key)
        return min(int(self.rows[0][i]), int(self.rows[1][j]))

    def frequent(self, min_count: int):
        return [(h, self.estimate(h)) for h in self.objs]

    def obj(self, key: int) -> SO:
        return self.objs[key]

class FragmentInventory:
    """Closed fragments (subtrees T_v) and one-hole contexts (T/^c T_v), keyed by decorated hash."""

    def __init__(self, closed: Sequence[SO] = (), contexts: Sequence[SO] = (),
                 closed_counts: Optional[Sequence[int]] = None, context_counts: Optional[Sequence[int]] = None):
        self.closed: List[SO] = list(closed)
        self.contexts: List[SO] = list(contexts)
        self.closed_counts = list(closed_counts) if closed_counts is not None else [0] * len(self.closed)
        self.context_counts = list(context_counts) if context_counts is not None else [0] * len(self.contexts)
        self._closed_ids = {f.dhash: i for i, f in enumerate(self.closed)}
        self._ctx_ids = {c.dhash: i for i, c in enumerate(self.contexts)}
        self.max_depth = max((f.depth for f in self.closed + self.contexts), default=0)
        self._cover_cache: Dict[int, Optional[Tuple]] = {}   # node dhash → best_cover result
        for c in self.contexts:
            if c.n_holes != 1 or c.n_internal < 1:
                raise ValueError("context fragments must have exactly one hole and one or more internal nodes")
        for f in self.closed:
            if f.n_holes != 0 or f.n_internal < 1:
                raise ValueError("closed fragments must be hole-free internal nodes")

    def __len__(self) -> int:
        return len(self.closed) + len(self.contexts)

    @classmethod
    def build(cls, trees: Iterable[SO], max_depth: int = 3, min_count: int = 5, max_closed: int = 8192,
              max_contexts: int = 8192, max_internal: int = 8, sketch_bits: int = 0) -> "FragmentInventory":
        """Capped DOP extraction: subtrees of depth ≤ max_depth and their one-hole contexts, seen at
        least min_count times, most frequent first (ties by hash, so the result is reproducible).

        sketch_bits = 0 counts exactly (one Python object per distinct key: fine for thousands of
        sentences). sketch_bits = b counts in a two-row count-min sketch of 2^b buckets per row
        (deterministic, 8·2^b bytes per fragment kind) and materializes a fragment only when its
        estimated count reaches min_count, so memory is bounded by the number of frequent fragments;
        reported counts are then sketch estimates (upper bounds).
        """
        counters = (_ExactCounter(), _ExactCounter()) if sketch_bits <= 0 else (_SketchCounter(sketch_bits), _SketchCounter(sketch_bits))
        closed_c, ctx_c = counters
        for root in trees:
            for node in internal_postorder(root):
                if node.depth > max_depth or node.n_internal > max_internal:
                    continue
                closed_c.add(node.dhash, node, min_count)
                for path, _ in accessible_terms(node):
                    ctx = quotient_contraction(node, path)
                    if 1 <= ctx.n_internal <= max_internal:
                        ctx_c.add(ctx.dhash, ctx, min_count)

        def select(counter, cap: int):
            items = [(h, c) for h, c in counter.frequent(min_count)]
            items.sort(key=lambda hc: (-hc[1], hc[0]))
            items = items[:cap]
            # strip occurrence indices so templates are pure content
            return [so_from_json(so_to_json(counter.obj(h))) for h, _ in items], [c for _, c in items]

        closed, cc = select(closed_c, max_closed)
        contexts, xc = select(ctx_c, max_contexts)
        return cls(closed, contexts, cc, xc)

    def closed_id(self, so: SO) -> Optional[int]:
        return self._closed_ids.get(so.dhash)

    def context_id(self, so: SO) -> Optional[int]:
        return self._ctx_ids.get(so.dhash)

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

    def best_cover(self, node: SO) -> Optional[Tuple]:
        """("FRAG", f) if the node is a stored closed fragment; else the stored context covering
        the most internal nodes as ("CTX", c, hole_path); else None. Deterministic; memoized by
        decorated hash (identical nodes have identical covers)."""
        if node.is_leaf:
            return None
        key = node.dhash
        if key in self._cover_cache:
            return self._cover_cache[key]
        if len(self._cover_cache) > 500_000:
            self._cover_cache.clear()
        result = None
        if node.depth <= self.max_depth:
            f = self._closed_ids.get(key)
            if f is not None:
                result = ("FRAG", f)
        if result is None and self._ctx_ids:
            best = None
            for path in self._hole_candidates(node, (), self.max_depth):
                ctx = quotient_contraction(node, path)
                c = self._ctx_ids.get(ctx.dhash)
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
                "closed_counts": self.closed_counts,
                "context_counts": self.context_counts,
            }, fh)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FragmentInventory":
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return cls([so_from_json(j) for j in d["closed"]], [so_from_json(j) for j in d["contexts"]],
                   d.get("closed_counts"), d.get("context_counts"))


# ==============================================================================
# 4. TRANSITION SYSTEM
# ==============================================================================

Chooser = Callable[[int, Node, int], int]            # (j, node, head_len) -> insertion index
AfterStructure = Callable[[Optional[SO]], None]      # called once per action with the new stack top


class TransitionState:
    """Workspace-as-stack with externalization yields. Shared by linearization and generation.

    Yields are lists of leaf occurrence ids in surface order; `tokens` maps each id to
    (lemma rank, feats rank, spelled bytes or None). NEXT moves the finished statement's
    components into `statements` (one list per statement) and empties the stack; the last
    statement stays on the stack when END arrives.
    """

    def __init__(self, cfg: ActionSpaceConfig, layout: ActionLayout, fragments: Optional[FragmentInventory] = None,
                 lexicon=None, class_valid: Optional[torch.Tensor] = None):
        self.cfg = cfg
        self.layout = layout
        self.fragments = fragments
        self.lexicon = lexicon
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
        return encode_state(self.cfg, self.mode, self.depth, self.acc_top, len(self._spell))

    def is_valid(self, a: int) -> bool:
        return (not self.done) and self._valid[self.state_id()][self.layout.class_of(a)]

    def would_create_hash(self, a: int) -> Optional[int]:
        """Content hash of the constituent action `a` would create (novelty control), or None."""
        kind, arg = self.layout.kind(a)
        if kind == "REDUCE":
            return pair_hash(self.stack[-2].hash, self.stack[-1].hash)
        if kind == "IM":
            T = self.stack[-1]
            path, tv = movable_terms(T)[arg - 1]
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

    def _choose(self, chooser: Optional[Chooser], j: int, node: Node, head_len: int) -> int:
        cap = min(head_len, self.cfg.max_insert_index)
        idx = cap if chooser is None else int(chooser(j, node, head_len))
        if not 0 <= idx <= cap:
            raise ValueError(f"insertion index {idx} outside 0..{cap}")
        return idx

    @staticmethod
    def _after(hook: Optional[AfterStructure], top: Optional[SO]) -> None:
        if hook is not None:
            hook(top)

    def apply(self, a: int, chooser: Optional[Chooser] = None, after_structure: Optional[AfterStructure] = None,
              leaf_override: Optional[Tuple[int, int, int]] = None, instance: Optional[SO] = None,
              ) -> List[Tuple[Node, int, int]]:
        """Apply one action. Returns the created internal nodes as (node, head_len, insertion index).

        after_structure(top) runs after the structural update and before any externalization
        decision, so callers can compute φ(top) and the hidden state the chooser needs.
        leaf_override=(lemma rank, feats rank, inst) and instance=<corpus node> let the
        linearizer run the real corpus objects through the same machinery.
        """
        if self.done:
            raise RuntimeError("derivation already ended")
        if not self.is_valid(a):
            raise ValueError(f"invalid action {self.layout.describe(a)} in state (mode={self.mode}, depth={self.depth}, acc={self.acc_top}, spell={len(self._spell)})")
        kind, arg = self.layout.kind(a)
        created: List[Tuple[Node, int, int]] = []
        if kind == "LEMMA":
            self._pending = (arg, None)
            self.mode = MODE_FEATS
            self._after(after_structure, self.top)
        elif kind == "UNK":
            self._spell = bytearray()
            self.mode = MODE_SPELL
            self._after(after_structure, self.top)
        elif kind == "BYTE":
            self._spell.append(arg)
            self._after(after_structure, self.top)
        elif kind == "BYTE_END":
            self._pending = (None, bytes(self._spell))
            self._spell = bytearray()
            self.mode = MODE_FEATS
            self._after(after_structure, self.top)
        elif kind == "FEATS":
            lemma, spelled = self._pending
            if leaf_override is not None:
                lemma, feats, inst = leaf_override
            else:
                feats, inst = arg, self._fresh_inst()
                if lemma is None:
                    lemma = self.lexicon.add_lemma(spelled.decode("utf-8", "replace")) if self.lexicon is not None else 0
            leaf = Leaf(lemma, feats, inst=inst)
            self.tokens[inst] = (lemma, feats, spelled)
            self.stack.append(leaf)
            self.orders.append([inst])
            self._pending = None
            self.mode = MODE_TREE
            self._after(after_structure, self.top)
        elif kind == "REDUCE":
            X, oX = self.stack.pop(), self.orders.pop()
            H, oH = self.stack.pop(), self.orders.pop()
            node = Node(H, X)
            self.stack.append(node)
            self.orders.append(oH)
            self._after(after_structure, node)
            idx = self._choose(chooser, 0, node, len(oH))
            self.orders[-1] = oH[:idx] + oX + oH[idx:]
            created = [(node, len(oH), idx)]
        elif kind == "IM":
            T, oT = self.stack.pop(), self.orders.pop()
            path, tv = movable_terms(T)[arg - 1]
            node = Node(quotient_deletion(T, path), tv)
            ids_v = {l.inst for l in leaves(tv)}
            oV = [i for i in oT if i in ids_v]
            oR = [i for i in oT if i not in ids_v]
            self.stack.append(node)
            self.orders.append(oR)
            self._after(after_structure, node)
            idx = self._choose(chooser, 0, node, len(oR))
            self.orders[-1] = oR[:idx] + oV + oR[idx:]
            created = [(node, len(oR), idx)]
        elif kind == "FRAG":
            template = self.fragments.closed[arg]
            _, _, created = self._build(template, None, None, chooser, after_structure, instance)
        elif kind == "CTX":
            X, oX = self.stack.pop(), self.orders.pop()
            template = self.fragments.contexts[arg]
            _, _, created = self._build(template, X, oX, chooser, after_structure, instance)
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

    def _build(self, template: SO, filler: Optional[SO], filler_order: Optional[List[int]],
               chooser: Optional[Chooser], after_structure: Optional[AfterStructure], instance: Optional[SO]):
        """Instantiate a fragment (fresh leaves) or re-walk a corpus `instance` of it, filling the
        hole with `filler`; then take the externalization decisions in head-first post-order."""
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
        if not post or len(post) > self.cfg.max_nodes_per_action:
            raise ValueError(f"fragment creates {len(post)} nodes; allowed 1..{self.cfg.max_nodes_per_action}")
        self.stack.append(root)
        self.orders.append([])
        self._after(after_structure, root)
        orders: Dict[int, List[int]] = {}

        def order_of(x: SO) -> List[int]:
            if filler is not None and x is filler:
                return filler_order
            if x.is_leaf:
                return [x.inst]
            return orders[id(x)]

        created: List[Tuple[Node, int, int]] = []
        for j, (node, hs, ds) in enumerate(post):
            oH, oD = order_of(hs), order_of(ds)
            idx = self._choose(chooser, j, node, len(oH))
            orders[id(node)] = oH[:idx] + oD + oH[idx:]
            created.append((node, len(oH), idx))
        self.orders[-1] = order_of(root)
        return root, self.orders[-1], created


# ==============================================================================
# 5. LINEARIZATION (tree → actions) AND COLLATION
# ==============================================================================

class LinearizationError(ValueError):
    pass


@dataclass
class ActionSequence:
    actions: List[int] = field(default_factory=list)
    state_ids: List[int] = field(default_factory=list)       # state before each action
    ext: List[List[Tuple[int, int]]] = field(default_factory=list)  # per action: [(target or -1, head_len)]
    top: List[Optional[SO]] = field(default_factory=list)    # stack top after each action
    n_nodes: int = 0
    n_inexpressible: int = 0
    n_spell_truncated: int = 0
    n_feats_overflow: int = 0
    n_statements: int = 0

    def __len__(self) -> int:
        return len(self.actions)


def insertion_target(node: Node, max_insert_index: int) -> int:
    """Index at which the dependent's yield sits inside the head's yield in the surface
    string, or −1 when the dependent is discontinuous there (residue) or past the cap."""
    hp, dp = positions(node.head), positions(node.dep)
    if not hp or not dp:
        return -1
    merged = sorted(hp + dp)
    i0 = merged.index(dp[0])
    if merged[i0:i0 + len(dp)] != dp:
        return -1
    return i0 if i0 <= max_insert_index else -1


def linearize(roots: Union[SO, Sequence[SO]], cfg: ActionSpaceConfig, layout: ActionLayout, lexicon=None,
              fragments: Optional[FragmentInventory] = None) -> ActionSequence:
    """Deterministic derivation of one tree, or of a story given as a sequence of trees
    (statements separated by NEXT, the last closed by END): head-first, largest stored fragment first."""
    state = TransitionState(cfg, layout, fragments=fragments)
    seq = ActionSequence()
    pending: List[Tuple[int, int]] = []

    def teacher(j: int, node: Node, head_len: int) -> int:
        t = insertion_target(node, cfg.max_insert_index)
        pending.append((t, head_len))
        seq.n_nodes += 1
        if t < 0:
            seq.n_inexpressible += 1
            return min(head_len, cfg.max_insert_index)
        return t

    def emit(a: int, **kw) -> None:
        pending.clear()
        if not state.is_valid(a):
            raise LinearizationError(f"{layout.describe(a)} invalid at depth {state.depth} (max_stack_depth={cfg.max_stack_depth})")
        seq.state_ids.append(state.state_id())
        seq.actions.append(a)
        state.apply(a, chooser=teacher, **kw)
        seq.ext.append(list(pending))
        seq.top.append(state.top)

    def emit_leaf(leaf: Leaf) -> None:
        rank = leaf.lemma
        if rank < cfg.n_lemma_actions:
            emit(layout.lemma(rank))
        else:
            if lexicon is None:
                raise LinearizationError("a lemma outside the action vocabulary needs a lexicon for spell-out")
            emit(layout.UNK_LEMMA)
            b = lexicon.lemma_string(rank).encode("utf-8")
            if len(b) > cfg.max_spell_bytes:
                b = b[:cfg.max_spell_bytes]
                seq.n_spell_truncated += 1
            if not b:
                b = b"?"
            for byte in b:
                emit(layout.byte(byte))
            emit(layout.BYTE_END)
        feats_action = leaf.feats
        if feats_action >= cfg.n_feats_actions:
            feats_action = 0
            seq.n_feats_overflow += 1
        emit(layout.feats(feats_action), leaf_override=(rank, leaf.feats, leaf.inst))

    def build(node: SO) -> None:
        if node.is_leaf:
            emit_leaf(node)
            return
        cov = fragments.best_cover(node) if fragments is not None else None
        if cov is not None and cov[0] == "FRAG":
            emit(layout.frag(cov[1]), instance=node)
            return
        if cov is not None and cov[0] == "CTX":
            _, cid, path = cov
            build(subtree_at(node, path))
            emit(layout.ctx(cid), instance=node)
            return
        build(node.head)
        build(node.dep)
        emit(layout.REDUCE)

    roots_list = [roots] if isinstance(roots, SO) else list(roots)
    if not roots_list:
        raise LinearizationError("nothing to linearize")
    for i, root in enumerate(roots_list):
        build(root)
        emit(layout.NEXT if i < len(roots_list) - 1 else layout.END)
    seq.n_statements = len(roots_list)
    return seq


def replay(actions: Sequence[int], cfg: ActionSpaceConfig, layout: ActionLayout,
           fragments: Optional[FragmentInventory] = None, lexicon=None) -> TransitionState:
    """Rebuild the workspace from an action sequence (the generation-side path)."""
    state = TransitionState(cfg, layout, fragments=fragments, lexicon=lexicon)
    for a in actions:
        state.apply(a)
    return state


def split_at_statements(seq: ActionSequence, max_len: int) -> Tuple[List[ActionSequence], int]:
    """Cut a story sequence into pieces of at most `max_len` actions, only at statement
    boundaries (after NEXT / END). Every piece starts in the fresh state (empty workspace), so it
    trains and evaluates on its own; the discourse context before a cut is lost. A single statement
    longer than `max_len` is dropped. Returns (pieces, number of dropped statements). Per-story
    counters (n_nodes, residue counts) stay on the first piece."""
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
                           ext=seq.ext[cur_start:cur_end], top=seq.top[cur_start:cur_end], n_statements=cur_n)
        if not pieces:
            p.n_nodes, p.n_inexpressible = seq.n_nodes, seq.n_inexpressible
            p.n_spell_truncated, p.n_feats_overflow = seq.n_spell_truncated, seq.n_feats_overflow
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


def sequence_to_arrays(seq: ActionSequence, max_nodes_per_action: int) -> Dict[str, np.ndarray]:
    """Compact φ-less storage of one sequence (what the trainer keeps for a whole corpus):
    actions int32 [L], state_ids int16 [L], ext_targets int16 [L, J] (−1 = none or residue),
    ext_head_len int16 [L, J]; all aligned to the ACTION index, shifted by `collate_arrays`."""
    L, J = len(seq.actions), max_nodes_per_action
    ext_t = np.full((L, J), -1, dtype=np.int16)
    ext_l = np.zeros((L, J), dtype=np.int16)
    for i, ext in enumerate(seq.ext):
        for j, (tgt, hl) in enumerate(ext[:J]):
            ext_t[i, j] = tgt
            ext_l[i, j] = hl
    return {"actions": np.asarray(seq.actions, dtype=np.int32), "state_ids": np.asarray(seq.state_ids, dtype=np.int16),
            "ext_targets": ext_t, "ext_head_len": ext_l}


def collate_arrays(items: Sequence[Dict[str, np.ndarray]], layout: ActionLayout) -> Dict[str, torch.Tensor]:
    """Batch of `sequence_to_arrays` records → the same tensors as `collate` (without φ)."""
    B = len(items)
    T = max(int(it["actions"].shape[0]) for it in items)
    J = int(items[0]["ext_targets"].shape[1])
    x = torch.full((B, T), layout.PAD, dtype=torch.long)
    y = torch.full((B, T), -100, dtype=torch.long)
    state_ids = torch.zeros((B, T), dtype=torch.long)
    ext_targets = torch.full((B, T, J), -100, dtype=torch.long)
    ext_head_len = torch.zeros((B, T, J), dtype=torch.long)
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
            ext_head_len[b, 1:n] = torch.from_numpy(it["ext_head_len"][:n - 1].astype(np.int64))
    return {"x": x, "y": y, "state_ids": state_ids, "ext_targets": ext_targets, "ext_head_len": ext_head_len}


def collate(seqs: Sequence[ActionSequence], cfg: ActionSpaceConfig, layout: ActionLayout,
            n_feats_actions: Optional[int] = None, build_phi: bool = False) -> Dict[str, object]:
    """Pad action sequences into model tensors.

    x [B,T] inputs (BOS + actions[:-1]), y [B,T] targets (−100 pad), state_ids [B,T] state before
    each target, ext_targets/ext_head_len [B,T,J] aligned to the INPUT position holding the
    creating action, phi_top [B,T] row of the stack top after the input action (−1: none).
    """
    B = len(seqs)
    T = max(len(s.actions) for s in seqs)
    J = cfg.max_nodes_per_action
    x = torch.full((B, T), layout.PAD, dtype=torch.long)
    y = torch.full((B, T), -100, dtype=torch.long)
    state_ids = torch.zeros((B, T), dtype=torch.long)
    ext_targets = torch.full((B, T, J), -100, dtype=torch.long)
    ext_head_len = torch.zeros((B, T, J), dtype=torch.long)
    phi_top = torch.full((B, T), -1, dtype=torch.long)
    for b, s in enumerate(seqs):
        n = len(s.actions)
        toks = [layout.BOS] + s.actions
        x[b, :n] = torch.tensor(toks[:n])
        y[b, :n] = torch.tensor(s.actions)
        state_ids[b, :n] = torch.tensor(s.state_ids)
        for i in range(n - 1):
            t = i + 1
            for j, (tgt, hl) in enumerate(s.ext[i][:J]):
                ext_targets[b, t, j] = tgt if tgt >= 0 else -100
                ext_head_len[b, t, j] = hl
    out: Dict[str, object] = {"x": x, "y": y, "state_ids": state_ids, "ext_targets": ext_targets,
                              "ext_head_len": ext_head_len, "phi_top": phi_top, "phi_plan": None}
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
