# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""algebra/workspace.py — Syntactic Objects, Lemma-Generalized Skeleton Hashes, Hopf Quotients, and Workspace Monoid.

Implements:
- SyntacticObject: immutable binary Merge tree node carrying:
    * centered Renyi-2 waveform psi in L^2(R)
    * exact 128-bit content_hash (lemma + feats + structure)
    * tense/number/case-invariant 128-bit lemma_hash (generalized skeleton hash!)
    * lemma_bag (frozenset of lemma IDs for fast generalized similarity matching)
    * head projection (head_left, head_lemma_id, head_upos)
    * copy provenance (orig_hash, is_copy) for bug-free Internal Merge copy deletion
    * planar order_bit (optional empirical/planar orientation for lossless subtree splicing)
- MinimalSearchNavigator: accessible/movable terms, tree distance, deletion quotient T /^d T_v,
  contraction quotient T /^c T_v, Hopf coproduct Delta^c / Delta^d, and context substitution C[hole := F].
- Workspace: commutative forest monoid supporting External Merge, Internal Merge, and Lexical Selection.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .wavelets import RenyiSemiringCombiner

Path = Tuple[int, ...]

_TAG_LEAF = b"L"
_TAG_NODE = b"N"
_TAG_HOLE = b"H"
_TAG_GEN_LEAF = b"GL"
_TAG_GEN_NODE = b"GN"


def _h128(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=16).digest(), "little")


def _u64(x: int) -> bytes:
    return (x & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "little")


def _u128(x: int) -> bytes:
    return (x & ((1 << 128) - 1)).to_bytes(16, "little")


class SyntacticObject:
    """Immutable binary Merge tree node (leaf, hole, or internal binary Merge)."""

    __slots__ = (
        "waveform",
        "lemma_id",
        "feats_id",
        "lemma",
        "upos",
        "feats",
        "left",
        "right",
        "head_left",
        "order_bit",
        "is_hole",
        "is_copy",
        "orig_hash",
        "content_hash",
        "lemma_hash",
        "head_lemma_id",
        "head_lemma",
        "head_upos",
        "head_feats",
        "n_leaves",
        "depth",
        "n_holes",
        "lemma_bag",
    )

    def __init__(
        self,
        waveform: np.ndarray,
        lemma_id: Optional[int] = None,
        feats_id: int = 0,
        lemma: str = "",
        upos: str = "",
        feats: str = "_",
        left: Optional["SyntacticObject"] = None,
        right: Optional["SyntacticObject"] = None,
        head_left: bool = True,
        order_bit: Optional[int] = None,
        is_hole: bool = False,
        is_copy: bool = False,
        orig_hash: Optional[int] = None,
    ):
        self.waveform = np.asarray(waveform, dtype=np.float64)
        self.lemma_id = lemma_id
        self.feats_id = int(feats_id)
        self.lemma = lemma
        self.upos = upos
        self.feats = feats
        self.left = left
        self.right = right
        self.head_left = bool(head_left)
        self.order_bit = order_bit
        self.is_hole = bool(is_hole)
        self.is_copy = bool(is_copy)

        if self.is_hole:
            self.content_hash = _h128(_TAG_HOLE)
            self.lemma_hash = _h128(_TAG_HOLE)
            self.head_lemma_id = -1
            self.head_lemma = "□"
            self.head_upos = upos or "ANY"
            self.head_feats = "_"
            self.n_leaves = 0
            self.depth = 0
            self.n_holes = 1
            self.lemma_bag: FrozenSet[int] = frozenset()
        elif self.left is None and self.right is None:
            lid = -1 if lemma_id is None else int(lemma_id)
            self.content_hash = _h128(_TAG_LEAF + _u64(lid) + _u64(self.feats_id))
            # Generalized skeleton hash ignores feats_id (tense, number, person, case)!
            self.lemma_hash = _h128(_TAG_GEN_LEAF + _u64(lid))
            self.head_lemma_id = lid
            self.head_lemma = lemma
            self.head_upos = upos
            self.head_feats = feats
            self.n_leaves = 1
            self.depth = 0
            self.n_holes = 0
            self.lemma_bag = frozenset((lid,)) if lid >= 0 else frozenset()
        else:
            if self.left is None or self.right is None:
                raise ValueError("Internal SyntacticObject must have both left and right children")
            # Commutative canonical content hash (unordered Merge {a, b})
            lo_c, hi_c = (
                (self.left.content_hash, self.right.content_hash)
                if self.left.content_hash <= self.right.content_hash
                else (self.right.content_hash, self.left.content_hash)
            )
            self.content_hash = _h128(_TAG_NODE + _u128(lo_c) + _u128(hi_c))

            # Commutative generalized skeleton hash (invariant to tense/number/case on every leaf!)
            lo_g, hi_g = (
                (self.left.lemma_hash, self.right.lemma_hash)
                if self.left.lemma_hash <= self.right.lemma_hash
                else (self.right.lemma_hash, self.left.lemma_hash)
            )
            self.lemma_hash = _h128(_TAG_GEN_NODE + _u128(lo_g) + _u128(hi_g))

            hd = self.left if self.head_left else self.right
            self.head_lemma_id = hd.head_lemma_id
            self.head_lemma = hd.head_lemma
            self.head_upos = hd.head_upos
            self.head_feats = hd.head_feats
            self.n_leaves = self.left.n_leaves + self.right.n_leaves
            self.depth = 1 + max(self.left.depth, self.right.depth)
            self.n_holes = self.left.n_holes + self.right.n_holes
            self.lemma_bag = self.left.lemma_bag | self.right.lemma_bag

        self.orig_hash = self.content_hash if orig_hash is None else int(orig_hash)

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None

    @property
    def head(self) -> "SyntacticObject":
        if self.is_leaf:
            return self
        return self.left if self.head_left else self.right  # type: ignore[return-value]

    @property
    def dep(self) -> "SyntacticObject":
        if self.is_leaf:
            raise ValueError("Leaf has no dependent child")
        return self.right if self.head_left else self.left  # type: ignore[return-value]

    @property
    def head_idx(self) -> int:
        return 0 if self.head_left else 1

    def child(self, idx: int) -> "SyntacticObject":
        if self.is_leaf:
            raise IndexError("Leaf has no children")
        return self.left if idx == 0 else self.right  # type: ignore[return-value]

    def head_leaf(self) -> "SyntacticObject":
        cur = self
        while not cur.is_leaf:
            cur = cur.head
        return cur

    def feature_atoms(self) -> FrozenSet[str]:
        f = self.head_feats
        if not f or f == "_":
            return frozenset()
        return frozenset(p for p in f.split("|") if p)

    def iter_leaves(self, include_holes: bool = False) -> List["SyntacticObject"]:
        out: List[SyntacticObject] = []
        stack = [self]
        while stack:
            n = stack.pop()
            if n.is_leaf:
                if include_holes or not n.is_hole:
                    out.append(n)
            else:
                stack.append(n.right)  # type: ignore[arg-type]
                stack.append(n.left)  # type: ignore[arg-type]
        return out

    def with_copy_mark(self, is_copy: bool = True, orig_hash: Optional[int] = None) -> "SyntacticObject":
        """Clone node preserving orig_hash so copy-chain externalization suppresses lower copies."""
        oh = self.orig_hash if orig_hash is None else orig_hash
        return SyntacticObject(
            waveform=self.waveform,
            lemma_id=self.lemma_id,
            feats_id=self.feats_id,
            lemma=self.lemma,
            upos=self.upos,
            feats=self.feats,
            left=self.left,
            right=self.right,
            head_left=self.head_left,
            order_bit=self.order_bit,
            is_hole=self.is_hole,
            is_copy=is_copy,
            orig_hash=oh,
        )

    def bracket(self, show_feats: bool = False) -> str:
        if self.is_hole:
            return f"□:{self.head_upos}" if self.head_upos and self.head_upos != "ANY" else "□"
        if self.is_leaf:
            base = self.lemma or str(self.lemma_id)
            if show_feats and self.feats and self.feats != "_":
                return f"{base}[{self.feats}]"
            return base
        l_str = self.left.bracket(show_feats) + ("*" if self.head_left else "")  # type: ignore[union-attr]
        r_str = self.right.bracket(show_feats) + ("" if self.head_left else "*")  # type: ignore[union-attr]
        return "{" + l_str + " " + r_str + "}"

    def __repr__(self) -> str:
        return self.bracket()


def make_hole(dim: int, expected_upos: str = "ANY") -> SyntacticObject:
    """Create a typed context hole □ for Hopf contraction quotients T /^c T_v."""
    return SyntacticObject(
        waveform=np.zeros(dim, dtype=np.float64),
        is_hole=True,
        upos=expected_upos,
    )


HOLE = make_hole(64, "ANY")


def merge_nodes(
    head: SyntacticObject,
    dep: SyntacticObject,
    combiner: RenyiSemiringCombiner,
    order_bit: Optional[int] = None,
) -> SyntacticObject:
    """Binary Merge M(head, dep) = {head, dep} with centered Renyi-2 composed waveform.

    Canonical child storage: head is stored as `left` with `head_left=True` (cleanly tracking
    head-dependent projection; `content_hash` and `lemma_hash` remain strictly commutative!).
    """
    psi = combiner.combine(head.waveform, dep.waveform)
    return SyntacticObject(
        waveform=psi,
        left=head,
        right=dep,
        head_left=True,
        order_bit=order_bit,
    )


def hydrate_compact_tree(
    compact: Tuple,
    lexicon,
    upos_table: Sequence[str],
    wavelet_bank,
    combiner: RenyiSemiringCombiner,
) -> SyntacticObject:
    """Reconstruct a full SyntacticObject with centered Renyi-2 waveforms from a compact int tuple.

    Compact layout:
      - Leaf: (lemma_id: int, feats_id: int, upos_id: int)
      - Node: (head_compact: tuple, dep_compact: tuple, order_bit: Optional[int])
    """
    if isinstance(compact[0], int):
        lid, fid, uid = compact
        lemma = lexicon.lemma_string(lid)
        feats = lexicon.feats_string(fid)
        upos = upos_table[uid]
        psi = wavelet_bank.get_lexical_waveform(lid, fid, include_feats=True)
        return SyntacticObject(
            waveform=psi,
            lemma_id=lid,
            feats_id=fid,
            lemma=lemma,
            upos=upos,
            feats=feats,
        )
    head_c, dep_c, ob = compact
    h_so = hydrate_compact_tree(head_c, lexicon, upos_table, wavelet_bank, combiner)
    d_so = hydrate_compact_tree(dep_c, lexicon, upos_table, wavelet_bank, combiner)
    return merge_nodes(h_so, d_so, combiner, order_bit=ob)


class MinimalSearchNavigator:
    """Hopf coproduct quotients, Minimal Search distance, and context substitution."""

    @staticmethod
    def subtree_at(root: SyntacticObject, path: Path) -> SyntacticObject:
        cur = root
        for idx in path:
            cur = cur.child(idx)
        return cur

    @staticmethod
    def accessible_terms(root: SyntacticObject) -> List[Tuple[Path, SyntacticObject]]:
        """Acc(T): all non-root subconstituents (path, T_v) in BFS order (shallowest first = Minimal Search)."""
        out: List[Tuple[Path, SyntacticObject]] = []
        if root.is_leaf:
            return out
        queue: List[Tuple[Path, SyntacticObject]] = [((0,), root.left), ((1,), root.right)]  # type: ignore[list-item]
        head_ptr = 0
        while head_ptr < len(queue):
            path, node = queue[head_ptr]
            head_ptr += 1
            out.append((path, node))
            if not node.is_leaf:
                queue.append((path + (0,), node.left))  # type: ignore[arg-type]
                queue.append((path + (1,), node.right))  # type: ignore[arg-type]
        return out

    @staticmethod
    def movable_terms(root: SyntacticObject) -> List[Tuple[Path, SyntacticObject]]:
        """Non-trivial IM candidates (depth >= 2; moving a direct child of root is a self-loop)."""
        return [(p, n) for p, n in MinimalSearchNavigator.accessible_terms(root) if len(p) >= 2]

    @staticmethod
    def structural_distance(root: SyntacticObject, path: Path) -> int:
        """Minimal Search cost d_tree(root, v) = path length."""
        return len(path)

    @staticmethod
    def replace_at(
        root: SyntacticObject,
        path: Path,
        new_sub: SyntacticObject,
        combiner: RenyiSemiringCombiner,
    ) -> SyntacticObject:
        """Rebuild tree with subtree at `path` replaced, recomputing centered Renyi-2 waveforms bottom-up."""
        if not path:
            return new_sub
        idx = path[0]
        old_child = root.child(idx)
        new_child = MinimalSearchNavigator.replace_at(old_child, path[1:], new_sub, combiner)
        other = root.child(1 - idx)
        if root.head_idx == idx:
            head_node, dep_node = new_child, other
        else:
            head_node, dep_node = other, new_child
        return merge_nodes(head_node, dep_node, combiner, order_bit=root.order_bit)

    @staticmethod
    def quotient_deletion(
        root: SyntacticObject,
        path: Path,
        combiner: RenyiSemiringCombiner,
    ) -> SyntacticObject:
        """T /^d T_v: cut edge above v and contract the dangling unary parent vertex."""
        if not path:
            raise ValueError("Cannot take quotient at root")
        parent_path, idx = path[:-1], path[-1]
        parent = MinimalSearchNavigator.subtree_at(root, parent_path)
        sibling = parent.child(1 - idx)
        return MinimalSearchNavigator.replace_at(root, parent_path, sibling, combiner)

    @staticmethod
    def quotient_contraction(
        root: SyntacticObject,
        path: Path,
        combiner: RenyiSemiringCombiner,
    ) -> SyntacticObject:
        """T /^c T_v: replace T_v with a typed hole □ carrying T_v's syntactic head UPOS."""
        if not path:
            raise ValueError("Cannot contract root into a hole")
        tv = MinimalSearchNavigator.subtree_at(root, path)
        hole = make_hole(root.waveform.shape[0], expected_upos=tv.head_upos or "ANY")
        return MinimalSearchNavigator.replace_at(root, path, hole, combiner)

    @staticmethod
    def hole_path(ctx: SyntacticObject) -> Path:
        """Locate the unique hole □ in a Hopf context C = T /^c T_v."""
        if ctx.n_holes != 1:
            raise ValueError(f"Context must have exactly 1 hole, got {ctx.n_holes}")
        path: List[int] = []
        cur = ctx
        while not cur.is_leaf:
            if cur.left.n_holes > 0:  # type: ignore[union-attr]
                path.append(0)
                cur = cur.left  # type: ignore[assignment]
            else:
                path.append(1)
                cur = cur.right  # type: ignore[assignment]
        return tuple(path)

    @staticmethod
    def substitute(
        ctx: SyntacticObject,
        filler: SyntacticObject,
        combiner: RenyiSemiringCombiner,
    ) -> SyntacticObject:
        """Hopf substitution C[□ := filler]: inverse of the contraction coproduct Delta^c."""
        hp = MinimalSearchNavigator.hole_path(ctx)
        return MinimalSearchNavigator.replace_at(ctx, hp, filler, combiner)

    @staticmethod
    def coproduct(
        root: SyntacticObject,
        combiner: RenyiSemiringCombiner,
        form: str = "contraction",
    ) -> List[Tuple[Path, SyntacticObject, SyntacticObject]]:
        """Single-cut Hopf coproduct Delta(T) = sum_v T_v (x) (T / T_v).

        Returns list of (path, T_v, quotient_tree).
        """
        q_fn = (
            MinimalSearchNavigator.quotient_contraction
            if form == "contraction"
            else MinimalSearchNavigator.quotient_deletion
        )
        return [(p, tv, q_fn(root, p, combiner)) for p, tv in MinimalSearchNavigator.accessible_terms(root)]


@dataclass(frozen=True)
class Workspace:
    """Commutative syntactic workspace monoid W = T_1 |_| ... |_| T_k."""

    trees: Tuple[SyntacticObject, ...]

    @classmethod
    def from_iterable(cls, trees: Iterable[SyntacticObject]) -> "Workspace":
        return cls(tuple(trees))

    @property
    def b0(self) -> int:
        return len(self.trees)

    def apply_external_merge(
        self,
        idx_head: int,
        idx_dep: int,
        combiner: RenyiSemiringCombiner,
        order_bit: Optional[int] = None,
    ) -> "Workspace":
        """External Merge EM(T_head, T_dep) = {T_head, T_dep}."""
        if idx_head == idx_dep:
            raise ValueError("External Merge requires two distinct workspace components")
        head_t = self.trees[idx_head]
        dep_t = self.trees[idx_dep]
        merged = merge_nodes(head_t, dep_t, combiner, order_bit=order_bit)
        remaining = [t for i, t in enumerate(self.trees) if i not in (idx_head, idx_dep)]
        remaining.append(merged)
        return Workspace(tuple(remaining))

    def apply_internal_merge(
        self,
        tree_idx: int,
        path: Path,
        combiner: RenyiSemiringCombiner,
        keep_trace_copy: bool = False,
        order_bit: Optional[int] = 0,
    ) -> "Workspace":
        """Internal Merge IM(T, T_v) = {T /^d T_v, T_v} (or copy-chain variant when keep_trace_copy=True).

        By default uses the deletion quotient T /^d T_v so the moved term occurs only at the
        c-commanding landing site. When keep_trace_copy=True, retains the lower copy with
        shared orig_hash so PhaseExternalizer silences the lower copy cleanly (fixing Flaw #3).
        """
        target = self.trees[tree_idx]
        moved = MinimalSearchNavigator.subtree_at(target, path)
        if keep_trace_copy:
            lower_marked = moved.with_copy_mark(is_copy=True, orig_hash=moved.orig_hash)
            remainder = MinimalSearchNavigator.replace_at(target, path, lower_marked, combiner)
            upper_marked = moved.with_copy_mark(is_copy=False, orig_hash=moved.orig_hash)
        else:
            remainder = MinimalSearchNavigator.quotient_deletion(target, path, combiner)
            upper_marked = moved
        merged = merge_nodes(remainder, upper_marked, combiner, order_bit=order_bit)
        new_trees = list(self.trees)
        new_trees[tree_idx] = merged
        return Workspace(tuple(new_trees))

    def apply_lexical_selection(self, item: SyntacticObject) -> "Workspace":
        """Dynamic Selection: introduce a new lexical item or constituent into the workspace."""
        return Workspace(self.trees + (item,))
