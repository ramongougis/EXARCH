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
# core/merge.py — syntactic objects, workspaces, Merkle identity, Hopf coproduct, Merge

"""Algebraic substrate of EXARCH (README §3.A–B, §4).

Notation follows Marcolli–Chomsky–Berwick, *Mathematical Structure of Syntactic
Merge* (2025, arXiv:2305.18278) and Marcolli–Skigin, *Merge on workspaces as
Hopf algebra Markov chain* (2025, arXiv:2512.18861):

    SO_0     lexical items = (lemma rank, feature-bundle rank)           -> Leaf
    SO       = Magma_{c,na}(SO_0, M): full binary rooted non-planar trees -> Node
             M(T, T') = {T, T'}  (commutative, non-associative)
    WS       workspaces = forests F = T_1 ⊔ ... ⊔ T_r                     -> Workspace
    Acc(T)   accessible terms: T_v for every non-root vertex v (leaves included)
    Δ^d(T)   = Σ_v T_v ⊗ T/^d T_v   deletion coproduct: cut the edge above v and
             contract the unary vertex, so the quotient is again a full binary tree
    Δ^c(T)   = Σ_v T_v ⊗ T/^c T_v   contraction coproduct: T_v collapsed to a
             trace leaf — here the HOLE, i.e. a context with one hole
    M_{S,S'} = ⊔ ∘ (B ⊗ id) ∘ δ_{S,S'} ∘ Δ
             External Merge: S, S' distinct components of F  -> {S, S'} ⊔ rest
             Internal Merge: S' = T_v ∈ Acc(T), S = T/^d T_v -> {T_v, T/^d T_v} ⊔ rest

Identity is content (README §1, §3.B):

    hash(leaf)   = H(lemma, feats)
    hash({a, b}) = H(sort(hash(a), hash(b)))      # the sort implements commutativity

128-bit xxh3 (blake2b fallback) keeps collision risk negligible around 1e9 nodes.

The head function (Marcolli–Skigin, "head function" definition) is side information:
it is NOT part of the content hash. `dhash` (decorated hash) folds the head bits in
and is what the storage DAG and the fragment inventory intern by, so storage sharing
never conflates two head assignments of the same unordered tree.

`Leaf.inst` is an optional occurrence index within a statement (README §4.5:
"occurrence-indexed within statements"). It is never hashed; the externalization
layer uses it to recover surface positions.
"""

from __future__ import annotations

from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

try:  # 128-bit content hashing
    import xxhash

    def _h128(data: bytes) -> int:
        return xxhash.xxh3_128_intdigest(data)

    HASH_IMPL = "xxh3_128"
except ImportError:  # pragma: no cover - exercised only without xxhash
    import hashlib

    def _h128(data: bytes) -> int:
        return int.from_bytes(hashlib.blake2b(data, digest_size=16).digest(), "little")

    HASH_IMPL = "blake2b_128"

HASH_BITS = 128

_TAG_LEAF = b"\x00"
_TAG_NODE = b"\x01"
_TAG_HOLE = b"\x02"
_TAG_DECO = b"\x03"
_TAG_PLANAR = b"\x04"


def _u64(x: int) -> bytes:
    return int(x).to_bytes(8, "little", signed=False)


def _u128(x: int) -> bytes:
    return int(x).to_bytes(16, "little", signed=False)


def leaf_hash(lemma: int, feats: int) -> int:
    """hash(leaf) = H(lemma, features)."""
    return _h128(_TAG_LEAF + _u64(lemma) + _u64(feats))


def pair_hash(h1: int, h2: int) -> int:
    """hash({a, b}) = H(sort(hash(a), hash(b))) — order-free by construction."""
    if h1 > h2:
        h1, h2 = h2, h1
    return _h128(_TAG_NODE + _u128(h1) + _u128(h2))


HOLE_HASH = _h128(_TAG_HOLE)


def _deco_hash(content: int, head_left: bool, left_d: int, right_d: int) -> int:
    return _h128(_TAG_DECO + _u128(content) + bytes([1 if head_left else 0]) + _u128(left_d) + _u128(right_d))


Path = Tuple[int, ...]


# ==============================================================================
# 1. SYNTACTIC OBJECTS
# ==============================================================================

class SO:
    """Base class of syntactic objects. Equality and hashing are by decorated hash."""

    __slots__ = ()
    is_leaf = False
    is_hole = False

    def __eq__(self, other) -> bool:
        return isinstance(other, SO) and self.dhash == other.dhash

    def __ne__(self, other) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:
        return self.dhash & 0xFFFFFFFFFFFFFFFF


class Leaf(SO):
    """SO_0 element: (lemma rank, feature-bundle rank). `inst` = occurrence index (unhashed)."""

    __slots__ = ("lemma", "feats", "hash", "inst")
    is_leaf = True
    n_leaves = 1
    depth = 0
    n_internal = 0
    n_holes = 0

    def __init__(self, lemma: int, feats: int, inst: Optional[int] = None):
        self.lemma = int(lemma)
        self.feats = int(feats)
        self.inst = inst
        self.hash = leaf_hash(self.lemma, self.feats)

    @property
    def dhash(self) -> int:
        return self.hash

    def __repr__(self) -> str:
        return f"Leaf({self.lemma},{self.feats})" if self.inst is None else f"Leaf({self.lemma},{self.feats}@{self.inst})"


class Hole(SO):
    """Trace leaf of the contraction coproduct Δ^c: the hole of a context fragment."""

    __slots__ = ()
    is_leaf = True
    is_hole = True
    n_leaves = 1
    depth = 0
    n_internal = 0
    n_holes = 1
    hash = HOLE_HASH
    inst = None

    @property
    def dhash(self) -> int:
        return HOLE_HASH

    def __repr__(self) -> str:
        return "□"


HOLE = Hole()


class Node(SO):
    """Merge of two syntactic objects: M(head, dep) = {head, dep}.

    Children are stored in canonical order (by content hash, then decorated hash), so
    `left`/`right` carry no linguistic meaning; `head_left` records which canonical
    child is the head (side information, excluded from `hash`, included in `dhash`).
    """

    __slots__ = ("left", "right", "head_left", "hash", "dhash", "n_leaves", "depth", "n_internal", "n_holes")

    def __init__(self, head: SO, dep: SO):
        if (head.hash, head.dhash) <= (dep.hash, dep.dhash):
            self.left, self.right, self.head_left = head, dep, True
        else:
            self.left, self.right, self.head_left = dep, head, False
        self.hash = pair_hash(self.left.hash, self.right.hash)
        self.dhash = _deco_hash(self.hash, self.head_left, self.left.dhash, self.right.dhash)
        self.n_leaves = self.left.n_leaves + self.right.n_leaves
        self.depth = 1 + max(self.left.depth, self.right.depth)
        self.n_internal = 1 + self.left.n_internal + self.right.n_internal
        self.n_holes = self.left.n_holes + self.right.n_holes

    @property
    def head(self) -> SO:
        return self.left if self.head_left else self.right

    @property
    def dep(self) -> SO:
        return self.right if self.head_left else self.left

    @property
    def head_idx(self) -> int:
        return 0 if self.head_left else 1

    def child(self, idx: int) -> SO:
        return self.left if idx == 0 else self.right

    def __repr__(self) -> str:
        return bracket(self)


def merge(head: SO, dep: SO) -> Node:
    """External Merge M(head, dep) = {head, dep}; the head is recorded as side information."""
    return Node(head, dep)


def n_accessible(so: SO) -> int:
    """#Acc(T): number of non-root vertices (= 2·#leaves − 2 for a full binary tree)."""
    return 0 if so.is_leaf else 2 * so.n_leaves - 2


def bracket(so: SO, lemma_name: Optional[Callable[[int], str]] = None) -> str:
    """Bracket string in canonical child order; the head child is marked with a trailing '*'."""
    if so.is_hole:
        return "□"
    if so.is_leaf:
        return lemma_name(so.lemma) if lemma_name else f"{so.lemma}:{so.feats}"
    l = bracket(so.left, lemma_name) + ("*" if so.head_left else "")
    r = bracket(so.right, lemma_name) + ("" if so.head_left else "*")
    return "{" + l + " " + r + "}"


# ==============================================================================
# 2. TRAVERSALS
# ==============================================================================

def leaves(so: SO) -> List[SO]:
    """Leaves in canonical pre-order (holes included)."""
    out: List[SO] = []
    stack = [so]
    while stack:
        s = stack.pop()
        if s.is_leaf:
            out.append(s)
        else:
            stack.append(s.right)
            stack.append(s.left)
    return out


def positions(so: SO) -> List[int]:
    """Sorted occurrence indices of the leaves (requires `inst` on every leaf)."""
    out = []
    for l in leaves(so):
        if l.is_hole:
            continue
        if l.inst is None:
            raise ValueError("positions() needs occurrence-indexed leaves (Leaf.inst)")
        out.append(l.inst)
    out.sort()
    return out


def subtree_at(so: SO, path: Path) -> SO:
    for i in path:
        so = so.child(i)
    return so


def accessible_terms(so: SO) -> List[Tuple[Path, SO]]:
    """Acc(T) as (path, T_v) for every non-root vertex v, in canonical pre-order.

    This enumeration order is the one the Internal-Merge action IM(k) indexes into.
    """
    out: List[Tuple[Path, SO]] = []
    if so.is_leaf:
        return out
    stack: List[Tuple[Path, SO]] = [((1,), so.right), ((0,), so.left)]
    while stack:
        path, s = stack.pop()
        out.append((path, s))
        if not s.is_leaf:
            stack.append((path + (1,), s.right))
            stack.append((path + (0,), s.left))
    return out


def movable_terms(so: SO) -> List[Tuple[Path, SO]]:
    """Accessible terms that Internal Merge can move non-trivially: proper descendants of the
    root's children (path length ≥ 2), in canonical pre-order. Moving a direct child of the
    root returns the same unordered tree ({T/^d T_v, T_v} = T), a self-loop on content, so it
    is excluded from the IM action set. This is the enumeration IM(k) indexes into."""
    return [(path, s) for path, s in accessible_terms(so) if len(path) >= 2]


def n_movable(so: SO) -> int:
    """#movable terms = #Acc(T) − 2 for an internal node, 0 for a leaf."""
    return 0 if so.is_leaf else n_accessible(so) - 2


def recent_movable_terms(so: SO) -> List[Tuple[Path, SO]]:
    """The movable terms in the order the transition system's IM(k) indexes them: most recently
    built first under head-first construction (head subtree, dependent subtree, then the vertex).
    Same set as `movable_terms`; the canonical pre-order there follows content hashes, which a model
    reading the derivation cannot see, while recency is a function of the derivation itself."""
    out: List[Tuple[Path, SO]] = []
    stack: List[Tuple[SO, Path, bool]] = [(so, (), False)]
    while stack:
        s, path, expanded = stack.pop()
        if s.is_leaf or expanded:
            if len(path) >= 2:
                out.append((path, s))
            continue
        stack.append((s, path, True))
        stack.append((s.dep, path + (1 - s.head_idx,), False))
        stack.append((s.head, path + (s.head_idx,), False))
    out.reverse()
    return out


def internal_postorder(so: SO) -> List[Node]:
    """Internal nodes, children before parents, head child's subtree before the dependent's.

    The transition system creates fragment nodes in exactly this order, so the
    externalization decisions of a fragment action line up with it.
    """
    out: List[Node] = []

    def rec(s: SO) -> None:
        if s.is_leaf:
            return
        rec(s.head)
        rec(s.dep)
        out.append(s)

    rec(so)
    return out


# ==============================================================================
# 3. HOPF COPRODUCT, QUOTIENTS, MERGE OPERATIONS
# ==============================================================================

def replace_at(so: SO, path: Path, new_sub: SO) -> SO:
    """Rebuild `so` with the subtree at `path` replaced; head assignments are preserved."""
    if not path:
        return new_sub
    idx = path[0]
    old_child = so.child(idx)
    new_child = replace_at(old_child, path[1:], new_sub)
    other = so.child(1 - idx)
    child_is_head = (so.head_idx == idx)
    return Node(new_child, other) if child_is_head else Node(other, new_child)


def quotient_deletion(so: SO, path: Path) -> SO:
    """T /^d T_v: cut the edge above v, then contract the unary vertex (Δ^d quotient)."""
    if not path:
        raise ValueError("the root is not an accessible term")
    parent_path, idx = path[:-1], path[-1]
    parent = subtree_at(so, parent_path)
    sibling = parent.child(1 - idx)
    return replace_at(so, parent_path, sibling)


def quotient_contraction(so: SO, path: Path) -> SO:
    """T /^c T_v: T_v collapsed to a trace leaf (Δ^c quotient) — a context with one hole."""
    if not path:
        raise ValueError("the root is not an accessible term")
    return replace_at(so, path, HOLE)


def hole_path(ctx: SO) -> Path:
    """Path of the unique hole of a context."""
    if ctx.n_holes != 1:
        raise ValueError(f"context must have exactly one hole, found {ctx.n_holes}")
    path: List[int] = []
    s = ctx
    while not s.is_leaf:
        if s.left.n_holes:
            path.append(0)
            s = s.left
        else:
            path.append(1)
            s = s.right
    return tuple(path)


def substitute(ctx: SO, filler: SO) -> SO:
    """Fill the hole of a context: the inverse of Δ^c on one term, ctx[□ := filler]."""
    return replace_at(ctx, hole_path(ctx), filler)


def coproduct(so: SO, form: str = "deletion", include_primitive: bool = False) -> List[Tuple[Optional[SO], Optional[SO]]]:
    """Single-cut coproduct Δ(T) = Σ_v T_v ⊗ T/T_v over all accessible terms.

    form="deletion"     Δ^d: quotient contracts the dangling vertex (full binary tree)
    form="contraction"  Δ^c: quotient keeps a HOLE where T_v was (context)
    include_primitive   also return (1, T) and (T, 1), with 1 (empty workspace) as None
    """
    if form == "deletion":
        q = quotient_deletion
    elif form == "contraction":
        q = quotient_contraction
    else:
        raise ValueError(form)
    terms: List[Tuple[Optional[SO], Optional[SO]]] = []
    if include_primitive:
        terms.append((None, so))
    terms.extend((tv, q(so, path)) for path, tv in accessible_terms(so))
    if include_primitive:
        terms.append((so, None))
    return terms


def internal_merge(so: SO, k: Optional[int] = None, path: Optional[Path] = None) -> Node:
    """Internal Merge on one component: {T/^d T_v, T_v}, head = the remainder T/^d T_v.

    Select the term either by 1-based index `k` into `movable_terms(so)` or by explicit
    `path` (any non-root vertex; a root child gives back T's content).
    """
    if path is None:
        if k is None or k < 1:
            raise ValueError("internal_merge needs k >= 1 or a path")
        mov = movable_terms(so)
        if k > len(mov):
            raise ValueError(f"IM index {k} exceeds #movable = {len(mov)}")
        path, tv = mov[k - 1]
    else:
        tv = subtree_at(so, path)
    return Node(quotient_deletion(so, path), tv)


class Workspace:
    """A forest F = T_1 ⊔ ... ⊔ T_r with the Merge moves available from it.

    `merge_options()` enumerates the out-edges of the Merge graph of Marcolli–Skigin
    restricted to External and Internal Merge (Sideward/countercyclic terms of the
    coproduct are excluded, as Minimal Search does): one EM edge per unordered pair of
    components and one IM edge per movable term of each component (root children are
    content self-loops and are left out).
    """

    def __init__(self, components: Iterable[SO] = ()):
        self.components: List[SO] = list(components)

    @property
    def b0(self) -> int:
        return len(self.components)

    @property
    def n_acc(self) -> int:
        return sum(n_accessible(c) for c in self.components)

    @property
    def size(self) -> int:
        """σ(F) = b_0(F) + #Acc(F) (Marcolli–Chomsky–Berwick Prop. 2.17)."""
        return self.b0 + self.n_acc

    def merge_options(self, allow_internal: bool = True) -> List[Tuple]:
        opts: List[Tuple] = []
        n = len(self.components)
        for i in range(n):
            for j in range(i + 1, n):
                opts.append(("EM", i, j))
        if allow_internal:
            for i, c in enumerate(self.components):
                for path, _ in movable_terms(c):
                    opts.append(("IM", i, path))
        return opts

    def apply(self, move: Tuple, head_first: bool = True) -> "Workspace":
        kind = move[0]
        comps = list(self.components)
        if kind == "EM":
            _, i, j = move
            a, b = comps[i], comps[j]
            new = Node(a, b) if head_first else Node(b, a)
            comps = [c for k, c in enumerate(comps) if k not in (i, j)] + [new]
        elif kind == "IM":
            _, i, path = move
            comps[i] = internal_merge(comps[i], path=path)
        else:
            raise ValueError(kind)
        return Workspace(comps)

    def __repr__(self) -> str:
        return " ⊔ ".join(bracket(c) for c in self.components) or "1"


# ==============================================================================
# 4. HASH-CONSED DAG
# ==============================================================================

class Dag:
    """Hash-consed store: each distinct (decorated) constituent kept once.

    Interning is by `dhash`, so identical trees with identical head assignments share
    one object, while content statistics (`hash`) remain available per node.
    """

    def __init__(self):
        self._table: Dict[int, SO] = {}
        self.n_internal_seen = 0
        self.n_leaves_seen = 0

    def intern(self, so: SO) -> SO:
        self.n_internal_seen += so.n_internal
        self.n_leaves_seen += so.n_leaves
        return self._intern(so)

    def _intern(self, so: SO) -> SO:
        existing = self._table.get(so.dhash)
        if existing is not None:
            return existing
        if so.is_leaf:
            self._table[so.dhash] = so
            return so
        head = self._intern(so.head)
        dep = self._intern(so.dep)
        node = so if (head is so.head and dep is so.dep) else Node(head, dep)
        self._table[node.dhash] = node
        return node

    def __contains__(self, so: SO) -> bool:
        return so.dhash in self._table

    def __len__(self) -> int:
        return len(self._table)

    @property
    def n_distinct_internal(self) -> int:
        return sum(1 for s in self._table.values() if not s.is_leaf)

    @property
    def n_distinct_leaves(self) -> int:
        return sum(1 for s in self._table.values() if s.is_leaf)

    @property
    def dedup_ratio(self) -> float:
        """Internal nodes before / after hash-consing (README Phase 1 metric)."""
        return self.n_internal_seen / max(1, self.n_distinct_internal)

    def content_hashes(self) -> set:
        return {s.hash for s in self._table.values() if not s.is_leaf}


# ==============================================================================
# 5. SERIALIZATION
# ==============================================================================

def so_to_json(so: SO) -> list:
    """Nested-list form: ["L", lemma, feats] | ["H"] | ["N", head, dep]. Occurrence indices are dropped."""
    if so.is_hole:
        return ["H"]
    if so.is_leaf:
        return ["L", so.lemma, so.feats]
    return ["N", so_to_json(so.head), so_to_json(so.dep)]


def so_from_json(j: Sequence) -> SO:
    tag = j[0]
    if tag == "H":
        return HOLE
    if tag == "L":
        return Leaf(j[1], j[2])
    if tag == "N":
        return Node(so_from_json(j[1]), so_from_json(j[2]))
    raise ValueError(f"bad SO json tag {tag!r}")


# ==============================================================================
# 6. DEPENDENCY → MERGE CONVERSION (deterministic, regenerated, not stored)
# ==============================================================================

# Head-first slot frame (README §3.A, §4.2), applied projectively: on each side of the head,
# dependents merge innermost first (surface adjacency); these priorities decide how the left
# and right sequences interleave (lower first). The README names the eight lattice slots
# VERB ADV OBJ ADJ_O SUBJ ADJ_S OBL DET; ADJ_O and ADJ_S collapse to one ADJ priority here
# because the noun they modify is already the head they attach to. UD labels the frame does
# not name get the trailing priorities AUX (T/v functional heads, after the subject),
# CASE/MARK/CC (P and C, after DET), OTHER and PUNCT. This table is a Phase-1 freeze decision;
# override it per config, never silently.
DEFAULT_SLOT_PRIORITY: Dict[str, int] = {
    "advmod": 1, "neg": 1,
    "obj": 2, "iobj": 2, "xcomp": 2, "ccomp": 2,
    "amod": 3, "nummod": 3, "compound": 3, "flat": 3, "fixed": 3, "appos": 3, "acl": 3, "nmod": 3,
    "nsubj": 4, "csubj": 4, "expl": 4,
    "aux": 5, "cop": 5,
    "obl": 6, "advcl": 6, "dislocated": 6,
    "det": 7, "clf": 7,
    "case": 8, "mark": 8, "cc": 8,
    "conj": 9, "parataxis": 9, "list": 9, "orphan": 9, "goeswith": 9, "reparandum": 9,
    "dep": 9, "vocative": 9, "discourse": 9,
    "punct": 10,
}
DEFAULT_PRIORITY_UNKNOWN = 9
SLOT_NAMES = {1: "ADV", 2: "OBJ", 3: "ADJ", 4: "SUBJ", 5: "AUX", 6: "OBL", 7: "DET", 8: "CASE", 9: "OTHER", 10: "PUNCT"}


def base_deprel(rel: str) -> str:
    return rel.split(":", 1)[0]


def dependency_to_merge(
    heads: Sequence[int],
    deprels: Sequence[str],
    lemma_ids: Sequence[int],
    feats_ids: Sequence[int],
    slot_priority: Optional[Dict[str, int]] = None,
    unknown_priority: Optional[int] = None,
) -> List[SO]:
    """Dependency tree → unordered binary Merge tree(s), one per root (a forest if several).

    heads[i]  0-based index of token i's head, or -1 for a root
    Binarization (projective slot frame): on each side of a head, dependents merge innermost
    first; between the next left and the next right candidate, the lower slot priority merges
    first, ties to the nearer one, then to the right. Innermost-first per side makes the surface
    order of every projective sentence one of the tree's 2^(n-1) planar embeddings (MCB
    Lemma 1.13.5), i.e. exactly recoverable from one order bit per vertex. Leaves carry
    inst = surface index.
    """
    n = len(heads)
    if not (len(deprels) == len(lemma_ids) == len(feats_ids) == n):
        raise ValueError("heads, deprels, lemma_ids, feats_ids must have equal length")
    pr = DEFAULT_SLOT_PRIORITY if slot_priority is None else slot_priority
    unk = DEFAULT_PRIORITY_UNKNOWN if unknown_priority is None else unknown_priority
    children: List[List[int]] = [[] for _ in range(n)]
    roots: List[int] = []
    for i, h in enumerate(heads):
        if h < 0:
            roots.append(i)
        else:
            children[h].append(i)

    def prio(d: int) -> int:
        return pr.get(base_deprel(deprels[d]), unk)

    def build(i: int) -> SO:
        so: SO = Leaf(lemma_ids[i], feats_ids[i], inst=i)
        left = sorted((d for d in children[i] if d < i), key=lambda d: i - d)     # innermost first
        right = sorted((d for d in children[i] if d > i), key=lambda d: d - i)
        li = ri = 0
        while li < len(left) or ri < len(right):
            take_left = ri >= len(right) or (
                li < len(left) and (prio(left[li]), i - left[li]) < (prio(right[ri]), right[ri] - i))
            if take_left:
                d, li = left[li], li + 1
            else:
                d, ri = right[ri], ri + 1
            so = Node(so, build(d))
        return so

    return [build(r) for r in roots]


# ==============================================================================
# 7. PLANARIZATION: externalization as one order bit per vertex (MCB §1.12–1.13, §3.4)
# ==============================================================================

# A planar embedding of a binary tree is one left/right choice per internal vertex, so a tree
# with n leaves has 2^(n-1) word orders (MCB Lemmas 1.13.4–1.13.5). Here the bit says where
# the dependent's block goes relative to the head's block.
DEP_BEFORE, DEP_AFTER = 0, 1


def leaf_spans(root: SO) -> Dict[int, Tuple[int, int]]:
    """id(node) → (min, max) surface position of its leaves, for every node of an
    occurrence-indexed tree (one pass; used to compute order bits without re-walking yields)."""
    spans: Dict[int, Tuple[int, int]] = {}
    stack: List[Tuple[SO, bool]] = [(root, False)]
    while stack:
        s, expanded = stack.pop()
        if s.is_leaf:
            if s.inst is None:
                raise ValueError("leaf_spans needs occurrence-indexed leaves (Leaf.inst)")
            spans[id(s)] = (s.inst, s.inst)
        elif expanded:
            a, b = spans[id(s.left)], spans[id(s.right)]
            spans[id(s)] = (min(a[0], b[0]), max(a[1], b[1]))
        else:
            stack.extend([(s, True), (s.right, False), (s.left, False)])
    return spans


def _span(s: SO, spans: Optional[Dict[int, Tuple[int, int]]]) -> Tuple[int, int]:
    sp = spans.get(id(s)) if spans is not None else None
    if sp is None:
        pos = [l.inst for l in leaves(s) if not l.is_hole]
        if not pos or any(p is None for p in pos):
            raise ValueError("order bits need occurrence-indexed leaves (Leaf.inst)")
        sp = (min(pos), max(pos))
    return sp


def order_bit(node: Node, spans: Optional[Dict[int, Tuple[int, int]]] = None) -> int:
    """DEP_BEFORE if every leaf of the dependent precedes every leaf of the head, DEP_AFTER if
    every one follows, −1 if they interleave (no planar embedding gives this order: residue)."""
    h, d = _span(node.head, spans), _span(node.dep, spans)
    if d[1] < h[0]:
        return DEP_BEFORE
    if d[0] > h[1]:
        return DEP_AFTER
    return -1


def planar_bits(node: SO, spans: Optional[Dict[int, Tuple[int, int]]] = None,
                exclude: Optional[SO] = None) -> Tuple[int, ...]:
    """Order bits of `node`'s internal vertices in head-first post-order (the order fragments are
    instantiated in), skipping the subtree `exclude` (the hole of a context)."""
    out: List[int] = []

    def rec(s: SO) -> None:
        if s is exclude or s.is_leaf:
            return
        rec(s.head)
        rec(s.dep)
        out.append(order_bit(s, spans))

    rec(node)
    return tuple(out)


def count_nonplanar(so: SO) -> int:
    """Internal vertices of an occurrence-indexed tree whose surface order interleaves (bit −1)."""
    if so.is_leaf:
        return 0
    spans = leaf_spans(so)
    return sum(order_bit(n, spans) < 0 for n in internal_postorder(so))


def plan_movement(root: SO, max_index: int, max_moves: int = 4) -> Tuple[SO, List[Tuple[SO, FrozenSet[int]]]]:
    """Internal Merge for crossing dependents: a statement whose surface order no planar embedding
    gives is derived with each displaced term built in its base position and then moved by IM to the
    edge of a constituent that contains it.

    Bottom-up in derivation order (head-first post-order), at every vertex whose yield is contiguous
    (a landing site must be, for the statement to become planar) and that still contains crossing
    vertices, take the IM(k), k ≤ `max_index` in `recent_movable_terms` order, that leaves the fewest
    crossing vertices, as long as that number falls; at most `max_moves` per statement. Returns the
    derived tree and the moves in firing order: (vertex of `root` right after whose construction IM
    fires, occurrence ids of the moved term). A planar statement returns (root, []); crossings no
    move removes stay residue."""
    if count_nonplanar(root) == 0:
        return root, []
    spans = leaf_spans(root)
    moves: List[Tuple[SO, FrozenSet[int]]] = []

    def rec(node: SO) -> Tuple[SO, int]:
        if node.is_leaf:
            return node, 0
        h, bh = rec(node.head)
        d, bd = rec(node.dep)
        cur = node if (h is node.head and d is node.dep) else Node(h, d)
        bad = bh + bd + int(order_bit(cur) < 0)
        lo, hi = spans[id(node)]
        if hi - lo + 1 != node.n_leaves:
            return cur, bad
        while bad and len(moves) < max_moves:
            best = None
            for path, tv in recent_movable_terms(cur)[:max_index]:
                cand = Node(quotient_deletion(cur, path), tv)
                c = count_nonplanar(cand)
                if c < bad and (best is None or c < best[0]):
                    best = (c, cand, tv)
            if best is None:
                break
            bad, cur, tv = best
            moves.append((node, frozenset(l.inst for l in leaves(tv))))
        return cur, bad

    derived, _ = rec(root)
    return derived, moves


def order_bit_excluding(node: Node, excluded: Sequence[FrozenSet[int]]) -> Optional[int]:
    """The order bit of a vertex built while terms inside it still wait to move (`excluded`: their
    occurrence ids, in firing order): the leaves of every pending moved term strictly inside `node`
    are left out (they will not be here in the surface order). Containment is judged after the
    earlier moves, so a vertex that becomes a later move's whole term once an earlier move took a
    word out of it keeps its bit. None when one side is entirely such leaves: that vertex is
    contracted when the term moves, so its bit decides nothing."""
    own = {l.inst for l in leaves(node)}
    ex = set()
    for v in excluded:
        if v < own:
            ex |= v
            own -= v
    if not ex:
        return order_bit(node)
    h = [l.inst for l in leaves(node.head) if l.inst not in ex]
    d = [l.inst for l in leaves(node.dep) if l.inst not in ex]
    if not h or not d:
        return None
    if max(d) < min(h):
        return DEP_BEFORE
    if min(d) > max(h):
        return DEP_AFTER
    return -1


def planar_key(dhash: int, bits: Sequence[int]) -> int:
    """128-bit identity of an ordered fragment: decorated hash plus its order bits (each 0 or 1)."""
    if any(b not in (DEP_BEFORE, DEP_AFTER) for b in bits):
        raise ValueError("planar keys take order bits 0/1 only")
    return _h128(_TAG_PLANAR + _u128(dhash) + bytes(bits))
