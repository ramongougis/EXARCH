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
# smoke_test.py — CPU checks for every component before anything touches a paid GPU
#
#   python tools/smoke_test.py            all checks (~1–2 min on CPU; the last one trains a toy model)
#   python tools/smoke_test.py --quick    skip the toy training run

import math
import random
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # tools/ scripts import core/ and model.py from the repo root

from core.merge import (
    DEP_AFTER, DEP_BEFORE, HOLE, Dag, Leaf, Node, Workspace, accessible_terms, bracket, coproduct, count_nonplanar,
    dependency_to_merge, hole_path, internal_merge, internal_postorder, leaf_spans, leaves, merge, movable_terms,
    n_accessible, n_movable, order_bit, pair_hash, plan_movement, planar_bits, planar_key, quotient_contraction,
    quotient_deletion, recent_movable_terms, so_from_json, so_to_json, substitute,
)
from core.corpus import Lexicon, RealizationTable, Sentence, Token, read_conllu, realize_tokens, sentence_to_trees
from core.phi import (
    CompositionPlan, ConstituentTable, LexicalWavelets, MergeCombiner, bracketing_margin_loss, compose, compose_so, haar_analysis,
    haar_synthesis, interior_fraction, renyi2_add, scale_band_energy, shannon_add,
)
from core.actions import (
    MODE_TREE, ActionLayout, ActionSpaceConfig, FragmentInventory, PieceTable, TransitionState, build_class_valid_table,
    collate, collate_arrays, encode_state, linearize, replay, sequence_to_arrays, split_at_statements, statement_groups,
)
from core.baseline import TokenLM, TokenLMConfig, body_params, pick_width
from core.residue import ResidueCoder, rebuilt_order
from core.corpus import group_by_document, open_text
from model import EXARCH, EXARCHConfig, bits_per_char

torch.set_num_threads(max(1, torch.get_num_threads()))


def ok(msg: str) -> None:
    print(f"  ok  {msg}")


# ------------------------------------------------------------------------------
# toy corpus: a tiny English generator with UD heads, so no parser is needed here
# ------------------------------------------------------------------------------

DETS = ["the", "a"]
ADJS = ["big", "small", "old", "red"]
NOUNS = ["dog", "cat", "bird", "fish", "girl", "boy"]
VERBS = [("chased", "chase"), ("saw", "see"), ("liked", "like"), ("found", "find")]
ADVS = ["quickly", "quietly"]
RARE = ["zorbflax", "quimbleton", "ærøskøbing"]  # exercise UNK + UTF-8 spell-out


def toy_sentence(rng: random.Random) -> Sentence:
    toks = []

    def add(form, lemma, upos, feats, head, deprel):
        toks.append(Token(len(toks), form, lemma, upos, feats, head, deprel))
        return len(toks) - 1

    def np_(head_of, rel):
        d = add(rng.choice(DETS), None, "DET", "Definite=Def|PronType=Art", None, "det")
        a = add(rng.choice(ADJS), None, "ADJ", "Degree=Pos", None, "amod") if rng.random() < 0.5 else None
        noun = rng.choice(NOUNS) if rng.random() > 0.08 else rng.choice(RARE)
        n = add(noun, noun, "NOUN", "Number=Sing", head_of, rel)
        toks[d].head, toks[d].lemma = n, toks[d].form
        if a is not None:
            toks[a].head, toks[a].lemma = n, toks[a].form
        return n

    subj = np_(None, "nsubj")
    form, lemma = rng.choice(VERBS)
    v = add(form, lemma, "VERB", "Mood=Ind|Tense=Past|VerbForm=Fin", -1, "root")
    toks[subj].head = v
    if rng.random() < 0.8:
        np_(v, "obj")
    if rng.random() < 0.5:
        adv = rng.choice(ADVS)
        add(adv, adv, "ADV", "_", v, "advmod")
    add(".", ".", "PUNCT", "_", v, "punct")
    s = Sentence(toks)
    s.text = " ".join(t.form for t in toks)
    return s


def toy_corpus(n: int, seed: int = 0):
    rng = random.Random(seed)
    return [toy_sentence(rng) for _ in range(n)]


# ------------------------------------------------------------------------------
# 1. algebra
# ------------------------------------------------------------------------------

def test_algebra():
    a, b, c, d = Leaf(1, 0), Leaf(2, 0), Leaf(3, 1), Leaf(4, 0)
    # commutativity by content, head as side information
    ab, ba = merge(a, b), merge(b, a)
    assert ab.hash == ba.hash and ab.dhash != ba.dhash
    assert ab.head is a and ba.head is b
    assert merge(a, b).hash == merge(a, b).hash
    # non-associativity: different bracketings → different content hashes
    assert merge(merge(a, b), c).hash != merge(a, merge(b, c)).hash
    assert merge(merge(a, b), c).hash == merge(c, merge(b, a)).hash
    ok("content hash: commutative, bracketing-sensitive; dhash carries the head")

    T = merge(merge(a, b), merge(c, d))          # {{a,b},{c,d}}
    acc = accessible_terms(T)
    assert len(acc) == n_accessible(T) == 2 * T.n_leaves - 2 == 6
    # Δ^d: every quotient is a full binary tree with the complementary leaf count
    for tv, q in coproduct(T, "deletion"):
        assert q.n_leaves == T.n_leaves - tv.n_leaves and q.n_holes == 0
        assert q.is_leaf or (q.left.n_leaves + q.right.n_leaves == q.n_leaves)
    # Δ^c: one hole, and substitution inverts it
    for tv, q in coproduct(T, "contraction"):
        assert q.n_holes == 1
        assert substitute(q, tv).dhash == T.dhash
    prim = coproduct(T, "deletion", include_primitive=True)
    assert prim[0] == (None, T) and prim[-1] == (T, None) and len(prim) == 8
    ok("coproduct Δ^d / Δ^c: 2n−2 terms, deletion quotients full binary, contraction quotients invert by substitution")

    # quotient of a leaf child of the root collapses the root (T/^d a = {c,d} when T = {a,{c,d}})
    T2 = merge(a, merge(c, d))
    path_a = [p for p, s in accessible_terms(T2) if s is a][0]
    assert quotient_deletion(T2, path_a).dhash == merge(c, d).dhash
    assert quotient_contraction(T2, path_a).n_holes == 1 and hole_path(quotient_contraction(T2, path_a)) == path_a
    ok("deletion quotient contracts the dangling vertex; hole path recovered")

    # Internal Merge keeps b0 and #Acc; External Merge: Δb0 = −1, Δ#Acc = +2 (MCB Prop. 2.17)
    ws = Workspace([merge(merge(a, b), c), merge(c, d)])
    em = ws.apply(("EM", 0, 1))
    assert em.b0 == ws.b0 - 1 and em.n_acc == ws.n_acc + 2 and em.size == ws.size + 1
    opts = ws.merge_options()
    ims = [o for o in opts if o[0] == "IM"]
    assert len([o for o in opts if o[0] == "EM"]) == 1 and len(ims) == 2     # a and b are movable; root children are not
    im = ws.apply(ims[0])
    assert im.b0 == ws.b0 and im.n_acc == ws.n_acc and im.size == ws.size
    # moving a root child is the identity on content; moving a deeper term is not
    pl = [p for p, s in accessible_terms(T) if s is T.left][0]
    assert internal_merge(T, path=pl).hash == T.hash
    assert len(movable_terms(T)) == n_movable(T) == 4
    assert sorted(p for p, _ in recent_movable_terms(T)) == sorted(p for p, _ in movable_terms(T))
    rec_first = recent_movable_terms(T)[0][1]     # most recently built: the dependent child's dependent
    assert rec_first is T.dep.dep
    T3 = internal_merge(T, k=1)                   # k=1 = first grandchild in canonical pre-order
    assert T3.n_leaves == 4 and T3.dep is T.left.left and T3.head.dhash == quotient_deletion(T, (0, 0)).dhash
    assert T3.hash != T.hash and n_accessible(T3) == n_accessible(T)
    pa = [p for p, s in accessible_terms(T) if s is a][0]
    T5 = internal_merge(T, path=pa)               # raise a: {{b,{c,d}}, a} with head {b,{c,d}}
    assert T5.dep is a and T5.head.dhash == merge(b, merge(c, d)).dhash
    ok("workspace sizes: EM (−1, +2), IM (0, 0); internal_merge builds {T/^d T_v, T_v}")

    # DAG dedup and JSON round trip
    dag = Dag()
    for _ in range(3):
        dag.intern(merge(merge(a, b), merge(c, d)))
    assert dag.n_distinct_internal == 3 and abs(dag.dedup_ratio - 3.0) < 1e-9
    assert so_from_json(so_to_json(T)).dhash == T.dhash
    ctx = quotient_contraction(T, acc[0][0])
    assert so_from_json(so_to_json(ctx)).dhash == ctx.dhash
    ok("hash-consed DAG dedup ratio and JSON round trip")

    # dependency conversion: projective slot frame (innermost first per side, slot priorities interleave)
    # "the big dog chased the cat quickly ."  heads (0-based): the→dog, big→dog, dog→chased, chased root, the→cat, cat→chased, quickly→chased, .→chased
    heads = [2, 2, 3, -1, 5, 3, 3, 3]
    rels = ["det", "amod", "nsubj", "root", "det", "obj", "advmod", "punct"]
    lem = [10, 11, 12, 13, 10, 14, 15, 16]
    fe = [0] * 8
    roots = dependency_to_merge(heads, rels, lem, fe)
    assert len(roots) == 1
    r = roots[0]
    # right of the verb, innermost first: object, then adverb, then punct; the subject (left) interleaves by priority
    assert r.dep.lemma == 16                                   # punct outermost
    assert r.head.dep.head.head.lemma == 12                    # subject NP {{dog big} the}: its head's head is the noun
    assert r.head.head.dep.lemma == 15                         # adverb after the object ("chased the cat quickly")
    assert r.head.head.head.head.lemma == 13 and r.head.head.head.dep.head.lemma == 14   # {chased {cat the}}
    subj = r.head.dep
    assert subj.head.head.lemma == 12 and subj.head.dep.lemma == 11 and subj.dep.lemma == 10  # {{dog big*} the}
    # the surface order is a planar embedding: one bit per vertex, none residue
    bits = planar_bits(r, leaf_spans(r))
    assert len(bits) == r.n_internal and -1 not in bits
    assert order_bit(r) == DEP_AFTER and order_bit(r.head) == DEP_BEFORE       # punct after, subject before
    # innermost-first is what makes this planar: "she will go" — the closer aux must merge before the subject
    sw = dependency_to_merge([2, 2, -1], ["nsubj", "aux", "root"], [1, 2, 3], [0, 0, 0])[0]
    assert sw.dep.lemma == 1 and sw.head.dep.lemma == 2 and -1 not in planar_bits(sw, leaf_spans(sw))
    # a crossing (non-projective) sentence leaves a residue vertex: arcs 0→2 and 1→3 cross
    cr = dependency_to_merge([2, 3, -1, 2], ["obj", "obj", "root", "obj"], [1, 2, 3, 4], [0, 0, 0, 0])[0]
    assert -1 in planar_bits(cr, leaf_spans(cr))
    # planar keys separate word orders of one unordered tree: "dog barks" vs "barks dog"
    a1 = dependency_to_merge([1, -1], ["nsubj", "root"], [7, 8], [0, 0])[0]
    a2 = dependency_to_merge([-1, 0], ["root", "nsubj"], [8, 7], [0, 0])[0]
    b1, b2 = planar_bits(a1, leaf_spans(a1)), planar_bits(a2, leaf_spans(a2))
    assert a1.dhash == a2.dhash and b1 == (DEP_BEFORE,) and b2 == (DEP_AFTER,)
    assert planar_key(a1.dhash, b1) != planar_key(a2.dhash, b2)
    assert [l.inst for l in leaves(r) if l.inst is not None] and sorted(l.inst for l in leaves(r)) == list(range(8))
    assert dependency_to_merge(heads, rels, lem, fe)[0].dhash == r.dhash
    ok("dependency → Merge: innermost first per side (OBJ, ADV | SUBJ interleaved, PUNCT outermost), deterministic; "
       "surface order = planar embedding (one bit per vertex); crossing arcs → residue; planar keys separate orders")


# ------------------------------------------------------------------------------
# 2. corpus adapter
# ------------------------------------------------------------------------------

CONLLU = """# sent_id = 1
# text = The dog barked .
1\tThe\tthe\tDET\tDT\tDefinite=Def|PronType=Art\t2\tdet\t_\t_
2\tdog\tdog\tNOUN\tNN\tNumber=Sing\t3\tnsubj\t_\t_
3\tbarked\tbark\tVERB\tVBD\tMood=Ind|Tense=Past|VerbForm=Fin\t0\troot\t_\t_
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

"""


def test_corpus():
    sents = list(read_conllu(CONLLU))
    assert len(sents) == 1 and sents[0].sent_id == "1" and len(sents[0]) == 4
    assert [t.head for t in sents[0].tokens] == [1, 2, -1, 2]
    lex = Lexicon.build(sents)
    assert lex.lemma_rank("<unk>") == 0 and lex.lemma_rank("nope") == 0 and lex.lemma_rank("dog") > 0
    trees = sentence_to_trees(sents[0], lex)
    assert len(trees) == 1 and trees[0].n_leaves == 4
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "lex.json"
        lex.save(p)
        lex2 = Lexicon.load(p)
        assert lex2.lemmas == lex.lemmas and lex2.feats == lex.feats
    tab = RealizationTable().build(sents)
    assert tab.realize("bark", "Mood=Ind|Tense=Past|VerbForm=Fin") == "barked" and tab.coverage(sents) == 1.0
    assert tab.realize("the", "Definite=Def|PronType=Art", sentence_initial=True) == "The"
    assert tab.realize("the", "Definite=Def|PronType=Art") == "the"
    # story boundaries and zstd records
    two = "# newdoc id = story_a\n" + CONLLU + "# newdoc id = story_b\n" + CONLLU.replace("sent_id = 1", "sent_id = 2")
    docs = group_by_document(read_conllu(two))
    assert list(docs) == ["story_a", "story_b"] and all(len(v) == 1 for v in docs.values())
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.conllu.zst"
        with open_text(p, "w") as fh:
            fh.write(two)
        assert [s.doc_id for s in read_conllu(p)] == ["story_a", "story_b"]
        import zstandard
        with open(p, "rb") as fh:
            raw = zstandard.ZstdDecompressor().stream_reader(fh).read()
        assert b"\r" not in raw and raw.decode("utf-8") == two      # LF on every platform, bytes exactly as written
    ok("CoNLL-U → lexicon → trees; lexicon save/load; realization lookup + sentence-initial rule; newdoc ids; .zst round trip")

    # residue coder: MWT + MISC spacing rebuild the exact text; costs are finite; a changed text needs receipts
    doc = ("# newdoc id = d1\n# sent_id = 1\n# text = He couldn't go.\n"
           "1\tHe\the\tPRON\tPRP\tCase=Nom\t4\tnsubj\t_\t_\n"
           "2-3\tcouldn't\t_\t_\t_\t_\t_\t_\t_\t_\n"
           "2\tcould\tcould\tAUX\tMD\tVerbForm=Fin\t4\taux\t_\t_\n"
           "3\tn't\tnot\tPART\tRB\tPolarity=Neg\t4\tadvmod\t_\t_\n"
           "4\tgo\tgo\tVERB\tVB\tVerbForm=Inf\t0\troot\t_\tSpaceAfter=No\n"
           "5\t.\t.\tPUNCT\t.\t_\t4\tpunct\t_\tSpacesAfter=\\n\\n\n\n"
           "# sent_id = 2\n# text = The dog barked.\n"
           "1\tThe\tthe\tDET\tDT\tDefinite=Def|PronType=Art\t2\tdet\t_\t_\n"
           "2\tdog\tdog\tNOUN\tNN\tNumber=Sing\t3\tnsubj\t_\t_\n"
           "3\tbarked\tbark\tVERB\tVBD\tMood=Ind|Tense=Past|VerbForm=Fin\t0\troot\t_\tSpaceAfter=No\n"
           "4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\tSpaceAfter=No\n\n")
    rs = list(read_conllu(doc))
    assert rs[0].mwt == [(1, 2, "couldn't", None)] and rs[0].tokens[3].space_after == "" and rs[0].tokens[4].space_after == "\n\n"
    text = "He couldn't go.\n\nThe dog barked."
    assert ResidueCoder.rebuild_text(rs) == text
    rlex = Lexicon.build(rs)
    coder = ResidueCoder(rlex, len(rlex.lemmas), len(rlex.feats), 24).fit([(rs, text)])
    nats, exact = coder.cost(rs, text)
    assert exact and all(math.isfinite(v) and v >= 0 for v in nats.values())
    nats2, exact2 = coder.cost(rs, text.replace("go.", "go!"))
    assert not exact2 and nats2["receipts"] > nats["receipts"]
    assert all(rebuilt_order(t) == sorted(rebuilt_order(t)) for s in rs for t in sentence_to_trees(s, rlex))
    ok(f"residue coder: multiword token + SpaceAfter/SpacesAfter rebuild the exact text; costs finite "
       f"({sum(nats.values()):.2f} nats); a changed character costs receipts ({nats2['receipts']:.2f} nats)")


# ------------------------------------------------------------------------------
# 3. φ combiner
# ------------------------------------------------------------------------------

def test_phi():
    torch.manual_seed(0)
    x = torch.randn(4000, dtype=torch.float64) * 2
    y = torch.randn(4000, dtype=torch.float64) * 2
    beta = 1.3
    # closed form vs brute-force minimization over p
    p = torch.linspace(0, 1, 100001, dtype=torch.float64)
    sub = slice(0, 64)
    f = p[None] * x[sub, None] + (1 - p[None]) * y[sub, None] + (1 / beta) * torch.log(p[None] ** 2 + (1 - p[None]) ** 2)
    brute = f.min(dim=1).values
    closed = renyi2_add(x[sub], y[sub], beta)
    assert (closed - brute).abs().max() < 1e-6, (closed - brute).abs().max()
    ok("x ⊕_{Ry2,β} y closed form matches brute-force minimization (max err %.1e)" % (closed - brute).abs().max())
    # exact commutativity, wall, tropical chamber
    assert torch.equal(renyi2_add(x, y, beta), renyi2_add(y, x, beta))
    wall = (x - y).abs() >= 2 / beta
    assert torch.equal(renyi2_add(x, y, beta)[wall], torch.minimum(x, y)[wall])
    assert (renyi2_add(x, y, beta) <= torch.minimum(x, y) + 1e-12).all()
    ok("exact commutativity; min(x,y) beyond the wall |x−y| = 2/β")
    # second-order expansion near d = 0
    d = torch.tensor([0.05, 0.1, 0.2], dtype=torch.float64)
    approx = -math.log(2) / beta - beta * d ** 2 / 16                  # x = −d/2, y = +d/2 → (x+y)/2 = 0
    exact = renyi2_add(-d / 2, d / 2, beta)
    resid = (exact - approx).abs()
    assert resid[0] < 1e-6 and resid[1] / resid[0] < 20 and resid[2] / resid[1] < 20, resid
    ok("expansion (x+y)/2 − ln2/β − β(x−y)²/16 holds to O(d⁴)")
    # non-associativity (Rényi) vs associativity (Shannon)
    a, b, c = (torch.randn(2000, dtype=torch.float64) for _ in range(3))
    r1 = renyi2_add(renyi2_add(a, b, beta), c, beta)
    r2 = renyi2_add(a, renyi2_add(b, c, beta), beta)
    assert (r1 - r2).abs().max() > 1e-2
    s1 = shannon_add(shannon_add(a, b, beta), c, beta)
    s2 = shannon_add(a, shannon_add(b, c, beta), beta)
    assert (s1 - s2).abs().max() < 1e-9
    ok("Rényi-2 is non-associative (max |assoc defect| %.3f); Shannon is associative" % (r1 - r2).abs().max())
    # gradients finite everywhere, including on and across the wall
    xx = torch.tensor([0.0, 0.0, 0.0, 1.0], requires_grad=True)
    yy = torch.tensor([0.0, 1.0, 2 / beta, 5.0], requires_grad=True)
    renyi2_add(xx, yy, beta).sum().backward()
    assert torch.isfinite(xx.grad).all() and torch.isfinite(yy.grad).all()
    ok("finite gradients at d = 0, inside, on and beyond the wall")
    # Haar transforms
    coef = torch.randn(5, 64)
    assert (haar_analysis(haar_synthesis(coef)) - coef).abs().max() < 1e-5
    assert abs(haar_synthesis(coef).norm() - coef.norm()) < 1e-4
    assert scale_band_energy(haar_synthesis(coef)).shape == (5, 7)
    ok("Haar synthesis/analysis invert each other; orthonormal; 7 scale bands at D=64")
    # modules + plan + margin loss
    lex = LexicalWavelets(10, 4, 64)
    comb = MergeCombiner("renyi2", 64, beta=1.0)
    L = [Leaf(i, i % 4) for i in range(5)]
    T = merge(merge(L[0], L[1]), merge(L[2], merge(L[3], L[4])))
    plan = CompositionPlan.build([T, merge(L[0], L[1])], 9, 4)
    table = compose(plan, lex, comb)
    assert table.shape[0] == plan.n_rows == 5 + 4 and len(plan.levels) == 3 and plan.rot_triples.shape[0] == 2
    # the batched table equals single-object recursion
    v = compose_so(T, lex, comb, {}, 9, 4)
    assert (table[plan.rows[T.dhash]] - v).abs().max() < 1e-5
    loss, sep = bracketing_margin_loss(table, comb, plan.rot_triples, margin=0.1)
    loss.backward()
    assert torch.isfinite(lex.lemma_coef.grad).all() and sep > 0
    frac = interior_fraction(table[plan.levels[0][0]], table[plan.levels[0][1]], comb.beta)
    ok(f"level-wise composition matches recursive φ; margin loss backprops; interior fraction {float(frac):.2f}")


# ------------------------------------------------------------------------------
# 4. transition system, masks, linearization, fragments, collate
# ------------------------------------------------------------------------------

def internal_leaves_head_first(so):
    """Leaves in the order a head-first derivation pushes them (replay numbers its fresh leaves this way)."""
    out, stack = [], [so]
    while stack:
        s = stack.pop()
        if s.is_leaf:
            out.append(s)
        else:
            stack.append(s.dep)
            stack.append(s.head)
    return out


def crossing_examples():
    """Two non-projective statements (lemma ranks 1..9, no features)."""
    # "A hearing is scheduled on the issue today ."  (on the issue → hearing, across scheduled)
    ex = dependency_to_merge([1, 3, 3, -1, 6, 6, 1, 3, 3],
                             ["det", "nsubj:pass", "aux:pass", "root", "case", "det", "nmod", "obl:tmod", "punct"],
                             list(range(1, 10)), [0] * 9)[0]
    # "What did you say that he bought ?"  (What → bought, across say)
    wh = dependency_to_merge([6, 3, 3, -1, 6, 6, 3, 3], ["obj", "aux", "nsubj", "root", "mark", "nsubj", "ccomp", "punct"],
                             [1, 2, 3, 4, 5, 6, 7, 8], [0] * 8)[0]
    return ex, wh


def small_action_cfg(**kw) -> ActionSpaceConfig:
    base = dict(n_lemma_actions=16, n_feats_actions=8, n_closed_fragments=32, n_context_fragments=32,
                max_internal_merge_index=4, max_stack_depth=16, max_spell_bytes=12, allow_internal_merge=True,
                require_single_tree=True, max_nodes_per_action=8)
    base.update(kw)
    return ActionSpaceConfig(**base)


def test_actions():
    sents = toy_corpus(400, seed=1)
    lex = Lexicon.build(sents)
    trees = [t for s in sents for t in sentence_to_trees(s, lex)]
    assert all(len(sentence_to_trees(s, lex)) == 1 for s in sents)
    cfg = small_action_cfg()
    layout = ActionLayout(cfg)
    table = build_class_valid_table(cfg, layout)
    assert table.shape == (len(table), layout.n_classes) and table.any(dim=1).all(), "every state must allow some action"
    assert layout.vocab_size == 7 + 4 + 16 + 8 + 256 + 32 + 32      # specials + IM(1..4) + lemmas + feats + bytes + frags + ctxs
    ok(f"layout V={layout.vocab_size}, {layout.n_classes} classes, {len(table)} states, no dead state")

    # plain linearization (no fragments): replay reproduces the tree, states are consistent
    n_inexp = n_nodes = n_trunc = n_unk_exact = 0
    for root in trees[:200]:
        seq = linearize(root, cfg, layout, lexicon=lex)
        assert seq.actions[-1] == layout.END and len(seq.state_ids) == len(seq.actions) == len(seq.ext) == len(seq.top)
        st = replay(seq.actions, cfg, layout, lexicon=lex)
        assert st.done and len(st.stack) == 1
        if seq.n_spell_truncated:
            n_trunc += 1                      # a lemma longer than max_spell_bytes: residue by design
        else:
            assert st.stack[0].dhash == root.dhash, bracket(root)
            n_unk_exact += int(layout.UNK_LEMMA in seq.actions)
        n_inexp += seq.n_inexpressible
        n_nodes += seq.n_nodes
        assert linearize(root, cfg, layout, lexicon=lex).actions == seq.actions   # deterministic
    assert n_inexp < n_nodes and n_unk_exact > 0 and n_trunc > 0
    ok(f"linearize → replay round trip on 200 trees ({n_unk_exact} with exact UNK spell-out, {n_trunc} truncated = residue); "
       f"inexpressible nodes {n_inexp}/{n_nodes}")

    # rare-word path: BPE pieces spell every byte string; COPY(j) reuses a lemma spelled earlier in the sequence
    words = [lex.lemma_string(r).encode("utf-8") for r in range(1, len(lex.lemmas))]
    pt = PieceTable.train(words, 40)
    assert 0 < len(pt.merges) <= 40
    for w in words + ["naïve-ünseen".encode("utf-8"), b"zzqx"]:
        assert b"".join(pt.piece_bytes[p] for p in pt.encode(w)) == w
    cfg_rw = ActionSpaceConfig(**{**cfg.__dict__, "n_spell_pieces": len(pt.merges), "max_copy": 4})
    layout_rw = ActionLayout(cfg_rw)
    story_rw = [t for t in trees if not linearize(t, cfg, layout, lexicon=lex).n_spell_truncated][:40]
    plain = linearize(story_rw, cfg_rw, layout_rw, lexicon=lex, pieces=pt, use_copy=False)
    rw = linearize(story_rw, cfg_rw, layout_rw, lexicon=lex, pieces=pt)
    n_copy = [layout_rw.kind(a)[0] for a in rw.actions].count("COPY")
    n_bytes_only = len(linearize(story_rw, cfg, layout, lexicon=lex).actions)
    assert n_copy > 0 and len(rw.actions) < len(plain.actions) < n_bytes_only
    st_rw = replay(rw.actions, cfg_rw, layout_rw, lexicon=lex, pieces=pt)
    assert [c.dhash for stmt in st_rw.statements for c in stmt] + [c.dhash for c in st_rw.stack] == [t.dhash for t in story_rw]
    groups, _ = statement_groups(plain, 60)
    ref, _ = split_at_statements(plain, 60)
    parts = [linearize([story_rw[i] for i in g], cfg_rw, layout_rw, lexicon=lex, pieces=pt,
                       last_action=layout_rw.END if g[-1] == len(story_rw) - 1 else layout_rw.NEXT) for g in groups]
    assert len(parts) == len(ref) and all(len(p.actions) <= len(r.actions) for p, r in zip(parts, ref))
    assert all(p.actions[-1] == r.actions[-1] for p, r in zip(parts, ref))
    with tempfile.TemporaryDirectory() as td:
        pt.save(Path(td) / "pieces.json")
        assert PieceTable.load(Path(td) / "pieces.json").piece_bytes == pt.piece_bytes
    ok(f"rare-word path: {len(pt.merges)} BPE pieces spell every byte string; a 40-statement story takes {len(rw.actions)} actions "
       f"with pieces + {n_copy} COPY ({len(plain.actions)} pieces only, {n_bytes_only} bytes only); replay rebuilds every tree; "
       f"per-piece re-linearization never outgrows the copy-free cut ({len(parts)} pieces)")

    # factorized leaves (R5): the lemma-completing action carries the bundle, no FEATS step, same trees and order bits
    cfg_fl = ActionSpaceConfig(**{**cfg_rw.__dict__, "factorized_leaf": True})
    layout_fl = ActionLayout(cfg_fl)
    fl = linearize(story_rw, cfg_fl, layout_fl, lexicon=lex, pieces=pt)
    kinds_fl = [layout_fl.kind(a)[0] for a in fl.actions]
    n_leaves = sum(t.n_leaves for t in story_rw)
    assert "FEATS" not in kinds_fl and len(fl.actions) == len(rw.actions) - n_leaves == len(fl.feats)
    assert all((f >= 0) == (k in ("LEMMA", "BYTE_END", "COPY")) for f, k in zip(fl.feats, kinds_fl))
    assert [f for f in fl.feats if f >= 0] == [layout_rw.kind(a)[1] for a in rw.actions if layout_rw.kind(a)[0] == "FEATS"]
    assert [e for e in fl.ext if e is not None] == [e for e in rw.ext if e is not None]
    st_fl = replay(fl.actions, cfg_fl, layout_fl, lexicon=lex, pieces=pt, feats=fl.feats)
    assert [c.dhash for stmt in st_fl.statements for c in stmt] + [c.dhash for c in st_fl.stack] == [t.dhash for t in story_rw]
    try:
        replay(fl.actions, cfg_fl, layout_fl, lexicon=lex, pieces=pt)
        raise AssertionError("a factorized lemma-completing action without its bundle must raise")
    except ValueError:
        pass
    fl_parts, _ = split_at_statements(fl, 60)
    assert all(len(p.feats) == len(p.actions) for p in fl_parts)
    ref_fl = collate(fl_parts, cfg_fl, layout_fl)
    arr_fl = collate_arrays([sequence_to_arrays(p) for p in fl_parts], layout_fl)
    for k in ("x", "y", "state_ids", "ext_targets", "feats_in", "feats_y"):
        assert torch.equal(ref_fl[k], arr_fl[k]), k
    for b, p in enumerate(fl_parts):
        n = len(p.actions)
        assert ref_fl["feats_y"][b, :n].tolist() == p.feats and ref_fl["feats_in"][b, 1:n].tolist() == p.feats[:-1]
        assert ref_fl["feats_in"][b, 0] == -1
    ok(f"factorized leaves: {len(fl.actions)} actions vs {len(rw.actions)} ({n_leaves} FEATS steps folded into the "
       f"lemma-completing actions); bundles and order bits identical; replay exact; replay without bundles raises; "
       f"collate and collate_arrays shift feats_in / align feats_y identically")

    # word order: one bit per vertex rebuilds every (projective) toy sentence exactly
    exact = sum(linearize(root, cfg, layout, lexicon=lex).n_statements_exact for root in trees[:200])
    assert exact == 200, exact
    bits_seen = [e for root in trees[:50] for e in linearize(root, cfg, layout, lexicon=lex).ext if e is not None]
    assert set(bits_seen) == {DEP_BEFORE, DEP_AFTER}
    # a crossing sentence is residue: counted, and its order is not rebuilt exactly (arcs 0→2 and 1→3 cross)
    cr = dependency_to_merge([2, 3, -1, 2], ["obj", "obj", "root", "obj"], [1, 2, 3, 4], [0, 0, 0, 0])[0]
    cr_seq = linearize(cr, cfg, layout)
    assert cr_seq.n_inexpressible >= 1 and cr_seq.n_statements_exact == 0 and -1 in cr_seq.ext
    ok(f"order bits rebuild the exact surface order of all 200 toy statements; crossing arcs counted as residue")

    # Internal Merge for crossing dependents (im_movement): extraposition and a long-distance wh-question
    ex, wh = crossing_examples()
    cfg_mv = ActionSpaceConfig(**{**cfg.__dict__, "im_movement": True})
    layout_mv = ActionLayout(cfg_mv)
    for name, t, size in (("extraposition", ex, 3), ("wh", wh, 1)):
        derived, moves = plan_movement(t, cfg_mv.max_internal_merge_index)
        assert count_nonplanar(t) > 0 and count_nonplanar(derived) == 0 and len(moves) == 1 and len(moves[0][1]) == size, name
        assert rebuilt_order(t) != sorted(l.inst for l in leaves(t)) and rebuilt_order(derived) == sorted(l.inst for l in leaves(t))
        off = linearize(t, cfg, layout)
        on = linearize(t, cfg_mv, layout_mv)
        kinds = [layout_mv.kind(a)[0] for a in on.actions]
        assert off.n_statements_exact == 0 and on.n_statements_exact == 1 and on.n_inexpressible == 0, name
        assert kinds.count("IM") == on.n_moves == 1 and len(on.actions) == len(off.actions) + 1
        # the vertex the move contracts decides nothing: one order bit fewer than vertices created
        assert sum(e is not None for e in on.ext) == on.n_nodes - 1 and -1 not in on.ext
        st = replay(on.actions, cfg_mv, layout_mv)
        assert st.done and st.stack[0].dhash == derived.dhash
    # wh: the clause is {{{say, [that he bought What]}, you}, did}; at its edge the movable terms, most recent first, are
    # you, {say, …}, [that he bought What], What → IM(4)
    assert layout_mv.im(4) in linearize(wh, cfg_mv, layout_mv).actions
    assert all(plan_movement(t, 8) == (t, []) for t in trees[:200])     # planar statements are untouched
    # two moves at one landing site, the first taking a word out of the second's term (a WikiText-103 valid parse):
    # the vertex that becomes the second term's root must keep its order bit
    heads = [1, 21, 1, 5, 5, 9, 9, 9, 7, 21, 9, 12, 13, 19, 16, 14, 13, 18, 19, 21, 19, -1, 45, 24, 21, 24, 36, 36, 36, 36,
             33, 33, 33, 36, 33, 36, 24, 24, 41, 41, 41, 36, 41, 45, 45, 41, 45, 50, 47, 50, 46, 21]
    rels = ["case", "obl", "punct", "det", "amod", "nmod:unmarked", "case", "nmod:poss", "case", "obl", "punct", "compound",
            "compound", "nmod:desc", "compound", "punct", "compound", "cc", "nmod:desc", "nsubj", "flat", "root", "mark",
            "nmod:desc", "nsubj", "flat", "punct", "nsubj", "cop", "advmod", "det", "amod", "compound", "nmod:poss", "case",
            "compound", "acl:relcl", "punct", "punct", "amod", "compound", "appos", "punct", "nsubj", "advmod", "acl:relcl",
            "xcomp", "nmod:poss", "case", "compound", "obj", "punct"]
    two = dependency_to_merge(heads, rels, [1 + i % 15 for i in range(52)], [0] * 52)[0]
    cfg_two = ActionSpaceConfig(**{**cfg_mv.__dict__, "max_internal_merge_index": 32, "max_stack_depth": 64})
    layout_two = ActionLayout(cfg_two)
    derived, moves = plan_movement(two, 32)
    assert [sorted(v) for _, v in moves] == [[22], list(range(38, 51))] and moves[0][0] is moves[1][0]
    seq_two = linearize(two, cfg_two, layout_two)
    st = TransitionState(cfg_two, layout_two)
    for a, e in zip(seq_two.actions, seq_two.ext):
        st.apply(a, chooser=lambda node, e=e: e if e in (0, 1) else DEP_AFTER)
    first_built = [l.inst for l in internal_leaves_head_first(two)]
    assert [first_built[i] for o in st.orders for i in o] == rebuilt_order(derived) == list(range(52))
    ok("im_movement: extraposition (3-word term) and long-distance wh (IM(4)) become planar with one IM each; the "
       "contracted vertex carries no order bit; replay rebuilds the derived tree; residue's rebuilt order agrees; two "
       "moves at one site (the first taking a word out of the second's term) rebuild a 52-word statement exactly")

    # fragments: build, cover, linearize with FRAG/CTX, replay, save/load
    inv = FragmentInventory.build(trees, max_depth=2, min_count=3, max_closed=32, max_contexts=32, max_internal=8)
    assert len(inv.closed) > 0 and len(inv.contexts) > 0
    assert all(len(b) == f.n_internal for f, b in zip(inv.closed + inv.contexts, inv.closed_bits + inv.context_bits))
    used_frag = used_ctx = frag_nodes = exact = 0
    for root in trees[:200]:
        seq = linearize(root, cfg, layout, lexicon=lex, fragments=inv)
        kinds = [layout.kind(a)[0] for a in seq.actions]
        used_frag += kinds.count("FRAG")
        used_ctx += kinds.count("CTX")
        frag_nodes += seq.n_fragment_nodes
        exact += seq.n_statements_exact
        assert all(e is None for a, e in zip(seq.actions, seq.ext) if layout.kind(a)[0] in ("FRAG", "CTX"))
        st = replay(seq.actions, cfg, layout, fragments=inv, lexicon=lex)
        assert st.done and (seq.n_spell_truncated or st.stack[0].dhash == root.dhash)
    assert used_frag > 0 and used_ctx > 0 and exact == 200   # ordered fragments rebuild the order exactly too
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "frags.json"
        inv.save(p)
        inv2 = FragmentInventory.load(p)
        assert [f.dhash for f in inv2.closed] == [f.dhash for f in inv.closed] and inv2.closed_bits == inv.closed_bits
        assert [c.dhash for c in inv2.contexts] == [c.dhash for c in inv.contexts] and inv2.context_bits == inv.context_bits
    # the count-min sketch selects the same inventory as exact counting when buckets are plentiful
    inv_sk = FragmentInventory.build(trees, max_depth=2, min_count=3, max_closed=32, max_contexts=32, max_internal=8, sketch_bits=20)
    assert [f.dhash for f in inv_sk.closed] == [f.dhash for f in inv.closed] and inv_sk.closed_counts == inv.closed_counts
    assert [c.dhash for c in inv_sk.contexts] == [c.dhash for c in inv.contexts] and inv_sk.context_counts == inv.context_counts
    assert inv_sk.closed_bits == inv.closed_bits and inv_sk.context_bits == inv.context_bits
    ok(f"ordered fragments: {len(inv.closed)} closed + {len(inv.contexts)} contexts; FRAG used {used_frag}×, CTX {used_ctx}×, "
       f"{frag_nodes} nodes placed by stored bits; content replay exact; order exact on 200/200; save/load")
    # a statement that moves takes no fragment covers; the planar statements around it keep theirs
    t0_, t1_ = [t for t in trees[:50] if linearize(t, cfg, layout, lexicon=lex, fragments=inv).n_fragment_nodes > 0][:2]
    story_mv = [t0_, ex, t1_, wh]
    seq_mv = linearize(story_mv, cfg_mv, layout_mv, lexicon=lex, fragments=inv)
    plain_mv = [linearize(t, cfg_mv, layout_mv, lexicon=lex, fragments=inv) for t in (t0_, t1_)]
    assert seq_mv.n_moves == 2 and seq_mv.n_statements_exact == 4
    assert sum(p.n_fragment_nodes for p in plain_mv) == seq_mv.n_fragment_nodes > 0
    st = replay(seq_mv.actions, cfg_mv, layout_mv, fragments=inv, lexicon=lex)
    assert [s[0].dhash for s in st.statements] + [st.stack[0].dhash] == \
        [t0_.dhash, plan_movement(ex, 8)[0].dhash, t1_.dhash, plan_movement(wh, 8)[0].dhash]
    ok("im_movement in a story with fragments: moving statements derive leaf by leaf, the others keep their fragment covers")

    # Internal Merge through the transition system
    root = trees[0]
    seq = linearize(root, cfg, layout, lexicon=lex)
    st = replay(seq.actions[:-1], cfg, layout, lexicon=lex)       # everything but END
    assert st.depth == 1 and st.is_valid(layout.im(1)) and st.acc_top == n_movable(root)
    before = (st.depth, n_accessible(st.top))
    path2, moved = recent_movable_terms(st.top)[1]                # IM(k) indexes by derivation recency
    expect_head = quotient_deletion(st.top, path2)
    st.apply(layout.im(2), chooser=lambda node: DEP_BEFORE)
    assert (st.depth, n_accessible(st.top)) == before
    assert st.top.dep.dhash == moved.dhash and st.top.head.dhash == expect_head.dhash
    assert sorted(st.orders[0]) == sorted(l.inst for l in leaves(root))
    moved_ids = {l.inst for l in leaves(st.top.dep)}
    assert set(st.orders[0][:len(moved_ids)]) == moved_ids
    assert st.is_valid(layout.END)
    ok("IM(k) via the transition system preserves b0 and #Acc; the moved term's yield is placed before the remainder")

    # stories: statements separated by NEXT; NEXT is valid exactly where END is
    story = [t for t in trees if linearize(t, cfg, layout, lexicon=lex).n_spell_truncated == 0][:3]
    seq = linearize(story, cfg, layout, lexicon=lex, fragments=inv)
    kinds = [layout.kind(a)[0] for a in seq.actions]
    assert kinds.count("NEXT") == 2 and kinds[-1] == "END" and seq.n_statements == 3
    st = replay(seq.actions, cfg, layout, fragments=inv, lexicon=lex)
    assert st.done and len(st.statements) == 2 and all(len(s) == 1 for s in st.statements) and len(st.stack) == 1
    assert [s[0].dhash for s in st.statements] + [st.stack[0].dhash] == [t.dhash for t in story]
    assert sorted(i for o in st.statement_orders[0] for i in o) == sorted(l.inst for l in leaves(story[0]))
    for depth, valid in ((0, False), (1, True), (2, False)):
        assert bool(table[encode_state(cfg, MODE_TREE, depth, 0, 0), layout.C_NEXT]) is valid
    pieces, dropped = split_at_statements(seq, max_len=len(seq.actions) - 1)
    assert dropped == 0 and len(pieces) >= 2 and sum(len(p.actions) for p in pieces) == len(seq.actions)
    assert all(len(p.actions) <= len(seq.actions) - 1 and p.state_ids[0] == encode_state(cfg, MODE_TREE, 0, 0, 0) for p in pieces)
    assert sum(p.n_statements for p in pieces) == 3
    for p in pieces:
        replay(p.actions, cfg, layout, fragments=inv, lexicon=lex)      # each piece is a valid fresh derivation
    longest = max(e - s for s, e in zip([0] + [i + 1 for i, k in enumerate(kinds) if k in ("NEXT", "END")][:-1],
                                        [i + 1 for i, k in enumerate(kinds) if k in ("NEXT", "END")]))
    pieces2, dropped2 = split_at_statements(seq, max_len=longest - 1)
    assert dropped2 >= 1 and all(len(p.actions) <= longest - 1 for p in pieces2)
    collate(pieces, cfg, layout, build_phi=True)
    ok(f"stories: 3 statements → {len(seq.actions)} actions with 2 NEXT; replay exact; NEXT masked like END; "
       f"split_at_statements packs {len(pieces)} pieces, drops over-long statements ({dropped2})")

    # compact array storage reproduces the list collate exactly (φ-less fields)
    ref = collate(pieces, cfg, layout)
    arr = collate_arrays([sequence_to_arrays(p) for p in pieces], layout)
    for k in ("x", "y", "state_ids", "ext_targets"):
        assert torch.equal(ref[k], arr[k]), k
    ok("sequence_to_arrays + collate_arrays match collate on every tensor")

    # φ through the corpus constituent table (the trainer's path) matches collate(build_phi=True)
    ctab = ConstituentTable()
    arr_phi = collate_arrays([sequence_to_arrays(p, ctab) for p in pieces], layout, ctab, cfg.n_lemma_actions, cfg.n_feats_actions)
    ref_phi = collate(pieces, cfg, layout, build_phi=True)
    assert torch.equal(arr_phi["phi_top"] >= 0, ref_phi["phi_top"] >= 0)
    assert arr_phi["phi_plan"].n_rows == ref_phi["phi_plan"].n_rows
    assert arr_phi["phi_plan"].rot_triples.shape == ref_phi["phi_plan"].rot_triples.shape
    torch.manual_seed(0)
    lexw = LexicalWavelets(cfg.n_lemma_actions + 1, cfg.n_feats_actions, 64)
    for kind in ("renyi2", "shannon"):
        comb = MergeCombiner(kind, 64)
        feats = []
        for b in (ref_phi, arr_phi):
            tab = compose(b["phi_plan"], lexw, comb)
            feats.append((tab[b["phi_top"].clamp(min=0)] * (b["phi_top"] >= 0).unsqueeze(-1),
                          bracketing_margin_loss(tab, comb, b["phi_plan"].rot_triples, 0.1)[0]))
        assert torch.allclose(feats[0][0], feats[1][0], atol=1e-5), kind
        assert torch.allclose(feats[0][1], feats[1][1], atol=1e-5), kind
    ok(f"ConstituentTable φ path: {len(ctab)} constituents; plan rows, φ(stack top) at every position and the bracketing "
       f"margin loss match collate(build_phi=True) under renyi2 and shannon")

    # masks vs transition validity agree on every reachable (state, class) pair we touched
    seqs = [linearize(r, cfg, layout, lexicon=lex, fragments=inv) for r in trees[:64]]
    for s in seqs:
        st = TransitionState(cfg, layout, fragments=inv)
        for a, sid in zip(s.actions, s.state_ids):
            assert st.state_id() == sid and table[sid, layout.class_of(a)]
            st.apply(a)
    batch = collate(seqs, cfg, layout, build_phi=True)
    assert batch["x"].shape == batch["y"].shape == batch["state_ids"].shape
    assert (batch["x"][:, 0] == layout.BOS).all()
    assert (batch["ext_targets"] >= 0).sum() > 0 and batch["phi_plan"].n_rows > 0
    ok(f"collate: B={batch['x'].shape[0]}, T={batch['x'].shape[1]}, {int((batch['ext_targets'] >= 0).sum())} ext targets, φ plan rows {batch['phi_plan'].n_rows}")
    return sents, lex, trees, inv, cfg, layout


# ------------------------------------------------------------------------------
# 5. model: forward/backward, masking, generation, toy training
# ------------------------------------------------------------------------------

def model_cfg(acfg: ActionSpaceConfig, use_phi=True) -> EXARCHConfig:
    return EXARCHConfig(
        n_lemma_actions=acfg.n_lemma_actions, n_feats_actions=acfg.n_feats_actions,
        n_closed_fragments=acfg.n_closed_fragments, n_context_fragments=acfg.n_context_fragments,
        max_internal_merge_index=acfg.max_internal_merge_index, max_stack_depth=acfg.max_stack_depth,
        max_spell_bytes=acfg.max_spell_bytes, allow_internal_merge=acfg.allow_internal_merge,
        require_single_tree=acfg.require_single_tree, max_nodes_per_action=acfg.max_nodes_per_action,
        factorized_leaf=acfg.factorized_leaf, im_movement=acfg.im_movement,
        n_layer=2, n_head=2, n_embd=64, block_size=160, dropout=0.0, bias=False, n_cond_tags=0,
        use_phi=use_phi, phi_dim=64, phi_combiner="renyi2", phi_beta=1.0, phi_margin=0.1, phi_margin_weight=0.1,
    )


def test_model(sents, lex, trees, inv, acfg, layout, train: bool):
    torch.manual_seed(0)
    cfg = model_cfg(acfg, use_phi=True)
    model = EXARCH(cfg)
    assert model.layout.vocab_size == layout.vocab_size
    seqs = [linearize(r, acfg, layout, lexicon=lex, fragments=inv) for r in trees[:32]]
    batch = collate(seqs, acfg, layout, build_phi=True)
    out = model(batch["x"], batch["state_ids"], batch["y"], batch["ext_targets"],
                phi_plan=batch["phi_plan"], phi_top=batch["phi_top"])
    assert torch.isfinite(out["loss"]) and out["n_action_targets"] > 0 and out["n_ext_targets"] > 0
    out["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    probs = torch.softmax(out["logits"].detach().float(), dim=-1)
    mask = model.valid_mask(batch["state_ids"])
    assert float((probs * ~mask).sum()) == 0.0
    v = {k: float(out[k].detach()) for k in ("loss", "loss_action", "loss_ext", "loss_phi", "phi_interior")}
    ok(f"forward/backward finite; {model.num_params()/1e6:.2f}M params; masked actions carry zero probability; "
       f"loss {v['loss']:.3f} (action {v['loss_action']:.3f}, ext {v['loss_ext']:.3f}, φ {v['loss_phi']:.3f}, φ interior {v['phi_interior']:.2f})")
    try:
        model(batch["x"], batch["state_ids"], batch["y"], batch["ext_targets"])
        raise AssertionError("use_phi=true without a composition plan must raise, not train φ-less")
    except ValueError:
        pass
    shuffled = EXARCH(EXARCHConfig(**{**cfg.__dict__, "phi_shuffle_seed": 3}))
    perm = shuffled.lexical.lemma_perm
    assert sorted(perm.tolist()) == list(range(perm.numel())) and not torch.equal(perm, torch.arange(perm.numel()))
    ok("use_phi without a plan raises; phi_shuffle_seed installs a non-identity lemma → function permutation")

    # factorized leaves (R5): the bundle head scores exactly the lemma-completing targets; sampling carries bundles
    acfg_fl = ActionSpaceConfig(**{**acfg.__dict__, "factorized_leaf": True})
    layout_fl = ActionLayout(acfg_fl)
    torch.manual_seed(0)
    model_fl = EXARCH(model_cfg(acfg_fl, use_phi=True))
    seqs_fl = [linearize(r, acfg_fl, layout_fl, lexicon=lex, fragments=inv) for r in trees[:32]]
    bfl = collate(seqs_fl, acfg_fl, layout_fl, build_phi=True)
    out = model_fl(bfl["x"], bfl["state_ids"], bfl["y"], bfl["ext_targets"], phi_plan=bfl["phi_plan"], phi_top=bfl["phi_top"],
                   feats_in=bfl["feats_in"], feats_y=bfl["feats_y"])
    n_lv = sum(sum(f >= 0 for f in s.feats) for s in seqs_fl)
    assert torch.isfinite(out["loss"]) and int(out["n_feats_targets"]) == n_lv > 0 and float(out["nats_feats"]) > 0
    out["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model_fl.parameters() if p.grad is not None)
    assert model_fl.feats_fc.weight.grad.abs().sum() > 0
    for kw in ({}, {"feats_in": bfl["feats_in"]}):
        try:
            model_fl(bfl["x"], bfl["state_ids"], bfl["y"], bfl["ext_targets"], phi_plan=bfl["phi_plan"], phi_top=bfl["phi_top"], **kw)
            raise AssertionError("factorized_leaf=true without feats_in / feats_y must raise")
        except ValueError:
            pass
    for seed in range(3):
        g = model_fl.generate(fragments=inv, lexicon=lex, max_steps=200, temperature=1.0, seed=seed)
        kinds = [layout_fl.kind(a)[0] for a in g.actions]
        assert "FEATS" not in kinds and len(g.feats) == len(g.actions)
        assert all((f >= 0) == (k in ("LEMMA", "BYTE_END", "COPY")) for f, k in zip(g.feats, kinds))
        st = replay(g.actions, acfg_fl, layout_fl, fragments=inv, lexicon=lex, feats=g.feats)
        assert [c.dhash for c in st.stack] == [c.dhash for c in g.workspace] and st.done == g.ended
    # im_movement: IM targets pass the model's masks and are coded, with factorized leaves on too (the R5 + R3 build)
    for fl_on in (False, True):
        acfg_mv = ActionSpaceConfig(**{**acfg.__dict__, "im_movement": True, "factorized_leaf": fl_on})
        layout_mv = ActionLayout(acfg_mv)
        model_mv = EXARCH(model_cfg(acfg_mv, use_phi=True))
        seqs_mv = [linearize(t, acfg_mv, layout_mv, lexicon=lex, fragments=inv) for t in crossing_examples() + tuple(trees[:6])]
        bmv = collate(seqs_mv, acfg_mv, layout_mv, build_phi=True)
        out = model_mv(bmv["x"], bmv["state_ids"], bmv["y"], bmv["ext_targets"], phi_plan=bmv["phi_plan"], phi_top=bmv["phi_top"],
                       feats_in=bmv["feats_in"], feats_y=bmv["feats_y"])
        n_im = int(((bmv["y"] >= layout_mv.IM_BASE) & (bmv["y"] < layout_mv.LEMMA_BASE)).sum())
        assert torch.isfinite(out["loss"]) and n_im == 2
        out["loss"].backward()
    ok("im_movement: IM targets pass the model's masks and are coded (alone and with factorized leaves)")
    ok(f"factorized leaves: {model_fl.num_params()/1e6:.2f}M params (+{model_fl.num_params() - model.num_params():,} for the "
       f"bundle head); forward/backward finite with {n_lv} bundles scored; missing feats_in / feats_y raises; "
       f"sampled derivations carry a bundle on every lemma-completing action and replay exactly")

    # config JSON round trip + the shipped config and recipe load
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "c.json"
        cfg.to_json(p)
        assert EXARCHConfig.from_json(p) == cfg
    shipped = EXARCHConfig.from_json(ROOT / "config.json")
    assert shipped.n_embd == 768 and shipped.use_phi is False
    recipe = {k: v for k, v in __import__("json").load(open(ROOT / "recipes" / "tinystories_1pct.json", encoding="utf-8")).items() if not k.startswith("_")}
    small = EXARCHConfig.from_json(ROOT / "config.json", recipe)
    assert small.n_embd == 256 and small.block_size == 1024
    ok("config JSON round trip; shipped config.json and recipes/tinystories_1pct.json load")

    # token baseline: same blocks, finite loss, parameter matching picks a sane width
    tl = TokenLM(TokenLMConfig(vocab_size=257, n_layer=2, n_head=2, n_embd=32, block_size=64))
    assert tl.num_params(True) == body_params(2, 32)
    xb = torch.randint(0, 257, (2, 16))
    ob = tl(xb, xb)
    assert torch.isfinite(ob["loss"]) and int(ob["n_targets"]) == 32
    ob["loss"].backward()
    w, pred = pick_width(model.num_params(False), 257, 64, 2, 2, match_non_embedding=False)
    assert w % 2 == 0 and abs(pred - model.num_params(False)) / model.num_params(False) < 0.5
    ok(f"TokenLM forward/backward finite; closed-form body count exact; width {w} matches {model.num_params(False):,} params within {abs(pred - model.num_params(False)) / model.num_params(False):.0%}")

    # generation from the untrained model: every prefix is well formed. A near-uniform policy
    # rarely reaches END (valid only at depth 1) within the budget; termination is checked after training.
    n_ended = 0
    for seed in range(3):
        g = model.generate(fragments=inv, lexicon=lex, max_steps=200, temperature=1.0, seed=seed)
        assert all(c.n_holes == 0 for c in g.workspace) and len(g.yields) == len(g.workspace)
        assert all(len(y) == c.n_leaves for y, c in zip(g.yields, g.workspace))
        st = replay(g.actions, acfg, layout, fragments=inv, lexicon=lex)
        assert [c.dhash for c in st.stack] == [c.dhash for c in g.workspace] and st.done == g.ended
        n_ended += int(g.ended)
    known = {t.hash for t in trees}
    g = model.generate(fragments=inv, lexicon=lex, max_steps=200, novelty_penalty=5.0, known_hashes=known, seed=7)
    assert all(c.n_holes == 0 for c in g.workspace)
    g = model.generate(fragments=inv, lexicon=lex, max_steps=200, ext_temperature=0.0, seed=8)
    assert all(c.n_holes == 0 for c in g.workspace)
    ok(f"untrained sampler: 3 seeds give well-formed workspaces ({n_ended} reached END within 200 steps); replay matches; "
       f"novelty and most-likely-order paths run")

    # an action space larger than the inventory must never expose empty FRAG/CTX slots
    model.set_fragment_counts(len(inv.closed) - 5, len(inv.contexts) - 3)
    m = model.valid_mask(torch.tensor([encode_state(acfg, MODE_TREE, 1, 0, 0)]))[0]
    L = model.layout
    assert not m[L.FRAG_BASE + len(inv.closed) - 5:L.CTX_BASE].any() and m[L.FRAG_BASE] and not m[L.CTX_BASE + len(inv.contexts) - 3:].any() and m[L.CTX_BASE]
    small_inv = FragmentInventory(inv.closed[:-5], inv.contexts[:-3], inv.closed_bits[:-5], inv.context_bits[:-3])
    for seed in range(2):
        model.generate(fragments=small_inv, lexicon=lex, max_steps=150, seed=seed)       # would IndexError without the mask
    model.set_fragment_counts(len(inv.closed), len(inv.contexts))
    ok("disabled FRAG/CTX slots beyond the inventory are masked out of logits and sampling")

    if not train:
        return
    # toy training: the loss must fall well below its starting value
    torch.manual_seed(1)
    model = EXARCH(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    all_seqs = [linearize(r, acfg, layout, lexicon=lex, fragments=inv) for r in trees]
    rng = random.Random(0)
    t0 = time.time()
    first = last = None
    steps = 220
    for step in range(steps):
        bs = rng.sample(all_seqs, 16)
        batch = collate(bs, acfg, layout, build_phi=True)
        out = model(batch["x"], batch["state_ids"], batch["y"], batch["ext_targets"],
                    phi_plan=batch["phi_plan"], phi_top=batch["phi_top"])
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        m = {k: float(out[k].detach()) for k in ("loss_action", "loss_ext", "loss_phi", "phi_sep")}
        la = m["loss_action"]
        first = la if first is None else first
        last = la
        if step % 40 == 0 or step == steps - 1:
            print(f"      step {step:3d}  action {la:.3f}  ext {m['loss_ext']:.3f}  φ {m['loss_phi']:.3f}  sep {m['phi_sep']:.3f}")
    assert last < 0.5 * first, (first, last)
    chars = sum(len(s.text) for s in sents)
    nats = 0.0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(all_seqs), 64):
            batch = collate(all_seqs[i:i + 64], acfg, layout, build_phi=True)
            out = model(batch["x"], batch["state_ids"], batch["y"], batch["ext_targets"],
                        phi_plan=batch["phi_plan"], phi_top=batch["phi_top"])
            nats += float(out["nats_action"] + out["nats_ext"])
    ok(f"toy training: action loss {first:.3f} → {last:.3f} in {steps} steps ({time.time()-t0:.0f}s); "
       f"train-set code length {bits_per_char(nats, chars):.3f} bits/char (derivation + externalization, toy corpus)")
    tab = RealizationTable().build(sents)
    n_end = 0
    for seed in range(3):
        g = model.generate(fragments=inv, lexicon=lex, max_steps=200, temperature=0.8, seed=seed)
        n_end += int(g.ended)
        if g.workspace:
            words = realize_tokens(g.yields[0], lex, tab)
            print(f"      sample {seed}: {' '.join(words)}    {bracket(g.workspace[0], lex.lemma_string)}    ended={g.ended}")
    assert n_end >= 2, "the trained toy model should reach END"
    ok(f"trained sampler: {n_end}/3 seeds end with a single tree")

    # factorized leaves train too: action + bundle loss falls the same way
    torch.manual_seed(1)
    model_fl = EXARCH(model_cfg(acfg_fl, use_phi=True))
    opt = torch.optim.AdamW(model_fl.parameters(), lr=3e-3, weight_decay=0.0)
    fl_seqs = [linearize(r, acfg_fl, layout_fl, lexicon=lex, fragments=inv) for r in trees]
    first = last = None
    for step in range(steps):
        batch = collate(rng.sample(fl_seqs, 16), acfg_fl, layout_fl, build_phi=True)
        out = model_fl(batch["x"], batch["state_ids"], batch["y"], batch["ext_targets"], phi_plan=batch["phi_plan"],
                       phi_top=batch["phi_top"], feats_in=batch["feats_in"], feats_y=batch["feats_y"])
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model_fl.parameters(), 1.0)
        opt.step()
        last = float(out["loss_action"].detach())
        first = last if first is None else first
    assert last < 0.5 * first, (first, last)
    n_end = sum(int(model_fl.generate(fragments=inv, lexicon=lex, max_steps=200, temperature=0.8, seed=s).ended) for s in range(3))
    assert n_end >= 2, "the trained factorized toy model should reach END"
    ok(f"factorized toy training: action + bundle loss {first:.3f} → {last:.3f} in {steps} steps; {n_end}/3 samples end")


def main():
    quick = "--quick" in sys.argv
    print("EXARCH smoke test")
    print("[1] algebra");           test_algebra()
    print("[2] corpus adapter");    test_corpus()
    print("[3] φ combiner");        test_phi()
    print("[4] transition system"); env = test_actions()
    print("[5] model");             test_model(*env, train=not quick)
    print("all checks passed")


if __name__ == "__main__":
    main()
