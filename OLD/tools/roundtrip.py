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
# tools/roundtrip.py — Phase 0 round trip: text record → annotations → trees → residue → exact text
#
#   python tools/roundtrip.py --data data/tinystories --split valid --split train
#
# README Phase 0 gate: 100% exact byte reconstruction on ≥ 100k held-out statements. The encoder turns each
# document into what model E emits (Merge trees whose leaves carry lemma and feature ranks, word order from
# one bit per vertex) plus the residue symbols of core/residue.py (order corrections, forms with
# capitalization flags, spacing, receipts). The decoder rebuilds the text from those alone — leaves in E's
# order, the order correction, forms, spacing, the corpus surface function, receipts — and the result is
# compared byte for byte with the .jsonl text. It also checks that every decoded leaf carries the lemma and
# feature ranks of the word at its surface position, so the forms are conditioned on the right leaves.

import argparse
import json
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # tools/ scripts import core/ and model.py from the repo root

from core.corpus import Lexicon, load_surface, read_conllu, sentence_to_trees
from core.merge import DEP_BEFORE, leaf_spans, order_bit
from core.residue import ResidueCoder, word_spacing


def leaves_in_e_order(tree, bits) -> list:
    """Leaves in the order E's transition system builds them: dependent block first for DEP_BEFORE,
    after the head otherwise (a non-planar vertex's −1 behaves as after, as in the linearizer)."""
    if tree.is_leaf:
        return [tree]
    h, d = leaves_in_e_order(tree.head, bits), leaves_in_e_order(tree.dep, bits)
    return d + h if bits[id(tree)] == DEP_BEFORE else h + d


def encode(sents, text, lexicon, surface):
    """E's output (trees + order bits) and the residue symbols of one document; positions are used only here."""
    statements, forms, spacing = [], [], []
    for s in sents:
        trees, bits = sentence_to_trees(s, lexicon), {}
        for tree in trees:
            spans = leaf_spans(tree)
            stack = [tree]
            while stack:
                n = stack.pop()
                if not n.is_leaf:
                    bits[id(n)] = order_bit(n, spans)
                    stack.extend([n.left, n.right])
        e_order = [l.inst for t in trees for l in leaves_in_e_order(t, bits)]
        statements.append((trees, bits, [e_order.index(p) for p in sorted(e_order)]))   # the order correction
        for t, sa in zip(s.tokens, word_spacing(s)):
            forms.append(ResidueCoder._split_initial(t.form, t.lemma) if t.idx == 0 else (t.form, False))
            spacing.append(sa)
    rebuilt = surface("".join((f[:1].upper() + f[1:] if cap else f) + sa for (f, cap), sa in zip(forms, spacing)))
    receipts = [] if rebuilt == text else [
        (i1, i2, text[j1:j2]) for tag, i1, i2, j1, j2 in SequenceMatcher(None, rebuilt, text, autojunk=False).get_opcodes()
        if tag != "equal"]
    return statements, forms, spacing, receipts


def decode(statements, forms, spacing, receipts, surface):
    """Text and the leaves in surface order, from E's output and the residue symbols only."""
    leaves = []
    for trees, bits, correction in statements:
        e_seq = [l for t in trees for l in leaves_in_e_order(t, bits)]
        leaves.extend(e_seq[i] for i in correction)
    text = surface("".join((f[:1].upper() + f[1:] if cap else f) + sa for (f, cap), sa in zip(forms, spacing)))
    pieces, pos = [], 0
    for i1, i2, inserted in receipts:
        pieces += [text[pos:i1], inserted]
        pos = i2
    return "".join(pieces) + text[pos:], leaves


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tinystories")
    ap.add_argument("--split", action="append", default=None, help="splits to check (repeatable); default valid")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data_dir = ROOT / args.data
    surface = load_surface(data_dir) or (lambda s: s)
    lexicon = Lexicon.build(read_conllu(data_dir / "train.conllu.zst"))
    grand = [0, 0, 0]
    for split in args.split or ["valid"]:
        texts = {}
        with open(data_dir / f"{split}.jsonl", encoding="utf-8") as fh:
            for line in fh:
                j = json.loads(line)
                texts[j["id"]] = j["text"]
        for s in read_conllu(data_dir / f"{split}.conllu.zst"):      # held-out lemmas are appended, as in train.py
            for t in s.tokens:
                lexicon.add_lemma(t.lemma)
                lexicon.add_feats(t.feats)
        t0 = time.time()
        n = {"docs": 0, "statements": 0, "bytes": 0, "receipts": 0}

        def check(doc_id, sents):
            text = texts[doc_id]
            statements, forms, spacing, receipts = encode(sents, text, lexicon, surface)
            out, leaves = decode(statements, forms, spacing, receipts, surface)
            words = [t for s in sents for t in s.tokens]
            if [(l.lemma, l.feats) for l in leaves] != [(lexicon.lemma_rank(t.lemma), lexicon.feats_rank(t.feats)) for t in words]:
                raise AssertionError(f"{doc_id}: decoded leaves do not carry the words' lemma/feature ranks in surface order")
            if out != text:
                raise AssertionError(f"{doc_id}: round trip differs")
            n["docs"] += 1
            n["statements"] += sum(len(trees) for trees, _, _ in statements)
            n["bytes"] += len(text.encode("utf-8"))
            n["receipts"] += bool(receipts)

        cur, sents = None, []
        for s in read_conllu(data_dir / f"{split}.conllu.zst"):
            if s.doc_id != cur and sents:
                check(cur, sents)
                sents = []
            cur = s.doc_id
            sents.append(s)
        if sents:
            check(cur, sents)
        print(f"{args.data}/{split}: {n['docs']} documents, {n['statements']:,} statements, {n['bytes']:,} bytes rebuilt exactly "
              f"from trees + residue ({n['receipts']} documents needed receipts) in {time.time() - t0:.0f}s")
        grand = [grand[0] + n["docs"], grand[1] + n["statements"], grand[2] + n["bytes"]]
    print(f"PHASE 0 ROUND TRIP: {grand[0]} documents, {grand[1]:,} statements, {grand[2]:,} bytes, all exact")


if __name__ == "__main__":
    main()
