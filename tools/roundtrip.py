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
# README Phase 0 gate: 100% exact byte reconstruction on ≥ 100k held-out statements. The encoder side
# turns each document into what model E emits (Merge trees whose leaves carry lemma/feature ranks, with
# word order rebuilt from one bit per vertex) plus the residue symbols of core/residue.py (order
# corrections, forms and capitalization flags, spacing, receipts). The decoder side rebuilds the text
# from those alone — tree leaves in E's order, the order correction, forms, spacing, the corpus surface
# function, receipts — and the result is compared byte for byte with the .jsonl text. The decoder never
# reads token forms, surface positions or the original text.

import argparse
import json
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # tools/ scripts import core/ and model.py from the repo root

from core.corpus import Lexicon, load_surface, read_conllu, sentence_to_trees
from core.merge import DEP_BEFORE, SO, leaf_spans, order_bit
from core.residue import ResidueCoder, word_spacing


def leaves_in_e_order(tree: SO, bits) -> list:
    """Leaves of a tree in the order E's transition system builds them from the order bits."""
    def rec(s):
        if s.is_leaf:
            return [s]
        h, d = rec(s.head), rec(s.dep)
        return d + h if bits[id(s)] == DEP_BEFORE else h + d
    return rec(tree)


def encode(sents, text, lexicon, surface):
    """E's output (trees + order bits, positions erased) and the residue symbols of one document."""
    statements, forms, spacing = [], [], []
    for s in sents:
        for tree in sentence_to_trees(s, lexicon):
            spans = leaf_spans(tree)
            bits, stack = {}, [tree]
            while stack:
                n = stack.pop()
                if not n.is_leaf:
                    bits[id(n)] = order_bit(n, spans)          # −1 (non-planar) behaves as dependent-after
                    stack.extend([n.left, n.right])
            e_order = [l.inst for l in leaves_in_e_order(tree, bits)]
            correction = [e_order.index(p) for p in sorted(e_order)]  # residue: surface order as indices into E's order
            statements.append((tree, bits, correction))
        for t, sa in zip(s.tokens, word_spacing(s)):
            lem, _ = ResidueCoder.emitted_static(lexicon, t.lemma)
            stored, cap = ResidueCoder._split_initial(t.form, lem) if t.idx == 0 else (t.form, False)
            forms.append((stored, cap))
            spacing.append(sa)
    rebuilt = surface("".join(f + sa for (f, cap), sa in zip(((f[:1].upper() + f[1:] if c else f, c) for f, c in forms), spacing)))
    receipts = [(tag, i1, i2, text[j1:j2]) for tag, i1, i2, j1, j2 in
                SequenceMatcher(None, rebuilt, text, autojunk=False).get_opcodes() if tag != "equal"]
    return statements, forms, spacing, receipts


def decode(statements, forms, spacing, receipts, lexicon, surface) -> str:
    words = []
    for tree, bits, correction in statements:
        e_seq = leaves_in_e_order(tree, bits)
        words.extend(e_seq[i] for i in correction)
    if len(words) != len(forms):
        raise ValueError(f"trees carry {len(words)} leaves for {len(forms)} words")
    out = []
    for leaf, (stored, cap), sa in zip(words, forms, spacing):
        lexicon.lemma_string(leaf.lemma)                         # every leaf resolves through the frozen rank table
        out.append((stored[:1].upper() + stored[1:] if cap else stored) + sa)
    text = surface("".join(out))
    pieces, pos = [], 0
    for tag, i1, i2, ins in receipts:
        pieces.append(text[pos:i1])
        pieces.append(ins)
        pos = i2
    pieces.append(text[pos:])
    return "".join(pieces)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tinystories")
    ap.add_argument("--split", action="append", default=None, help="splits to check (repeatable); default valid")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data_dir = ROOT / args.data
    surface = load_surface(data_dir) or (lambda s: s)
    lexicon = Lexicon.build(read_conllu(data_dir / "train.conllu.zst"))
    total_docs = total_statements = total_bytes = 0
    for split in args.split or ["valid"]:
        texts = {}
        with open(data_dir / f"{split}.jsonl", encoding="utf-8") as fh:
            for line in fh:
                j = json.loads(line)
                texts[j["id"]] = j["text"]
        for s in read_conllu(data_dir / f"{split}.conllu.zst"):    # held-out lemmas append, as in train.py
            for t in s.tokens:
                lexicon.add_lemma(t.lemma)
                lexicon.add_feats(t.feats)
        t0 = time.time()
        docs = statements_n = exact = with_receipts = n_bytes = 0
        cur, sents = None, []

        def check(doc_id, sents):
            nonlocal docs, statements_n, exact, with_receipts, n_bytes
            text = texts[doc_id]
            enc = encode(sents, text, lexicon, surface)
            out = decode(*enc, lexicon, surface)
            docs += 1
            statements_n += len(enc[0])
            with_receipts += bool(enc[3])
            n_bytes += len(text.encode("utf-8"))
            if out == text:
                exact += 1
            else:
                raise AssertionError(f"{doc_id}: round trip differs")

        for s in read_conllu(data_dir / f"{split}.conllu.zst"):
            if s.doc_id != cur and sents:
                check(cur, sents)
                sents = []
            cur = s.doc_id
            sents.append(s)
        if sents:
            check(cur, sents)
        print(f"{args.data}/{split}: {exact}/{docs} documents, {statements_n:,} statements, {n_bytes:,} bytes rebuilt exactly "
              f"from trees + residue ({with_receipts} documents needed receipts) in {time.time() - t0:.0f}s")
        total_docs += docs
        total_statements += statements_n
        total_bytes += n_bytes
    print(f"PHASE 0 ROUND TRIP: {total_docs} documents, {total_statements:,} statements, {total_bytes:,} bytes, all exact")


if __name__ == "__main__":
    main()
