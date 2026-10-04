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
# core/residue.py — the residue coder: everything between model E's output and the exact text

"""P(residue | derivation, externalization) of README §3.E, as a real code.

Model E emits, per statement, lemmas (a rank, or spelled bytes past the action cap), feature
bundles and the Merge derivation, plus one order bit per vertex. The residue is the rest of the
original text, coded here in four streams by count models fitted on the training annotations:

  forms      the surface form of every word given the (lemma, feats) E emitted, after the
             sentence-initial capitalization rule (one flag where it is ambiguous); unseen forms
             escape to a byte trigram
  spacing    the whitespace after every word (CoNLL-U SpaceAfter / SpacesAfter), given the word,
             the class of the next one and whether a statement boundary falls between them. A
             multiword token ("couldn't" = could + n't) is its words with empty spacing inside
  order      statements whose surface order one bit per vertex cannot express: a flag per
             statement, then the true order as choices against the order E rebuilds
  receipts   any character difference left between the rebuilt text (mapped to the corpus's raw
             format by its surface function, e.g. WikiText-103's " @-@ " artifacts) and the original
             (a flag per document, then edit operations with byte-trigram-coded insertions)

Every probability is Witten–Bell interpolated down to a proper base distribution, so the costs
add up to a decodable code length. Costs are in nats, like E's.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .corpus import Lexicon, Sentence, sentence_to_trees
from .merge import DEP_BEFORE, SO, leaf_spans, order_bit, plan_movement

STREAMS = ("forms", "spacing", "order", "receipts")


class ByteTrigram:
    """Witten–Bell interpolated byte trigram over strings with an end symbol; a proper
    distribution over all byte strings (uniform base over 257 symbols)."""

    END, START = 256, 257

    def __init__(self):
        self.tables: List[Dict[Tuple[int, ...], Counter]] = [defaultdict(Counter) for _ in range(3)]
        self.totals: List[Dict[Tuple[int, ...], Tuple[int, int]]] = [{}, {}, {}]

    def fit(self, strings: Iterable[str]) -> "ByteTrigram":
        for s in strings:
            h = (self.START, self.START)
            for x in list(s.encode("utf-8")) + [self.END]:
                for order, ctx in enumerate(((), (h[1],), h)):
                    self.tables[order][ctx][x] += 1
                h = (h[1], x)
        self.totals = [{c: (sum(v.values()), len(v)) for c, v in t.items()} for t in self.tables]
        return self

    def nats(self, s: str) -> float:
        total, h = 0.0, (self.START, self.START)
        for x in list(s.encode("utf-8")) + [self.END]:
            p = 1.0 / 257
            for order, ctx in enumerate(((), (h[1],), h)):
                cnt = self.tables[order].get(ctx)
                if cnt is not None:
                    n, d = self.totals[order][ctx]
                    p = (cnt.get(x, 0) + d * p) / (n + d)
            total -= math.log(p)
            h = (h[1], x)
        return total


class Backoff:
    """Witten–Bell interpolation over discrete outcomes. `ctxs` lists contexts from most to least
    specific (the last is usually the empty tuple); `base` is the probability of the outcome under
    a proper base distribution."""

    def __init__(self, n_levels: int):
        self.tables: List[Dict[tuple, Counter]] = [defaultdict(Counter) for _ in range(n_levels)]
        self.totals: List[Dict[tuple, Tuple[int, int]]] = []

    def add(self, ctxs: Sequence[tuple], y) -> None:
        for t, c in zip(self.tables, ctxs):
            t[c][y] += 1

    def finalize(self) -> None:
        self.totals = [{c: (sum(v.values()), len(v)) for c, v in t.items()} for t in self.tables]

    def prob(self, ctxs: Sequence[tuple], y, base: float) -> float:
        p = max(base, 1e-300)   # a very long unseen string can underflow its base probability
        for t, tot, c in reversed(list(zip(self.tables, self.totals, ctxs))):
            cnt = t.get(c)
            if cnt is not None:
                n, d = tot[c]
                p = (cnt.get(y, 0) + d * p) / (n + d)
        return p


def word_class(form: str) -> str:
    """Coarse class of a surface token for spacing contexts: punctuation stands for itself."""
    if not form:
        return "∅"
    if len(form) <= 2 and not any(ch.isalnum() for ch in form):
        return form
    if form[0].isdigit():
        return "0"
    if form[0].isupper():
        return "Aa"
    if form[0] == "'" or form.lower() == "n't":
        return "'x"
    return "a"


def rebuilt_order(tree: SO) -> List[int]:
    """Surface positions in the order E's transition system rebuilds them: the dependent's block
    before the head's for DEP_BEFORE, after it otherwise (residue vertices default to after, as
    the linearizer's teacher does)."""
    spans = leaf_spans(tree)

    def rec(s: SO) -> List[int]:
        if s.is_leaf:
            return [s.inst]
        h, d = rec(s.head), rec(s.dep)
        return d + h if order_bit(s, spans) == DEP_BEFORE else h + d

    return rec(tree)


def word_spacing(sent: Sentence) -> List[str]:
    """Whitespace after each word: empty inside a multiword token; the range's own value (else its
    last word's) after one; one space where the annotation says nothing."""
    out = [" " if t.space_after is None else t.space_after for t in sent.tokens]
    for a, b, _, sa in sent.mwt:
        for i in range(a, b):
            out[i] = ""
        tail = sent.tokens[b].space_after
        out[b] = sa if sa is not None else (tail if tail is not None else " ")
    return out


class ResidueCoder:
    """Fitted on training documents; `cost(sentences, text)` returns nats per stream for one
    held-out document and whether its text was rebuilt exactly before receipts."""

    def __init__(self, lexicon: Lexicon, n_lemma_actions: int, n_feats_actions: int, max_spell_bytes: int,
                 surface: Optional[Callable[[str], str]] = None, movement_index: int = 0):
        self.lexicon = lexicon
        self.surface = surface or (lambda s: s)    # parsed text → the corpus's raw format (core.corpus.load_surface)
        self.movement_index = movement_index       # > 0: E derives crossing dependents by IM(1..this) (im_movement)
        self.n_lemma_actions = n_lemma_actions
        self.n_feats_actions = n_feats_actions
        self.max_spell_bytes = max_spell_bytes
        self.forms = Backoff(3)        # (lemma, feats) → (lemma,) → ()
        self.caps = Backoff(1)
        self.spacing = Backoff(4)      # (word, next class, boundary) → (class, next class, boundary) → (boundary,) → ()
        self.exact = Backoff(2)        # (length bucket,) → ()
        self.receipts_flag = Backoff(1)
        self.form_chars = ByteTrigram()
        self.space_chars = ByteTrigram()
        self.order_hits = [1, 1]       # Laplace counts: true next == E's next among the remaining, or not

    # ---- what E emitted, as strings --------------------------------------------------------
    def emitted(self, lemma: str, feats: str) -> Tuple[str, str]:
        r = self.lexicon.lemma_rank(lemma)
        if r < self.n_lemma_actions:
            lem = self.lexicon.lemma_string(r)
        else:
            lem = self.lexicon.lemma_string(r).encode("utf-8")[:self.max_spell_bytes].decode("utf-8", "replace")
        f = self.lexicon.feats_rank(feats)
        return lem, self.lexicon.feats_string(f if f < self.n_feats_actions else Lexicon.NO_FEATS)

    @staticmethod
    def _split_initial(form: str, lem: str) -> Tuple[str, bool]:
        """(form as stored, capitalization flag) under the sentence-initial rule."""
        if form[:1].isupper() and not lem[:1].isupper():
            return form[:1].lower() + form[1:], True
        return form, False

    # ---- events of one document --------------------------------------------------------------
    def _events(self, sents: Sequence[Sentence]):
        """Yield (stream, contexts, outcome) for forms/caps/spacing, then per-statement order data."""
        words = [(si, t) for si, s in enumerate(sents) for t in s.tokens]
        spacing = [sa for s in sents for sa in word_spacing(s)]
        for k, (si, t) in enumerate(words):
            lem, fts = self.emitted(t.lemma, t.feats)
            form, cap = (self._split_initial(t.form, lem) if t.idx == 0 else (t.form, False))
            yield "forms", ((lem, fts), (lem,), ()), form
            if t.idx == 0 and form[:1].islower():
                yield "caps", ((),), cap
            nxt = words[k + 1][1].form if k + 1 < len(words) else "</d>"
            boundary = k + 1 == len(words) or words[k + 1][0] != si
            yield "spacing", ((t.form, word_class(nxt), boundary), (word_class(t.form), word_class(nxt), boundary), (boundary,), ()), spacing[k]

    def _statements(self, sents: Sequence[Sentence]):
        """(length bucket, E's rebuilt order, surface order) per statement; with movement, the order of
        the derivation `plan_movement` gives (the one the linearizer emits)."""
        for s in sents:
            for tree in sentence_to_trees(s, self.lexicon):
                r = rebuilt_order(plan_movement(tree, self.movement_index)[0] if self.movement_index > 0 else tree)
                yield (min(len(r), 60) // 6,), r, sorted(r)

    @staticmethod
    def rebuild_text(sents: Sequence[Sentence]) -> str:
        return "".join(t.form + sa for s in sents for t, sa in zip(s.tokens, word_spacing(s)))

    # ---- fitting ---------------------------------------------------------------------------------
    def fit(self, docs: Iterable[Tuple[Sequence[Sentence], str]], order_docs: int = 5000) -> "ResidueCoder":
        form_types, space_types = set(), set()
        for d, (sents, text) in enumerate(docs):
            for stream, ctxs, y in self._events(sents):
                getattr(self, stream).add(ctxs, y)
                if stream == "forms":
                    form_types.add(y)
                elif stream == "spacing":
                    space_types.add(y)
            self.receipts_flag.add(((),), self.surface(self.rebuild_text(sents)) != text)
            if d < order_docs:
                for bucket, r, true in self._statements(sents):
                    self.exact.add((bucket, ()), r == true)
                    if r != true:
                        self._count_order(r, true)
        for m in (self.forms, self.caps, self.spacing, self.exact, self.receipts_flag):
            m.finalize()
        self.form_chars.fit(sorted(form_types))
        self.space_chars.fit(sorted(space_types))
        return self

    def _count_order(self, r: List[int], true: List[int]) -> None:
        remaining = list(r)
        for pos in true[:-1]:
            self.order_hits[0 if remaining[0] == pos else 1] += 1
            remaining.remove(pos)

    # ---- coding ---------------------------------------------------------------------------------
    def _order_nats(self, r: List[int], true: List[int]) -> float:
        p_hit = self.order_hits[0] / sum(self.order_hits)
        nats, remaining = 0.0, list(r)
        for pos in true[:-1]:
            m = len(remaining)
            nats -= math.log(p_hit if remaining[0] == pos else (1 - p_hit) / (m - 1))
            remaining.remove(pos)
        return nats

    def _receipt_nats(self, rebuilt: str, text: str) -> float:
        """Edit script rebuilt → text: per edit its kind (3), start offset, deleted length and
        inserted bytes (byte trigram); a final 'no more edits' marker."""
        nats, L = 0.0, len(rebuilt) + 1
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, rebuilt, text, autojunk=False).get_opcodes():
            if tag == "equal":
                continue
            nats += math.log(3) + math.log(L)
            if tag in ("replace", "delete"):
                nats += math.log(L)
            if tag in ("replace", "insert"):
                nats += self.form_chars.nats(text[j1:j2])
        return nats + math.log(L)

    def cost(self, sents: Sequence[Sentence], text: str) -> Tuple[Dict[str, float], bool]:
        out = dict.fromkeys(STREAMS, 0.0)
        for stream, ctxs, y in self._events(sents):
            if stream == "forms":
                out["forms"] -= math.log(self.forms.prob(ctxs, y, math.exp(-self.form_chars.nats(y))))
            elif stream == "caps":
                out["forms"] -= math.log(self.caps.prob(ctxs, y, 0.5))
            else:
                out["spacing"] -= math.log(self.spacing.prob(ctxs, y, math.exp(-self.space_chars.nats(y))))
        for bucket, r, true in self._statements(sents):
            ok = r == true
            out["order"] -= math.log(self.exact.prob((bucket, ()), ok, 0.5))
            if not ok:
                out["order"] += self._order_nats(r, true)
        rebuilt = self.surface(self.rebuild_text(sents))
        exact = rebuilt == text
        out["receipts"] -= math.log(self.receipts_flag.prob(((),), not exact, 0.5))
        if not exact:
            out["receipts"] += self._receipt_nats(rebuilt, text)
        return out, exact
