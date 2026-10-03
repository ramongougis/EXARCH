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
# core/corpus.py — CoNLL-U adapter, frozen lexicon (leaf rank table), realization lookup

"""Front-end adapter between persisted parse annotations and the Merge layer.

The analysis front end (README §3.A: Stanza UD parsing) is not part of this module;
it consumes CoNLL-U, the format every UD parser emits, so the model never depends on
a parser package. The `Lexicon` is the frozen leaf rank table of README §4.7:
frequency ranks assigned once, new items appended, never re-ranked implicitly.
Morphological realization is a lookup (README §3.E), kept here as `RealizationTable`.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from .merge import SO, dependency_to_merge


@dataclass
class Token:
    idx: int          # 0-based position in the sentence
    form: str
    lemma: str
    upos: str
    feats: str        # normalized "A=x|B=y" or "_"
    head: int         # 0-based head index, -1 for root
    deprel: str


@dataclass
class Sentence:
    tokens: List[Token] = field(default_factory=list)
    sent_id: str = ""
    text: str = ""

    def __len__(self) -> int:
        return len(self.tokens)


def normalize_feats(feats: str) -> str:
    """Canonical feature-bundle string: sorted 'A=x|B=y', or '_' when empty."""
    if not feats or feats == "_":
        return "_"
    return "|".join(sorted(p for p in feats.split("|") if p))


def read_conllu(source: Union[str, Path, Iterable[str]]) -> Iterator[Sentence]:
    """Parse CoNLL-U text/file/lines into Sentences.

    Multiword-token ranges ("1-2") and empty nodes ("8.1") are skipped, so the
    remaining ids are consecutive and basic-dependency heads stay valid.
    """
    if isinstance(source, (str, Path)) and Path(str(source)).exists():
        with open(source, encoding="utf-8") as fh:
            yield from read_conllu(list(fh))
        return
    lines = source.splitlines() if isinstance(source, str) else source
    sent = Sentence()
    for raw in lines:
        line = raw.rstrip("\n")
        if not line.strip():
            if sent.tokens:
                yield sent
            sent = Sentence()
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            if body.startswith("sent_id"):
                sent.sent_id = body.split("=", 1)[1].strip() if "=" in body else ""
            elif body.startswith("text"):
                sent.text = body.split("=", 1)[1].strip() if "=" in body else ""
            continue
        cols = line.split("\t")
        if len(cols) < 8:
            continue
        tid = cols[0]
        if "-" in tid or "." in tid:
            continue
        head = int(cols[6]) if cols[6] not in ("_", "") else 0
        sent.tokens.append(Token(
            idx=int(tid) - 1,
            form=cols[1],
            lemma=cols[2] if cols[2] != "_" else cols[1],
            upos=cols[3],
            feats=normalize_feats(cols[5]),
            head=head - 1,
            deprel=cols[7],
        ))
    if sent.tokens:
        yield sent


class Lexicon:
    """Frozen leaf rank table: lemma strings and feature-bundle strings → ranks.

    Rank 0 is reserved: lemma "<unk>" and feats "_" (no features). Ranks are frequency
    order at build time; later additions are appended (README §4.7).
    """

    UNK_LEMMA = 0
    NO_FEATS = 0
    VERSION = 1

    def __init__(self, lemmas: Optional[Sequence[str]] = None, feats: Optional[Sequence[str]] = None):
        self.lemmas: List[str] = ["<unk>"]
        self.feats: List[str] = ["_"]
        self._lemma_index: Dict[str, int] = {"<unk>": 0}
        self._feats_index: Dict[str, int] = {"_": 0}
        for s in (lemmas or []):
            self.add_lemma(s)
        for s in (feats or []):
            self.add_feats(s)

    @classmethod
    def build(cls, sentences: Iterable[Sentence], min_count: int = 1) -> "Lexicon":
        lc: Counter = Counter()
        fc: Counter = Counter()
        for s in sentences:
            for t in s.tokens:
                lc[t.lemma] += 1
                fc[t.feats] += 1
        lemmas = [w for w, c in sorted(lc.items(), key=lambda kv: (-kv[1], kv[0])) if c >= min_count and w != "<unk>"]
        feats = [f for f, c in sorted(fc.items(), key=lambda kv: (-kv[1], kv[0])) if f != "_"]
        return cls(lemmas, feats)

    def add_lemma(self, s: str) -> int:
        r = self._lemma_index.get(s)
        if r is None:
            r = len(self.lemmas)
            self.lemmas.append(s)
            self._lemma_index[s] = r
        return r

    def add_feats(self, s: str) -> int:
        s = normalize_feats(s)
        r = self._feats_index.get(s)
        if r is None:
            r = len(self.feats)
            self.feats.append(s)
            self._feats_index[s] = r
        return r

    def lemma_rank(self, s: str) -> int:
        return self._lemma_index.get(s, self.UNK_LEMMA)

    def feats_rank(self, s: str) -> int:
        return self._feats_index.get(normalize_feats(s), self.NO_FEATS)

    def lemma_string(self, r: int) -> str:
        return self.lemmas[r]

    def feats_string(self, r: int) -> str:
        return self.feats[r]

    def __len__(self) -> int:
        return len(self.lemmas)

    def save(self, path: Union[str, Path]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"version": self.VERSION, "lemmas": self.lemmas[1:], "feats": self.feats[1:]}, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Lexicon":
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("version") != cls.VERSION:
            raise ValueError(f"lexicon version {d.get('version')} != {cls.VERSION}")
        return cls(d["lemmas"], d["feats"])


class RealizationTable:
    """(lemma, feats) → most frequent surface form. Mismatches are residue, not model output."""

    def __init__(self):
        self.counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)

    def build(self, sentences: Iterable[Sentence]) -> "RealizationTable":
        for s in sentences:
            for t in s.tokens:
                self.counts[(t.lemma, t.feats)][t.form] += 1
        return self

    def realize(self, lemma: str, feats: str) -> Optional[str]:
        c = self.counts.get((lemma, normalize_feats(feats)))
        if not c:
            return None
        return c.most_common(1)[0][0]

    def coverage(self, sentences: Iterable[Sentence]) -> float:
        """Fraction of tokens whose form equals the table's realization (1 − residue share)."""
        hit = total = 0
        for s in sentences:
            for t in s.tokens:
                total += 1
                hit += int(self.realize(t.lemma, t.feats) == t.form)
        return hit / max(1, total)

    def save(self, path: Union[str, Path]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump([[l, f, dict(c)] for (l, f), c in self.counts.items()], fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "RealizationTable":
        t = cls()
        with open(path, encoding="utf-8") as fh:
            for l, f, c in json.load(fh):
                t.counts[(l, f)] = Counter(c)
        return t


def sentence_to_trees(sentence: Sentence, lexicon: Lexicon, slot_priority: Optional[Dict[str, int]] = None) -> List[SO]:
    """Deterministic conversion of one parsed sentence into Merge tree(s) with occurrence-indexed leaves."""
    heads = [t.head for t in sentence.tokens]
    deprels = [t.deprel for t in sentence.tokens]
    lemma_ids = [lexicon.lemma_rank(t.lemma) for t in sentence.tokens]
    feats_ids = [lexicon.feats_rank(t.feats) for t in sentence.tokens]
    return dependency_to_merge(heads, deprels, lemma_ids, feats_ids, slot_priority=slot_priority)


def realize_tokens(
    tokens: Iterable[Tuple[int, int, Optional[bytes]]],
    lexicon: Lexicon,
    table: Optional[RealizationTable] = None,
) -> List[str]:
    """Surface strings for generated (lemma rank, feats rank, spelled bytes) tokens."""
    out = []
    for lemma, feats, spelled in tokens:
        lemma_s = spelled.decode("utf-8", "replace") if spelled else lexicon.lemma_string(lemma)
        feats_s = lexicon.feats_string(feats)
        form = table.realize(lemma_s, feats_s) if table is not None else None
        out.append(form if form is not None else lemma_s)
    return out
