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

import io
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from .merge import SO, dependency_to_merge


@dataclass(slots=True)   # millions of tokens per corpus: no per-instance __dict__
class Token:
    idx: int          # 0-based position in the sentence
    form: str
    lemma: str
    upos: str
    feats: str        # normalized "A=x|B=y" or "_"
    head: int         # 0-based head index, -1 for root
    deprel: str
    space_after: Optional[str] = None   # MISC SpaceAfter / SpacesAfter; None = unspecified (one space)


@dataclass
class Sentence:
    tokens: List[Token] = field(default_factory=list)
    sent_id: str = ""
    text: str = ""
    doc_id: str = ""  # from "# newdoc id = ..." — the statement's document (story)
    # multiword tokens: (first word idx, last word idx, surface, space_after) — "couldn't" = could + n't
    mwt: List[Tuple[int, int, str, Optional[str]]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.tokens)


def normalize_feats(feats: str) -> str:
    """Canonical feature-bundle string: sorted 'A=x|B=y', or '_' when empty."""
    if not feats or feats == "_":
        return "_"
    return "|".join(sorted(p for p in feats.split("|") if p))


def open_text(path: Union[str, Path], mode: str = "r"):
    """Open a UTF-8 text file, transparently (de)compressing `.zst` paths. mode 'r' or 'w'."""
    p = str(path)
    if not p.endswith(".zst"):
        return open(p, mode, encoding="utf-8", newline="" if mode == "w" else None)
    import zstandard  # Phase 0 storage dependency, only needed for compressed records
    if mode == "r":
        fh = open(p, "rb")
        return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh, read_across_frames=True), encoding="utf-8")
    if mode == "w":
        fh = open(p, "wb")
        # newline="" keeps "\n" as written; the platform default would store CRLF on Windows
        return io.TextIOWrapper(zstandard.ZstdCompressor(level=9).stream_writer(fh), encoding="utf-8", newline="", write_through=True)
    raise ValueError(mode)


_SPACE_ESCAPES = {"s": " ", "t": "\t", "n": "\n", "r": "\r", "p": "|", "\\": "\\"}


def misc_space_after(misc: str) -> Optional[str]:
    """Whitespace after a token per its CoNLL-U MISC field: SpaceAfter=No → "", SpacesAfter=... unescaped
    (\\s \\t \\n \\r \\p \\\\), None when the field says nothing (one space by convention)."""
    if not misc or misc == "_":
        return None
    for kv in misc.split("|"):
        if kv == "SpaceAfter=No":
            return ""
        if kv.startswith("SpacesAfter="):
            return sys.intern(re.sub(r"\\(.)", lambda m: _SPACE_ESCAPES.get(m.group(1), m.group(0)), kv.split("=", 1)[1]))
    return None


def read_conllu(source: Union[str, Path, Iterable[str]]) -> Iterator[Sentence]:
    """Parse CoNLL-U text/file/lines (plain or .zst) into Sentences, streaming.

    Word lines become tokens with consecutive ids, so basic-dependency heads stay valid;
    multiword-token ranges ("1-2") go to `Sentence.mwt` and empty nodes ("8.1") are skipped.
    MISC spacing is kept per token and per range (the residue coder rebuilds the text from it).
    `# newdoc id = X` comments set `doc_id` on the sentences that follow.
    """
    if isinstance(source, (str, Path)) and Path(str(source)).exists():
        with open_text(source) as fh:
            yield from read_conllu(fh)
        return
    lines = source.splitlines() if isinstance(source, str) else source
    doc_id = ""
    sent = Sentence()
    for raw in lines:
        line = raw.rstrip("\n")
        if not line.strip():
            if sent.tokens:
                yield sent
            sent = Sentence(doc_id=doc_id)
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            if body.startswith("newdoc id") and "=" in body:
                doc_id = body.split("=", 1)[1].strip()
                sent.doc_id = doc_id
            elif body.startswith("sent_id"):
                sent.sent_id = body.split("=", 1)[1].strip() if "=" in body else ""
            elif body.startswith("text"):
                sent.text = body.split("=", 1)[1].strip() if "=" in body else ""
            continue
        cols = line.split("\t")
        if len(cols) < 8:
            continue
        tid = cols[0]
        misc = cols[9] if len(cols) > 9 else "_"
        if "." in tid:
            continue
        if "-" in tid:
            a, b = tid.split("-")
            sent.mwt.append((int(a) - 1, int(b) - 1, sys.intern(cols[1]), misc_space_after(misc)))
            continue
        head = int(cols[6]) if cols[6] not in ("_", "") else 0
        sent.tokens.append(Token(
            idx=int(tid) - 1,
            # interned: a corpus repeats a few thousand distinct strings millions of times
            form=sys.intern(cols[1]),
            lemma=sys.intern(cols[2] if cols[2] != "_" else cols[1]),
            upos=sys.intern(cols[3]),
            feats=sys.intern(normalize_feats(cols[5])),
            head=head - 1,
            deprel=sys.intern(cols[7]),
            space_after=misc_space_after(misc),
        ))
    if sent.tokens:
        yield sent


# ---- corpus surface formats --------------------------------------------------------------------
# A corpus whose raw text is not what the parser should read (README §3.A item 5: WikiText-103's
# " @-@ " artifacts) is parsed in a clean form; its surface function maps the text rebuilt from the
# annotations back to the raw format deterministically, so the residue coder's receipts only pay
# for the exceptions. A prepared dataset declares its surface in <data>/surface.json.

_WT_NUMBER = re.compile(r"\d+(?:[.,]\d+)+")


def wikitext_detokenize(row: str) -> str:
    """One WikiText-103 row's content with its tokenization artifacts joined: " @-@ " → "-",
    " @,@ " → ",", " @.@ " → "." (what the parser reads)."""
    return row.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")


def wikitext_retokenize(text: str) -> str:
    """Inverse of `wikitext_detokenize` for WikiText's rules: a hyphen between two non-space characters
    becomes " @-@ "; then "," and "." inside purely numeric tokens become " @,@ " / " @.@ " (numbers with
    letters attached, like "1.7m" or "1,000th", stay as they are)."""
    text = re.sub(r"(?<=\S)-(?=\S)", " @-@ ", text)
    return " ".join(t.replace(",", " @,@ ").replace(".", " @.@ ") if _WT_NUMBER.fullmatch(t) else t
                    for t in text.split(" "))


def wikitext_surface(parsed: str) -> str:
    """Text the parser read (detokenized rows separated by blank lines) → WikiText-103 raw article:
    each row framed as " " + content + " \\n" with its artifacts restored."""
    return "".join(" " + wikitext_retokenize(p.strip()) + " \n" for p in parsed.split("\n\n") if p.strip())


SURFACES: Dict[str, Callable[[str], str]] = {"wikitext": wikitext_surface}


def load_surface(data_dir: Union[str, Path]) -> Optional[Callable[[str], str]]:
    """The surface function a prepared dataset declares in surface.json, or None (text is parsed as is)."""
    p = Path(data_dir) / "surface.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return SURFACES[json.load(fh)["surface"]]


def group_by_document(sentences: Iterable[Sentence]) -> Dict[str, List[Sentence]]:
    """Sentences → ordered {doc_id: [sentences]} (insertion order of first appearance)."""
    docs: Dict[str, List[Sentence]] = {}
    for s in sentences:
        docs.setdefault(s.doc_id, []).append(s)
    return docs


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
    """(lemma, feats) → most frequent surface form, plus the one near-deterministic rule that
    matters most in prose: sentence-initial capitalization. Everything else is residue."""

    def __init__(self):
        self.counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)

    def build(self, sentences: Iterable[Sentence]) -> "RealizationTable":
        for s in sentences:
            for i, t in enumerate(s.tokens):
                form = t.form
                if i == 0 and form[:1].isupper() and not t.lemma[:1].isupper():
                    form = form[:1].lower() + form[1:]      # store the uncapitalized form; the rule re-adds it
                self.counts[(t.lemma, t.feats)][form] += 1
        return self

    def realize(self, lemma: str, feats: str, sentence_initial: bool = False) -> Optional[str]:
        c = self.counts.get((lemma, normalize_feats(feats)))
        if not c:
            return None
        form = c.most_common(1)[0][0]
        if sentence_initial and form[:1].islower():
            form = form[:1].upper() + form[1:]
        return form

    def misses(self, sentences: Iterable[Sentence]) -> Tuple[int, int, int]:
        """(tokens, tokens whose form the lookup does not reproduce, UTF-8 bytes of those forms)."""
        total = miss = miss_bytes = 0
        for s in sentences:
            for i, t in enumerate(s.tokens):
                total += 1
                if self.realize(t.lemma, t.feats, sentence_initial=(i == 0)) != t.form:
                    miss += 1
                    miss_bytes += len(t.form.encode("utf-8"))
        return total, miss, miss_bytes

    def coverage(self, sentences: Iterable[Sentence]) -> float:
        """Fraction of tokens whose form equals the table's realization (1 − residue share)."""
        total, miss, _ = self.misses(sentences)
        return (total - miss) / max(1, total)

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
    """Surface strings for generated (lemma rank, feats rank, spelled bytes) tokens of one statement."""
    out = []
    for i, (lemma, feats, spelled) in enumerate(tokens):
        lemma_s = spelled.decode("utf-8", "replace") if spelled else lexicon.lemma_string(lemma)
        feats_s = lexicon.feats_string(feats)
        form = table.realize(lemma_s, feats_s, sentence_initial=(i == 0)) if table is not None else None
        out.append(form if form is not None else lemma_s)
    return out
