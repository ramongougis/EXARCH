# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""engine/subtree_index.py — Compact Streaming Pure-CPU Lemma/Tense-Generalized Subtree & Hopf Index.

Memory- and disk-efficient two-pass streaming builder scaling cleanly to all 438,001+ parsed
TinyStories Merge trees on pure CPU (~1.0-1.5 GB RAM, ~120-240 MB .pkl.zst on disk, 0 GPU):
  - Pass 1 (streaming, near-zero RAM): builds Lexicon, RealizationTable, reverse form table,
    lemma IDF weights, syntactic parent-child/sibling co-occurrence edges, empirical head-dep
    direction stats, and fits the 0-parameter CorpusWaveletBank via pure-NumPy randomized SVD.
  - Pass 2 (streaming): converts each sentence to a compact int-tuple Merge tree (no per-node
    waveforms stored on disk!), computes exact float32 centered Renyi-2 waveforms for every
    sentence root and deduplicated slot-typed donor constituent, and populates compact int32
    generalized-lemma inverted indices.
  - On-demand hydration: retrieves top-K hosts & donors via contiguous float32 BLAS cosine
    resonance + generalized lemma overlap, then hydrates only those few trees into full
    SyntacticObject instances in <1 ms.
"""

from __future__ import annotations

import math
import pickle
import re
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

# Pure-Python CoNLL-U & dependency->Merge utilities (zero PyTorch dependencies)
_EXARCH_ROOT = Path(__file__).resolve().parent.parent
if str(_EXARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXARCH_ROOT))

from core.corpus import Lexicon, RealizationTable, Sentence, read_conllu
from core.merge import (
    DEP_AFTER,
    DEP_BEFORE,
    SO,
    dependency_to_merge,
    leaf_spans,
    order_bit as old_order_bit,
)

from algebra.wavelets import CorpusWaveletBank, RenyiSemiringCombiner, WaveformGrid
from algebra.workspace import SyntacticObject, hydrate_compact_tree

_CONTENT_STOPWORDS: FrozenSet[str] = frozenset({
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with", "by",
    "from", "as", "is", "be", "was", "were", "are", "been", "being", "have", "has", "had",
    "do", "does", "did", "that", "this", "these", "those", "it", "its", "he", "him", "his",
    "she", "her", "hers", "they", "them", "their", "we", "us", "our", "i", "me", "my",
    "you", "your", "not", "no", "so", "if", "then", "than", "there", "here", "when", "where",
    "who", "what", "which", "would", "could", "should", "will", "can", "may", "might", "must",
    "very", "just", "too", "also", "all", "one", "two", "some", "any", "into", "out", "up",
    "down", "about", "over", "after", "before", "because", "while", "until", "once", "upon",
    "'s", "'re", "'m", "'ve", "'ll", "'d", "n't", "whose", "now", "here", "hi", "hello",
    ".", ",", "!", "?", ";", ":", '"', "'", "-", "--", "(", ")", "...", "``", "''", "`",
})

_SLOT_ELIGIBLE_UPOS: FrozenSet[str] = frozenset({"NOUN", "PROPN", "ADJ"})
_FORBIDDEN_NONCLAUSAL_UPOS: FrozenSet[str] = frozenset({"PUNCT", "VERB", "AUX", "SCONJ", "INTJ"})
_CP_MARKERS: FrozenSet[str] = frozenset({
    "because", "when", "while", "if", "although", "though", "after", "before", "until",
    "since", "that", "who", "which", "where", "to", "as",
})
_SENT_END_PUNCT: FrozenSet[str] = frozenset({".", "!", "?", ";", ":"})
_TOKEN_RE = re.compile(r"[A-Za-z]+|'[A-Za-z]+|\d+|[.,!?;:\"]")
_PRES_CUES: FrozenSet[str] = frozenset({"is", "are", "am", "'s", "'re", "'m", "'ve", "do", "does", "have", "has"})
_PAST_CUES: FrozenSet[str] = frozenset({"was", "were", "did", "had"})

# Unified 5-tuple SlotSignature:
#   Nominal/Adj : (head_upos, has_case, has_det, number_feat, is_coord)
#   CP Phase    : ("CP", marker_lemma, is_finite, "_", False)
#   vP Phase    : ("vP", valency_str, is_past_bool, tense_tag, is_coord)
SlotSignature = Tuple[str, object, bool, str, bool]

_MASK64 = 0xFFFFFFFFFFFFFFFF


def _mix64(x: int) -> int:
    """Fast SplitMix64 bijection for 64-bit generalized lemma skeleton hashing."""
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _fast_pair_hash(a: int, b: int) -> int:
    lo, hi = (a, b) if a <= b else (b, a)
    return _mix64(lo ^ _mix64(hi + 0xD6E8FEB86659FD93))


def _extract_number_feat(feats: str) -> str:
    if not feats or feats == "_":
        return "_"
    for part in feats.split("|"):
        if part.startswith("Number="):
            return part
    return "_"


def _extract_tense_feat(feats: str) -> Optional[str]:
    if not feats or feats == "_":
        return None
    for part in feats.split("|"):
        if part.startswith("Tense="):
            return part.split("=", 1)[1]
    return None


def _is_clean_nonclausal_constituent(node: SyntacticObject) -> bool:
    """Reject finite/copular clauses masquerading as ADJ/NOUN heads in UD (e.g., 'The girl was curious')."""
    leaves = node.iter_leaves()
    for lf in leaves:
        if lf.upos in _FORBIDDEN_NONCLAUSAL_UPOS:
            return False
    if node.head_upos == "ADJ":
        if len(leaves) > 2 or any(lf.upos not in ("ADJ", "ADV") for lf in leaves):
            return False
    return True


def constituent_slot_signature(node: SyntacticObject) -> SlotSignature:
    """Compute fine-grained syntactic / Minimalist Phase slot signature.

    Supports BOTH nominal/adjectival slots AND Phase-bounded clausal/verbal slots (Extension 1):
      - Nominal/Adj: (head_upos, has_case, has_det, number_feat, is_coord)
      - CP Phase   : ("CP", marker_lemma, is_finite, "_", False)
      - vP Phase   : ("vP", valency, is_past, tense_tag, is_coord)
    """
    head_upos = node.head_upos or "UNK"

    # Extension 1: Phase-Bounded CP & v*P detection for verbal projections
    if head_upos == "VERB" and not node.is_leaf:
        marker: Optional[str] = None
        has_before_subj = False
        has_after_obj = False
        is_coord = False
        cur = node
        while not cur.is_leaf:
            d = cur.dep
            d_upos = d.head_upos
            d_lem = d.head_lemma.lower()
            if d.is_leaf and d_lem in _CP_MARKERS and (
                d_upos in ("SCONJ", "PART")
                or (d_upos == "PRON" and "PronType=Rel" in d.feats)
                or (d_upos == "ADV" and d_lem == "where")
            ):
                marker = d_lem
            elif d_upos == "CCONJ" or any(lf.upos == "CCONJ" for lf in d.iter_leaves()):
                is_coord = True
            elif d_upos in ("NOUN", "PROPN", "PRON"):
                if cur.order_bit == DEP_BEFORE:
                    has_before_subj = True
                else:
                    has_after_obj = True
            cur = cur.head

        is_finite = "VerbForm=Fin" in node.head_feats
        if marker is not None:
            return ("CP", marker, is_finite, "_", False)
        if not has_before_subj and not is_coord:
            valency = "trans" if has_after_obj else "intrans"
            tense = _extract_tense_feat(node.head_feats) or "NonFin"
            # Preserve auxiliary Number (e.g. 'is located' vs 'are located') to enforce vP agreement
            aux_num = "_"
            for lf in node.iter_leaves():
                if lf.upos == "AUX" and "Number=" in lf.feats:
                    aux_num = _extract_number_feat(lf.feats)
                    break
            return ("vP", valency, tense == "Past", f"{tense}:{aux_num}", False)

    has_case = False
    has_det = False
    is_coord = False
    if not node.is_leaf:
        cur = node
        while not cur.is_leaf:
            dep_upos = cur.dep.head_upos
            if dep_upos == "ADP" or dep_upos == "PART":
                has_case = True
            elif dep_upos == "DET":
                has_det = True
            elif dep_upos == "CCONJ" or any(lf.upos == "CCONJ" for lf in cur.dep.iter_leaves()):
                is_coord = True
            elif cur.dep.is_leaf and cur.dep.upos == "PRON" and "Poss=Yes" in cur.dep.feats:
                has_det = True
            cur = cur.head
    num_feat = _extract_number_feat(node.head_feats) if head_upos in ("NOUN", "PROPN") else "_"
    return (head_upos, has_case, has_det, num_feat, is_coord)


@dataclass
class IndexedSentence:
    sent_id: int
    doc_id: str
    pos_in_doc: int
    surface_text: str
    compact_tree: Tuple
    n_leaves: int
    content_lemmas: Tuple[int, ...]
    tense: Optional[str]


@dataclass
class DonorConstituent:
    donor_id: int
    compact_tree: Tuple
    slot_sig: SlotSignature
    head_lemma_id: int
    content_lemmas: Tuple[int, ...]
    lemma_hash: int
    source_sent_id: int
    count: int = 1


@dataclass
class PromptAnalysis:
    raw_text: str
    tokens: List[str]
    lemmas: List[str]
    all_lemma_ids: FrozenSet[int]
    content_lemma_ids: FrozenSet[int]
    target_tense: Optional[str]
    waveform: np.ndarray
    question_intent: Optional[str] = None  # "WHAT_IS" | "WHERE" | "WHO" | "WHY" | "WHEN" | "HOW" | None
    bridged_lemmas: Dict[str, List[str]] = field(default_factory=dict)


_Q_WHAT_IS_RE = re.compile(r"^\s*what(?:'s|\s+is|\s+are|\s+was|\s+were)\b", re.IGNORECASE)
_Q_WHERE_RE = re.compile(r"^\s*where(?:'s|\s+is|\s+are|\s+was|\s+were|\s+did|\s+do|\s+does)\b", re.IGNORECASE)
_Q_WHO_RE = re.compile(r"^\s*who(?:'s|\s+is|\s+are|\s+was|\s+were|\s+did|\s+does)\b", re.IGNORECASE)
_Q_WHY_RE = re.compile(r"^\s*why\b", re.IGNORECASE)
_Q_WHEN_RE = re.compile(r"^\s*when\b", re.IGNORECASE)
_Q_HOW_RE = re.compile(r"^\s*how\b", re.IGNORECASE)

_INTENT_HOST_PATTERNS: Dict[str, re.Pattern] = {
    "WHAT_IS": re.compile(r"\b(?:is|are|was|were)\s+(?:a|an|the)\b|\brefers?\s+to\b|\bdefined\s+as\b|\bmeans?\b", re.IGNORECASE),
    "WHERE": re.compile(r"\b(?:located|situated|lies?|found|in\s+the|in\s+[A-Z]|near\s+|north|south|east|west|city|country|state|borough|river|island|county|capital)\b"),
    "WHO": re.compile(r"\b(?:was|is)\s+(?:a|an|the)\s+(?:[A-Za-z-]+\s+){0,2}(?:author|writer|king|queen|president|leader|researcher|scientist|musician|actor|player|priest|general|emperor|politician|philosopher|historian|artist|inventor|born)\b|\bborn\s+in\b", re.IGNORECASE),
    "WHY": re.compile(r"\b(?:because|due\s+to|since|reason|in\s+order\s+to|as\s+a\s+result|led\s+to|caused)\b", re.IGNORECASE),
    "WHEN": re.compile(r"\b(?:in\s+\d{3,4}|during\s+the|century|on\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)|after\s+|before\s+)\b"),
    "HOW": re.compile(r"\b(?:by\s+[a-z]+ing|using\s+|through\s+|via\s+|works?\s+by|operated\s+by|process\s+of|method)\b", re.IGNORECASE),
}


def detect_question_intent(text: str) -> Optional[str]:
    """Zero-parameter deterministic Wh-Question Intent Router."""
    if _Q_WHAT_IS_RE.search(text):
        return "WHAT_IS"
    if _Q_WHERE_RE.search(text):
        return "WHERE"
    if _Q_WHO_RE.search(text):
        return "WHO"
    if _Q_WHY_RE.search(text):
        return "WHY"
    if _Q_WHEN_RE.search(text):
        return "WHEN"
    if _Q_HOW_RE.search(text):
        return "HOW"
    return None


_ANAPHORIC_OPENERS = frozenset({
    "he", "she", "it", "they", "this", "that", "these", "those", "there",
    "however", "thus", "also", "meanwhile", "then", "and", "but", "so", "therefore",
})


def _is_wiki_header(text: str) -> bool:
    t = text.strip()
    return "= =" in t or t.startswith("=") or t.endswith("=")


def _starts_anaphoric(text: str) -> bool:
    toks = text.lstrip('"\'(').split(None, 1)
    if not toks:
        return False
    w = toks[0].strip(",.;:!?\"'").lower()
    return w in _ANAPHORIC_OPENERS


class HopfSubtreeIndex:
    """Compact pure-CPU generalized subtree-similarity index & corpus wavelet store."""

    def __init__(
        self,
        grid: WaveformGrid,
        combiner: RenyiSemiringCombiner,
        lexicon: Lexicon,
        upos_table: List[str],
        realization: RealizationTable,
        wavelet_bank: CorpusWaveletBank,
        lemma_idf: Dict[int, float],
        form_to_meta: Dict[str, Tuple[str, str, str]],
        sentences: List[IndexedSentence],
        next_sent_map: Dict[int, int],
        lemma_to_sents: Dict[int, np.ndarray],
        donors: List[DonorConstituent],
        donors_by_slot: Dict[SlotSignature, np.ndarray],
        lemma_to_donors: Dict[int, np.ndarray],
        sent_wf_unit: np.ndarray,
        donor_wf_unit: np.ndarray,
    ):
        self.grid = grid
        self.combiner = combiner
        self.lexicon = lexicon
        self.upos_table = upos_table
        self.realization = realization
        self.wavelet_bank = wavelet_bank
        self.lemma_idf = lemma_idf
        self.form_to_meta = form_to_meta
        self.sentences = sentences
        self.next_sent_map = next_sent_map
        self.lemma_to_sents = lemma_to_sents
        self.donors = donors
        self.donors_by_slot = donors_by_slot
        self.lemma_to_donors = lemma_to_donors
        self._sent_wf_unit = np.asarray(sent_wf_unit, dtype=np.float32)
        self._donor_wf_unit = np.asarray(donor_wf_unit, dtype=np.float32)

        # Transient runtime caches (not saved to disk, rebuilt cheaply on load)
        self._sent_tree_cache: OrderedDict[int, SyntacticObject] = OrderedDict()
        self._donor_tree_cache: OrderedDict[int, SyntacticObject] = OrderedDict()
        self._exact_surface_set: Optional[Set[str]] = None
        self._slot_sets: Dict[SlotSignature, Set[int]] = {}
        self._semantic_bridge = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_sent_tree_cache"] = OrderedDict()
        state["_donor_tree_cache"] = OrderedDict()
        state["_exact_surface_set"] = None
        state["_slot_sets"] = {}
        state["_semantic_bridge"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._sent_tree_cache = OrderedDict()
        self._donor_tree_cache = OrderedDict()
        self._exact_surface_set = None
        self._slot_sets = {}
        self._semantic_bridge = None

    @property
    def semantic_bridge(self):
        if getattr(self, "_semantic_bridge", None) is None:
            from engine.semantic_bridge import SemanticSynonymBridge
            self._semantic_bridge = SemanticSynonymBridge(self)
        return self._semantic_bridge

    def get_sentence_tree(self, sent_id: int) -> SyntacticObject:
        """Hydrate full SyntacticObject (with centered Renyi-2 waveforms) for a sentence on demand."""
        cached = self._sent_tree_cache.get(sent_id)
        if cached is not None:
            self._sent_tree_cache.move_to_end(sent_id)
            return cached
        tree = hydrate_compact_tree(
            self.sentences[sent_id].compact_tree,
            self.lexicon,
            self.upos_table,
            self.wavelet_bank,
            self.combiner,
        )
        self._sent_tree_cache[sent_id] = tree
        if len(self._sent_tree_cache) > 512:
            self._sent_tree_cache.popitem(last=False)
        return tree

    def get_donor_tree(self, donor_id: int) -> SyntacticObject:
        """Hydrate full SyntacticObject (with centered Renyi-2 waveforms) for a donor subtree on demand."""
        cached = self._donor_tree_cache.get(donor_id)
        if cached is not None:
            self._donor_tree_cache.move_to_end(donor_id)
            return cached
        tree = hydrate_compact_tree(
            self.donors[donor_id].compact_tree,
            self.lexicon,
            self.upos_table,
            self.wavelet_bank,
            self.combiner,
        )
        self._donor_tree_cache[donor_id] = tree
        if len(self._donor_tree_cache) > 1024:
            self._donor_tree_cache.popitem(last=False)
        return tree

    def is_content_lemma(self, lemma_id: int) -> bool:
        if lemma_id <= 0 or lemma_id >= len(self.lexicon):
            return False
        s = self.lexicon.lemma_string(lemma_id).lower()
        return len(s) >= 2 and s not in _CONTENT_STOPWORDS and any(ch.isalpha() for ch in s)

    def generalized_similarity(
        self,
        query_lemmas: FrozenSet[int],
        target_lemmas: Sequence[int] | FrozenSet[int],
    ) -> Tuple[int, float]:
        """Count of detected similarities under lemma/tense generalization + IDF-weighted score."""
        if not query_lemmas or not target_lemmas:
            return 0, 0.0
        shared = [lid for lid in target_lemmas if lid in query_lemmas]
        if not shared:
            return 0, 0.0
        shared_idf = sum(self.lemma_idf.get(lid, 1.0) for lid in shared)
        query_idf = sum(self.lemma_idf.get(lid, 1.0) for lid in query_lemmas)
        return len(shared), float(shared_idf / max(query_idf, 1e-9))

    def _fallback_lemmatize(self, tok_lower: str) -> Tuple[str, str, str]:
        if tok_lower in self.form_to_meta:
            return self.form_to_meta[tok_lower]
        if self.lexicon.lemma_rank(tok_lower) != self.lexicon.UNK_LEMMA:
            return (tok_lower, "NOUN", "_")
        candidates = []
        if tok_lower.endswith("ies") and len(tok_lower) > 4:
            candidates.append((tok_lower[:-3] + "y", "NOUN", "Number=Plur"))
        if tok_lower.endswith("ing") and len(tok_lower) > 5:
            stem = tok_lower[:-3]
            candidates.append((stem, "VERB", "Tense=Pres|VerbForm=Part"))
            candidates.append((stem + "e", "VERB", "Tense=Pres|VerbForm=Part"))
            if len(stem) >= 2 and stem[-1] == stem[-2]:
                candidates.append((stem[:-1], "VERB", "Tense=Pres|VerbForm=Part"))
        if tok_lower.endswith("ed") and len(tok_lower) > 4:
            stem = tok_lower[:-2]
            candidates.append((stem, "VERB", "Tense=Past|VerbForm=Fin"))
            candidates.append((stem + "e", "VERB", "Tense=Past|VerbForm=Fin"))
            if len(stem) >= 2 and stem[-1] == stem[-2]:
                candidates.append((stem[:-1], "VERB", "Tense=Past|VerbForm=Fin"))
        if tok_lower.endswith("es") and len(tok_lower) > 4:
            candidates.append((tok_lower[:-2], "NOUN", "Number=Plur"))
        if tok_lower.endswith("s") and len(tok_lower) > 3 and not tok_lower.endswith("ss"):
            candidates.append((tok_lower[:-1], "NOUN", "Number=Plur"))
        for cand_lemma, upos, feats in candidates:
            if self.lexicon.lemma_rank(cand_lemma) != self.lexicon.UNK_LEMMA:
                return (cand_lemma, upos, feats)
        return (tok_lower, "NOUN", "_")

    def analyze_prompt(self, text: str) -> PromptAnalysis:
        tokens = _TOKEN_RE.findall(text)
        lemmas: List[str] = []
        all_ids: Set[int] = set()
        content_ids: Set[int] = set()
        tense_counts: Counter = Counter()
        content_wfs: List[np.ndarray] = []
        bridged_lemmas: Dict[str, List[str]] = {}

        for idx_t, tok in enumerate(tokens):
            t_low = tok.lower()
            lemma, upos, feats = self._fallback_lemmatize(t_low)
            lemmas.append(lemma)
            lid = self.lexicon.lemma_rank(lemma)
            if lid == self.lexicon.UNK_LEMMA:
                lid = self.lexicon.lemma_rank(tok)

            needs_bridge = False
            if lid != self.lexicon.UNK_LEMMA:
                all_ids.add(lid)
                if self.is_content_lemma(lid):
                    content_ids.add(lid)
                    content_wfs.append(self.wavelet_bank.get_lemma_waveform(lid))
                    postings = self.lemma_to_sents.get(lid)
                    df = len(postings) if postings is not None else 0
                    if df <= 2:
                        needs_bridge = True
            elif len(t_low) >= 3 and t_low not in _CONTENT_STOPWORDS and any(ch.isalpha() for ch in t_low):
                needs_bridge = True

            # Lightweight Zero-Parameter Semantic/Synonym + Spectral SVD Bridge for OOV or ultra-rare words
            if needs_bridge:
                bridges = self.semantic_bridge.resolve_oov_or_rare(tok, lemma, min_df=3, max_bridges=2)
                if bridges:
                    bridged_lemmas[t_low] = [f"{bls}({via})" for _, bls, via in bridges]
                    for blid, _, _ in bridges:
                        all_ids.add(blid)
                        if blid not in content_ids:
                            content_ids.add(blid)
                            content_wfs.append(self.wavelet_bank.get_lemma_waveform(blid))

            # Accurate finite tense detection (handles contractions like what's, I'm, do you like)
            if t_low in _PAST_CUES:
                tense_counts["Past"] += 2
            elif t_low in _PRES_CUES:
                # Distinguish possessive "'s" (princess's) from copula "'s" (what's, he's, that's)
                prev_low = tokens[idx_t - 1].lower() if idx_t > 0 else ""
                if t_low != "'s" or prev_low in ("what", "who", "where", "how", "it", "he", "she", "that", "there", "here"):
                    tense_counts["Pres"] += 2
            elif upos in ("VERB", "AUX"):
                tense = _extract_tense_feat(feats)
                if tense in ("Past", "Pres") and "VerbForm=Part" not in feats and "VerbForm=Inf" not in feats:
                    tense_counts[tense] += 1

        # Preserve host's natural tense when the prompt has no explicit finite verb (e.g. 'spaceship', 'Tell me a story.')
        target_tense: Optional[str] = tense_counts.most_common(1)[0][0] if tense_counts else None

        if not content_wfs:
            prompt_wf = np.zeros(self.grid.num_points, dtype=np.float64)
        else:
            prompt_wf = content_wfs[0].copy()
            for wf in content_wfs[1:]:
                prompt_wf = self.combiner.combine(prompt_wf, wf)

        return PromptAnalysis(
            raw_text=text,
            tokens=tokens,
            lemmas=lemmas,
            all_lemma_ids=frozenset(all_ids),
            content_lemma_ids=frozenset(content_ids),
            target_tense=target_tense,
            waveform=prompt_wf,
            question_intent=detect_question_intent(text),
            bridged_lemmas=bridged_lemmas,
        )

    def retrieve_similar_sentences(
        self,
        query_lemmas: FrozenSet[int],
        query_waveform: np.ndarray,
        top_k: int = 24,
        prefer_followups: bool = True,
        exclude_sent_ids: Optional[Set[int]] = None,
        question_intent: Optional[str] = None,
        prefer_opener: bool = False,
    ) -> List[Tuple[int, int, float, float]]:
        """Fast generalized-lemma + float32 BLAS waveform sentence retrieval with Wh-Question Intent Routing."""
        excl = exclude_sent_ids or set()
        n_sents = len(self.sentences)
        if n_sents == 0:
            return []

        intent_pat = _INTENT_HOST_PATTERNS.get(question_intent) if question_intent else None
        # For direct factual questions (WHAT_IS / WHERE / WHO / WHY / WHEN), match answering sentences directly
        # rather than jumping immediately to next_sent_map follow-up sentences.
        use_followups = prefer_followups and (question_intent not in ("WHAT_IS", "WHERE", "WHO", "WHY", "WHEN"))

        # Fast vectorized IDF accumulation across inverted postings (handles 438K sentences in ~15 ms!)
        idf_acc = np.zeros(n_sents, dtype=np.float32)
        cnt_acc = np.zeros(n_sents, dtype=np.int16)
        query_idf = max(sum(self.lemma_idf.get(lid, 1.0) for lid in query_lemmas), 1e-6)

        for lid in query_lemmas:
            postings = self.lemma_to_sents.get(lid)
            if postings is not None and len(postings) > 0:
                w = np.float32(self.lemma_idf.get(lid, 1.0) / query_idf)
                idf_acc[postings] += w
                cnt_acc[postings] += 1

        # Select top candidate pool by generalized similarity first (avoids Python-looping 438K items!)
        cand_pool_size = min(n_sents, max(top_k * 20, 400))
        lex_scores = 2.4 * idf_acc + 0.35 * cnt_acc.astype(np.float32)
        nz = np.flatnonzero(cnt_acc > 0)

        q_norm = float(np.linalg.norm(query_waveform))
        q_unit = (query_waveform / max(q_norm, 1e-12)).astype(np.float32) if q_norm > 1e-12 else None

        if len(nz) > cand_pool_size:
            part = np.argpartition(-lex_scores[nz], cand_pool_size)[:cand_pool_size]
            cand_sids = nz[part]
        elif len(nz) > 0:
            cand_sids = nz
        else:
            # Pure waveform fallback when no lexical lemma matched
            if q_unit is not None:
                sims = self._sent_wf_unit @ q_unit
                cand_sids = np.argpartition(-sims, min(cand_pool_size, n_sents - 1))[:cand_pool_size]
            else:
                cand_sids = np.arange(min(cand_pool_size, n_sents), dtype=np.int32)

        scored: Dict[int, Tuple[int, float, float, float]] = {}
        for sid_np in cand_sids:
            sid = int(sid_np)
            s = self.sentences[sid]
            if _is_wiki_header(s.surface_text):
                continue
            n_shared = int(cnt_acc[sid])
            idf_sim = float(idf_acc[sid])
            wf_cos = float(self._sent_wf_unit[sid] @ q_unit) if q_unit is not None else 0.0
            intent_bonus = 1.25 if (intent_pat is not None and intent_pat.search(s.surface_text)) else 0.0
            opener_pen = -0.65 if (prefer_opener and _starts_anaphoric(s.surface_text)) else 0.0
            score = 2.4 * idf_sim + 0.35 * n_shared + 1.0 * wf_cos + intent_bonus + opener_pen

            if sid not in excl and 4 <= s.n_leaves <= 36:
                prev = scored.get(sid)
                if prev is None or score > prev[3]:
                    scored[sid] = (n_shared, idf_sim, wf_cos, score)

            if use_followups and sid in self.next_sent_map:
                nxt = self.next_sent_map[sid]
                if nxt not in excl:
                    s_nxt = self.sentences[nxt]
                    if 4 <= s_nxt.n_leaves <= 36 and not _is_wiki_header(s_nxt.surface_text):
                        nxt_n = int(cnt_acc[nxt])
                        nxt_idf = float(idf_acc[nxt])
                        nxt_cos = float(self._sent_wf_unit[nxt] @ q_unit) if q_unit is not None else 0.0
                        nxt_pen = -0.65 if (prefer_opener and _starts_anaphoric(s_nxt.surface_text)) else 0.0
                        nxt_score = 0.85 * score + 1.2 * nxt_idf + 0.6 * nxt_cos + 0.45 + nxt_pen
                        prev = scored.get(nxt)
                        if prev is None or nxt_score > prev[3]:
                            scored[nxt] = (max(n_shared, nxt_n), max(idf_sim, nxt_idf), nxt_cos, nxt_score)

        ranked = sorted(scored.items(), key=lambda kv: -kv[1][3])[:top_k]
        return [(sid, v[0], v[1], v[2]) for sid, v in ranked]

    def retrieve_donors_for_slot(
        self,
        slot_sig: SlotSignature,
        query_lemmas: FrozenSet[int],
        query_waveform: np.ndarray,
        excised_waveform: np.ndarray,
        exclude_lemma_hash: int,
        top_k: int = 32,
    ) -> List[DonorConstituent]:
        """Retrieve slot-compatible donors via generalized lemma bridge + float32 BLAS resonance."""
        pool_arr = self.donors_by_slot.get(slot_sig)
        if pool_arr is None or len(pool_arr) == 0:
            return []

        pool_set = self._slot_sets.get(slot_sig)
        if pool_set is None:
            pool_set = set(int(x) for x in pool_arr)
            self._slot_sets[slot_sig] = pool_set

        cand_ids: Set[int] = set()
        # 1. Donors sharing generalized content lemmas with the prompt (capped per lemma for speed)
        for lid in query_lemmas:
            d_arr = self.lemma_to_donors.get(lid)
            if d_arr is not None:
                added = 0
                for did_np in d_arr:
                    did = int(did_np)
                    if did in pool_set:
                        cand_ids.add(did)
                        added += 1
                        if added >= 30:
                            break

        # 2. Top-K donors by float32 centered Renyi-2 resonance with excised slot + prompt waveform
        ex_norm = float(np.linalg.norm(excised_waveform))
        q_norm = float(np.linalg.norm(query_waveform))
        if ex_norm > 1e-12 or q_norm > 1e-12:
            target_dir = np.zeros(self.grid.num_points, dtype=np.float32)
            if ex_norm > 1e-12:
                target_dir += np.float32(0.70) * (excised_waveform / ex_norm).astype(np.float32)
            if q_norm > 1e-12:
                target_dir += np.float32(0.30) * (query_waveform / q_norm).astype(np.float32)
            sims = self._donor_wf_unit[pool_arr] @ target_dir
            k_take = min(max(top_k, 40), len(pool_arr))
            if len(pool_arr) > k_take:
                top_local = np.argpartition(-sims, k_take)[:k_take]
            else:
                top_local = np.arange(len(pool_arr))
            for idx in top_local:
                cand_ids.add(int(pool_arr[int(idx)]))

        out: List[DonorConstituent] = []
        for did in cand_ids:
            d = self.donors[did]
            if d.lemma_hash == exclude_lemma_hash:
                continue
            out.append(d)
        return out

    def is_verbatim_memorized(self, surface_text: str) -> bool:
        if self._exact_surface_set is None:
            self._exact_surface_set = {
                re.sub(r"\s+", " ", s.surface_text.strip().lower()) for s in self.sentences
            }
        norm = re.sub(r"\s+", " ", surface_text.strip().lower())
        return norm in self._exact_surface_set

    def save(self, path: str | Path, zstd_level: int = 3) -> int:
        """Save index to disk; uses zstd compression transparently when path ends with '.zst'."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if str(p).endswith(".zst"):
            import zstandard

            cctx = zstandard.ZstdCompressor(level=zstd_level)
            with open(p, "wb") as raw_fh:
                with cctx.stream_writer(raw_fh) as zfh:
                    pickle.dump(self, zfh, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            with open(p, "wb") as fh:
                pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return p.stat().st_size

    @classmethod
    def load(cls, path: str | Path) -> "HopfSubtreeIndex":
        p = Path(path)
        if p.is_dir() and (p / "hopf.sqlite").exists():
            from engine.disk_store import DiskHopfSubtreeIndex
            return DiskHopfSubtreeIndex.open(p)
        if str(p).endswith(".zst"):
            import zstandard

            dctx = zstandard.ZstdDecompressor()
            with open(p, "rb") as raw_fh:
                with dctx.stream_reader(raw_fh) as zfh:
                    obj = pickle.load(zfh)
        else:
            with open(p, "rb") as fh:
                obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected HopfSubtreeIndex, got {type(obj)}")
        return obj

    @classmethod
    def build_from_conllu(
        cls,
        conllu_path: str | Path,
        max_sentences: Optional[int] = None,
        dim: int = 64,
        beta: float = 1.0,
        centered: bool = True,
        min_donor_leaves: int = 1,
        max_donor_leaves: int = 11,
        max_sentence_tokens: int = 36,
        min_donor_count: Optional[int] = None,
        seed: int = 42,
        verbose: bool = True,
    ) -> "HopfSubtreeIndex":
        """Two-pass streaming pure-CPU builder with Role-Typed Verb Prototypes (Ext 2) & vP/CP Phase Donors (Ext 1)."""
        t_start = time.perf_counter()

        # ---- PASS 1: Streaming vocabulary, realization, IDF, syntactic edges, & directed verb-role edges ----
        lemma_counts: Counter = Counter()
        feats_counts: Counter = Counter()
        lemma_df: Counter = Counter()
        form_counts: Dict[str, Counter] = defaultdict(Counter)
        realization = RealizationTable()
        upos_set: Set[str] = set()
        dep_before_upos: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0])

        raw_edge_counts: Dict[Tuple[str, str], float] = defaultdict(float)
        # Extension 2: Directed (verb_lemma, role, arg_lemma) counts for selectional preference prototypes
        raw_role_counts: Dict[Tuple[str, str, str], float] = defaultdict(float)
        n_pass1 = 0

        for s in read_conllu(conllu_path):
            ntok = len(s.tokens)
            if not (2 <= ntok <= max_sentence_tokens):
                continue
            # Skip WikiText section header lines like "= = History = ="
            if s.tokens[0].form == "=" and s.tokens[-1].form == "=":
                continue
            n_pass1 += 1
            seen_lemmas: Set[str] = set()
            children_by_head: Dict[int, List[int]] = defaultdict(list)

            for i, tok in enumerate(s.tokens):
                lem = tok.lemma
                fts = tok.feats
                upos_set.add(tok.upos)
                lemma_counts[lem] += 1
                feats_counts[fts] += 1
                seen_lemmas.add(lem)
                form_counts[tok.form.lower()][(lem, tok.upos, fts)] += 1

                form = tok.form
                if i == 0 and form[:1].isupper() and not lem[:1].isupper():
                    form = form[:1].lower() + form[1:]
                realization.counts[(lem, fts)][form] += 1

                h = tok.head
                if 0 <= h < ntok:
                    h_tok = s.tokens[h]
                    a_l, b_l = (h_tok.lemma, lem) if h_tok.lemma <= lem else (lem, h_tok.lemma)
                    raw_edge_counts[(a_l, b_l)] += 1.5
                    children_by_head[h].append(i)
                    rec_u = dep_before_upos[(h_tok.upos, tok.upos)]
                    rec_u[0] += 1 if i < h else 0
                    rec_u[1] += 1
                    # Directed verb-argument role collection (nsubj, obj, obl)
                    if h_tok.upos == "VERB" and tok.upos in ("NOUN", "PROPN", "PRON"):
                        base_rel = tok.deprel.split(":", 1)[0]
                        if base_rel in ("nsubj", "obj", "obl"):
                            raw_role_counts[(h_tok.lemma, base_rel, lem)] += 1.0

            for ch_list in children_by_head.values():
                if 2 <= len(ch_list) <= 6:
                    for ai in range(len(ch_list)):
                        la = s.tokens[ch_list[ai]].lemma
                        for bi in range(ai + 1, len(ch_list)):
                            lb = s.tokens[ch_list[bi]].lemma
                            a_l, b_l = (la, lb) if la <= lb else (lb, la)
                            raw_edge_counts[(a_l, b_l)] += 0.5

            for lem in seen_lemmas:
                lemma_df[lem] += 1

            if max_sentences is not None and n_pass1 >= max_sentences:
                break
            if verbose and n_pass1 % 100000 == 0:
                print(f"  [Pass 1] Streamed {n_pass1:,} sentences ({time.perf_counter() - t_start:.1f}s)...", flush=True)

        if n_pass1 == 0:
            raise ValueError(f"No valid sentences found in {conllu_path}")

        # Build Lexicon sorted by frequency
        sorted_lemmas = [w for w, _ in sorted(lemma_counts.items(), key=lambda kv: (-kv[1], kv[0])) if w != "<unk>"]
        sorted_feats = [f for f, _ in sorted(feats_counts.items(), key=lambda kv: (-kv[1], kv[0])) if f != "_"]
        lexicon = Lexicon(sorted_lemmas, sorted_feats)
        upos_table = sorted(upos_set)
        upos_to_id = {u: i for i, u in enumerate(upos_table)}

        form_to_meta: Dict[str, Tuple[str, str, str]] = {
            f: c.most_common(1)[0][0] for f, c in form_counts.items()
        }
        del form_counts

        lemma_idf: Dict[int, float] = {
            lexicon.lemma_rank(lem): math.log((n_pass1 + 1.0) / (df + 1.0)) + 1.0
            for lem, df in lemma_df.items()
        }
        del lemma_df

        # Precompute content-lemma boolean mask for O(1) lookup in Pass 2
        is_content_mask = [False] * len(lexicon)
        for lid in range(1, len(lexicon)):
            ls = lexicon.lemma_string(lid).lower()
            if len(ls) >= 2 and ls not in _CONTENT_STOPWORDS and any(ch.isalpha() for ch in ls):
                is_content_mask[lid] = True

        # Convert top syntactic edges to lemma IDs & fit CorpusWaveletBank
        top_active = min(len(lexicon), 4096)
        id_edges: List[Tuple[int, int, float]] = []
        for (la, lb), w in raw_edge_counts.items():
            if w < 1.5 and n_pass1 > 50000:
                continue
            ua = lexicon.lemma_rank(la)
            ub = lexicon.lemma_rank(lb)
            if 0 < ua < top_active and 0 < ub < top_active:
                id_edges.append((ua, ub, w))
        del raw_edge_counts

        grid = WaveformGrid(num_points=dim)
        combiner = RenyiSemiringCombiner(beta=beta, centered=centered)
        wavelet_bank = CorpusWaveletBank.fit_from_syntactic_edges(
            grid=grid,
            vocab_size=len(lexicon),
            edges=id_edges,
            dep_before_prob={k: (v[0], v[1]) for k, v in dep_before_upos.items()},
            top_active_vocab=top_active,
            seed=seed,
        )
        del id_edges

        # Extension 2: Build directed verb-argument selectional prototypes mu_{(verb_id, role)}
        id_role_edges: List[Tuple[int, str, int, float]] = []
        for (vl, role, al), w in raw_role_counts.items():
            vid = lexicon.lemma_rank(vl)
            aid = lexicon.lemma_rank(al)
            if vid > 0 and aid > 0:
                id_role_edges.append((vid, role, aid, w))
        del raw_role_counts
        wavelet_bank.build_verb_role_profiles(id_role_edges, min_role_weight=2.0)
        del id_role_edges

        if verbose:
            print(
                f"  [Pass 1 done] {n_pass1:,} sentences | {len(lexicon):,} lemmas | "
                f"{len(wavelet_bank.verb_role_profiles):,} verb-role prototypes | "
                f"spectral wavelets fit in {time.perf_counter() - t_start:.1f}s",
                flush=True,
            )

        # Precompute float32 lemma & feature waveform caches for blazing Pass 2 speed
        lemma_wf_f32 = wavelet_bank.lemma_waveforms.astype(np.float32)
        feat_wf_f32 = [
            wavelet_bank.get_feature_perturbation(fid).astype(np.float32) for fid in range(len(lexicon.feats))
        ]
        combine_f32 = combiner.combine_f32

        # Auto-select min_donor_count=2 on large corpora (>50k sentences) to keep clean grammatical donors
        eff_min_donor_count = min_donor_count if min_donor_count is not None else (2 if n_pass1 > 50000 else 1)

        # ---- PASS 2: Streaming compact Merge tree construction & centered Renyi-2 waveforms ----
        t_p2 = time.perf_counter()
        sentences: List[IndexedSentence] = []
        sent_wfs: List[np.ndarray] = []
        next_sent_map: Dict[int, int] = {}
        lemma_to_sents_tmp: Dict[int, List[int]] = defaultdict(list)

        # Donor accumulation (deduplicated by (fast_lemma_hash, slot_sig))
        donor_records: List[DonorConstituent] = []
        donor_wfs: List[np.ndarray] = []
        donor_dedup: Dict[Tuple[int, SlotSignature], int] = {}

        prev_doc_id: Optional[str] = None
        prev_sid: Optional[int] = None
        doc_pos: Dict[str, int] = defaultdict(int)
        n_seen_p2 = 0

        for sent in read_conllu(conllu_path):
            ntok = len(sent.tokens)
            if not (2 <= ntok <= max_sentence_tokens):
                continue
            if sent.tokens[0].form == "=" and sent.tokens[-1].form == "=":
                continue
            n_seen_p2 += 1
            if max_sentences is not None and n_seen_p2 > max_sentences:
                break

            tokens = sent.tokens
            heads = [t.head for t in tokens]
            deprels = [t.deprel for t in tokens]
            lids = [lexicon.lemma_rank(t.lemma) for t in tokens]
            fids = [lexicon.feats_rank(t.feats) for t in tokens]
            trees = dependency_to_merge(heads, deprels, lids, fids)
            if len(trees) != 1:
                continue

            old_root = trees[0]
            spans = leaf_spans(old_root)
            sid = len(sentences)

            # Single-pass bottom-up walk tracking both Nominal/Adj AND vP/CP Phase signatures in O(1):
            # (0:comp, 1:wf, 2:lh, 3:head_lid, 4:head_upos, 5:head_feats, 6:n_leaves,
            #  7:nonclausal, 8:adj_pure, 9:has_case, 10:has_det, 11:is_coord, 12:has_cconj,
            #  13:content_set, 14:has_end_punct, 15:cp_marker, 16:has_before_subj, 17:has_after_obj, 18:aux_num)
            def walk(node: SO, is_root: bool):
                if node.is_leaf:
                    tok = tokens[node.inst]
                    lid = node.lemma
                    fid = node.feats
                    uid = upos_to_id[tok.upos]
                    wf = lemma_wf_f32[lid] if fid <= 0 else (lemma_wf_f32[lid] + feat_wf_f32[fid])
                    lh = _mix64(lid + 0x1000003)
                    nonclausal = tok.upos not in _FORBIDDEN_NONCLAUSAL_UPOS
                    adj_pure = tok.upos in ("ADJ", "ADV")
                    has_cc = tok.upos == "CCONJ"
                    has_ep = tok.form in _SENT_END_PUNCT or tok.upos == "PUNCT"
                    aux_num = _extract_number_feat(tok.feats) if tok.upos == "AUX" else "_"
                    cset = {lid} if is_content_mask[lid] else set()
                    comp = (lid, fid, uid)
                    res = (
                        comp, wf, lh, lid, tok.upos, tok.feats, 1,
                        nonclausal, adj_pure, False, False, False, has_cc, cset,
                        has_ep, None, False, False, aux_num,
                    )
                    if not is_root and min_donor_leaves <= 1 <= max_donor_leaves:
                        _maybe_add_donor(res, sid)
                    return res

                h_res = walk(node.head, False)
                d_res = walk(node.dep, False)
                ob = old_order_bit(node, spans)
                ob_opt = ob if ob in (DEP_BEFORE, DEP_AFTER) else None
                comp = (h_res[0], d_res[0], ob_opt)
                wf = combine_f32(h_res[1], d_res[1])
                lh = _fast_pair_hash(h_res[2], d_res[2])
                head_lid = h_res[3]
                head_upos = h_res[4]
                head_feats = h_res[5]
                n_lf = h_res[6] + d_res[6]
                nonclausal = h_res[7] and d_res[7]
                adj_pure = h_res[8] and d_res[8]
                has_ep = h_res[14] or d_res[14]
                aux_num = h_res[18] if h_res[18] != "_" else d_res[18]

                dep_upos = d_res[4]
                has_case = h_res[9] or (dep_upos in ("ADP", "PART"))
                dep_is_poss = d_res[6] == 1 and dep_upos == "PRON" and ("Poss=Yes" in d_res[5])
                has_det = h_res[10] or (dep_upos == "DET") or dep_is_poss
                has_cconj = h_res[12] or d_res[12]
                is_coord = h_res[11] or (dep_upos == "CCONJ") or d_res[12]
                cset = h_res[13] | d_res[13]

                # Track CP marker & vP argument structure along VERB head spine
                cp_marker = h_res[15]
                has_before_subj = h_res[16]
                has_after_obj = h_res[17]
                if head_upos == "VERB":
                    if d_res[6] == 1:
                        d_lem = lexicon.lemma_string(d_res[3]).lower()
                        if d_lem in _CP_MARKERS and (
                            dep_upos in ("SCONJ", "PART")
                            or (dep_upos == "PRON" and "PronType=Rel" in d_res[5])
                            or (dep_upos == "ADV" and d_lem == "where")
                        ):
                            cp_marker = d_lem
                    if dep_upos in ("NOUN", "PROPN", "PRON"):
                        if ob_opt == DEP_BEFORE:
                            has_before_subj = True
                        elif ob_opt == DEP_AFTER:
                            has_after_obj = True

                res = (
                    comp, wf, lh, head_lid, head_upos, head_feats, n_lf,
                    nonclausal, adj_pure, has_case, has_det, is_coord, has_cconj, cset,
                    has_ep, cp_marker, has_before_subj, has_after_obj, aux_num,
                )
                if not is_root and min_donor_leaves <= n_lf <= max_donor_leaves:
                    _maybe_add_donor(res, sid)
                return res

            def _maybe_add_donor(res, cur_sid: int) -> None:
                (
                    comp, wf, lh, head_lid, head_upos, head_feats, n_lf,
                    nonclausal, adj_pure, has_case, has_det, is_coord, _hcc, cset,
                    has_ep, cp_marker, has_before_subj, has_after_obj, aux_num,
                ) = res
                if not cset:
                    return

                sig: Optional[SlotSignature] = None
                # Branch A: Nominal / Proper Noun / Adjectival donors (1-7 leaves, non-clausal)
                if head_upos in _SLOT_ELIGIBLE_UPOS and nonclausal and n_lf <= 7:
                    if head_upos == "ADJ" and (n_lf > 2 or not adj_pure):
                        return
                    num_f = _extract_number_feat(head_feats) if head_upos in ("NOUN", "PROPN") else "_"
                    if head_upos == "NOUN" and not has_case and not has_det and num_f == "Number=Sing":
                        return
                    sig = (head_upos, has_case, has_det, num_f, is_coord)

                # Branch B (Extension 1): Phase-Bounded CP & v*P verbal donors (2-11 leaves, no inner punct)
                elif head_upos == "VERB" and not has_ep and n_lf >= 2:
                    if cp_marker is not None and 3 <= n_lf <= max_donor_leaves:
                        is_fin = "VerbForm=Fin" in head_feats
                        sig = ("CP", cp_marker, is_fin, "_", False)
                    elif cp_marker is None and not has_before_subj and not is_coord and 2 <= n_lf <= 8:
                        valency = "trans" if has_after_obj else "intrans"
                        tense = _extract_tense_feat(head_feats) or "NonFin"
                        sig = ("vP", valency, tense == "Past", f"{tense}:{aux_num}", False)

                if sig is None:
                    return

                key = (lh, sig)
                existing_did = donor_dedup.get(key)
                if existing_did is not None:
                    donor_records[existing_did].count += 1
                else:
                    did = len(donor_records)
                    donor_dedup[key] = did
                    donor_records.append(
                        DonorConstituent(
                            donor_id=did,
                            compact_tree=comp,
                            slot_sig=sig,
                            head_lemma_id=head_lid,
                            content_lemmas=tuple(sorted(cset)),
                            lemma_hash=lh,
                            source_sent_id=cur_sid,
                            count=1,
                        )
                    )
                    donor_wfs.append(wf)

            root_res = walk(old_root, True)
            root_comp, root_wf = root_res[0], root_res[1]
            content_tuple = tuple(sorted(root_res[13]))

            # Normalize root waveform to unit float32 immediately
            rn = float(np.linalg.norm(root_wf))
            sent_wfs.append(root_wf / np.float32(max(rn, 1e-12)))

            tense_c: Counter = Counter()
            for tok in tokens:
                if tok.upos in ("VERB", "AUX"):
                    tv = _extract_tense_feat(tok.feats)
                    if tv in ("Past", "Pres"):
                        tense_c[tv] += 1
            sent_tense = tense_c.most_common(1)[0][0] if tense_c else None

            surface = (
                sent.text.strip()
                if sent.text
                else "".join(t.form + (" " if t.space_after is None else t.space_after) for t in tokens).strip()
            )
            p_idx = doc_pos[sent.doc_id]
            doc_pos[sent.doc_id] += 1

            sentences.append(
                IndexedSentence(
                    sent_id=sid,
                    doc_id=sent.doc_id,
                    pos_in_doc=p_idx,
                    surface_text=surface,
                    compact_tree=root_comp,
                    n_leaves=root_res[6],
                    content_lemmas=content_tuple,
                    tense=sent_tense,
                )
            )
            if prev_doc_id == sent.doc_id and prev_sid is not None:
                next_sent_map[prev_sid] = sid
            prev_doc_id = sent.doc_id
            prev_sid = sid

            for lid in content_tuple:
                lemma_to_sents_tmp[lid].append(sid)

            if verbose and len(sentences) % 50000 == 0:
                dt = time.perf_counter() - t_p2
                rate = len(sentences) / max(dt, 1e-6)
                print(
                    f"  [Pass 2] Indexed {len(sentences):,} trees ({rate:,.0f} sent/s) | "
                    f"raw donors={len(donor_records):,}",
                    flush=True,
                )

        # Filter donors by eff_min_donor_count & compact donor IDs + unit float32 matrix
        kept_donors: List[DonorConstituent] = []
        kept_donor_wfs: List[np.ndarray] = []
        donors_by_slot_tmp: Dict[SlotSignature, List[int]] = defaultdict(list)
        lemma_to_donors_tmp: Dict[int, List[int]] = defaultdict(list)

        for old_did, d in enumerate(donor_records):
            if d.count < eff_min_donor_count:
                continue
            new_did = len(kept_donors)
            d.donor_id = new_did
            kept_donors.append(d)
            wf = donor_wfs[old_did]
            dn = float(np.linalg.norm(wf))
            kept_donor_wfs.append(wf / np.float32(max(dn, 1e-12)))
            donors_by_slot_tmp[d.slot_sig].append(new_did)
            for lid in d.content_lemmas:
                lemma_to_donors_tmp[lid].append(new_did)

        del donor_records, donor_wfs, donor_dedup

        # Pack inverted indices into compact int32 NumPy arrays (sorted by donor frequency desc)
        lemma_to_sents = {lid: np.asarray(sids, dtype=np.int32) for lid, sids in lemma_to_sents_tmp.items()}
        donors_by_slot = {sig: np.asarray(dids, dtype=np.int32) for sig, dids in donors_by_slot_tmp.items()}
        lemma_to_donors = {
            lid: np.asarray(sorted(dids, key=lambda did: -kept_donors[did].count), dtype=np.int32)
            for lid, dids in lemma_to_donors_tmp.items()
        }

        sent_wf_mat = np.stack(sent_wfs, axis=0).astype(np.float32) if sent_wfs else np.zeros((0, dim), dtype=np.float32)
        donor_wf_mat = (
            np.stack(kept_donor_wfs, axis=0).astype(np.float32) if kept_donor_wfs else np.zeros((0, dim), dtype=np.float32)
        )

        return cls(
            grid=grid,
            combiner=combiner,
            lexicon=lexicon,
            upos_table=upos_table,
            realization=realization,
            wavelet_bank=wavelet_bank,
            lemma_idf=lemma_idf,
            form_to_meta=form_to_meta,
            sentences=sentences,
            next_sent_map=next_sent_map,
            lemma_to_sents=lemma_to_sents,
            donors=kept_donors,
            donors_by_slot=donors_by_slot,
            lemma_to_donors=lemma_to_donors,
            sent_wf_unit=sent_wf_mat,
            donor_wf_unit=donor_wf_mat,
        )
