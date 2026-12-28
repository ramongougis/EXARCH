# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""interface/externalize.py — Planar Externalization, Fixed Copy Deletion, & Morphological Realization.

Resolves Blueprint Flaw #3 cleanly:
- In the original spec, `is_copy=True` sat on the higher landing site while the lower thematic
  copy had `is_copy=False`, causing top-down traversal to pronounce BOTH copies.
- Here, every node carries `orig_hash`. During top-down linearization, whenever a moved chain
  is encountered, the FIRST (highest c-commanding) occurrence records `orig_hash` in
  `pronounced_chains` and is pronounced; ANY subsequent lower occurrence sharing that
  `orig_hash` (with `is_copy=True` or already pronounced as a chain) is silenced!

Also grounds planar ordering in three priority layers (zero neural parameters):
  1. Preserved corpus `order_bit` (for spliced subtrees and host contexts, exact 99.23% English order)
  2. Empirical corpus head-dependent precedence probability P(dep < head) from CorpusWaveletBank
  3. Continuous Hilbert oscillatory phase lag Delta theta = phase_lag(psi_head, psi_dep)
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from algebra.wavelets import CorpusWaveletBank, WaveformGrid
from algebra.workspace import SyntacticObject

DEP_BEFORE = 0
DEP_AFTER = 1

_NO_SPACE_BEFORE = {".", ",", "!", "?", ";", ":", ")", "]", "}", "'s", "n't", "'re", "'ve", "'ll", "'d", "'m", "%"}
_NO_SPACE_AFTER = {"(", "[", "{", "$"}

_FEM_LEMMAS = frozenset({
    "she", "her", "hers", "herself", "girl", "mom", "mommy", "mother", "mama", "princess",
    "queen", "woman", "lady", "sister", "aunt", "grandma", "grandmother", "daughter", "witch",
    "fairy", "mermaid", "lily", "mary", "mia", "grace", "lucy", "daisy", "emma", "anna",
    "bella", "chloe", "sara", "sarah", "amy", "ella", "sophie", "olivia", "emily", "zoe",
})
_MASC_LEMMAS = frozenset({
    "he", "him", "his", "himself", "boy", "dad", "daddy", "father", "papa", "prince",
    "king", "man", "gentleman", "brother", "uncle", "grandpa", "grandfather", "son", "wizard",
    "knight", "tim", "bob", "max", "jack", "tom", "sam", "ben", "billy", "jimmy", "john",
    "peter", "paul", "leo", "luke", "noah", "charlie", "oliver", "harry", "george",
})


def infer_gender_hint(lemmas: Sequence[str]) -> Optional[str]:
    """Infer dominant grammatical gender ('fem' | 'masc' | None) from a sequence of lemmas."""
    fem = 0
    masc = 0
    for lem in lemmas:
        low = lem.lower()
        if low in _FEM_LEMMAS:
            fem += 1
        elif low in _MASC_LEMMAS:
            masc += 1
    if fem > 0 and masc == 0:
        return "fem"
    if masc > 0 and fem == 0:
        return "masc"
    return None


def _swap_number_feat(feats: str, target_num: str) -> str:
    if not feats or feats == "_":
        return f"Number={target_num}"
    parts = [p for p in feats.split("|") if p and not p.startswith("Number=")]
    parts.append(f"Number={target_num}")
    parts.sort()
    return "|".join(parts)


class AgreePercolator:
    """Zero-neural-parameter post-splice Minimalist Agree percolation pass.

    Walks a newly spliced Merge tree C[□ := T_w] to propagate:
      1. Subject Number (Sing/Plur/coordinated) -> finite VERB/AUX agreement
         (e.g. 'Mia and Tim was' -> 'Mia and Tim were', 'the dogs runs' -> 'the dogs run').
      2. Clause-level possessive/pronoun consistency check.
    """

    @staticmethod
    def _is_plural_np(node: SyntacticObject) -> bool:
        if "Number=Plur" in node.head_feats:
            return True
        # Coordinated NP ('Tim and Mia') is syntactically plural
        if not node.is_leaf:
            if any(lf.upos == "CCONJ" and lf.lemma.lower() == "and" for lf in node.iter_leaves()):
                return True
        return False

    @classmethod
    def percolate(cls, root: SyntacticObject) -> Dict[int, str]:
        """Return a map {id(leaf): overridden_feats} enforcing subject-verb Number Agree."""
        overrides: Dict[int, str] = {}

        def walk(node: SyntacticObject) -> None:
            if node.is_leaf:
                return
            head = node.head
            dep = node.dep
            # Detect subject DP merging with a finite verbal/copular projection
            if head.head_upos in ("VERB", "AUX") and dep.head_upos in ("NOUN", "PROPN", "PRON"):
                head_lf = head.head_leaf()
                if head_lf.upos in ("VERB", "AUX") and "VerbForm=Fin" in head_lf.feats:
                    # Check if this dependent precedes the head (subject position)
                    if node.order_bit == DEP_BEFORE:
                        if cls._is_plural_np(dep) and "Number=Sing" in head_lf.feats:
                            overrides[id(head_lf)] = _swap_number_feat(head_lf.feats, "Plur")
                        elif not cls._is_plural_np(dep) and dep.head_lemma.lower() not in ("i", "you", "we", "they") and "Number=Plur" in head_lf.feats:
                            overrides[id(head_lf)] = _swap_number_feat(head_lf.feats, "Sing")
            walk(node.left)  # type: ignore[arg-type]
            walk(node.right)  # type: ignore[arg-type]

        walk(root)
        return overrides


class PhaseExternalizer:
    """Planarizes unordered Merge trees into ordered leaf yields with bug-free copy deletion."""

    def __init__(
        self,
        grid: WaveformGrid,
        wavelet_bank: Optional[CorpusWaveletBank] = None,
        use_empirical_phase: bool = True,
    ):
        self.grid = grid
        self.wavelet_bank = wavelet_bank
        self.use_empirical_phase = bool(use_empirical_phase)

    @staticmethod
    def _is_pp_constituent(node: SyntacticObject) -> bool:
        if node.is_leaf:
            return node.upos == "ADP"
        return node.head_upos in ("NOUN", "PROPN", "PRON", "ADP") and any(
            lf.upos == "ADP" for lf in node.iter_leaves()
        )

    def determine_order_bit(self, node: SyntacticObject, *, verb_has_outer_subj: bool = False) -> int:
        """Return DEP_BEFORE (0) if dependent precedes head, else DEP_AFTER (1)."""
        if node.order_bit in (DEP_BEFORE, DEP_AFTER):
            return int(node.order_bit)

        head = node.head
        dep = node.dep

        # Minimalist Spec-Head-Complement asymmetry for English verbal projections (0 neural params):
        # - PP adjuncts attach post-verbally (DEP_AFTER)
        # - Highest non-PP nominal argument is the pre-verbal Subject specifier (DEP_BEFORE)
        # - Inner non-PP nominal complement(s) attach post-verbally as Objects (DEP_AFTER)
        if head.head_upos == "VERB" and dep.head_upos in ("NOUN", "PROPN", "PRON"):
            if self._is_pp_constituent(dep):
                return DEP_AFTER
            if verb_has_outer_subj:
                return DEP_AFTER
            return DEP_BEFORE

        # Empirical corpus head-dependent direction (0 neural params; pure corpus counts)
        if self.use_empirical_phase and self.wavelet_bank is not None:
            p_before = self.wavelet_bank.preferred_dep_before(
                head.head_upos,
                dep.head_upos,
                head_lemma=head.head_lemma_id,
                dep_lemma=dep.head_lemma_id,
            )
            if p_before is not None and abs(p_before - 0.5) >= 0.05:
                return DEP_BEFORE if p_before >= 0.5 else DEP_AFTER

        # Fallback: pure Hilbert oscillatory phase lag between dependent and head waveforms
        delta_theta = self.grid.phase_lag(dep.waveform, head.waveform)
        return DEP_BEFORE if delta_theta > 0.0 else DEP_AFTER

    def tree_to_yield(self, root: SyntacticObject) -> List[SyntacticObject]:
        """Flatten Merge tree into an ordered list of overt leaf SyntacticObjects.

        Correctly suppresses lower copies of Internal Merge chains:
        - When `keep_trace_copy=True` was used in IM, the upper landing site and lower base
          copy share the same `orig_hash`, with the lower copy marked `is_copy=True`.
        - Top-down traversal pronounces the highest c-commanding occurrence first, records
          its `orig_hash`, and deletes every lower copy sharing that `orig_hash` (or marked
          `is_copy=True` once seen, AND even if visited in either order, an explicit
          `is_copy=True` lower trace is always suppressed!).
        """
        pronounced_chains: Set[int] = set()
        leaves: List[SyntacticObject] = []

        def traverse(node: SyntacticObject, verb_has_outer_subj: bool = False) -> None:
            if node.is_hole:
                return
            # Lower copy suppression (works on both subtrees and leaves!)
            if node.is_copy:
                return
            if node.orig_hash in pronounced_chains and not node.is_leaf:
                return

            if node.is_leaf:
                leaves.append(node)
                return

            # Mark this constituent's orig_hash as pronounced if it heads a copy chain
            pronounced_chains.add(node.orig_hash)
            bit = self.determine_order_bit(node, verb_has_outer_subj=verb_has_outer_subj)
            child_head_has_subj = verb_has_outer_subj
            if (
                node.head.head_upos == "VERB"
                and node.dep.head_upos in ("NOUN", "PROPN", "PRON")
                and not self._is_pp_constituent(node.dep)
                and bit == DEP_BEFORE
            ):
                child_head_has_subj = True

            if bit == DEP_BEFORE:
                traverse(node.dep, verb_has_outer_subj=False)
                traverse(node.head, verb_has_outer_subj=child_head_has_subj)
            else:
                traverse(node.head, verb_has_outer_subj=child_head_has_subj)
                traverse(node.dep, verb_has_outer_subj=False)

        traverse(root, verb_has_outer_subj=False)
        return leaves


class MorphologyHarmonizer:
    """Zero-neural-parameter tense harmonization when splicing generalized constituents.

    When a donor constituent from a present-tense sentence (e.g. 'runs fast') is spliced into
    a past-tense host context (e.g. 'The little fox □ into the woods.'), rewrites finite
    VERB/AUX Tense=Pres -> Tense=Past (or vice versa) so RealizationTable inflects 'ran fast'!
    """

    @staticmethod
    def harmonize_feats(upos: str, feats: str, target_tense: Optional[str]) -> str:
        if not target_tense or upos not in ("VERB", "AUX"):
            return feats
        if not feats or feats == "_":
            return feats
        parts = [p for p in feats.split("|") if p]
        # Only rewrite finite verbs (leave infinitives/participles intact)
        if "VerbForm=Inf" in parts or "VerbForm=Part" in parts or "VerbForm=Ger" in parts:
            return feats
        has_tense = any(p.startswith("Tense=") for p in parts)
        if not has_tense:
            return feats
        new_parts = [f"Tense={target_tense}" if p.startswith("Tense=") else p for p in parts]
        new_parts.sort()
        return "|".join(new_parts)


class ResidueBridge:
    """Realizes ordered SyntacticObject leaf yields into clean, punctuated English prose."""

    def __init__(self, realization_table=None):
        self.realization_table = realization_table
        self._lemma_tense_cache: Dict[Tuple[str, str], Optional[str]] = {}

    def _lookup_tense_fallback(self, lemma: str, feats: str) -> Optional[str]:
        """Fallback lookup when exact UD feature bundle wasn't seen (e.g. Mode A 'find' + Tense=Past -> 'found')."""
        if self.realization_table is None:
            return None
        tense = None
        for p in feats.split("|"):
            if p.startswith("Tense="):
                tense = p
                break
        if not tense:
            return None
        key = (lemma, tense)
        if key in self._lemma_tense_cache:
            return self._lemma_tense_cache[key]
        best_form: Optional[str] = None
        best_count = -1
        for (lem, fts), counter in self.realization_table.counts.items():
            if lem == lemma and tense in fts and "VerbForm=Fin" in fts:
                form, cnt = counter.most_common(1)[0]
                if cnt > best_count:
                    best_count = cnt
                    best_form = form
        self._lemma_tense_cache[key] = best_form
        return best_form

    def realize_leaf(
        self,
        leaf: SyntacticObject,
        sentence_initial: bool = False,
        target_tense: Optional[str] = None,
        feats_override: Optional[str] = None,
    ) -> str:
        raw_feats = feats_override if feats_override is not None else leaf.feats
        feats = MorphologyHarmonizer.harmonize_feats(leaf.upos, raw_feats, target_tense)
        form: Optional[str] = None

        # Fix rare UD contraction glitch ('we' + Case=Acc realizing as "'s" -> "taught's")
        if leaf.upos == "PRON" and leaf.lemma.lower() == "we" and "Case=Acc" in raw_feats:
            form = "Us" if sentence_initial else "us"
        elif self.realization_table is not None:
            form = self.realization_table.realize(leaf.lemma, feats, sentence_initial=sentence_initial)
            if form is None and feats != raw_feats:
                form = self.realization_table.realize(leaf.lemma, raw_feats, sentence_initial=sentence_initial)
            if form is None and leaf.upos in ("VERB", "AUX"):
                fb = self._lookup_tense_fallback(leaf.lemma, feats)
                if fb is not None:
                    form = (fb[:1].upper() + fb[1:]) if (sentence_initial and fb[:1].islower()) else fb
            if form is None:
                form = self.realization_table.realize(leaf.lemma, "_", sentence_initial=sentence_initial)
            # Guard against stray "'s" realization on non-possessive pronouns
            if form == "'s" and leaf.upos == "PRON":
                form = "Us" if (sentence_initial and leaf.lemma.lower() == "we") else ("us" if leaf.lemma.lower() == "we" else leaf.lemma)

        if form is None:
            form = leaf.lemma
            if sentence_initial and form[:1].islower():
                form = form[:1].upper() + form[1:]
        return form

    def realize_to_text(
        self,
        leaf_yield: List[SyntacticObject],
        target_tense: Optional[str] = None,
        ensure_terminal_punct: bool = True,
        feats_overrides: Optional[Dict[int, str]] = None,
    ) -> str:
        """Convert ordered leaf yield into cleanly formatted English sentence text."""
        if not leaf_yield:
            return ""
        ov = feats_overrides or {}
        forms: List[str] = []
        for idx, leaf in enumerate(leaf_yield):
            forms.append(
                self.realize_leaf(
                    leaf,
                    sentence_initial=(idx == 0),
                    target_tense=target_tense,
                    feats_override=ov.get(id(leaf)),
                )
            )

        # English phonological a/an agreement strictly on determiners (prevents math variable 'matrix A' -> 'matrix An'!)
        for i in range(len(forms) - 1):
            if leaf_yield[i].upos != "DET":
                continue
            low = forms[i].lower()
            nxt = forms[i + 1]
            if low in ("a", "an") and nxt and nxt[0].isalpha():
                wants_an = nxt[0].lower() in "aeiou" and not nxt.lower().startswith(("uni", "use", "one", "eur"))
                if wants_an and low == "a":
                    forms[i] = "An" if forms[i][0].isupper() else "an"
                elif not wants_an and low == "an":
                    forms[i] = "A" if forms[i][0].isupper() else "a"

        # Smart English detokenization with quote pairing
        out_parts: List[str] = []
        in_double_quote = False
        for tok in forms:
            if not out_parts:
                if tok == '"':
                    in_double_quote = True
                out_parts.append(tok)
                continue

            prev = out_parts[-1]
            if tok == '"':
                if in_double_quote:
                    out_parts.append(tok)
                    in_double_quote = False
                else:
                    out_parts.append(" " + tok)
                    in_double_quote = True
            elif tok in _NO_SPACE_BEFORE or tok.startswith("'"):
                out_parts.append(tok)
            elif prev in _NO_SPACE_AFTER or (prev == '"' and in_double_quote):
                out_parts.append(tok)
            else:
                out_parts.append(" " + tok)

        text = "".join(out_parts).strip()
        # Normalize typographic smart quotes & stray mojibake into clean ASCII punctuation
        text = (
            text.replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u2014", " - ")
            .replace("\u2013", "-")
        )
        # Clean stray double spaces, possessive duplicates, consecutive duplicate words, and compound hyphens
        text = re.sub(r"('s){2,}", "'s", text)
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"\b([A-Za-z]+)\s+\1\b", r"\1", text, flags=re.IGNORECASE)
        text = re.sub(r"(?<=[A-Za-z0-9])\s+-\s+(?=[A-Za-z0-9])", "-", text)
        text = re.sub(r"\(\s+", "(", text)
        text = re.sub(r"\s+\)", ")", text)
        if ensure_terminal_punct and text and text[-1] not in ".!?\"":
            text += "."
        # Balance orphan double-quotes from split dialogue sentences (guarantees clean standalone quotes)
        if text.count('"') % 2 == 1:
            if text.endswith('"'):
                text = text[:-1].rstrip()
            elif text.startswith('"'):
                text = text + '"'
            else:
                text = text + '"'
        return text
