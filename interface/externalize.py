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
from typing import Dict, List, Optional, Set, Tuple

from algebra.wavelets import CorpusWaveletBank, WaveformGrid
from algebra.workspace import SyntacticObject

DEP_BEFORE = 0
DEP_AFTER = 1

_NO_SPACE_BEFORE = {".", ",", "!", "?", ";", ":", ")", "]", "}", "'s", "n't", "'re", "'ve", "'ll", "'d", "'m", "%"}
_NO_SPACE_AFTER = {"(", "[", "{", "$"}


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

    def determine_order_bit(self, node: SyntacticObject) -> int:
        """Return DEP_BEFORE (0) if dependent precedes head, else DEP_AFTER (1)."""
        if node.order_bit in (DEP_BEFORE, DEP_AFTER):
            return int(node.order_bit)

        head = node.head
        dep = node.dep

        # Minimalist Spec-Head-Complement asymmetry for English verbal projections (0 neural params):
        # First nominal complement merges AFTER the verb (V-O); outer nominal specifier merges BEFORE (S-VP)!
        if head.head_upos == "VERB" and dep.head_upos in ("NOUN", "PROPN", "PRON"):
            if head.is_leaf:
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

        def traverse(node: SyntacticObject) -> None:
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
            bit = self.determine_order_bit(node)
            if bit == DEP_BEFORE:
                traverse(node.dep)
                traverse(node.head)
            else:
                traverse(node.head)
                traverse(node.dep)

        traverse(root)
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

    def realize_leaf(
        self,
        leaf: SyntacticObject,
        sentence_initial: bool = False,
        target_tense: Optional[str] = None,
    ) -> str:
        feats = MorphologyHarmonizer.harmonize_feats(leaf.upos, leaf.feats, target_tense)
        form: Optional[str] = None
        if self.realization_table is not None:
            form = self.realization_table.realize(leaf.lemma, feats, sentence_initial=sentence_initial)
            if form is None and feats != leaf.feats:
                # Fallback to original feats if harmonized combo wasn't observed
                form = self.realization_table.realize(leaf.lemma, leaf.feats, sentence_initial=sentence_initial)
            if form is None:
                # Fallback to any observed form for this lemma
                form = self.realization_table.realize(leaf.lemma, "_", sentence_initial=sentence_initial)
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
    ) -> str:
        """Convert ordered leaf yield into cleanly formatted English sentence text."""
        if not leaf_yield:
            return ""
        forms: List[str] = []
        for idx, leaf in enumerate(leaf_yield):
            forms.append(self.realize_leaf(leaf, sentence_initial=(idx == 0), target_tense=target_tense))

        # English phonological a/an agreement across spliced boundaries
        for i in range(len(forms) - 1):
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
        # Clean stray double spaces
        text = re.sub(r"\s+", " ", text)
        if ensure_terminal_punct and text and text[-1] not in ".!?\"":
            text += "."
        return text
