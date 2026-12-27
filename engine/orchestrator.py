# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""engine/orchestrator.py — Top-Level EXARCH Zero-Parameter Algebraic Derivation Engine.

Unifies:
  - Mode A (`derive_from_numeration`): Closed-numeration Gibbs-Boltzmann Hopf Markov chain
    from a bag of lexical leaves to a single root Merge tree + planar externalization.
  - Mode B (`generate_continuation`): Multi-sentence prompt-conditioned generation via
    Lemma/Tense-Generalized Subtree Similarity Retrieval + Hopf Coproduct Recombination
    (C[□ := T_w]) with full constituent provenance and exact novelty verification.

Contains ZERO attention heads, ZERO MLPs, ZERO positional embeddings, and ZERO GPU tensors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np

from algebra.workspace import SyntacticObject, Workspace
from engine.hopf_markov import (
    DerivationConfig,
    HopfRecombinationKernel,
    HopfTransitionKernel,
    SpliceRecord,
    TransitionCandidate,
)
from engine.subtree_index import HopfSubtreeIndex, PromptAnalysis
from interface.externalize import PhaseExternalizer, ResidueBridge


@dataclass
class GeneratedSentence:
    text: str
    tree: SyntacticObject
    is_novel: bool
    host_sent_id: int
    host_text: str
    splices: List[SpliceRecord]
    energy: float
    prompt_similarity_count: int
    waveform_resonance: float


class AlgebraicDerivationEngine:
    """Top-level pure-CPU EXARCH Hopf-algebraic engine (0 neural parameters)."""

    def __init__(
        self,
        index: HopfSubtreeIndex,
        config: Optional[DerivationConfig] = None,
    ):
        self.index = index
        self.cfg = config or DerivationConfig(
            beta=index.combiner.beta,
            centered_renyi=index.combiner.centered,
        )
        self.grid = index.grid
        self.combiner = index.combiner
        self.wavelet_bank = index.wavelet_bank
        self.externalizer = PhaseExternalizer(self.grid, self.wavelet_bank, use_empirical_phase=True)
        self.residue = ResidueBridge(index.realization)
        self.transition_kernel = HopfTransitionKernel(
            config=self.cfg,
            combiner=self.combiner,
            grid=self.grid,
            wavelet_bank=self.wavelet_bank,
        )
        self.recombination_kernel = HopfRecombinationKernel(
            config=self.cfg,
            index=self.index,
            externalizer=self.externalizer,
            residue_bridge=self.residue,
        )

    def make_leaf(self, lemma: str, upos: str = "NOUN", feats: str = "_") -> SyntacticObject:
        """Create a SyntacticObject leaf grounded in the corpus spectral wavelet bank."""
        lid = self.index.lexicon.lemma_rank(lemma)
        fid = self.index.lexicon.feats_rank(feats)
        psi = self.wavelet_bank.get_lexical_waveform(lid, fid, include_feats=True)
        return SyntacticObject(
            waveform=psi,
            lemma_id=lid,
            feats_id=fid,
            lemma=lemma,
            upos=upos,
            feats=feats,
        )

    def derive_from_numeration(
        self,
        items: Sequence[Tuple[str, str, str]],
        max_steps: int = 64,
    ) -> Tuple[str, SyntacticObject, List[TransitionCandidate]]:
        """Mode A: Closed-numeration Gibbs-Boltzmann Hopf Markov chain derivation.

        items: sequence of (lemma, upos, feats) tuples forming the initial workspace W_0.
        Returns (surface_text, root_tree, transition_history).
        """
        leaves = [self.make_leaf(lemma, upos, feats) for lemma, upos, feats in items]
        W = Workspace.from_iterable(leaves)
        history: List[TransitionCandidate] = []

        for _step in range(max_steps):
            if W.b0 <= 1:
                break
            W, chosen = self.transition_kernel.step(W)
            history.append(chosen)

        if W.b0 != 1:
            raise RuntimeError(f"Derivation did not converge to a single root; {W.b0} trees remain.")

        root = W.trees[0]
        leaf_yield = self.externalizer.tree_to_yield(root)
        text = self.residue.realize_to_text(leaf_yield)
        return text, root, history

    def generate_continuation(
        self,
        prompt: str,
        n_sentences: int = 3,
        seed: Optional[int] = None,
    ) -> Tuple[PromptAnalysis, List[GeneratedSentence]]:
        """Mode B: Multi-sentence continuation via Lemma-Generalized Subtree Retrieval & Hopf Splicing.

        Maintains a rolling discourse state (generalized content lemmas + centered Renyi-2
        discourse waveform) so each generated sentence stays topically and syntactically tethered
        to the prompt while recombining constituents across distinct corpus trees.
        """
        if seed is not None:
            self.recombination_kernel.rng = np.random.default_rng(seed)

        analysis = self.index.analyze_prompt(prompt)
        active_lemmas: Set[int] = set(analysis.content_lemma_ids)
        discourse_wf = analysis.waveform.copy()
        used_hosts: Set[int] = set()
        results: List[GeneratedSentence] = []

        for _ in range(n_sentences):
            cand = self.recombination_kernel.sample_recombination(
                query_lemmas=frozenset(active_lemmas),
                query_waveform=discourse_wf,
                target_tense=analysis.target_tense,
                exclude_sent_ids=used_hosts,
            )
            if cand is None:
                break

            used_hosts.add(cand.host_sent_id)
            leaf_yield = self.externalizer.tree_to_yield(cand.result_tree)
            text = self.residue.realize_to_text(leaf_yield, target_tense=analysis.target_tense)
            is_novel = not self.index.is_verbatim_memorized(text)

            results.append(
                GeneratedSentence(
                    text=text,
                    tree=cand.result_tree,
                    is_novel=is_novel,
                    host_sent_id=cand.host_sent_id,
                    host_text=cand.host_text,
                    splices=cand.splices,
                    energy=cand.energy,
                    prompt_similarity_count=cand.prompt_similarity_count,
                    waveform_resonance=cand.waveform_resonance,
                )
            )

            # Update discourse state: retain original prompt concepts + blend new sentence concepts
            new_content = {lid for lid in cand.result_tree.lemma_bag if self.index.is_content_lemma(lid)}
            # Keep original prompt lemmas anchored + latest generated content lemmas
            active_lemmas = set(analysis.content_lemma_ids) | set(list(new_content)[:6])
            if np.linalg.norm(discourse_wf) > 1e-12:
                discourse_wf = self.combiner.combine(discourse_wf, cand.result_tree.waveform)
            else:
                discourse_wf = cand.result_tree.waveform.copy()

        return analysis, results
