# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""engine/hopf_markov.py — Gibbs-Boltzmann Hopf Transition Kernel & Generalized Subtree Recombination Kernel.

Implements BOTH zero-neural-parameter algebraic derivation regimes:
1. HopfTransitionKernel (Mode A — Closed-Numeration Gibbs-Boltzmann Merge Chain):
   H(W -> W') = c_search * Cost_search - c_resonance * <psi_X, psi_Y>
                - c_syntax * SyntaxCompat(X, Y) + c_entropy * Delta S_2
   with Agree feature filtering for Internal Merge and centered Renyi-2 waveforms.

2. HopfRecombinationKernel (Mode B — Lemma/Tense-Generalized Subtree Similarity & Hopf Coproduct Splicing):
   Given a prompt & active discourse state:
     - Retrieves host sentences T_host ranked by detected generalized lemma similarities
     - Applies the Hopf contraction coproduct Delta^c(T_host) = sum_v T_v (x) (T_host /^c T_v)
       to open slot-typed holes □
     - Splices in slot-compatible donor constituents T_w from other trees via C[□ := T_w]
     - Scores every candidate recombination under the Gibbs-Boltzmann Hamiltonian combining:
         * Centered Renyi-2 waveform resonance (distributional & contextual fit)
         * Detected generalized similarity count + IDF overlap with prompt/discourse lemmas
         * Renyi-2 entropy dissipation Delta S_2
         * Novelty bonus enforcing genuine recombination rather than verbatim copying
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from algebra.wavelets import CorpusWaveletBank, RenyiSemiringCombiner, WaveformGrid
from algebra.workspace import MinimalSearchNavigator, Path, SyntacticObject, Workspace
from engine.subtree_index import (
    DonorConstituent,
    HopfSubtreeIndex,
    SlotSignature,
    _is_clean_nonclausal_constituent,
    constituent_slot_signature,
)

# Syntactic head-priority hierarchy for English closed-numeration Merge (higher = projects as head)
_HEAD_PRIORITY: Dict[str, int] = {
    "VERB": 6,
    "AUX": 5,
    "ADP": 4,
    "NOUN": 3,
    "PROPN": 3,
    "PRON": 2,
    "ADJ": 1,
    "ADV": 1,
    "DET": 0,
    "CCONJ": 0,
    "SCONJ": 0,
    "PUNCT": -1,
}


@dataclass
class DerivationConfig:
    beta: float = 1.0
    centered_renyi: bool = True
    c_search: float = 1.0
    c_resonance: float = 2.5
    c_similarity: float = 2.8
    c_context: float = 1.6
    c_syntax: float = 1.2
    c_entropy: float = 0.35
    c_novelty: float = 1.5
    min_slot_resonance: float = 0.52
    min_head_resonance: float = 0.25
    temperature: float = 0.45
    allow_internal_merge: bool = True
    max_splices_per_sentence: int = 2
    seed: int = 42


@dataclass
class TransitionCandidate:
    action_type: str  # "EM", "IM", "SELECT"
    idx_1: int
    idx_2: int = -1
    path: Optional[Path] = None
    subconstituent: Optional[SyntacticObject] = None
    energy: float = 0.0
    resonance: float = 0.0
    delta_s2: float = 0.0


@dataclass
class SpliceRecord:
    slot_sig: SlotSignature
    cut_text: str
    donor_text: str
    donor_sent_id: int
    n_prompt_similarities: int
    waveform_resonance: float


@dataclass
class SpliceCandidate:
    host_sent_id: int
    host_text: str
    result_tree: SyntacticObject
    splices: List[SpliceRecord]
    energy: float
    prompt_similarity_count: int
    prompt_idf_similarity: float
    waveform_resonance: float
    delta_s2: float


class HopfTransitionKernel:
    """Mode A: Gibbs-Boltzmann Markov chain on the Merge graph (0 neural parameters)."""

    def __init__(
        self,
        config: DerivationConfig,
        combiner: RenyiSemiringCombiner,
        grid: WaveformGrid,
        wavelet_bank: CorpusWaveletBank,
    ):
        self.cfg = config
        self.combiner = combiner
        self.grid = grid
        self.wavelet_bank = wavelet_bank
        self.rng = np.random.default_rng(config.seed)

    def _choose_head_order(self, a: SyntacticObject, b: SyntacticObject) -> Tuple[SyntacticObject, SyntacticObject, bool]:
        """Return (head, dep, a_is_head) using Minimalist syntactic projection priority."""
        pa = _HEAD_PRIORITY.get(a.head_upos, 1)
        pb = _HEAD_PRIORITY.get(b.head_upos, 1)
        if pa > pb:
            return a, b, True
        if pb > pa:
            return b, a, False
        # Tie-breaker: larger constituent projects as head (incremental attachment)
        if a.n_leaves >= b.n_leaves:
            return a, b, True
        return b, a, False

    def _check_agree_compatibility(self, probe: SyntacticObject, goal: SyntacticObject) -> bool:
        """Minimalist Agree filter: check interpretable feature-atom overlap between probe & goal heads."""
        p_atoms = probe.feature_atoms()
        g_atoms = goal.feature_atoms()
        if not p_atoms or not g_atoms:
            return False
        # Require non-trivial phi/wh feature agreement (Number, Person, PronType)
        shared = p_atoms & g_atoms
        return any(a.startswith(("Number=", "Person=", "PronType=")) for a in shared)

    def _syntax_compatibility(self, head: SyntacticObject, dep: SyntacticObject) -> float:
        """Corpus-grounded head-dependent Merge compatibility (0 neural parameters)."""
        p_before = self.wavelet_bank.preferred_dep_before(
            head.head_upos,
            dep.head_upos,
            head_lemma=head.head_lemma_id,
            dep_lemma=dep.head_lemma_id,
        )
        if p_before is None:
            return 0.0
        # Strong directional preference in corpus indicates a frequent grammatical dependency
        confidence = abs(p_before - 0.5) * 2.0  # in [0, 1]
        # Prefer attaching modifiers/determiners to nouns BEFORE attaching clauses to punctuation
        if dep.head_upos == "PUNCT":
            return -1.5 if head.n_leaves < 3 else 0.6
        if head.head_upos in ("NOUN", "PROPN") and dep.head_upos in ("DET", "ADJ", "ADP"):
            # Prevent stacking two determiners onto the same NP in closed-numeration Merge
            if dep.head_upos == "DET" and any(lf.upos == "DET" for lf in head.iter_leaves()):
                return -3.0
            return 1.2 + 0.5 * confidence
        if head.head_upos == "VERB" and dep.head_upos in ("NOUN", "PROPN", "PRON", "ADV"):
            return 0.9 + 0.4 * confidence
        return 0.4 * confidence

    def enumerate_candidates(
        self,
        W: Workspace,
        available_lexicon: Optional[Sequence[SyntacticObject]] = None,
    ) -> List[TransitionCandidate]:
        candidates: List[TransitionCandidate] = []
        n = W.b0

        # 1. External Merge (EM) over unordered pairs, projecting the syntactic head
        for i in range(n):
            for j in range(i + 1, n):
                _, _, i_is_head = self._choose_head_order(W.trees[i], W.trees[j])
                if i_is_head:
                    candidates.append(TransitionCandidate("EM", i, j))
                else:
                    candidates.append(TransitionCandidate("EM", j, i))

        # 2. Internal Merge (IM) over non-trivial movable terms passing Agree
        if self.cfg.allow_internal_merge:
            for i, tree in enumerate(W.trees):
                if tree.n_leaves < 4:
                    continue
                for path, sub in MinimalSearchNavigator.movable_terms(tree):
                    if self._check_agree_compatibility(tree, sub):
                        candidates.append(TransitionCandidate("IM", i, path=path, subconstituent=sub))

        # 3. Lexical Selection (open numeration)
        if available_lexicon:
            for item in available_lexicon:
                candidates.append(TransitionCandidate("SELECT", -1, subconstituent=item))

        return candidates

    def hamiltonian(self, W: Workspace, cand: TransitionCandidate) -> float:
        """Compute Gibbs-Boltzmann Hamiltonian H(W -> W')."""
        if cand.action_type == "EM":
            head_t = W.trees[cand.idx_1]
            dep_t = W.trees[cand.idx_2]
            search_cost = 1.0
            resonance = self.grid.cosine_similarity(head_t.waveform, dep_t.waveform)
            combined = self.combiner.combine(head_t.waveform, dep_t.waveform)
            delta_s2 = self.combiner.renyi_entropy(combined) - 0.5 * (
                self.combiner.renyi_entropy(head_t.waveform) + self.combiner.renyi_entropy(dep_t.waveform)
            )
            syn = self._syntax_compatibility(head_t, dep_t)
        elif cand.action_type == "IM":
            tree = W.trees[cand.idx_1]
            assert cand.path is not None and cand.subconstituent is not None
            quotient = MinimalSearchNavigator.quotient_deletion(tree, cand.path, self.combiner)
            search_cost = float(MinimalSearchNavigator.structural_distance(tree, cand.path)) + 1.0
            resonance = self.grid.cosine_similarity(quotient.waveform, cand.subconstituent.waveform)
            combined = self.combiner.combine(quotient.waveform, cand.subconstituent.waveform)
            delta_s2 = self.combiner.renyi_entropy(combined) - 0.5 * (
                self.combiner.renyi_entropy(quotient.waveform) + self.combiner.renyi_entropy(cand.subconstituent.waveform)
            )
            syn = 0.0
        else:  # SELECT
            search_cost = 2.0
            resonance = 0.0
            delta_s2 = 0.5
            syn = 0.0

        energy = (
            self.cfg.c_search * search_cost
            - self.cfg.c_resonance * resonance
            - self.cfg.c_syntax * syn
            + self.cfg.c_entropy * delta_s2
        )
        cand.energy = float(energy)
        cand.resonance = float(resonance)
        cand.delta_s2 = float(delta_s2)
        return float(energy)

    def step(
        self,
        W: Workspace,
        available_lexicon: Optional[Sequence[SyntacticObject]] = None,
    ) -> Tuple[Workspace, TransitionCandidate]:
        candidates = self.enumerate_candidates(W, available_lexicon)
        if not candidates:
            raise RuntimeError("Derivation deadlocked: no legal transitions in workspace.")

        energies = np.asarray([self.hamiltonian(W, c) for c in candidates], dtype=np.float64)
        temp = max(self.cfg.temperature, 1e-4)
        logits = -energies / temp
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)

        chosen_idx = int(self.rng.choice(len(candidates), p=probs))
        chosen = candidates[chosen_idx]

        if chosen.action_type == "EM":
            W_next = W.apply_external_merge(chosen.idx_1, chosen.idx_2, self.combiner)
        elif chosen.action_type == "IM":
            assert chosen.path is not None
            W_next = W.apply_internal_merge(chosen.idx_1, chosen.path, self.combiner, keep_trace_copy=False)
        elif chosen.action_type == "SELECT":
            assert chosen.subconstituent is not None
            W_next = W.apply_lexical_selection(chosen.subconstituent)
        else:
            raise ValueError(f"Unknown action type: {chosen.action_type}")

        return W_next, chosen


class HopfRecombinationKernel:
    """Mode B: Lemma/Tense-Generalized Subtree Similarity Retrieval & Hopf Coproduct Splicing.

    Implements Ramon's non-neural recombination hypothesis:
      1. Identify candidate host Merge trees via detected similarities under lemma/tense generalization.
      2. Decompose each host tree via the Hopf contraction coproduct Delta^c(T) = sum_v T_v (x) (T /^c T_v).
      3. For each cuttable content slot (maximal NP/PP/PROPN/ADJ), retrieve slot-compatible donor
         constituents T_w from *other* corpus trees that maximize generalized prompt similarity
         and centered Renyi-2 waveform resonance.
      4. Sample the spliced tree C[□ := T_w] from the Gibbs-Boltzmann distribution P ~ exp(-H / T).
    """

    def __init__(
        self,
        config: DerivationConfig,
        index: HopfSubtreeIndex,
        externalizer,
        residue_bridge,
    ):
        self.cfg = config
        self.index = index
        self.grid = index.grid
        self.combiner = index.combiner
        self.externalizer = externalizer
        self.residue = residue_bridge
        self.rng = np.random.default_rng(config.seed)

    def _find_cuttable_slots(self, root: SyntacticObject) -> List[Tuple[Path, SyntacticObject, SlotSignature]]:
        """Identify maximal clean content constituents suitable for Hopf coproduct cutting Delta^c."""
        slots: List[Tuple[Path, SyntacticObject, SlotSignature]] = []

        def walk(node: SyntacticObject, path: Path) -> None:
            if node.is_leaf:
                if path and node.upos in ("PROPN", "ADJ"):
                    sig = constituent_slot_signature(node)
                    slots.append((path, node, sig))
                return

            # Check if this non-root subtree is a clean non-clausal maximal NP / PP / PROPN phrase
            if path and 1 <= node.n_leaves <= 6 and node.head_upos in ("NOUN", "PROPN"):
                if _is_clean_nonclausal_constituent(node):
                    sig = constituent_slot_signature(node)
                    # Accept full PPs (has_case), full DPs (has_det), plural NPs, or proper nouns
                    if sig[0] == "PROPN" or sig[1] or sig[2] or sig[3] == "Number=Plur":
                        slots.append((path, node, sig))
                        # Maximal cut: don't also cut nested sub-parts of the same phrase
                        return

            walk(node.left, path + (0,))  # type: ignore[arg-type]
            walk(node.right, path + (1,))  # type: ignore[arg-type]

        walk(root, ())
        return slots

    def _render_fragment(self, node: SyntacticObject) -> str:
        yield_leaves = self.externalizer.tree_to_yield(node)
        return self.residue.realize_to_text(yield_leaves, ensure_terminal_punct=False)

    def propose_recombinations(
        self,
        query_lemmas: FrozenSet[int],
        query_waveform: np.ndarray,
        target_tense: Optional[str] = None,
        exclude_sent_ids: Optional[Set[int]] = None,
        top_hosts: int = 16,
        max_candidates: int = 40,
    ) -> List[SpliceCandidate]:
        """Generate & score Hopf-recombined Merge trees via Delta^c splicing."""
        hosts = self.index.retrieve_similar_sentences(
            query_lemmas=query_lemmas,
            query_waveform=query_waveform,
            top_k=top_hosts,
            prefer_followups=True,
            exclude_sent_ids=exclude_sent_ids,
        )
        candidates: List[SpliceCandidate] = []

        for sid, _host_n_sim, _host_idf, _host_wf in hosts:
            host = self.index.sentences[sid]
            host_tree = self.index.get_sentence_tree(sid)
            slots = self._find_cuttable_slots(host_tree)
            if not slots:
                continue

            # For each cuttable slot, compute Hopf contraction quotient C = T_host /^c T_v
            # and score slot-compatible donors T_w with dual semantic resonance (phrase + head-lemma)
            slot_best_donors: List[Tuple[Path, SyntacticObject, SlotSignature, SyntacticObject, List[Tuple[DonorConstituent, SyntacticObject, float, int, float]]]] = []

            for path, tv, sig in slots:
                ctx = MinimalSearchNavigator.quotient_contraction(host_tree, path, self.combiner)
                donors = self.index.retrieve_donors_for_slot(
                    slot_sig=sig,
                    query_lemmas=query_lemmas,
                    query_waveform=query_waveform,
                    excised_waveform=tv.waveform,
                    exclude_lemma_hash=tv.lemma_hash,
                    top_k=28,
                )
                if not donors:
                    continue

                tv_head_wf = self.index.wavelet_bank.get_lemma_waveform(tv.head_lemma_id)
                scored_donors: List[Tuple[DonorConstituent, SyntacticObject, float, int, float]] = []
                fallback_donors: List[Tuple[DonorConstituent, SyntacticObject, float, int, float]] = []

                for d in donors:
                    if d.source_sent_id == sid:
                        continue
                    d_tree = self.index.get_donor_tree(d.donor_id)
                    if d_tree.lemma_hash == tv.lemma_hash:
                        continue
                    # Avoid introducing duplicate phrase already sitting elsewhere in host context
                    if d_tree.lemma_bag and d_tree.lemma_bag.issubset(ctx.lemma_bag):
                        continue

                    n_sim, idf_sim = self.index.generalized_similarity(query_lemmas, d.content_lemmas)
                    res_slot = self.grid.cosine_similarity(d_tree.waveform, tv.waveform)
                    d_head_wf = self.index.wavelet_bank.get_lemma_waveform(d.head_lemma_id)
                    res_head = self.grid.cosine_similarity(d_head_wf, tv_head_wf)
                    res_ctx = self.grid.cosine_similarity(d_tree.waveform, ctx.waveform)
                    res_q = self.grid.cosine_similarity(d_tree.waveform, query_waveform)

                    # Combined semantic substitutability score (prevents e.g. 'ate the river' for 'ate the melon'!)
                    d_score = (
                        1.7 * idf_sim
                        + 0.40 * n_sim
                        + 1.6 * res_slot
                        + 1.4 * res_head
                        + 0.6 * res_ctx
                        + 0.7 * res_q
                    )
                    entry = (d, d_tree, d_score, n_sim, 0.55 * res_slot + 0.45 * res_head)
                    if res_slot >= self.cfg.min_slot_resonance and res_head >= self.cfg.min_head_resonance:
                        scored_donors.append(entry)
                    elif res_slot >= 0.35 and res_head >= 0.15:
                        fallback_donors.append(entry)

                chosen_pool = scored_donors if scored_donors else fallback_donors
                if chosen_pool:
                    chosen_pool.sort(key=lambda x: -x[2])
                    slot_best_donors.append((path, tv, sig, ctx, chosen_pool[:4]))

            if not slot_best_donors:
                continue

            # Single-cut Hopf recombinations C[□ := T_w]
            for path, tv, sig, ctx, top_d in slot_best_donors:
                for donor, donor_tree, _d_score, d_nsim, res_slot in top_d[:3]:
                    new_tree = MinimalSearchNavigator.substitute(ctx, donor_tree, self.combiner)
                    cand = self._score_recombination(
                        host_sid=sid,
                        host_text=host.surface_text,
                        host_tree=host_tree,
                        new_tree=new_tree,
                        splices=[
                            SpliceRecord(
                                slot_sig=sig,
                                cut_text=self._render_fragment(tv),
                                donor_text=self._render_fragment(donor_tree),
                                donor_sent_id=donor.source_sent_id,
                                n_prompt_similarities=d_nsim,
                                waveform_resonance=res_slot,
                            )
                        ],
                        query_lemmas=query_lemmas,
                        query_waveform=query_waveform,
                    )
                    candidates.append(cand)

            # Optional 2-cut disjoint Hopf recombination (weaves two independent constituents!)
            if self.cfg.max_splices_per_sentence >= 2 and len(slot_best_donors) >= 2:
                slot_best_donors.sort(key=lambda item: -item[4][0][2])
                p1, tv1, sig1, _c1, dlist1 = slot_best_donors[0]
                p2, tv2, sig2, _c2, dlist2 = slot_best_donors[1]
                if not (p1[: len(p2)] == p2 or p2[: len(p1)] == p1):
                    d1, dt1, _, n1, r1 = dlist1[0]
                    d2, dt2, _, n2, r2 = dlist2[0]
                    if dt1.lemma_hash != dt2.lemma_hash:
                        step1 = MinimalSearchNavigator.replace_at(host_tree, p1, dt1, self.combiner)
                        new_tree = MinimalSearchNavigator.replace_at(step1, p2, dt2, self.combiner)
                        cand = self._score_recombination(
                            host_sid=sid,
                            host_text=host.surface_text,
                            host_tree=host_tree,
                            new_tree=new_tree,
                            splices=[
                                SpliceRecord(sig1, self._render_fragment(tv1), self._render_fragment(dt1), d1.source_sent_id, n1, r1),
                                SpliceRecord(sig2, self._render_fragment(tv2), self._render_fragment(dt2), d2.source_sent_id, n2, r2),
                            ],
                            query_lemmas=query_lemmas,
                            query_waveform=query_waveform,
                        )
                        candidates.append(cand)

        candidates.sort(key=lambda c: c.energy)
        return candidates[:max_candidates]

    def _score_recombination(
        self,
        host_sid: int,
        host_text: str,
        host_tree: SyntacticObject,
        new_tree: SyntacticObject,
        splices: List[SpliceRecord],
        query_lemmas: FrozenSet[int],
        query_waveform: np.ndarray,
    ) -> SpliceCandidate:
        new_content = frozenset(lid for lid in new_tree.lemma_bag if self.index.is_content_lemma(lid))
        n_sim, idf_sim = self.index.generalized_similarity(query_lemmas, new_content)
        wf_res = self.grid.cosine_similarity(new_tree.waveform, query_waveform)
        mean_splice_res = float(np.mean([sp.waveform_resonance for sp in splices])) if splices else 0.0
        delta_s2 = abs(
            self.combiner.renyi_entropy(new_tree.waveform) - self.combiner.renyi_entropy(host_tree.waveform)
        )
        # Reward genuine structural novelty vs. host tree
        novelty = 1.0 if new_tree.lemma_hash != host_tree.lemma_hash else 0.0
        # Slight penalty for excessive search/edit distance (Minimal Search preference for clean 1-2 cuts)
        search_cost = float(len(splices))

        energy = (
            self.cfg.c_search * 0.25 * search_cost
            - self.cfg.c_similarity * (idf_sim + 0.15 * n_sim)
            - self.cfg.c_resonance * wf_res
            - self.cfg.c_context * mean_splice_res
            + self.cfg.c_entropy * delta_s2
            - self.cfg.c_novelty * novelty
        )
        return SpliceCandidate(
            host_sent_id=host_sid,
            host_text=host_text,
            result_tree=new_tree,
            splices=splices,
            energy=float(energy),
            prompt_similarity_count=n_sim,
            prompt_idf_similarity=idf_sim,
            waveform_resonance=wf_res,
            delta_s2=delta_s2,
        )

    def sample_recombination(
        self,
        query_lemmas: FrozenSet[int],
        query_waveform: np.ndarray,
        target_tense: Optional[str] = None,
        exclude_sent_ids: Optional[Set[int]] = None,
    ) -> Optional[SpliceCandidate]:
        """Sample one Hopf-recombined sentence from the Gibbs-Boltzmann distribution."""
        cands = self.propose_recombinations(
            query_lemmas=query_lemmas,
            query_waveform=query_waveform,
            target_tense=target_tense,
            exclude_sent_ids=exclude_sent_ids,
        )
        if not cands:
            return None

        energies = np.asarray([c.energy for c in cands], dtype=np.float64)
        temp = max(self.cfg.temperature, 1e-4)
        logits = -energies / temp
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)

        idx = int(self.rng.choice(len(cands), p=probs))
        return cands[idx]
