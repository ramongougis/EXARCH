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
from interface.externalize import DEP_AFTER, DEP_BEFORE, infer_gender_hint

_INTENSIFIER_ADVS: FrozenSet[str] = frozenset({
    "so", "very", "too", "really", "quite", "how", "more", "most", "super",
    "still", "always", "again", "now", "even", "ever",
})
_POSSESSIVE_LEMMAS: FrozenSet[str] = frozenset({"my", "your", "his", "her", "our", "their", "its"})
_LIGHT_VERBS: FrozenSet[str] = frozenset({
    "be", "have", "do", "make", "take", "get", "give", "go", "come", "put", "keep", "let", "seem", "become",
})


def _vp_object_head_lemma_id(node: SyntacticObject) -> Optional[int]:
    """For a light-verb v*P ('has the potential...', 'has Whitefriars crystal chandeliers'),
    locate its primary nominal/adjectival complement head lemma_id so semantic matching
    compares the actual content object rather than trivial 'have' == 'have'."""
    if node.is_leaf:
        return None
    cur = node
    while not cur.is_leaf:
        dep = cur.dep
        if dep.head_upos in ("NOUN", "PROPN", "ADJ") and dep.head_lemma_id > 0:
            return dep.head_lemma_id
        cur = cur.head
    return None

# Syntactic head-priority hierarchy for English closed-numeration Merge (higher = projects as head)
# Matches UD / EXARCH Merge convention: NOUN/PROPN/PRON project over ADP ('case' marker) so
# DP -> PP phases build cleanly bottom-up: {{{park* tall}* the}* in}!
_HEAD_PRIORITY: Dict[str, int] = {
    "VERB": 6,
    "AUX": 5,
    "NOUN": 3,
    "PROPN": 3,
    "PRON": 3,
    "ADP": 2,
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
    factual_mode: bool = False
    auto_stop: bool = False
    stop_energy_ceiling: float = -4.80
    stop_energy_delta: float = 1.85
    min_auto_resonance: float = 0.18
    max_auto_sentences: int = 6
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
        edge_scorer=None,
    ):
        self.cfg = config
        self.combiner = combiner
        self.grid = grid
        self.wavelet_bank = wavelet_bank
        self.edge_scorer = edge_scorer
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

    @staticmethod
    def _is_transferred_dp(node: SyntacticObject) -> bool:
        """Minimalist DP Phase Spell-Out (Transfer): a complete DP (DET + NOUN, or PROPN/PRON)."""
        if node.head_upos in ("PROPN", "PRON"):
            return True
        if node.is_leaf:
            return False
        if node.head_upos == "NOUN":
            return any(lf.upos == "DET" for lf in node.iter_leaves())
        return False

    @staticmethod
    def _is_transferred_pp(node: SyntacticObject) -> bool:
        """Minimalist PP Phase Spell-Out (Transfer): a DP/PROPN/PRON already marked by a leading ADP."""
        if node.is_leaf:
            return False
        if node.head_upos in ("NOUN", "PROPN", "PRON"):
            return any(lf.upos == "ADP" for lf in node.iter_leaves())
        return False

    @staticmethod
    def _is_transferred_phase(node: SyntacticObject) -> bool:
        return HopfTransitionKernel._is_transferred_dp(node) or HopfTransitionKernel._is_transferred_pp(node)

    def _syntax_compatibility(self, head: SyntacticObject, dep: SyntacticObject, workspace: Optional[Workspace] = None) -> float:
        """Corpus-grounded head-dependent Merge compatibility + DP/PP Phase Spell-Out constraints (0 neural params)."""
        has_free_adj = workspace is not None and any(t.is_leaf and t.upos == "ADJ" for t in workspace.trees)
        has_free_det = workspace is not None and any(t.is_leaf and t.upos == "DET" for t in workspace.trees)
        has_free_adp = workspace is not None and any(t.is_leaf and t.upos == "ADP" for t in workspace.trees)

        # Strictly forbid ungrammatical closed-numeration attachments
        if dep.head_upos == "DET" and head.head_upos not in ("NOUN", "PROPN"):
            return -6.5
        if dep.head_upos == "ADP" and head.head_upos not in ("NOUN", "PROPN", "PRON"):
            # Prepositions MUST first form a PP phase with a nominal DP, never attach bare to VERB/ADJ!
            return -6.5
        if dep.head_upos == "ADJ" and head.head_upos not in ("NOUN", "PROPN", "AUX"):
            if workspace is not None and any(t.head_upos in ("NOUN", "PROPN") for t in workspace.trees):
                return -5.5
        if head.head_upos == "ADJ" and dep.head_upos == "ADJ":
            if workspace is not None and any(t.head_upos in ("NOUN", "PROPN") for t in workspace.trees):
                return -6.0
        if dep.head_upos == "PUNCT":
            if workspace is not None and workspace.b0 > 2:
                return -6.5
            return 2.4

        # Phase 1 -> Phase 2 -> Phase 3 inside Nominal / PP spine: ADJ -> NOUN -> DET -> ADP
        if head.head_upos in ("NOUN", "PROPN", "PRON"):
            has_det = any(lf.upos == "DET" for lf in head.iter_leaves())
            has_adp = any(lf.upos == "ADP" for lf in head.iter_leaves())

            if dep.head_upos == "ADJ":
                if has_det or has_adp:
                    # Phase Spell-Out: DP/PP already closed; attach ADJ inside inner NP first!
                    return -5.0
                return 3.1

            if dep.head_upos == "DET":
                if has_det or has_adp or head.head_upos == "PRON":
                    return -6.5
                # Wait until bare ADJs have attached to bare NOUNs so no ADJ is stranded after DP transfer
                return 2.4 if not has_free_adj else 0.8

            if dep.head_upos == "ADP":
                if has_adp:
                    return -6.5
                # Minimalist PP Phase Transfer: require DP to close with DET first when free DETs exist
                if head.head_upos == "NOUN" and not has_det and has_free_det:
                    return -3.5
                return 2.1 if not has_free_adj else 0.5

            # PP-on-NP adjunct (e.g. 'the tree [in the park]') once PP is transferred
            if self._is_transferred_pp(dep) and self._is_transferred_dp(head) and not has_adp:
                return 1.3

        # Phase 4: Verbal spine (v*P / TP) — direct object DP complements merge BEFORE outer PP adjuncts!
        if head.head_upos in ("VERB", "AUX"):
            if dep.head_upos == "ADV":
                return 1.7
            if dep.head_upos == "AUX" and head.head_upos == "VERB":
                return 1.9
            if dep.head_upos in ("NOUN", "PROPN", "PRON"):
                if has_free_adj:
                    return -3.0
                if self._is_transferred_pp(dep):
                    # Outer PP adjunct attaches AFTER inner direct-object DP complement (V -> Obj -> PP)
                    return 1.45
                if dep.head_upos == "NOUN" and not self._is_transferred_dp(dep):
                    if has_free_det:
                        return -3.2
                # If free ADPs remain, avoid swallowing every transferred DP before PPs form
                if has_free_adp and workspace is not None:
                    n_open_dps = sum(
                        1 for t in workspace.trees
                        if t.head_upos in ("NOUN", "PROPN", "PRON") and not self._is_transferred_pp(t)
                    )
                    n_free_adps = sum(1 for t in workspace.trees if t.is_leaf and t.upos == "ADP")
                    if n_open_dps <= n_free_adps:
                        return -3.0
                return 2.05

        p_before = self.wavelet_bank.preferred_dep_before(
            head.head_upos,
            dep.head_upos,
            head_lemma=head.head_lemma_id,
            dep_lemma=dep.head_lemma_id,
        )
        if p_before is None:
            return -0.6
        confidence = abs(p_before - 0.5) * 2.0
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
            syn = self._syntax_compatibility(head_t, dep_t, workspace=W)
            # Bilexical corpus-grounded Merge edge probability bonus (Mode A 1.72 bpc ear!)
            if self.edge_scorer is not None and syn > -3.0:
                p_before = self.wavelet_bank.preferred_dep_before(
                    head_t.head_upos,
                    dep_t.head_upos,
                    head_lemma=head_t.head_lemma_id,
                    dep_lemma=dep_t.head_lemma_id,
                )
                ob = DEP_BEFORE if (p_before is None or p_before >= 0.5) else DEP_AFTER
                edge_nll = self.edge_scorer.score_edge_nll(
                    head_t.head_lemma_id,
                    head_t.head_upos,
                    dep_t.head_lemma_id,
                    dep_t.head_upos,
                    order_bit=ob,
                )
                # Center around 6.0 nats so high-probability bilexical pairs lower H strongly
                syn += 0.35 * (6.0 - min(edge_nll, 14.0))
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

    def derive_beam_search(
        self,
        W_0: Workspace,
        beam_width: int = 12,
        max_steps: int = 64,
    ) -> Tuple[SyntacticObject, List[TransitionCandidate], float]:
        """Extension 3: Lookahead Beam Search over the Merge graph with exact transposition-table caching.

        Explores multiple derivation trajectories simultaneously, pruning duplicate workspaces by
        canonical sorted content_hash tuples and enforcing Minimalist Phase Spell-Out constraints.
        """
        beam: List[Tuple[float, Workspace, List[TransitionCandidate]]] = [(0.0, W_0, [])]
        completed: List[Tuple[float, SyntacticObject, List[TransitionCandidate]]] = []
        visited_keys: Set[Tuple[int, ...]] = {tuple(sorted(t.content_hash for t in W_0.trees))}

        for _step in range(max_steps):
            next_states: Dict[Tuple[int, ...], Tuple[float, Workspace, List[TransitionCandidate]]] = {}
            for cum_e, W, hist in beam:
                if W.b0 == 1:
                    completed.append((cum_e, W.trees[0], hist))
                    continue
                n_im = sum(1 for h in hist if h.action_type == "IM")
                cands = self.enumerate_candidates(W)
                for c in cands:
                    if c.action_type == "IM" and n_im >= 1:
                        continue
                    e = self.hamiltonian(W, c)
                    new_e = cum_e + e
                    if c.action_type == "EM":
                        W_next = W.apply_external_merge(c.idx_1, c.idx_2, self.combiner)
                    elif c.action_type == "IM":
                        assert c.path is not None
                        W_next = W.apply_internal_merge(c.idx_1, c.path, self.combiner, keep_trace_copy=False)
                    else:
                        continue
                    key = tuple(sorted(t.content_hash for t in W_next.trees))
                    if key in visited_keys:
                        continue
                    prev = next_states.get(key)
                    if prev is None or new_e < prev[0]:
                        next_states[key] = (new_e, W_next, hist + [c])

            if not next_states:
                break
            ranked = sorted(next_states.values(), key=lambda x: x[0])[:beam_width]
            for _, W_r, _ in ranked:
                visited_keys.add(tuple(sorted(t.content_hash for t in W_r.trees)))
            beam = ranked
            if all(W.b0 == 1 for _, W, _ in beam):
                for cum_e, W, hist in beam:
                    completed.append((cum_e, W.trees[0], hist))
                break

        if not completed:
            raise RuntimeError("Beam search did not converge to a single root tree.")
        completed.sort(key=lambda x: x[0])
        best_e, best_root, best_hist = completed[0]
        return best_root, best_hist, best_e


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
        """Identify clean content & Minimalist Phase (CP / vP / NP / PP / PROPN / ADJ) constituents for Delta^c."""
        slots: List[Tuple[Path, SyntacticObject, SlotSignature]] = []

        def walk(node: SyntacticObject, path: Path) -> None:
            if node.is_leaf:
                if path and node.upos in ("PROPN", "ADJ"):
                    sig = constituent_slot_signature(node)
                    slots.append((path, node, sig))
                return

            # Extension 1: Phase-Bounded CP (causal/temporal/relative/infinitival clause) & vP (event predicate)
            if path and node.head_upos == "VERB" and 2 <= node.n_leaves <= 11:
                if not any(lf.upos == "PUNCT" for lf in node.iter_leaves()):
                    sig = constituent_slot_signature(node)
                    if sig[0] in ("CP", "vP"):
                        slots.append((path, node, sig))
                        # Continue walking inside CP/vP so nominal slots inside are also cuttable

            # Maximal non-clausal NP / PP / PROPN phrases
            if path and 1 <= node.n_leaves <= 6 and node.head_upos in ("NOUN", "PROPN"):
                if _is_clean_nonclausal_constituent(node):
                    sig = constituent_slot_signature(node)
                    if sig[0] == "PROPN" or sig[1] or sig[2] or sig[3] == "Number=Plur":
                        slots.append((path, node, sig))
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
        question_intent: Optional[str] = None,
        prefer_opener: bool = False,
        last_host_id: Optional[int] = None,
    ) -> List[SpliceCandidate]:
        """Generate & score Hopf-recombined Merge trees via Delta^c splicing + Document-Adjacency continuity."""
        hosts = self.index.retrieve_similar_sentences(
            query_lemmas=query_lemmas,
            query_waveform=query_waveform,
            top_k=top_hosts,
            prefer_followups=not prefer_opener,
            exclude_sent_ids=exclude_sent_ids,
            question_intent=question_intent,
            prefer_opener=prefer_opener,
        )
        # Document-Adjacency Discourse Continuity: inject corpus-adjacent follow-up sentences
        # (last_host_id + 1, +2) when coherent with the active thread so multi-sentence replies
        # flow continuously within the same article/story rather than jumping across articles!
        adj_bonus: Dict[int, float] = {}
        if last_host_id is not None:
            existing_sids = {h[0] for h in hosts}
            n_total = len(self.index.sentences)
            has_qwf = float(np.linalg.norm(query_waveform)) > 1e-12
            for offset, bonus in ((1, 2.5), (2, 1.7)):
                cand_sid = last_host_id + offset
                if cand_sid >= n_total or (exclude_sent_ids and cand_sid in exclude_sent_ids):
                    continue
                s_adj = self.index.sentences[cand_sid]
                txt_s = s_adj.surface_text.strip()
                if not txt_s or txt_s.startswith("=") or len(txt_s) < 12:
                    continue
                overlap = len(set(s_adj.content_lemmas) & query_lemmas)
                adj_wf = self.index.get_sentence_tree(cand_sid).waveform if has_qwf else None
                cos = (
                    self.grid.cosine_similarity(adj_wf, query_waveform)
                    if (adj_wf is not None and float(np.linalg.norm(adj_wf)) > 1e-12)
                    else 0.0
                )
                if overlap > 0 or cos >= 0.24:
                    adj_bonus[cand_sid] = bonus
                    if cand_sid not in existing_sids:
                        hosts.insert(0, (cand_sid, overlap, float(overlap), cos))
                        existing_sids.add(cand_sid)

        candidates: List[SpliceCandidate] = []

        for sid, _host_n_sim, _host_idf, _host_wf in hosts:
            host = self.index.sentences[sid]
            host_tree = self.index.get_sentence_tree(sid)

            # Strict Zero-Hallucination /factual mode: bypass ALL lexical/adjective splicing
            # (prevents distributional antonym inversions like 'highest'->'low', 'small'->'large')
            # and return exact citation-backed corpus facts ranked by generalized similarity + Renyi-2 energy.
            if self.cfg.factual_mode:
                candidates.append(
                    self._score_recombination(
                        host_sid=sid,
                        host_text=host.surface_text,
                        host_tree=host_tree,
                        new_tree=host_tree,
                        splices=[],
                        query_lemmas=query_lemmas,
                        query_waveform=query_waveform,
                    )
                )
                continue

            slots = self._find_cuttable_slots(host_tree)
            if not slots:
                continue

            host_leaves = host_tree.iter_leaves()
            host_gender = infer_gender_hint([lf.lemma for lf in host_leaves])
            prompt_gender = infer_gender_hint(
                [self.index.lexicon.lemma_string(lid) for lid in query_lemmas if 0 < lid < len(self.index.lexicon)]
            )

            # For each cuttable slot, compute Hopf contraction quotient C = T_host /^c T_v
            # and score slot-compatible donors T_w with dual semantic resonance + Agree/intensifier guards
            slot_best_donors: List[Tuple[Path, SyntacticObject, SlotSignature, SyntacticObject, List[Tuple[DonorConstituent, SyntacticObject, float, int, float]]]] = []

            for path, tv, sig in slots:
                # Zero-Hallucination /factual lock: never overwrite proper names, dates, numbers,
                # or core verbal/clausal propositions (v*P / CP); allow only high-resonance descriptive framing!
                if self.cfg.factual_mode:
                    if sig[0] in ("PROPN", "NOUN", "vP", "CP"):
                        continue
                    tv_lvs_check = tv.iter_leaves()
                    if any(
                        lf.upos in ("PROPN", "NUM")
                        or any(ch.isdigit() for ch in lf.lemma)
                        or "NumType=Ord" in lf.feats
                        or (lf.lemma and lf.lemma[0].isupper())
                        for lf in tv_lvs_check
                    ):
                        continue

                # Check if an ADJ slot already has an adjacent ADV intensifier in its parent
                parent_has_intensifier = False
                if sig[0] == "ADJ" and len(path) >= 1:
                    parent_node = MinimalSearchNavigator.subtree_at(host_tree, path[:-1])
                    sib_node = parent_node.child(1 - path[-1])
                    if any(lf.lemma.lower() in _INTENSIFIER_ADVS for lf in sib_node.iter_leaves()):
                        parent_has_intensifier = True

                tv_leaves = tv.iter_leaves()
                tv_gender = infer_gender_hint([lf.lemma for lf in tv_leaves])
                tv_content = frozenset(lid for lid in tv.lemma_bag if self.index.is_content_lemma(lid))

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

                # Extension 2: Identify governing predicate/subject for selectional preference resonance
                parent_verb_id: Optional[int] = None
                parent_role: Optional[str] = None
                host_subj_id: Optional[int] = None
                if len(path) >= 1:
                    p_node = MinimalSearchNavigator.subtree_at(host_tree, path[:-1])
                    sib_node = p_node.child(1 - path[-1])
                    if sig[0] in ("NOUN", "PROPN") and p_node.head_upos == "VERB":
                        parent_verb_id = p_node.head_lemma_id
                        if sig[1]:
                            parent_role = "obl"
                        elif p_node.order_bit == DEP_BEFORE and path[-1] == (1 - p_node.head_idx):
                            parent_role = "nsubj"
                        else:
                            parent_role = "obj"
                    elif sig[0] == "vP" and sib_node.head_upos in ("NOUN", "PROPN", "PRON"):
                        host_subj_id = sib_node.head_lemma_id

                tv_head_wf = self.index.wavelet_bank.get_lemma_waveform(tv.head_lemma_id)
                # Upgrade #1: Light-verb object resonance target (prevents 'has potential' -> 'has chandeliers'!)
                is_light_vp = sig[0] == "vP" and tv.head_lemma.lower() in _LIGHT_VERBS
                tv_obj_lid = _vp_object_head_lemma_id(tv) if is_light_vp else None
                tv_obj_wf = self.index.wavelet_bank.get_lemma_waveform(tv_obj_lid) if tv_obj_lid is not None else None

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

                    d_leaves = d_tree.iter_leaves()
                    # Guard 1: Prevent double intensifiers & repeated sibling adjectives ('kind kind old', 'very still sleepy')
                    if sig[0] == "ADJ":
                        d_lows = [lf.lemma.lower() for lf in d_leaves]
                        if "how" in d_lows:
                            continue
                        if parent_has_intensifier and any(w in _INTENSIFIER_ADVS for w in d_lows):
                            continue
                        if len(path) >= 1:
                            p_node = MinimalSearchNavigator.subtree_at(host_tree, path[:-1])
                            sib = p_node.child(1 - path[-1])
                            if any(lf.lemma_id in sib.lemma_bag for lf in d_leaves if lf.lemma_id is not None):
                                continue

                    # Guard 2: Gender / Possessive Agree consistency (blocks 'Lily ... his mom', 'Her dream -> His dream')
                    d_gender = infer_gender_hint([lf.lemma for lf in d_leaves])
                    if d_gender is not None:
                        target_gender = prompt_gender if prompt_gender is not None else (tv_gender or host_gender)
                        if target_gender is not None and d_gender != target_gender:
                            continue

                    # Guard 3: Substantive content change bonus (prefer real conceptual pollination over pure det/poss swaps)
                    d_content = frozenset(d.content_lemmas)
                    substantive_change = 1.0 if d_content != tv_content else 0.0
                    if substantive_change == 0.0 and any(lf.lemma.lower() in _POSSESSIVE_LEMMAS for lf in d_leaves):
                        continue

                    # Extension 2: Verb-Argument Selectional Preference Resonance cos(mu_{verb, role}, psi_arg)
                    sel_bonus = 0.0
                    if parent_verb_id is not None and parent_role is not None:
                        res_sel = self.index.wavelet_bank.selectional_resonance(parent_verb_id, parent_role, d.head_lemma_id)
                        if res_sel is not None:
                            if res_sel < 0.05:
                                continue
                            sel_bonus = 1.3 * res_sel
                    elif sig[0] == "vP" and host_subj_id is not None:
                        res_sel = self.index.wavelet_bank.selectional_resonance(d.head_lemma_id, "nsubj", host_subj_id)
                        if res_sel is not None:
                            if res_sel < 0.05:
                                continue
                            sel_bonus = 1.3 * res_sel

                    n_sim, idf_sim = self.index.generalized_similarity(query_lemmas, d.content_lemmas)
                    res_slot = self.grid.cosine_similarity(d_tree.waveform, tv.waveform)
                    d_head_wf = self.index.wavelet_bank.get_lemma_waveform(d.head_lemma_id)
                    res_head = self.grid.cosine_similarity(d_head_wf, tv_head_wf)

                    # Upgrade #1: For light-verb v*P ('have', 'make', 'be', ...), override res_head with object resonance!
                    if is_light_vp and tv_obj_wf is not None:
                        d_obj_lid = _vp_object_head_lemma_id(d_tree)
                        if d_obj_lid is not None:
                            d_obj_wf = self.index.wavelet_bank.get_lemma_waveform(d_obj_lid)
                            res_obj = self.grid.cosine_similarity(d_obj_wf, tv_obj_wf)
                            if res_obj < 0.30:
                                continue
                            res_head = res_obj
                        else:
                            continue

                    res_ctx = self.grid.cosine_similarity(d_tree.waveform, ctx.waveform)
                    res_q = self.grid.cosine_similarity(d_tree.waveform, query_waveform)
                    # Extension 1: Phase-Recursion Bonus encourages full CP / vP event recombination
                    phase_bonus = 0.55 if sig[0] in ("CP", "vP") else 0.0
                    if question_intent == "WHY" and sig[0] == "CP" and sig[1] in ("because", "since"):
                        phase_bonus += 0.65

                    d_score = (
                        1.7 * idf_sim
                        + 0.40 * n_sim
                        + 1.6 * res_slot
                        + 1.4 * res_head
                        + 0.6 * res_ctx
                        + 0.7 * res_q
                        + 0.65 * substantive_change
                        + sel_bonus
                        + phase_bonus
                    )
                    min_s = 0.82 if self.cfg.factual_mode else (0.40 if sig[0] in ("CP", "vP") else self.cfg.min_slot_resonance)
                    min_h = 0.50 if self.cfg.factual_mode else (0.25 if is_light_vp else (0.15 if sig[0] in ("CP", "vP") else self.cfg.min_head_resonance))
                    entry = (d, d_tree, d_score, n_sim, 0.55 * res_slot + 0.45 * res_head)
                    if res_slot >= min_s and res_head >= min_h:
                        scored_donors.append(entry)
                    elif not self.cfg.factual_mode and not is_light_vp and res_slot >= 0.30 and res_head >= 0.10:
                        fallback_donors.append(entry)

                chosen_pool = scored_donors if scored_donors else fallback_donors
                if chosen_pool:
                    chosen_pool.sort(key=lambda x: -x[2])
                    slot_best_donors.append((path, tv, sig, ctx, chosen_pool[:4]))

            if not slot_best_donors:
                # In /factual mode, allow exact citation-backed host retrieval when all slots are locked facts
                if self.cfg.factual_mode:
                    candidates.append(
                        self._score_recombination(
                            host_sid=sid,
                            host_text=host.surface_text,
                            host_tree=host_tree,
                            new_tree=host_tree,
                            splices=[],
                            query_lemmas=query_lemmas,
                            query_waveform=query_waveform,
                        )
                    )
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

            # Optional 2-cut & 3-cut disjoint Hopf synthesis (weaves 2-3 independent constituents!)
            if self.cfg.max_splices_per_sentence >= 2 and len(slot_best_donors) >= 2:
                slot_best_donors.sort(key=lambda item: -item[4][0][2])
                chosen_disjoint: List[Tuple] = []
                used_hashes_local: Set[int] = set()
                for entry_s in slot_best_donors:
                    p_cand = entry_s[0]
                    d_top = entry_s[4][0]
                    if d_top[1].lemma_hash in used_hashes_local:
                        continue
                    if any(
                        p_cand[: len(prev[0])] == prev[0] or prev[0][: len(p_cand)] == p_cand
                        for prev in chosen_disjoint
                    ):
                        continue
                    chosen_disjoint.append(entry_s)
                    used_hashes_local.add(d_top[1].lemma_hash)
                    if len(chosen_disjoint) >= min(3, self.cfg.max_splices_per_sentence):
                        break

                if len(chosen_disjoint) >= 2:
                    cur_tree = host_tree
                    rec_list: List[SpliceRecord] = []
                    for p_i, tv_i, sig_i, _c_i, dlist_i in chosen_disjoint:
                        d_i, dt_i, _, n_i, r_i = dlist_i[0]
                        cur_tree = MinimalSearchNavigator.replace_at(cur_tree, p_i, dt_i, self.combiner)
                        rec_list.append(
                            SpliceRecord(sig_i, self._render_fragment(tv_i), self._render_fragment(dt_i), d_i.source_sent_id, n_i, r_i)
                        )
                    candidates.append(
                        self._score_recombination(
                            host_sid=sid,
                            host_text=host.surface_text,
                            host_tree=host_tree,
                            new_tree=cur_tree,
                            splices=rec_list,
                            query_lemmas=query_lemmas,
                            query_waveform=query_waveform,
                        )
                    )

        if adj_bonus:
            for cand in candidates:
                b = adj_bonus.get(cand.host_sent_id, 0.0)
                if b > 0.0:
                    cand.energy = float(cand.energy - b)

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
        # Reward genuine structural novelty vs. host tree (in /factual mode, reward exact match equally)
        novelty = 1.0 if (self.cfg.factual_mode or new_tree.lemma_hash != host_tree.lemma_hash) else 0.0
        # Slight penalty for excessive search/edit distance (Minimal Search preference for clean 1-2 cuts)
        search_cost = float(len(splices))
        ctx_term = 0.85 if self.cfg.factual_mode else mean_splice_res

        energy = (
            self.cfg.c_search * 0.25 * search_cost
            - self.cfg.c_similarity * (idf_sim + 0.15 * n_sim)
            - self.cfg.c_resonance * wf_res
            - self.cfg.c_context * ctx_term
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
