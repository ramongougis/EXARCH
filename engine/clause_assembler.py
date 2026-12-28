# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""engine/clause_assembler.py — EXARCH Mode C: Phase-Level Constructive Clause Assembly (0 Neural Parameters).

Breaks the single-sentence host ceiling by synthesizing brand-new Merge trees FROM SCRATCH out of
3-5 completely distinct corpus trees at the Minimalist Phase level:

    T_new = Merge(Merge(Merge(v*P [with optional internal OBJ splice], DP_subj), [PP_adjunct]), [CP_clause])

Every phase comes from a distinct corpus sentence (source_sent_id), scored strictly by:
  - Directed Verb-Subject & Verb-Object selectional prototypes cos(mu_{v, role}, psi_arg)
  - Multi-entity generalized prompt lemma coverage (weaving distinct prompt concepts across phases!)
  - Centered Renyi-2 global resonance & HRR unitary role-bound coherence
  - Post-assembly AgreePercolator (Number/Tense) + PhaseExternalizer + ResidueBridge
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from algebra.workspace import MinimalSearchNavigator, SyntacticObject, merge_nodes
from engine.hopf_markov import DerivationConfig
from engine.subtree_index import DonorConstituent, HopfSubtreeIndex, PromptAnalysis, constituent_slot_signature
from interface.externalize import AgreePercolator, DEP_AFTER, DEP_BEFORE, PhaseExternalizer, ResidueBridge

_TEMPORAL_NON_SUBJ_HEADS: FrozenSet[str] = frozenset({
    "day", "time", "night", "morning", "evening", "afternoon", "year", "month", "week",
    "moment", "while", "minute", "hour", "second", "century", "decade", "season", "end",
    "beginning", "start", "part", "way", "lot", "bit", "kind", "sort", "type", "number",
})
_ADJUNCT_PREPS: FrozenSet[str] = frozenset({
    "in", "on", "at", "near", "around", "through", "across", "into", "during",
    "with", "over", "under", "above", "beyond", "from", "beside", "within", "towards",
})
_CLAUSE_CP_MARKERS: FrozenSet[str] = frozenset({
    "because", "when", "while", "although", "after", "before", "since",
})
_DANGLING_END_UPOS: FrozenSet[str] = frozenset({
    "ADP", "DET", "CCONJ", "SCONJ", "PART",
})
_COPULAR_INCOMPLETE_VERBS: FrozenSet[str] = frozenset({
    "be", "become", "seem", "remain", "appear", "feel", "look", "grow", "turn", "get",
})


@dataclass
class PhasePiece:
    role: str  # "SUBJ" | "vP" | "OBJ_SPLICE" | "PP" | "CP"
    text: str
    source_sent_id: int
    donor_id: int
    resonance: float


@dataclass
class AssembledSentence:
    text: str
    tree: SyntacticObject
    is_novel: bool
    pieces: List[PhasePiece]
    energy: float
    prompt_coverage_count: int
    waveform_resonance: float


class HopfClauseAssembler:
    """Mode C: Constructive multi-tree Phase synthesis (0 neural parameters, pure CPU)."""

    def __init__(
        self,
        index: HopfSubtreeIndex,
        externalizer: PhaseExternalizer,
        residue: ResidueBridge,
        config: Optional[DerivationConfig] = None,
    ):
        self.index = index
        self.grid = index.grid
        self.combiner = index.combiner
        self.wavelet_bank = index.wavelet_bank
        self.externalizer = externalizer
        self.residue = residue
        self.cfg = config or DerivationConfig(beta=index.combiner.beta, centered_renyi=index.combiner.centered)
        self.rng = np.random.default_rng(self.cfg.seed)

        # Pre-categorize donor IDs into Phase pools once (fast <5 ms!)
        self._subj_ids: List[int] = []
        self._vp_ids: List[int] = []
        self._pp_ids: List[int] = []
        self._cp_ids: List[int] = []
        self._build_phase_pools()

    def _build_phase_pools(self) -> None:
        for d in self.index.donors:
            sig = d.slot_sig
            head_kind = sig[0]
            if head_kind in ("NOUN", "PROPN"):
                has_case = bool(sig[1])
                has_det = bool(sig[2])
                num_f = sig[3]
                is_coord = bool(sig[4])
                if not has_case:
                    # Clean nominal/PROPN subject or object DP
                    h_lem = self.index.lexicon.lemma_string(d.head_lemma_id).lower()
                    if h_lem not in _TEMPORAL_NON_SUBJ_HEADS and (head_kind == "PROPN" or has_det or num_f == "Number=Plur"):
                        if not is_coord:
                            self._subj_ids.append(d.donor_id)
                else:
                    # Clean prepositional phrase adjunct (PP)
                    self._pp_ids.append(d.donor_id)
            elif head_kind == "vP":
                tense_info = str(sig[3])
                if tense_info.startswith(("Past", "Pres")):
                    self._vp_ids.append(d.donor_id)
            elif head_kind == "CP":
                marker = str(sig[1])
                is_fin = bool(sig[2])
                if is_fin and marker in _CLAUSE_CP_MARKERS:
                    self._cp_ids.append(d.donor_id)

        self._subj_arr = np.asarray(self._subj_ids, dtype=np.int32)
        self._vp_arr = np.asarray(self._vp_ids, dtype=np.int32)
        self._pp_arr = np.asarray(self._pp_ids, dtype=np.int32)
        self._cp_arr = np.asarray(self._cp_ids, dtype=np.int32)
        self.last_stop_reason: Optional[str] = None

    @property
    def has_phase_banks(self) -> bool:
        return len(self._subj_arr) > 0 and len(self._vp_arr) > 0

    def _render_frag(self, node: SyntacticObject, target_tense: Optional[str] = None) -> str:
        yld = self.externalizer.tree_to_yield(node)
        return self.residue.realize_to_text(yld, target_tense=target_tense, ensure_terminal_punct=False)

    def _top_pool_candidates(
        self,
        pool_arr: np.ndarray,
        query_lemmas: FrozenSet[int],
        query_wf: np.ndarray,
        top_k: int = 24,
    ) -> List[Tuple[DonorConstituent, float, int]]:
        if len(pool_arr) == 0:
            return []
        pool_set = set(int(x) for x in pool_arr)
        cand_ids: Set[int] = set()

        # 1. Exact generalized lemma hits in this phase pool
        for lid in query_lemmas:
            d_arr = self.index.lemma_to_donors.get(lid)
            if d_arr is not None:
                added = 0
                for did_np in d_arr:
                    did = int(did_np)
                    if did in pool_set:
                        cand_ids.add(did)
                        added += 1
                        if added >= 25:
                            break

        # 2. Top-K by centered Renyi-2 cosine resonance with prompt waveform
        q_norm = float(np.linalg.norm(query_wf))
        if q_norm > 1e-12:
            q_unit = (query_wf / q_norm).astype(np.float32)
            sims = self.index._donor_wf_unit[pool_arr] @ q_unit
            k_take = min(max(top_k, 32), len(pool_arr))
            top_idx = np.argpartition(-sims, k_take)[:k_take] if len(pool_arr) > k_take else np.arange(len(pool_arr))
            for idx in top_idx:
                cand_ids.add(int(pool_arr[int(idx)]))

        scored: List[Tuple[DonorConstituent, float, int]] = []
        for did in cand_ids:
            d = self.index.donors[did]
            n_sim, idf_sim = self.index.generalized_similarity(query_lemmas, d.content_lemmas)
            wf_cos = float(self.index._donor_wf_unit[did] @ (query_wf / max(q_norm, 1e-12)).astype(np.float32)) if q_norm > 1e-12 else 0.0
            sc = 2.6 * idf_sim + 0.55 * n_sim + 1.1 * wf_cos
            scored.append((d, sc, n_sim))

        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]

    def _is_clean_subj(self, tree: SyntacticObject) -> bool:
        leaves = self.externalizer.tree_to_yield(tree)
        if not leaves or len(leaves) > 6:
            return False
        if leaves[-1].upos in _DANGLING_END_UPOS:
            return False
        return True

    def _is_clean_finite_vp(self, tree: SyntacticObject) -> bool:
        """Ensure a v*P donor actually begins with a finite verb or finite auxiliary (not a stray participle)."""
        leaves = self.externalizer.tree_to_yield(tree)
        if not leaves or len(leaves) > 9:
            return False
        if leaves[-1].upos in _DANGLING_END_UPOS:
            return False
        first = leaves[0]
        # Allow finite verb, finite aux, or leading adverb before finite verb/aux
        check = leaves[1] if (first.upos == "ADV" and len(leaves) >= 2) else first
        if check.upos not in ("VERB", "AUX"):
            return False
        if "VerbForm=Fin" not in check.feats:
            return False
        # Require a real predicate complement on copular/linking verbs (blocks 'Jordan gradually became.')
        if check.lemma.lower() in _COPULAR_INCOMPLETE_VERBS:
            rest = [lf for lf in leaves if lf is not check]
            has_comp = any(lf.upos in ("NOUN", "PROPN", "ADJ", "PRON", "NUM", "VERB") for lf in rest)
            if not has_comp:
                return False
        return True

    def _is_clean_adjunct_pp(self, tree: SyntacticObject) -> bool:
        leaves = self.externalizer.tree_to_yield(tree)
        if len(leaves) < 2 or len(leaves) > 6:
            return False
        if leaves[-1].upos in _DANGLING_END_UPOS:
            return False
        return leaves[0].lemma.lower() in _ADJUNCT_PREPS

    def _is_clean_cp(self, tree: SyntacticObject) -> bool:
        leaves = self.externalizer.tree_to_yield(tree)
        if len(leaves) < 4 or len(leaves) > 12:
            return False
        if leaves[-1].upos in _DANGLING_END_UPOS:
            return False
        return leaves[0].lemma.lower() in _CLAUSE_CP_MARKERS

    def _try_object_splice(
        self,
        vp_tree: SyntacticObject,
        vp_donor: DonorConstituent,
        obj_pool: List[Tuple[DonorConstituent, SyntacticObject]],
        subj_lemmas: FrozenSet[int],
        query_lemmas: FrozenSet[int],
    ) -> Optional[Tuple[SyntacticObject, DonorConstituent, SyntacticObject, float]]:
        """Optionally splice a second prompt entity DP into the direct object slot of a transitive v*P."""
        # Find direct nominal object child of the v*P head
        obj_path = None
        obj_node = None
        for path, sub in MinimalSearchNavigator.accessible_terms(vp_tree):
            if len(path) == 1 and sub.head_upos in ("NOUN", "PROPN") and 1 <= sub.n_leaves <= 5:
                sig = constituent_slot_signature(sub)
                if not sig[1] and (sig[0] == "PROPN" or sig[2] or sig[3] == "Number=Plur"):
                    obj_path = path
                    obj_node = sub
                    break
        if obj_path is None or obj_node is None:
            return None

        best = None
        for od, otree in obj_pool:
            if od.source_sent_id == vp_donor.source_sent_id:
                continue
            # Must add prompt coverage not already in subject or v*P!
            new_q = (frozenset(od.content_lemmas) & query_lemmas) - subj_lemmas - frozenset(vp_donor.content_lemmas)
            if not new_q:
                continue
            # Check verb-object selectional resonance
            res_obj = self.wavelet_bank.selectional_resonance(vp_donor.head_lemma_id, "obj", od.head_lemma_id)
            if res_obj is not None and res_obj < 0.15:
                continue
            res_slot = self.grid.cosine_similarity(otree.waveform, obj_node.waveform)
            score = 1.5 * len(new_q) + 1.2 * res_slot + (1.2 * res_obj if res_obj is not None else 0.0)
            if best is None or score > best[0]:
                spliced_vp = MinimalSearchNavigator.replace_at(vp_tree, obj_path, otree, self.combiner)
                best = (score, spliced_vp, od, otree, res_slot)
        if best is None:
            return None
        return best[1], best[2], best[3], best[4]

    def _subject_number_compatible(self, subj_tree: SyntacticObject, vp_sig) -> bool:
        tense_info = str(vp_sig[3])
        if ":" not in tense_info:
            return True
        aux_num = tense_info.split(":", 1)[1]
        if aux_num == "_":
            return True
        subj_is_plur = AgreePercolator._is_plural_np(subj_tree)
        if aux_num == "Number=Plur" and not subj_is_plur:
            return False
        if aux_num == "Number=Sing" and subj_is_plur:
            return False
        return True

    def assemble_sentences(
        self,
        prompt: str,
        n_sentences: int = 3,
        seed: Optional[int] = None,
        extra_query_lemmas: Optional[FrozenSet[int]] = None,
        extra_query_wf: Optional[np.ndarray] = None,
        exclude_hashes: Optional[Set[int]] = None,
    ) -> Tuple[PromptAnalysis, List[AssembledSentence]]:
        """Synthesize brand-new Merge trees via Phase-Level Constructive Clause Assembly.

        Supports multi-turn Entity-State Register bridging (`extra_query_lemmas`, `extra_query_wf`),
        adjunct (`PP`/`CP`) deduplication, and Thermodynamic Auto-Stop (`cfg.auto_stop`).
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.last_stop_reason = None
        analysis = self.index.analyze_prompt(prompt)
        if not self.has_phase_banks:
            self.last_stop_reason = "no_phase_banks"
            return analysis, []

        query_lemmas = analysis.content_lemma_ids | (extra_query_lemmas or frozenset())
        if extra_query_wf is not None and float(np.linalg.norm(extra_query_wf)) > 1e-12:
            if float(np.linalg.norm(analysis.waveform)) > 1e-12:
                query_wf = self.combiner.combine(analysis.waveform, extra_query_wf)
            else:
                query_wf = extra_query_wf.copy()
        else:
            query_wf = analysis.waveform

        if not query_lemmas and float(np.linalg.norm(query_wf)) <= 1e-12:
            self.last_stop_reason = "no_matching_lemmas"
            return analysis, []

        target_tense = analysis.target_tense

        # Retrieve top candidate phases across all 4 Minimalist Phase pools
        raw_subjs = self._top_pool_candidates(self._subj_arr, query_lemmas, query_wf, top_k=22)
        raw_vps = self._top_pool_candidates(self._vp_arr, query_lemmas, query_wf, top_k=40)
        raw_pps = self._top_pool_candidates(self._pp_arr, query_lemmas, query_wf, top_k=28)
        raw_cps = self._top_pool_candidates(self._cp_arr, query_lemmas, query_wf, top_k=24)

        # Hydrate & filter clean grammatical phases (rejecting dangling prepositions / determiners)
        subjs = []
        for d, sc, _ in raw_subjs:
            tr = self.index.get_donor_tree(d.donor_id)
            if self._is_clean_subj(tr):
                subjs.append((d, tr, sc))
            if len(subjs) >= 14:
                break
        vps = []
        for d, sc, _ in raw_vps:
            tr = self.index.get_donor_tree(d.donor_id)
            if self._is_clean_finite_vp(tr):
                vps.append((d, tr, sc))
            if len(vps) >= 18:
                break
        pps = []
        for d, sc, _ in raw_pps:
            tr = self.index.get_donor_tree(d.donor_id)
            if self._is_clean_adjunct_pp(tr):
                pps.append((d, tr, sc))
            if len(pps) >= 14:
                break
        cps = []
        for d, sc, _ in raw_cps:
            tr = self.index.get_donor_tree(d.donor_id)
            if self._is_clean_cp(tr):
                cps.append((d, tr, sc))
            if len(cps) >= 12:
                break

        if not subjs or not vps:
            self.last_stop_reason = "no_phase_candidates"
            return analysis, []

        obj_pool = [(d, tr) for d, tr, _ in subjs]
        punct_dot = SyntacticObject(
            waveform=self.wavelet_bank.get_lexical_waveform(self.index.lexicon.lemma_rank("."), 0),
            lemma_id=self.index.lexicon.lemma_rank("."),
            feats_id=0,
            lemma=".",
            upos="PUNCT",
            feats="_",
        )

        # Beam-assemble candidate clauses from strictly disjoint source sentences!
        candidates: List[AssembledSentence] = []
        seen_hashes: Set[int] = set(exclude_hashes or ())

        for sd, stree, s_sc in subjs[:10]:
            s_content = frozenset(sd.content_lemmas)
            s_role_wf = self.grid.bind_role(stree.waveform, "nsubj")

            for vd, vtree, v_sc in vps[:14]:
                if vd.source_sent_id == sd.source_sent_id:
                    continue
                if not self._subject_number_compatible(stree, vd.slot_sig):
                    continue
                # Avoid duplicate head noun right inside v*P
                if sd.head_lemma_id in vtree.lemma_bag:
                    continue

                # Directed Verb-Subject selectional preference resonance
                sel_subj = self.wavelet_bank.selectional_resonance(vd.head_lemma_id, "nsubj", sd.head_lemma_id)
                if sel_subj is not None and sel_subj < 0.12:
                    continue
                sel_subj_val = sel_subj if sel_subj is not None else 0.25

                # Optionally weave a second prompt entity into the transitive v*P's direct object!
                vp_variants: List[Tuple[SyntacticObject, List[PhasePiece], Set[int], FrozenSet[int]]] = [
                    (
                        vtree,
                        [
                            PhasePiece("SUBJ", self._render_frag(stree), sd.source_sent_id, sd.donor_id, s_sc),
                            PhasePiece("vP", self._render_frag(vtree, target_tense), vd.source_sent_id, vd.donor_id, sel_subj_val),
                        ],
                        {sd.source_sent_id, vd.source_sent_id},
                        s_content | frozenset(vd.content_lemmas),
                    )
                ]
                spliced_opt = self._try_object_splice(vtree, vd, obj_pool, s_content, query_lemmas)
                if spliced_opt is not None:
                    sp_vp, od, otree, res_o = spliced_opt
                    if od.source_sent_id not in (sd.source_sent_id, vd.source_sent_id):
                        vp_variants.append(
                            (
                                sp_vp,
                                [
                                    PhasePiece("SUBJ", self._render_frag(stree), sd.source_sent_id, sd.donor_id, s_sc),
                                    PhasePiece("vP", self._render_frag(vtree, target_tense), vd.source_sent_id, vd.donor_id, sel_subj_val),
                                    PhasePiece("OBJ_SPLICE", self._render_frag(otree), od.source_sent_id, od.donor_id, res_o),
                                ],
                                {sd.source_sent_id, vd.source_sent_id, od.source_sent_id},
                                s_content | frozenset(vd.content_lemmas) | frozenset(od.content_lemmas),
                            )
                        )

                for cur_vp, base_pieces, used_sids, cov_lemmas in vp_variants:
                    # Core clause: Merge(v*P, DP_subj) with DEP_BEFORE (English SVO)
                    core_tree = merge_nodes(cur_vp, stree, self.combiner, order_bit=DEP_BEFORE)
                    hrr_core = self.combiner.combine(s_role_wf, self.grid.bind_role(cur_vp.waveform, "pred"))

                    # Pick best disjoint PP adjunct (if available)
                    best_pp = None
                    for pd, ptree, p_sc in pps:
                        if pd.source_sent_id in used_sids:
                            continue
                        if pd.head_lemma_id in core_tree.lemma_bag:
                            continue
                        sel_obl = self.wavelet_bank.selectional_resonance(vd.head_lemma_id, "obl", pd.head_lemma_id)
                        if sel_obl is not None and sel_obl < 0.08:
                            continue
                        new_q = len((frozenset(pd.content_lemmas) & query_lemmas) - cov_lemmas)
                        pp_fit = 1.6 * new_q + 0.6 * p_sc + (1.2 * sel_obl if sel_obl is not None else 0.0)
                        if best_pp is None or pp_fit > best_pp[0]:
                            best_pp = (pp_fit, pd, ptree, sel_obl if sel_obl is not None else 0.3)

                    ext_tree = core_tree
                    ext_pieces = list(base_pieces)
                    ext_sids = set(used_sids)
                    ext_cov = set(cov_lemmas)
                    ext_hrr = hrr_core

                    if best_pp is not None and best_pp[0] > 0.85:
                        _, pd, ptree, pp_res = best_pp
                        ext_tree = merge_nodes(ext_tree, ptree, self.combiner, order_bit=DEP_AFTER)
                        ext_pieces.append(PhasePiece("PP", self._render_frag(ptree), pd.source_sent_id, pd.donor_id, pp_res))
                        ext_sids.add(pd.source_sent_id)
                        ext_cov |= set(pd.content_lemmas)
                        ext_hrr = self.combiner.combine(ext_hrr, self.grid.bind_role(ptree.waveform, "obl"))

                    # Optionally attach a disjoint finite CP clause ('because...', 'when...', 'while...')
                    best_cp = None
                    for cd, ctree, c_sc in cps:
                        if cd.source_sent_id in ext_sids:
                            continue
                        if cd.head_lemma_id in ext_tree.lemma_bag:
                            continue
                        cp_res = self.grid.cosine_similarity(ctree.waveform, ext_tree.waveform)
                        if cp_res < 0.42:
                            continue
                        new_q = len((frozenset(cd.content_lemmas) & query_lemmas) - ext_cov)
                        cp_fit = 1.4 * new_q + 1.0 * cp_res + 0.4 * c_sc
                        if best_cp is None or cp_fit > best_cp[0]:
                            best_cp = (cp_fit, cd, ctree, cp_res)

                    final_options = [(ext_tree, ext_pieces, ext_cov, ext_hrr)]
                    if best_cp is not None and best_cp[0] > 1.15:
                        _, cd, ctree, cp_res = best_cp
                        cp_tree = merge_nodes(ext_tree, ctree, self.combiner, order_bit=DEP_AFTER)
                        cp_pieces = ext_pieces + [PhasePiece("CP", self._render_frag(ctree, target_tense), cd.source_sent_id, cd.donor_id, cp_res)]
                        cp_cov = ext_cov | set(cd.content_lemmas)
                        cp_hrr = self.combiner.combine(ext_hrr, self.grid.bind_role(ctree.waveform, "advcl"))
                        final_options.append((cp_tree, cp_pieces, cp_cov, cp_hrr))

                    for cand_t, cand_pieces, cand_cov, cand_hrr in final_options:
                        full_tree = merge_nodes(cand_t, punct_dot, self.combiner, order_bit=DEP_AFTER)
                        if full_tree.lemma_hash in seen_hashes:
                            continue
                        seen_hashes.add(full_tree.lemma_hash)

                        n_cov, idf_cov = self.index.generalized_similarity(query_lemmas, cand_cov)
                        wf_res = self.grid.cosine_similarity(full_tree.waveform, query_wf)
                        hrr_ent = self.combiner.renyi_entropy(cand_hrr)
                        # Reward multi-phase coverage & selectional fit; keep clean clause length
                        n_phases = len(cand_pieces)
                        energy = (
                            -3.0 * (idf_cov + 0.30 * n_cov)
                            - 2.0 * wf_res
                            - 1.8 * sel_subj_val
                            - 0.45 * min(n_phases, 4)
                            + 0.15 * hrr_ent
                        )

                        overrides = AgreePercolator.percolate(full_tree)
                        yld = self.externalizer.tree_to_yield(full_tree)
                        text = self.residue.realize_to_text(yld, target_tense=target_tense, feats_overrides=overrides)
                        is_novel = not self.index.is_verbatim_memorized(text)
                        candidates.append(
                            AssembledSentence(
                                text=text,
                                tree=full_tree,
                                is_novel=is_novel,
                                pieces=cand_pieces,
                                energy=float(energy),
                                prompt_coverage_count=n_cov,
                                waveform_resonance=wf_res,
                            )
                        )

        if not candidates:
            self.last_stop_reason = "no_valid_clauses"
            return analysis, []

        candidates.sort(key=lambda c: c.energy)
        pool = candidates[:60]

        max_steps = max(n_sentences, self.cfg.max_auto_sentences) if self.cfg.auto_stop else n_sentences
        selected: List[AssembledSentence] = []
        used_subjs: Set[int] = set()
        used_vps: Set[int] = set()
        used_adjuncts: Set[int] = set()
        used_texts: Set[str] = set()
        ground_energy: Optional[float] = None

        for step_idx in range(max_steps):
            # Strict diversity: never repeat subject, v*P, adjunct (PP/CP), or exact surface text
            avail = [
                c for c in pool
                if c.text not in used_texts
                and c.pieces[0].donor_id not in used_subjs
                and c.pieces[1].donor_id not in used_vps
                and all(pc.donor_id not in used_adjuncts for pc in c.pieces[2:])
            ]
            # Relax adjunct dedup only if no fully-disjoint adjunct candidate remains (and not auto-stopping)
            if not avail and not self.cfg.auto_stop:
                avail = [
                    c for c in pool
                    if c.text not in used_texts
                    and c.pieces[0].donor_id not in used_subjs
                    and c.pieces[1].donor_id not in used_vps
                ]
            if not avail:
                if self.cfg.auto_stop and selected:
                    self.last_stop_reason = (
                        f"Thermodynamic stop after {len(selected)}/{max_steps} sentences: "
                        f"distinct phase pool exhausted (E0={ground_energy:.2f})"
                    )
                break

            # Thermodynamic Auto-Stop: halt naturally when Gibbs free energy cools / rises above ceiling!
            best_next = min(avail, key=lambda c: c.energy)
            if self.cfg.auto_stop and step_idx >= 1 and ground_energy is not None:
                delta_h = best_next.energy - ground_energy
                if best_next.energy > self.cfg.stop_energy_ceiling:
                    self.last_stop_reason = (
                        f"Thermodynamic stop after {len(selected)}/{max_steps} sentences: "
                        f"next H={best_next.energy:.2f} > H_stop={self.cfg.stop_energy_ceiling:.2f} "
                        f"(ΔH={delta_h:+.2f} from E0={ground_energy:.2f})"
                    )
                    break
                if delta_h > self.cfg.stop_energy_delta:
                    self.last_stop_reason = (
                        f"Thermodynamic stop after {len(selected)}/{max_steps} sentences: "
                        f"energy tension cooled (ΔH=+{delta_h:.2f} > {self.cfg.stop_energy_delta:.2f} "
                        f"from E0={ground_energy:.2f}, next H={best_next.energy:.2f})"
                    )
                    break
                if best_next.waveform_resonance < self.cfg.min_auto_resonance:
                    self.last_stop_reason = (
                        f"Thermodynamic stop after {len(selected)}/{max_steps} sentences: "
                        f"resonance decoupled (res={best_next.waveform_resonance:.2f} < {self.cfg.min_auto_resonance:.2f})"
                    )
                    break

            energies = np.asarray([c.energy for c in avail], dtype=np.float64)
            temp = max(self.cfg.temperature, 1e-4)
            logits = -energies / temp
            logits -= np.max(logits)
            probs = np.exp(logits)
            probs /= np.sum(probs)
            chosen = avail[int(self.rng.choice(len(avail), p=probs))]

            if ground_energy is None:
                ground_energy = chosen.energy
            selected.append(chosen)
            used_texts.add(chosen.text)
            used_subjs.add(chosen.pieces[0].donor_id)
            used_vps.add(chosen.pieces[1].donor_id)
            for pc in chosen.pieces[2:]:
                used_adjuncts.add(pc.donor_id)

        if self.cfg.auto_stop and self.last_stop_reason is None and selected and ground_energy is not None:
            self.last_stop_reason = (
                f"Reached thermodynamic horizon {len(selected)}/{max_steps} sentences "
                f"(E0={ground_energy:.2f}, final H={selected[-1].energy:.2f})"
            )

        return analysis, selected
