# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""engine/orchestrator.py — Top-Level EXARCH Zero-Parameter Algebraic Derivation Engine.

Unifies:
  - Mode A (`derive_from_numeration`): Closed-numeration Gibbs-Boltzmann Hopf Markov chain
    with Lookahead Beam Search + Minimalist Phase Spell-Out (Extension 3).
  - Mode B (`generate_continuation`): Multi-sentence prompt-conditioned generation via
    Lemma/Tense-Generalized Subtree Similarity Retrieval + Hopf Coproduct Recombination
    (C[□ := T_w]) + Post-Splice Agree Percolation + Algebraic Entity-State Register (Extension 4).

Contains ZERO attention heads, ZERO MLPs, ZERO positional embeddings, and ZERO GPU tensors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from algebra.wavelets import RenyiSemiringCombiner
from algebra.workspace import SyntacticObject, Workspace
from engine.clause_assembler import AssembledSentence, HopfClauseAssembler, PhasePiece
from engine.hybrid import HybridCognitiveRouter, HybridSentence
from engine.hopf_markov import (
    DerivationConfig,
    HopfRecombinationKernel,
    HopfTransitionKernel,
    SpliceRecord,
    TransitionCandidate,
)
from engine.subtree_index import HopfSubtreeIndex, PromptAnalysis
from interface.externalize import AgreePercolator, PhaseExternalizer, ResidueBridge, infer_gender_hint


@dataclass
class EntityState:
    lemma_id: int
    name: str
    gender: Optional[str]
    state_waveform: np.ndarray
    salience: float = 1.0
    turns_seen: int = 1


@dataclass
class DormantEpisode:
    label: str
    entities: Dict[int, EntityState]
    centroid_wf: np.ndarray
    last_turn: int = 0


_ANAPHORIC_TOKENS = frozenset({"he", "him", "his", "she", "her", "it", "its", "they", "them", "their", "this", "that", "there", "else", "us", "we", "our"})
_NON_ENTITY_LEMMAS = frozenset({"hi", "hello", "name", "like", "want", "tell", "say", "know", "think", "feel", "more", "lot", "kind", "good", "bad", "big", "little", "new", "old", "now", "then", "how", "why", "whose"})


class EntityStateRegister:
    """Extension 4 + Episodic Reserve: Two-tier algebraic working memory (0 neural parameters).

    Maintains:
      - `entities` (Active Working-Memory Focus): ONLY the active conversational thread.
      - `reserve` (Dormant Episodic Threads, up to `max_reserve`): Shelved previous topics that
        contribute 0.0% to unrelated turns, but are instantly recalled back into Active Focus if
        a later prompt overlaps them lexically or via centered Renyi-2 waveform cohesion!
    """

    def __init__(
        self,
        index: HopfSubtreeIndex,
        combiner: RenyiSemiringCombiner,
        max_entities: int = 8,
        decay: float = 0.65,
        max_reserve: int = 16,
    ):
        self.index = index
        self.combiner = combiner
        self.max_entities = int(max_entities)
        self.decay = float(decay)
        self.max_reserve = int(max_reserve)
        self.entities: Dict[int, EntityState] = {}
        self.reserve: List[DormantEpisode] = []
        self.used_hosts: Set[int] = set()
        self.used_output_hashes: Set[int] = set()
        self._turn_counter: int = 0
        self.last_memory_event: str = ""

    def reset(self) -> None:
        self.entities.clear()
        self.reserve.clear()
        self.used_hosts.clear()
        self.used_output_hashes.clear()
        self._turn_counter = 0
        self.last_memory_event = ""

    def _shelve_active_to_reserve(self) -> str:
        """Move current Active Focus into Dormant Episodic Reserve and clear active slate."""
        if not self.entities:
            return ""
        top3 = self.top_entities(3)
        label = ",".join(e.name for e in top3)
        wf = self.blended_waveform(k=3)
        if wf is None:
            wf = np.zeros(self.index.grid.num_points, dtype=np.float64)
        active_lids = set(self.entities.keys())
        # Replace any existing dormant episode with heavy overlap to avoid duplicate slots
        self.reserve = [
            ep for ep in self.reserve
            if len(active_lids & set(ep.entities.keys())) < max(1, min(2, len(active_lids)))
        ]
        self.reserve.append(
            DormantEpisode(
                label=label,
                entities=dict(self.entities),
                centroid_wf=wf.copy(),
                last_turn=self._turn_counter,
            )
        )
        if len(self.reserve) > self.max_reserve:
            self.reserve = self.reserve[-self.max_reserve :]
        self.entities.clear()
        return label

    def _try_recall_from_reserve(self, prompt_lids: Set[int], prompt_wf: np.ndarray) -> Optional[str]:
        """Search dormant episodes for lexical overlap or high Renyi-2 cohesion; recall best match."""
        if not self.reserve or not prompt_lids:
            return None
        has_wf = float(np.linalg.norm(prompt_wf)) > 1e-12
        best_idx = -1
        best_score = 0.0
        for i, ep in enumerate(self.reserve):
            lex_ov = len(prompt_lids & set(ep.entities.keys()))
            cos = (
                self.index.grid.cosine_similarity(prompt_wf, ep.centroid_wf)
                if (has_wf and float(np.linalg.norm(ep.centroid_wf)) > 1e-12)
                else 0.0
            )
            if lex_ov > 0 or cos >= 0.58:
                sc = 2.0 * lex_ov + cos
                if sc > best_score:
                    best_score = sc
                    best_idx = i
        if best_idx < 0:
            return None
        ep = self.reserve.pop(best_idx)
        # Restore shelved entities gently refreshed into Active Focus
        self.entities = {}
        for lid, ent in ep.entities.items():
            self.entities[lid] = EntityState(
                lemma_id=ent.lemma_id,
                name=ent.name,
                gender=ent.gender,
                state_waveform=ent.state_waveform.copy(),
                salience=max(0.6, ent.salience * 0.85),
                turns_seen=ent.turns_seen,
            )
        return ep.label

    def prepare_turn(
        self,
        analysis: PromptAnalysis,
        cohesion_thresh: float = 0.45,
    ) -> Tuple[Set[int], np.ndarray, str]:
        """Detect topical cohesion vs. topic switch; shelve unrelated threads and recall dormant matches.

        Returns `(active_lemmas, discourse_waveform, memory_event_str)`.
        """
        self._turn_counter += 1
        prompt_lids = set(analysis.content_lemma_ids)
        tok_lows = {t.lower() for t in analysis.tokens}
        is_anaphoric = bool(tok_lows & _ANAPHORIC_TOKENS) or len(prompt_lids) == 0

        active_wf = self.blended_waveform(k=3)
        has_p_wf = float(np.linalg.norm(analysis.waveform)) > 1e-12
        lex_overlap = bool(prompt_lids & set(self.entities.keys()))
        wf_cos = (
            self.index.grid.cosine_similarity(analysis.waveform, active_wf)
            if (has_p_wf and active_wf is not None and float(np.linalg.norm(active_wf)) > 1e-12)
            else 0.0
        )

        # Case 1: Continuation of active focus (anaphora, lexical overlap, or strong semantic cohesion)
        if not self.entities or is_anaphoric or lex_overlap or wf_cos >= cohesion_thresh:
            self.decay_turn()
            carried = self.active_lemma_ids(k=3) if (is_anaphoric or (not lex_overlap and wf_cos >= cohesion_thresh)) else set()
            self.observe_lemmas(list(prompt_lids), analysis.waveform, boost=1.6)
            active_lemmas = prompt_lids | carried
            reg_wf = self.blended_waveform(k=2) if (carried or lex_overlap) else None
            if has_p_wf and reg_wf is not None:
                discourse_wf = self.combiner.combine(analysis.waveform, reg_wf)
            elif reg_wf is not None:
                discourse_wf = reg_wf.copy()
            else:
                discourse_wf = analysis.waveform.copy()
            self.last_memory_event = "continued" if (self.entities and (is_anaphoric or lex_overlap or wf_cos >= cohesion_thresh)) else ""
            return active_lemmas, discourse_wf, self.last_memory_event

        # Case 2: Unrelated new topic -> shelve active focus into Dormant Reserve, check for Episodic Recall!
        shelved_lbl = self._shelve_active_to_reserve()
        recalled_lbl = self._try_recall_from_reserve(prompt_lids, analysis.waveform)

        if recalled_lbl is not None:
            carried = self.active_lemma_ids(k=2)
            self.observe_lemmas(list(prompt_lids), analysis.waveform, boost=1.6)
            active_lemmas = prompt_lids | carried
            reg_wf = self.blended_waveform(k=2)
            if has_p_wf and reg_wf is not None:
                discourse_wf = self.combiner.combine(analysis.waveform, reg_wf)
            else:
                discourse_wf = analysis.waveform.copy()
            self.last_memory_event = f"shelved({shelved_lbl})->recalled({recalled_lbl})"
        else:
            # 100% clean slate! Zero contamination from prior shelved thread!
            self.observe_lemmas(list(prompt_lids), analysis.waveform, boost=1.6)
            active_lemmas = set(prompt_lids)
            discourse_wf = analysis.waveform.copy()
            self.last_memory_event = f"shelved({shelved_lbl})->clean_slate"

        return active_lemmas, discourse_wf, self.last_memory_event

    def decay_turn(self, factor: Optional[float] = None) -> None:
        d_fac = self.decay if factor is None else float(factor)
        to_drop: List[int] = []
        for lid, ent in self.entities.items():
            ent.salience *= d_fac
            if ent.salience < 0.20:
                to_drop.append(lid)
        for lid in to_drop:
            del self.entities[lid]

    def observe_lemmas(self, lemma_ids: Sequence[int], context_wf: np.ndarray, boost: float = 1.0) -> None:
        """Register or update active entities from a prompt or generated sentence."""
        has_wf = float(np.linalg.norm(context_wf)) > 1e-12
        for lid in lemma_ids:
            if not self.index.is_content_lemma(lid):
                continue
            name = self.index.lexicon.lemma_string(lid)
            if name.lower() in _NON_ENTITY_LEMMAS or not any(ch.isalpha() for ch in name):
                continue
            idf = self.index.lemma_idf.get(lid, 1.0)
            is_propn = bool(name and name[0].isupper())
            if not is_propn and idf < 4.0:
                continue
            weight = boost * (1.5 if is_propn else min(1.1, idf / 5.5))
            base_wf = self.index.wavelet_bank.get_lemma_waveform(lid)
            upd_wf = self.combiner.combine(base_wf, context_wf) if has_wf else base_wf.copy()

            if lid in self.entities:
                ent = self.entities[lid]
                ent.salience = min(3.5, ent.salience + weight)
                ent.turns_seen += 1
                ent.state_waveform = self.combiner.combine(ent.state_waveform, upd_wf)
            else:
                self.entities[lid] = EntityState(
                    lemma_id=lid,
                    name=name,
                    gender=infer_gender_hint([name]),
                    state_waveform=upd_wf,
                    salience=weight,
                    turns_seen=1,
                )

        if len(self.entities) > self.max_entities:
            keep = sorted(self.entities.values(), key=lambda e: -e.salience)[: self.max_entities]
            self.entities = {e.lemma_id: e for e in keep}

    def top_entities(self, k: int = 4) -> List[EntityState]:
        return sorted(self.entities.values(), key=lambda e: -e.salience)[:k]

    def active_lemma_ids(self, k: int = 4, min_salience: float = 0.0) -> Set[int]:
        return {e.lemma_id for e in self.top_entities(k) if e.salience >= min_salience}

    def blended_waveform(self, k: int = 3) -> Optional[np.ndarray]:
        ents = self.top_entities(k)
        if not ents:
            return None
        wf = ents[0].state_waveform.copy()
        for ent in ents[1:]:
            wf = self.combiner.combine(wf, ent.state_waveform)
        return wf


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
        self.clause_assembler = HopfClauseAssembler(
            index=self.index,
            externalizer=self.externalizer,
            residue=self.residue,
            config=self.cfg,
        )
        self.entity_register = EntityStateRegister(self.index, self.combiner)
        self.hybrid_router = HybridCognitiveRouter(self)
        # Share the lazy Mode A bilexical ear with Mode A's closed-numeration beam search!
        self.transition_kernel.edge_scorer = self.hybrid_router.critic
        self.last_stop_reason: Optional[str] = None

    def generate_hybrid(
        self,
        prompt: str,
        n_sentences: int = 3,
        seed: Optional[int] = None,
        use_memory: bool = True,
    ) -> Tuple[PromptAnalysis, List[HybridSentence]]:
        """Hybrid Mode: Mode A subconscious syntactic ear + /factual anchor + Mode B splice + Mode C escalation."""
        analysis, sents = self.hybrid_router.generate(
            prompt, n_sentences=n_sentences, seed=seed, use_memory=use_memory
        )
        self.last_stop_reason = self.hybrid_router.last_stop_reason
        return analysis, sents

    def synthesize_clauses(
        self,
        prompt: str,
        n_sentences: int = 3,
        seed: Optional[int] = None,
        use_memory: bool = True,
    ) -> Tuple[PromptAnalysis, List[AssembledSentence]]:
        """Mode C: Phase-Level Constructive Clause Assembly from 3-5 distinct corpus trees,
        with persistent multi-turn Entity-State Register bridging and Thermodynamic Auto-Stop."""
        extra_lemmas: Optional[FrozenSet[int]] = None
        extra_wf: Optional[np.ndarray] = None
        excl_hashes: Optional[Set[int]] = None

        if use_memory:
            pre_ana = self.index.analyze_prompt(prompt)
            active_lemmas, disc_wf, _ev = self.entity_register.prepare_turn(pre_ana)
            carried = active_lemmas - set(pre_ana.content_lemma_ids)
            if carried:
                extra_lemmas = frozenset(carried)
                extra_wf = disc_wf
            excl_hashes = set(self.entity_register.used_output_hashes)

        analysis, sents = self.clause_assembler.assemble_sentences(
            prompt,
            n_sentences=n_sentences,
            seed=seed,
            extra_query_lemmas=extra_lemmas,
            extra_query_wf=extra_wf,
            exclude_hashes=excl_hashes,
        )
        self.last_stop_reason = self.clause_assembler.last_stop_reason

        if use_memory and sents:
            for s in sents:
                self.entity_register.used_output_hashes.add(s.tree.lemma_hash)
                new_content = [lid for lid in s.tree.lemma_bag if self.index.is_content_lemma(lid)]
                self.entity_register.observe_lemmas(new_content, s.tree.waveform, boost=0.5)

        return analysis, sents

    def make_leaf(self, lemma: str, upos: str = "NOUN", feats: str = "_") -> SyntacticObject:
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
        use_beam: bool = True,
        beam_width: int = 12,
    ) -> Tuple[str, SyntacticObject, List[TransitionCandidate]]:
        """Mode A: Closed-numeration Gibbs-Boltzmann Hopf derivation (Beam Search + Phase Spell-Out)."""
        leaves = [self.make_leaf(lemma, upos, feats) for lemma, upos, feats in items]
        W = Workspace.from_iterable(leaves)

        if use_beam:
            root, history, _best_e = self.transition_kernel.derive_beam_search(
                W, beam_width=beam_width, max_steps=max_steps
            )
        else:
            history = []
            for _step in range(max_steps):
                if W.b0 <= 1:
                    break
                W, chosen = self.transition_kernel.step(W)
                history.append(chosen)
            if W.b0 != 1:
                raise RuntimeError(f"Derivation did not converge to a single root; {W.b0} trees remain.")
            root = W.trees[0]

        overrides = AgreePercolator.percolate(root)
        leaf_yield = self.externalizer.tree_to_yield(root)
        text = self.residue.realize_to_text(leaf_yield, feats_overrides=overrides)
        return text, root, history

    def generate_open_numeration(
        self,
        prompt: str,
        beam_width: int = 16,
        seed: Optional[int] = None,
    ) -> Tuple[str, SyntacticObject, List[str], List[TransitionCandidate]]:
        """True Open-Numeration Mode A: synthesize a brand-new sentence from raw word atoms
        (ZERO host sentences, ZERO donor subtrees) by sampling a resonant Agent/Verb/Patient/PP
        numeration from CorpusWaveletBank + verb_role_profiles, then deriving via Mode A Beam Search!"""
        rng = np.random.default_rng(self.cfg.seed if seed is None else seed)
        analysis = self.index.analyze_prompt(prompt)
        q_wf = analysis.waveform
        has_qwf = float(np.linalg.norm(q_wf)) > 1e-12
        wb = self.wavelet_bank
        profiles = getattr(wb, "verb_role_profiles", {})

        def _lemma_upos(lid: int) -> str:
            lem = self.index.lexicon.lemma_string(lid)
            _, u, _ = self.index._fallback_lemmatize(lem.lower())
            if u == "VERB":
                return "VERB"
            if u in ("NOUN", "PROPN", "ADJ"):
                return u
            if (lid, "nsubj") in profiles or (lid, "obj") in profiles:
                return "VERB"
            return u

        subj_lid: Optional[int] = None
        obj_lid: Optional[int] = None
        verb_lid: Optional[int] = None
        adj_lids: List[int] = []
        place_lid: Optional[int] = None

        for lid in analysis.content_lemma_ids:
            u = _lemma_upos(lid)
            if u in ("NOUN", "PROPN") and subj_lid is None:
                subj_lid = lid
            elif u == "VERB" and verb_lid is None:
                verb_lid = lid
            elif u == "ADJ" and len(adj_lids) < 2:
                adj_lids.append(lid)
            elif u in ("NOUN", "PROPN") and obj_lid is None and lid != subj_lid:
                obj_lid = lid

        neigh_lids: List[int] = []
        lw_mat = getattr(wb, "lemma_waveforms", None)
        if has_qwf and lw_mat is not None and len(lw_mat) > 1:
            q_norm = float(np.linalg.norm(q_wf))
            if isinstance(lw_mat, dict):
                scored = [
                    (self.grid.cosine_similarity(wf, q_wf), lid)
                    for lid, wf in lw_mat.items()
                    if self.index.is_content_lemma(lid)
                ]
                scored.sort(key=lambda x: -x[0])
                neigh_lids = [lid for _, lid in scored[:80]]
            else:
                norms = np.linalg.norm(lw_mat, axis=1) + 1e-12
                sims = (lw_mat @ q_wf) / (norms * q_norm)
                top_idx = np.argsort(-sims)[:160]
                for lid_i in top_idx:
                    lid = int(lid_i)
                    if not self.index.is_content_lemma(lid):
                        continue
                    lem = self.index.lexicon.lemma_string(lid)
                    if not lem.isalpha() or len(lem) < 3:
                        continue
                    neigh_lids.append(lid)
                    if len(neigh_lids) >= 80:
                        break

        if subj_lid is None:
            for lid in neigh_lids:
                if _lemma_upos(lid) in ("NOUN", "PROPN"):
                    subj_lid = lid
                    break
        if subj_lid is None:
            subj_lid = self.index.lexicon.lemma_rank("fox")

        if verb_lid is None and profiles:
            subj_wf = wb.get_lemma_waveform(subj_lid)
            v_cands = []
            for (vlid, role), proto in profiles.items():
                if role != "nsubj":
                    continue
                vlem = self.index.lexicon.lemma_string(vlid).lower()
                if not vlem.isalpha() or vlem in ("be", "have", "do", "say", "get", "go", "make"):
                    continue
                if (vlid, "obj") not in profiles:
                    continue
                res = self.grid.cosine_similarity(subj_wf, proto)
                if has_qwf:
                    res = 0.65 * res + 0.35 * self.grid.cosine_similarity(wb.get_lemma_waveform(vlid), q_wf)
                v_cands.append((res, vlid))
            v_cands.sort(key=lambda x: -x[0])
            if v_cands:
                top_v = v_cands[: min(5, len(v_cands))]
                verb_lid = top_v[int(rng.integers(0, len(top_v)))][1]
        if verb_lid is None:
            verb_lid = self.index.lexicon.lemma_rank("find")

        if obj_lid is None:
            obj_proto = profiles.get((verb_lid, "obj"))
            pool = [lid for lid in neigh_lids if lid != subj_lid and _lemma_upos(lid) == "NOUN"]
            if obj_proto is not None and pool:
                pool.sort(key=lambda lid: -self.grid.cosine_similarity(wb.get_lemma_waveform(lid), obj_proto))
            obj_lid = pool[0] if pool else self.index.lexicon.lemma_rank("stone")

        for lid in neigh_lids:
            if len(adj_lids) >= 2:
                break
            if lid not in (subj_lid, obj_lid, verb_lid) and lid not in adj_lids and _lemma_upos(lid) == "ADJ":
                adj_lids.append(lid)
        for lid in neigh_lids:
            if lid not in (subj_lid, obj_lid, verb_lid) and lid not in adj_lids and _lemma_upos(lid) == "NOUN":
                place_lid = lid
                break

        subj_lem = self.index.lexicon.lemma_string(subj_lid)
        verb_lem = self.index.lexicon.lemma_string(verb_lid)
        obj_lem = self.index.lexicon.lemma_string(obj_lid)

        items: List[Tuple[str, str, str]] = []
        subj_upos = "PROPN" if (subj_lem and subj_lem[0].isupper()) else "NOUN"
        if subj_upos == "NOUN":
            items.append(("the", "DET", "Definite=Def|PronType=Art"))
        items.append((subj_lem, subj_upos, "Number=Sing"))
        items.append((verb_lem, "VERB", "Mood=Ind|Tense=Past|VerbForm=Fin"))
        items.append(("a", "DET", "Definite=Ind|PronType=Art"))
        items.append((obj_lem, "NOUN", "Number=Sing"))
        for alid in adj_lids[:2]:
            items.append((self.index.lexicon.lemma_string(alid).lower(), "ADJ", "Degree=Pos"))
        if place_lid is not None:
            items.append(("in", "ADP", "_"))
            items.append(("the", "DET", "Definite=Def|PronType=Art"))
            items.append((self.index.lexicon.lemma_string(place_lid).lower(), "NOUN", "Number=Sing"))
        items.append((".", "PUNCT", "_"))

        bag_words = [w for w, _, _ in items]
        text, root, hist = self.derive_from_numeration(items, use_beam=True, beam_width=beam_width)
        return text, root, bag_words, hist

    def generate_continuation(
        self,
        prompt: str,
        n_sentences: int = 3,
        seed: Optional[int] = None,
        use_memory: bool = False,
    ) -> Tuple[PromptAnalysis, List[GeneratedSentence]]:
        """Mode B: Multi-sentence continuation via Lemma-Generalized Subtree Retrieval, Hopf Splicing,
        Post-Splice Agree Percolation, and optional persistent Multi-Turn Entity-State Register.
        """
        if seed is not None:
            self.recombination_kernel.rng = np.random.default_rng(seed)

        analysis = self.index.analyze_prompt(prompt)

        if use_memory:
            active_lemmas, discourse_wf, _ev = self.entity_register.prepare_turn(analysis)
            used_hosts: Set[int] = set(self.entity_register.used_hosts)
            used_hashes: Set[int] = set(self.entity_register.used_output_hashes)
        else:
            active_lemmas = set(analysis.content_lemma_ids)
            discourse_wf = analysis.waveform.copy()
            used_hosts = set()
            used_hashes = set()

        results: List[GeneratedSentence] = []
        self.last_stop_reason = None
        max_steps = max(n_sentences, self.cfg.max_auto_sentences) if self.cfg.auto_stop else n_sentences
        ground_energy: Optional[float] = None
        last_host_id: Optional[int] = None

        for step_idx in range(max_steps):
            cands = self.recombination_kernel.propose_recombinations(
                query_lemmas=frozenset(active_lemmas),
                query_waveform=discourse_wf,
                target_tense=analysis.target_tense,
                exclude_sent_ids=used_hosts,
                question_intent=analysis.question_intent,
                prefer_opener=(step_idx == 0),
                last_host_id=last_host_id if step_idx >= 1 else None,
            )
            # Deduplicate repeated generalized sentence skeletons across turns & within continuation
            cands = [c for c in cands if c.result_tree.lemma_hash not in used_hashes]
            if not cands:
                if self.cfg.auto_stop and results and ground_energy is not None:
                    self.last_stop_reason = (
                        f"Thermodynamic stop after {len(results)}/{max_steps} sentences: "
                        f"high-resonance candidate pool exhausted (E0={ground_energy:.2f})"
                    )
                break

            # Thermodynamic Auto-Stop: halt naturally when Gibbs free energy cools / rises above ceiling!
            best_next = cands[0]
            if self.cfg.auto_stop and step_idx >= 1 and ground_energy is not None:
                delta_h = best_next.energy - ground_energy
                if best_next.energy > self.cfg.stop_energy_ceiling:
                    self.last_stop_reason = (
                        f"Thermodynamic stop after {len(results)}/{max_steps} sentences: "
                        f"next H={best_next.energy:.2f} > H_stop={self.cfg.stop_energy_ceiling:.2f} "
                        f"(ΔH={delta_h:+.2f} from E0={ground_energy:.2f})"
                    )
                    break
                if delta_h > self.cfg.stop_energy_delta:
                    self.last_stop_reason = (
                        f"Thermodynamic stop after {len(results)}/{max_steps} sentences: "
                        f"energy tension cooled (ΔH=+{delta_h:.2f} > {self.cfg.stop_energy_delta:.2f} "
                        f"from E0={ground_energy:.2f}, next H={best_next.energy:.2f})"
                    )
                    break
                if best_next.waveform_resonance < self.cfg.min_auto_resonance:
                    self.last_stop_reason = (
                        f"Thermodynamic stop after {len(results)}/{max_steps} sentences: "
                        f"resonance decoupled (res={best_next.waveform_resonance:.2f} < {self.cfg.min_auto_resonance:.2f})"
                    )
                    break

            energies = np.asarray([c.energy for c in cands], dtype=np.float64)
            temp = max(self.cfg.temperature, 1e-4)
            logits = -energies / temp
            logits -= np.max(logits)
            probs = np.exp(logits)
            probs /= np.sum(probs)
            cand = cands[int(self.recombination_kernel.rng.choice(len(cands), p=probs))]
            if ground_energy is None:
                ground_energy = cand.energy

            used_hosts.add(cand.host_sent_id)
            last_host_id = cand.host_sent_id
            used_hashes.add(cand.result_tree.lemma_hash)
            if use_memory:
                self.entity_register.used_hosts.add(cand.host_sent_id)
                self.entity_register.used_output_hashes.add(cand.result_tree.lemma_hash)

            # In strict /factual mode (0 splices), preserve exact corpus wording & tense (zero antonym/inflection drift!)
            if self.cfg.factual_mode and not cand.splices:
                text = cand.host_text.strip()
                text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", text)
                text = re.sub(r"([(\[])\s+", r"\1", text)
                text = re.sub(r"\s+('s|n't|'re|'ve|'ll|'d|'m)\b", r"\1", text)
                is_novel = False
            else:
                # Extension 4: Post-Splice Minimalist Agree Feature Percolation before externalization!
                overrides = AgreePercolator.percolate(cand.result_tree)
                leaf_yield = self.externalizer.tree_to_yield(cand.result_tree)
                text = self.residue.realize_to_text(
                    leaf_yield,
                    target_tense=analysis.target_tense,
                    feats_overrides=overrides,
                )
                is_novel = (len(cand.splices) > 0) and (not self.index.is_verbatim_memorized(text))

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

            new_content = [lid for lid in cand.result_tree.lemma_bag if self.index.is_content_lemma(lid)]
            if use_memory:
                self.entity_register.observe_lemmas(new_content, cand.result_tree.waveform, boost=0.6)
                active_lemmas = (
                    set(analysis.content_lemma_ids)
                    | self.entity_register.active_lemma_ids(k=3, min_salience=1.2)
                    | set(new_content[:4])
                )
            else:
                active_lemmas = set(analysis.content_lemma_ids) | set(new_content[:6])

            if float(np.linalg.norm(discourse_wf)) > 1e-12:
                discourse_wf = self.combiner.combine(discourse_wf, cand.result_tree.waveform)
            else:
                discourse_wf = cand.result_tree.waveform.copy()

        if self.cfg.auto_stop and self.last_stop_reason is None and results and ground_energy is not None:
            self.last_stop_reason = (
                f"Reached thermodynamic horizon {len(results)}/{max_steps} sentences "
                f"(E0={ground_energy:.2f}, final H={results[-1].energy:.2f})"
            )

        return analysis, results
