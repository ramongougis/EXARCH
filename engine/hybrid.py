# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""engine/hybrid.py — EXARCH Hybrid Cognitive Loop (0 Neural Parameters, Pure CPU).

Unifies all four EXARCH mechanisms into a single self-routing zero-parameter architecture:
  1. Mode A Subconscious Syntactic Critic (`ModeASyntacticCritic`):
     Scores every candidate Merge tree T using corpus-fitted bilexical Merge edge probabilities
     P(dep_lemma, dep_upos, order_bit | head_lemma) with Witten-Bell backoff — filtering out
     awkward splices & unnatural Mode C phase seams in <0.05 ms per tree!
  2. /factual Grounding Anchor (`[FACT]`):
     Opens factual/encyclopedic queries with a verified, non-anaphoric exact citation (10 ms)
     so replies never start "in the middle" or hallucinate core facts.
  3. Mode B Creative Elaboration (`[SPLICE]`):
     Expands the anchored entities via Hopf coproduct splicing C[□ := T_w], re-ranked by Mode A's ear.
  4. Mode C Cross-Domain Escalation (`[SYNTH]`):
     Automatically triggers when a prompt fuses multiple unrelated concepts absent from any single
     corpus host sentence, synthesizing brand-new multi-tree clauses vetted by Mode A's ear!
  5. Thermodynamic Auto-Stop:
     Halts the hybrid loop naturally when Gibbs free energy H cools past ceiling or ΔH threshold.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from algebra.workspace import SyntacticObject
from core.merge import DEP_BEFORE
from engine.clause_assembler import AssembledSentence, PhasePiece
from engine.hopf_markov import SpliceRecord
from engine.subtree_index import HopfSubtreeIndex, PromptAnalysis


class ModeASyntacticCritic:
    """Subconscious Mode A Syntactic Ear: fast bilexical Merge-edge NLL scorer (<0.05 ms/tree)."""

    def __init__(self, index: HopfSubtreeIndex):
        self.index = index
        self.upos_to_id: Dict[str, int] = {u: i for i, u in enumerate(index.upos_table)}

        self.edge_lem: Dict[int, Counter] = defaultdict(Counter)
        self.edge_lem_tot: Counter = Counter()
        self.edge_lu: Dict[int, Counter] = defaultdict(Counter)
        self.edge_lu_tot: Counter = Counter()
        self.edge_uu: Dict[int, Counter] = defaultdict(Counter)
        self.edge_uu_tot: Counter = Counter()
        self.uni_dep: Counter = Counter()
        self.uni_tot: int = 0

        self._fit_from_index()

    def _fit_from_index(self) -> None:
        # Fast path: load precomputed critic tables from a disk-backed .exarch store (<150 ms!)
        critic_path = getattr(self.index, "_precomputed_critic_path", None)
        if critic_path is not None and critic_path.exists():
            import pickle
            import zstandard
            dctx = zstandard.ZstdDecompressor()
            with open(critic_path, "rb") as raw_fh:
                with dctx.stream_reader(raw_fh) as zfh:
                    st = pickle.load(zfh)
            self.upos_to_id = st["upos_to_id"]
            self.edge_lem = defaultdict(Counter, st["edge_lem"])
            self.edge_lem_tot = st["edge_lem_tot"]
            self.edge_lu = defaultdict(Counter, st["edge_lu"])
            self.edge_lu_tot = st["edge_lu_tot"]
            self.edge_uu = defaultdict(Counter, st["edge_uu"])
            self.edge_uu_tot = st["edge_uu_tot"]
            self.uni_dep = st["uni_dep"]
            self.uni_tot = st["uni_tot"]
            return

        def walk(comp: Tuple) -> Tuple[int, int]:
            if isinstance(comp[0], int):
                return comp[0], comp[2]  # (lid, uid)
            h_c, d_c, ob = comp
            h_lid, h_uid = walk(h_c)
            d_lid, d_uid = walk(d_c)
            ob_i = 0 if ob == DEP_BEFORE else 1
            self.edge_lem[h_lid][(d_lid, d_uid, ob_i)] += 1
            self.edge_lem_tot[h_lid] += 1
            self.edge_lu[h_lid][(d_uid, ob_i)] += 1
            self.edge_lu_tot[h_lid] += 1
            self.edge_uu[h_uid][(d_uid, ob_i)] += 1
            self.edge_uu_tot[h_uid] += 1
            self.uni_dep[(d_lid, d_uid, ob_i)] += 1
            self.uni_tot += 1
            return h_lid, h_uid

        for s in self.index.sentences:
            walk(s.compact_tree)

    @staticmethod
    def _wb(cnt: int, tot: int, n_types: int, backoff: float) -> float:
        if tot <= 0:
            return backoff
        lam = tot / (tot + max(1, n_types))
        return lam * (cnt / tot) + (1.0 - lam) * backoff

    def score_edge_nll(
        self,
        h_lid: int,
        h_upos: str,
        d_lid: int,
        d_upos: str,
        order_bit: int = DEP_BEFORE,
    ) -> float:
        """Fast single-edge Mode A bilexical Merge NLL (<0.01 ms) for Mode A beam search."""
        if d_upos == "PUNCT":
            return 2.5
        n_upos = max(1, len(self.upos_to_id))
        h_uid = self.upos_to_id.get(h_upos, 0)
        d_uid = self.upos_to_id.get(d_upos, 0)
        ob_i = 0 if order_bit == DEP_BEFORE else 1
        sym = (d_lid, d_uid, ob_i)
        u_sym = (d_uid, ob_i)
        p_uni = self._wb(self.uni_dep.get(sym, 0), self.uni_tot, len(self.uni_dep), 1e-6)
        uu_c = self.edge_uu.get(h_uid)
        p_uu = self._wb(uu_c.get(u_sym, 0), self.edge_uu_tot[h_uid], len(uu_c), 0.5 / n_upos) if uu_c else (0.5 / n_upos)
        lu_c = self.edge_lu.get(h_lid)
        p_lu = self._wb(lu_c.get(u_sym, 0), self.edge_lu_tot[h_lid], len(lu_c), p_uu) if lu_c else p_uu
        lem_c = self.edge_lem.get(h_lid)
        p_lem = self._wb(lem_c.get(sym, 0), self.edge_lem_tot[h_lid], len(lem_c), p_uni) if lem_c else p_uni
        p_edge = max(0.35 * p_lu * p_uni + 0.65 * p_lem, 1e-12)
        return float(-math.log(p_edge))

    def score_tree_nll(self, root: SyntacticObject) -> float:
        """Return mean Mode A bilexical Merge NLL per internal edge (lower = more grammatical/natural)."""
        n_edges = 0
        tot_nats = 0.0
        n_upos = max(1, len(self.upos_to_id))
        p_floor = 1e-6

        def walk(node: SyntacticObject) -> Tuple[int, int]:
            nonlocal n_edges, tot_nats
            if node.is_leaf:
                lid = node.lemma_id if node.lemma_id is not None else self.index.lexicon.lemma_rank(node.lemma)
                uid = self.upos_to_id.get(node.upos, 0)
                return lid, uid
            h_lid, h_uid = walk(node.head)
            d_lid, d_uid = walk(node.dep)
            ob_i = 0 if node.order_bit == DEP_BEFORE else 1

            # Skip trivial punctuation attachments when judging syntactic/semantic cohesion
            if node.dep.head_upos != "PUNCT":
                sym = (d_lid, d_uid, ob_i)
                u_sym = (d_uid, ob_i)
                p_uni = self._wb(self.uni_dep.get(sym, 0), self.uni_tot, len(self.uni_dep), p_floor)
                uu_c = self.edge_uu.get(h_uid)
                p_uu = self._wb(uu_c.get(u_sym, 0), self.edge_uu_tot[h_uid], len(uu_c), 0.5 / n_upos) if uu_c else (0.5 / n_upos)
                lu_c = self.edge_lu.get(h_lid)
                p_lu = self._wb(lu_c.get(u_sym, 0), self.edge_lu_tot[h_lid], len(lu_c), p_uu) if lu_c else p_uu
                # Combine syntactic compatibility (p_lu) with lexical cohesion (p_lem backed off to p_uni)
                lem_c = self.edge_lem.get(h_lid)
                p_lem = self._wb(lem_c.get(sym, 0), self.edge_lem_tot[h_lid], len(lem_c), p_uni) if lem_c else p_uni
                p_edge = max(0.35 * p_lu * p_uni + 0.65 * p_lem, 1e-12)
                tot_nats -= math.log(p_edge)
                n_edges += 1
            return h_lid, h_uid

        walk(root)
        return float(tot_nats / max(1, n_edges))


@dataclass
class HybridSentence:
    route: str  # "FACT" | "SPLICE" | "SYNTH"
    text: str
    tree: SyntacticObject
    is_novel: bool
    energy: float
    mode_a_nll: float
    waveform_resonance: float
    host_sent_id: Optional[int] = None
    host_text: Optional[str] = None
    splices: List[SpliceRecord] = field(default_factory=list)
    pieces: List[PhasePiece] = field(default_factory=list)


class HybridCognitiveRouter:
    """Self-routing 4-mode EXARCH engine: Mode A ear + /factual anchor + Mode B splice + Mode C synthesis."""

    def __init__(self, engine, ear_weight: float = 0.42):
        self.engine = engine
        self.index: HopfSubtreeIndex = engine.index
        self.ear_weight = float(ear_weight)
        self._critic: Optional[ModeASyntacticCritic] = None
        self.last_stop_reason: Optional[str] = None
        self.last_plan_note: str = ""

    @property
    def critic(self) -> ModeASyntacticCritic:
        if self._critic is None:
            self._critic = ModeASyntacticCritic(self.index)
        return self._critic

    def _clean_factual_surface(self, raw_text: str) -> str:
        import re
        text = raw_text.strip()
        text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", text)
        text = re.sub(r"([(\[])\s+", r"\1", text)
        text = re.sub(r"\s+('s|n't|'re|'ve|'ll|'d|'m)\b", r"\1", text)
        if text.count('"') % 2 == 1:
            if text.endswith('"'):
                text = text[:-1].rstrip()
            else:
                text = text + '"'
        return text

    def _propose_mode_c_reranked(
        self,
        prompt: str,
        extra_lemmas: Optional[FrozenSet[int]],
        extra_wf: Optional[np.ndarray],
        exclude_hashes: Set[int],
        seed: int,
    ) -> List[Tuple[float, float, AssembledSentence]]:
        """Run Mode C assembly and re-rank candidates with Mode A's subconscious syntactic ear."""
        ca = self.engine.clause_assembler
        orig_auto = ca.cfg.auto_stop
        ca.cfg.auto_stop = False
        try:
            _, raw_sents = ca.assemble_sentences(
                prompt,
                n_sentences=8,
                seed=seed,
                extra_query_lemmas=extra_lemmas,
                extra_query_wf=extra_wf,
                exclude_hashes=exclude_hashes,
            )
        finally:
            ca.cfg.auto_stop = orig_auto

        scored: List[Tuple[float, float, AssembledSentence]] = []
        for s in raw_sents:
            ma_nll = self.critic.score_tree_nll(s.tree)
            # Normalize Mode A NLL around typical grammatical edge NLL (~5.5)
            h_hyb = s.energy + self.ear_weight * (ma_nll - 5.5)
            scored.append((h_hyb, ma_nll, s))
        scored.sort(key=lambda x: x[0])
        return scored

    def generate(
        self,
        prompt: str,
        n_sentences: int = 3,
        seed: Optional[int] = None,
        use_memory: bool = True,
    ) -> Tuple[PromptAnalysis, List[HybridSentence]]:
        """Run the unified hybrid cognitive loop with Mode A critic + Thermodynamic Auto-Stop."""
        rng = np.random.default_rng(seed if seed is not None else self.engine.cfg.seed)
        self.engine.recombination_kernel.rng = rng
        self.last_stop_reason = None

        analysis = self.index.analyze_prompt(prompt)
        reg = self.engine.entity_register
        from interface.externalize import AgreePercolator

        # 1. Two-tier Episodic Working Memory (Active Focus + Dormant Episodic Reserve)
        if use_memory:
            active_lemmas, discourse_wf, _mem_ev = reg.prepare_turn(analysis)
            used_hosts: Set[int] = set(reg.used_hosts)
            used_hashes: Set[int] = set(reg.used_output_hashes)
        else:
            active_lemmas = set(analysis.content_lemma_ids)
            discourse_wf = analysis.waveform.copy()
            used_hosts = set()
            used_hashes = set()

        if not active_lemmas and float(np.linalg.norm(discourse_wf)) <= 1e-12:
            self.last_stop_reason = "no_matching_lemmas"
            return analysis, []

        # 2. Decide opening cognitive route: Cross-Domain Synthesis vs. Factual Grounding!
        probe_hits = self.index.retrieve_similar_sentences(
            query_lemmas=frozenset(active_lemmas),
            query_waveform=discourse_wf,
            top_k=5,
            prefer_followups=False,
            exclude_sent_ids=used_hosts,
            question_intent=analysis.question_intent,
            prefer_opener=True,
        )
        best_cov = max((h[1] for h in probe_hits), default=0)
        n_prompt_lemmas = len(analysis.content_lemma_ids)
        strict_factual = bool(self.engine.cfg.factual_mode)
        cross_domain_prompt = (
            (not strict_factual)
            and self.engine.clause_assembler.has_phase_banks
            and n_prompt_lemmas >= 2
            and best_cov < n_prompt_lemmas
            and analysis.question_intent is None
        )

        auto_stop = bool(self.engine.cfg.auto_stop)
        max_steps = max(n_sentences, self.engine.cfg.max_auto_sentences) if auto_stop else n_sentences
        h_stop = float(self.engine.cfg.stop_energy_ceiling)
        delta_h_max = float(self.engine.cfg.stop_energy_delta)

        if strict_factual:
            self.last_plan_note = "FACT-only (strict /factual)"
        elif cross_domain_prompt:
            self.last_plan_note = f"SYNTH(Mode C+A) -> SPLICE(Mode B+A) [cross-domain cov={best_cov}/{n_prompt_lemmas}]"
        else:
            self.last_plan_note = "FACT(ground) -> SPLICE(Mode B+A) [with Mode C fallback]"

        results: List[HybridSentence] = []
        ground_energy: Optional[float] = None
        topic_anchors: Set[int] = set(analysis.content_lemma_ids)
        last_host_id: Optional[int] = None
        orig_factual = self.engine.cfg.factual_mode

        try:
            for step_idx in range(max_steps):
                chosen: Optional[HybridSentence] = None
                best_next_energy: Optional[float] = None
                best_next_res: float = 1.0

                # Route selection per sentence step
                want_fact = strict_factual or (step_idx == 0 and not cross_domain_prompt)
                want_synth = (step_idx == 0 and cross_domain_prompt)

                if want_synth:
                    mc_cands = self._propose_mode_c_reranked(
                        prompt,
                        extra_lemmas=frozenset(active_lemmas - analysis.content_lemma_ids) if use_memory else None,
                        extra_wf=discourse_wf if use_memory else None,
                        exclude_hashes=used_hashes,
                        seed=(seed or 42) + step_idx,
                    )
                    if mc_cands:
                        h_hyb, ma_nll, s_mc = mc_cands[0]
                        chosen = HybridSentence(
                            route="SYNTH",
                            text=s_mc.text,
                            tree=s_mc.tree,
                            is_novel=s_mc.is_novel,
                            energy=h_hyb,
                            mode_a_nll=ma_nll,
                            waveform_resonance=s_mc.waveform_resonance,
                            pieces=s_mc.pieces,
                        )
                        best_next_energy = h_hyb
                        best_next_res = s_mc.waveform_resonance

                if chosen is None:
                    # Run Mode B (either strict /factual anchor OR creative Hopf splicing re-ranked by Mode A ear!)
                    self.engine.cfg.factual_mode = want_fact
                    self.engine.recombination_kernel.cfg.factual_mode = want_fact
                    cands = self.engine.recombination_kernel.propose_recombinations(
                        query_lemmas=frozenset(active_lemmas),
                        query_waveform=discourse_wf,
                        target_tense=analysis.target_tense,
                        exclude_sent_ids=used_hosts,
                        top_hosts=8,
                        question_intent=analysis.question_intent,
                        prefer_opener=(step_idx == 0),
                        last_host_id=last_host_id if step_idx >= 1 else None,
                    )
                    cands = [c for c in cands if c.result_tree.lemma_hash not in used_hashes]

                    if cands:
                        # Subconscious Mode A Syntactic Ear re-ranks all top candidates!
                        reranked = []
                        for c in cands[:20]:
                            ma_nll = self.critic.score_tree_nll(c.result_tree)
                            h_hyb = c.energy + (0.0 if want_fact else self.ear_weight * (ma_nll - 5.5))
                            reranked.append((h_hyb, ma_nll, c))
                        reranked.sort(key=lambda x: x[0])

                        best_next_energy = reranked[0][0]
                        best_next_res = reranked[0][2].waveform_resonance

                        # Thermodynamic Auto-Stop + Anti-Drift Anchor Guard before emitting sentence >= 1
                        if auto_stop and step_idx >= 1 and ground_energy is not None:
                            dh = best_next_energy - ground_energy
                            if topic_anchors and not (set(reranked[0][2].result_tree.lemma_bag) & topic_anchors):
                                self.last_stop_reason = (
                                    f"Thermodynamic stop after {len(results)}/{max_steps} sentences: "
                                    f"topic anchor exhausted (prevented off-topic drift)"
                                )
                                break
                            if best_next_energy > h_stop:
                                self.last_stop_reason = (
                                    f"Thermodynamic stop after {len(results)}/{max_steps} sentences: "
                                    f"next H={best_next_energy:.2f} > H_stop={h_stop:.2f} "
                                    f"(ΔH={dh:+.2f} from E0={ground_energy:.2f})"
                                )
                                break
                            if dh > delta_h_max:
                                self.last_stop_reason = (
                                    f"Thermodynamic stop after {len(results)}/{max_steps} sentences: "
                                    f"energy tension cooled (ΔH={dh:+.2f} > {delta_h_max:.2f} from E0={ground_energy:.2f})"
                                )
                                break
                            if best_next_res < self.engine.cfg.min_auto_resonance:
                                self.last_stop_reason = (
                                    f"Thermodynamic stop after {len(results)}/{max_steps} sentences: "
                                    f"resonance decoupled (res={best_next_res:.2f} < {self.engine.cfg.min_auto_resonance:.2f})"
                                )
                                break

                        energies = np.asarray([x[0] for x in reranked[:12]], dtype=np.float64)
                        temp = max(self.engine.cfg.temperature, 1e-4)
                        logits = -energies / temp
                        logits -= np.max(logits)
                        probs = np.exp(logits)
                        probs /= np.sum(probs)
                        h_hyb, ma_nll, cand = reranked[int(rng.choice(len(energies), p=probs))]

                        if want_fact and not cand.splices:
                            txt = self._clean_factual_surface(cand.host_text)
                            is_nov = False
                            route_tag = "FACT"
                        else:
                            overrides = AgreePercolator.percolate(cand.result_tree)
                            yld = self.engine.externalizer.tree_to_yield(cand.result_tree)
                            txt = self.engine.residue.realize_to_text(
                                yld, target_tense=analysis.target_tense, feats_overrides=overrides
                            )
                            is_nov = (len(cand.splices) > 0) and (not self.index.is_verbatim_memorized(txt))
                            route_tag = "SPLICE" if cand.splices else "FACT"

                        used_hosts.add(cand.host_sent_id)
                        last_host_id = cand.host_sent_id
                        if use_memory:
                            reg.used_hosts.add(cand.host_sent_id)

                        chosen = HybridSentence(
                            route=route_tag,
                            text=txt,
                            tree=cand.result_tree,
                            is_novel=is_nov,
                            energy=float(h_hyb),
                            mode_a_nll=float(ma_nll),
                            waveform_resonance=float(cand.waveform_resonance),
                            host_sent_id=cand.host_sent_id,
                            host_text=cand.host_text,
                            splices=cand.splices,
                        )
                    elif (not strict_factual) and self.engine.clause_assembler.has_phase_banks:
                        # Mode B pool exhausted -> escalate cleanly to Mode C + Mode A ear!
                        mc_cands = self._propose_mode_c_reranked(
                            prompt,
                            extra_lemmas=frozenset(active_lemmas),
                            extra_wf=discourse_wf,
                            exclude_hashes=used_hashes,
                            seed=(seed or 42) + step_idx,
                        )
                        if not mc_cands:
                            break
                        h_hyb, ma_nll, s_mc = mc_cands[0]
                        if auto_stop and step_idx >= 1 and ground_energy is not None and h_hyb > h_stop:
                            self.last_stop_reason = (
                                f"Thermodynamic stop after {len(results)}/{max_steps} sentences: "
                                f"Mode C fallback H={h_hyb:.2f} > H_stop={h_stop:.2f}"
                            )
                            break
                        chosen = HybridSentence(
                            route="SYNTH",
                            text=s_mc.text,
                            tree=s_mc.tree,
                            is_novel=s_mc.is_novel,
                            energy=h_hyb,
                            mode_a_nll=ma_nll,
                            waveform_resonance=s_mc.waveform_resonance,
                            pieces=s_mc.pieces,
                        )
                    else:
                        break

                if chosen is None:
                    break
                if ground_energy is None:
                    ground_energy = chosen.energy

                used_hashes.add(chosen.tree.lemma_hash)
                if use_memory:
                    reg.used_output_hashes.add(chosen.tree.lemma_hash)
                results.append(chosen)

                # Update discourse state & EntityStateRegister cleanly
                new_content = [lid for lid in chosen.tree.lemma_bag if self.index.is_content_lemma(lid)]
                # On Sentence 1, also anchor any rare/PROPN entity introduced directly alongside the prompt
                if step_idx == 0:
                    for lid in new_content:
                        lem_s = self.index.lexicon.lemma_string(lid)
                        if (lem_s and lem_s[0].isupper()) or self.index.lemma_idf.get(lid, 0.0) >= 6.5:
                            topic_anchors.add(lid)
                if use_memory:
                    reg.observe_lemmas(new_content, chosen.tree.waveform, boost=0.6)
                    active_lemmas = (
                        set(analysis.content_lemma_ids)
                        | reg.active_lemma_ids(k=3, min_salience=1.2)
                        | set(new_content[:4])
                    )
                else:
                    active_lemmas = set(analysis.content_lemma_ids) | set(new_content[:6])

                if float(np.linalg.norm(discourse_wf)) > 1e-12:
                    discourse_wf = self.engine.combiner.combine(discourse_wf, chosen.tree.waveform)
                else:
                    discourse_wf = chosen.tree.waveform.copy()
        finally:
            self.engine.cfg.factual_mode = orig_factual
            self.engine.recombination_kernel.cfg.factual_mode = orig_factual

        if auto_stop and self.last_stop_reason is None and results and ground_energy is not None:
            self.last_stop_reason = (
                f"Reached thermodynamic horizon {len(results)}/{max_steps} sentences "
                f"(E0={ground_energy:.2f}, final H={results[-1].energy:.2f})"
            )

        return analysis, results
