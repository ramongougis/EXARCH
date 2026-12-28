# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""engine/federated.py — Upgrade #3: Federated Multi-Corpus Hopf Engine (0 Neural Parameters).

Loads multiple domain .pkl.zst HopfSubtreeIndex shards (e.g. WikiText-103 + TinyStories)
and dynamically routes each prompt to the highest-resonance domain shard based on generalized
IDF content coverage + Wh-Question intent + Entity-State Register continuity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from engine.clause_assembler import AssembledSentence
from engine.hybrid import HybridSentence
from engine.hopf_markov import DerivationConfig
from engine.orchestrator import AlgebraicDerivationEngine, GeneratedSentence
from engine.subtree_index import HopfSubtreeIndex, PromptAnalysis


@dataclass
class ShardEntry:
    name: str
    engine: AlgebraicDerivationEngine


class FederatedHopfEngine:
    """Multi-shard zero-parameter router over multiple domain HopfSubtreeIndex archives."""

    def __init__(self, shards: Sequence[ShardEntry]):
        if not shards:
            raise ValueError("FederatedHopfEngine requires at least one shard")
        self.shards: List[ShardEntry] = list(shards)
        self.last_shard_name: str = self.shards[0].name

    @classmethod
    def from_paths(
        cls,
        paths: Sequence[str | Path],
        temperature: float = 0.45,
        seed: int = 42,
    ) -> "FederatedHopfEngine":
        entries: List[ShardEntry] = []
        for p in paths:
            pp = Path(p)
            idx = HopfSubtreeIndex.load(pp)
            cfg = DerivationConfig(temperature=temperature, seed=seed)
            eng = AlgebraicDerivationEngine(index=idx, config=cfg)
            entries.append(ShardEntry(name=pp.stem, engine=eng))
        return cls(entries)

    def set_temperature(self, temp: float) -> None:
        for sh in self.shards:
            sh.engine.cfg.temperature = temp
            sh.engine.recombination_kernel.cfg.temperature = temp
            sh.engine.clause_assembler.cfg.temperature = temp

    def set_factual_mode(self, enabled: bool) -> None:
        for sh in self.shards:
            sh.engine.cfg.factual_mode = bool(enabled)
            sh.engine.recombination_kernel.cfg.factual_mode = bool(enabled)

    def set_auto_stop(self, enabled: bool, ceiling: Optional[float] = None, delta: Optional[float] = None) -> None:
        for sh in self.shards:
            for c in (sh.engine.cfg, sh.engine.recombination_kernel.cfg, sh.engine.clause_assembler.cfg):
                c.auto_stop = bool(enabled)
                if ceiling is not None:
                    c.stop_energy_ceiling = float(ceiling)
                if delta is not None:
                    c.stop_energy_delta = float(delta)

    def reset(self) -> None:
        for sh in self.shards:
            sh.engine.entity_register.reset()

    def _score_shard(self, sh: ShardEntry, prompt: str) -> float:
        idx = sh.engine.index
        ana = idx.analyze_prompt(prompt)
        if not ana.content_lemma_ids:
            return 1.0 if sh.name == self.last_shard_name else 0.0
        # Score by actual corpus familiarity & multi-lemma co-occurrence density (avoids raw-IDF inversion
        # where a rare word like 'fox' in Wikipedia outscores TinyStories where 'fox' actually lives!)
        hits = idx.retrieve_similar_sentences(
            ana.content_lemma_ids,
            ana.waveform,
            top_k=5,
            prefer_followups=False,
            question_intent=ana.question_intent,
        )
        if not hits:
            return 0.0
        # Top-3 hit overlap fraction (n_shared / n_query_lemmas) + waveform cosine + match breadth
        n_q = max(1, len(ana.content_lemma_ids))
        top_overlap = sum((h[1] / n_q) + 0.5 * h[2] + 0.4 * max(0.0, h[3]) for h in hits[:3]) / min(3, len(hits))
        # Reward shards that have rich postings for the prompt's content lemmas
        import math
        postings_depth = sum(math.log1p(len(idx.lemma_to_sents.get(lid, ()))) for lid in ana.content_lemma_ids) / n_q
        q_bonus = 0.6 if (ana.question_intent in ("WHAT_IS", "WHERE", "WHO", "WHY", "WHEN") and len(idx.lexicon) > 20000) else 0.0
        return 3.0 * top_overlap + 0.25 * postings_depth + q_bonus

    def route(self, prompt: str) -> ShardEntry:
        if len(self.shards) == 1:
            return self.shards[0]
        scored = [(self._score_shard(sh, prompt), sh) for sh in self.shards]
        scored.sort(key=lambda x: -x[0])
        best = scored[0][1]
        self.last_shard_name = best.name
        return best

    def generate_continuation(
        self,
        prompt: str,
        n_sentences: int = 3,
        seed: Optional[int] = None,
        use_memory: bool = True,
    ) -> Tuple[str, PromptAnalysis, List[GeneratedSentence]]:
        chosen = self.route(prompt)
        analysis, sents = chosen.engine.generate_continuation(
            prompt, n_sentences=n_sentences, seed=seed, use_memory=use_memory
        )
        return chosen.name, analysis, sents

    def synthesize_clauses(
        self,
        prompt: str,
        n_sentences: int = 3,
        seed: Optional[int] = None,
        use_memory: bool = True,
    ) -> Tuple[str, PromptAnalysis, List[AssembledSentence]]:
        """Mode C: Route to best phase-equipped shard and synthesize brand-new clauses from scratch."""
        phase_shards = [sh for sh in self.shards if sh.engine.clause_assembler.has_phase_banks]
        if not phase_shards:
            chosen = self.route(prompt)
        elif len(phase_shards) == 1:
            chosen = phase_shards[0]
        else:
            scored = [(self._score_shard(sh, prompt), sh) for sh in phase_shards]
            scored.sort(key=lambda x: -x[0])
            chosen = scored[0][1]
            self.last_shard_name = chosen.name
        analysis, sents = chosen.engine.synthesize_clauses(
            prompt, n_sentences=n_sentences, seed=seed, use_memory=use_memory
        )
        return chosen.name, analysis, sents

    def generate_hybrid(
        self,
        prompt: str,
        n_sentences: int = 3,
        seed: Optional[int] = None,
        use_memory: bool = True,
    ) -> Tuple[str, PromptAnalysis, List[HybridSentence]]:
        """Hybrid Mode: Route to best shard and run Mode A ear + /factual + Mode B + Mode C cognitive loop."""
        chosen = self.route(prompt)
        analysis, sents = chosen.engine.generate_hybrid(
            prompt, n_sentences=n_sentences, seed=seed, use_memory=use_memory
        )
        return chosen.name, analysis, sents
