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

    @staticmethod
    def _shard_doc_freq(idx: HopfSubtreeIndex, token: str) -> int:
        """Return document frequency of a raw prompt token (via exact/lowercased/fallback lemma) in a shard."""
        best = 0
        cands = [token, token.lower()]
        if hasattr(idx, "_fallback_lemmatize"):
            lem, _, _ = idx._fallback_lemmatize(token.lower())
            if lem and lem not in cands:
                cands.append(lem)
        for cand in cands:
            lid = idx.lexicon.lemma_rank(cand)
            if lid != idx.lexicon.UNK_LEMMA:
                df = len(idx.lemma_to_sents.get(lid, ()))
                if df > best:
                    best = df
        return best

    def _score_shards(self, prompt: str) -> List[Tuple[float, ShardEntry]]:
        """Size-invariant Cross-Shard Log-Likelihood Domain Lift + Multi-Lemma Co-Occurrence Router.

        Avoids the inverted-IDF trap where a rare word in an unrelated large corpus (e.g. 'shiny' or
        'fox' in Wikipedia) outscores the corpus where that domain is native (TinyStories), and keeps
        conversational cues ('hi', 'you', 'explain', 'help') so dialogue shards win chat prompts.
        """
        import math
        import re

        all_tokens = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]*", prompt) if len(w) >= 2]
        content_stop = {
            "the", "and", "for", "with", "that", "this", "from", "about", "what", "when",
            "where", "who", "why", "how", "tell", "more", "into", "over", "under", "across",
            "was", "were", "are", "is", "has", "have", "had", "can", "will", "did", "does",
            "you", "your", "me", "my", "our", "their", "they", "his", "her", "its", "of", "in", "on", "to", "at",
        }
        raw_content = [w for w in all_tokens if w.lower() not in content_stop]
        # Proper-noun candidates: capitalized tokens not solely at sentence start
        propn_tokens = [w for i, w in enumerate(all_tokens) if w[0].isupper() and (i > 0 or w.lower() not in content_stop)]

        # 1. Cross-shard empirical document probability P(w | shard) for every prompt word (smoothed)
        #    Note: keeps conversational/style cues ('hi', 'you', 'explain', 'once', 'upon')!
        style_stop = {"the", "and", "of", "in", "to", "is", "was", "for", "with", "that", "this", "on", "at", "by", "from", "as"}
        llr_tokens = [w for w in all_tokens if w.lower() not in style_stop] or all_tokens
        eps = 1e-6
        shard_probs: List[List[float]] = []
        for sh in self.shards:
            idx = sh.engine.index
            n_sents = max(1, len(idx.sentences))
            probs = [(self._shard_doc_freq(idx, w) + 0.25) / (n_sents + 250.0) for w in llr_tokens]
            shard_probs.append(probs)

        mean_probs = [
            max(eps, sum(shard_probs[k][j] for k in range(len(self.shards))) / len(self.shards))
            for j in range(len(llr_tokens))
        ]

        scored: List[Tuple[float, ShardEntry]] = []
        n_raw = max(1, len(raw_content))
        for k, sh in enumerate(self.shards):
            idx = sh.engine.index
            ana = idx.analyze_prompt(prompt)

            # Domain Log-Likelihood Lift (clamped per word so one ultra-rare token cannot hijack alone)
            if llr_tokens:
                llr = sum(
                    max(-3.0, min(3.0, math.log(max(eps, shard_probs[k][j]) / mean_probs[j])))
                    for j in range(len(llr_tokens))
                ) / len(llr_tokens)
            else:
                llr = 0.0

            if not ana.content_lemma_ids:
                base = 1.0 if sh.name == self.last_shard_name else 0.0
                scored.append((base + 1.5 * llr, sh))
                continue

            matched_raw_frac = min(1.0, len(ana.content_lemma_ids) / n_raw)

            # Exact capitalized entity coverage (helps encyclopedic shards win proper-noun QA cleanly)
            propn_hits = 0
            for pw in propn_tokens:
                if self._shard_doc_freq(idx, pw) > 0:
                    # Only count capitalized entities actually present as proper/rare terms (not generic first word)
                    if pw[0].isupper() and (pw != all_tokens[0] or pw.lower() not in {"hi", "hello", "once", "explain", "can", "please"}):
                        propn_hits += 1

            hits = idx.retrieve_similar_sentences(
                ana.content_lemma_ids,
                ana.waveform,
                top_k=5,
                prefer_followups=False,
                question_intent=ana.question_intent,
            )
            if not hits:
                scored.append((0.5 * llr, sh))
                continue

            n_q = max(1, len(ana.content_lemma_ids))
            # Multi-lemma co-occurrence in top retrieved trees (rewards shards where prompt concepts actually co-occur!)
            top_overlap = sum((h[1] / n_q) + 0.45 * h[2] + 0.35 * max(0.0, h[3]) for h in hits[:3]) / min(3, len(hits))
            best_exact_frac = hits[0][1] / n_q

            score = (
                3.2 * matched_raw_frac
                + 2.8 * llr
                + 1.6 * propn_hits
                + 2.6 * top_overlap
                + 1.8 * best_exact_frac
            )
            scored.append((score, sh))

        scored.sort(key=lambda x: -x[0])
        return scored

    def route(self, prompt: str) -> ShardEntry:
        if len(self.shards) == 1:
            return self.shards[0]
        scored = self._score_shards(prompt)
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
            phase_names = {sh.name for sh in phase_shards}
            scored = [(sc, sh) for sc, sh in self._score_shards(prompt) if sh.name in phase_names]
            chosen = scored[0][1] if scored else phase_shards[0]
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
