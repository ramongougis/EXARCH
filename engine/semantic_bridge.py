# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""engine/semantic_bridge.py — Lightweight Zero-Parameter Semantic & Synonym Bridge for EXARCH.

Resolves out-of-vocabulary (OOV) and ultra-rare prompt words into in-index corpus lemmas using:
  1. Productive English derivational/morphological stripping (e.g. un-/re-/-ist/-ful/-ous/-ly)
  2. Built-in curated zero-dependency synonym/hypernym map (+ optional NLTK WordNet if installed)
  3. Corpus-derived spectral SVD nearest-neighbor fallback over `CorpusWaveletBank.lemma_waveforms`

Zero neural parameters, zero GPU, <1 ms per prompt, and 100% auditable provenance.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


# Curated zero-dependency conceptual synonym & hypernym bridge (literary, scientific, conversational)
_CURATED_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    # Literary / fantasy / fable
    "intrepid": ("brave", "bold", "fearless"),
    "valiant": ("brave", "hero", "knight"),
    "gallant": ("brave", "knight", "noble"),
    "courageous": ("brave", "bold"),
    "whimsical": ("playful", "magical", "funny", "strange"),
    "fanciful": ("magical", "imaginative", "strange"),
    "wayfarer": ("traveler", "wanderer", "visitor"),
    "wayfarers": ("traveler", "wanderer", "visitor"),
    "sovereign": ("king", "queen", "ruler", "emperor"),
    "monarch": ("king", "queen", "ruler"),
    "benevolent": ("kind", "gentle", "good", "generous"),
    "magnanimous": ("kind", "generous", "noble"),
    "remorseful": ("sorry", "sad", "guilty"),
    "contrite": ("sorry", "guilty"),
    "insurgent": ("rebel", "fighter", "soldier"),
    "rebellious": ("rebel", "wild"),
    "pardon": ("forgive", "free", "spare"),
    "pardoned": ("forgive", "free", "spare"),
    "elixir": ("potion", "drink", "medicine", "tea"),
    "chamomile": ("tea", "herb", "flower", "plant"),
    "brewed": ("make", "cook", "boil", "prepare"),
    "brew": ("make", "cook", "drink"),
    "weary": ("tired", "exhausted", "sleepy"),
    "dawn": ("morning", "sunrise", "day"),
    "dusk": ("evening", "night", "sunset"),
    "twilight": ("evening", "night"),
    "citadel": ("castle", "fortress", "tower"),
    "fortress": ("castle", "wall", "tower"),
    "serpent": ("snake", "dragon"),
    "wyrm": ("dragon", "monster"),
    "steed": ("horse", "animal"),
    "canine": ("dog", "wolf"),
    "feline": ("cat", "lion"),
    "vulpine": ("fox",),
    "avian": ("bird",),
    "slumber": ("sleep", "rest"),
    "behold": ("see", "look", "watch"),
    "venture": ("travel", "go", "explore"),
    "quest": ("journey", "adventure", "search"),
    # Science / nature / tech
    "paleontologist": ("scientist", "researcher", "fossil", "dinosaur"),
    "archaeologist": ("scientist", "historian", "ancient"),
    "astronomer": ("scientist", "star", "planet", "space"),
    "physicist": ("scientist", "physics", "quantum"),
    "biologist": ("scientist", "animal", "plant", "life"),
    "unearth": ("find", "discover", "dig"),
    "unearthed": ("find", "discover", "dig"),
    "excavate": ("dig", "find", "discover"),
    "colossal": ("giant", "huge", "large", "massive"),
    "enormous": ("huge", "giant", "big", "large"),
    "gigantic": ("giant", "huge", "big"),
    "immense": ("huge", "large", "great"),
    "miniature": ("small", "tiny", "little"),
    "diminutive": ("small", "tiny", "little"),
    "arid": ("dry", "desert", "hot"),
    "parched": ("dry", "thirsty", "hot"),
    "canyon": ("valley", "gorge", "cliff", "river"),
    "ravine": ("valley", "canyon", "cliff"),
    "fossil": ("bone", "dinosaur", "rock", "ancient"),
    "fossils": ("bone", "dinosaur", "rock", "ancient"),
    "automaton": ("robot", "machine", "device"),
    "android": ("robot", "machine"),
    "cybernetic": ("robot", "computer", "machine"),
    "laptop": ("computer", "machine", "screen"),
    "microchip": ("computer", "chip", "electronic"),
    "algorithm": ("program", "computer", "method", "code"),
    "cosmos": ("universe", "space", "star", "planet"),
    "celestial": ("star", "planet", "sky", "space"),
    "lunar": ("moon", "space"),
    "solar": ("sun", "star", "light"),
    "martian": ("mars", "planet", "space"),
    "volcanic": ("volcano", "lava", "eruption", "rock"),
    "magma": ("lava", "volcano", "rock"),
    "igneous": ("rock", "volcano", "mineral"),
    "entanglement": ("quantum", "physics", "particle"),
    # Music / arts / society / dialogue
    "saxophonist": ("musician", "jazz", "player", "music"),
    "violinist": ("musician", "violin", "player", "music"),
    "pianist": ("musician", "piano", "player", "music"),
    "virtuoso": ("musician", "artist", "master"),
    "melody": ("music", "song", "tune"),
    "symphony": ("music", "orchestra", "song"),
    "philosopher": ("thinker", "writer", "philosophy", "scholar"),
    "debate": ("discuss", "argue", "talk", "question"),
    "octopus": ("animal", "sea", "ocean", "fish"),
    "cephalopod": ("octopus", "squid", "sea"),
    "maritime": ("sea", "ocean", "ship"),
    "nautical": ("sea", "ship", "ocean"),
    "nutritious": ("healthy", "food", "good"),
    "cuisine": ("food", "meal", "cook", "dish"),
    "beverage": ("drink", "water", "tea"),
    "declining": ("refuse", "decline", "cancel", "polite"),
    "courteous": ("polite", "kind", "friendly"),
    "gratitude": ("thank", "thanks", "grateful"),
    "anxious": ("nervous", "worried", "stress"),
    "overwhelmed": ("stress", "tired", "worried"),
    "resilient": ("strong", "brave", "tough"),
    "productivity": ("work", "focus", "habit", "time"),
}

# Try optional NLTK WordNet without failing if unavailable
try:
    from nltk.corpus import wordnet as _wn  # type: ignore
    # Quick probe to make sure wordnet data is downloaded
    _wn.synsets("dog")
    _HAS_WORDNET = True
except Exception:
    _wn = None
    _HAS_WORDNET = False


class SemanticSynonymBridge:
    """Zero-parameter semantic/synonym + spectral SVD nearest-neighbor bridge for a HopfSubtreeIndex."""

    def __init__(self, index):
        self.index = index
        self._unit_wf: Optional[np.ndarray] = None
        self._active_limit: int = min(len(index.lexicon), 8192)

    def _ensure_unit_waveforms(self) -> np.ndarray:
        if self._unit_wf is None:
            w = self.index.wavelet_bank.lemma_waveforms[: self._active_limit].astype(np.float32)
            norms = np.linalg.norm(w, axis=1, keepdims=True)
            self._unit_wf = w / np.maximum(norms, np.float32(1e-12))
        return self._unit_wf

    def _wordnet_candidates(self, word: str, max_cands: int = 8) -> List[str]:
        if not _HAS_WORDNET or _wn is None:
            return []
        out: List[str] = []
        seen = {word}
        for syn in _wn.synsets(word)[:3]:
            for lem in syn.lemmas():
                name = lem.name().lower().replace("_", " ")
                if " " not in name and name not in seen:
                    seen.add(name)
                    out.append(name)
                    if len(out) >= max_cands:
                        return out
            for hyp in syn.hypernyms()[:2]:
                for lem in hyp.lemmas()[:2]:
                    name = lem.name().lower().replace("_", " ")
                    if " " not in name and name not in seen:
                        seen.add(name)
                        out.append(name)
                        if len(out) >= max_cands:
                            return out
        return out

    @staticmethod
    def _derivational_stems(word: str) -> List[str]:
        """Pure-Python productive English derivational fallback stems."""
        cands: List[str] = []
        w = word.lower()
        for pref in ("un", "re", "dis", "non", "pre", "over", "under"):
            if w.startswith(pref) and len(w) > len(pref) + 3:
                cands.append(w[len(pref):])
        for suf, repls in (
            ("ologist", ("ology",)),
            ("ist", ("", "y", "e")),
            ("ful", ("",)),
            ("less", ("",)),
            ("ness", ("", "y")),
            ("ment", ("", "e")),
            ("tion", ("te", "t")),
            ("ous", ("", "e", "y")),
            ("ive", ("", "e")),
            ("able", ("", "e")),
            ("ly", ("", "e", "y")),
            ("er", ("", "e")),
            ("or", ("", "e")),
        ):
            if w.endswith(suf) and len(w) > len(suf) + 3:
                stem = w[: -len(suf)]
                for r in repls:
                    cands.append(stem + r)
        return cands

    def resolve_oov_or_rare(
        self,
        raw_token: str,
        lemma: str,
        min_df: int = 3,
        max_bridges: int = 2,
    ) -> List[Tuple[int, str, str]]:
        """Map an OOV or ultra-rare word to up to `max_bridges` in-index `(lid, lemma_str, via)` tuples."""
        idx = self.index
        lex = idx.lexicon
        w_low = raw_token.lower()
        l_low = lemma.lower()

        cand_words: List[Tuple[str, str]] = []
        seen_w = {w_low, l_low}

        # 1. Curated zero-dependency conceptual synonyms / hypernyms
        for key in (w_low, l_low):
            for syn in _CURATED_SYNONYMS.get(key, ()):
                if syn not in seen_w:
                    seen_w.add(syn)
                    cand_words.append((syn, "syn"))

        # 2. Optional WordNet synsets / hypernyms
        for syn in self._wordnet_candidates(l_low):
            if syn not in seen_w:
                seen_w.add(syn)
                cand_words.append((syn, "wn"))

        # 3. Productive derivational morphology fallback
        for stem in self._derivational_stems(w_low):
            if stem not in seen_w:
                seen_w.add(stem)
                cand_words.append((stem, "morph"))

        resolved: List[Tuple[int, str, str, int]] = []  # (lid, lemma_str, via, df)
        seen_lids = set()
        for cw, via in cand_words:
            lid = lex.lemma_rank(cw)
            if lid == lex.UNK_LEMMA or lid in seen_lids or not idx.is_content_lemma(lid):
                continue
            postings = idx.lemma_to_sents.get(lid)
            df = len(postings) if postings is not None else 0
            if df >= min_df:
                seen_lids.add(lid)
                resolved.append((lid, lex.lemma_string(lid), via, df))

        # Prefer curated synonyms first, then higher corpus grounding (df)
        via_rank = {"syn": 0, "wn": 1, "morph": 2, "svd": 3}
        resolved.sort(key=lambda x: (via_rank.get(x[2], 9), -x[3]))
        out = [(lid, ls, via) for lid, ls, via, _ in resolved[:max_bridges]]

        # 4. Spectral SVD nearest-neighbor fallback if the word IS in the active wavelet vocab (rare in-vocab)
        if len(out) < max_bridges:
            orig_lid = lex.lemma_rank(l_low)
            if 0 < orig_lid < self._active_limit:
                u = self._ensure_unit_waveforms()
                q = u[orig_lid]
                sims = u @ q
                top_idx = np.argpartition(-sims, min(12, len(sims) - 1))[:12]
                top_sorted = sorted(top_idx, key=lambda j: -float(sims[int(j)]))
                for j_np in top_sorted:
                    j = int(j_np)
                    if j == orig_lid or j in seen_lids or float(sims[j]) < 0.62:
                        continue
                    if not idx.is_content_lemma(j):
                        continue
                    postings = idx.lemma_to_sents.get(j)
                    df = len(postings) if postings is not None else 0
                    if df >= max(min_df, 5):
                        seen_lids.add(j)
                        out.append((j, lex.lemma_string(j), "svd"))
                        if len(out) >= max_bridges:
                            break

        return out
