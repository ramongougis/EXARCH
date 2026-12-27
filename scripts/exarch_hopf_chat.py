# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""scripts/exarch_hopf_chat.py — Interactive Pure-CPU CLI for EXARCH Track 1 (0 Neural Parameters).

Loads a cached .pkl.zst HopfSubtreeIndex (e.g. all 438,001 TinyStories Merge trees) in ~1-3s on CPU
and generates prompt-conditioned continuations via lemma/tense-generalized subtree similarity
retrieval and Hopf coproduct splicing C[□ := T_w].
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

EXARCH_ROOT = Path(__file__).resolve().parent.parent
if str(EXARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(EXARCH_ROOT))

from engine.hopf_markov import DerivationConfig
from engine.orchestrator import AlgebraicDerivationEngine
from engine.subtree_index import HopfSubtreeIndex


def run_prompt(engine: AlgebraicDerivationEngine, prompt: str, n_sentences: int, show_trees: bool, show_prov: bool, seed: int) -> None:
    t0 = time.perf_counter()
    analysis, sents = engine.generate_continuation(prompt, n_sentences=n_sentences, seed=seed)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    lemmas = sorted(engine.index.lexicon.lemma_string(lid) for lid in analysis.content_lemma_ids)
    print(f"\n[EXARCH 0-param CPU | {dt_ms:.1f} ms | tense={analysis.target_tense} | lemmas={lemmas}]")
    print("  " + " ".join(s.text for s in sents))
    if show_prov or show_trees:
        for i, s in enumerate(sents, 1):
            tag = "NOVEL" if s.is_novel else "VERBATIM"
            print(f"  [{i}] ({tag} | H={s.energy:.2f} | sim={s.prompt_similarity_count} | res={s.waveform_resonance:.2f}) {s.text}")
            if show_prov:
                print(f"      Host[{s.host_sent_id}]: {s.host_text}")
                for sp in s.splices:
                    print(f"      Cut {sp.slot_sig}: '{sp.cut_text}' -> Donor[{sp.donor_sent_id}] '{sp.donor_text}' (res={sp.waveform_resonance:.2f})")
            if show_trees:
                print(f"      Tree: {s.tree.bracket()}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Pure-CPU EXARCH Hopf-Algebra Chat")
    parser.add_argument(
        "--index",
        type=str,
        default=str(EXARCH_ROOT / "artifacts" / "ts_full_438k_hopf.pkl.zst"),
        help="Path to cached .pkl or .pkl.zst HopfSubtreeIndex",
    )
    parser.add_argument("--prompt", type=str, default="", help="One-shot prompt (omit for interactive REPL)")
    parser.add_argument("--n-sentences", type=int, default=3, help="Sentences per continuation")
    parser.add_argument("--temperature", type=float, default=0.45, help="Gibbs-Boltzmann temperature")
    parser.add_argument("--trees", action="store_true", help="Show bracketed Merge trees")
    parser.add_argument("--provenance", action="store_true", help="Show Hopf cut & donor provenance")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    idx_path = Path(args.index)
    if not idx_path.exists():
        fallback = EXARCH_ROOT / "artifacts" / "ts_12k_hopf.pkl.zst"
        if fallback.exists():
            idx_path = fallback
        else:
            raise FileNotFoundError(
                f"Index not found at {idx_path}. Build it first with:\n"
                f"  python scripts/run_hopf_demo.py --save-index \"{idx_path}\""
            )

    t0 = time.perf_counter()
    print(f"Loading EXARCH HopfSubtreeIndex from {idx_path} ...")
    index = HopfSubtreeIndex.load(idx_path)
    print(
        f"Ready in {time.perf_counter() - t0:.2f}s | {len(index.sentences):,} Merge trees | "
        f"{len(index.donors):,} slot-typed donor subtrees | 0 neural params (PURE CPU)"
    )

    cfg = DerivationConfig(temperature=args.temperature, seed=args.seed)
    engine = AlgebraicDerivationEngine(index=index, config=cfg)

    if args.prompt:
        run_prompt(engine, args.prompt, args.n_sentences, args.trees, args.provenance, args.seed)
        return

    print("Type a story prompt and press Enter (or 'quit' to exit).")
    turn = 0
    while True:
        try:
            prompt = input("\nPrompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not prompt or prompt.lower() in ("quit", "exit", "q"):
            break
        turn += 1
        run_prompt(engine, prompt, args.n_sentences, args.trees, args.provenance, args.seed + turn)


if __name__ == "__main__":
    main()
