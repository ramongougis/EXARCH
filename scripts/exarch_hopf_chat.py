# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""scripts/exarch_hopf_chat.py — Interactive Pure-CPU CLI for EXARCH Track 1 (0 Neural Parameters).

Features:
  - Loads cached 406K TinyStories (or WikiText-103) .pkl.zst HopfSubtreeIndex in ~4-6s on CPU
  - Persistent Multi-Turn Algebraic Entity-State Register (Extension 4) by default
  - Post-Splice Agree Feature Percolation + Tense Harmonization
  - Live REPL commands: /entities, /reset, /temp <T>, /modeA <word1 word2 ...>, /quit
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


def run_prompt(
    engine: AlgebraicDerivationEngine,
    prompt: str,
    n_sentences: int,
    show_trees: bool,
    show_prov: bool,
    seed: int,
    use_memory: bool,
) -> None:
    t0 = time.perf_counter()
    analysis, sents = engine.generate_continuation(prompt, n_sentences=n_sentences, seed=seed, use_memory=use_memory)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    lemmas = sorted(engine.index.lexicon.lemma_string(lid) for lid in analysis.content_lemma_ids)
    ent_str = ""
    if use_memory:
        top_e = engine.entity_register.top_entities(4)
        if top_e:
            ent_str = " | entities=" + ",".join(f"{e.name}({e.salience:.1f})" for e in top_e)
    print(f"\n[EXARCH 0-param CPU | {dt_ms:.1f} ms | tense={analysis.target_tense or 'Auto'} | lemmas={lemmas}{ent_str}]")
    print("  " + " ".join(s.text for s in sents))
    if show_prov or show_trees:
        for i, s in enumerate(sents, 1):
            tag = "NOVEL" if s.is_novel else "VERBATIM"
            print(f"  [{i}] ({tag} | H={s.energy:.2f} | sim={s.prompt_similarity_count} | res={s.waveform_resonance:.2f}) {s.text}")
            if show_prov:
                print(f"      Host[{s.host_sent_id}]: {s.host_text}")
                for sp in s.splices:
                    print(
                        f"      Cut {sp.slot_sig}: '{sp.cut_text}' -> Donor[{sp.donor_sent_id}] "
                        f"'{sp.donor_text}' (res={sp.waveform_resonance:.2f})"
                    )
            if show_trees:
                print(f"      Tree: {s.tree.bracket()}")
    print()


def run_mode_a_words(engine: AlgebraicDerivationEngine, raw_words: str) -> None:
    """Derive a sentence from a bag of words using Mode A Beam Search + Phase Spell-Out."""
    words = raw_words.strip().split()
    if not words:
        print("  Usage: /modeA the little fox found a blue stone .")
        return
    items = []
    for w in words:
        lem, upos, feats = engine.index._fallback_lemmatize(w.lower())
        items.append((lem, upos, feats))
    if items[-1][1] != "PUNCT":
        items.append((".", "PUNCT", "_"))
    t0 = time.perf_counter()
    text, root, hist = engine.derive_from_numeration(items, use_beam=True, beam_width=12)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[Mode A Beam-12 | {dt_ms:.1f} ms | steps={len(hist)}]")
    print(f"  Output: {text}")
    print(f"  Tree  : {root.bracket()}\n")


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
    parser.add_argument("--no-memory", action="store_true", help="Disable multi-turn Entity-State Register")
    parser.add_argument("--trees", action="store_true", help="Show bracketed Merge trees")
    parser.add_argument("--provenance", action="store_true", help="Show Hopf cut & donor provenance")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    idx_path = Path(args.index)
    if not idx_path.exists():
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
    use_memory = not args.no_memory

    if args.prompt:
        run_prompt(engine, args.prompt, args.n_sentences, args.trees, args.provenance, args.seed, use_memory=False)
        return

    print("Commands: /entities, /reset, /temp <T>, /modeA <shuffled words>, /quit")
    turn = 0
    while True:
        try:
            prompt = input("\nPrompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not prompt or prompt.lower() in ("quit", "exit", "q", "/quit"):
            break
        if prompt == "/reset":
            engine.entity_register.reset()
            print("  [Entity-State Register cleared]")
            continue
        if prompt == "/entities":
            ents = engine.entity_register.top_entities(8)
            if not ents:
                print("  [No active entities yet]")
            else:
                for e in ents:
                    print(f"  - {e.name:14s} | salience={e.salience:.2f} | gender={e.gender} | turns={e.turns_seen}")
            continue
        if prompt.startswith("/temp "):
            try:
                new_t = float(prompt.split(None, 1)[1])
                engine.cfg.temperature = new_t
                engine.recombination_kernel.cfg.temperature = new_t
                print(f"  [Temperature set to {new_t:.2f}]")
            except ValueError:
                print("  Usage: /temp 0.6")
            continue
        if prompt.startswith("/modeA "):
            run_mode_a_words(engine, prompt.split(None, 1)[1])
            continue

        turn += 1
        run_prompt(engine, prompt, args.n_sentences, args.trees, args.provenance, args.seed + turn, use_memory=use_memory)


if __name__ == "__main__":
    main()
