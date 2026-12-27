# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""scripts/run_hopf_demo.py — Pure-CPU Verification & TinyStories Demo for EXARCH Track 1.

Strictly 100% CPU (pure Python + NumPy, zero PyTorch/CUDA imports).
Verifies:
  1. Centered Renyi-2 commutativity, non-associative bracketing separation, and depth-10 stability
  2. Fixed PhaseExternalizer Internal Merge copy deletion (lower copy silenced!)
  3. Tense/number-invariant generalized skeleton hashing (`lemma_hash`)
  4. Hopf contraction coproduct & substitution round-trip (C[□ := T_v] == T)
  5. Pure-CPU indexing of TinyStories Merge trees + 0-parameter spectral wavelet semantic neighbors
  6. Mode A (closed-numeration Gibbs-Boltzmann Merge chain) & Mode B (lemma-generalized Hopf splicing)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

EXARCH_ROOT = Path(__file__).resolve().parent.parent
if str(EXARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(EXARCH_ROOT))

from algebra.wavelets import CorpusWaveletBank, RenyiSemiringCombiner, WaveformGrid
from algebra.workspace import MinimalSearchNavigator, SyntacticObject, Workspace, merge_nodes
from engine.hopf_markov import DerivationConfig
from engine.orchestrator import AlgebraicDerivationEngine
from engine.subtree_index import HopfSubtreeIndex
from interface.externalize import PhaseExternalizer


def run_unit_tests() -> None:
    print("=" * 72)
    print("1. MATHEMATICAL & ARCHITECTURAL UNIT VERIFICATION (PURE CPU)")
    print("=" * 72)
    rng = np.random.default_rng(7)
    grid = WaveformGrid(num_points=64)
    c_cent = RenyiSemiringCombiner(beta=1.0, centered=True)
    c_uncent = RenyiSemiringCombiner(beta=1.0, centered=False)

    # Test 1A: Exact commutativity & non-associativity vs associative Shannon control
    a = rng.normal(0.0, 0.45, size=64)
    b = rng.normal(0.0, 0.45, size=64)
    c = rng.normal(0.0, 0.45, size=64)
    comm_err = float(np.max(np.abs(c_cent.combine(a, b) - c_cent.combine(b, a))))
    sep_ry2 = c_cent.bracketing_separation(a, b, c)
    sh_l = c_cent.shannon_combine(c_cent.shannon_combine(a, b), c)
    sh_r = c_cent.shannon_combine(a, c_cent.shannon_combine(b, c))
    sep_sh = float(np.linalg.norm(sh_l - sh_r))
    assert comm_err == 0.0, f"Commutativity failed: {comm_err}"
    assert sep_ry2 > 0.05, f"Renyi-2 bracketing separation too small: {sep_ry2}"
    assert sep_sh < 1e-12, f"Shannon control not associative: {sep_sh}"

    # Test 1B: Depth-10 smooth-chamber stability (centered vs uncentered)
    cur_c = rng.normal(0.0, 0.45, size=64)
    cur_u = cur_c.copy()
    for _ in range(10):
        leaf_wf = rng.normal(0.0, 0.45, size=64)
        cur_c = c_cent.combine(cur_c, leaf_wf)
        cur_u = c_uncent.combine(cur_u, leaf_wf)
    probe_wf = rng.normal(0.0, 0.45, size=64)
    int_cent = c_cent.interior_fraction(cur_c, probe_wf)
    int_uncent = c_uncent.interior_fraction(cur_u, probe_wf)
    assert int_cent > 0.85, f"Centered depth-10 interior fraction unexpectedly low: {int_cent}"
    print(
        f"  [PASS] Centered Renyi-2: comm_err={comm_err:.2e}, bracketing_sep={sep_ry2:.4f} "
        f"(Shannon={sep_sh:.2e}), depth-10 interior={int_cent:.1%} (uncentered={int_uncent:.1%})"
    )

    # Test 2: Fixed PhaseExternalizer copy deletion under Internal Merge (Flaw #3)
    w_what = SyntacticObject(rng.normal(0, 0.45, 64), lemma_id=1, feats_id=1, lemma="what", upos="PRON", feats="PronType=Int")
    w_see = SyntacticObject(rng.normal(0, 0.45, 64), lemma_id=2, feats_id=2, lemma="see", upos="VERB", feats="Tense=Past")
    w_fox = SyntacticObject(rng.normal(0, 0.45, 64), lemma_id=3, feats_id=3, lemma="fox", upos="NOUN", feats="Number=Sing")
    vp = merge_nodes(w_see, w_what, c_cent, order_bit=1)  # see what
    tp = merge_nodes(vp, w_fox, c_cent, order_bit=0)      # fox see what
    W = Workspace.from_iterable([tp])
    # Move 'what' (path (0, 1)) to top via IM WITH keep_trace_copy=True!
    W_moved = W.apply_internal_merge(0, (0, 1), c_cent, keep_trace_copy=True, order_bit=0)
    ext = PhaseExternalizer(grid, wavelet_bank=None, use_empirical_phase=False)
    yield_lemmas = [lf.lemma for lf in ext.tree_to_yield(W_moved.trees[0])]
    assert yield_lemmas == ["what", "fox", "see"], f"Copy deletion failed, got: {yield_lemmas}"
    print(f"  [PASS] Fixed IM copy deletion: lower copy suppressed -> overt yield = {yield_lemmas}")

    # Test 3: Lemma/tense-generalized skeleton hash invariance
    fox_sg = SyntacticObject(a, lemma_id=10, feats_id=1, lemma="fox", upos="NOUN", feats="Number=Sing")
    fox_pl = SyntacticObject(a, lemma_id=10, feats_id=2, lemma="fox", upos="NOUN", feats="Number=Plur")
    run_past = SyntacticObject(b, lemma_id=20, feats_id=3, lemma="run", upos="VERB", feats="Tense=Past")
    run_pres = SyntacticObject(b, lemma_id=20, feats_id=4, lemma="run", upos="VERB", feats="Tense=Pres")
    t_past_sg = merge_nodes(run_past, fox_sg, c_cent, order_bit=0)
    t_pres_pl = merge_nodes(run_pres, fox_pl, c_cent, order_bit=0)
    assert t_past_sg.content_hash != t_pres_pl.content_hash, "Exact content hashes should differ"
    assert t_past_sg.lemma_hash == t_pres_pl.lemma_hash, "Generalized lemma hashes must match!"
    print(
        f"  [PASS] Tense/number-invariant lemma_hash: 'fox ran' != 'foxes run' (exact), "
        f"but lemma_hash IDENTICAL ({hex(t_past_sg.lemma_hash)[:14]}...)"
    )

    # Test 4: Hopf contraction coproduct + substitution exact round-trip C[□ := T_v] == T
    ctx = MinimalSearchNavigator.quotient_contraction(tp, (0, 1), c_cent)
    restored = MinimalSearchNavigator.substitute(ctx, w_what, c_cent)
    assert restored.content_hash == tp.content_hash, "Substitution hash mismatch!"
    wf_err = float(np.max(np.abs(restored.waveform - tp.waveform)))
    assert wf_err < 1e-12, f"Substitution waveform mismatch: {wf_err}"
    print(f"  [PASS] Hopf Delta^c + substitution round-trip: exact hash match, max_wf_err={wf_err:.2e}")

    # Test 5: Extension 2 HRR Role-Binding invertibility & agent/patient asymmetry
    dog_subj = grid.bind_role(a, "nsubj")
    cat_obj = grid.bind_role(b, "obj")
    cat_subj = grid.bind_role(b, "nsubj")
    dog_obj = grid.bind_role(a, "obj")
    unbind_err = float(np.max(np.abs(grid.unbind_role(dog_subj, "nsubj") - a)))
    norm_err = abs(float(np.linalg.norm(dog_subj)) - float(np.linalg.norm(a)))
    asym = float(np.linalg.norm(c_cent.combine(dog_subj, cat_obj) - c_cent.combine(cat_subj, dog_obj)))
    assert unbind_err < 1e-12 and norm_err < 1e-12 and asym > 0.5
    print(
        f"  [PASS] HRR unitary role binding: unbind_err={unbind_err:.2e}, norm_err={norm_err:.2e}, "
        f"agent/patient asymmetry={asym:.4f}"
    )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="EXARCH Track 1 Pure-CPU Hopf Retrieval & Recombination Demo")
    parser.add_argument(
        "--data",
        type=str,
        default=str(EXARCH_ROOT / "OLD" / "data" / "tinystories" / "train.conllu.zst"),
        help="Path to parsed .conllu or .conllu.zst file",
    )
    parser.add_argument("--max-sentences", type=int, default=0, help="Max sentences to index (0 = ALL sentences)")
    parser.add_argument("--dim", type=int, default=64, help="Haar wavelet grid dimension (power of 2)")
    parser.add_argument("--min-donor-count", type=int, default=0, help="Min donor frequency (0 = auto: 2 for >50k else 1)")
    parser.add_argument("--save-index", type=str, default="", help="Optional path to cache built index (.pkl or .pkl.zst)")
    parser.add_argument("--load-index", type=str, default="", help="Optional cached index path to load")
    parser.add_argument("--prompt", type=str, default="", help="Optional single custom prompt to continue")
    parser.add_argument("--n-sentences", type=int, default=3, help="Sentences per continuation")
    parser.add_argument("--temperature", type=float, default=0.45, help="Gibbs-Boltzmann sampling temperature")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    run_unit_tests()

    # Build or load pure-CPU HopfSubtreeIndex
    t0 = time.perf_counter()
    if args.load_index and Path(args.load_index).exists():
        print(f"Loading cached HopfSubtreeIndex from {args.load_index} ...")
        index = HopfSubtreeIndex.load(args.load_index)
        elapsed = time.perf_counter() - t0
        print(f"  Loaded in {elapsed:.2f}s (0 GPU tensors used)")
    else:
        data_path = Path(args.data)
        if not data_path.exists():
            data_path = EXARCH_ROOT / "OLD" / "data" / "tinystories" / "train_pilot.conllu.zst"
        max_s = args.max_sentences if args.max_sentences > 0 else None
        min_dc = args.min_donor_count if args.min_donor_count > 0 else None
        print(
            f"Indexing {data_path.name} (max_sentences={'ALL' if max_s is None else max_s}, dim={args.dim}) on PURE CPU ...",
            flush=True,
        )
        index = HopfSubtreeIndex.build_from_conllu(
            conllu_path=data_path,
            max_sentences=max_s,
            dim=args.dim,
            beta=1.0,
            centered=True,
            min_donor_count=min_dc,
            seed=args.seed,
            verbose=True,
        )
        elapsed = time.perf_counter() - t0
        print(
            f"  Indexed {len(index.sentences):,} Merge trees | {len(index.lexicon):,} lemmas | "
            f"{len(index.donors):,} unique slot-typed donor subtrees | "
            f"{len(index.donors_by_slot)} slot signatures in {elapsed:.2f}s (PURE CPU)"
        )
        if args.save_index:
            sz = index.save(args.save_index)
            print(f"  Saved index cache -> {args.save_index} ({sz / (1024 * 1024):.1f} MB)")

    # Inspect 0-parameter corpus spectral wavelet semantic neighbors
    print("\n" + "=" * 72)
    print("2. ZERO-PARAMETER SYNTACTIC PPMI SPECTRAL WAVELET NEIGHBORS")
    print("=" * 72)
    for probe_word in ("fox", "princess", "dog", "run", "happy", "forest"):
        lid = index.lexicon.lemma_rank(probe_word)
        if lid == index.lexicon.UNK_LEMMA:
            continue
        nbrs = index.wavelet_bank.nearest_lemmas(lid, top_k=6)
        nbr_str = ", ".join(f"{index.lexicon.lemma_string(i)} ({s:.2f})" for i, s in nbrs)
        print(f"  {probe_word:10s} -> {nbr_str}")

    cfg = DerivationConfig(temperature=args.temperature, seed=args.seed)
    engine = AlgebraicDerivationEngine(index=index, config=cfg)

    # Mode A: Closed-Numeration Gibbs-Boltzmann Hopf Markov Chain
    print("\n" + "=" * 72)
    print("3. MODE A — CLOSED-NUMERATION GIBBS-BOLTZMANN HOPF MARKOV CHAIN (0 NEURAL PARAMS)")
    print("=" * 72)
    numerations = [
        [
            ("the", "DET", "Definite=Def|PronType=Art"),
            ("little", "ADJ", "Degree=Pos"),
            ("fox", "NOUN", "Number=Sing"),
            ("find", "VERB", "Mood=Ind|Tense=Past|VerbForm=Fin"),
            ("a", "DET", "Definite=Ind|PronType=Art"),
            ("blue", "ADJ", "Degree=Pos"),
            ("stone", "NOUN", "Number=Sing"),
            (".", "PUNCT", "_"),
        ],
        [
            ("happy", "ADJ", "Degree=Pos"),
            ("dog", "NOUN", "Number=Sing"),
            ("the", "DET", "Definite=Def|PronType=Art"),
            ("run", "VERB", "Mood=Ind|Tense=Past|VerbForm=Fin"),
            ("fast", "ADV", "_"),
            (".", "PUNCT", "_"),
        ],
    ]
    for idx_n, items in enumerate(numerations, 1):
        text, root, hist = engine.derive_from_numeration(items)
        actions = [h.action_type for h in hist]
        print(f"  Bag {idx_n}: {[it[0] for it in items]}")
        print(f"    -> Output : {text}")
        print(f"    -> Tree   : {root.bracket()}")
        print(f"    -> Steps  : {len(hist)} ({actions})")

    # Mode B: Lemma/Tense-Generalized Subtree Similarity Retrieval & Hopf Coproduct Recombination
    print("\n" + "=" * 72)
    print("4. MODE B — LEMMA-GENERALIZED SUBTREE RETRIEVAL & HOPF COPRODUCT RECOMBINATION")
    print("=" * 72)
    prompts = (
        [args.prompt]
        if args.prompt
        else [
            "Once upon a time, a curious little fox found a glowing blue stone in the woods.",
            "The small dogs are running quickly through the green park.",
            "A brave princess wanted to climb the tall mountain with her friend.",
            "Tim was eating sweet red apples near the quiet river.",
        ]
    )

    total_gen = 0
    total_novel = 0
    for p_idx, prompt in enumerate(prompts, 1):
        t_q = time.perf_counter()
        analysis, sents = engine.generate_continuation(prompt, n_sentences=args.n_sentences, seed=args.seed + p_idx)
        dt_ms = (time.perf_counter() - t_q) * 1000.0
        content_names = sorted(index.lexicon.lemma_string(lid) for lid in analysis.content_lemma_ids)
        print(f"\n--- Prompt {p_idx} ({dt_ms:.1f} ms CPU) ---")
        print(f"  Prompt        : {prompt}")
        print(f"  Gen. Lemmas   : {content_names}  (detected tense: {analysis.target_tense})")
        print(f"  Continuation  : {' '.join(s.text for s in sents)}")
        for j, s in enumerate(sents, 1):
            total_gen += 1
            if s.is_novel:
                total_novel += 1
            nov_tag = "NOVEL" if s.is_novel else "VERBATIM"
            print(f"    [{j}] ({nov_tag} | H={s.energy:.2f} | gen_sim={s.prompt_similarity_count} | res={s.waveform_resonance:.2f}) {s.text}")
            print(f"        Host[{s.host_sent_id}]: {s.host_text}")
            for sp in s.splices:
                print(
                    f"        Hopf Cut {sp.slot_sig}: '{sp.cut_text}'  ==>  Donor[{sp.donor_sent_id}] '{sp.donor_text}' "
                    f"(prompt_sim={sp.n_prompt_similarities}, slot_res={sp.waveform_resonance:.2f})"
                )
            print(f"        Tree: {s.tree.bracket()}")

    print("\n" + "=" * 72)
    print(f"SUMMARY: {total_novel}/{total_gen} generated sentences strictly NOVEL (0% verbatim copy where novel).")
    print("ALL_EXARCH_TRACK1_CPU_TESTS_OK")
    print("=" * 72)


if __name__ == "__main__":
    main()
