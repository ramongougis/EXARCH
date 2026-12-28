# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""scripts/exarch_hopf_chat.py — Interactive Pure-CPU CLI for EXARCH (0 Neural Parameters).

Supports single OR comma-separated multi-corpus federated .pkl.zst shards, plus:
  - Mode B (default): Hopf Coproduct Recombination C[□ := T_w]
  - Mode C (`/modeC`): Phase-Level Constructive Clause Assembly (synthesizes brand-new clauses from 3-5 trees!)
  - `/factual`: Zero-hallucination PROPN/date/number lock for factual QA
  - `/modeA <words>`: Closed-numeration Beam-12 Merge derivation
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

EXARCH_ROOT = Path(__file__).resolve().parent.parent
if str(EXARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(EXARCH_ROOT))

from engine.federated import FederatedHopfEngine


def run_mode_b(
    fed: FederatedHopfEngine,
    prompt: str,
    n_sentences: int,
    show_trees: bool,
    show_prov: bool,
    seed: int,
    use_memory: bool,
) -> None:
    t0 = time.perf_counter()
    shard_name, analysis, sents = fed.generate_continuation(
        prompt, n_sentences=n_sentences, seed=seed, use_memory=use_memory
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    active_eng = next(sh.engine for sh in fed.shards if sh.name == shard_name)
    lemmas = sorted(active_eng.index.lexicon.lemma_string(lid) for lid in analysis.content_lemma_ids)
    ent_str = ""
    mem_str = ""
    if use_memory:
        top_e = active_eng.entity_register.top_entities(4)
        if top_e:
            ent_str = " | entities=" + ",".join(f"{e.name}({e.salience:.1f})" for e in top_e)
        if active_eng.entity_register.last_memory_event and active_eng.entity_register.last_memory_event != "continued":
            mem_str = f" | mem={active_eng.entity_register.last_memory_event}"
    intent_str = f" | intent={analysis.question_intent}" if analysis.question_intent else ""
    shard_str = f" | shard={shard_name}" if len(fed.shards) > 1 else ""
    fact_str = " | FACTUAL" if active_eng.cfg.factual_mode else ""
    auto_str = f" | AUTO-STOP(H<={active_eng.cfg.stop_energy_ceiling:.1f})" if active_eng.cfg.auto_stop else ""
    print(
        f"\n[EXARCH Mode B | {dt_ms:.1f} ms{shard_str}{intent_str}{fact_str}{auto_str}{mem_str} | "
        f"tense={analysis.target_tense or 'Auto'} | lemmas={lemmas}{ent_str}]"
    )
    if not sents:
        print("  [No matching corpus trees for this prompt.]\n")
        return
    print("  " + " ".join(s.text for s in sents))
    if active_eng.cfg.auto_stop and active_eng.last_stop_reason:
        print(f"  [{active_eng.last_stop_reason}]")
    if show_prov or show_trees:
        for i, s in enumerate(sents, 1):
            tag = "NOVEL" if s.is_novel else "EXACT-FACT"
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


def run_mode_c(
    fed: FederatedHopfEngine,
    prompt: str,
    n_sentences: int,
    show_trees: bool,
    show_prov: bool,
    seed: int,
    use_memory: bool = True,
) -> None:
    if fed.shards[0].engine.cfg.factual_mode:
        print("  [FACTUAL lock active -> routing to grounded Mode B (Mode C is creative synthesis)]")
        run_mode_b(fed, prompt, n_sentences, show_trees, show_prov, seed, use_memory=use_memory)
        return

    t0 = time.perf_counter()
    shard_name, analysis, sents = fed.synthesize_clauses(
        prompt, n_sentences=n_sentences, seed=seed, use_memory=use_memory
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    active_eng = next(sh.engine for sh in fed.shards if sh.name == shard_name)
    lemmas = sorted(active_eng.index.lexicon.lemma_string(lid) for lid in analysis.content_lemma_ids)
    ent_str = ""
    if use_memory:
        top_e = active_eng.entity_register.top_entities(4)
        if top_e:
            ent_str = " | entities=" + ",".join(f"{e.name}({e.salience:.1f})" for e in top_e)
    shard_str = f" | shard={shard_name}" if len(fed.shards) > 1 else ""
    auto_str = f" | AUTO-STOP(H<={active_eng.cfg.stop_energy_ceiling:.1f})" if active_eng.cfg.auto_stop else ""
    print(
        f"\n[EXARCH Mode C Constructive Synthesis | {dt_ms:.1f} ms{shard_str}{auto_str} | "
        f"tense={analysis.target_tense or 'Auto'} | lemmas={lemmas}{ent_str}]"
    )
    if not sents:
        reason = active_eng.last_stop_reason
        if reason == "no_phase_banks":
            print("  [No v*P/CP phase bank in loaded shard(s); index with Extensions 1-2 or use Mode B.]\n")
        elif reason == "no_matching_lemmas":
            print("  [No indexed corpus lemmas matched your prompt and no active entities in memory yet.]\n")
        else:
            print("  [No grammatical multi-tree phase combinations cleared selectional guards for this prompt.]\n")
        return
    print("  " + " ".join(s.text for s in sents))
    if active_eng.cfg.auto_stop and active_eng.last_stop_reason:
        print(f"  [{active_eng.last_stop_reason}]")
    if show_prov or show_trees:
        for i, s in enumerate(sents, 1):
            tag = "SYNTH" if s.is_novel else "VERBATIM"
            print(
                f"  [{i}] ({tag} | {len(s.pieces)} trees fused | H={s.energy:.2f} | "
                f"cov={s.prompt_coverage_count} | res={s.waveform_resonance:.2f}) {s.text}"
            )
            if show_prov:
                for pc in s.pieces:
                    print(f"      + {pc.role:10s} [sent {pc.source_sent_id:6d}]: '{pc.text}' (fit={pc.resonance:.2f})")
            if show_trees:
                print(f"      Tree: {s.tree.bracket()}")
    print()


def run_mode_hybrid(
    fed: FederatedHopfEngine,
    prompt: str,
    n_sentences: int,
    show_trees: bool,
    show_prov: bool,
    seed: int,
    use_memory: bool = True,
) -> None:
    t0 = time.perf_counter()
    shard_name, analysis, sents = fed.generate_hybrid(
        prompt, n_sentences=n_sentences, seed=seed, use_memory=use_memory
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    active_eng = next(sh.engine for sh in fed.shards if sh.name == shard_name)
    lemmas = sorted(active_eng.index.lexicon.lemma_string(lid) for lid in analysis.content_lemma_ids)
    ent_str = ""
    mem_str = ""
    if use_memory:
        top_e = active_eng.entity_register.top_entities(4)
        if top_e:
            ent_str = " | entities=" + ",".join(f"{e.name}({e.salience:.1f})" for e in top_e)
        if active_eng.entity_register.last_memory_event and active_eng.entity_register.last_memory_event != "continued":
            mem_str = f" | mem={active_eng.entity_register.last_memory_event}"
    shard_str = f" | shard={shard_name}" if len(fed.shards) > 1 else ""
    auto_str = f" | AUTO-STOP(H<={active_eng.cfg.stop_energy_ceiling:.1f})" if active_eng.cfg.auto_stop else ""
    plan_str = f" | plan={active_eng.hybrid_router.last_plan_note}" if active_eng.hybrid_router.last_plan_note else ""
    print(
        f"\n[EXARCH HYBRID | {dt_ms:.1f} ms{shard_str}{auto_str}{mem_str}{plan_str} | "
        f"tense={analysis.target_tense or 'Auto'} | lemmas={lemmas}{ent_str}]"
    )
    if not sents:
        print("  [No indexed corpus lemmas matched your prompt and no active entities in memory yet.]\n")
        return
    print("  " + " ".join(s.text for s in sents))
    if active_eng.cfg.auto_stop and active_eng.last_stop_reason:
        print(f"  [{active_eng.last_stop_reason}]")
    if show_prov or show_trees:
        for i, s in enumerate(sents, 1):
            print(
                f"  [{i}] ({s.route:6s} | ModeA_NLL={s.mode_a_nll:.2f} | H={s.energy:.2f} | "
                f"res={s.waveform_resonance:.2f}) {s.text}"
            )
            if show_prov:
                if s.host_sent_id is not None:
                    print(f"      Host[{s.host_sent_id}]: {s.host_text}")
                for sp in s.splices:
                    print(
                        f"      Cut {sp.slot_sig}: '{sp.cut_text}' -> Donor[{sp.donor_sent_id}] "
                        f"'{sp.donor_text}' (res={sp.waveform_resonance:.2f})"
                    )
                for pc in s.pieces:
                    print(f"      + {pc.role:10s} [sent {pc.source_sent_id:6d}]: '{pc.text}' (fit={pc.resonance:.2f})")
            if show_trees:
                print(f"      Tree: {s.tree.bracket()}")
    print()


def run_mode_a_words(fed: FederatedHopfEngine, raw_words: str) -> None:
    words = raw_words.strip().split()
    if not words:
        print("  Usage: /modeA the little fox found a blue stone .")
        return
    eng = fed.shards[0].engine
    items = []
    for w in words:
        lem, upos, feats = eng.index._fallback_lemmatize(w.lower())
        items.append((lem, upos, feats))
    if items[-1][1] != "PUNCT":
        items.append((".", "PUNCT", "_"))
    t0 = time.perf_counter()
    text, root, hist = eng.derive_from_numeration(items, use_beam=True, beam_width=12)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[Mode A Beam-12 | {dt_ms:.1f} ms | steps={len(hist)}]")
    print(f"  Output: {text}")
    print(f"  Tree  : {root.bracket()}\n")


def run_mode_a_open(fed: FederatedHopfEngine, prompt: str, seed: int) -> None:
    if not prompt.strip():
        print("  Usage: /modeA_open curious fox forest")
        return
    sh = fed.route_shard(prompt)
    t0 = time.perf_counter()
    text, root, bag, hist = sh.engine.generate_open_numeration(prompt, beam_width=16, seed=seed)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[Mode A Open-Numeration (0 templates, 0 hosts) | {dt_ms:.1f} ms | shard={sh.name} | steps={len(hist)}]")
    print(f"  Sampled Bag: {bag}")
    print(f"  Output     : {text}")
    print(f"  Tree       : {root.bracket()}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Pure-CPU EXARCH Hopf-Algebra Chat")
    parser.add_argument(
        "--index",
        type=str,
        default=str(EXARCH_ROOT / "artifacts" / "wt103_hopf.pkl.zst"),
        help="Path (or comma-separated paths for federated multi-corpus routing) to .pkl.zst index(es)",
    )
    parser.add_argument("--mode", choices=["b", "c", "hybrid"], default="b", help="Default generation mode: b (Hopf splice), c (Phase synthesis), or hybrid (Mode A ear + /factual + B/C router)")
    parser.add_argument("--factual", action="store_true", help="Enable strict zero-hallucination exact-citation mode (Mode B)")
    parser.add_argument("--auto-stop", action="store_true", help="Enable Thermodynamic Auto-Stop (halt naturally when Gibbs energy H cools)")
    parser.add_argument("--stop-ceiling", type=float, default=-4.80, help="Thermodynamic Auto-Stop Gibbs energy ceiling H_stop (default -4.80)")
    parser.add_argument("--prompt", type=str, default="", help="One-shot prompt (omit for interactive REPL)")
    parser.add_argument("--n-sentences", type=int, default=3, help="Sentences per continuation")
    parser.add_argument("--temperature", type=float, default=0.45, help="Gibbs-Boltzmann temperature")
    parser.add_argument("--no-memory", action="store_true", help="Disable multi-turn Entity-State Register")
    parser.add_argument("--trees", action="store_true", help="Show bracketed Merge trees")
    parser.add_argument("--provenance", action="store_true", help="Show Hopf cut / phase provenance")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    raw_paths = [Path(p.strip()) for p in args.index.split(",") if p.strip()]
    for p in raw_paths:
        if not p.exists():
            raise FileNotFoundError(
                f"Index not found at {p}. Build it first with:\n"
                f"  python scripts/run_hopf_demo.py --save-index \"{p}\""
            )

    t0 = time.perf_counter()
    print(f"Loading {len(raw_paths)} EXARCH HopfSubtreeIndex shard(s) ...")
    fed = FederatedHopfEngine.from_paths(raw_paths, temperature=args.temperature, seed=args.seed)
    if args.factual:
        fed.set_factual_mode(True)
    if args.auto_stop or args.mode == "hybrid":
        fed.set_auto_stop(True, ceiling=args.stop_ceiling)
    tot_trees = sum(len(sh.engine.index.sentences) for sh in fed.shards)
    tot_donors = sum(len(sh.engine.index.donors) for sh in fed.shards)
    phase_ready = [sh.name for sh in fed.shards if sh.engine.clause_assembler.has_phase_banks]
    print(
        f"Ready in {time.perf_counter() - t0:.2f}s | {len(fed.shards)} shard(s) | "
        f"{tot_trees:,} Merge trees | {tot_donors:,} donor subtrees | Mode-C shards={phase_ready} | 0 neural params"
    )

    use_memory = not args.no_memory
    active_mode = args.mode
    if args.prompt:
        if active_mode == "hybrid":
            run_mode_hybrid(fed, args.prompt, args.n_sentences, args.trees, args.provenance, args.seed, use_memory=False)
        elif active_mode == "c":
            run_mode_c(fed, args.prompt, args.n_sentences, args.trees, args.provenance, args.seed, use_memory=False)
        else:
            run_mode_b(fed, args.prompt, args.n_sentences, args.trees, args.provenance, args.seed, use_memory=False)
        return

    print("Commands: /modeH (hybrid), /modeB, /modeC [prompt], /modeA <words>, /modeA_open <prompt>, /autostop [H_ceil], /factual, /temp [T], /entities, /reset, /quit")
    turn = 0
    while True:
        try:
            prompt = input(f"\n[{active_mode.upper()}] Prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not prompt or prompt.lower() in ("quit", "exit", "q", "/quit"):
            break
        if prompt == "/reset":
            fed.reset()
            print("  [Entity-State Register cleared across all shards]")
            continue
        if prompt == "/entities":
            any_e = False
            for sh in fed.shards:
                ents = sh.engine.entity_register.top_entities(6)
                res = sh.engine.entity_register.reserve
                if ents or res:
                    any_e = True
                    act_s = ", ".join(f"{e.name}({e.salience:.2f})" for e in ents) if ents else "(empty)"
                    print(f"  [{sh.name}] Active Focus : {act_s}")
                    if res:
                        res_s = " | ".join(f"[{ep.label}]" for ep in res[-6:])
                        print(f"  [{sh.name}] Dormant Resv : {res_s}")
            if not any_e:
                print("  [No active entities or dormant episodes yet]")
            continue
        if prompt == "/temp":
            print(f"  [Current temperature = {fed.shards[0].engine.cfg.temperature:.2f}]")
            continue
        if prompt.startswith("/temp "):
            try:
                new_t = float(prompt.split(None, 1)[1])
                fed.set_temperature(new_t)
                print(f"  [Temperature set to {new_t:.2f}]")
            except ValueError:
                print("  Usage: /temp 0.6")
            continue
        if prompt == "/factual":
            cur = not fed.shards[0].engine.cfg.factual_mode
            fed.set_factual_mode(cur)
            extra = " (Mode C will auto-route to exact-citation Mode B while ON)" if (cur and active_mode == "c") else ""
            print(f"  [Strict Exact-Citation /factual mode = {'ON' if cur else 'OFF'}{extra}]")
            continue
        if prompt == "/autostop":
            cur = not fed.shards[0].engine.cfg.auto_stop
            fed.set_auto_stop(cur)
            h_ceil = fed.shards[0].engine.cfg.stop_energy_ceiling
            print(f"  [Thermodynamic Auto-Stop = {'ON' if cur else 'OFF'} | H_stop={h_ceil:.2f} | max_horizon={fed.shards[0].engine.cfg.max_auto_sentences}]")
            continue
        if prompt.startswith("/autostop "):
            try:
                new_h = float(prompt.split(None, 1)[1])
                fed.set_auto_stop(True, ceiling=new_h)
                print(f"  [Thermodynamic Auto-Stop = ON | H_stop={new_h:.2f} | max_horizon={fed.shards[0].engine.cfg.max_auto_sentences}]")
            except ValueError:
                print("  Usage: /autostop -5.2")
            continue
        if prompt == "/modeH":
            active_mode = "hybrid"
            print("  [Switched to HYBRID Mode: Mode A subconscious ear + /factual anchor + Mode B/C router]")
            continue
        if prompt == "/modeB":
            active_mode = "b"
            print("  [Switched to Mode B: Hopf Coproduct Recombination]")
            continue
        if prompt == "/modeC":
            active_mode = "c"
            print("  [Switched to Mode C: Phase-Level Constructive Clause Assembly]")
            continue
        if prompt.startswith("/modeC "):
            turn += 1
            run_mode_c(fed, prompt.split(None, 1)[1], args.n_sentences, args.trees, args.provenance, args.seed + turn, use_memory=use_memory)
            continue
        if prompt.startswith("/modeA_open "):
            turn += 1
            run_mode_a_open(fed, prompt.split(None, 1)[1], seed=args.seed + turn)
            continue
        if prompt.startswith("/modeA "):
            run_mode_a_words(fed, prompt.split(None, 1)[1])
            continue

        turn += 1
        if active_mode == "hybrid":
            run_mode_hybrid(fed, prompt, args.n_sentences, args.trees, args.provenance, args.seed + turn, use_memory=use_memory)
        elif active_mode == "c":
            run_mode_c(fed, prompt, args.n_sentences, args.trees, args.provenance, args.seed + turn, use_memory=use_memory)
        else:
            run_mode_b(fed, prompt, args.n_sentences, args.trees, args.provenance, args.seed + turn, use_memory=use_memory)


if __name__ == "__main__":
    main()
