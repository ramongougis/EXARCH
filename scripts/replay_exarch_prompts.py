# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""scripts/replay_exarch_prompts.py — Automated In-Turn Prompt & Command Replay Harness for EXARCH.

Replays a saved sequence of prompts & REPL commands (/modeB, /modeC, /factual, /autostop, /temp, /reset)
deterministically through FederatedHopfEngine for fast, apples-to-apples before/after iteration!
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

EXARCH_ROOT = Path(__file__).resolve().parent.parent
if str(EXARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(EXARCH_ROOT))

from engine.federated import FederatedHopfEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated EXARCH in-turn prompt replay benchmark")
    parser.add_argument(
        "--index",
        type=str,
        default=f"{EXARCH_ROOT / 'artifacts' / 'wt103_hopf.pkl.zst'},{EXARCH_ROOT / 'artifacts' / 'ts_full_438k_hopf.pkl.zst'}",
        help="Comma-separated .pkl.zst shard paths",
    )
    parser.add_argument(
        "--prompts-file",
        type=str,
        default=str(EXARCH_ROOT / "scripts" / "default_eval_prompts.txt"),
        help="Text file with one prompt or REPL command per line (# comments allowed)",
    )
    parser.add_argument("--temperature", type=float, default=0.45)
    parser.add_argument("--n-sentences", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="", help="Optional path to save full replay transcript")
    args = parser.parse_args()

    raw_paths = [Path(p.strip()) for p in args.index.split(",") if p.strip()]
    lines = [
        ln.strip()
        for ln in Path(args.prompts_file).read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]

    t_load = time.perf_counter()
    fed = FederatedHopfEngine.from_paths(raw_paths, temperature=args.temperature, seed=args.seed)
    load_s = time.perf_counter() - t_load

    active_mode = "b"
    turn = 0
    out_lines: List[str] = []
    summary_rows: List[str] = []

    header = (
        f"EXARCH Prompt Replay | {len(fed.shards)} shards loaded in {load_s:.2f}s | "
        f"prompts={args.prompts_file} | seed={args.seed}"
    )
    out_lines.append(header)
    out_lines.append("=" * len(header))

    t_all = time.perf_counter()
    for raw in lines:
        if raw == "/reset":
            fed.reset()
            out_lines.append("\n> /reset [Entity-State Register cleared]")
            continue
        if raw == "/modeH":
            active_mode = "hybrid"
            out_lines.append("\n> /modeH")
            continue
        if raw == "/modeB":
            active_mode = "b"
            out_lines.append("\n> /modeB")
            continue
        if raw == "/modeC":
            active_mode = "c"
            out_lines.append("\n> /modeC")
            continue
        if raw == "/factual":
            cur = not fed.shards[0].engine.cfg.factual_mode
            fed.set_factual_mode(cur)
            out_lines.append(f"\n> /factual -> {'ON' if cur else 'OFF'}")
            continue
        if raw == "/autostop":
            cur = not fed.shards[0].engine.cfg.auto_stop
            fed.set_auto_stop(cur)
            out_lines.append(f"\n> /autostop -> {'ON' if cur else 'OFF'}")
            continue
        if raw.startswith("/autostop "):
            h_ceil = float(raw.split(None, 1)[1])
            fed.set_auto_stop(True, ceiling=h_ceil)
            out_lines.append(f"\n> /autostop {h_ceil:.2f}")
            continue
        if raw.startswith("/temp "):
            nt = float(raw.split(None, 1)[1])
            fed.set_temperature(nt)
            out_lines.append(f"\n> /temp {nt:.2f}")
            continue

        turn += 1
        t0 = time.perf_counter()
        factual_on = fed.shards[0].engine.cfg.factual_mode
        effective_mode = "b" if (active_mode == "c" and factual_on) else active_mode

        if effective_mode == "hybrid":
            shard_name, analysis, sents = fed.generate_hybrid(
                raw, n_sentences=args.n_sentences, seed=args.seed + turn, use_memory=True
            )
        elif effective_mode == "c":
            shard_name, analysis, sents = fed.synthesize_clauses(
                raw, n_sentences=args.n_sentences, seed=args.seed + turn, use_memory=True
            )
        else:
            shard_name, analysis, sents = fed.generate_continuation(
                raw, n_sentences=args.n_sentences, seed=args.seed + turn, use_memory=True
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        eng = next(sh.engine for sh in fed.shards if sh.name == shard_name)
        top_e = ",".join(f"{e.name}({e.salience:.1f})" for e in eng.entity_register.top_entities(3))
        m_ch = "H" if effective_mode == "hybrid" else ("C" if effective_mode == "c" else "B")
        tag = f"{m_ch}{'+F' if factual_on else ''}"
        joined = " ".join(s.text for s in sents) if sents else f"[EMPTY: {eng.last_stop_reason}]"
        stop_note = eng.last_stop_reason or ""

        out_lines.append(
            f"\n[Turn {turn:02d} | {tag:3s} | {dt_ms:6.1f} ms | {shard_name[:6]} | n={len(sents)} | ent={top_e}] {raw}"
        )
        if getattr(analysis, "bridged_lemmas", None):
            br_s = ", ".join(f"{k}->{'/'.join(v)}" for k, v in analysis.bridged_lemmas.items())
            out_lines.append(f"  [bridge: {br_s}]")
        out_lines.append(f"  {joined}")
        if stop_note:
            out_lines.append(f"  [{stop_note}]")

        preview = (sents[0].text[:86] + "...") if (sents and len(sents[0].text) > 89) else (sents[0].text if sents else "[EMPTY]")
        summary_rows.append(
            f"{turn:02d} | {tag:3s} | {shard_name[:6]:6s} | {dt_ms:6.1f}ms | {len(sents)}s | {raw[:26]:26s} | {preview}"
        )

    tot_s = time.perf_counter() - t_all
    out_lines.append("\n" + "=" * 100)
    out_lines.append(f"SUMMARY ({turn} turns in {tot_s:.2f}s total pure CPU):")
    out_lines.append("T# | Mod | Shard  | Latency  | #S | Prompt                     | First Sentence")
    out_lines.append("-" * 100)
    out_lines.extend(summary_rows)

    report = "\n".join(out_lines)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"Saved full replay transcript to {out_path}")
    print("\n".join(out_lines[-(len(summary_rows) + 5):]))


if __name__ == "__main__":
    main()
