# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""scripts/stress_test_hybrid.py — 65-Prompt EXARCH Hybrid + Episodic Reserve Diagnostic Stress Test.

Runs 65 diverse prompts spanning 8 stress categories across the federated 515K-tree EXARCH shards
(WikiText-103 + TinyStories) in Hybrid Mode (Mode A subconscious ear + /factual anchor + Mode B/C
adaptive router + Thermodynamic Auto-Stop + Two-Tier Episodic Reserve), automatically detecting
failure modes and surfacing top highlight generations.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

EXARCH_ROOT = Path(__file__).resolve().parent.parent
if str(EXARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(EXARCH_ROOT))

from engine.federated import FederatedHopfEngine

PROMPT_SUITE: List[Tuple[str, str]] = [
    # 1. Factual Wh-Questions (10)
    ("factual_wh", "What is AI?"),
    ("factual_wh", "Where is Japan?"),
    ("factual_wh", "When was World War 2?"),
    ("factual_wh", "Who is Michael Jordan?"),
    ("factual_wh", "What is hockey?"),
    ("factual_wh", "Who was Napoleon?"),
    ("factual_wh", "Where is Australia?"),
    ("factual_wh", "What is DNA?"),
    ("factual_wh", "When was the Battle of Hastings?"),
    ("factual_wh", "What is a black hole?"),
    # 2. Cross-Domain Creative Synthesis (10)
    ("cross_domain", "Sun Tzu Rock my World into orbit."),
    ("cross_domain", "A dragon meets a spacecraft in orbit."),
    ("cross_domain", "A medieval knight discovers a computer in the forest."),
    ("cross_domain", "Einstein plays basketball in Tokyo."),
    ("cross_domain", "A robot writes poetry about rain."),
    ("cross_domain", "A dolphin explores an ancient temple."),
    ("cross_domain", "Quantum physics in a bakery."),
    ("cross_domain", "Pirates sailing across the Milky Way."),
    ("cross_domain", "A talking fox teaches mathematics."),
    ("cross_domain", "Mozart composes music for a volcano."),
    # 3. Episodic Shelving & Recall Sequence (7)
    ("episodic", "Tell me about Star Trek."),
    ("episodic", "What else happened on that ship?"),
    ("episodic", "Calcutta"),
    ("episodic", "Spaceship"),
    ("episodic", "What is Star Trek's captain like?"),
    ("episodic", "Tell me more about Calcutta."),
    ("episodic", "What about the spaceship?"),
    # 4. Storytelling & Emotional Prompts (8)
    ("story", "Good morning."),
    ("story", "Once upon a time, a curious little fox found a glowing blue stone in the woods."),
    ("story", "Why was the little girl crying?"),
    ("story", "The brave dog saved his friend from the river."),
    ("story", "A tiny bird learned to fly over the rainbow."),
    ("story", "They baked a giant chocolate cake for grandma."),
    ("story", "The shy kitten hid under the bed during the storm."),
    ("story", "Two friends built a treehouse in the garden."),
    # 5. Adversarial / Trick / OOV / Bare Wh (10)
    ("adversarial", "Are bananas blue or yellow?"),
    ("adversarial", "Is the game Risk about growing farm animals?"),
    ("adversarial", "What can be red, green, blue, gray, or pale, depending on what is being said?"),
    ("adversarial", "2027"),
    ("adversarial", "zxqvbnm"),
    ("adversarial", "Where?"),
    ("adversarial", "Who are you?"),
    ("adversarial", "Why?"),
    ("adversarial", "How?"),
    ("adversarial", "Will we survive next year?"),
    # 6. Scientific / Historical Multi-Clause (8)
    ("sci_hist", "The spacecraft launched into orbit to study distant planets."),
    ("sci_hist", "Climate change affects coral reefs and polar ice caps."),
    ("sci_hist", "The Roman Empire expanded across the Mediterranean Sea."),
    ("sci_hist", "Artificial neural networks learn patterns from large datasets."),
    ("sci_hist", "Vaccines eradicated smallpox across the globe."),
    ("sci_hist", "The orchestra performed Beethoven's symphony in Vienna."),
    ("sci_hist", "Volcanic eruptions create fertile soil for agriculture."),
    ("sci_hist", "Submarines navigate deep ocean trenches using sonar."),
    # 7. Single-Word / Short Entity Pivots (10)
    ("pivot_1w", "rice"),
    ("pivot_1w", "Civil War"),
    ("pivot_1w", "Star Wars"),
    ("pivot_1w", "ASI"),
    ("pivot_1w", "artificial superintelligence"),
    ("pivot_1w", "recursive self-improvement"),
    ("pivot_1w", "Lincoln"),
    ("pivot_1w", "chess"),
    ("pivot_1w", "guitar"),
    ("pivot_1w", "volcano"),
    # 8. Conversational Follow-Ups (2)
    ("followup", "What else has research shown?"),
    ("followup", "What will become of us?"),
]

_DANGLING_RE = re.compile(r"\b(of|in|on|at|to|for|with|from|by|the|a|an|and|or|but|that|which)\s*[.!?]?$", re.I)
_DOUBLE_WORD_RE = re.compile(r"\b([a-zA-Z]{2,})\s+\1\b", re.I)
_BAD_AGREE_RE = re.compile(r"\b(they|we|who both)\s+(is|was|has|produces|plays|makes|takes|gives|runs|goes)\b", re.I)


def audit_sentences(sents: List[Any]) -> List[str]:
    flags: List[str] = []
    if not sents:
        return ["EMPTY"]
    seen_texts = set()
    for s in sents:
        t = s.text.strip()
        if t in seen_texts:
            flags.append("DUP_SENT")
        seen_texts.add(t)
        if t.count('"') % 2 == 1:
            flags.append("UNBALANCED_QUOTE")
        if "= =" in t:
            flags.append("WIKI_HEADER")
        if _DANGLING_RE.search(t):
            flags.append("DANGLING_END")
        if _DOUBLE_WORD_RE.search(t):
            flags.append("DOUBLE_WORD")
        if _BAD_AGREE_RE.search(t):
            flags.append("AGREE_GLITCH")
        if "  " in t or " ," in t or " ." in t or "s '" in t:
            flags.append("PUNCT_SPACING")
        if re.search(r"^[a-z]", t) or t.startswith(","):
            flags.append("BAD_START")
    return sorted(set(flags))


def main() -> None:
    t0 = time.perf_counter()
    paths = [
        EXARCH_ROOT / "artifacts" / "wt103_hopf.pkl.zst",
        EXARCH_ROOT / "artifacts" / "ts_full_438k_hopf.pkl.zst",
    ]
    fed = FederatedHopfEngine.from_paths(paths, temperature=0.45, seed=42)
    fed.set_auto_stop(True, ceiling=-4.80)
    print(f"Loaded 2 federated shards in {time.perf_counter() - t0:.2f}s | running {len(PROMPT_SUITE)} Hybrid prompts...", flush=True)

    records: List[Dict[str, Any]] = []
    flag_counts: Counter = Counter()
    route_counts: Counter = Counter()
    cat_stats: Dict[str, List[float]] = {}

    t_run = time.perf_counter()
    for idx, (cat, prompt) in enumerate(PROMPT_SUITE, 1):
        # Reset memory at category boundaries except episodic & followup so shelving tests stay crisp
        if idx > 1 and cat != PROMPT_SUITE[idx - 2][0] and cat not in ("followup",):
            if cat in ("factual_wh", "cross_domain", "episodic", "story", "sci_hist"):
                fed.reset()

        tp = time.perf_counter()
        shard_name, analysis, sents = fed.generate_hybrid(prompt, n_sentences=3, seed=100 + idx, use_memory=True)
        dt_ms = (time.perf_counter() - tp) * 1000.0
        eng = next(sh.engine for sh in fed.shards if sh.name == shard_name)
        flags = audit_sentences(sents)
        for fl in flags:
            flag_counts[fl] += 1
        for s in sents:
            route_counts[s.route] += 1

        mean_ma = round(sum(s.mode_a_nll for s in sents) / len(sents), 2) if sents else 0.0
        mean_h = round(sum(s.energy for s in sents) / len(sents), 2) if sents else 0.0
        cat_stats.setdefault(cat, []).append(len(sents))

        rec = {
            "turn": idx,
            "category": cat,
            "prompt": prompt,
            "shard": shard_name,
            "latency_ms": round(dt_ms, 1),
            "plan": eng.hybrid_router.last_plan_note,
            "mem_event": eng.entity_register.last_memory_event,
            "stop_reason": eng.last_stop_reason,
            "n_sentences": len(sents),
            "mean_mode_a_nll": mean_ma,
            "mean_energy": mean_h,
            "flags": flags,
            "sentences": [
                {
                    "route": s.route,
                    "is_novel": s.is_novel,
                    "mode_a_nll": round(s.mode_a_nll, 2),
                    "energy": round(s.energy, 2),
                    "text": s.text,
                    "n_splices": len(s.splices),
                    "n_pieces": len(s.pieces),
                }
                for s in sents
            ],
        }
        records.append(rec)
        preview = sents[0].text[:80] if sents else "[EMPTY]"
        fl_s = ",".join(flags) if flags else "CLEAN"
        print(
            f"[{idx:02d}/{len(PROMPT_SUITE)} | {cat:12s} | {shard_name[:6]} | {dt_ms:6.0f}ms | "
            f"n={len(sents)} | MA={mean_ma:4.2f} | {fl_s:18s}] {prompt[:28]:28s} -> {preview}",
            flush=True,
        )

    tot_s = time.perf_counter() - t_run
    n_clean = sum(1 for r in records if not r["flags"])
    summary = {
        "n_prompts": len(records),
        "total_cpu_sec": round(tot_s, 1),
        "mean_ms_per_prompt": round(1000.0 * tot_s / len(records), 1),
        "clean_turns": n_clean,
        "clean_pct": round(100.0 * n_clean / len(records), 1),
        "route_counts": dict(route_counts),
        "flag_counts": dict(flag_counts),
        "mean_sents_by_cat": {k: round(sum(v) / len(v), 2) for k, v in cat_stats.items()},
    }

    out_json = EXARCH_ROOT / "artifacts" / "hybrid_stress_test_65.json"
    out_json.write_text(json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 90)
    print("HYBRID 65-PROMPT STRESS TEST SUMMARY")
    print("=" * 90)
    print(json.dumps(summary, indent=2))
    print(f"Saved full JSON -> {out_json}\nHYBRID_STRESS_65_OK", flush=True)


if __name__ == "__main__":
    main()
