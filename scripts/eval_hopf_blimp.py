# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""scripts/eval_hopf_blimp.py — Full 39,000-Pair Zero-Parameter BLiMP Syntactic Competence Benchmark.

Evaluates EXARCH Modes A, B, C, Hybrid (LOO-WB-3, strictly normalized P(T, text) <= 1) alongside
a data-matched Flat Word 3-gram control on ALL 39,000 BLiMP minimal pairs (12 linguistic phenomena,
67 subsets) — 100% pure CPU, 0 neural parameters.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

EXARCH_ROOT = Path(__file__).resolve().parent.parent
if str(EXARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(EXARCH_ROOT))

from core.corpus import read_conllu
from engine.subtree_index import HopfSubtreeIndex
from scripts.eval_hopf_ppl import FlatTrigramControlLM, HopfDensityEvaluator


def eval_index_on_blimp(
    corpus_name: str,
    index_path: Path,
    blimp_dir: Path,
    max_pairs: int = 0,
) -> Dict:
    t0 = time.perf_counter()
    print(f"\n{'='*78}\nBLiMP ZERO-PARAMETER SYNTACTIC BENCHMARK: {corpus_name}\n{'='*78}", flush=True)
    index = HopfSubtreeIndex.load(index_path)
    print(f"  Loaded {index_path.name} ({len(index.sentences):,} train trees) in {time.perf_counter() - t0:.2f}s", flush=True)

    t_fit = time.perf_counter()
    hopf_eval = HopfDensityEvaluator(index)
    tri_lm = FlatTrigramControlLM(index)
    print(f"  Fitted LOO-WB-3 Modes A/B/C/Hybrid + 3-gram in {time.perf_counter() - t_fit:.2f}s", flush=True)

    pairs: List[Dict] = []
    with (blimp_dir / "pairs.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                pairs.append(json.loads(line))
    if max_pairs > 0:
        pairs = pairs[:max_pairs]

    needed_ids = set()
    for p in pairs:
        needed_ids.add(p["good"])
        needed_ids.add(p["bad"])

    t_score = time.perf_counter()
    scores: Dict[str, Tuple[float, float, float, float, float]] = {}
    for sent in read_conllu(blimp_dir / "blimp.conllu.zst"):
        sid = sent.doc_id or sent.sent_id
        if sid not in needed_ids or sid in scores:
            continue
        res = hopf_eval.score_sentence_modes(sent)
        if res is None:
            continue
        na, nb, nc, nh, _nt, _nc, txt = res
        n3 = tri_lm.score_text_nats(txt)
        scores[sid] = (na, nb, nc, nh, n3)

    phenom_hits: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0])  # A, B, C, H, 3g, total
    tot_hits = [0, 0, 0, 0, 0]
    n_eval = 0

    for p in pairs:
        sg = scores.get(p["good"])
        sb = scores.get(p["bad"])
        if sg is None or sb is None:
            continue
        ph = p["phenomenon"]
        n_eval += 1
        phenom_hits[ph][5] += 1
        for i in range(5):
            if sg[i] < sb[i]:
                tot_hits[i] += 1
                phenom_hits[ph][i] += 1
            elif sg[i] == sb[i]:
                # Exact tie counts 0.5 -> handled via float below if needed; keep strict < for exact accuracy
                pass

    elapsed = time.perf_counter() - t_score
    acc = {
        "mode_a_pct": round(100.0 * tot_hits[0] / max(1, n_eval), 2),
        "mode_b_pct": round(100.0 * tot_hits[1] / max(1, n_eval), 2),
        "mode_c_pct": round(100.0 * tot_hits[2] / max(1, n_eval), 2),
        "hybrid_pct": round(100.0 * tot_hits[3] / max(1, n_eval), 2),
        "trigram_pct": round(100.0 * tot_hits[4] / max(1, n_eval), 2),
    }
    by_phenom = {}
    for ph in sorted(phenom_hits.keys()):
        a, b, c, h, t3, tot = phenom_hits[ph]
        by_phenom[ph] = {
            "n": tot,
            "mode_a": round(100.0 * a / max(1, tot), 1),
            "mode_b": round(100.0 * b / max(1, tot), 1),
            "mode_c": round(100.0 * c / max(1, tot), 1),
            "hybrid": round(100.0 * h / max(1, tot), 1),
            "trigram": round(100.0 * t3 / max(1, tot), 1),
        }

    print(f"\n  Scored {n_eval:,}/{len(pairs):,} minimal pairs in {elapsed:.1f}s (pure CPU):")
    print(f"    EXARCH Mode A (Leaf Merge)     : {acc['mode_a_pct']:.2f}%")
    print(f"    EXARCH Mode B (LOO-WB Hopf)    : {acc['mode_b_pct']:.2f}%")
    print(f"    EXARCH Mode C (LOO-WB Phase)   : {acc['mode_c_pct']:.2f}%")
    print(f"    EXARCH Hybrid (LOO-WB A+B+C)   : {acc['hybrid_pct']:.2f}%")
    print(f"    Flat 3-gram (Exact Same Slice) : {acc['trigram_pct']:.2f}%")
    print("\n  Per-Phenomenon Breakdown:")
    for ph, d in by_phenom.items():
        print(
            f"    {ph:30s} (n={d['n']:4d}) | A={d['mode_a']:5.1f}% | B={d['mode_b']:5.1f}% | "
            f"C={d['mode_c']:5.1f}% | H={d['hybrid']:5.1f}% | 3g={d['trigram']:5.1f}%",
            flush=True,
        )

    return {
        "corpus": corpus_name,
        "n_train_trees": len(index.sentences),
        "n_pairs_scored": n_eval,
        "elapsed_sec": round(elapsed, 1),
        "overall": acc,
        "by_phenomenon": by_phenom,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pairs", type=int, default=0, help="0 = all 39,000 BLiMP pairs")
    parser.add_argument("--out", type=str, default=str(EXARCH_ROOT / "artifacts" / "hopf_blimp_eval.json"))
    args = parser.parse_args()

    art = EXARCH_ROOT / "artifacts"
    blimp_dir = EXARCH_ROOT / "data" / "blimp"
    results = []
    for name, fname in [("TinyStories 1%", "ts_full_438k_hopf.pkl.zst"), ("WikiText-103 (~3.7%)", "wt103_hopf.pkl.zst")]:
        p = art / fname
        if p.exists():
            results.append(eval_index_on_blimp(name, p, blimp_dir, max_pairs=args.max_pairs))

    out_path = Path(args.out)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full BLiMP results -> {out_path}\nBLIMP_EVAL_OK", flush=True)


if __name__ == "__main__":
    main()
