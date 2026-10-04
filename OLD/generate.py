# Copyright 2025-2026 Ramon Gougis
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# EXARCH
# generate.py — sample stories from a trained run and inspect their derivations
#
#   python generate.py --run logs/<run> --n 5 --temperature 0.8 --trees
#   python generate.py --run logs/<run> --n 5 --ext-temperature 0 --out logs/<run>/samples.txt
#   python generate.py --run logs/<run> --novelty 3 --novelty-store data/tinystories/train.conllu.zst
#
# Loads the run's config.json, ckpt.pt, lexicon.json, realization.json and fragments.json, samples
# stories (statements separated by NEXT, story closed by END) and prints, per statement, the realized
# text and optionally the bracketed Merge tree (head child marked *). With a novelty store, the logit
# of any structural action whose resulting constituent already exists in the training store is lowered
# by --novelty (README operating mode "Generation"), and the share of generated constituents that exist
# in the store is reported, so memorization versus recombination is visible per sample.
# Text is realized by lookup only: spacing, casing beyond sentence-initial, and punctuation attachment
# are residue and are not modeled, so "do n't" and "cat ." are expected.

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from core.actions import FragmentInventory, PieceTable
from core.corpus import Lexicon, RealizationTable, read_conllu, realize_tokens, sentence_to_trees
from core.merge import bracket, internal_postorder
from model import EXARCH, EXARCHConfig

ROOT = Path(__file__).resolve().parent


class HashStore:
    """Sorted uint64 array of (the low 64 bits of) training constituent content hashes; small enough
    for millions of nodes, membership by binary search. Used only for the novelty penalty."""

    def __init__(self, hashes: np.ndarray):
        self.sorted = np.unique(hashes.astype(np.uint64))

    @classmethod
    def from_conllu(cls, path: Path, lexicon: Lexicon, limit: int = 0) -> "HashStore":
        out = []
        for i, s in enumerate(read_conllu(path)):
            if limit and i >= limit:
                break
            for t in sentence_to_trees(s, lexicon):
                out.extend(n.hash & 0xFFFFFFFFFFFFFFFF for n in internal_postorder(t))
        return cls(np.fromiter(out, dtype=np.uint64, count=len(out)))

    def __contains__(self, h: int) -> bool:
        v = np.uint64(h & 0xFFFFFFFFFFFFFFFF)
        i = int(np.searchsorted(self.sorted, v))
        return i < len(self.sorted) and self.sorted[i] == v

    def __len__(self) -> int:
        return int(len(self.sorted))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="logs/<run> directory of train.py")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--ext-temperature", type=float, default=None,
                    help="temperature for the order bits (default: --temperature; 0 = most likely side)")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=900)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trees", action="store_true", help="print the bracketed Merge tree of every statement")
    ap.add_argument("--novelty", type=float, default=0.0, help="logit penalty for constituents already in the store")
    ap.add_argument("--novelty-store", default=None, help="CoNLL-U (.zst) whose constituent hashes form the store")
    ap.add_argument("--store-limit", type=int, default=0, help="only the first N sentences of the store (RAM)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="also write everything printed to this UTF-8 file")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out_fh = open(ROOT / args.out, "w", encoding="utf-8") if args.out else None

    def say(line: str = "") -> None:
        print(line, flush=True)
        if out_fh is not None:
            out_fh.write(line + "\n")
            out_fh.flush()

    say(f"generate.py {' '.join(sys.argv[1:])}")
    run = ROOT / args.run
    cfg = EXARCHConfig.from_json(run / "config.json")
    lexicon = Lexicon.load(run / "lexicon.json")
    realization = RealizationTable.load(run / "realization.json")
    inventory = FragmentInventory.load(run / "fragments.json")
    pieces = PieceTable.load(run / "pieces.json") if (run / "pieces.json").exists() else None
    device = torch.device(args.device)
    model = EXARCH(cfg).to(device)
    state = torch.load(run / "ckpt.pt", map_location=device)
    model.load_state_dict(state["model"])
    model.set_fragment_counts(len(inventory.closed), len(inventory.contexts))
    model.eval()
    say(f"run {run.name}: {model.num_params(False):,} params, vocab {model.layout.vocab_size}, "
        f"{len(lexicon.lemmas)} lemmas, {len(inventory.closed)} closed + {len(inventory.contexts)} context fragments")

    store = None
    if args.novelty_store:
        t0 = time.time()
        store = HashStore.from_conllu(ROOT / args.novelty_store, lexicon, args.store_limit)
        say(f"novelty store: {len(store):,} distinct constituents from {args.novelty_store} ({time.time() - t0:.0f}s)")

    layout = model.layout
    for i in range(args.n):
        t0 = time.time()
        g = model.generate(fragments=inventory, lexicon=lexicon, max_steps=args.max_steps, temperature=args.temperature,
                           top_k=args.top_k, novelty_penalty=args.novelty if store is not None else 0.0,
                           known_hashes=store, seed=args.seed + i, ext_temperature=args.ext_temperature, pieces=pieces)
        statements = [(trees, ys) for trees, ys in zip(g.statements, g.statement_yields)] + ([(g.workspace, g.yields)] if g.workspace else [])
        kinds = [layout.kind(a)[0] for a in g.actions]
        n_frag = kinds.count("FRAG") + kinds.count("CTX")
        nodes = [n for trees, _ in statements for t in trees for n in internal_postorder(t)]
        seen = sum(1 for n in nodes if n.hash in store) if store is not None else None
        say(f"\n=== sample {i} | {len(g.actions)} actions, {len(statements)} statements, ended={g.ended}, "
            f"{n_frag} fragment actions, {len(nodes)} constituents"
            + (f", {seen / max(1, len(nodes)):.0%} already in the store" if seen is not None else "")
            + f", {time.time() - t0:.1f}s")
        for trees, ys in statements:
            text = " ".join(" ".join(realize_tokens(y, lexicon, realization)) for y in ys)
            say(f"  {text}")
            if args.trees:
                for t in trees:
                    say(f"      {bracket(t, lexicon.lemma_string)}")
    if out_fh is not None:
        out_fh.close()


if __name__ == "__main__":
    sys.exit(main())
