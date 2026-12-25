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

"""EXARCH interactive prompt-continuation & Merge-tree playground (CPU-friendly).

Usage:
  python chat.py
  python chat.py --run logs/ts1pct_phi_learned_2026-10-04_16-07-49 --trees
  python chat.py --run logs/wt103_cap32k_2026-10-04_07-09-33 --prompt "The treaty was signed in 1924."

How prompt conditioning works in EXARCH:
  EXARCH generates sentences as sequences of bottom-up Merge derivation actions separated
  by `NEXT` and terminated by `END`. When you enter one or more sentences, `chat.py`
  maps each word back to its `(lemma, feats)` pair via the run's `RealizationTable`,
  builds a valid Merge tree per sentence, linearizes those trees into an exact EXARCH
  action prefix ending in `NEXT`, teacher-forces that prefix (including its φ wavelets)
  into the causal Transformer, and samples continuations in Merge-tree derivation space.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.actions import FragmentInventory, PieceTable, linearize
from core.corpus import Lexicon, RealizationTable, Sentence, Token, realize_tokens, sentence_to_trees
from core.merge import bracket
from model import EXARCH, EXARCHConfig


DEFAULT_PREFERRED_RUNS = (
    "ts1pct_phi_learned",
    "ts1pct_phi_renyi2",
    "tinystories_1pct_planar",
    "wt103_cap32k",
)


def discover_runs(logs_dir: Path) -> List[Path]:
    if not logs_dir.exists():
        return []
    runs = [p for p in sorted(logs_dir.iterdir()) if p.is_dir() and (p / "ckpt.pt").exists() and (p / "config.json").exists()]
    return runs


def pick_default_run(logs_dir: Path) -> Path:
    runs = discover_runs(logs_dir)
    if not runs:
        raise FileNotFoundError(f"No trained EXARCH runs with ckpt.pt found under {logs_dir}")
    for pref in DEFAULT_PREFERRED_RUNS:
        for r in runs:
            if r.name.startswith(pref):
                return r
    return runs[0]


def build_reverse_realization(realization: RealizationTable) -> Dict[str, Tuple[str, str]]:
    """Map lowercased surface form -> most frequent (lemma, feats) observed during training."""
    best: Dict[str, Tuple[int, str, str]] = {}
    for (lemma, feats), counter in realization.counts.items():
        for form, cnt in counter.items():
            key = form.lower()
            prev = best.get(key)
            if prev is None or cnt > prev[0]:
                best[key] = (cnt, lemma, feats)
    return {k: (v[1], v[2]) for k, v in best.items()}


_CONTRACTION_RE = re.compile(r"^([A-Za-z]+)(n't|'s|'re|'ve|'ll|'d|'m)$", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[^\w\s]")


def split_sentences(text: str) -> List[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def tokenize_english(sent_text: str) -> List[str]:
    raw = _TOKEN_RE.findall(sent_text)
    toks: List[str] = []
    for w in raw:
        m = _CONTRACTION_RE.match(w)
        if m:
            toks.append(m.group(1))
            toks.append(m.group(2))
        else:
            toks.append(w)
    return toks


def prompt_to_sentences(
    prompt: str,
    lexicon: Lexicon,
    rev_real: Dict[str, Tuple[str, str]],
) -> List[Sentence]:
    """Convert raw user prose into lightweight UD-like Sentence objects (head-chain syntax)
    that convert cleanly into Merge trees without needing an external parser."""
    sents: List[Sentence] = []
    for s_idx, stext in enumerate(split_sentences(prompt)):
        words = tokenize_english(stext)
        if not words:
            continue
        tokens: List[Token] = []
        # Pick a simple content root (first verb-like or middle content token, else token 0)
        root_idx = 0
        for i, w in enumerate(words):
            _, feats = rev_real.get(w.lower(), (w.lower(), "_"))
            if "VerbForm=" in feats or "Tense=" in feats:
                root_idx = i
                break
        for i, w in enumerate(words):
            hit = rev_real.get(w.lower())
            if hit is not None:
                lemma, feats = hit
            elif lexicon.lemma_rank(w) > 0:
                lemma, feats = w, "_"
            elif lexicon.lemma_rank(w.lower()) > 0:
                lemma, feats = w.lower(), "_"
            else:
                lemma, feats = w, "_"
            if i == root_idx:
                head, deprel = -1, "root"
            elif i < root_idx:
                head, deprel = root_idx, "nsubj" if i == 0 else "advmod"
            else:
                head, deprel = root_idx, "punct" if not any(c.isalnum() for c in w) else "obj"
            tokens.append(Token(idx=i, form=w, lemma=lemma, upos="X", feats=feats, head=head, deprel=deprel))
        sents.append(Sentence(tokens=tokens, sent_id=f"prompt_{s_idx}", text=stext))
    return sents


def pretty_detokenize(words: List[str]) -> str:
    """Clean human-readable spacing for realized EXARCH tokens (e.g. 'cat .' -> 'cat.')."""
    text = " ".join(words)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r'("\s*)([^"]*?)(\s*")', r'"\2"', text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    return text.strip()


class ExarchSession:
    def __init__(self, run_dir: Path, device: str = "cpu"):
        self.run_dir = run_dir
        self.device = torch.device(device)
        self.cfg = EXARCHConfig.from_json(run_dir / "config.json")
        self.lexicon = Lexicon.load(run_dir / "lexicon.json")
        self.realization = RealizationTable.load(run_dir / "realization.json")
        self.inventory = FragmentInventory.load(run_dir / "fragments.json")
        self.pieces = PieceTable.load(run_dir / "pieces.json") if (run_dir / "pieces.json").exists() else None
        self.rev_real = build_reverse_realization(self.realization)

        self.model = EXARCH(self.cfg).to(self.device)
        state = torch.load(run_dir / "ckpt.pt", map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.model.set_fragment_counts(len(self.inventory.closed), len(self.inventory.contexts))
        self.model.eval()

    def continue_prompt(
        self,
        prompt: str,
        *,
        temperature: float = 0.8,
        ext_temperature: float = 0.0,
        top_k: Optional[int] = 40,
        max_steps: int = 320,
        seed: Optional[int] = None,
    ):
        prefix_actions = None
        prefix_ext = None
        prefix_feats = None
        n_prompt_stmts = 0

        if prompt.strip():
            sents = prompt_to_sentences(prompt, self.lexicon, self.rev_real)
            roots = []
            for s in sents:
                roots.extend(sentence_to_trees(s, self.lexicon))
            if roots:
                seq = linearize(
                    roots,
                    self.model.acfg,
                    self.model.layout,
                    lexicon=self.lexicon,
                    fragments=self.inventory,
                    pieces=self.pieces,
                    use_copy=(self.cfg.max_copy > 0),
                    last_action=self.model.layout.NEXT,
                )
                # Keep room in block_size for generated continuation
                max_pref = max(16, self.cfg.block_size - 64)
                if len(seq.actions) <= max_pref:
                    prefix_actions = seq.actions
                    prefix_ext = seq.ext
                    prefix_feats = seq.feats
                    n_prompt_stmts = len(roots)

        t0 = time.time()
        g = self.model.generate(
            fragments=self.inventory,
            lexicon=self.lexicon,
            max_steps=max_steps,
            temperature=temperature,
            ext_temperature=ext_temperature,
            top_k=top_k,
            seed=seed,
            pieces=self.pieces,
            prefix_actions=prefix_actions,
            prefix_ext=prefix_ext,
            prefix_feats=prefix_feats,
        )
        elapsed = time.time() - t0

        all_stmts = [(trees, ys) for trees, ys in zip(g.statements, g.statement_yields)]
        if g.workspace:
            all_stmts.append((g.workspace, g.yields))
        cont_stmts = all_stmts[n_prompt_stmts:]
        rendered = []
        for trees, ys in cont_stmts:
            toks = [w for y in ys for w in realize_tokens(y, self.lexicon, self.realization)]
            rendered.append((pretty_detokenize(toks), [bracket(t, self.lexicon.lemma_string) for t in trees]))
        return rendered, len(g.actions), g.ended, elapsed


def main() -> int:
    ap = argparse.ArgumentParser(description="Interactive EXARCH Merge-tree continuation playground (CPU-ready)")
    ap.add_argument("--run", default=None, help="Path to logs/<run> directory (default: best TinyStories run)")
    ap.add_argument("--device", default="cpu", help="Device (default: cpu so GPU training stays untouched)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--ext-temperature", type=float, default=0.0, help="Word-order bit temperature (0 = greedy planar)")
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--max-steps", type=int, default=320)
    ap.add_argument("--trees", action="store_true", help="Display bracketed Merge syntax trees")
    ap.add_argument("--prompt", default=None, help="Run one prompt non-interactively and exit")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logs_dir = ROOT / "logs"
    run_dir = (ROOT / args.run) if args.run else pick_default_run(logs_dir)
    t0 = time.time()
    sess = ExarchSession(run_dir, device=args.device)
    print(
        f"[EXARCH] Loaded {run_dir.name} on {args.device} in {time.time() - t0:.1f}s "
        f"({sess.model.num_params(False):,} params | phi={sess.cfg.use_phi}:{sess.cfg.phi_combiner} | "
        f"{len(sess.lexicon.lemmas):,} lemmas)"
    )

    show_trees = bool(args.trees)
    temp = float(args.temperature)

    def _run_once(prompt_text: str, seed_val: Optional[int] = None) -> None:
        rendered, n_act, ended, dt = sess.continue_prompt(
            prompt_text,
            temperature=temp,
            ext_temperature=args.ext_temperature,
            top_k=args.top_k,
            max_steps=args.max_steps,
            seed=seed_val,
        )
        print(f"\n--- EXARCH ({n_act} actions, {len(rendered)} continuation stmts, ended={ended}, {dt:.2f}s) ---")
        if not rendered:
            print("  <no continuation emitted before END>")
        for text, trees in rendered:
            print(f"  {text}")
            if show_trees:
                for tr in trees:
                    print(f"      TREE: {tr}")
        print()

    if args.prompt is not None:
        _run_once(args.prompt, seed_val=args.seed)
        return 0

    print("Commands: /trees (toggle syntax trees) | /temp <val> | /free (unconditional) | /models | /model <substr> | /quit\n")
    while True:
        try:
            raw = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0
        if not raw:
            continue
        if raw in ("/quit", "/exit", "/q"):
            return 0
        if raw == "/trees":
            show_trees = not show_trees
            print(f"[EXARCH] Merge trees: {'ON' if show_trees else 'OFF'}")
            continue
        if raw.startswith("/temp "):
            try:
                temp = float(raw.split(None, 1)[1])
                print(f"[EXARCH] temperature = {temp}")
            except ValueError:
                print("[EXARCH] Usage: /temp 0.8")
            continue
        if raw == "/models":
            for r in discover_runs(logs_dir):
                mark = " *" if r == sess.run_dir else ""
                print(f"  - {r.name}{mark}")
            continue
        if raw.startswith("/model "):
            q = raw.split(None, 1)[1].strip()
            matches = [r for r in discover_runs(logs_dir) if q.lower() in r.name.lower()]
            if not matches:
                print(f"[EXARCH] No run matching {q!r}")
            else:
                sess = ExarchSession(matches[0], device=args.device)
                print(f"[EXARCH] Switched to {matches[0].name} (phi={sess.cfg.use_phi}:{sess.cfg.phi_combiner})")
            continue
        if raw == "/free":
            _run_once("")
            continue
        _run_once(raw)


if __name__ == "__main__":
    raise SystemExit(main())
