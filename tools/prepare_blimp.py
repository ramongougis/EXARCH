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
# tools/prepare_blimp.py — BLiMP minimal pairs for the Phase 3 probe, parsed like the training corpora
#
#   python tools/prepare_blimp.py                       # the structural fields (syntax, syntax_semantics)
#   python tools/prepare_blimp.py --fields all --cpu
#
# README Phase 3 judges φ on "BLiMP structural subsets". Structural is taken from BLiMP's own taxonomy
# (Warstadt et al. 2020, the `field` of every subset), not hand-picked: syntax (argument structure,
# ellipsis, filler-gap, island effects) and syntax_semantics (binding, control/raising). Every sentence
# becomes a one-statement document, parsed by the same Stanza pipeline as training (parse_to_record),
# so model E scores it exactly as it scores held-out text.
# Outputs: data/blimp/pairs.jsonl (subset, field, phenomenon, pair id, the two document ids),
#          data/blimp/blimp.jsonl + blimp.conllu.zst (the sentences).

import argparse
import json
import sys
from pathlib import Path

from prepare_tinystories import parse_to_record   # also puts the repo root on sys.path

ROOT = Path(__file__).resolve().parent.parent
STRUCTURAL = ("syntax", "syntax_semantics")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", default="structural", help="'structural' (syntax, syntax_semantics) or 'all'")
    ap.add_argument("--out", default="data/blimp")
    ap.add_argument("--cpu", action="store_true", help="force the parser onto the CPU")
    ap.add_argument("--chunk", type=int, default=512, help="sentences per bulk_process call")
    ap.add_argument("--limit", type=int, default=0, help="only the first N pairs of every subset (quick checks)")
    args = ap.parse_args()

    import torch  # noqa: F401  must load before pyarrow (datasets) on Windows (see parse_to_record)
    from datasets import get_dataset_config_names, load_dataset

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    texts, ids, pairs = [], [], []
    for subset in get_dataset_config_names("nyu-mll/blimp"):
        d = load_dataset("nyu-mll/blimp", subset, split="train")
        if args.fields != "all" and d[0]["field"] not in STRUCTURAL:
            continue
        for row in d:
            if args.limit and row["pair_id"] >= args.limit:
                continue
            good, bad = f"{subset}_{row['pair_id']:04d}_good", f"{subset}_{row['pair_id']:04d}_bad"
            texts += [row["sentence_good"], row["sentence_bad"]]
            ids += [good, bad]
            pairs.append({"subset": subset, "field": row["field"], "phenomenon": row["linguistics_term"],
                          "pair_id": row["pair_id"], "good": good, "bad": bad})
    with open(out_dir / "pairs.jsonl", "w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p) + "\n")
    subsets = sorted({p["subset"] for p in pairs})
    print(f"BLiMP: {len(pairs):,} pairs from {len(subsets)} subsets ({args.fields}): "
          f"{', '.join(sorted({p['phenomenon'] for p in pairs}))}")
    bounds = [(s, min(s + args.chunk, len(texts))) for s in range(0, len(texts), args.chunk)]
    parse_to_record(texts, ids, out_dir, "blimp", bounds, cpu=args.cpu)


if __name__ == "__main__":
    sys.exit(main())
