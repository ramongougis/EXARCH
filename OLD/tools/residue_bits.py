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
# tools/residue_bits.py — complete bits/char for an existing E run: E's code length plus the residue coder
#
#   python tools/residue_bits.py --run logs/<E run> --data data/tinystories
#
# Fits core.residue.ResidueCoder on the training annotations with the run's lexicon and action caps
# (what E actually emitted), codes every validation document, and writes <run>/residue.json with the
# per-stream residue, the exact-rebuild rates and the complete bits/char (E + residue). The residue
# depends on the annotations and the caps only, not on E's weights.

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # tools/ scripts import core/ and model.py from the repo root

from core.corpus import Lexicon, load_surface, read_conllu
from core.residue import STREAMS, ResidueCoder
from model import EXARCHConfig


def documents(data_dir: Path, split: str):
    """Stream (sentences, original text) per document, in record order."""
    texts = {}
    with open(data_dir / f"{split}.jsonl", encoding="utf-8") as fh:
        for line in fh:
            j = json.loads(line)
            texts[j["id"]] = j["text"]
    cur, sents = None, []
    for s in read_conllu(data_dir / f"{split}.conllu.zst"):
        if s.doc_id != cur and sents:
            yield sents, texts[cur]
            sents = []
        cur = s.doc_id
        sents.append(s)
    if sents:
        yield sents, texts[cur]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="logs/<run> of train.py (config.json, lexicon.json, stats.json)")
    ap.add_argument("--data", default="data/tinystories")
    ap.add_argument("--train-name", default="train")
    ap.add_argument("--valid-name", default="valid")
    ap.add_argument("--order-docs", type=int, default=5000, help="training documents used to fit the order stream")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    run, data_dir = ROOT / args.run, ROOT / args.data
    cfg = EXARCHConfig.from_json(run / "config.json")
    stats = json.load(open(run / "stats.json", encoding="utf-8"))
    lexicon = Lexicon.load(run / "lexicon.json")
    coder = ResidueCoder(lexicon, cfg.n_lemma_actions, cfg.n_feats_actions, cfg.max_spell_bytes, load_surface(data_dir),
                         cfg.movement_index)
    t0 = time.time()
    coder.fit(documents(data_dir, args.train_name), order_docs=args.order_docs)
    print(f"fitted on {args.data}/{args.train_name} in {time.time() - t0:.0f}s "
          f"(caps: lemma {cfg.n_lemma_actions}, feats {cfg.n_feats_actions}, spell {cfg.max_spell_bytes} bytes)")

    t0 = time.time()
    total = Counter()
    n_docs = n_exact = chars = 0
    for sents, text in documents(data_dir, args.valid_name):
        nats, exact = coder.cost(sents, text)
        total.update(nats)
        n_docs += 1
        n_exact += exact
        chars += len(text)
    residue = sum(total[s] for s in STREAMS)
    e_nats = stats["valid_nats_action"] + stats["valid_nats_ext"]
    if chars != stats["valid_chars"]:
        raise ValueError(f"valid chars {chars} differ from the run's {stats['valid_chars']} (different data?)")
    bpc = lambda n: n / math.log(2) / chars
    out = {
        "run": run.name, "data": args.data, "valid_chars": chars, "documents": n_docs, "documents_rebuilt_exactly": n_exact,
        "residue_nats": {s: total[s] for s in STREAMS}, "residue_bits_per_char": {s: bpc(total[s]) for s in STREAMS},
        "residue_bits_per_char_total": bpc(residue), "e_bits_per_char": bpc(e_nats),
        "complete_bits_per_char": bpc(e_nats + residue), "residue_share_of_bits": residue / (e_nats + residue),
    }
    with open(run / "residue.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"coded {n_docs} documents in {time.time() - t0:.0f}s; rebuilt exactly before receipts: {n_exact}/{n_docs}")
    print("residue bits/char: " + ", ".join(f"{s} {out['residue_bits_per_char'][s]:.4f}" for s in STREAMS)
          + f" = {out['residue_bits_per_char_total']:.4f} ({out['residue_share_of_bits']:.1%} of all bits)")
    print(f"E (derivation + externalization) {out['e_bits_per_char']:.4f} + residue {out['residue_bits_per_char_total']:.4f} "
          f"= COMPLETE {out['complete_bits_per_char']:.4f} bits/char; wrote {run / 'residue.json'}")


if __name__ == "__main__":
    main()
