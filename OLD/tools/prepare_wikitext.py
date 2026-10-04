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
# prepare_wikitext.py — slice WikiText-103 (raw) into articles, parse them with Stanza, write the annotation record
#
#   python tools/prepare_wikitext.py --split valid
#   python tools/prepare_wikitext.py --split train --match-jsonl data/tinystories/train.jsonl --pilot 20   # time the parser first
#   python tools/prepare_wikitext.py --split train --match-jsonl data/tinystories/train.jsonl
#
# Inputs : the Hugging Face datasets cache of wikitext / wikitext-103-raw-v1 (Arrow shards), found under
#          ~/.cache/huggingface/datasets or given with --arrow-dir
# Outputs: data/wikitext103/<split>[_pilot].jsonl and .conllu.zst, the same record format as prepare_tinystories.py
#
# A document is one article: the rows from its " = Title = " row up to the next title row, concatenated
# verbatim (HF rows end in "\n"; blank lines are empty rows). The .jsonl therefore holds the standard raw
# WT-103 text, and every bits/char figure is over it, headings and " @-@ " artifacts included. The parser
# reads each row detokenized (README §3.A item 5: " @-@ " → "-", " @,@ " → ",", " @.@ " → "."), rows
# separated by blank lines so a heading never runs into the next paragraph's sentence. surface.json names
# core.corpus.wikitext_surface, which maps that parsed text back to the raw format for the residue coder.
# --match-jsonl takes the shortest article prefix whose characters reach another record's total, for
# size-matched comparisons (e.g. against TinyStories 1%).

import argparse
import json
import re
import sys
from pathlib import Path

from prepare_tinystories import parse_to_record   # also puts the repo root on sys.path
from core.corpus import wikitext_detokenize

ROOT = Path(__file__).resolve().parent.parent
HF_DATASETS = Path.home() / ".cache" / "huggingface" / "datasets"
SPLIT_GLOB = {"train": "wikitext-train-*.arrow", "valid": "wikitext-validation.arrow", "test": "wikitext-test.arrow"}
TITLE = re.compile(r"^ = [^=].* = \n$")


def find_arrow_dir() -> Path:
    for d in sorted(HF_DATASETS.glob("*wikitext*/wikitext-103-raw-v1/*/*")):
        if (d / "wikitext-validation.arrow").exists():
            return d
    raise FileNotFoundError(f"no wikitext-103-raw-v1 Arrow cache under {HF_DATASETS}: run "
                            f"datasets.load_dataset('wikitext', 'wikitext-103-raw-v1') once, or pass --arrow-dir")


def read_articles(paths):
    """Yield each article as its list of raw rows, in corpus order (an article may span two shards)."""
    import pyarrow as pa
    rows = []
    for path in paths:
        with pa.memory_map(str(path)) as src:
            for batch in pa.ipc.open_stream(src):
                for row in batch.column("text").to_pylist():
                    if TITLE.match(row):
                        if rows:
                            yield rows
                        rows = [row]
                    elif rows:
                        rows.append(row)
                    elif row.strip():
                        raise ValueError(f"text before the first article title in {path.name}: {row[:60]!r}")
    if rows:
        yield rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=tuple(SPLIT_GLOB), required=True)
    ap.add_argument("--n", type=int, default=0, help="take this many articles from the start (0 = all)")
    ap.add_argument("--match-jsonl", default=None,
                    help="take the shortest article prefix whose characters reach this .jsonl record's total")
    ap.add_argument("--pilot", type=int, default=0, help="parse only this many articles and write *_pilot files")
    ap.add_argument("--chunk-words", type=int, default=27000,
                    help="words per bulk_process call (RAM-bound; about TinyStories' 128 stories)")
    ap.add_argument("--out", default="data/wikitext103")
    ap.add_argument("--arrow-dir", default=None, help="directory holding the wikitext-103-raw-v1 Arrow shards")
    ap.add_argument("--cpu", action="store_true", help="force the parser onto the CPU")
    ap.add_argument("--resume", action="store_true", help="recover complete articles from an existing (truncated) record and continue")
    args = ap.parse_args()

    import torch  # noqa: F401  must load before pyarrow on Windows (see parse_to_record)

    arrow_dir = Path(args.arrow_dir) if args.arrow_dir else find_arrow_dir()
    paths = sorted(arrow_dir.glob(SPLIT_GLOB[args.split]))
    target = None
    if args.match_jsonl:
        with open(ROOT / args.match_jsonl, encoding="utf-8") as fh:
            target = sum(json.loads(line)["n_chars"] for line in fh)

    texts, parse_texts, chars = [], [], 0
    for rows in read_articles(paths):
        texts.append("".join(rows))
        parse_texts.append("\n\n".join(wikitext_detokenize(r.strip()) for r in rows if r.strip()))
        chars += len(texts[-1])
        if (args.n and len(texts) >= args.n) or (target is not None and chars >= target):
            break
    print(f"{args.split}: {len(texts)} articles from {arrow_dir} ({', '.join(p.name for p in paths)}); "
          f"{chars:,} chars, {sum(len(t.encode('utf-8')) for t in texts):,} bytes"
          + (f"; size-matched to {target:,} chars of {args.match_jsonl}" if target is not None else ""))

    full_words = sum(len(t.split()) for t in parse_texts)
    tag = f"{args.split}_pilot" if args.pilot else args.split
    if args.pilot:
        texts, parse_texts = texts[:args.pilot], parse_texts[:args.pilot]
    ids = [f"{args.split}_{i:06d}" for i in range(len(texts))]

    bounds, start, words = [], 0, 0
    for i, t in enumerate(parse_texts):
        w = len(t.split())
        if i > start and words + w > args.chunk_words:
            bounds.append((start, i))
            start, words = i, 0
        words += w
    bounds.append((start, len(parse_texts)))

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "surface.json", "w", encoding="utf-8") as fh:
        json.dump({"surface": "wikitext", "parser_reads": "detokenized rows (@-@ @,@ @.@ joined), separated by blank lines"}, fh)
    t_parse = parse_to_record(texts, ids, out_dir, tag, bounds, cpu=args.cpu, resume=args.resume, parse_texts=parse_texts)
    if args.pilot:
        pilot_words = sum(len(t.split()) for t in parse_texts)
        print(f"projection for the full slice ({full_words:,} whitespace words) at this rate: "
              f"{full_words / max(pilot_words, 1) * t_parse / 60:.1f} min (estimate)")


if __name__ == "__main__":
    sys.exit(main())
