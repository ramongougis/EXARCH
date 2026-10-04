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
# prepare_tinystories.py — slice TinyStories, parse it with Stanza, write the annotation record
#
#   python tools/prepare_tinystories.py --split valid --n 2000
#   python tools/prepare_tinystories.py --split train --n 21197 --pilot 500     # time the parser first
#   python tools/prepare_tinystories.py --split train --n 21197
#
# Inputs : data/tinystories/raw/data/*.parquet (Hugging Face roneneldan/TinyStories, "default" config)
# Outputs: data/tinystories/<split>[_pilot].jsonl        raw stories (source of truth; char and byte counts)
#          data/tinystories/<split>[_pilot].conllu.zst   UD parses, one "# newdoc id" block per story
# Everything under data/ is gitignored. The parser is the analysis front end of README §3.A; its
# output is persisted and version-tagged here, never re-run implicitly.

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # tools/ scripts import core/ from the repo root
RAW = {
    "train": "data/train-00000-of-00004-2d5a1467fff1081b.parquet",
    "valid": "data/validation-00000-of-00001-869c898b519ad725.parquet",
}
PROCESSORS = "tokenize,mwt,pos,lemma,depparse"


def conllu_block(doc_id: str, doc, misc_offsets: bool = True) -> str:
    """One story as CoNLL-U: '# newdoc id', then per sentence '# sent_id', '# text' and token lines.
    Multiword tokens keep their range line, so the surface string is recoverable."""
    lines = [f"# newdoc id = {doc_id}"]
    for k, sent in enumerate(doc.sentences, 1):
        lines.append(f"# sent_id = {doc_id}.{k}")
        lines.append("# text = " + " ".join(sent.text.split()))
        for tok in sent.to_dict():
            tid = tok["id"]
            if isinstance(tid, (tuple, list)):
                # the range carries the token's own MISC (SpaceAfter): the words inside it do not
                lines.append(f"{tid[0]}-{tid[-1]}\t{tok.get('text', '_')}\t_\t_\t_\t_\t_\t_\t_\t{tok.get('misc') or '_'}")
                continue
            misc = tok.get("misc") or "_"
            if not misc_offsets:
                misc = "_"
            head = tok.get("head")
            lines.append("\t".join(str(v) if v not in (None, "") else "_" for v in (
                tid, tok.get("text"), tok.get("lemma"), tok.get("upos"), tok.get("xpos"), tok.get("feats"),
                head if head is not None else 0, tok.get("deprel"), "_", misc)))
        lines.append("")
    return "\n".join(lines) + "\n"


def recover_partial(path: Path):
    """Decompress a possibly truncated record (a crashed writer leaves an unfinished zstd frame) and
    keep every story block that is followed by another one, i.e. every block known to be complete.
    Returns (recovered text, index of the last complete story, or -1)."""
    import zstandard
    data = bytearray()
    with open(path, "rb") as fh:
        reader = zstandard.ZstdDecompressor().stream_reader(fh, read_across_frames=True)
        try:
            while True:
                chunk = reader.read(1 << 20)
                if not chunk:
                    break
                data.extend(chunk)
        except zstandard.ZstdError:
            pass  # truncated final frame: keep what decompressed
    text = data.decode("utf-8", "replace").replace("\r\n", "\n")   # records written before the LF fix carry CRLF
    starts = [m.start() for m in re.finditer(r"^# newdoc id = ", text, flags=re.M)]
    if len(starts) < 2:
        return "", -1
    keep = text[:starts[-1]]
    last = re.match(r"# newdoc id = \w+?_(\d+)", text[starts[-2]:starts[-1]])
    return keep, int(last.group(1))


def parse_chunk(nlp, chunk, torch_mod):
    """bulk_process with a CUDA out-of-memory fallback: free the cache and retry the chunk in halves."""
    oom_types = (getattr(torch_mod, "AcceleratorError", RuntimeError), RuntimeError)
    try:
        return nlp.bulk_process(chunk)
    except oom_types as e:
        if "out of memory" not in str(e) or len(chunk) == 1:
            raise
        torch_mod.cuda.empty_cache()
        time.sleep(5)
        mid = len(chunk) // 2
        print(f"  CUDA out of memory on {len(chunk)} stories: retrying as {mid} + {len(chunk) - mid}", flush=True)
        return parse_chunk(nlp, chunk[:mid], torch_mod) + parse_chunk(nlp, chunk[mid:], torch_mod)


def parse_to_record(texts, ids, out_dir: Path, tag: str, bounds, cpu: bool = False, resume: bool = False,
                    parse_texts=None) -> float:
    """Parse documents with Stanza into <out_dir>/<tag>.conllu.zst (one '# newdoc id' block each) and write
    <tag>.jsonl, the source of truth for char/byte counts, unless resuming. `bounds` lists the (start, end)
    document ranges of each bulk_process call (RAM-bound). `parse_texts`, when given, is what the parser
    reads instead of `texts` (e.g. paragraph breaks made explicit); MISC offsets then refer to it.
    The caller must import torch before pyarrow (Windows: pyarrow first breaks c10.dll init).
    Returns the parse wall time in seconds."""
    import torch
    import stanza
    from core.corpus import open_text

    parse_texts = texts if parse_texts is None else parse_texts
    conllu_path = out_dir / f"{tag}.conllu.zst"
    recovered, first = "", 0
    if resume and conllu_path.exists():
        recovered, last = recover_partial(conllu_path)
        first = last + 1
        print(f"resume: recovered {first} complete documents from {conllu_path.name}; continuing at document {first}")
    else:
        with open(out_dir / f"{tag}.jsonl", "w", encoding="utf-8") as fh:
            for sid, t in zip(ids, texts):
                fh.write(json.dumps({"id": sid, "text": t, "n_chars": len(t), "n_bytes": len(t.encode("utf-8"))}, ensure_ascii=False) + "\n")

    use_gpu = torch.cuda.is_available() and not cpu
    t0 = time.time()
    nlp = stanza.Pipeline("en", processors=PROCESSORS, use_gpu=use_gpu, download_method=None, verbose=False)
    print(f"stanza {stanza.__version__}, processors {PROCESSORS}, device {'cuda' if use_gpu else 'cpu'}, "
          f"pipeline ready in {time.time() - t0:.1f}s")

    n_sent = n_word = n_mwt = 0
    t_parse = 0.0
    with open_text(conllu_path, "w") as out:   # a single clean frame: recovered blocks first, then new ones
        if recovered:
            out.write(recovered)
            out.flush()
        for start, end in bounds:
            start = max(start, first)
            if start >= end:
                continue
            t1 = time.time()
            docs = parse_chunk(nlp, parse_texts[start:end], torch)
            t_parse += time.time() - t1
            for sid, doc in zip(ids[start:end], docs):
                n_sent += len(doc.sentences)
                n_word += doc.num_words
                n_mwt += doc.num_tokens - doc.num_words if doc.num_tokens > doc.num_words else 0
                out.write(conllu_block(sid, doc))
            out.flush()   # progress reaches the disk after every chunk, so a crash loses at most one chunk
            rate = n_word / max(t_parse, 1e-9)
            remaining = (len(texts) - end) / max(end - first, 1) * t_parse
            print(f"  {end:>6}/{len(texts)} docs | {n_sent:>7} sentences | {n_word:>8} words | "
                  f"{rate:,.0f} words/s | parse {t_parse:,.0f}s | eta {remaining:,.0f}s", flush=True)

    size = conllu_path.stat().st_size
    print(f"wrote {conllu_path} ({size / 1e6:.1f} MB zstd) and {tag}.jsonl")
    print(f"summary: {len(texts)} documents ({first} recovered, {len(texts) - first} parsed now: {n_sent} sentences, {n_word} words, "
          f"{n_mwt} multiword-token extra words); parse wall {t_parse:,.0f}s = {n_word / max(t_parse, 1e-9):,.0f} words/s, "
          f"{(len(texts) - first) / max(t_parse, 1e-9):.1f} documents/s")
    return t_parse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("train", "valid"), required=True)
    ap.add_argument("--n", type=int, required=True, help="number of stories to take from the start of the shard")
    ap.add_argument("--pilot", type=int, default=0, help="parse only this many stories and write *_pilot files")
    ap.add_argument("--chunk", type=int, default=128, help="stories per bulk_process call (RAM-bound)")
    ap.add_argument("--out", default="data/tinystories")
    ap.add_argument("--cpu", action="store_true", help="force the parser onto the CPU")
    ap.add_argument("--resume", action="store_true", help="recover complete stories from an existing (truncated) record and continue")
    args = ap.parse_args()

    import torch  # noqa: F401  must load before pyarrow on Windows (see parse_to_record)
    import pyarrow.parquet as pq

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw" / RAW[args.split]
    texts = pq.read_table(raw_path, columns=["text"]).column("text").to_pylist()[:args.n]
    tag = f"{args.split}_pilot" if args.pilot else args.split
    if args.pilot:
        texts = texts[:args.pilot]
    ids = [f"{args.split}_{i:06d}" for i in range(len(texts))]
    print(f"{args.split}: {len(texts)} stories from {raw_path.name}; "
          f"{sum(len(t) for t in texts):,} chars, {sum(len(t.encode('utf-8')) for t in texts):,} bytes")

    bounds = [(s, min(s + args.chunk, len(texts))) for s in range(0, len(texts), args.chunk)]
    t_parse = parse_to_record(texts, ids, out_dir, tag, bounds, cpu=args.cpu, resume=args.resume)
    if args.pilot:
        full = args.n
        print(f"projection for {full} stories at this rate: {full / max(len(texts), 1) * t_parse / 60:.1f} min (estimate)")


if __name__ == "__main__":
    sys.exit(main())
