# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""scripts/build_exarch_shards.py — Fetch, UD-parse (CoNLL-U), and Pure-CPU Hopf-Index New EXARCH Shards.

Supports two high-impact corpus shards (each producing a portable `.pkl.zst` 0-parameter shard):
  1. `dialogue` : Clean English conversational Q&A + assistant/dialogue turns (OASST1 + DailyDialog),
                  enabling FederatedHopfEngine to route casual chat & Q&A to dialogue trees!
  2. `wt103_500k`: 5x scaled detokenized WikiText-103 (~500K Merge trees, ~18% of full WT-103)
                  to push encyclopedic prose past the Hybrid LOO-WB-3 crossover!

Note: Stanza UD parsing is strictly an offline front-end preprocessor producing CoNLL-U trees
(can use GPU for 10x faster preprocessing); EXARCH itself remains 100% zero-neural-parameter pure CPU.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import sys
import time
from pathlib import Path
from typing import Iterable, List

EXARCH_ROOT = Path(__file__).resolve().parent.parent
if str(EXARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(EXARCH_ROOT))


def _detok_wt(text: str) -> str:
    text = text.replace(" @-@ ", "-").replace(" @.@ ", ".").replace(" @,@ ", ",")
    text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    text = re.sub(r"\s+('s|n't|'re|'ve|'ll|'d|'m)\b", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _split_clean_sentences(text: str, min_words: int = 4, max_words: int = 34) -> List[str]:
    out: List[str] = []
    # Remove markdown code blocks / URLs / boilerplate bullets
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"https?://\S+", "", text)
    for line in text.splitlines():
        line = re.sub(r"^\s*[-*•\d.)]+\s*", "", line).strip()
        if not line or line.startswith("=") or line.startswith("#") or line.startswith("|"):
            continue
        for chunk in re.split(r"(?<=[.!?])\s+", line):
            s = re.sub(r"\s+", " ", chunk).strip()
            if not s or len(s) < 12 or len(s) > 260:
                continue
            words = s.split()
            if not (min_words <= len(words) <= max_words):
                continue
            if sum(ch.isalpha() for ch in s) < 0.60 * len(s):
                continue
            if s[-1] not in ".!?":
                s = s + "."
            out.append(s)
    return out


def collect_dialogue_sentences(max_sents: int = 160000) -> List[str]:
    from datasets import load_dataset

    sents: List[str] = []
    seen: set = set()

    def _add(txt: str) -> bool:
        for s in _split_clean_sentences(txt, min_words=3, max_words=32):
            key = s.lower()
            if key not in seen:
                seen.add(key)
                sents.append(s)
                if len(sents) >= max_sents:
                    return True
        return False

    # 1. OpenAssistant OASST1 (high-quality English human + assistant conversational turns)
    print("[Dialogue] Fetching OpenAssistant/oasst1 (English turns)...", flush=True)
    ds_oa = load_dataset("OpenAssistant/oasst1", split="train")
    for row in ds_oa:
        if row.get("lang") != "en":
            continue
        if _add(str(row.get("text", ""))):
            break
    print(f"  [OASST1] Collected {len(sents):,} clean English dialogue/Q&A sentences", flush=True)

    # 2. DailyDialog or EmpatheticDialogues fallback for crisp natural greetings & everyday conversation
    if len(sents) < max_sents:
        for ds_name, split_name, field_fn in [
            ("facebook/empathetic_dialogues", "train", lambda r: str(r.get("utterance", "")).replace("_comma_", ",")),
            ("roskoN/dailydialog", "train", lambda r: " ".join(r.get("utterances", []))),
        ]:
            if len(sents) >= max_sents:
                break
            try:
                print(f"[Dialogue] Fetching {ds_name}...", flush=True)
                ds = load_dataset(ds_name, split=split_name)
                for row in ds:
                    if _add(field_fn(row)):
                        break
                print(f"  [{ds_name}] Total clean sentences: {len(sents):,}", flush=True)
            except Exception as e:
                print(f"  [Skip {ds_name}]: {e}", flush=True)

    return sents[:max_sents]


def collect_wt103_sentences(max_sents: int = 500000) -> List[str]:
    from datasets import load_dataset

    print(f"[WT-103] Fetching Salesforce/wikitext (wikitext-103-raw-v1, target={max_sents:,} sents)...", flush=True)
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    sents: List[str] = []
    for row in ds:
        raw = str(row.get("text", "")).strip()
        if not raw or raw.startswith("="):
            continue
        clean = _detok_wt(raw)
        for s in _split_clean_sentences(clean, min_words=5, max_words=34):
            sents.append(s)
            if len(sents) >= max_sents:
                return sents
    return sents


def parse_to_conllu_zst(sentences: List[str], out_path: Path, batch_size: int = 256, use_gpu: bool = True) -> None:
    import stanza
    import zstandard as zstd

    stanza_dir = os.environ.get("STANZA_RESOURCES_DIR", "").strip() or None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Stanza] Initializing English UD parser (use_gpu={use_gpu}, dir={stanza_dir or 'default'}) for {len(sentences):,} sentences...", flush=True)
    pipe_kw = dict(
        processors="tokenize,mwt,pos,lemma,depparse",
        tokenize_no_ssplit=True,
        use_gpu=use_gpu,
        batch_size=batch_size,
        download_method=stanza.DownloadMethod.NONE,
        verbose=False,
    )
    if stanza_dir:
        pipe_kw["model_dir"] = stanza_dir
    nlp = stanza.Pipeline("en", **pipe_kw)

    t0 = time.perf_counter()
    cctx = zstd.ZstdCompressor(level=6)
    written = 0
    chunk_sz = 1000

    with out_path.open("wb") as raw_fh:
        with cctx.stream_writer(raw_fh) as zw:
            tw = io.TextIOWrapper(zw, encoding="utf-8", newline="\n")
            for start in range(0, len(sentences), chunk_sz):
                chunk = sentences[start : start + chunk_sz]
                doc = nlp("\n\n".join(chunk))
                for s in doc.sentences:
                    if not (2 <= len(s.words) <= 36):
                        continue
                    written += 1
                    tw.write(f"# sent_id = {written}\n")
                    tw.write(f"# text = {s.text}\n")
                    for w in s.words:
                        feats = w.feats if w.feats else "_"
                        lemma = w.lemma if w.lemma else w.text
                        upos = w.upos if w.upos else "X"
                        deprel = w.deprel if w.deprel else "dep"
                        tw.write(f"{w.id}\t{w.text}\t{lemma}\t{upos}\t_\t{feats}\t{w.head}\t{deprel}\t_\t_\n")
                    tw.write("\n")
                if (start + chunk_sz) % 10000 < chunk_sz or (start + chunk_sz) >= len(sentences):
                    dt = time.perf_counter() - t0
                    rate = written / max(dt, 1e-3)
                    print(f"  [Stanza] {written:,}/{len(sentences):,} sents parsed ({rate:.1f} sents/s, {dt:.0f}s elapsed)", flush=True)
            tw.flush()
    print(f"[Stanza] Saved {written:,} UD trees -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def build_hopf_shard(conllu_path: Path, out_pkl_zst: Path, max_sentences: Optional[int] = None) -> None:
    from engine.subtree_index import HopfSubtreeIndex

    t0 = time.perf_counter()
    limit = max_sentences if (max_sentences is not None and max_sentences > 0) else None
    print(f"[EXARCH CPU Indexer] Building 0-parameter HopfSubtreeIndex from {conllu_path.name} (limit={limit})...", flush=True)
    index = HopfSubtreeIndex.build_from_conllu(conllu_path, max_sentences=limit)
    index.save(out_pkl_zst)
    print(
        f"[EXARCH CPU Indexer] Saved {out_pkl_zst} ({out_pkl_zst.stat().st_size / 1e6:.1f} MB) | "
        f"{len(index.sentences):,} Merge trees | {len(index.donors):,} donors in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", choices=["dialogue", "wt103_500k"], required=True)
    ap.add_argument("--max-sents", type=int, default=0)
    ap.add_argument("--cpu-parse", action="store_true")
    ap.add_argument("--fetch-only", action="store_true", help="Only fetch & save clean sentences to raw_sents.txt")
    ap.add_argument("--skip-parse", action="store_true")
    args = ap.parse_args()

    if args.shard == "dialogue":
        n_tgt = args.max_sents or 150000
        raw_txt = EXARCH_ROOT / "data" / "dialogue" / "raw_sents.txt"
        conllu_p = EXARCH_ROOT / "data" / "dialogue" / "train.conllu.zst"
        out_p = EXARCH_ROOT / "artifacts" / "dialogue_hopf.pkl.zst"
        if args.fetch_only:
            sents = collect_dialogue_sentences(max_sents=n_tgt)
            raw_txt.parent.mkdir(parents=True, exist_ok=True)
            raw_txt.write_text("\n".join(sents), encoding="utf-8")
            print(f"[Fetch] Saved {len(sents):,} dialogue sentences -> {raw_txt}", flush=True)
            return
        if not args.skip_parse or not conllu_p.exists():
            sents = (
                [ln for ln in raw_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if raw_txt.exists()
                else collect_dialogue_sentences(max_sents=n_tgt)
            )
            parse_to_conllu_zst(sents, conllu_p, use_gpu=not args.cpu_parse)
        build_hopf_shard(conllu_p, out_p, max_sentences=None)
    else:
        n_tgt = args.max_sents or 500000
        raw_txt = EXARCH_ROOT / "data" / "wikitext103_500k" / "raw_sents.txt"
        conllu_p = EXARCH_ROOT / "data" / "wikitext103_500k" / "train.conllu.zst"
        out_p = EXARCH_ROOT / "artifacts" / "wt103_500k_hopf.pkl.zst"
        if args.fetch_only:
            sents = collect_wt103_sentences(max_sents=n_tgt)
            raw_txt.parent.mkdir(parents=True, exist_ok=True)
            raw_txt.write_text("\n".join(sents), encoding="utf-8")
            print(f"[Fetch] Saved {len(sents):,} WT-103 sentences -> {raw_txt}", flush=True)
            return
        if not args.skip_parse or not conllu_p.exists():
            sents = (
                [ln for ln in raw_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if raw_txt.exists()
                else collect_wt103_sentences(max_sents=n_tgt)
            )
            parse_to_conllu_zst(sents, conllu_p, use_gpu=not args.cpu_parse)
        build_hopf_shard(conllu_p, out_p, max_sentences=None)
    print(f"SHARD_BUILD_OK:{args.shard}", flush=True)


if __name__ == "__main__":
    main()
