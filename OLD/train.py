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
# train.py — train and evaluate model E on a parsed story corpus
#
#   python train.py --data data/tinystories --override recipes/tinystories_1pct.json --run tinystories_1pct
#   python train.py --data data/wikitext103 --override recipes/tinystories_1pct.json --run wt103_tsmatched
#
# Reads <data>/train.conllu.zst + train.jsonl and valid.conllu.zst + valid.jsonl (tools/prepare_tinystories.py,
# tools/prepare_wikitext.py; a story is one document, i.e. one article on WikiText-103),
# builds the lexicon, realization table and fragment inventory from the training parses, linearizes
# stories into action sequences (statements separated by NEXT), trains E, and reports:
#   - held-out code length in bits/char of the ORIGINAL story text: E's part (derivation +
#     externalization) plus the residue coder's (core/residue.py: surface forms, spacing, non-planar
#     order, receipts), whose sum is the COMPLETE number comparable to a token baseline.
#   - word order as a planar embedding (one order bit per vertex, MCB §1.12–1.13): the share of
#     statements whose surface order is rebuilt exactly from the bits, and the residue vertices.
#   - Phase 1 statistics: fragment coverage, deduplication ratio, hash reproducibility, residue counts.
# Writes logs/<run>_<timestamp>/{log.txt, config.json, stats.json, lexicon.json, realization.json,
# fragments.json, ckpt.pt}; only log.txt, config.json and stats.json are meant to be committed.

import argparse
import gc
import json
import math
import random
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from core.actions import (
    ActionLayout, FragmentInventory, LinearizationError, PieceTable, collate_arrays, linearize, sequence_to_arrays,
    split_at_statements, statement_groups,
)
from core.corpus import Lexicon, RealizationTable, group_by_document, load_surface, read_conllu, realize_tokens, sentence_to_trees
from core.merge import Dag, bracket
from core.phi import ConstituentTable
from core.residue import STREAMS, ResidueCoder
from model import EXARCH, EXARCHConfig, bits_per_char

ROOT = Path(__file__).resolve().parent
LN2 = math.log(2)


class Tee:
    def __init__(self, path: Path):
        self.fh = open(path, "a", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.fh.write(s)
        self.fh.flush()

    def flush(self):
        self.stdout.flush()
        self.fh.flush()


def load_split(data_dir: Path, split: str):
    sents = list(read_conllu(data_dir / f"{split}.conllu.zst"))
    stories = group_by_document(sents)
    meta = {}
    with open(data_dir / f"{split}.jsonl", encoding="utf-8") as fh:
        for line in fh:
            j = json.loads(line)
            meta[j["id"]] = j
    missing = [k for k in stories if k not in meta]
    if missing:
        raise ValueError(f"{len(missing)} parsed stories missing from {split}.jsonl, e.g. {missing[:3]}")
    return sents, stories, meta


def iter_trees(stories, lexicon):
    for sid, sents in stories.items():
        for s in sents:
            yield from sentence_to_trees(s, lexicon)


def build_sequences(stories, lexicon, inventory, acfg, layout, block_size, split, table=None, pieces=None):
    """Linearize every story (statements separated by NEXT), split at statement boundaries to
    block_size, and keep compact arrays only (plus stack-top ids interned in `table`, for φ).
    With COPY (max_copy > 0) each piece is re-linearized from the fresh state so a copy never
    reaches across a cut; the copy-free sequence fixes the cuts (copies only shorten a piece).
    Returns (arrays, stats, story lengths in trained actions, kept_story_ids)."""
    arrays: List[Dict[str, np.ndarray]] = []
    st: Counter = Counter()
    lengths: List[int] = []
    kept_story_ids: List[str] = []
    t0 = time.time()
    for k, (sid, sents) in enumerate(stories.items(), 1):
        roots = []
        for s in sents:
            trees = sentence_to_trees(s, lexicon)
            st["multi_root_sentences"] += int(len(trees) > 1)
            roots.extend(trees)
        try:
            seq = linearize(roots, acfg, layout, lexicon=lexicon, fragments=inventory, pieces=pieces, use_copy=False)
            if acfg.max_copy > 0:
                groups, dropped = statement_groups(seq, block_size)
                parts = [linearize([roots[i] for i in g], acfg, layout, lexicon=lexicon, fragments=inventory, pieces=pieces,
                                   last_action=layout.END if g[-1] == len(roots) - 1 else layout.NEXT) for g in groups]
                if any(len(p) > block_size for p in parts):
                    raise LinearizationError("a piece re-linearized with COPY outgrew block_size")
            else:
                parts, dropped = split_at_statements(seq, block_size)
        except LinearizationError:
            st["stories_failed"] += 1
            continue
        if parts:
            kept_story_ids.append(sid)
        # structure is the same with or without COPY: story-level counts come from the copy-free sequence
        st["stories"] += 1
        st["statements"] += seq.n_statements
        st["statements_exact_order"] += seq.n_statements_exact
        st["nodes"] += seq.n_nodes
        st["nodes_covered_by_fragments"] += seq.n_fragment_nodes
        st["inexpressible_nodes"] += seq.n_inexpressible
        st["im_moves"] += seq.n_moves
        st["spell_truncated"] += seq.n_spell_truncated
        st["feats_overflow"] += seq.n_feats_overflow
        for p in parts:                         # action counts: what is actually trained on
            for a, e, f in zip(p.actions, p.ext, p.feats):
                kind = layout.kind(a)[0]
                if f >= 0:                      # factorized leaves: the lemma-completing action carries the bundle
                    st["leaves"] += 1
                if kind in ("FRAG", "CTX"):
                    st[f"{kind}_actions"] += 1
                elif kind == "UNK":
                    st["unk_leaves"] += 1
                elif kind == "COPY":
                    st["copy_leaves"] += 1
                elif kind == "BYTE":
                    st["spell_actions"] += 1
                elif kind == "FEATS":
                    st["leaves"] += 1
                if e is not None and e >= 0:
                    st["order_bits"] += 1
                    st["order_bits_dep_after"] += e
        n_actions = sum(len(p) for p in parts)
        st["actions"] += n_actions
        lengths.append(n_actions)
        st["statements_dropped"] += dropped
        st["pieces"] += len(parts)
        arrays.extend(sequence_to_arrays(p, table) for p in parts)
        if k % 2000 == 0:
            print(f"  {split}: {k}/{len(stories)} stories linearized ({time.time() - t0:.0f}s)", flush=True)
    return arrays, st, lengths, kept_story_ids


def to_device(batch, device):
    return {k: v.to(device) if k == "phi_plan" else v.to(device, non_blocking=True) for k, v in batch.items()}


def run_batch(model, batch):
    return model(batch["x"], batch["state_ids"], batch["y"], batch["ext_targets"],
                 phi_plan=batch.get("phi_plan"), phi_top=batch.get("phi_top"),
                 feats_in=batch.get("feats_in"), feats_y=batch.get("feats_y"))


@torch.no_grad()
def evaluate(model, arrays, collate_fn, device, batch_size, use_amp):
    """Valid code lengths: (derivation nats, order-bit nats, derivation choices, order bits, of which bundle
    nats, bundle choices). With factorized leaves the bundles are part of the derivation: they replace the
    FEATS actions, so the derivation totals include them and stay comparable across layouts."""
    model.eval()
    order = sorted(range(len(arrays)), key=lambda i: arrays[i]["actions"].shape[0])
    nats_a = nats_e = nats_f = 0.0
    n_a = n_e = n_f = 0
    for i in range(0, len(order), batch_size):
        batch = to_device(collate_fn([arrays[j] for j in order[i:i + batch_size]]), device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = run_batch(model, batch)
        nats_a += float(out["nats_action"]) + float(out["nats_feats"])
        nats_e += float(out["nats_ext"])
        nats_f += float(out["nats_feats"])
        n_a += int(out["n_action_targets"]) + int(out["n_feats_targets"])
        n_e += int(out["n_ext_targets"])
        n_f += int(out["n_feats_targets"])
    model.train()
    return nats_a, nats_e, n_a, n_e, nats_f, n_f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tinystories")
    ap.add_argument("--train-name", default="train", help="basename of <data>/<name>.conllu.zst + .jsonl")
    ap.add_argument("--valid-name", default="valid")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--override", default=None, help="JSON file or inline JSON applied over --config")
    ap.add_argument("--run", default="exarch")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step (effective batch = batch-size × grad-accum; for VRAM)")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-frac", type=float, default=0.10, help="linear warmup fraction (AdamW; WaveletLM's 30% rule is for its Adagrad/fp16 setup)")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--fragment-sketch-bits", type=int, default=23, help="count-min sketch size for fragment counting (0 = exact, memory-hungry on large corpora)")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run_dir = ROOT / "logs" / f"{args.run}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(run_dir / "log.txt")
    print(f"EXARCH train.py | {datetime.now().isoformat(timespec='seconds')} | run {run_dir.name}")
    print("args:", json.dumps(vars(args)))

    overrides = None
    if args.override:
        p = ROOT / args.override
        overrides = {k: v for k, v in (json.load(open(p, encoding="utf-8")) if p.exists() else json.loads(args.override)).items() if not k.startswith("_")}
    cfg = EXARCHConfig.from_json(ROOT / args.config, overrides)
    device = torch.device(args.device)
    use_amp = device.type == "cuda"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        print("device:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB; fp16 autocast")

    # ---- corpus → lexicon, realization, fragments ---------------------------------------------
    data_dir = ROOT / args.data
    t0 = time.time()
    train_sents, train_stories, train_meta = load_split(data_dir, args.train_name)
    valid_sents, valid_stories, valid_meta = load_split(data_dir, args.valid_name)
    print(f"loaded train: {len(train_stories)} stories, {len(train_sents)} sentences, {sum(len(s) for s in train_sents)} tokens; "
          f"valid: {len(valid_stories)} stories, {len(valid_sents)} sentences, {sum(len(s) for s in valid_sents)} tokens ({time.time() - t0:.0f}s)")

    lexicon = Lexicon.build(train_sents)
    n_train_lemmas, n_train_feats = len(lexicon.lemmas), len(lexicon.feats)
    realization = RealizationTable().build(train_sents)
    # the action vocabulary never exceeds what training saw, so appended (held-out) items always spell out
    cfg.n_lemma_actions = min(cfg.n_lemma_actions, n_train_lemmas)
    cfg.n_feats_actions = min(cfg.n_feats_actions, n_train_feats)
    appended_l = appended_f = 0
    for s in valid_sents:
        for t in s.tokens:
            appended_l += int(lexicon.lemma_rank(t.lemma) == 0 and t.lemma != "<unk>")
            lexicon.add_lemma(t.lemma)
            appended_f += int(lexicon.feats_rank(t.feats) == 0 and t.feats != "_")
            lexicon.add_feats(t.feats)
    print(f"lexicon: {n_train_lemmas} lemmas, {n_train_feats} feature bundles from training; "
          f"valid appended {appended_l} lemmas and {appended_f} bundles; action caps lemma={cfg.n_lemma_actions} feats={cfg.n_feats_actions}")
    pieces = None
    if cfg.n_spell_pieces > 0:
        t0 = time.time()
        spelled = [lexicon.lemma_string(r).encode("utf-8")[:cfg.max_spell_bytes] for r in range(1, n_train_lemmas)]
        pieces = PieceTable.train(spelled, cfg.n_spell_pieces)
        cfg.n_spell_pieces = len(pieces.merges)         # the action space holds exactly the pieces learned
        rare = [lexicon.lemma_string(r).encode("utf-8")[:cfg.max_spell_bytes] for r in range(cfg.n_lemma_actions, len(lexicon.lemmas))]
        print(f"spelling pieces: {len(pieces.merges)} BPE merges over {len(spelled)} training lemma types ({time.time() - t0:.0f}s); "
              f"a lemma past the cap spells in {sum(len(pieces.encode(b)) for b in rare) / max(1, len(rare)):.2f} pieces on average "
              f"(bytes: {sum(len(b) for b in rare) / max(1, len(rare)):.2f}) over {len(rare)} such lemma types")

    t0 = time.time()
    inventory = FragmentInventory.build(iter_trees(train_stories, lexicon), max_depth=cfg.fragment_max_depth,
                                        min_count=cfg.fragment_min_count, max_closed=cfg.n_closed_fragments,
                                        max_contexts=cfg.n_context_fragments, max_internal=cfg.max_nodes_per_action,
                                        sketch_bits=args.fragment_sketch_bits)
    print(f"fragments: {len(inventory.closed)} closed + {len(inventory.contexts)} contexts (depth ≤ {cfg.fragment_max_depth}, "
          f"count ≥ {cfg.fragment_min_count}, {'count-min sketch 2×2^%d' % args.fragment_sketch_bits if args.fragment_sketch_bits else 'exact counts'}) "
          f"in {time.time() - t0:.0f}s; most frequent closed: "
          + "; ".join(f"{bracket(f, lexicon.lemma_string)}×{c}" for f, c in zip(inventory.closed[:3], inventory.closed_counts[:3])))
    # the action space holds exactly the fragments that exist (no empty FRAG/CTX slots)
    cfg.n_closed_fragments, cfg.n_context_fragments = len(inventory.closed), len(inventory.contexts)

    # Phase 1 bookkeeping on a 2,000-story subset (kept small for RAM): dedup ratio + hash reproducibility
    subset = dict(list(train_stories.items())[:2000])
    dag = Dag()
    for t in iter_trees(subset, lexicon):
        dag.intern(t)
    h1 = [t.dhash for t in iter_trees(subset, lexicon)]
    h2 = [t.dhash for t in iter_trees(subset, lexicon)]
    print(f"dag (first {len(subset)} stories): {dag.n_internal_seen} internal nodes → {dag.n_distinct_internal} distinct "
          f"(dedup ×{dag.dedup_ratio:.2f}); {dag.n_leaves_seen} leaves → {dag.n_distinct_leaves} distinct; "
          f"hash reproducibility across two regenerations: {'identical' if h1 == h2 else 'MISMATCH'}")
    dedup_ratio, hashes_identical = dag.dedup_ratio, h1 == h2
    del subset, dag, h1, h2

    acfg = cfg.action_space()
    layout = ActionLayout(acfg)
    t0 = time.time()
    table = ConstituentTable() if cfg.use_phi else None
    train_arrays, tst, train_lengths, _ = build_sequences(train_stories, lexicon, inventory, acfg, layout, cfg.block_size, "train", table, pieces)
    valid_arrays, vst, valid_lengths, kept_valid_ids = build_sequences(valid_stories, lexicon, inventory, acfg, layout, cfg.block_size, "valid", table, pieces)
    print(f"linearized in {time.time() - t0:.0f}s")
    if table is not None:
        print(f"φ: {len(table):,} distinct constituents in the table (stack tops of train + valid and their subtrees); "
              f"combiner {cfg.phi_combiner}, dim {cfg.phi_dim}, β {cfg.phi_beta}{' (learned)' if cfg.phi_learn_beta else ''}, "
              f"margin {cfg.phi_margin} × weight {cfg.phi_margin_weight}"
              + (f"; SHUFFLED lemma → function assignment (seed {cfg.phi_shuffle_seed})" if cfg.phi_shuffle_seed >= 0 else ""))

    def collate_fn(items):
        return collate_arrays(items, layout, table, cfg.n_lemma_actions, cfg.n_feats_actions)
    for name, st, lengths in (("train", tst, train_lengths), ("valid", vst, valid_lengths)):
        q = np.percentile(lengths, [50, 95, 100]) if lengths else [0, 0, 0]
        print(f"{name}: {st['stories']} stories ({st['stories_failed']} failed), {st['statements']} statements, {st['actions']} actions, "
              f"{st['pieces']} pieces ≤ {cfg.block_size}; story length p50/p95/max = {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f} actions; "
              f"statements dropped (longer than block): {st['statements_dropped']}; multi-root sentences: {st['multi_root_sentences']}")
        print(f"  leaves {st['leaves']} (UNK spell-out {st['unk_leaves']} = {st['unk_leaves'] / max(1, st['leaves']):.2%}, "
              f"COPY {st['copy_leaves']} = {st['copy_leaves'] / max(1, st['leaves']):.2%}, {st['spell_actions']} spelling actions, "
              f"truncated {st['spell_truncated']}, feats overflow {st['feats_overflow']}); "
              f"internal nodes {st['nodes']}: inexpressible {st['inexpressible_nodes']} = {st['inexpressible_nodes'] / max(1, st['nodes']):.2%}, "
              f"covered by fragments {st['nodes_covered_by_fragments']} = {st['nodes_covered_by_fragments'] / max(1, st['nodes']):.1%} "
              f"({st['FRAG_actions']} FRAG + {st['CTX_actions']} CTX actions)")
        print(f"  word order: {st['statements_exact_order']}/{st['statements']} statements = "
              f"{st['statements_exact_order'] / max(1, st['statements']):.2%} rebuilt exactly from one bit per vertex"
              + (f" and {st['im_moves']} IM moves of crossing dependents" if cfg.im_movement else "")
              + f"; {st['order_bits']} bits for the model to predict ({st['order_bits_dep_after'] / max(1, st['order_bits']):.1%} dependent-after)")

    valid_chars_all = sum(valid_meta[k]["n_chars"] for k in valid_stories)
    valid_bytes_all = sum(valid_meta[k]["n_bytes"] for k in valid_stories)
    valid_chars = sum(valid_meta[k]["n_chars"] for k in kept_valid_ids)
    valid_bytes = sum(valid_meta[k]["n_bytes"] for k in kept_valid_ids)
    if len(kept_valid_ids) != len(valid_stories) or vst["statements_dropped"] > 0:
        print(f"  [accounting] valid denominator uses {len(kept_valid_ids)}/{len(valid_stories)} linearized stories "
              f"({valid_chars:,}/{valid_chars_all:,} chars; statements_dropped={vst['statements_dropped']})", flush=True)
    # residue coder (core/residue.py): forms, spacing, non-planar order and receipts given what E emits, so
    # E's code length plus this is the complete code length of the original text
    t0 = time.time()
    coder = ResidueCoder(lexicon, cfg.n_lemma_actions, cfg.n_feats_actions, cfg.max_spell_bytes, load_surface(data_dir),
                         cfg.movement_index)
    coder.fit((train_stories[k], train_meta[k]["text"]) for k in train_stories)
    residue = Counter()
    residue_exact = 0
    for k in kept_valid_ids:
        sents = valid_stories[k]
        nats, exact = coder.cost(sents, valid_meta[k]["text"])
        residue.update(nats)
        residue_exact += exact
    residue_nats = sum(residue[s] for s in STREAMS)
    print(f"residue coder (fitted on train, {time.time() - t0:.0f}s): valid " + ", ".join(
          f"{s} {bits_per_char(residue[s], valid_chars):.4f}" for s in STREAMS)
          + f" = {bits_per_char(residue_nats, valid_chars):.4f} bits/char; {residue_exact}/{len(valid_stories)} stories rebuilt "
          f"exactly before receipts")

    # parses, stories and the residue tables are not needed past this point: on a corpus they are gigabytes
    # that would otherwise be paged in and out during training (the φ table keeps only its integer columns)
    del train_sents, valid_sents, train_stories, valid_stories, train_meta, valid_meta, coder
    if table is not None:
        table.freeze()
    gc.collect()

    # ---- model ------------------------------------------------------------------------------
    model = EXARCH(cfg).to(device)
    model.set_fragment_counts(len(inventory.closed), len(inventory.contexts))
    params_total, params_body = model.num_params(False), model.num_params(True)
    print(f"model E: vocab {layout.vocab_size}, {cfg.n_layer}L × {cfg.n_embd} × {cfg.n_head}h, block {cfg.block_size}; "
          f"params total {params_total:,} (non-embedding {params_body:,})")
    cfg.to_json(run_dir / "config.json")
    lexicon.save(run_dir / "lexicon.json")
    if pieces is not None:
        pieces.save(run_dir / "pieces.json")
    realization.save(run_dir / "realization.json")
    inventory.save(run_dir / "fragments.json")

    total_actions = sum(int(a["actions"].shape[0]) for a in train_arrays)
    steps_per_epoch = max(1, len(train_arrays) // (args.batch_size * args.grad_accum))
    total_steps = max(1, int(round(args.epochs * steps_per_epoch)))
    warmup = max(1, int(args.warmup_frac * total_steps))
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t)))

    print(f"training: {len(train_arrays)} pieces, {total_actions:,} actions/epoch, batch {args.batch_size}×{args.grad_accum} pieces, "
          f"{steps_per_epoch} steps/epoch, {total_steps} steps total, warmup {warmup}, lr {args.lr:g} → {args.lr * args.min_lr_ratio:g} cosine")

    def report_eval(step):
        na, ne, ka, ke, nf, kf = evaluate(model, valid_arrays, collate_fn, device, args.eval_batch_size, use_amp)
        if device.type == "cuda":
            torch.cuda.empty_cache()   # eval's large-vocabulary blocks otherwise stay reserved and push training into host RAM
        bpc = bits_per_char(na + ne, valid_chars)
        fb = f" (bundles {nf / max(1, kf):.4f} over {kf})" if cfg.factorized_leaf else ""
        print(f"eval step {step} | valid nats/action {na / max(1, ka):.4f}{fb} nats/ext {ne / max(1, ke):.4f} | "
              f"E bits/char {bpc:.4f} + residue {bits_per_char(residue_nats, valid_chars):.4f} "
              f"= COMPLETE {bits_per_char(na + ne + residue_nats, valid_chars):.4f} bits/char "
              f"({bits_per_char(na + ne + residue_nats, valid_bytes):.4f} bits/byte)", flush=True)
        return na, ne, ka, ke, nf, kf, bpc

    rng = random.Random(args.seed)
    order = list(range(len(train_arrays)))
    rng.shuffle(order)
    pos = 0
    t_start = time.time()
    model.train()
    for step in range(total_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            if pos + args.batch_size > len(order):
                rng.shuffle(order)
                pos = 0
            batch = to_device(collate_fn([train_arrays[i] for i in order[pos:pos + args.batch_size]]), device)
            pos += args.batch_size
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = run_batch(model, batch)
            scaler.scale(out["loss"] / args.grad_accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        if step % 50 == 0 or step == total_steps - 1:
            el = time.time() - t_start
            m = {k: float(out[k].detach()) for k in ("loss", "loss_action", "loss_ext", "loss_phi", "phi_sep", "phi_interior", "phi_interior_deep")}
            mem = f" | peak {torch.cuda.max_memory_allocated() / 2**30:.2f}G" if device.type == "cuda" else ""
            phi = (f" φ margin {m['loss_phi']:.4f} sep {m['phi_sep']:.4f} int {m['phi_interior']:.2f}/{m['phi_interior_deep']:.2f}"
                   if cfg.use_phi else "")
            print(f"step {step:5d}/{total_steps} | loss {m['loss']:.4f} action {m['loss_action']:.4f} "
                  f"ext {m['loss_ext']:.4f}{phi} | lr {lr_at(step):.2e} | {el:,.0f}s | eta {el / (step + 1) * (total_steps - step - 1):,.0f}s{mem}", flush=True)
        if args.eval_every and step > 0 and step % args.eval_every == 0:
            report_eval(step)

    na, ne, ka, ke, nf, kf, bpc = report_eval(total_steps)
    train_time = time.time() - t_start
    stats = {
        "run": run_dir.name, "params_total": params_total, "params_non_embedding": params_body, "vocab_size": layout.vocab_size,
        "train": dict(tst), "valid": dict(vst), "valid_chars": valid_chars, "valid_bytes": valid_bytes,
        "valid_nats_action": na, "valid_nats_ext": ne, "valid_action_targets": ka, "valid_ext_targets": ke,
        "valid_nats_feats": nf, "valid_feats_targets": kf,   # factorized leaves: already inside valid_nats_action
        "valid_bits_per_char_lower_bound": bpc, "valid_bits_per_byte_lower_bound": bits_per_char(na + ne, valid_bytes),
        "residue_nats": {s: residue[s] for s in STREAMS}, "residue_bits_per_char": bits_per_char(residue_nats, valid_chars),
        "residue_stories_rebuilt_exactly": residue_exact,
        "valid_bits_per_char_complete": bits_per_char(na + ne + residue_nats, valid_chars),
        "valid_bits_per_byte_complete": bits_per_char(na + ne + residue_nats, valid_bytes),
        "valid_statements_exact_order": vst["statements_exact_order"] / max(1, vst["statements"]),
        "dedup_ratio_first_2000_stories": dedup_ratio, "hash_reproducible": hashes_identical,
        "train_time_s": train_time, "total_steps": total_steps, "lexicon_lemmas": len(lexicon.lemmas), "lexicon_feats": len(lexicon.feats),
        "phi_distinct_constituents": len(table) if table is not None else 0,
    }
    with open(run_dir / "stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    torch.save({"model": model.state_dict(), "config": asdict(cfg)}, run_dir / "ckpt.pt")
    print(f"saved {run_dir / 'stats.json'} and ckpt.pt; training took {train_time / 60:.1f} min")

    for i in range(args.samples):
        g = model.generate(fragments=inventory, lexicon=lexicon, max_steps=min(900, cfg.block_size - 1), temperature=0.8,
                           seed=args.seed + i, pieces=pieces)
        statements = [y for ys in g.statement_yields for y in ys] + g.yields
        text = " ".join(" ".join(realize_tokens(y, lexicon, realization)) for y in statements)
        print(f"sample {i} ({len(statements)} statements, ended={g.ended}): {text}")


if __name__ == "__main__":
    main()
