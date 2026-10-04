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
# tools/blimp_eval.py — BLiMP minimal-pair accuracy of a model E run or a token baseline (Phase 3 probe)
#
#   python tools/prepare_blimp.py                     # once: data/blimp/{pairs.jsonl, blimp.jsonl, blimp.conllu.zst}
#   python tools/blimp_eval.py --run logs/<run>
#
# A pair is correct when the grammatical sentence gets the shorter code (ties count half). Model E: its
# derivation + externalization nats for the sentence as a one-statement document, plus the residue coder's
# nats (core/residue.py, fitted on the run's own training split) — the complete code length, so surface
# forms count too. Token baselines: the nats of [EOT] + tokens + [EOT], the framing of their evaluation.
# Writes <run>/blimp.json with accuracy overall, per field, per phenomenon and per subset; a pair E cannot
# linearize (stack depth, block size) is skipped and counted, never silently dropped.

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # tools/ scripts import core/ and model.py from the repo root

from core.actions import FragmentInventory, LinearizationError, PieceTable, collate_arrays, linearize, sequence_to_arrays
from core.baseline import TokenLM, TokenLMConfig
from core.corpus import Lexicon, group_by_document, load_surface, read_conllu, sentence_to_trees
from core.phi import ConstituentTable
from core.residue import STREAMS, ResidueCoder
from model import EXARCH, EXARCHConfig
from residue_bits import documents
from train_baseline import make_tokenizer


@torch.no_grad()
def e_scores(run: Path, docs, texts, device, batch_size: int):
    """Complete code length (nats) of every BLiMP document under an E run, or None where E cannot code it."""
    cfg = EXARCHConfig.from_json(run / "config.json")
    lexicon = Lexicon.load(run / "lexicon.json")
    inventory = FragmentInventory.load(run / "fragments.json")
    pieces = PieceTable.load(run / "pieces.json") if (run / "pieces.json").exists() else None
    model = EXARCH(cfg)
    model.load_state_dict(torch.load(run / "ckpt.pt", map_location="cpu")["model"])
    model.set_fragment_counts(len(inventory.closed), len(inventory.contexts))
    model.to(device).eval()
    acfg, layout = cfg.action_space(), model.layout

    run_args = next(json.loads(l[6:]) for l in (run / "log.txt").read_text(encoding="utf-8").splitlines() if l.startswith("args: "))
    data_dir = ROOT / run_args["data"]
    t0 = time.time()
    coder = ResidueCoder(lexicon, cfg.n_lemma_actions, cfg.n_feats_actions, cfg.max_spell_bytes, load_surface(data_dir),
                         cfg.movement_index)
    coder.fit(documents(data_dir, run_args.get("train_name", "train")))
    coder.surface = lambda s: s                    # BLiMP sentences are plain text, whatever the training corpus
    print(f"residue coder fitted on {run_args['data']} in {time.time() - t0:.0f}s")

    for sents in docs.values():                    # held-out lemmas are appended (spelled past the cap), as in train.py
        for s in sents:
            for t in s.tokens:
                lexicon.add_lemma(t.lemma)
                lexicon.add_feats(t.feats)
    table = ConstituentTable() if cfg.use_phi else None
    ids, arrays, scores = [], [], {}
    for doc_id, sents in docs.items():
        roots = [t for s in sents for t in sentence_to_trees(s, lexicon)]
        try:
            seq = linearize(roots, acfg, layout, lexicon=lexicon, fragments=inventory, pieces=pieces)
        except LinearizationError:
            scores[doc_id] = None
            continue
        if len(seq) > cfg.block_size:
            scores[doc_id] = None
            continue
        ids.append(doc_id)
        arrays.append(sequence_to_arrays(seq, table))
        nats, _ = coder.cost(sents, texts[doc_id])
        scores[doc_id] = sum(nats[s] for s in STREAMS)
    use_amp = device.type == "cuda"
    for i in range(0, len(arrays), batch_size):
        b = collate_arrays(arrays[i:i + batch_size], layout, table, cfg.n_lemma_actions, cfg.n_feats_actions)
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(b["x"], b["state_ids"], phi_plan=b.get("phi_plan"), phi_top=b.get("phi_top"), feats_in=b["feats_in"])
        y, et, fy = b["y"], b["ext_targets"], b["feats_y"]
        # select, never multiply: a padded position's state can mask every action (log-softmax NaN), and NaN·0 = NaN
        logp = F.log_softmax(out["logits"].float(), dim=-1)
        act = torch.where(y >= 0, -logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1), torch.zeros((), device=y.device))
        ext_lp = F.log_softmax(model.ext_head(out["hidden"]).float(), dim=-1)
        ext = torch.where(et >= 0, -ext_lp.gather(-1, et.clamp(min=0).unsqueeze(-1)).squeeze(-1), torch.zeros((), device=et.device))
        if cfg.factorized_leaf:                     # the bundles carried by lemma-completing actions
            sel = fy >= 0
            f_lp = F.log_softmax(model.feats_logits(out["hidden"][sel], y[sel]).float(), dim=-1)
            act = act.index_put((sel,), act[sel] - f_lp.gather(-1, fy[sel].unsqueeze(-1)).squeeze(-1))
        for doc_id, n in zip(ids[i:i + batch_size], (act.sum(1) + ext.sum(1)).tolist()):
            scores[doc_id] += n
    return scores


@torch.no_grad()
def baseline_scores(run: Path, texts, device, batch_size: int):
    tokenizer = json.load(open(run / "config.json", encoding="utf-8"))["tokenizer"]
    encode, _, eot = make_tokenizer(tokenizer)
    state = torch.load(run / "ckpt.pt", map_location="cpu")
    model = TokenLM(TokenLMConfig(**state["config"]))
    model.load_state_dict(state["model"])
    model.to(device).eval()
    ids = list(texts)
    seqs = [[eot] + encode(texts[i]) + [eot] for i in ids]
    scores = {}
    for i in range(0, len(ids), batch_size):
        chunk = seqs[i:i + batch_size]
        T = max(len(s) for s in chunk) - 1
        x = torch.full((len(chunk), T), eot, dtype=torch.long)
        y = torch.full((len(chunk), T), -100, dtype=torch.long)
        for r, s in enumerate(chunk):
            x[r, :len(s) - 1] = torch.tensor(s[:-1])
            y[r, :len(s) - 1] = torch.tensor(s[1:])
        x, y = x.to(device), y.to(device)
        logp = F.log_softmax(model(x)["logits"].float(), dim=-1)
        nats = torch.where(y >= 0, -logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1), torch.zeros((), device=y.device)).sum(1)
        for doc_id, n in zip(ids[i:i + batch_size], nats.tolist()):
            scores[doc_id] = n
    return scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="logs/<run> of train.py (model E) or tools/train_baseline.py")
    ap.add_argument("--blimp", default="data/blimp")
    ap.add_argument("--limit", type=int, default=0, help="only the first N pairs of every subset (quick checks)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run, blimp, device = ROOT / args.run, ROOT / args.blimp, torch.device(args.device)

    pairs = [json.loads(l) for l in open(blimp / "pairs.jsonl", encoding="utf-8")]
    if args.limit:
        pairs = [p for p in pairs if p["pair_id"] < args.limit]
    wanted = {p["good"] for p in pairs} | {p["bad"] for p in pairs}
    texts = {}
    with open(blimp / "blimp.jsonl", encoding="utf-8") as fh:
        for line in fh:
            j = json.loads(line)
            if j["id"] in wanted:
                texts[j["id"]] = j["text"]
    t0 = time.time()
    is_baseline = "tokenizer" in json.load(open(run / "config.json", encoding="utf-8"))
    if is_baseline:
        scores = baseline_scores(run, texts, device, args.batch_size)
    else:
        docs = {k: v for k, v in group_by_document(read_conllu(blimp / "blimp.conllu.zst")).items() if k in wanted}
        scores = e_scores(run, docs, texts, device, args.batch_size)

    bad = [k for k, v in scores.items() if v is not None and not math.isfinite(v)]
    if bad:
        raise ValueError(f"{len(bad)} non-finite code lengths, e.g. {bad[:3]}")
    groups = defaultdict(lambda: [0.0, 0])
    skipped = 0
    for p in pairs:
        g, b = scores.get(p["good"]), scores.get(p["bad"])
        if g is None or b is None:
            skipped += 1
            continue
        hit = 1.0 if g < b else (0.5 if g == b else 0.0)
        for key in ("all", f"field:{p['field']}", f"phenomenon:{p['phenomenon']}", f"subset:{p['subset']}"):
            groups[key][0] += hit
            groups[key][1] += 1
    acc = {k: {"accuracy": h / n, "pairs": n} for k, (h, n) in sorted(groups.items())}
    out = {"run": run.name, "pairs": len(pairs), "skipped": skipped, "accuracy": acc, "seconds": round(time.time() - t0)}
    with open(run / "blimp.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"{run.name}: BLiMP accuracy {acc['all']['accuracy']:.4f} on {acc['all']['pairs']:,} pairs ({skipped} skipped) "
          f"in {out['seconds']}s")
    for k, v in acc.items():
        if k.startswith(("field:", "phenomenon:")):
            print(f"  {k:<36} {v['accuracy']:.4f}  ({v['pairs']} pairs)")


if __name__ == "__main__":
    main()
