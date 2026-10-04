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
# train_baseline.py — parameter-matched nanoGPT token baseline on the same stories (Phase 2 gate)
#
#   python tools/train_baseline.py --data data/tinystories --tokenizer byte --match-stats logs/<E run>/stats.json --run base_byte
#   python tools/train_baseline.py --data data/tinystories --tokenizer gpt2 --match-stats logs/<E run>/stats.json --run base_gpt2
#
# Same train/valid stories as train.py (the .jsonl files), scored in bits per character of the
# original text. The model is built from the same transformer blocks as E (core/transformer.py).
# Matching rule: "byte" matches E's TOTAL parameter count (its 257-way embedding is negligible);
# "gpt2" matches E's NON-EMBEDDING count, because a 50,257-token embedding alone would exceed a
# ~10M-parameter budget. Both counts are logged. Validation stories are scored in consecutive
# non-overlapping windows of block_size tokens, each starting without left context, which mirrors
# E's statement-boundary pieces. Unlike E's number, this one is complete: there is no residue.

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # tools/ scripts import core/ and model.py from the repo root

from core.baseline import TokenLM, TokenLMConfig, pick_width
from model import bits_per_char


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


def load_texts(path: Path):
    ids, texts = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            j = json.loads(line)
            ids.append(j["id"])
            texts.append(j["text"])
    return ids, texts


def make_tokenizer(name: str):
    if name == "byte":
        return (lambda s: list(s.encode("utf-8"))), 257, 256
    if name == "gpt2":
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        return (lambda s: enc.encode_ordinary(s)), enc.n_vocab, enc.eot_token
    raise ValueError(name)


@torch.no_grad()
def evaluate(model, stories_tok, eot, block_size, device, use_amp, batch_size):
    """Sum of NLL over every token of every validation story (plus its closing EOT), scored in
    consecutive windows of block_size that start without left context."""
    model.eval()
    windows = []
    for toks in stories_tok:
        seq = [eot] + toks + [eot]
        for s in range(0, len(seq) - 1, block_size):
            x = seq[s:s + block_size]
            y = seq[s + 1:s + block_size + 1]
            windows.append((x[:len(y)], y))
    windows.sort(key=lambda w: len(w[0]))
    nats = 0.0
    n = 0
    for i in range(0, len(windows), batch_size):
        chunk = windows[i:i + batch_size]
        T = max(len(w[0]) for w in chunk)
        x = torch.zeros((len(chunk), T), dtype=torch.long)
        y = torch.full((len(chunk), T), -100, dtype=torch.long)
        for b, (wx, wy) in enumerate(chunk):
            x[b, :len(wx)] = torch.tensor(wx)
            y[b, :len(wy)] = torch.tensor(wy)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(x, y)
        nats += float(out["nats"])
        n += int(out["n_targets"])
    model.train()
    return nats, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tinystories")
    ap.add_argument("--train-name", default="train", help="basename of <data>/<name>.jsonl")
    ap.add_argument("--valid-name", default="valid")
    ap.add_argument("--tokenizer", choices=("byte", "gpt2"), default="byte")
    ap.add_argument("--match-stats", default=None, help="stats.json of an E run to match parameters against")
    ap.add_argument("--match-params", type=int, default=None, help="explicit target parameter count")
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=8)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-frac", type=float, default=0.10)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run_dir = ROOT / "logs" / f"{args.run}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(run_dir / "log.txt")
    print(f"EXARCH train_baseline.py | {datetime.now().isoformat(timespec='seconds')} | run {run_dir.name}")
    print("args:", json.dumps(vars(args)))
    device = torch.device(args.device)
    use_amp = device.type == "cuda"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = ROOT / args.data
    _, train_texts = load_texts(data_dir / f"{args.train_name}.jsonl")
    _, valid_texts = load_texts(data_dir / f"{args.valid_name}.jsonl")
    encode, vocab_size, eot = make_tokenizer(args.tokenizer)
    t0 = time.time()
    train_tok = [encode(t) for t in train_texts]
    valid_tok = [encode(t) for t in valid_texts]
    valid_chars = sum(len(t) for t in valid_texts)
    valid_bytes = sum(len(t.encode("utf-8")) for t in valid_texts)
    stream = np.concatenate([np.array(t + [eot], dtype=np.int64) for t in train_tok])
    print(f"tokenizer {args.tokenizer}: vocab {vocab_size}, EOT {eot}; train {len(train_texts)} stories → {len(stream):,} tokens; "
          f"valid {len(valid_texts)} stories, {valid_chars:,} chars, {sum(len(t) for t in valid_tok):,} tokens ({time.time() - t0:.0f}s)")

    if args.match_stats:
        with open(ROOT / args.match_stats, encoding="utf-8") as fh:
            st = json.load(fh)
        match_non_emb = args.tokenizer == "gpt2"
        target = st["params_non_embedding"] if match_non_emb else st["params_total"]
        print(f"matching E run {st['run']}: total {st['params_total']:,}, non-embedding {st['params_non_embedding']:,} → "
              f"target {'non-embedding' if match_non_emb else 'total'} {target:,}")
    elif args.match_params:
        target, match_non_emb = args.match_params, args.tokenizer == "gpt2"
    else:
        raise SystemExit("give --match-stats or --match-params")
    n_embd, predicted = pick_width(target, vocab_size, args.block_size, args.n_layer, args.n_head, match_non_emb)
    cfg = TokenLMConfig(vocab_size=vocab_size, n_layer=args.n_layer, n_head=args.n_head, n_embd=n_embd,
                        block_size=args.block_size, dropout=args.dropout, bias=False)
    model = TokenLM(cfg).to(device)
    print(f"baseline: {cfg.n_layer}L × {cfg.n_embd} × {cfg.n_head}h, block {cfg.block_size}; params total {model.num_params(False):,}, "
          f"non-embedding {model.num_params(True):,} (target {target:,}, predicted {predicted:,})")
    with open(run_dir / "config.json", "w", encoding="utf-8") as fh:
        json.dump({"tokenizer": args.tokenizer, **cfg.__dict__}, fh, indent=2)

    B, T = args.batch_size, args.block_size
    tokens_per_step = B * T * args.grad_accum
    total_steps = max(1, int(round(args.epochs * len(stream) / tokens_per_step)))
    warmup = max(1, int(args.warmup_frac * total_steps))
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t)))

    def report_eval(step):
        nats, n = evaluate(model, valid_tok, eot, T, device, use_amp, args.eval_batch_size)
        bpc = bits_per_char(nats, valid_chars)
        print(f"eval step {step} | valid nats/token {nats / max(1, n):.4f} | bits/char {bpc:.4f} (bits/byte {bits_per_char(nats, valid_bytes):.4f}) complete", flush=True)
        return nats, n, bpc

    print(f"training: {total_steps} steps × {tokens_per_step:,} tokens ({args.epochs} epochs), warmup {warmup}, lr {args.lr:g} cosine → {args.lr * args.min_lr_ratio:g}")
    gen = torch.Generator().manual_seed(args.seed)
    stream_t = torch.from_numpy(stream)
    t_start = time.time()
    model.train()
    for step in range(total_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            ix = torch.randint(0, len(stream) - T - 1, (B,), generator=gen)
            x = torch.stack([stream_t[i:i + T] for i in ix]).to(device, non_blocking=True)
            y = torch.stack([stream_t[i + 1:i + 1 + T] for i in ix]).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x, y)
            scaler.scale(out["loss"] / args.grad_accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        if step % 50 == 0 or step == total_steps - 1:
            el = time.time() - t_start
            mem = f" | peak {torch.cuda.max_memory_allocated() / 2**30:.2f}G" if device.type == "cuda" else ""
            print(f"step {step:5d}/{total_steps} | loss {float(out['loss'].detach()):.4f} | lr {lr_at(step):.2e} | {el:,.0f}s | "
                  f"eta {el / (step + 1) * (total_steps - step - 1):,.0f}s{mem}", flush=True)
        if args.eval_every and step > 0 and step % args.eval_every == 0:
            report_eval(step)

    nats, n, bpc = report_eval(total_steps)
    stats = {"run": run_dir.name, "tokenizer": args.tokenizer, "params_total": model.num_params(False),
             "params_non_embedding": model.num_params(True), "matched_target": target, "valid_chars": valid_chars,
             "valid_bytes": valid_bytes, "valid_nats": nats, "valid_tokens": n, "valid_bits_per_char": bpc,
             "valid_bits_per_byte": bits_per_char(nats, valid_bytes), "train_time_s": time.time() - t_start, "total_steps": total_steps}
    with open(run_dir / "stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    torch.save({"model": model.state_dict(), "config": cfg.__dict__}, run_dir / "ckpt.pt")
    print(f"saved {run_dir / 'stats.json'}; training took {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
