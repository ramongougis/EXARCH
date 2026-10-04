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
# generate_baseline.py — sample documents from a trained token baseline (train_baseline.py)
#
#   python tools/generate_baseline.py --run logs/<baseline run> --n 5 --out logs/<baseline run>/samples_t0.8.txt
#
# Loads the run's config.json (tokenizer) and ckpt.pt, starts every sample from EOT (the document
# boundary the trainer's stream puts before each story) and samples until EOT or --max-tokens. Same
# temperature and per-sample seeds (seed + i) as generate.py, so E and baseline samples are drawn alike.

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # tools/ scripts import core/ and model.py from the repo root

from core.baseline import TokenLM, TokenLMConfig
from train_baseline import make_tokenizer


def make_decoder(name: str):
    if name == "byte":
        return lambda toks: bytes(toks).decode("utf-8", errors="replace")
    import tiktoken
    return tiktoken.get_encoding("gpt2").decode


@torch.no_grad()
def sample(model, eot, max_tokens, temperature, top_k, seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.tensor([[eot]], device=device)
    out = []
    for _ in range(max_tokens):
        logits = model(x)["logits"][0, -1].float()
        if temperature == 0:
            nxt = int(logits.argmax())
        else:
            logits = logits / temperature
            if top_k:
                kth = torch.topk(logits, top_k).values[-1]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=gen))
        if nxt == eot:
            return out, True
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
    return out, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="logs/<run> directory of train_baseline.py")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None, help="default: block_size - 1 (the leading EOT fills one slot)")
    ap.add_argument("--seed", type=int, default=0)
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

    say(f"generate_baseline.py {' '.join(sys.argv[1:])}")
    run = ROOT / args.run
    tokenizer = json.load(open(run / "config.json", encoding="utf-8"))["tokenizer"]
    _, _, eot = make_tokenizer(tokenizer)
    decode = make_decoder(tokenizer)
    device = torch.device(args.device)
    state = torch.load(run / "ckpt.pt", map_location=device)
    cfg = TokenLMConfig(**state["config"])
    model = TokenLM(cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    max_tokens = min(args.max_tokens or cfg.block_size - 1, cfg.block_size - 1)
    say(f"run {run.name}: {tokenizer} tokenizer, {model.num_params(False):,} params, block {cfg.block_size}; "
        f"temperature {args.temperature}, top-k {args.top_k}, up to {max_tokens} tokens per sample")

    for i in range(args.n):
        t0 = time.time()
        toks, ended = sample(model, eot, max_tokens, args.temperature, args.top_k, args.seed + i, device)
        text = decode(toks)
        say(f"\n=== sample {i} | {len(toks)} tokens, {len(text)} chars, ended={ended}, {time.time() - t0:.1f}s")
        for line in text.split("\n"):
            say(f"  {line}")
    if out_fh is not None:
        out_fh.close()


if __name__ == "__main__":
    sys.exit(main())
