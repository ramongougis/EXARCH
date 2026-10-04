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
# tools/collect_runs.py — one table of every finished run, read from its own files (no hand-copied numbers)
#
#   python tools/collect_runs.py --out reports/runs.json
#
# For each logs/<run>/ with a stats.json: the script that wrote it, its data directory (the log's args line),
# parameter counts, and bits/char on the held-out split. Model E runs report E's own part (derivation +
# externalization), the residue coder's part and the complete sum (stats.json for runs after the residue
# coder, else residue.json from tools/residue_bits.py; missing if neither exists). Token baselines are
# complete by construction. Every eval line of log.txt is kept as a learning curve.

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_E_OLD = re.compile(r"^eval step (\d+) \| .*?bits/char ([\d.]+) \(bits/byte")
EVAL_E_NEW = re.compile(r"^eval step (\d+) \| .*?E bits/char ([\d.]+) \+ residue ([\d.]+) = COMPLETE ([\d.]+)")
EVAL_BASE = re.compile(r"^eval step (\d+) \| valid nats/token [\d.]+ \| bits/char ([\d.]+)")


def collect(run: Path) -> dict:
    stats = json.load(open(run / "stats.json", encoding="utf-8"))
    lines = (run / "log.txt").read_text(encoding="utf-8").splitlines()
    script = lines[0].split("|")[0].replace("EXARCH", "").strip() if lines else ""
    args = next((json.loads(l[len("args: "):]) for l in lines if l.startswith("args: ")), {})
    row = {"run": run.name, "script": script, "data": args.get("data", "data/tinystories"),
           "params_total": stats.get("params_total"), "params_non_embedding": stats.get("params_non_embedding"),
           "total_steps": stats.get("total_steps"), "train_time_min": round(stats.get("train_time_s", 0) / 60, 1),
           "valid_chars": stats.get("valid_chars"), "curve": []}
    if "tokenizer" in stats:                                   # token baseline: complete by construction
        row.update(kind=f"baseline-{stats['tokenizer']}", complete=stats["valid_bits_per_char"])
        row["curve"] = [(int(m[1]), float(m[2])) for l in lines if (m := EVAL_BASE.match(l))]
        return row
    row["kind"] = "E"
    row["e_part"] = stats["valid_bits_per_char_lower_bound"]
    residue = None
    if "valid_bits_per_char_complete" in stats:
        row["complete"] = stats["valid_bits_per_char_complete"]
        residue = row["complete"] - row["e_part"]
    elif (run / "residue.json").exists():
        r = json.load(open(run / "residue.json", encoding="utf-8"))
        row["complete"] = r["complete_bits_per_char"]
        residue = r["residue_bits_per_char_total"]
    row["residue"] = residue
    for l in lines:
        m = EVAL_E_NEW.match(l) or EVAL_E_OLD.match(l)
        if m:
            row["curve"].append((int(m[1]), float(m[2])))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--out", default=None, help="write the rows as JSON here")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = [collect(d) for d in sorted((ROOT / args.logs).iterdir()) if (d / "stats.json").exists()]
    fmt = lambda v, n=4: "—" if v is None else (f"{v:,}" if isinstance(v, int) else f"{v:.{n}f}")
    print("| run | kind | data | params (total / non-emb) | E part | residue | complete bits/char |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['run']} | {r['kind']} | {r['data']} | {fmt(r['params_total'])} / {fmt(r['params_non_embedding'])} | "
              f"{fmt(r.get('e_part'))} | {fmt(r.get('residue'))} | {fmt(r.get('complete'))} |")
    if args.out:
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(ROOT / args.out, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
