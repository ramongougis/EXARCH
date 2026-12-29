# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""scripts/convert_to_disk_store.py — Convert .pkl.zst EXARCH shards into O(1)-RAM .exarch SQLite+mmap stores."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

EXARCH_ROOT = Path(__file__).resolve().parent.parent
if str(EXARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(EXARCH_ROOT))

from engine.disk_store import DiskHopfSubtreeIndex
from engine.subtree_index import HopfSubtreeIndex


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert .pkl.zst HopfSubtreeIndex shard(s) to SQLite+mmap .exarch stores")
    ap.add_argument("inputs", nargs="+", help="One or more .pkl.zst archive paths")
    ap.add_argument("--no-critic", action="store_true", help="Skip precomputing Mode A critic cache")
    args = ap.parse_args()

    for raw in args.inputs:
        src = Path(raw)
        name = src.name
        if name.endswith(".pkl.zst"):
            stem = name[:-8]
        elif name.endswith(".pkl"):
            stem = name[:-4]
        else:
            stem = src.stem
        out_dir = src.parent / f"{stem}.exarch"
        print(f"\n[Convert] Loading {src}...", flush=True)
        t0 = time.perf_counter()
        idx = HopfSubtreeIndex.load(src)
        print(f"  Loaded in {time.perf_counter() - t0:.2f}s ({len(idx.sentences):,} trees, {len(idx.donors):,} donors)", flush=True)
        DiskHopfSubtreeIndex.export_from_memory_index(idx, out_dir, build_critic=not args.no_critic, verbose=True)

        # Verify instant cold open timing
        t_open = time.perf_counter()
        disk_idx = DiskHopfSubtreeIndex.open(out_dir)
        dt_open = (time.perf_counter() - t_open) * 1000.0
        print(
            f"  [Cold Open Verify] {out_dir.name}: {dt_open:.1f} ms | "
            f"sents={len(disk_idx.sentences):,} donors={len(disk_idx.donors):,} "
            f"sample={disk_idx.sentences[0].surface_text[:60]!r}",
            flush=True,
        )
        disk_idx.close()


if __name__ == "__main__":
    main()
