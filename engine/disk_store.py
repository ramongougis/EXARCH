# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""engine/disk_store.py — Disk-Backed SQLite + Memory-Mapped Hopf Subtree Store for EXARCH.

Replaces monolithic in-RAM .pkl.zst archives with an O(1)-RAM, millisecond-startup disk store
(`<name>.exarch/` directory) capable of scaling EXARCH from 1M to 10M+ Merge trees on a laptop CPU:

  <shard>.exarch/
    ├── hopf.sqlite       # SQLite (WAL + 256MB mmap) for sentences, donors, postings, surface lookup
    ├── sent_wf.npy       # float32 unit sentence waveforms opened via np.load(..., mmap_mode='r')
    ├── donor_wf.npy      # float32 unit donor waveforms opened via np.load(..., mmap_mode='r')
    ├── meta.pkl.zst      # Compact vocabulary, RealizationTable, CorpusWaveletBank, lemma_idf
    └── critic.pkl.zst    # Optional precomputed Mode A bilexical Merge critic (instant Hybrid boot)

Drop-in compatible with `HopfSubtreeIndex` — works transparently with Mode A, Mode B, Mode C,
Hybrid Mode, `FederatedHopfEngine`, and `exarch_hopf_chat.py`.
"""

from __future__ import annotations

from collections import OrderedDict
import pickle
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from engine.subtree_index import (
    DonorConstituent,
    HopfSubtreeIndex,
    IndexedSentence,
    SlotSignature,
)


def _norm_surface(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
    conn.execute("PRAGMA mmap_size = 268435456")  # 256 MB OS mmap
    conn.execute("PRAGMA cache_size = -16384")    # 16 MB page cache
    conn.execute("PRAGMA temp_store = MEMORY")
    return conn


class _SQLiteSentenceList:
    """Drop-in read-only sequence view over SQLite `sentences` table with bounded LRU cache (thread-safe)."""

    def __init__(self, conn: sqlite3.Connection, n_rows: int, cache_size: int = 2048, lock: Optional[threading.RLock] = None):
        self._conn = conn
        self._n = int(n_rows)
        self._cache: OrderedDict[int, IndexedSentence] = OrderedDict()
        self._cache_size = int(cache_size)
        self._lock = lock or threading.RLock()

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, sid: int) -> IndexedSentence:
        if sid < 0:
            sid += self._n
        with self._lock:
            cached = self._cache.get(sid)
            if cached is not None:
                self._cache.move_to_end(sid)
                return cached
            row = self._conn.execute(
                "SELECT sent_id, doc_id, pos_in_doc, surface_text, compact_tree, n_leaves, content_lemmas, tense "
                "FROM sentences WHERE sent_id = ?",
                (int(sid),),
            ).fetchone()
            if row is None:
                raise IndexError(f"sent_id out of range: {sid}")
            s = IndexedSentence(
                sent_id=row[0],
                doc_id=row[1],
                pos_in_doc=row[2],
                surface_text=row[3],
                compact_tree=pickle.loads(row[4]),
                n_leaves=row[5],
                content_lemmas=tuple(np.frombuffer(row[6], dtype=np.int32).tolist()) if row[6] else (),
                tense=row[7],
            )
            self._cache[sid] = s
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return s

    def __iter__(self) -> Iterator[IndexedSentence]:
        cur = self._conn.execute(
            "SELECT sent_id, doc_id, pos_in_doc, surface_text, compact_tree, n_leaves, content_lemmas, tense "
            "FROM sentences ORDER BY sent_id"
        )
        for row in cur:
            yield IndexedSentence(
                sent_id=row[0],
                doc_id=row[1],
                pos_in_doc=row[2],
                surface_text=row[3],
                compact_tree=pickle.loads(row[4]),
                n_leaves=row[5],
                content_lemmas=tuple(np.frombuffer(row[6], dtype=np.int32).tolist()) if row[6] else (),
                tense=row[7],
            )


class _SQLiteDonorList:
    """Drop-in read-only sequence view over SQLite `donors` table with bounded LRU cache (thread-safe)."""

    def __init__(self, conn: sqlite3.Connection, n_rows: int, id_to_sig: Dict[int, SlotSignature], cache_size: int = 4096, lock: Optional[threading.RLock] = None):
        self._conn = conn
        self._n = int(n_rows)
        self._id_to_sig = id_to_sig
        self._cache: OrderedDict[int, DonorConstituent] = OrderedDict()
        self._cache_size = int(cache_size)
        self._lock = lock or threading.RLock()

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, did: int) -> DonorConstituent:
        if did < 0:
            did += self._n
        with self._lock:
            cached = self._cache.get(did)
            if cached is not None:
                self._cache.move_to_end(did)
                return cached
            row = self._conn.execute(
                "SELECT donor_id, compact_tree, slot_sig_id, head_lemma_id, content_lemmas, lemma_hash, source_sent_id, cnt "
                "FROM donors WHERE donor_id = ?",
                (int(did),),
            ).fetchone()
            if row is None:
                raise IndexError(f"donor_id out of range: {did}")
            d = DonorConstituent(
                donor_id=row[0],
                compact_tree=pickle.loads(row[1]),
                slot_sig=self._id_to_sig[row[2]],
                head_lemma_id=row[3],
                content_lemmas=tuple(np.frombuffer(row[4], dtype=np.int32).tolist()) if row[4] else (),
                lemma_hash=int.from_bytes(row[5], "little", signed=False) if isinstance(row[5], (bytes, bytearray)) else int(row[5]),
                source_sent_id=row[6],
                count=row[7],
            )
            self._cache[did] = d
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return d

    def __iter__(self) -> Iterator[DonorConstituent]:
        cur = self._conn.execute(
            "SELECT donor_id, compact_tree, slot_sig_id, head_lemma_id, content_lemmas, lemma_hash, source_sent_id, cnt "
            "FROM donors ORDER BY donor_id"
        )
        for row in cur:
            yield DonorConstituent(
                donor_id=row[0],
                compact_tree=pickle.loads(row[1]),
                slot_sig=self._id_to_sig[row[2]],
                head_lemma_id=row[3],
                content_lemmas=tuple(np.frombuffer(row[4], dtype=np.int32).tolist()) if row[4] else (),
                lemma_hash=int.from_bytes(row[5], "little", signed=False) if isinstance(row[5], (bytes, bytearray)) else int(row[5]),
                source_sent_id=row[6],
                count=row[7],
            )


class _SQLiteNextSentMap:
    """Lazy O(1) lookup mapping sent_id -> next_sent_id in document (thread-safe)."""

    def __init__(self, conn: sqlite3.Connection, cache_size: int = 4096, lock: Optional[threading.RLock] = None):
        self._conn = conn
        self._cache: OrderedDict[int, Optional[int]] = OrderedDict()
        self._cache_size = int(cache_size)
        self._lock = lock or threading.RLock()

    def _lookup(self, sid: int) -> Optional[int]:
        with self._lock:
            if sid in self._cache:
                self._cache.move_to_end(sid)
                return self._cache[sid]
            row = self._conn.execute(
                "SELECT next_sent_id FROM sentences WHERE sent_id = ?", (int(sid),)
            ).fetchone()
            val = row[0] if (row is not None and row[0] is not None) else None
            self._cache[sid] = val
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return val

    def __contains__(self, sid: object) -> bool:
        if not isinstance(sid, int):
            return False
        return self._lookup(sid) is not None

    def __getitem__(self, sid: int) -> int:
        v = self._lookup(sid)
        if v is None:
            raise KeyError(sid)
        return v

    def get(self, sid: int, default: Optional[int] = None) -> Optional[int]:
        v = self._lookup(sid)
        return default if v is None else v


class _SQLitePostingsDict:
    """Lazy SQLite-backed dict: lemma_id -> int32 NumPy postings array (with LRU cache, thread-safe)."""

    def __init__(self, conn: sqlite3.Connection, table: str, cache_size: int = 2048, lock: Optional[threading.RLock] = None):
        self._conn = conn
        self._table = table
        self._cache: OrderedDict[int, Optional[np.ndarray]] = OrderedDict()
        self._cache_size = int(cache_size)
        self._lock = lock or threading.RLock()

    def get(self, lid: int, default=None):
        lid_i = int(lid)
        with self._lock:
            if lid_i in self._cache:
                self._cache.move_to_end(lid_i)
                val = self._cache[lid_i]
                return default if val is None else val
            row = self._conn.execute(
                f"SELECT postings FROM {self._table} WHERE lid = ?", (lid_i,)
            ).fetchone()
            arr = np.frombuffer(row[0], dtype=np.int32).copy() if (row is not None and row[0]) else None
            self._cache[lid_i] = arr
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return default if arr is None else arr

    def __contains__(self, lid: object) -> bool:
        if not isinstance(lid, int):
            return False
        return self.get(lid) is not None


class _SQLiteSlotDict:
    """Lazy SQLite-backed dict: SlotSignature -> int32 NumPy donor ID array (thread-safe)."""

    def __init__(self, conn: sqlite3.Connection, sig_to_id: Dict[SlotSignature, int], cache_size: int = 512, lock: Optional[threading.RLock] = None):
        self._conn = conn
        self._sig_to_id = sig_to_id
        self._cache: OrderedDict[SlotSignature, Optional[np.ndarray]] = OrderedDict()
        self._cache_size = int(cache_size)
        self._lock = lock or threading.RLock()

    def get(self, sig: SlotSignature, default=None):
        with self._lock:
            if sig in self._cache:
                self._cache.move_to_end(sig)
                val = self._cache[sig]
                return default if val is None else val
            sig_id = self._sig_to_id.get(sig)
            if sig_id is None:
                return default
            row = self._conn.execute(
                "SELECT postings FROM donors_by_slot WHERE slot_sig_id = ?", (int(sig_id),)
            ).fetchone()
            arr = np.frombuffer(row[0], dtype=np.int32).copy() if (row is not None and row[0]) else None
            self._cache[sig] = arr
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return default if arr is None else arr

    def keys(self):
        return self._sig_to_id.keys()

    def __contains__(self, sig: object) -> bool:
        return sig in self._sig_to_id

    def __len__(self) -> int:
        return len(self._sig_to_id)

    def items(self):
        for sig in self._sig_to_id:
            arr = self.get(sig)
            if arr is not None:
                yield sig, arr


class DiskHopfSubtreeIndex(HopfSubtreeIndex):
    """Drop-in disk-backed SQLite + mmap HopfSubtreeIndex with O(1) RAM startup."""

    def __init__(
        self,
        store_dir: Path,
        conn: sqlite3.Connection,
        meta: Dict,
        sent_wf_mmap: np.ndarray,
        donor_wf_mmap: np.ndarray,
    ):
        self._store_dir = Path(store_dir)
        self._conn = conn
        self._lock = threading.RLock()
        self._precomputed_critic_path = self._store_dir / "critic.pkl.zst"

        sig_to_id: Dict[SlotSignature, int] = meta["slot_sig_to_id"]
        id_to_sig: Dict[int, SlotSignature] = {v: k for k, v in sig_to_id.items()}

        self.grid = meta["grid"]
        self.combiner = meta["combiner"]
        self.lexicon = meta["lexicon"]
        self.upos_table = meta["upos_table"]
        self.realization = meta["realization"]
        self.wavelet_bank = meta["wavelet_bank"]
        self.lemma_idf = meta["lemma_idf"]
        self.form_to_meta = meta["form_to_meta"]

        self.sentences = _SQLiteSentenceList(conn, meta["n_sentences"], lock=self._lock)
        self.next_sent_map = _SQLiteNextSentMap(conn, lock=self._lock)
        self.lemma_to_sents = _SQLitePostingsDict(conn, "lemma_to_sents", lock=self._lock)
        self.donors = _SQLiteDonorList(conn, meta["n_donors"], id_to_sig, lock=self._lock)
        self.donors_by_slot = _SQLiteSlotDict(conn, sig_to_id, lock=self._lock)
        self.lemma_to_donors = _SQLitePostingsDict(conn, "lemma_to_donors", lock=self._lock)

        self._sent_wf_unit = sent_wf_mmap
        self._donor_wf_unit = donor_wf_mmap

        self._sent_tree_cache = OrderedDict()
        self._donor_tree_cache = OrderedDict()
        self._exact_surface_set = None
        self._slot_sets = {}
        self._semantic_bridge = None

    def is_verbatim_memorized(self, surface_text: str) -> bool:
        norm = _norm_surface(surface_text)
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM surface_index WHERE norm_text = ? LIMIT 1", (norm,)
            ).fetchone()
        return row is not None

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    @classmethod
    def open(cls, store_dir: str | Path) -> "DiskHopfSubtreeIndex":
        import zstandard

        d = Path(store_dir)
        if not (d / "hopf.sqlite").exists():
            raise FileNotFoundError(f"Missing hopf.sqlite inside {d}")

        dctx = zstandard.ZstdDecompressor()
        with open(d / "meta.pkl.zst", "rb") as raw_fh:
            with dctx.stream_reader(raw_fh) as zfh:
                meta = pickle.load(zfh)

        conn = _connect_readonly(d / "hopf.sqlite")
        sent_wf = np.load(d / "sent_wf.npy", mmap_mode="r")
        donor_wf = np.load(d / "donor_wf.npy", mmap_mode="r")
        return cls(d, conn, meta, sent_wf, donor_wf)

    @classmethod
    def export_from_memory_index(
        cls,
        index: HopfSubtreeIndex,
        out_dir: str | Path,
        build_critic: bool = True,
        verbose: bool = True,
    ) -> Path:
        """Convert an in-memory HopfSubtreeIndex into a fast disk-backed .exarch store."""
        import zstandard

        t0 = time.perf_counter()
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        db_path = out / "hopf.sqlite"
        if db_path.exists():
            db_path.unlink()

        # 1. Save contiguous float32 unit waveforms for OS mmap
        np.save(out / "sent_wf.npy", np.asarray(index._sent_wf_unit, dtype=np.float32))
        np.save(out / "donor_wf.npy", np.asarray(index._donor_wf_unit, dtype=np.float32))

        # 2. Build SQLite store with fast bulk pragmas
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA page_size = 8192")

        conn.executescript(
            """
            CREATE TABLE sentences (
                sent_id INTEGER PRIMARY KEY,
                doc_id TEXT,
                pos_in_doc INTEGER,
                surface_text TEXT,
                compact_tree BLOB,
                n_leaves INTEGER,
                content_lemmas BLOB,
                tense TEXT,
                next_sent_id INTEGER
            );
            CREATE TABLE donors (
                donor_id INTEGER PRIMARY KEY,
                compact_tree BLOB,
                slot_sig_id INTEGER,
                head_lemma_id INTEGER,
                content_lemmas BLOB,
                lemma_hash BLOB,
                source_sent_id INTEGER,
                cnt INTEGER
            );
            CREATE TABLE lemma_to_sents (
                lid INTEGER PRIMARY KEY,
                postings BLOB
            );
            CREATE TABLE lemma_to_donors (
                lid INTEGER PRIMARY KEY,
                postings BLOB
            );
            CREATE TABLE donors_by_slot (
                slot_sig_id INTEGER PRIMARY KEY,
                postings BLOB
            );
            CREATE TABLE surface_index (
                norm_text TEXT PRIMARY KEY
            );
            """
        )

        # Insert sentences + surface lookup
        if verbose:
            print(f"  [DiskStore] Writing {len(index.sentences):,} sentences...", flush=True)
        sent_batch = []
        surf_batch = []
        for s in index.sentences:
            nxt = index.next_sent_map.get(s.sent_id)
            cl_blob = np.asarray(s.content_lemmas, dtype=np.int32).tobytes() if s.content_lemmas else b""
            ct_blob = pickle.dumps(s.compact_tree, protocol=pickle.HIGHEST_PROTOCOL)
            sent_batch.append((s.sent_id, s.doc_id, s.pos_in_doc, s.surface_text, ct_blob, s.n_leaves, cl_blob, s.tense, nxt))
            surf_batch.append((_norm_surface(s.surface_text),))
            if len(sent_batch) >= 25000:
                conn.executemany("INSERT INTO sentences VALUES (?,?,?,?,?,?,?,?,?)", sent_batch)
                conn.executemany("INSERT OR IGNORE INTO surface_index VALUES (?)", surf_batch)
                sent_batch.clear()
                surf_batch.clear()
        if sent_batch:
            conn.executemany("INSERT INTO sentences VALUES (?,?,?,?,?,?,?,?,?)", sent_batch)
            conn.executemany("INSERT OR IGNORE INTO surface_index VALUES (?)", surf_batch)
            sent_batch.clear()
            surf_batch.clear()

        # Assign compact integer IDs to SlotSignatures
        slot_sig_to_id: Dict[SlotSignature, int] = {}
        for sig in index.donors_by_slot.keys():
            slot_sig_to_id[sig] = len(slot_sig_to_id)
        for d in index.donors:
            if d.slot_sig not in slot_sig_to_id:
                slot_sig_to_id[d.slot_sig] = len(slot_sig_to_id)

        # Insert donors
        if verbose:
            print(f"  [DiskStore] Writing {len(index.donors):,} donors...", flush=True)
        donor_batch = []
        for d in index.donors:
            cl_blob = np.asarray(d.content_lemmas, dtype=np.int32).tobytes() if d.content_lemmas else b""
            ct_blob = pickle.dumps(d.compact_tree, protocol=pickle.HIGHEST_PROTOCOL)
            lh_blob = int(d.lemma_hash & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "little", signed=False)
            donor_batch.append((d.donor_id, ct_blob, slot_sig_to_id[d.slot_sig], d.head_lemma_id, cl_blob, lh_blob, d.source_sent_id, d.count))
            if len(donor_batch) >= 25000:
                conn.executemany("INSERT INTO donors VALUES (?,?,?,?,?,?,?,?)", donor_batch)
                donor_batch.clear()
        if donor_batch:
            conn.executemany("INSERT INTO donors VALUES (?,?,?,?,?,?,?,?)", donor_batch)
            donor_batch.clear()

        # Insert postings
        if verbose:
            print(
                f"  [DiskStore] Writing inverted postings ({len(index.lemma_to_sents):,} sent-lemmas, "
                f"{len(index.lemma_to_donors):,} donor-lemmas, {len(slot_sig_to_id):,} slots)...",
                flush=True,
            )
        conn.executemany(
            "INSERT INTO lemma_to_sents VALUES (?,?)",
            ((int(lid), np.asarray(arr, dtype=np.int32).tobytes()) for lid, arr in index.lemma_to_sents.items()),
        )
        conn.executemany(
            "INSERT INTO lemma_to_donors VALUES (?,?)",
            ((int(lid), np.asarray(arr, dtype=np.int32).tobytes()) for lid, arr in index.lemma_to_donors.items()),
        )
        conn.executemany(
            "INSERT INTO donors_by_slot VALUES (?,?)",
            ((slot_sig_to_id[sig], np.asarray(arr, dtype=np.int32).tobytes()) for sig, arr in index.donors_by_slot.items()),
        )
        conn.commit()
        conn.close()

        # 3. Save compact metadata bundle (~5-15 MB)
        meta = {
            "grid": index.grid,
            "combiner": index.combiner,
            "lexicon": index.lexicon,
            "upos_table": index.upos_table,
            "realization": index.realization,
            "wavelet_bank": index.wavelet_bank,
            "lemma_idf": index.lemma_idf,
            "form_to_meta": index.form_to_meta,
            "n_sentences": len(index.sentences),
            "n_donors": len(index.donors),
            "slot_sig_to_id": slot_sig_to_id,
        }
        cctx = zstandard.ZstdCompressor(level=3)
        with open(out / "meta.pkl.zst", "wb") as raw_fh:
            with cctx.stream_writer(raw_fh) as zfh:
                pickle.dump(meta, zfh, protocol=pickle.HIGHEST_PROTOCOL)

        # 4. Precompute Mode A bilexical Merge critic so Hybrid Mode boots in <0.5s without scanning trees!
        if build_critic:
            from engine.hybrid import ModeASyntacticCritic
            if verbose:
                print("  [DiskStore] Precomputing Mode A bilexical Merge critic...", flush=True)
            critic = ModeASyntacticCritic(index)
            critic_state = {
                "upos_to_id": critic.upos_to_id,
                "edge_lem": dict(critic.edge_lem),
                "edge_lem_tot": critic.edge_lem_tot,
                "edge_lu": dict(critic.edge_lu),
                "edge_lu_tot": critic.edge_lu_tot,
                "edge_uu": dict(critic.edge_uu),
                "edge_uu_tot": critic.edge_uu_tot,
                "uni_dep": critic.uni_dep,
                "uni_tot": critic.uni_tot,
            }
            with open(out / "critic.pkl.zst", "wb") as raw_fh:
                with cctx.stream_writer(raw_fh) as zfh:
                    pickle.dump(critic_state, zfh, protocol=pickle.HIGHEST_PROTOCOL)

        if verbose:
            tot_mb = sum(p.stat().st_size for p in out.iterdir()) / (1024 * 1024)
            print(f"  [DiskStore OK] {out} ({tot_mb:.1f} MB total) built in {time.perf_counter() - t0:.1f}s", flush=True)
        return out
