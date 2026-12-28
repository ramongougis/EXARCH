# EXARCH — Future Plans & Research Roadmap (v2 Pure-CPU Zero-Parameter Engine)

> **Status:** Active Pure-CPU / 0-Neural-Parameter Hopf-Algebraic Language Engine (`algebra/`, `core/`, `engine/`, `interface/`). Legacy neural Model E (`OLD/`) has been retired.
> **Updated:** 2026-12-29

---

## 1. Completed Milestones (Verified Pure CPU, 0 Neural Params)

1. **Centered Rényi-2 Non-Associative Wavelet Space (`algebra/wavelets.py`):** Exact commutativity (`0.00e+00` err), strong bracketing separation (`1.0962` vs. Shannon control `9.93e-16`), and `100.0%` depth-10 smooth-chamber occupancy (fixing legacy uncentered `43.8%` drift).
2. **HRR Unitary Role Binding & Verb Selectional Prototypes (`algebra/wavelets.py`, `engine/subtree_index.py`):** Exact Fourier-domain role inversion (`3.33e-16`), strong agent/patient asymmetry (`2.9323`), and corpus-derived directed verb-role centroids $\mu_{v,r}$.
3. **All Four Algebraic Generation Modes + Hybrid Cognitive Loop:**
   - **Mode A** (`HopfTransitionKernel`): Bilexical Merge-edge ear + UD-aligned DP/PP Phase Spell-Out + Spec-Head-Complement verbal externalization (handles 12-word dual-PP & SVO+PP bags in `~1.2s` CPU) + True Open-Numeration Mode A (`/modeA_open`, 0 hosts & 0 donor templates).
   - **Mode B** (`HopfRecombinationKernel`): Hopf contraction coproduct $\Delta^c$ splicing across `NP`/`PP`/`PROPN`/`ADJ`/`v*P`/`CP`, strict zero-hallucination `/factual` exact-citation anchor, Post-Splice Agree percolation, and Document-Adjacency Discourse Continuity.
   - **Mode C** (`HopfClauseAssembler`): Constructive 2–5 tree clause synthesis (`SUBJ DP + v*P + PP + CP`).
   - **Hybrid Mode** (`HybridCognitiveRouter` + Two-Tier Episodic Working Memory `Active Focus + Dormant Reserve` + Thermodynamic Auto-Stop + Anti-Drift Guard).
4. **Strictly Normalized LOO-WB-3 `bpc` & First Zero-Parameter Scaling Curve (`scripts/eval_hopf_ppl.py`):**
   - TinyStories 1% (`n=600` unseen human sentences): **Hybrid `1.6500 bpc`** (Word PPL `103.0`) beats Mode C (`1.6595`), Mode B (`1.6638`), and Mode A (`1.7241`).
   - WikiText-103 ~3.7% (`n=600`): **Mode C `2.5763 bpc`** beats Mode A (`2.5816`), crossing over at `30K` trees.
5. **Full 39,000-Pair Zero-Parameter BLiMP Benchmark (`scripts/eval_hopf_blimp.py`):** Evaluates all 12 linguistic phenomena & 67 minimal-pair subsets directly on pure CPU.

---

## 2. Active & Upcoming Research Priorities

1. **Multi-Domain Federated Sharding (`scripts/build_exarch_shards.py`):**
   - **Conversational / Q&A Shard (`artifacts/dialogue_hopf.pkl.zst`):** OASST1 + EmpatheticDialogues (~150K Merge trees) so `FederatedHopfEngine` routes casual chat & Q&A to dialogue trees, factual queries to Wikipedia, and stories to TinyStories.
   - **5× WikiText-103 Scale-Up (`artifacts/wt103_500k_hopf.pkl.zst`):** ~500K Merge trees (~18% of full WT-103) to push encyclopedic prose past the predicted **Hybrid LOO-WB-3 crossover** (`~250K–500K` trees) and extend the 0-parameter scaling law curve.
2. **Parser-Free Syntactic Scoring & Chart Marginalization for BLiMP:**
   - Complement Stanza-parsed BLiMP with a parser-free CKY / beam-marginalized tree-probability control so grammaticality evaluation carries zero parser-oracle bias.
3. **True Multi-Sentence Coreference & Anaphora Resolution:**
   - Extend Document-Adjacency Continuity with explicit cross-sentence entity coreference chains (`he/she/they/it` binding directly to `EntityStateRegister` gender/number slots during multi-sentence Mode B/C splicing).
4. **Streaming Out-of-Core Shard Index (10M+ Trees on Consumer Laptops):**
   - Memory-map (`sqlite`/`mmap`) donor subtrees & inverted lemma postings so EXARCH can scale to 100% WikiText-103 (`2.9M` trees) and Simple Wikipedia without holding all trees in RAM.
5. **Preprint & Open-Source Release:**
   - Frame EXARCH as a crisp, reproducible **zero-neural-parameter algebraic language engine** demonstrating exact Hopf-algebraic retrieval, constructive Merge composition, and verifiable scaling laws on pure CPU.
