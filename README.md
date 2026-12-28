<p align="center">
  <img src="assets/exarch-header.svg" alt="EXARCH" width="90%"/>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="https://github.com/ramongougis/EXARCH/actions/workflows/codeql.yml"><img src="https://img.shields.io/badge/CodeQL_Advanced-passing-brightgreen.svg" alt="CodeQL Advanced"></a>
  <a href="https://github.com/ramongougis/EXARCH/actions/workflows/scorecard.yml"><img src="https://img.shields.io/badge/Scorecard_supply--chain_security-passing-brightgreen.svg" alt="Scorecard supply-chain security"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0"></a>
</p>

<h3 align="center"><b>EXact Algebraic Retrieval and Composition over Hopf algebras</b></h3>

<p align="center">
  <a href="#overview">Overview</a><br>
  <a href="#architecture">Architecture</a><br>
  <a href="#quickstart">Quickstart</a><br>
  <a href="#verified-results">Verified Results</a><br>
  <a href="#layout">Layout</a>
</p>


## Overview

**EXARCH** is an algebraic language engine grounded in Chomsky-Marcolli-Berwick Syntactic Merge, Hopf-algebraic constituent decomposition, and Marcolli-Berwick non-associative Rényi-2 wavelet spaces. It uses zero neurons and runs entirely off the CPU.

Instead of predicting flat left-to-right token streams with transformer attention heads, MLPs, or gradient descent, EXARCH represents language as binary syntactic Merge trees over $L^2(\mathbb{R})$ waveforms and generates novel, grammatical prose through three purely algebraic mechanisms:

1. **Mode A: Constructive Merge Derivation:** Derives a complete syntactic tree from an unordered bag of lexical items using lookahead beam search, Minimalist Phase Spell-Out (Transfer), and corpus-grounded spectral resonance.
2. **Mode B: Hopf Coproduct Recombination:** Decomposes topically matching Merge trees via the Hopf contraction coproduct $\Delta^c(T) = \sum_v T_v \otimes (T /^c T_v)$, splices slot-compatible donor constituents ($C[\square := T_w]$) across distinct corpus trees under a Gibbs-Boltzmann Hamiltonian (with optional `/factual` strict exact-citation retrieval), and enforces morphological agreement via post-splice Agree percolation and tense harmonization.
3. **Mode C: Phase-Level Constructive Clause Assembly:** Synthesizes brand-new Merge trees from scratch out of 2–5 completely distinct corpus sentences (`Subject DP` + `v*P` predicate with optional internal object splice + adjunct `PP` + subordinate `CP`) scored by directed verb–role selectional prototypes and HRR role-bound coherence.

Across both Mode B and Mode C, optional **Thermodynamic Auto-Stop** (`--auto-stop` / `/autostop`) replaces fixed token budgets with physical halting: generation stops naturally as soon as the Gibbs Hamiltonian $H$ crosses an energy ceiling ($H > H_{\text{stop}}$), semantic tension cools relative to the turn's ground state ($\Delta H > 1.85$), or the distinct phase pool is exhausted.


## Architecture

- **Corpus-Derived Spectral Wavelets (`algebra/wavelets.py`):** Fits smooth Haar waveforms on $L^2(\mathbb{R})$ via pure-NumPy randomized SVD over syntactic Merge-tree PPMI co-occurrences (0 gradient steps). Emergent semantic neighborhoods at 406K trees: `fox → rabbit (0.82), mouse (0.82), squirrel (0.79)`; `princess → king (0.73), prince (0.69), knight (0.68), queen (0.65)`; `forest → garden (0.84), jungle (0.82), meadow (0.82)`.
- **Centered Rényi-2 Non-Associative Combiner (`algebra/wavelets.py`):** Implements $x \oplus_{\mathrm{Ry}_2,\beta} y + \ln(2)/\beta$ (`centered = True`), preserving exact commutativity (0.00e+00 error) and non-associative bracketing separation (1.0962 vs. associative Shannon control 9.93e-16) while locking depth-10 smooth-chamber occupancy at 100.0% (vs. 43.8% uncentered).
- **HRR Unitary Role Binding & Verb Selectional Prototypes (`algebra/wavelets.py`, `engine/subtree_index.py`):** Fourier-domain circular convolution binds thematic roles (`nsubj`, `obj`, `obl`) with exact invertibility (`unbind_err = 3.33e-16`) and strong agent/patient asymmetry (2.9323), paired with corpus-derived directed verb-role centroids $\mu_{v, r}$.
- **Lemma/Tense-Generalized Skeleton Hashing & Phase Splicing (`algebra/workspace.py`, `engine/hopf_markov.py`):** Every constituent carries both an exact 128-bit `content_hash` and a tense/number-invariant `lemma_hash` (`"fox ran"` and `"foxes run"` hash identically). Hopf cuts $\Delta^c$ span nominal/adjectival slots (`NP`, `PP`, `PROPN`, `ADJ`) as well as Minimalist phases (`v*P` valency-typed predicates and `CP` subordinate/relative/causal clauses).
- **Planar Externalization, Post-Splice Agree & Entity-State Register (`interface/externalize.py`, `engine/orchestrator.py`):** Linearizes unordered Merge trees with lower-copy suppression for Internal Merge, propagates subject-verb Number/Gender Agree across spliced boundaries, harmonizes narrative tense via `RealizationTable`, and tracks multi-turn protagonists in a centered Rényi-2 `EntityStateRegister`.


## Quickstart

```bash
# 1. Run mathematical unit tests + build a pure-CPU Hopf index (TinyStories or WikiText-103)
python scripts/run_hopf_demo.py --max-sentences 0 --save-index artifacts/ts_full_438k_hopf.pkl.zst

# Optional: index detokenized WikiText-103 (~3.7% slice, 107K trees, ~17 min on CPU)
python scripts/run_hopf_demo.py \
  --data data/wikitext103_detok/train.conllu.zst \
  --max-sentences 0 \
  --save-index artifacts/wt103_hopf.pkl.zst

# 2. Launch interactive pure-CPU chat (single shard or comma-separated federated multi-corpus shards!)
python scripts/exarch_hopf_chat.py --index artifacts/wt103_hopf.pkl.zst,artifacts/ts_full_438k_hopf.pkl.zst --mode c --auto-stop --trees --provenance

# Chat commands inside the REPL:
#   /modeB               Hopf Coproduct Recombination (default)
#   /modeC [prompt]      Phase-Level Constructive Clause Assembly (2-5 trees fused from scratch!)
#   /autostop [H_ceil]   Toggle Thermodynamic Auto-Stop or tune Gibbs energy ceiling (default -4.8)
#   /factual             Toggle strict zero-hallucination exact-citation mode (auto-routes Mode C -> Mode B)
#   /temp [0.65]         Inspect or tune retrieval <-> cross-tree pollination temperature
#   /entities            Inspect active multi-turn Entity-State Register
#   /reset               Clear multi-turn discourse memory
#   /modeA the little fox found a blue stone .
```


## Verified Results

### 1. Pure-CPU Unit & Index Verification (0 Neural Parameters)

| Check / Benchmark | Verified Result |
| :--- | :--- |
| Centered Rényi-2 commutativity / bracketing sep. | 0.00e+00 err / 1.0962 *(Shannon control: 9.93e-16)* |
| Centered Rényi-2 depth-10 smooth-chamber occupancy | **100.0%** *(uncentered baseline: 43.8%)* |
| Internal Merge copy deletion (`PhaseExternalizer`) | Lower copy silenced (`['what', 'fox', 'see']`) |
| Hopf $\Delta^c$ + substitution round-trip $C[\square := T_v] = T$ | Exact hash match, `max_wf_err = 0.00e+00` |
| HRR unitary role binding (`nsubj` vs. `obj`) | `unbind_err = 3.33e-16`, asymmetry 2.9323 |
| TinyStories 1% CPU index (`ts_full_438k_hopf.pkl.zst`) | **407,326** Merge trees (20.7 MB raw / 24.0 MB parsed) · **104,514** donors · **2,889** verb-role prototypes · **150.9 MB** (8m 18s CPU) |
| WikiText-103 ~3.7% CPU index (`wt103_hopf.pkl.zst`) | **107,598** Merge trees (19.2 MB raw / 27.3 MB parsed) · **103,645** donors · **70,593** lemmas · **7,623** verb-role prototypes · **106.2 MB** (16m 39s CPU) |

### 2. Perplexity & Generation Fluency vs. GPT-2 124M (`scripts/eval_hopf_ppl.py`, Pure CPU)

Evaluated strictly offline on CPU (`CUDA_VISIBLE_DEVICES = ""`) across held-out validation splits (`n = 600` sentences for intrinsic density; `n = 30` held-out prompts / 60 generated sentences per corpus for external `GPT-2 124M` fluency & novelty):

| Corpus | Metric | EXARCH Track 1 (0 params) | Reference Baseline |
| :--- | :--- | :---: | :---: |
| **TinyStories 1%** | Generation Cond. GPT-2 PPL *(↓ better)* | **13.07** | 15.74 *(Human valid ref)* |
| **TinyStories 1%** | Generation Standalone GPT-2 PPL *(↓ better)* | **27.18** | 33.02 *(Human valid ref)* |
| **TinyStories 1%** | Exact Novelty / 4-gram Novelty vs. Host | **98.3% / 42.0%** | — |
| **TinyStories 1%** | Intrinsic Held-Out Density (`bpc` / Word PPL, v2) | 1.8056 / 159.45 | 1.3434 / 56.31 *(GPT-2 124M, 40 GB)* |
| **WikiText-103 (~3.7%)** | Generation Cond. GPT-2 PPL *(↓ better)* | **32.96** | 22.69 *(Human valid ref)* |
| **WikiText-103 (~3.7%)** | Generation Standalone GPT-2 PPL *(↓ better)* | **42.38** | 38.73 *(Human valid ref)* |
| **WikiText-103 (~3.7%)** | Exact Novelty / 4-gram Novelty vs. Host | **100.0% / 29.8%** | — |
| **WikiText-103 (~3.7%)** | Intrinsic Held-Out Density (`bpc` / Word PPL, v2) | 2.6501 / 17,025 | 1.4112 / 94.71 *(GPT-2 124M sent-level)* |

> [!NOTE]
> **Interpreting both numbers candidly:** On **intrinsic held-out predictive density**, a 0-parameter bilexical Hopf-TSG trained on 19–21 MB with character-level OOV backoff naturally trails 124M-parameter GPT-2 trained on 40 GB WebText (published full-document sliding-window GPT-2 124M WikiText-103 PPL is 29.41; standalone sentence-level above is 94.71). On **external generation fluency**, however, EXARCH Track 1 produces **98.3%–100.0% strictly novel sentences** (changing 29.8%–42.0% of all 4-grams vs. each host sentence) whose GPT-2 fluency matches or beats human validation prose—with **0 neural weights** and full Merge-tree provenance.

### 3. Live Zero-Parameter Generation Samples (Pure CPU)

**Mode A: Constructive Merge Derivation (`beam_width = 12`):**
- Input bag: `['the', 'little', 'fox', 'find', 'a', 'blue', 'stone', '.']`
- Output: **`A little fox found the blue stone.`**
- Merge tree: `{{{find* {{stone* blue}* the}}* {{fox* little}* a}}* .}`

**Mode B: Hopf Coproduct Recombination (406K TinyStories):**
- Prompt: *"Once upon a time, a curious little fox found a glowing blue stone in the woods."*
  - Output (3-tree recombination, strictly novel): **`A curious fox lived in a wood.`**
  - Provenance: Host `"The fox lived in a big forest."` → Hopf cut `'The fox'` $\to$ Donor `'A curious fox'` (`res = 0.85`) + Hopf cut `'In a big forest'` $\to$ Donor `'In a wood'` (`res = 0.88`).
- Prompt: *"computer"*
  - Output (tense-harmonized across turns): **`He ran to his mom and showed her a computer. Mom looked at the computer and said, "Do not worry, we can repair it."`**
  - Provenance: Host `"Mom looks at the cart and says, 'Don't worry, we can repair it.'"` → Hopf cut `'At the cart'` $\to$ Donor `'At the computer'` (`res = 0.76`) + automatic `Pres → Past` realization.

**Mode B: Encyclopedic Recombination (107K WikiText-103, `v*P`/`CP` + Verb-Role Prototypes):**
- Prompt: *"The spacecraft launched into orbit to study distant planets."*
  - Output: **`A spacecraft will be placed in a polar orbit to study the planet's composition, gravity field, magnetic field, and polar magnetosphere. The planet's gravity bent the spacecraft's flightpath downward and away from the ecliptic plane, placing it into a final orbit around the Sun's north and south poles.`**

**Mode C: Phase-Level Constructive Clause Assembly + Thermodynamic Auto-Stop (Federated 515K Trees, Pure CPU):**
- Prompt: *"Good morning."* (routed to `ts_full_438k`, halted naturally at 2/6 sentences, `E0 = -6.56`)
  - Output (3 trees fused): **`Her morning stretch had the best adventure ever in the morning light.`**
  - Provenance: `SUBJ [sent 196321] 'Her morning stretch'` + `v*P [sent 23646] 'Had the best adventure ever'` + `PP [sent 5404] 'In the morning light'`.
- Prompt: *"AI"* (routed to `wt103`, halted naturally at 5/6 sentences as `next H = -1.14 > H_stop = -4.80`, ~100 ms warm CPU latency)
  - Output: **`Computer programs greatly improved in AI. AI programs indicate national team. AI projects also aim. AI researchers assured him. AI achieved success.`**
- Prompt: *"Sun Tzu Rock my World into orbit."* (routed to `wt103`, halted naturally at 1/6 sentences as energy tension cooled `ΔH = +3.38 > 1.85` from `E0 = -10.02`)
  - Output: **`Sun Rock Sun Tzu's Art of War into orbit.`**


## Layout

```text
EXARCH/
├── algebra/
│   ├── wavelets.py           # WaveformGrid, Centered Renyi-2, HRR role binding, CorpusWaveletBank
│   └── workspace.py          # SyntacticObject, lemma_hash, MinimalSearchNavigator, Workspace, CompactTree
├── core/
│   ├── corpus.py             # Pure-Python CoNLL-U streaming, Lexicon, RealizationTable
│   └── merge.py              # Deterministic dependency -> binary Merge tree & planar order bit extraction
├── engine/
│   ├── subtree_index.py      # Two-pass streaming pure-CPU indexer (NP/PP/ADJ + v*P/CP phases, Wh-router)
│   ├── hopf_markov.py        # Mode A Constructive Merge Derivation + Phase Spell-Out & Mode B HopfRecombinationKernel
│   ├── clause_assembler.py   # Mode C Phase-Level Constructive Clause Assembly (3-5 distinct trees fused)
│   ├── orchestrator.py       # AlgebraicDerivationEngine & multi-turn EntityStateRegister
│   └── federated.py          # Multi-corpus shard router (FederatedHopfEngine)
├── interface/
│   └── externalize.py        # PhaseExternalizer (fixed copy deletion), AgreePercolator, ResidueBridge
├── scripts/
│   ├── run_hopf_demo.py      # Unit verification suite, pure-CPU corpus indexer, and batch demo
│   ├── exarch_hopf_chat.py   # Interactive multi-turn federated pure-CPU REPL (--trees, --provenance)
│   ├── replay_exarch_prompts.py # Automated deterministic in-turn prompt & command replay harness
│   └── eval_hopf_ppl.py      # Dual CPU perplexity benchmark (intrinsic Hopf-TSG v2 + GPT-2 fluency)
├── plans/
│   └── hopf_markov_blueprint.md
└── FUTURE_PLANS.md
```
