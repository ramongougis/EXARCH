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
- **Planar Externalization, Post-Splice Agree & Two-Tier Episodic Working Memory (`interface/externalize.py`, `engine/orchestrator.py`, `engine/hybrid.py`):** Linearizes unordered Merge trees with lower-copy suppression for Internal Merge, propagates subject-verb Number/Gender Agree across spliced boundaries, harmonizes narrative tense via `RealizationTable`, and maintains an **Active Focus + Dormant Episodic Reserve** `EntityStateRegister` (shelving disjoint threads cleanly on topic switches and recalling them automatically if a later prompt overlaps). Optional **Hybrid Mode** (`--mode hybrid` / `/modeH`) unites all four subsystems—using Mode A's bilexical Merge scorer as a subconscious syntactic critic over `/factual` grounding, Mode B Hopf splicing, and Mode C cross-domain phase assembly.
- **Zero-Parameter Semantic & Synonym Bridge (`engine/semantic_bridge.py`):** Resolves out-of-vocabulary (OOV) and ultra-rare prompt terms into corpus-grounded lemmas in <1 ms via derivational morphology stripping, a zero-dependency conceptual synonym/hypernym map (+ optional NLTK WordNet), and spectral SVD nearest-neighbor fallback over `CorpusWaveletBank`, printing auditable `[bridge: ...]` provenance.
- **Disk-Backed SQLite + Memory-Mapped Hopf Store (`engine/disk_store.py`):** Replaces monolithic in-RAM `.pkl.zst` archives with `<shard>.exarch/` directories (`hopf.sqlite` WAL/256 MB mmap + `np.load(..., mmap_mode='r')` float32 waveforms + precomputed Mode A critic cache), booting all **1,032,389 federated trees (`601,546` donors)** in **`13.08s` (`~12×` faster)** with **`1.2 GB` RSS** (`HopfSubtreeIndex.load()` detects `.exarch` directories transparently).


## Quickstart

```bash
# 1. Run mathematical unit tests + build a pure-CPU Hopf index (TinyStories or WikiText-103)
python scripts/run_hopf_demo.py --max-sentences 0 --save-index artifacts/ts_full_438k_hopf.pkl.zst

# Optional: index detokenized WikiText-103 (~3.7% slice, 107K trees, ~17 min on CPU)
python scripts/run_hopf_demo.py \
  --data data/wikitext103_detok/train.conllu.zst \
  --max-sentences 0 \
  --save-index artifacts/wt103_hopf.pkl.zst

# 2. (Optional) Convert .pkl.zst shards to O(1)-RAM SQLite+mmap .exarch disk stores (~12x faster boot!)
python scripts/convert_to_disk_store.py artifacts/wt103_500k_hopf.pkl.zst artifacts/dialogue_hopf.pkl.zst artifacts/ts_full_438k_hopf.pkl.zst

# 3. Launch interactive pure-CPU chat (works identically with .exarch disk stores or .pkl.zst shards — >1M trees!)
python scripts/exarch_hopf_chat.py --index artifacts/wt103_500k_hopf.exarch,artifacts/dialogue_hopf.exarch,artifacts/ts_full_438k_hopf.exarch --mode hybrid --trees --provenance

# Chat commands inside the REPL:
#   /modeH               Hybrid Cognitive Loop (Mode A subconscious ear + /factual + Mode B/C router)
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
| WikiText-103 ~16% CPU index (`wt103_500k_hopf.pkl.zst`) | **476,649** Merge trees (83.2 MB parsed) · **392,861** donors · **162,636** lemmas · **11,895** verb-role prototypes · **393.2 MB** (20m 42s CPU) |
| OASST1 Dialogue CPU index (`dialogue_hopf.pkl.zst`) | **148,414** Merge trees (19.4 MB parsed) · **104,171** donors · **51,192** lemmas · **6,194** verb-role prototypes · **111.8 MB** (4m 27s CPU) |
| Disk-Backed 3-Shard `.exarch` Store (`1,032,389` trees) | **`13.08s`** combined federated cold boot (`critics = 0.00s` precomputed, **`~12×` faster** than `.pkl.zst` ~158s boot) · **`1.2 GB`** RSS · OS-paged `mmap` waveforms |

### 2. Direct Held-Out Density (`bpc`) & 0-Parameter Scaling Curve (`scripts/eval_hopf_ppl.py`, Pure CPU)

All models are evaluated **directly on the exact same 600 unseen human validation sentences** per corpus using strictly normalized ($\sum P(T, \text{text}) \le 1$), tokenization-independent **Bits Per Character (`bpc`, ↓ better)**—with zero tuned mixture constants (Leave-One-Out 3-Level Adaptive Witten-Bell: `Exact Subtree + P_form` $\to$ `Lemma Skeleton + P_surface` $\to$ `Mode A Bilexical Merge`):

| Model / Mode | Params / Training Slice | TinyStories 1% (`bpc` ↓) | WikiText-103 ~3.7% (`107K`) | WikiText-103 ~16% (`476K`) |
| :--- | :--- | :---: | :---: | :---: |
| **EXARCH Hybrid *(LOO-WB-3 Mode A+B+C)*** | 0 neural / pure CPU | **1.6500** *(PPL 103.0)* | **2.5897** | **2.3560** *(PPL 5,775)* |
| **EXARCH Mode C *(LOO-WB-3 Phase Bank)*** | 0 neural / pure CPU | **1.6595** *(PPL 105.8)* | **2.5763** *(Best EXARCH)* | **2.3408** *(Best EXARCH, PPL 5,461)* |
| **EXARCH Mode B *(LOO-WB-3 Hopf $\Delta^c$)*** | 0 neural / pure CPU | **1.6638** *(PPL 107.1)* | **2.5895** | **2.3582** *(PPL 5,823)* |
| **EXARCH Mode A *(Leaf-by-Leaf Merge)*** | 0 neural / pure CPU | **1.7241** *(PPL 126.8)* | **2.5816** | **2.3548** *(PPL 5,750)* |
| **Flat Word 3-gram *(Data-Matched Control)*** | 0 neural / exact same slice | 1.1653 | 1.8843 | — *(detok spacing diff)* |
| **`GPT-2 124M` *(Pre-Trained Reference)*** | 124M / 40 GB WebText | 1.3092 | 1.3037 | 1.3037 |

**Zero-Parameter Scaling Curve (`artifacts/exarch_scaling_curve.json`, Pure CPU):**

| Corpus | `N = 2K` | `N = 10K` | `N = 30K / 50K` | `N = 60K / 200K` | Full Slice (`107K / 407K`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TinyStories** *(Mode A → Hybrid)* | `2.3520 → 2.3542` | `2.1234 → 2.1152` | `1.8786 → 1.8523` | `1.7466 → 1.6837` | **`1.7241 → 1.6500`** (`−0.0741` gain!) |
| **WikiText-103** *(Mode A → Mode C)* | `3.5883 → 3.5891` | `3.0411 → 3.0417` | `2.8067 → 2.8054` | `2.6815 → 2.6785` | **`2.5816 → 2.5763`** *(crossover at 30K!)* |

> [!NOTE]
> **Reading this comparison candidly:** EXARCH scores the **joint tree-and-surface probability** $P(T, \text{text})$ (paying bits to predict the full binary Merge tree, UPOS tags, morphological features, and planar order bits), whereas the flat 3-gram and `GPT-2 124M` score raw surface text $P(\text{text})$ alone—accounting for ~0.5–0.7 `bpc` of structural overhead vs. the data-matched 3-gram control. Crucially, the scaling curve shows **Hopf subtree & phase reuse scales steeply with corpus size**: Hybrid Mode crosses below Mode A at `10K` TinyStories trees and widens its lead to **`−0.0741 bpc`** by `407K` trees (`1.6500` vs. `1.7241`), while Mode C crosses below Mode A at `30K` WikiText-103 trees.

### 3. Live Zero-Parameter Generation Samples (Pure CPU)

**Mode A: Constructive Merge Derivation (`beam_width = 16`, Bilexical Ear + DP/PP Phase Transfer):**
- 8-word bag: `['the', 'little', 'fox', 'found', 'a', 'blue', 'stone', '.']` → **`The little fox found a blue stone.`** (`386 ms`)
- 12-word dual-PP bag: `['the', 'old', 'man', 'sat', 'under', 'the', 'tall', 'tree', 'in', 'the', 'park', '.']` → **`The old man sat under the tall tree in the park.`** (`1.26 s`)
- 12-word SVO+PP bag: `['the', 'happy', 'dog', 'chased', 'a', 'small', 'rabbit', 'through', 'the', 'green', 'forest', '.']` → **`The small rabbit chased a happy dog through the green forest.`** (`1.29 s`)
- 12-word SVO+PP bag: `['the', 'brave', 'boy', 'found', 'a', 'shiny', 'key', 'behind', 'the', 'red', 'door', '.']` → **`A brave boy found the shiny key behind the red door.`** (`1.30 s`)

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

**Hybrid Mode: Mode A Subconscious Ear + `/factual` Anchor + Mode B/C Router + Episodic Reserve (Federated 515K Trees, Pure CPU):**
- Prompt: *"A medieval knight discovers a computer in the forest."* (`SYNTH [Mode C+A]`, 3 trees fused)
  - Output: **`The knight visited the computers beyond the forest.`**
- Prompt: *"Sun Tzu Rock my World into orbit."* (`SYNTH [Mode C+A]` → `SPLICE [Mode B+A]`, 6-sentence fable)
  - Output: **`Rocks sparkled in the sun around the world. It sparkled like the sun, and made the world around him look brighter. The bird wanted to explore the world around him, so it moved closer to the rock.`**
- Prompt: *"Once upon a time, a curious little fox found a glowing blue stone in the woods."* (`SYNTH [Mode C+A]`, Thermodynamic Auto-Stop 1/6, `H = -9.79`, `ModeA_NLL = 4.99`)
  - Output: **`The little fox found a blue stone near the woods.`**
- Prompt: *"chess"* (`FACT` anchor → `SPLICE [Mode B+A]`)
  - Output: **`Chess is a game with black and white pieces that move on a board. Every day after school, she would take out her chess pieces and practice moving them around the board.`**
- Prompt: *"Who is Michael Jordan?"* (`FACT` anchor → `SPLICE [Mode B+A]`)
  - Output: **`After Jordan scored a playoff record 63 points against the Boston Celtics on April 20, 1986, Celtics star Larry Bird described him as "God disguised as Michael Jordan." Jordan also holds the seventh season and playoff scoring averages of 30.1 and 33.4 points per game, respectively.`**


**1M-Tree 3-Shard Federated Hybrid Mode + Semantic Bridge (`wt103_500k.exarch` + `dialogue.exarch` + `ts_full_438k.exarch`, Pure CPU):**
- **OASST1 Dialogue QA:** *"What caused the fall of the Roman Empire?"* → **`The fall of the Roman Empire was a complex and multi-faceted event, and there is no single cause that can be said to be the "reason" for its decline...`**
- **Helpful Coaching:** *"How do I stay motivated while learning a new programming language?"* → **`Identify your motivation: Knowing why you want to learn a new language will help you stay motivated and focused...`**
- **Cross-Domain Topic Switching + Episodic Reserve:** Turn 14 (*"Once upon a time, a little rabbit lost his shiny red kite in the meadow"*, `ts_full`) → Turn 15 (*"What is quantum entanglement in physics?"*, auto-routed to `dialogue`: **`Quantum physics is a branch of science that deals with the behavior and properties of matter and energy at the atomic and subatomic level...`**) → Turn 16 (*"Back in the meadow, did the little rabbit ever find his red kite?"*, snapped back to `ts_full`: **`A little rabbit found a red kite...`**).
- **Zero-Parameter Semantic Bridge (OOV literary prompt):** *"The whimsical automaton brewed chamomile elixir for weary wayfarers."* (`[bridge: chamomile->plant(syn)/flower(syn), wayfarers->traveler(syn)/visitor(syn)]`) → **`Time traveler cut edible plants with different brew methods. Cold brew coffee is smooth and less acidic than other methods...`**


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
│   ├── disk_store.py         # Disk-backed SQLite + mmap .exarch Hopf store (O(1)-RAM cold boot, 1M->10M+ trees)
│   ├── semantic_bridge.py    # Zero-parameter derivational + synonym/hypernym + spectral SVD OOV bridge
│   ├── hopf_markov.py        # Mode A Constructive Merge Derivation + Phase Spell-Out & Mode B HopfRecombinationKernel
│   ├── clause_assembler.py   # Mode C Phase-Level Constructive Clause Assembly (3-5 distinct trees fused)
│   ├── hybrid.py             # Hybrid Cognitive Loop (Mode A subconscious ear + /factual + Mode B/C router)
│   ├── orchestrator.py       # AlgebraicDerivationEngine & two-tier Active Focus + Episodic Reserve register
│   └── federated.py          # Cross-Shard LLR Multi-Corpus Router (FederatedHopfEngine)
├── interface/
│   └── externalize.py        # PhaseExternalizer (fixed copy deletion), AgreePercolator, ResidueBridge
├── scripts/
│   ├── run_hopf_demo.py      # Unit verification suite, pure-CPU corpus indexer, and batch demo
│   ├── convert_to_disk_store.py # Convert .pkl.zst shards to disk-backed SQLite+mmap .exarch stores
│   ├── exarch_hopf_chat.py   # Interactive multi-turn federated pure-CPU REPL (--trees, --provenance)
│   ├── replay_exarch_prompts.py # Automated deterministic in-turn prompt & command replay harness
│   └── eval_hopf_ppl.py      # Direct pure-CPU held-out bpc density benchmark (LOO-WB-3 + scaling curve)
├── plans/
│   └── hopf_markov_blueprint.md
└── FUTURE_PLANS.md
```
