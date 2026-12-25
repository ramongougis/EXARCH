<p align="center">
  <img src="assets/exarch-header.svg" alt="EXARCH" width="90%"/>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="https://github.com/ramongougis/EXARCH/actions/workflows/codeql.yml"><img src="https://github.com/ramongougis/EXARCH/actions/workflows/codeql.yml/badge.svg" alt="CodeQL Advanced"></a>
  <a href="https://github.com/ramongougis/EXARCH/actions/workflows/scorecard.yml"><img src="https://github.com/ramongougis/EXARCH/actions/workflows/scorecard.yml/badge.svg" alt="Scorecard supply-chain security"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0"></a>
</p>

<h3 align="center"><b>EXact Algebraic Retrieval and Composition over Hopf algebras</b></h3>

---

## Overview

**EXARCH** is a neuro-symbolic language modeling and lossless structural compression architecture that generates prose as **bottom-up binary syntactic Merge trees** (with 1 planar word-order bit per branch + a lightweight Witten–Bell residue coder for surface formatting) rather than flat left-to-right token streams.

- **Working Implementation (`OLD/`):** Full PyTorch training, evaluation, exact round-trip verification, and interactive Merge-tree continuation (`OLD/chat.py`), backed by 14 trained TinyStories and WikiText-103 checkpoints.
- **Exploratory 0-Parameter Spec (`plans/hopf_markov_blueprint.md`):** Archived theoretical design note exploring replacing the Transformer action model with a pure Gibbs–Boltzmann Hopf-algebra Markov chain *(unimplemented blueprint; see `FUTURE_PLANS.md`)*.

---

## Verified Empirical Results (`OLD/reports/2026-10-04_preliminary/report.md`)

### 1. Lossless Byte-Exact Round-Trip (Phase 0)
- Verified across **438,001 TinyStories statements (20,572,681 bytes)** via `OLD/tools/roundtrip.py`: **100.0% byte-for-byte exact reconstruction** from Merge trees + planar order bits + residue symbols.
- **99.23%** of held-out validation statements reconstruct exact surface word order from **1 order bit per internal Merge vertex** alone.

### 2. TinyStories 1% — Complete Bits/Char vs. NanoGPT Baselines

*"Complete bits/char"* includes **both** EXARCH Model E's derivation + word-order bits **and** the full Witten–Bell residue coder (`0.0532 bpc`), making it strictly lossless and directly comparable to standard token language models:

| Model (`6L × 256`, 3 epochs, single seed) | Total / Non-Emb Params | Model E | Residue | **Complete bits/char** *(↓ better)* |
| :--- | :---: | :---: | :---: | :---: |
| **EXARCH Model E: no fragments + φ `learned`** | `9.47M / 7.00M` | `0.9379` | `0.0532` | **`0.9912`** |
| EXARCH Model E: no fragments + φ `renyi2` *(pre-centering fix)* | `9.40M / 6.93M` | `0.9561` | `0.0532` | `1.0093` |
| EXARCH Model E: no fragments + φ `shannon` *(associative control)* | `9.40M / 6.93M` | `0.9602` | `0.0532` | `1.0135` |
| Byte-level nanoGPT baseline | `8.17M / 7.75M` | — | — | `1.0262` |
| GPT-2 BPE nanoGPT baseline | `17.85M / 4.72M` | — | — | `1.0760` |

> [!NOTE]
> **Candid caveats:** Results above are single-seed at 8–9.5M parameters on TinyStories 1% (`0.63×` byte-baseline compute, `~4×` GPT-2-BPE compute due to longer action sequences). Post-fix WikiText-103 (`no_fragments` + `factorized_leaf` + BPE spelling + `COPY`) and full 39,000-pair BLiMP re-runs are queued in [`FUTURE_PLANS.md`](FUTURE_PLANS.md).

---

## Recent Mathematical & Engineering Fixes (`OLD/`)

1. **Centered Rényi-2 Non-Associative Combiner (`OLD/core/phi.py`, `phi_centered=True`):**
   - Previously, uncentered `renyi2_add(x, y, β)` shifted subtree representations downward by $-\ln(2)/\beta \approx -0.693$ per tree level, causing deep subtrees to drift into the associative tropical boundary `min(x, y)` (dropping smooth-chamber occupancy from `84.0% → 36.4%` by depth 10 and collapsing bracketing separation `||((A⊕B)⊕C) - (A⊕(B⊕C))||` to `0.0649`).
   - Adding $+\ln(2)/\beta$ centering preserves exact commutativity (`0.00e+00`), $C^1$ boundary continuity (`4.17e-07`), and full $-\beta(x-y)^2/16$ non-associative curvature—**locking smooth-chamber occupancy at `91.1%` through depth 10 and boosting bracketing separation `4.1×` (`0.0649 → 0.2656`)**.
   - `OLD/model.py` now logs `phi_interior` across **all** tree levels plus `phi_interior_deep` (depths `≥ 2`).
2. **True Joint NLL Loss (`OLD/model.py`, `joint_nll_loss=True`):** Eliminates the `~3.3×` over-weighting of binary externalization order bits relative to lexical/merge actions.
3. **Exact Validation Denominator Accounting (`OLD/train.py`):** Excludes failed/dropped stories from `valid_chars` and `valid_bytes` and reports any discrepancy explicitly.
4. **Prompt-Conditioned Merge-Tree Playground (`OLD/chat.py`):** Converts raw English prompts into Merge-tree action prefixes (via reverse `RealizationTable` lookup, zero external parser required) and generates story continuations with optional live bracketed syntax trees (`--trees`).

---

## Quickstart (`OLD/`)

> [!NOTE]
> Model checkpoints (`*.pt`) and parsed corpus files are gitignored; run `train.py` first (or place a trained run directory under `OLD/logs/<run>/`) before launching `chat.py` or `generate.py`.

```bash
cd OLD

# Train Model E with centered Rényi-2 + joint NLL (produces OLD/logs/<run>/ckpt.pt)
python train.py --data data/tinystories --override recipes/tinystories_1pct.json --run ts1pct_centered_renyi2

# Interactive Merge-tree continuation playground on CPU (loads latest/best checkpoint under OLD/logs/)
python chat.py --trees

# One-shot prompt continuation with live bracketed Merge trees
python chat.py --device cpu --trees --prompt "Once upon a time, a curious little fox found a glowing blue stone in the woods."

# Unconditional sampling with optional training-store novelty penalty
python generate.py --run logs/ts1pct_phi_learned_2026-10-04_16-07-49 --n 3 --temperature 0.8 --trees
```

### Example Live Continuation (`chat.py --trees`, 9.47M params on CPU)

- **Prompt:** *"Once upon a time, a curious little fox found a glowing blue stone in the woods."*
- **EXARCH Output:**
  > *The voice asked the mouse, "what can I do?"*  
  > *The mouse said, "Yes, but be careful. Let's go see what they had found!"*  
  > *The mouse was very curious. He saw a big, mean dog.*  
  > ```text
  > TREE: {{he {see* {a {{dog* mean}* {, big*}}*}}*}* .}
  > ```

---

## Roadmap & Docs

- [`OLD/README.md`](OLD/README.md) — Complete Model E architecture & component specification.
- [`OLD/reports/2026-10-04_preliminary/report.md`](OLD/reports/2026-10-04_preliminary/report.md) — Full preliminary experimental report & ablations.
- [`FUTURE_PLANS.md`](FUTURE_PLANS.md) — Audit log, remaining benchmarks (centered `renyi2` vs. `shannon` vs. `learned`, WikiText-103, full 39K BLiMP), and revival order.
- [`plans/hopf_markov_blueprint.md`](plans/hopf_markov_blueprint.md) — Exploratory 0-parameter Gibbs–Boltzmann Hopf Markov chain blueprint (archived design spec).
