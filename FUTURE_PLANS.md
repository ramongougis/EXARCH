# EXARCH — Future Plans & v2 Revival Roadmap

> **Status:** Parked cleanly while prioritizing `ocv` (Objective Concept Vectors) and `pkmedit` (Product-Key Memory Knowledge Editing Decks).  
> **Audit Date:** 2026-12-21 (comprehensive read-only forensic review of `README.md`, `OLD/model.py`, `OLD/train.py`, `OLD/core/{actions,merge,phi,residue,corpus,baseline,transformer}.py`, `OLD/tools/{train_baseline,blimp_eval,roundtrip,residue_bits}.py`, and `OLD/reports/2026-10-04_preliminary/report.md`).

---

## 1. What Stands Validated in `OLD/` (Keep & Build On)

1. **Lossless Syntactic Factorization Beats NanoGPT on 1% TinyStories:** Model E (`no fragments + learned φ`, `9.47M` params) reached **`0.9912` complete bits/char** (including the full `0.0532 bpc` Witten–Bell residue coder), beating both a parameter-matched byte nanoGPT (`1.0262 bpc`) and a non-embedding-matched GPT-2 BPE nanoGPT (`1.0760 bpc`)!
2. **100% Verified Phase 0 Byte-Exact Round-Trip:** `OLD/tools/roundtrip.py` reconstructed all **`438,001` TinyStories statements (`20,572,681` bytes)** byte-for-byte from Merge trees + planar order bits + residue symbols, with `99.23%` of validation statements planarly exact from 1 bit per internal vertex.
3. **Clean Structural Coherence:** Hard `valid_mask` syntactic constraints + lemma/feature `RealizationTable` realization guarantee grammatically well-formed trees and clean morphology (zero spelling corruption like byte nanoGPT's `"suiccess"` / `"armonitical"`).

---

## 2. Exact Bugs & Methodological Flaws Diagnosed (Fix First When Resuming)

### A. In `OLD/` (Implemented Model E & Evaluation Suite)

| # | Bug / Flaw | Location | Root Cause & Exact Fix |
| :-: | :--- | :--- | :--- |
| **1** | **Rényi-2 Depth-Drift Collapse Into Associative `min`** *(FIXED 2026-12-25)* | `OLD/core/phi.py` (`renyi2_add`) & `OLD/model.py` | Each uncentered `renyi2_add(x, y, beta=1.0)` shifted outputs downward by $\ge \ln(2)/\beta \approx 0.693$, collapsing `interior_fraction` to `36.4%` by depth 10. **Fixed:** Added `centered=True` (`+ln(2)/β`, `phi_centered` in `EXARCHConfig` & `OLD/config.json`) + all-depth `phi_interior` / `phi_interior_deep` logging. Verified on CPU (`D=2048, β=1.0`): locks `interior_fraction = 91.1%` through depth 10 and boosts non-associative bracketing separation **`4.1×` (`0.0649 → 0.2656`)** with `0.00e+00` commutativity error. *(GPU re-training ablation queued.)* |
| **2** | **`1.71%` BLiMP Anomaly & Stanza Parser-Oracle Leak** | `OLD/logs/ts1pct_no_fragments.../blimp.json` (`2/117 = 0.0171`) & `OLD/tools/blimp_eval.py:81–94` | `ts1pct_no_fragments` scored `1.71%` (98.3% inverted) on 117 pairs (`--limit 3`), while `ts1pct_phi_learned` scored `58.97%` on only 195 pairs (`--limit 5`). Neither ran the full `39,000` BLiMP pairs. More fundamentally, scoring BLiMP via Stanza's forced parse of *ungrammatical* sentences leaks parser artifacts into Model E's score. **Fix:** Re-run full `39,000`-pair BLiMP after verifying `no_fragments` vs. `phi_learned`, and report a parser-free / beam-marginalized tree-probability control alongside Stanza-parsed BLiMP. |
| **3** | **WikiText-103 Post-Fix Runs Never Completed** | `OLD/logs/wt103_nofrag_cap32k.../log.txt` (0 steps) & `ts1pct_phi_learned_fl.../log.txt` (stopped step 200) | The report's weak WikiText-103 numbers (`1.9378`–`2.0171`) were strictly from the **broken pre-fix runs** (raw `@-@` markup, fragments ON, byte-by-byte OOV spelling on `9.25%` of tokens). **Fix:** Run the already-built detokenized + `no_fragments` + `factorized_leaf` + `BPE pieces` + `COPY` recipe to completion on WT-103. |
| **4** | **`3.3×` Over-Weighting of Binary Order Bits** *(FIXED 2026-12-25)* | `OLD/model.py` (`EXARCHConfig.joint_nll_loss`) | Previously averaged `nats_action` and `nats_ext` separately, giving easy binary order bits `~3.3×` extra gradient weight. **Fixed:** Added `joint_nll_loss: bool` (enabled in `OLD/config.json`, backward-compatible `False` for legacy checkpoints) optimizing `(nats_action + nats_feats + ext_loss_weight * nats_ext) / (n_action + nats_feats + n_ext)`. |
| **5** | **Silent Denominator Bias on Dropped/Failed Stories + Unmatched Steps** *(Denominator FIXED 2026-12-25)* | `OLD/train.py` & `OLD/tools/train_baseline.py` | **Fixed denominator:** `build_sequences` now returns `kept_valid_ids` so `valid_chars`, `valid_bytes`, and `ResidueCoder` evaluate strictly on linearized stories and log any dropped statements. *(Step-matched baseline re-runs queued.)* |

### B. In the Top-Level `README.md` (Unimplemented 0-Parameter Blueprint)

Note that the top-level `README.md` currently has **no `.py` code implemented** (`algebra/`, `engine/`, `interface/` do not exist yet). Before implementing it, resolve 3 design flaws in the spec:
1. **`0` neural parameters = zero semantic affinity:** Deterministic wavelets on an `N=1024` grid for `8K–32K` lemmas produce pseudo-random $\langle \psi_X, \psi_Y \rangle$ inner products — the Gibbs chain needs learned or corpus-derived semantic wavelets to distinguish plausible merges from grammatical word salad.
2. **Same uncentered `RenyiSemiringCombiner` depth-drift bug** (`README.md:148–160`) carried over from `OLD/core/phi.py`.
3. **Inverted copy-deletion check in `PhaseExternalizer.tree_to_yield`** (`README.md:486–496`): `is_copy=True` sits on the *higher* moved copy (visited first, not yet in `seen_hashes`) while the *lower* copy has `is_copy=False` — so top-down traversal pronounces **both** copies instead of silencing the lower copy. (And under the deletion quotient $T /^d T_v$, the lower copy is already deleted.)

---

## 3. Recommended Revival Order (Post-Grant Research Paper)

1. **Repo Clarity Cleanup:** Before making `EXARCH` public, either move the working Model E code back to root (archiving the 0-param spec in `plans/hopf_markov_blueprint.md`) or add a top-of-README pointer so visitors immediately see the verified `0.9912 bpc` TinyStories results and runnable code.
2. **Centered `renyi2` Ablation (`OLD/core/phi.py`):** Fix the $-\ln(2)/\beta$ depth drift, verify `interior_fraction > 0.7` across *all* tree depths (`L0..L10`), and re-run `renyi2` vs. `shannon` vs. `learned` on TinyStories + full `39,000`-pair BLiMP to give the Marcolli–Berwick bracketing hypothesis its first truly fair test!
3. **Complete Post-Fix WikiText-103 + Compute-Matched Baselines:** Run `wt103_nofrag_cap32k` with detokenization, `factorized_leaf`, `BPE pieces`, `COPY`, exact dropped-char accounting, and joint NLL loss against compute-matched GPT-2 BPE & byte baselines.
4. **Target Venue:** Frame `EXARCH` as a focused **neuro-symbolic / Minimalist syntactic compression & exact structural retrieval** preprint (distinct from `WaveletLM`'s general-purpose end-to-end architecture).
