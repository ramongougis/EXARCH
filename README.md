<p align="center">
  <img src="assets/exarch-header.svg" alt="EXARCH" width="90%"/>
</p>

<h3 align="center"><b>EXact Algebraic Retrieval and Composition over Hopf algebras</b></h3>

<br>
<br>

# Components and Construction Plan

*Exact* names the system's core guarantee (byte-for-byte recall); *retrieval* and *composition* are its two roles (lossless recall from the fragment store, and generation); the *Hopf algebra* is the shared structure underneath both, whose coproduct splits trees into the subtrees and contexts the store holds.

EXARCH is a lossless store of statements built on Merge-style syntactic structure, paired with a generative model that serves as both the entropy coder (exact recall) and the sampler (novel generation). Discourse-level coherence comes from a separate, explicitly maintained discourse state.

All numeric thresholds below are proposed starting values. Tune them after Phase 0 measurements, but fix them before running each phase's evaluation so the gates stay honest.

---

## 1. Design principles

- **Losslessness is non-negotiable.** Every statement must round-trip to the exact original bytes. Anything the structure does not determine goes into a receipt (externalization record or residue).
- **The store is independent of the model.** The fragment store is the source of truth. The adaptive arithmetic-coded layer is a regenerable cache, so model updates can never break recall.
- **Every speculative component must be removable.** Each phase has a gate and a kill criterion. If a component's ablation shows no measurable benefit, drop it.
- **Order lives in externalization.** Merge trees are unordered; word order, morphology, and information-structure choices are modeled separately and conditioned on discourse state.

---

## 2. Components

### A. Analysis front end (training time only)

Maps text to the analysis tuple **(Merge tree, externalization record, residue)**.

1. **Parse:** UD dependency parsing (Stanza).
2. **Convert:** Deterministic dependency-to-binary-Merge conversion. Binarization order for a head's dependents follows the fixed head-first slot frame (VERB, ADV, OBJ, ADJ_O, SUBJ, ADJ_S, OBL, DET). The head function is kept as side information (needed for labeling and phases, but outside the magma).
3. **Leaves (SO₀):** Lemmas plus UD feature atoms (e.g. `Number=Plur`, `Tense=Past`), so most morphology moves into the externalization stream.
4. **Coreference:** Entity IDs from Stanza coref or fastcoref.
5. **Externalization record:** Per-node order bit, lemma+features → surface form, null vs. overt choices.
6. **Residue:** Casing, whitespace, unattached punctuation, and any span the parser cannot attach with adequate confidence.

**Low-confidence routing:** spans below a parser-confidence threshold are routed to the residue rather than forced into trees.

### B. Fragment store (model-independent, append-only)

The source of truth for exact recall.

- **Canonicalization:** AHU-style hashing of unordered trees, so identical constituents hash identically regardless of order.
- **Hash-consing:** Shared subtrees stored once (DAG).
- **Fragments:** Subtrees and contexts-with-a-hole, the two sides of the Hopf coproduct Δ(T) = Σ T_v ⊗ T/T_v.
- **Permanent IDs:** Append only, never renumber.
- **Statement record:** Fragment derivation + externalization record + residue.
- **Indexes:**
  - Inverted index: fragment → occurrences (branching points across statements).
  - Similarity graph ("mesh") over fragments for retrieval.
- **Fragment induction:** Start with capped DOP (all subtrees up to depth *k* above frequency *m*). Upgrade to MDL pruning or a Bayesian TSG sampler only once the simple version works.

### C. Generative model (dual role: coder and sampler)

Per-statement factorization given discourse state D:

```
P(s | D) = P(derivation | D) · P(externalization | derivation, D) · P(residue | derivation, externalization)
```

- **Derivation model:** Derivations linearized as action sequences (fragment substitutions, or Merge/shift actions as in RNNGs), modeled with nanoGPT.
- **Externalization model:** Small per-node decisions (order bit, realized form), conditioned on the subtree and on D, so information structure and centering drive passives, topicalization, and pronominalization.
- **Residue model:** Near-deterministic rules plus a tiny character model.

### D. Lexical functions and Merge combiner (φ) — speculative, removable

- Lexical wavelets over SO₀, combined with ⊕\_{Ry₂,β} into compositional embeddings of completed subtrees.
- Fed to C as composition inputs (in the style of Transformer Grammars' composition) and used as the similarity metric for the mesh.
- Trained with a wall-crossing contrastive margin loss.
- fp32 for the combiner; JL-compressed dimension with margin monitoring.

### E. Discourse state

- **Entity grid:** Salience rank and grammatical role per entity.
- **Referent registry (DRT-lite):** Accessibility of discourse referents.
- **SDRT right frontier:** Optional, added in Phase 4 if tooling allows.
- Updated deterministically per statement (from analysis during training, from generated trees during generation).
- **Keyframes:** Full state snapshot every *k* statements, enabling random-access decoding.

### F. Coding and versioning

- rANS or arithmetic coding driven by C's probabilities.
- **Determinism:** Probabilities quantized to fixed point; coder inference runs deterministically (CPU or deterministic kernels with fixed batch composition). GPU nondeterminism will silently corrupt decoding otherwise.
- **Version tags:** Every coded segment records the model version. B's static encoding (fragment IDs under a frozen code) remains the source of truth; the adaptive layer is a cache regenerated on model change.

### Operating modes

| Mode | Mechanism |
| --- | --- |
| Recall | Decode from B (or the cache) by address |
| Generation | Sample from C with temperature and a novelty control (e.g. penalize derivations already present in B) |
| Retrieval-augmented generation | Condition C on fragments pulled from the mesh |

---

## 3. Decisions to freeze before Phase 1

These change fragment IDs if revisited, so settle them once:

1. **SO₀ definition:** Lemma + UD feature atoms (vs. surface morphemes).
2. **Binarization rule:** Head-first slot frame order.
3. **Repetition handling:** Index repetitions by occurrence *within* a statement; share fragments *across* statements. Keep storage sharing (pointers) distinct from semantic identification (copies / FormCopy).
4. **Canonical hashing scheme** for unordered trees.

---

## 4. Construction plan and gates

| Phase | Build | Gate (proceed only if…) | Kill / rethink if… |
| --- | --- | --- | --- |
| 0 | Front end A + round-trip test | 100% exact byte reconstruction on ≥100k held-out statements; residue ≤ 10% of total bits under count models; ≤ 2% of tokens routed to residue for low confidence | Residue > 25% of bits |
| 1 | Fragment store B + static coding | Fragments with freq ≥ 5 cover ≥ 60% of internal nodes; structure + externalization streams within 1.2× of `zstd -19` on raw text | No heavy tail; > 2× zstd |
| 2 | Model C | Total bits/char within 10% of a parameter-matched nanoGPT token baseline (\~100M params, TinyStories) | Gap > 25% and not shrinking across two scales |
| 3 | φ module D + ablations | Removing D lowers BLiMP structural subsets by ≥ 1.5 points or attachment accuracy by ≥ 2 points, beyond 3-seed variance; shuffled-assignment control loses the gain | No effect beyond variance → drop D |
| 4 | Discourse state E + arithmetic coding with keyframes, long documents | Discourse conditioning cuts bits by ≥ 3% on a PG-19 subset; median random-access decode ≤ 50 ms/statement (CPU) at chosen *k* | No measurable bit reduction |
| 5 | Continual learning test | 100% exact decode of all pre-update statements; C's perplexity regression on old data ≤ 5%, compared against a baseline transformer's regression | Any decode failure |
| 6 | Creativity controls + evaluation | Entity-grid coherence of generated documents within 1 SD of real text; MI-decay exponent within ±20% of real text | Coherence far below real text at usable novelty settings |

### Phase notes

**Phase 0.** Start on TinyStories (known baseline). Measure per-stream empirical entropy under simple count models. This is the cheapest high-information step: if the residue is small and externalization is low-entropy, the decomposition is sound.

**Phase 1.** Produces a working lossless store and fragment index, a standalone result. Report fragment frequency distribution and coverage statistics.

**Phase 2.** The critical test. Also answers whether syntactic and distributional representations of the same corpus are complementary or redundant. Expect the structured model to start behind; track whether the gap closes with scale or better fragment induction. If it does not, the system reduces to a token model plus a structured recall cache.

**Phase 3.** Ablation comparisons for the composition input:

- ⊕\_{Ry₂,β} (commutative, non-associative, parameter-free)
- log-sum-exp (associative; bracketing-blind)
- σ(W(x+y)) (learned, commutative)
- no composition input
- shuffled lexical-to-function assignment (geometry preserved)

Evaluate on BLiMP subsets, attachment ambiguities, and morphological bracketing (e.g. \[un\[lock-able\]\] vs. \[\[un-lock\]able\]).

**Phase 4.** Measure bits saved by discourse conditioning, the keyframe spacing vs. random-access trade-off, and mutual-information decay curves (power-law vs. exponential) for generated vs. real text.

**Phase 5.** Add a new domain or vocabulary. Verify exact decode of all prior statements from B; confine and measure forgetting in C.

**Phase 6.** Calibrate the novelty control; score generated documents on entity-grid coherence, RST relation distributions, and semantic-topology profile against the source corpus.

---

## 5. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Parser errors become ground truth | Losslessness is preserved by receipts; route low-confidence spans to residue; track parser confidence |
| Repetition vs. copy ambiguity | Freeze the indexing decision before Phase 1 (Section 3) |
| Coder nondeterminism | Write the encode/decode round-trip test before the model exists; run it in CI on every change |
| Faint bracketing signal in φ (O(β·Δ²)) | fp32 combiner; margin monitoring; drop D if Phase 3 fails |
| Store–model version coupling | Static fragment-ID encoding as source of truth; adaptive layer is a versioned cache |
| Scope creep | Phases 0–2 alone yield a lossless syntactic store, a structured LM, and the syntactic-vs-distributional answer: a complete set of ablation records and a checkpoint. Phases 3–6 proceed only if Phase 2 passes. |

---

## 6. Minimal deliverables by stage

- **After Phase 0:** Round-trip pipeline, per-stream entropy report.
- **After Phase 1:** Lossless fragment store, coverage statistics, compression comparison.
- **After Phase 2:** Structured LM checkpoint, bits/char comparison vs. token baseline, scaling note.
- **After Phases 3–6:** Ablation records for φ, discourse-conditioning results, continual-learning decode guarantee, generation evaluations.

---

## 7. Resources

### Core

- Marcolli, Chomsky & Berwick, *Mathematical Structure of Syntactic Merge: An Algebraic Model for Generative Linguistics* (MIT Press, 2025). The foundation of this project. [MIT Press](https://mitpress.mit.edu/9780262552523/mathematical-structure-of-syntactic-merge/) · [arXiv:2305.18278](https://arxiv.org/abs/2305.18278)
- Chomsky et al., *Merge and the Strong Minimalist Thesis* (Cambridge Elements, 2023). The linguistic reference standard the book formalizes. [doi:10.1017/9781009343244](https://doi.org/10.1017/9781009343244)
- Marcolli & Berwick, "Encoding syntactic objects and Merge operations in function spaces" (2025). Lexical wavelets, thermodynamic semirings, ⊕\_{Ry₂,β}; basis for component D. [arXiv:2507.13501](https://arxiv.org/abs/2507.13501)
- Marcolli, Berwick & Chomsky, "Syntax-semantics interface: an algebraic model" (2023). Interface for discourse updates. [arXiv:2311.06189](https://arxiv.org/abs/2311.06189)
- Marcolli & Skigin, "Merge on workspaces as Hopf algebra Markov chain" (2025). [arXiv:2512.18861](https://arxiv.org/abs/2512.18861)
- Senturia & Marcolli, "The Algebraic Structure of Morphosyntax" (2025). Morphology as a magma of morphological trees. [arXiv:2507.00244](https://arxiv.org/abs/2507.00244)
- Marcolli & Thorngren, "Thermodynamic Semirings" (2011). Origin of the ⊕\_{S,β} construction. [arXiv:1108.2874](https://arxiv.org/abs/1108.2874)

### Fragments, storage and compression

- O'Donnell, *Productivity and Reuse in Language* (MIT Press, 2015). Fragment Grammars; storage vs. computation as inference.
- Cohn, Goldwater & Blunsom (2010); Post & Gildea (2009). Bayesian tree-substitution grammars.
- Bod, Data-Oriented Parsing (1990s). Composition from stored fragments.
- Bille et al., "Tree compression with top trees" (2015); Lohrey et al., TreeRePair / tree straight-line programs. Grammar-based tree compression.
- Delétang et al., "Language Modeling Is Compression" (2023). Model-based arithmetic coding.

### Structure in neural models

- Sartran et al., "Transformer Grammars" (TACL, 2022). Composition of constituents inside attention. [doi:10.1162/tacl_a_00526](https://doi.org/10.1162/tacl_a_00526)
- Dyer et al., Recurrent Neural Network Grammars (2016). Action-sequence derivations.

### Discourse

- Asher & Lascarides, *Logics of Conversation* (2003). SDRT; right frontier constraint.
- Grosz, Joshi & Weinstein, "Centering" (1995); Barzilay & Lapata, entity grid (2008).
- Kamp & Reyle, *From Discourse to Logic* (1993). DRT; accessibility.
- Lin & Tegmark, "Critical behavior in physics and probabilistic formal languages" (2017). MI-decay evaluation.
- Scalvini & Mashaghi, "Semantic Topology" (ACL Findings, 2025). Descriptive evaluation profile. [ACL Anthology](https://aclanthology.org/2025.findings-acl.479/)

### Tools

- [Stanza](https://stanfordnlp.github.io/stanza/) (UD parsing, coreference) · [nanoGPT](https://github.com/karpathy/nanoGPT) · BLiMP · TinyStories · PG-19