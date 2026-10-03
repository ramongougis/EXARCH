<p align="center">
  <img src="assets/exarch-header.svg" alt="EXARCH" width="90%"/>
</p>

<h3 align="center"><b>EXact Algebraic Retrieval and Composition over Hopf algebras</b></h3>

<br>

# Components and Construction Plan

*Exact* names the system's core guarantee (byte-for-byte recall); *retrieval* and *composition* are its two roles (recall and generation); the *Hopf algebra* is the shared structure underneath both, whose coproduct splits trees into the subtrees and contexts the system indexes and generates from.

EXARCH pairs a compressed, losslessly recoverable text record with a Merge-based structural layer that serves three purposes at once: a structural index for lookup, a fragment inventory for generation, and a replay source for consolidation. A generative model over Merge derivations acts as both an entropy coder and a sampler, and a separately maintained discourse state carries document-level coherence.

All numeric thresholds are proposed starting values. Tune them after Phase 0 measurements, but fix them before running each phase's evaluation so the gates stay honest.

---

## 1. Design principles

- **Raw text is the source of truth.** Exact recall comes from the stored text itself, not from reconstructing it out of trees. Every other layer is derived from it and must round-trip to it.
- **Persist what is expensive or nondeterministic; regenerate what is cheap and deterministic.** Parsing is persisted (as versioned standoff annotations). Merge conversion, hashing, DAG construction, φ values, and action sequences are regenerated on demand and treated as disposable caches.
- **Identity is a property of content, not storage history.** Fragments are identified by Merkle content hashes, so any regeneration yields the same identifiers.
- **Every permanent layer is decodable without a model.** Only the arithmetic-coded cache depends on a model version.
- **Every speculative component must be removable.** Each phase has a gate and a kill criterion.
- **Order lives in externalization.** Merge trees are unordered; word order, morphology, and information-structure choices are modeled separately and conditioned on discourse state.
- **Plain language only.** EXARCH handles prose. Non-language spans (code, LaTeX, tables, math) are routed to other models in a larger multi-model system.

---

## 2. Layers at a glance

| Layer | Contents | Persistent? | Model-independent? |
| --- | --- | --- | --- |
| Text record | Raw text, zstd seekable + trained dictionary | Yes (source of truth) | Yes |
| Annotation record | Standoff parse annotations, column-split, zstd | Yes (versioned) | Yes |
| Lexicon + config | Frozen leaf rank table, conversion rules, dictionary versions | Yes (versioned) | Yes |
| Lookup indexes | Structural inverted index (+ optional FM-index) | Yes, but rebuildable | Yes |
| Fragment layer | Merge trees, hash-consed DAG, fragment inventory | No (regenerated) | Yes |
| Training caches | Action-sequence shards, φ values | No (disposable) | — |
| Coded cache | Arithmetic-coded derivations under model C | Optional (version-tagged) | No |

---

## 3. Components

### A. Analysis front end (run once per parser version)

Produces the **annotation record**: everything needed to regenerate Merge trees deterministically from raw text.

1. **Span routing.** A small classifier routes spans, not whole documents: prose goes through EXARCH; code, LaTeX, tables, URLs, and similar go to other models. Span boundaries are recorded so routed material reassembles exactly.
2. **Parse.** UD dependency parsing (Stanza) with coreference (Stanza or fastcoref).
3. **Standoff annotations** per token: lemma ID, feature-bundle ID, head offset, relation label, coreference ID, parser confidence. Tagged with parser version and model hash.
4. **Low-confidence routing.** Spans below a confidence threshold are flagged for the residue path rather than forced into trees.
5. **Corpus hygiene.** For WikiText-103, use the raw version and detokenize `@-@` / `@,@` artifacts before parsing.

**Deterministic conversion (regenerated, not stored):** dependency tree → unordered binary Merge tree. Binarization order for a head's dependents follows the fixed head-first slot frame (VERB, ADV, OBJ, ADJ_O, SUBJ, ADJ_S, OBL, DET). The head function is kept as side information. Leaves (SO₀) are lemmas plus UD feature atoms; functional items (D, T, C, v, P) are leaves like any other.

**Forest outputs.** Fragments, headlines, lists, and telegraphic text may convert to a workspace with several unmerged components (a forest), which the Merge formalism already supports. Only genuinely noisy text needs normalization.

**Optional normalization tier.** For noisy text, a transformer normalizer produces a grammatical version; a deterministic edit script (diff) from normalized to original is stored as a receipt so recall never depends on the normalizer. Measure meaning drift with round-trip checks, and test against the same transformer generating directly without EXARCH.

### B. Fragment layer (derived, regenerable)

Regenerated on demand from text + annotations + lexicon + config.

- **Content hashing (permanent identity):**
  - hash(leaf) = H(lemma, features)
  - hash({a, b}) = H(sort(hash(a), hash(b))) — the sort implements commutativity
  - 128-bit hashes (64-bit carries non-negligible collision risk around 10⁹ distinct nodes)
- **Hash-consed DAG (cache):** each distinct constituent stored once; children precede parents in creation order.
- **Compact encoding (index-local):** sequential node IDs assigned per index build, in topological order. Each internal node is a canonical pair (smaller reference first, so no sign bit is needed). Child references are a 1-bit leaf/node flag plus Elias-δ of either (leaf rank + 1) or (parent ID − child ID). Leaf IDs are frequency ranks from the frozen lexicon.
- **Fragments:** subtrees and contexts-with-a-hole (the two sides of Δ(T) = Σ T_v ⊗ T/T_v). Start with capped DOP extraction (depth ≤ *k*, frequency ≥ *m*, counted in shards); upgrade to MDL pruning or a Bayesian TSG sampler later.
- **Repetitions:** indexed by occurrence within a statement; fragments shared across statements. Storage sharing (pointers) is kept distinct from semantic identification (copies / FormCopy).

### C. Lookup layer

- **Structural inverted index.** Maps fragment hash → postings of locations in the text record as (frame, offset in decompressed frame), not stored trees. Postings are sorted and gap-encoded, with WebGraph-style reference copying between similar lists. A query probes the index; only hit sentences have their trees regenerated.
- **Reordering confined to the index.** Graph reordering (reverse Cuthill–McKee, layered label propagation, Gorder) renumbers freely inside the index to shrink gaps, with a stored permutation map. Permanent identity stays with content hashes.
- **Partner / branching-point queries** ("which constituents does X combine with?") are derived from parent postings.
- **Optional FM-index** (SDSL-lite; r-index for highly repetitive collections) for exact substring search directly over compressed text. Complements the structural index: fragments handle who-did-what-to-whom queries, the FM-index handles exact strings. Build needs RAM several times the text size; add only if exact-phrase search proves useful.
- **Hybrid retrieval** for external consumers: structural matching (precise, parse-dependent) combined with embedding matching (robust to paraphrase).

### D. Storage formats

- **Text record:** zstd seekable format. Frames of one document or a fixed \~64–256 KB; a seek table maps uncompressed offsets to frames. Appending adds frames without touching old ones.
- **Trained dictionary:** `zstd --train` on corpus samples recovers most of the ratio lost to small frames. Frames record their dictionary version; old dictionaries are retained.
- **Annotation record:** column-split streams (lemma IDs, feature IDs, head offsets, relation labels, coreference IDs, confidences), each compressed separately with zstd, with frames aligned to text frames so one lookup fetches matching blocks.
- **Not used for the permanent record:** context-mixing (paq8, cmix) and neural compressors (NNCP, ts_zip), which are too slow for lookup and, in the neural case, model-tied.

### E. Generative model (dual role: coder and sampler)

Per-statement factorization given discourse state D:

```
P(s | D) = P(derivation | D) · P(externalization | derivation, D) · P(residue | derivation, externalization)
```

- **Derivation model:** derivations linearized as action sequences (fragment substitutions or Merge/shift actions as in RNNGs), modeled with nanoGPT.
- **Action vocabulary capped at \~32–64k:** frequent fragments and lemmas get action IDs; rarer material is built compositionally or falls back to a subword/character path. Consider factorized output (fragment shape, then lexical fill). Uncapped, a WikiText-scale lemma vocabulary alone would dominate parameters.
- **Action masking:** valid-action masks keep every output a well-formed tree (or forest). Precompute masks as tensors or compute them on GPU; per-step Python masking can halve throughput.
- **Externalization:** output heads on the same model (order bit, realized form), conditioned on the subtree, D, and a domain/register tag. Morphological realization is a lookup.
- **Residue:** near-deterministic rules plus a tiny character model.

### F. Lexical functions and Merge combiner (φ) — speculative, removable

- Lexical wavelets over SO₀, combined with ⊕\_{Ry₂,β} into compositional embeddings of completed subtrees, fed to E as composition inputs.
- Trained with a wall-crossing contrastive margin loss (pattern separation for trees differing by one bracketing).
- **JL-compressed dimension** (\~2048): exact linear independence would need D ≥ N, i.e. a \~10 GB fp32 dictionary at N ≈ 50k.
- **fp32** for the combiner: the bracketing signal is second-order (≈ β·Δ²) and may vanish in bf16.
- **Fused level-wise kernels:** all merges at one tree depth across a batch run as one elementwise kernel.
- **Differentiable keys:** φ provides continuous keys aligned with discrete fragments, enabling soft retrieval during training and exact lookup at inference.
- **Never used for storage:** a D-sample fp32 function costs far more bits than the tree's entropy.

### G. Discourse state

- **Entity grid:** salience rank and grammatical role per entity.
- **Referent registry (DRT-lite):** accessibility of discourse referents, with timestamps for later belief revision.
- **SDRT right frontier:** optional, Phase 4.
- Updated deterministically per statement; **keyframe** snapshots every *k* statements enable random-access decoding of the coded cache.

### H. Coded cache

- rANS or arithmetic coding under model E's probabilities: the highest-ratio layer, but tied to a model version.
- **Determinism:** fixed-point probabilities; deterministic inference (CPU, or deterministic kernels with fixed batch composition). An encode/decode round-trip test runs in CI on every change.
- **Version tags** on every coded segment. The cache can always be regenerated from the text and annotation records, so model updates never threaten recall.

### Operating modes

| Mode | Mechanism |
| --- | --- |
| Recall | Index lookup → text record frame → exact text. No model involved. |
| Generation | Sample from E with temperature and a novelty control (e.g. penalize derivations whose hashes already exist) |
| Retrieval-augmented generation | Condition E on fragments retrieved from the index |
| Memory for external (frozen) models | Hybrid retrieval into context; retrieved content marked as data, never as instructions |
| Consolidation | Periodic fine-tuning on exact replay from the text record, interleaved with older material (complementary-learning-systems style) |

---

## 4. Decisions to freeze before Phase 1

Revisiting any of these invalidates hashes or annotations, so settle them once:

1. **SO₀ definition:** lemma + UD feature atoms.
2. **Binarization rule:** head-first slot frame order.
3. **Hashing scheme:** Merkle construction above, hash function choice, 128-bit width.
4. **Annotation schema:** fields, encodings, column layout.
5. **Repetition handling:** occurrence-indexed within statements, shared across statements.
6. **Frame policy:** frame size or per-document framing; dictionary training procedure and versioning.
7. **Leaf rank table:** frozen at initial ranking; new items appended; re-ranking only at versioned checkpoints with a remap table.

---

## 5. Corpora

- **Primary:** TinyStories (known baseline), WikiText-103 (raw, detokenized).
- **Middle stage:** a curated prose-only corpus in the low billions of tokens (e.g. cleaned Wikipedia + Gutenberg + PubMed abstracts).
- **Not The Pile as a next step:** roughly half of it is not prose; parsing at that scale takes months on one GPU; and an exact-recall store over it would reproduce PII (e.g. Enron emails) and copyrighted material verbatim. If larger web-scale data is used later, restrict the exact-recall store to a curated, licensed, PII-scrubbed subset.
- **Phase 0 gates set per corpus:** WikiText's residue share and parser error rate will be noticeably higher than TinyStories'.

---

## 6. Construction plan and gates

| Phase | Build | Gate (proceed only if…) | Kill / rethink if… |
| --- | --- | --- | --- |
| 0 | Front end A, annotation record, storage formats D, round-trip test | 100% exact byte reconstruction (text record → annotations → trees → receipts → text) on ≥100k held-out statements; residue ≤ 10% of total bits under count models; ≤ 2% of tokens routed to residue for low confidence | Residue > 25% of bits |
| 1 | Fragment layer B + lookup layer C | Fragments with freq ≥ 5 cover ≥ 60% of internal nodes; full regeneration pass completes in minutes to hours with identical hashes across runs; structure + externalization bits within 1.2× of `zstd -19` on raw text | No heavy tail; hashes not reproducible; > 2× zstd |
| 2 | Model E | Total bits/char within 10% of a parameter-matched nanoGPT token baseline (\~100M params, TinyStories) | Gap > 25% and not shrinking across two scales |
| 3 | φ module F + ablations | Removing F lowers BLiMP structural subsets by ≥ 1.5 points or attachment accuracy by ≥ 2 points, beyond 3-seed variance; shuffled-assignment control loses the gain | No effect beyond variance → drop F |
| 4 | Discourse state G + coded cache H, long documents | Discourse conditioning cuts bits by ≥ 3% on a PG-19 subset; median random-access decode ≤ 50 ms/statement (CPU) at chosen *k* | No measurable bit reduction |
| 5 | Continual learning test | 100% exact recall of all pre-update text; E's perplexity regression on old data ≤ 5%, compared against a baseline transformer's regression | Any recall failure |
| 6 | Creativity controls + evaluation | Entity-grid coherence of generated documents within 1 SD of real text; MI-decay exponent within ±20% of real text | Coherence far below real text at usable novelty settings |

### Phase notes

**Phase 0.** Start on TinyStories. Build the annotation record, the zstd seekable text record with a trained dictionary, and column-split annotation storage. Measure per-stream empirical entropy under simple count models, and compressed size of each annotation column. This is the cheapest high-information step.

**Phase 1.** Regenerate trees from annotations, build the hash-consed DAG and the structural index. Measure:

- bits per internal node, split into leaf-reference and node-reference bits (leaf identities are expected to dominate, which points effort at E's lexical model);
- deduplication ratio (internal nodes before vs. after hash-consing);
- subtree reuse (fraction of new sentences whose largest subtree already exists, and its average size);
- index bits per posting, with and without reordering and reference copying;
- hash reproducibility across two independent regeneration runs;
- lookup latency (index probe → frame decompression → tree regeneration for hits).

**Phase 2.** The critical test; it also answers whether syntactic and distributional representations of the same corpus are complementary or redundant. Expect the structured model to start behind. If the gap does not close, the system reduces to a token model plus a structural index, which syntactic search tools (Odinson, SPIKE) already provide.

**Phase 3.** Ablation comparisons for the composition input: ⊕\_{Ry₂,β}; log-sum-exp (associative, bracketing-blind); σ(W(x+y)) (learned, commutative); no composition input; shuffled lexical-to-function assignment. Evaluate on BLiMP subsets, attachment ambiguities, and morphological bracketing (\[un\[lock-able\]\] vs. \[\[un-lock\]able\]). Also measure the fraction of wall-crossing separation carried by each wavelet scale band, which decides whether coarse-to-fine retrieval is worth building.

**Phase 4.** Measure bits saved by discourse conditioning, keyframe spacing vs. random-access latency, and MI-decay curves for generated vs. real text.

**Phase 5.** Add a new domain or vocabulary. Verify exact recall of all prior text; confine and measure forgetting in E. Test consolidation via exact replay.

**Phase 6.** Calibrate the novelty control; score generated documents on entity-grid coherence, RST relation distributions, and semantic-topology profile against the source corpus.

---

## 7. Extensions (after Phase 2 passes)

- **Retrieval-trained model.** Train a model with the structural index from the start, using φ keys for soft retrieval during training. Predictions to test against an embedding-retrieval baseline: (1) factual recall holds at smaller model size, with store/eval overlap controlled; (2) higher accuracy on argument-structure queries; (3) constituency and tree depth more linearly decodable from the residual stream.
- **Memory for frozen models.** Hybrid structural + embedding retrieval into context, with verified writes, provenance, and timestamped supersession for belief revision.
- **Semantic tier and proposer–verifier loop.** Merge tree → DRS → first-order logic (in the style of Boxer), with an external prover verifying EXARCH's proposals. Reasoning happens in the loop, not in EXARCH alone. Test: EXARCH as proposer vs. a plain token model as proposer at equal verifier and compute budget.
- **Multi-model routing.** EXARCH as the structured language component; attention-based specialists for code and other non-language spans.

---

## 8. Resource estimates (TinyStories + WikiText-103, \~100M-parameter E)

Rough, uncertain by about 2–3×.

| Item | Estimate |
| --- | --- |
| Parsing time | \~half a day to a day on one GPU (Stanza), plus coreference |
| Training compute | \~1.2 × 10¹⁸ FLOPs for \~2B action tokens; \~10–15 hours on a 4090 |
| Training VRAM | 10–20 GB with activations; fits 12–16 GB with checkpointing |
| Host RAM | 32 GB minimum, 64 GB comfortable (fragment counting, index builds, optional FM-index) |
| Disk | Raw corpora \~2–3 GB; compressed text + annotation records a few GB; index a few GB; checkpoints \~1.2–1.6 GB each; \~50 GB workable, \~100 GB comfortable |
| Generation VRAM | \< 2 GB per stream; a 4090 can serve on the order of 100 concurrent streams |
| Generation speed (4090) | \~50–200 words/s naive batch-1; \~300–800 optimized; several thousand aggregate when batched |
| Recall speed | One index probe + one frame decompression; no GPU |

---

## 9. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Parser errors | Low-confidence routing to residue; track confidence; re-parsing is a deliberate, versioned event and hashes show exactly which fragments changed |
| Parser version drift | Annotations persisted and version-tagged; never re-parse implicitly |
| Hash collisions | 128-bit content hashes |
| Repetition vs. copy ambiguity | Frozen indexing decision (Section 4) |
| Action vocabulary explosion | Cap at \~32–64k; compositional fallback; factorized outputs |
| Fragment count explosion | Depth cap *k*, frequency threshold *m*, sharded counting |
| Coder nondeterminism | CI round-trip test before the model exists |
| Faint bracketing signal in φ | fp32 combiner; margin monitoring; drop F if Phase 3 fails |
| Store–model version coupling | Text and annotation records are model-independent; coded cache is version-tagged and regenerable |
| Overlap inflating retrieval results | Deduplicate store against evaluation sets; report results with and without near-duplicates |
| PII / copyright in exact recall | Curated, licensed, scrubbed data for the recall store |
| Memory poisoning (external-model use) | Verified writes, per-entry provenance, retrieved content marked as data |
| Scope creep | Phases 0–2 alone yield a lossless compressed record with a structural index, a structured LM, and the syntactic-vs-distributional answer. Later phases proceed only if Phase 2 passes. |

---

## 10. Minimal deliverables by stage

- **After Phase 0:** Annotation pipeline; compressed text and annotation records; round-trip guarantee; per-stream entropy report.
- **After Phase 1:** Regenerable fragment layer with reproducible hashes; structural index; coverage, reuse, and compression statistics; lookup latency.
- **After Phase 2:** Structured LM checkpoint; bits/char comparison vs. token baseline; scaling note.
- **After Phases 3–6:** Ablation records for φ; discourse-conditioning results; continual-learning recall guarantee; generation evaluations.

---

## 11. Resources

### Core

- Marcolli, Chomsky & Berwick, *Mathematical Structure of Syntactic Merge: An Algebraic Model for Generative Linguistics* (MIT Press, 2025). The foundation of this project. [MIT Press](https://mitpress.mit.edu/9780262552523/mathematical-structure-of-syntactic-merge/) · [arXiv:2305.18278](https://arxiv.org/abs/2305.18278)
- Chomsky et al., *Merge and the Strong Minimalist Thesis* (Cambridge Elements, 2023). The linguistic reference standard the book formalizes. [doi:10.1017/9781009343244](https://doi.org/10.1017/9781009343244)
- Marcolli & Berwick, "Encoding syntactic objects and Merge operations in function spaces" (2025). Lexical wavelets, thermodynamic semirings, ⊕\_{Ry₂,β}; basis for component F. [arXiv:2507.13501](https://arxiv.org/abs/2507.13501)
- Marcolli, Berwick & Chomsky, "Syntax-semantics interface: an algebraic model" (2023). Interface for discourse updates and the semantic tier. [arXiv:2311.06189](https://arxiv.org/abs/2311.06189)
- Marcolli & Skigin, "Merge on workspaces as Hopf algebra Markov chain" (2025). [arXiv:2512.18861](https://arxiv.org/abs/2512.18861)
- Senturia & Marcolli, "The Algebraic Structure of Morphosyntax" (2025). Morphology as a magma of morphological trees. [arXiv:2507.00244](https://arxiv.org/abs/2507.00244)
- Marcolli & Thorngren, "Thermodynamic Semirings" (2011). Origin of the ⊕\_{S,β} construction. [arXiv:1108.2874](https://arxiv.org/abs/1108.2874)

### Fragments, trees and graph compression

- O'Donnell, *Productivity and Reuse in Language* (MIT Press, 2015). Fragment Grammars; storage vs. computation as inference.
- Cohn, Goldwater & Blunsom (2010); Post & Gildea (2009). Bayesian tree-substitution grammars.
- Bod, Data-Oriented Parsing (1990s). Composition from stored fragments.
- Bille et al., "Tree compression with top trees" (2015); Lohrey et al., TreeRePair / tree straight-line programs. Grammar-based tree compression.
- Boldi & Vigna, the WebGraph framework (2004). Gap encoding, reference copying, and node reordering for adjacency compression.
- Cuthill & McKee (1969). Bandwidth-reducing node ordering.

### Text compression and indexing

- zstd: seekable format and dictionary training.
- Ferragina & Manzini, FM-index (2000); Gagie, Navarro & Prezza, r-index (2018). Compressed self-indexes. SDSL-lite for implementation.
- Delétang et al., "Language Modeling Is Compression" (2023). Model-based arithmetic coding.

### Structure, retrieval and memory in neural models

- Sartran et al., "Transformer Grammars" (TACL, 2022). Composition of constituents inside attention. [doi:10.1162/tacl_a_00526](https://doi.org/10.1162/tacl_a_00526)
- Dyer et al., Recurrent Neural Network Grammars (2016). Action-sequence derivations.
- Borgeaud et al., RETRO (2022). Training with a retrieval database; note near-duplicate retrieval effects.
- McClelland, McNaughton & O'Reilly (1995). Complementary learning systems.
- Teyler & DiScenna (1986). Hippocampal indexing theory.
- Valenzuela-Escárcega et al., Odinson; AI2 SPIKE. Syntactic search over corpora (the Phase 2 null baseline for the index).

### Discourse and semantics

- Asher & Lascarides, *Logics of Conversation* (2003). SDRT; right frontier constraint.
- Grosz, Joshi & Weinstein, "Centering" (1995); Barzilay & Lapata, entity grid (2008).
- Kamp & Reyle, *From Discourse to Logic* (1993). DRT; accessibility.
- Bos, Boxer and Nutcracker. DRS construction and theorem-prover-based inference.
- Lin & Tegmark, "Critical behavior in physics and probabilistic formal languages" (2017). MI-decay evaluation.
- Scalvini & Mashaghi, "Semantic Topology" (ACL Findings, 2025). Descriptive evaluation profile. [ACL Anthology](https://aclanthology.org/2025.findings-acl.479/)

### Tools

- [Stanza](https://stanfordnlp.github.io/stanza/) (UD parsing, coreference) · [nanoGPT](https://github.com/karpathy/nanoGPT) · zstd · SDSL-lite · BLiMP · TinyStories · WikiText-103 · PG-19