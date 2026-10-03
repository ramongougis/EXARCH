# Session handoff: first real-data test on 1% of TinyStories

*Written 2026-10-03 at commit `7df890a` ("core folder"), for the next Claude session (cloud) and for Ramon.*

**How to start the next session:** open this repo and say something like
"Read `assets/session.md`, check the environment notes in §7, then let's settle the open decisions in §4 before building anything."

Everything below marked *(estimate)* is a projection, not a measurement. Everything else was read from a
file listing, an API, or a run on Ramon's laptop, with the source given in §8.

---

## 1. Where the project stands

EXARCH is the generative-model side of the README plan: a model **E** over Merge derivations
(README §3.E), with the algebra of Marcolli–Chomsky–Berwick and Marcolli–Skigin underneath.

| Path | Contents |
|---|---|
| `model.py` | Model E: nanoGPT-style transformer over action sequences, masked action head, insertion-index externalization head, optional φ input, sampler with novelty penalty |
| `smoke_test.py` | CPU checks of every component, plus a 220-step toy training run. `python smoke_test.py [--quick]` |
| `config.json` | Default ~Small config. Runs never modify it; recipes are JSON overrides |
| `core/merge.py` | Syntactic objects, 128-bit Merkle content hash, decorated hash carrying the head, Δ^d / Δ^c coproducts, External/Internal Merge, workspaces, hash-consed DAG, UD → Merge converter |
| `core/corpus.py` | CoNLL-U reader, frozen lexicon rank table, realization lookup |
| `core/phi.py` | Lexical Haar wavelets, closed-form Rényi-2 thermodynamic-semiring combiner, composition plans, bracketing margin loss |
| `core/actions.py` | Action vocabulary, tensor validity masks, fragment inventory, transition system, linearize / replay / collate |

**Status.** The smoke test passes. All deterministic checks are exact run to run. The toy training is
**not** bit-reproducible on CPU: two back-to-back runs of identical code ended at different values, so treat
its printed bits/char as a sanity number only.

| Toy run | Final action loss | Bits/char |
|---|---|---|
| 1 | 1.275 | 0.867 |
| 2 | 1.550 | 1.051 |

**Nothing has touched real data yet.** Stanza is not installed, and no parser output exists.

**Design decisions already in the code** that Ramon should confirm at the Phase-1 freeze:
- IM(k) indexes only *movable* terms, the proper descendants of the root's children. Moving a root child returns
  the same unordered tree under the deletion coproduct, so it was excluded as a self-loop.
- The UD-label priority table extends the README's eight-slot frame with AUX, CASE/MARK/CC, OTHER and PUNCT
  priorities, and merges ADJ_O/ADJ_S into one ADJ priority. It is one overridable constant in `core/merge.py`.
- Externalization is one insertion index per created node: where the dependent's yield goes inside the head's
  yield. Discontinuous cases become residue.
- Lemma spell-out longer than `max_spell_bytes` is truncated and counted as residue.

---

## 2. Ramon's working rules (carry these over; the repo has no CLAUDE.md)

1. **Git is Ramon's.** Never run `git add`, `commit` or `push` without asking. After each major change, tell
   him it is ready to commit and push, listing the changed files. Suggest a pull at the start of a session.
2. **No guessing.** Read every metric from its log file before writing it anywhere. Never prefill table values.
   Label projections *(estimate)*. Copy exact text before every edit.
3. **Smoke-test on CPU before anything reaches a paid GPU**: shrink the config, run forward and backward,
   check finiteness.
4. **No dead code.** Remove features that don't work; don't comment them out.
5. **Plans** go in `plans/` (public) or `.claude/plans/` (private, gitignored) inside this repo.
6. **Honest framing.** State a caveat in the same breath as a win. Record negative results. Flag overclaims.
7. **Cost matters.** State $ estimates for proposed compute. Bank the valuable results first.
8. **Decisions about scope, spending and public claims are Ramon's.** Present a recommendation with reasoning,
   then wait.
9. Never propose bf16; it measured worse than fp16 in his other project.
10. All downloaded or generated data goes under `data/`, which is gitignored. `logs/<run>/log.txt` and
    `logs/<run>/config.json` are meant to be tracked; checkpoints are ignored.

---

## 3. The proposal: one test run on 1% of TinyStories

Ramon suggested one hundredth of TinyStories as a test before moving to a bigger dataset on a VM. The previous
session agreed. TinyStories is the README's own Phase 0 starting corpus. It avoids WikiText-103's markup cleanup,
long sentences and heavy rare-word load, and its simple syntax keeps parser error low.

| Item | Size | Source |
|---|---|---|
| TinyStories train split | 2,119,719 stories, 2,008,276,893 bytes | Hugging Face datasets-server |
| TinyStories validation split | 21,990 stories, 17,512,286 bytes | Hugging Face datasets-server |
| **1% training slice** | 21,197 stories, about 20 MB of text | 1% of the train split |
| First train shard, which contains the slice | 248,731,111 bytes | `data/train-00000-of-00004-2d5a1467fff1081b.parquet` |
| Validation parquet | 9,989,127 bytes | `data/validation-00000-of-00001-869c898b519ad725.parquet` |
| Stanza English, full default package | 524,881,049 bytes | `stanfordnlp/stanza-en`, `models/default.zip` |
| Stanza, parsing models only | about 0.35–0.4 GB *(estimate)* | sum of the listed tokenize/mwt/pos/lemma/depparse, pretrain and charlm files |
| Shipped `config.json` model | 124,121,121 parameters, action vocab 50,446 | measured on the meta device |
| Recommended test model | about 5–10M parameters *(estimate)* | 6 layers × 256 wide, vocab sized to the observed lemmas |

Total disk for the test should stay under 1 GB *(estimate)*, inside Ramon's 1–2 GB envelope.

**Recommendations carried from the previous session**
- **Install Stanza with parsing models only, no coreference.** Stanza's English coref files are each about
  136 MB, and their names mark them as LoRA adapters on RoBERTa-large, which implies a separate backbone
  download as well. E does not use coreference before Phase 4.
- **Pilot first.** Parse about 500 stories to measure parser throughput on the actual hardware and catch converter
  edge cases. TinyStories is full of quoted dialogue, which is where non-projective attachments and residue will
  appear. Then run the full 1%.
- **Hold out real validation stories.** Evaluate on about 2,000 stories from the official validation split, never
  trained on.
- **Keep memory flat.** Parse in chunks and store derivations as compact integer action shards on disk under
  `data/`, rather than holding millions of Python tree objects. Keep φ off; it is a Phase 3 component.
- **The shipped config is far too large for ~20 MB of text.** Use a small override instead.

---

## 4. Open decisions for Ramon (answer these first)

These change what the resulting number means, so they are his calls.

1. **Stanza install.** Approve installing Stanza with parsing processors only and no coreference?
2. **Residue accounting.** The model's bits/char currently covers derivation and externalization only. Surface
   forms that miss the realization lookup, capitalization, spacing and sentence segmentation are not coded.
   Recommendation: for this test, report the residue share separately, as the Phase 0 gate does, and label
   the bits/char a lower bound that is not comparable to a token model.
3. **Story context.** Today each sentence is its own sequence ending in END, while a token baseline sees the
   whole story. Recommendation: add a statement-boundary action that resets the workspace and continues, so E
   sees the story so far. It is a small change to the transition system in `core/actions.py`, and the
   comparison is unfair without it.
4. **Baseline.** Recommendation: train a parameter-matched nanoGPT on the same slice and score it on the same
   held-out stories. It costs minutes, and without it the bits/char figure has no reference point. This is
   exactly the Phase 2 gate's comparison, at toy scale.

---

## 5. What to build once the decisions are made

1. A preparation script at the repo root: download the slice and the validation parquet, split stories into
   sentences, parse with Stanza, and write zstd-compressed CoNLL-U under `data/`.
2. A training script at the repo root: build the lexicon, realization table and fragment inventory from the
   training parse; linearize into action shards; train a small E; evaluate on the held-out stories; sample a few
   stories; and write `logs/<run>/log.txt` plus the merged config to `logs/<run>/config.json`.
3. The baseline from decision 4, if approved, logged the same way.
4. Reusable pieces belong in `core/`; entry-point scripts stay at the root next to `model.py`.
5. Extend `smoke_test.py` to cover any new transition-system action before running anything real.

Check that every new output path is ignored by running `git check-ignore -v` on it before writing large files.

---

## 6. What the run should report

- Parser throughput on the pilot, and the projected time for the full slice.
- Residue share: tokens whose surface form misses the realization lookup, and the bits they would cost.
- Inexpressible-node rate from the externalization head.
- Lemma vocabulary size against `n_lemma_actions`, the UNK spell-out rate, and truncated spell-outs.
- Fragment coverage: the share of internal nodes covered by fragments seen at least 5 times. The Phase 1 gate
  is at least 60%, and a 1% slice gives a lower bound.
- Hash-consing deduplication ratio, and identical hashes across two independent regeneration runs.
- Action-sequence length distribution against `block_size`, and maximum stack depth.
- Held-out bits/char for E and for the baseline, with the residue caveat attached.

---

## 7. Environment notes

**Ramon's laptop**, measured 2026-10-03: RTX 2060 Max-Q with 6 GiB VRAM; 15.4 GiB RAM, of which only 2.8 GiB
was free at the time; 28.2 GiB free disk. Python 3.10.11, torch 2.9.1+cu130, xxhash, zstandard 0.25.0,
numpy 1.24.2, datasets 2.17.1, pyarrow 15.0.0, pandas 2.2.0, huggingface_hub 0.34.3. Stanza, spaCy, UDPipe
and pytest were not installed.

**A cloud session runs on different hardware.** Before planning compute, it should check:
- whether a GPU is present, and how much RAM and disk the VM has;
- that `pip install stanza` works and that huggingface.co is reachable, since both the dataset and the Stanza
  models download from there. If either is blocked, ask Ramon to adjust the environment's network settings;
- that `python smoke_test.py --quick` passes there before anything else runs.

Parser throughput on whatever hardware the session has is unknown until the pilot measures it.

---

## 8. Sources

- TinyStories split sizes: `https://datasets-server.huggingface.co/info?dataset=roneneldan/TinyStories`
- TinyStories files: `https://huggingface.co/api/datasets/roneneldan/TinyStories/tree/main`
- Stanza English models: `https://huggingface.co/api/models/stanfordnlp/stanza-en/tree/main/models`
- WikiText-103 raw, for later: train parquet shards of 156,987,808 and 157,088,770 bytes, validation 657,209,
  test 732,610, from `https://huggingface.co/api/datasets/Salesforce/wikitext/tree/main/wikitext-103-raw-v1`
- Theory: Marcolli–Chomsky–Berwick, arXiv:2305.18278; Marcolli–Skigin, arXiv:2512.18861; Marcolli–Berwick,
  arXiv:2507.13501. Full list in the README's Resources section.
