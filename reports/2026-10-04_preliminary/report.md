# EXARCH model E: preliminary findings

*2026-10-04. Small-scale test runs on a laptop GPU (RTX 2060, 6 GiB). Every number below is read from a run's own
`stats.json`, `residue.json` or `log.txt` (run index in the appendix). Single seed throughout.*

## Summary

On 1% of TinyStories, model E now codes held-out text in fewer bits per character than both nanoGPT token
baselines (matched to the original E's parameter count; see the caveats below). The best build so far, Merge derivations without fragments plus a learned composition input,
reaches **0.9912 bits/char complete**, against 1.0262 for a byte-level nanoGPT and 1.0760 for a GPT-2-BPE nanoGPT.
"Complete" means E's derivation and word-order bits plus a residue coder for everything else in the text, so the
number is comparable with a token model's; a decoder round trip rebuilds every byte from those parts.

Four caveats sit next to that result. It is one seed at 8–9.5M parameters on a simple corpus, with run-to-run
noise of up to about 0.009 bits/char early in training and about 0.002 late. The best E has about 16% more
parameters than the byte baseline (9.47M against 8.17M). Training compute is not matched: E uses about 0.6× the
byte baseline's but about 4× the GPT-2 baseline's, because its action sequences are 2.8× longer than BPE tokens. And on WikiText-103, the only other corpus tried, E was
far behind before today's fixes; its re-run with those fixes is still queued.

Two findings cut against the README's design. Stored fragments make E worse, not better (fragment removal is the
largest single gain of the day). And for the φ composition input, the README's hypothesis, a bracketing-sensitive
Rényi-2 combiner, does no better on bits/char than an associative control, while a plain learned combiner does
best. φ's own gate is BLiMP, which runs overnight.

## 1. Setup

**Data.** TinyStories 1%: the first 21,197 stories of training shard 0 (18,952,627 characters), and 2,000
validation stories (1,591,942 characters). WikiText-103 slice: the first 1,125 training articles, chosen to match
TinyStories 1% in characters (18,958,152), and the full 60-article validation split (1,142,150 characters).
Both corpora are parsed by the same Stanza pipeline (tokenize, mwt, pos, lemma, depparse).

**Model E.** A 6-layer, 256-wide transformer over action sequences: lemma and feature actions, External Merge
(REDUCE), optional fragment actions, and one order bit per vertex for word order (a planar embedding). Recipe
`tinystories_1pct`: lemma cap 8,192, 3 epochs, AdamW, cosine schedule.

**Baselines.** nanoGPT built from the same transformer blocks, trained on the identical `.jsonl` text for the
same 3 epochs. The byte model is matched to E's total parameters, the GPT-2-BPE model to E's non-embedding
parameters (its 50,257-token embedding alone would exceed the budget).

**Metric.** Bits per character of the original held-out text. For E: its derivation + externalization code length
plus the residue coder's (section 2.5). The baselines' numbers are complete by construction.

## 2. Results by category

### 2.1 TinyStories, all runs

| Model | Parameters (total / non-embedding) | E's part | Residue | Complete bits/char |
|---|---|---|---|---|
| E v1 (insertion-index word order, superseded) | 8,254,753 / 4,732,449 | 1.1303 | — | — |
| E v2: closed + context fragments | 8,244,738 / 4,722,434 | 1.0955 | 0.0532 | 1.1487 |
| E: closed fragments only | 7,720,450 / 4,722,434 | 1.0704 | 0.0532 | 1.1237 |
| E: no fragments | 7,196,162 / 4,722,434 | 0.9949 | 0.0532 | 1.0482 |
| E: no fragments + φ `shannon` | 9,404,162 / 6,930,434 | 0.9602 | 0.0532 | 1.0135 |
| E: no fragments + φ `renyi2` | 9,404,162 / 6,930,434 | 0.9561 | 0.0532 | 1.0093 |
| E: no fragments + φ `renyi2`, shuffled lemma assignment | 9,404,162 / 6,930,434 | 0.9544 | 0.0532 | 1.0076 |
| **E: no fragments + φ `learned`** | 9,469,954 / 6,996,226 | 0.9379 | 0.0532 | **0.9912** |
| byte nanoGPT | 8,170,480 / 7,750,312 | — | — | 1.0262 |
| GPT-2 BPE nanoGPT | 17,849,856 / 4,721,920 | — | — | 1.0760 |

![Complete bits/char on TinyStories 1%](fig_tinystories_bits.png)

**Training compute is not matched.** Per epoch, E without fragments trains on 13,364,598 actions, the GPT-2
model on 4,730,875 tokens and the byte model on 18,999,961 bytes. Taking non-embedding parameters × positions as
a rough measure, E without fragments uses about 0.43× the byte baseline's training compute and E with learned φ
about 0.63×, while the GPT-2 baseline uses 0.15×. So E's lead over the byte model comes with less compute, and its
lead over GPT-2 BPE with about 4× more (its action sequences are 2.8× longer than BPE tokens).

*Each E row spans from E's own part (hollow) to the complete number (filled); the span is the residue,
0.0532 bits/char for every E run because it depends only on the annotations and the caps. E v1 has no
complete number: its word-order scheme is retired and its checkpoint no longer loads.*

### 2.2 Word order: one bit per vertex

E v1 placed each new node with an insertion index; E v2 uses the planar embedding of Marcolli–Chomsky–Berwick
(§1.12–1.13): one bit per vertex, dependent before or after the head, with a projective binarization. On the
same data and schedule, E v2's word-order cost fell from 0.2245 to 0.0373 nats per decision and its total from
1.1303 to 1.0955 bits/char. One bit per vertex rebuilds 99.23% of TinyStories validation statements exactly; the
rest are non-planar and coded by the residue coder's order stream.

### 2.3 Fragments: removing them is the largest gain

| Fragments | Training internal nodes covered | E's part | Complete |
|---|---|---|---|
| closed + context (2,048 each) | 80.6% | 1.0955 | 1.1487 |
| closed only (2,048) | 18.9% | 1.0704 | 1.1237 |
| none | 0% | 0.9949 | 1.0482 |

![Learning curves of the fragment ablation](fig_fragment_curves.png)

The ordering held at every matched evaluation step. Removing closed fragments helps most (0.0755 bits/char between
the closed-only and no-fragment runs), removing contexts adds 0.0251. The fragment inventory clears the README's
Phase 1 coverage gate (≥ 60% of internal nodes) and still hurts the model.

An untested explanation: the action masks let E build a node leaf by leaf even where a stored fragment covers it,
so some probability goes to derivations that never occur in training (spurious ambiguity). Masking those
alternatives would test it; until then "no fragments" is the working choice, not a verdict on fragments.

### 2.4 φ composition input

φ (README §3.F) feeds a function-valued embedding of the stack-top subtree back into E. All arms share the
no-fragment build, φ dimension 256 (about 2.2M added parameters), β 1.0 and the bracketing margin loss.

| Combiner | What it tests | E's part | Complete |
|---|---|---|---|
| none | no composition input | 0.9949 | 1.0482 |
| `shannon` | associative (bracketing-blind) control | 0.9602 | 1.0135 |
| `renyi2` | the hypothesis: commutative, non-associative | 0.9561 | 1.0093 |
| `renyi2`, shuffled | lemma → lexical-function assignment permuted (README control) | 0.9544 | 1.0076 |
| **`learned`** | `gelu(W(x+y))`, learned commutative control | 0.9379 | **0.9912** |

A composition input helps by 0.035–0.057 bits/char. Bracketing sensitivity does not: `renyi2` and `shannon`
differ by 0.0041, and the learned control beats both by 0.018–0.022. On this metric the gain comes from feeding a
learned summary of the subtree into E, not from the Rényi-2 operation.

The shuffled control lands 0.0017 from `renyi2`, which is expected and says nothing about φ here: the lexical
function tables are learned from random initialization, so permuting which row each lemma uses only relabels
them. The control needs lexical functions with prior structure (fixed or derived), which this build does not
have. Its real use is as a second initialization of `renyi2`: the three fixed combiners span 0.9544–0.9602,
which is a fair noise band for these arms. The README's gate for φ is BLiMP structural accuracy and attachment,
not bits/char, so this section is a first read rather than the decision.

### 2.5 Residue coder and the Phase 0 round trip

The residue is everything between E's output and the exact text, coded by count models fitted on the training
annotations (Witten–Bell backoff to byte trigrams):

| Stream | What it codes | bits/char (TinyStories valid) |
|---|---|---|
| forms | surface form given lemma + features, sentence-initial capitalization | 0.0278 |
| spacing | whitespace after each word, incl. paragraph breaks and contractions | 0.0210 |
| order | statements one bit per vertex cannot express | 0.0039 |
| receipts | any remaining character difference | 0.0006 |
| **total** | | **0.0532** |

That is 4.6–5.4% of all bits across the E runs (more of the total as E's own part shrinks), inside Phase 0's
limit of 10%. A separate decoder (`tools/roundtrip.py`) rebuilt
all 438,001 TinyStories statements (20,572,681 bytes, train + validation) exactly from E's trees and order bits
plus the residue symbols. The receipts were needed by 23 validation and 393 training stories, all from one
annotation bug (section 4).

### 2.6 WikiText-103 (before today's fixes)

| Model, WT-103 slice | Parameters (total) | E's part | Complete |
|---|---|---|---|
| E, lemma cap 8,192 | 8,252,418 | 2.0171 | not computed |
| E, lemma cap 32,768 | 14,543,874 | 1.9378 | not computed |
| byte nanoGPT | 8,170,480 | — | 1.8205 |
| **GPT-2 BPE nanoGPT** | 17,849,856 | — | **1.7979** |

Even E's own part trails both baselines here. The diagnosis, from the validation parse: the slice has 84,489
training lemmas against the 8,192-lemma cap, so 9.25% of validation tokens were spelled byte by byte (3.91% at a
32,768 cap). 57.6% of those are proper nouns and 46.9% repeat a lemma from earlier in the same article. The
parse also kept WikiText's `@-@` artifacts, which README §3.A says to detokenize first (my deviation). Fixes now
queued: the detokenized re-parse, a no-fragment E at the 32,768 cap, and the rare-word path (BPE spelling pieces
and a copy action) in four variants.

One more WikiText confound: all models see 1,024 positions, but a position holds about 2,340 characters of
context for E (cap 8,192), 4,650 for GPT-2 BPE and 1,024 for the byte model.

### 2.7 Samples side by side

First T=0.8 sample of each model, verbatim (E's text is realized from lemmas and features, so its spacing is the
parser's tokenization):

| Model | First T=0.8 sample (truncated at 350 characters) |
|---|---|
| byte nanoGPT | Once upon a time, there was a little boy named Timmy. Timmy loved playing with his toy car in a party. One day, Timmy went outside to play outside and had a suic. His toy car was very old and saw his suiccess. "Look, my car!" Timmy replied. "I need to see the suiccess," he said. "What is that was a big kite on it. What was you doing?" Timmy replied… |
| GPT-2 BPE nanoGPT | Once upon a time, there was a happy little girl named Tom. She had a teddy bear and loved helping her. One day, Lily's mom said, "Mom, let's go on your way to your lunch!" Lily felt so happy that she didn't like to do. She tried to eat his birthday. As she got a boy went for a big, but she was not happy to be patient and was okay. Lily was very hap… |
| E v2 (fragments) | Once upon a time , there was a boy named Timmy . Timmy loved to play with his toys . One day , his mommy said , " let 's go on a adventure . Sure , Timmy was hungry ! " Mr. Timmy smiled replied and said " No , I want small ! What are you doing , snow ? I 'm know I forget healthy . " Timmy split very high and set it away . Suddenly , Timmy saw a sli… |
| E, no fragments | Once upon a time , there was a little girl named Lily . She loved going to the store with her family . One day , she wanted to put the opera for her mommy . She asked her mommy to wash it , and her mommy said , " Yes ! So , Lily and her mommy grabbed the drawings and put up the clown tightly . Her mom told her to be careful and keep calm . In the e… |
| E, no fragments + φ renyi2 | Once upon a time , there was a little girl named Lily . She loved going for a walk with her family . One day , Lily saw a big dog in the park . She decided to run and play . Pulled the dog and ran away . Lily felt sad and ran away . She said , " sweetie , I will play with you soon . Sometimes it is not near . " Lily was sad , he went back and did n… |
| E, no fragments + φ learned | Once upon a time , there was a little girl named Lily . She loved going to the zoo with her family . One day , Lily saw a big candy and really wanted to eat it all . She said , " No , Lily . Do not get great . " Lily felt sad and did not know where she could go . She played with the truck all day . Suddenly , she heard a loud shout . Her mom came r… |
| WT-103 byte nanoGPT | = = = = = = = Carls ( 1990 ) = = = = = White New York Tracks ( 1992 ) was 1996 , in 1994 and 2015 , for southeast extra of shiping system with the armonitical between John Brooks of the 1990 November 2012 . The style was resulted to be several characters and the based of the New York Haiting Railway to the reach . In 2014 , such as the different wa… |
| WT-103 GPT-2 BPE nanoGPT | = The conventional actors began to any of building during the population of the television Jennings together in the world . However , the Soviet text , the Assembly were taken from the resulted in the parts of the government , in 1893 . The custody — the United Kingdom , was two , one of the Supreme Geographic and all other popular and the first Sc… |
| WT-103 E, cap 32,768 (old parse) | , as one of the low concept was applied of the technology . The critical song has a Alice 's top of identity he also said a way , causing the chorus with WrestleMania MS 's game . First version was released with its role That became who had drawn in a title without her ultimate divorce , " He considered a his list " . And dismissed she wrote Eaton … |

## 3. Gate status (README section 6)

| Phase | Gate | Status at this scale |
|---|---|---|
| 0 | 100% exact byte reconstruction on ≥ 100k held-out statements | Passed on TinyStories: 438,001 statements exact (30,508 of them held out) |
| 0 | residue ≤ 10% of total bits | Passed: 4.6–5.4% |
| 0 | ≤ 2% of tokens routed to residue for low confidence | Not built (no confidence routing yet) |
| 1 | fragments with freq ≥ 5 cover ≥ 60% of internal nodes; hashes reproducible | Passed (80.6%; identical hashes), though fragments hurt E |
| 1 | structure + externalization within 1.2× of `zstd -19` | Not measured |
| 2 | complete bits/char within 10% of a parameter-matched baseline (~100M params) | At 8–9.5M on 1% of TinyStories: better than both baselines; not yet at the gate's scale |
| 3 | removing φ lowers BLiMP structural accuracy | Pending: BLiMP scoring runs overnight |

## 4. What was missing, inactive or wrong

- **φ never trained before today:** train.py did not build φ's inputs, so `use_phi: true` would have trained
  silently without it. Now built, verified against the reference path, and the model refuses to train φ without
  its inputs.
- **No residue coder before today:** earlier E numbers were lower bounds, and the "upper bound" printed beside them
  left out spacing, segmentation and casing.
- **Contraction spacing dropped by our CoNLL-U writer:** range lines for "couldn't" lost their `SpaceAfter=No`.
  Fixed for future parses; the existing records pay for it in receipts.
- **WikiText-103 parsed without detokenization** (README §3.A item 5). Fixed; re-run queued.
- **Never exercised:** Internal Merge (the dependency-tree linearizer never emits it), discourse state and its
  conditioning tag, the novelty penalty in sampling, the coded cache.
- **Capped:** the fragment inventory (2,048 + 2,048, hit on both corpora) and the WikiText lemma vocabulary.
- **Run-to-run noise** measured by accident: a restarted run with the same seed and data differed by 0.0089
  bits/char at step 500 and by 0.0021 at step 3,500.

## 5. Preliminary judgment

On simple narrative text at small scale, E is useful as a language model: a pure Merge-derivation model without
fragments comes within 2.1% of a byte-level transformer with more parameters, and adding a learned composition
input puts it 3.4% ahead, with the full residue paid. It gets there through a different factorization of the
same text, which is the README's Phase 2 question, and the answer so far is that the structural route does not
cost compression.

What this does not show: that the advantage survives scale, seeds, compute matching (E uses less training compute
than the byte baseline but about 4× that of the GPT-2 baseline), a parameter-matched rerun of the byte baseline,
or open-vocabulary text (WikiText is pending, and E was well behind there before the fixes); that the README's
specific φ hypothesis holds (on bits/char it does not distinguish itself); or anything about the uses that
motivate EXARCH beyond compression: exact recall, structural retrieval and controlled generation are not measured
here.

## 6. Next

1. WikiText-103 with the fixes, then the rare-word path variants (queued, overnight).
2. BLiMP structural accuracy for every TinyStories and WikiText run, φ's actual gate (queued after).
3. A canonical-derivation mask to test whether fragments fail from spurious ambiguity.
4. A byte baseline matched to the best E's 9.47M parameters, and a second seed of the best E.
5. Discourse state (coreference, entity grid), the last component of the build cycle; full-dataset runs on RunPod.

## Appendix: run index

| Run folder (`logs/`) | Kind | Data | E's part | Complete bits/char |
|---|---|---|---|---|
| `base_byte_2026-10-03_22-59-17` | baseline-byte | `data/tinystories` | — | 1.0262 |
| `base_gpt2_2026-10-04_00-40-57` | baseline-gpt2 | `data/tinystories` | — | 1.0760 |
| `tinystories_1pct_2026-10-03_22-09-32` | E | `data/tinystories` | 1.1303 | — |
| `tinystories_1pct_planar_2026-10-03_23-50-46` | E | `data/tinystories` | 1.0955 | 1.1487 |
| `ts1pct_closed_fragments_only_2026-10-04_12-08-00` | E | `data/tinystories` | 1.0704 | 1.1237 |
| `ts1pct_no_fragments_2026-10-04_11-35-24` | E | `data/tinystories` | 0.9949 | 1.0482 |
| `ts1pct_phi_learned_2026-10-04_16-07-49` | E | `data/tinystories` | 0.9379 | 0.9912 |
| `ts1pct_phi_renyi2_2026-10-04_14-00-21` | E | `data/tinystories` | 0.9561 | 1.0093 |
| `ts1pct_phi_shannon_2026-10-04_15-37-15` | E | `data/tinystories` | 0.9602 | 1.0135 |
| `ts1pct_phi_shuffled_2026-10-04_16-37-01` | E | `data/tinystories` | 0.9544 | 1.0076 |
| `wt103_base_byte_2026-10-04_02-38-32` | baseline-byte | `data/wikitext103` | — | 1.8205 |
| `wt103_base_gpt2_2026-10-04_03-18-21` | baseline-gpt2 | `data/wikitext103` | — | 1.7979 |
| `wt103_cap32k_2026-10-04_07-09-33` | E | `data/wikitext103` | 1.9378 | — |
| `wt103_tsmatched_2026-10-04_02-13-56` | E | `data/wikitext103` | 2.0171 | — |
