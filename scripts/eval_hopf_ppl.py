# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""scripts/eval_hopf_ppl.py — Dual Pure-CPU Perplexity Benchmark for EXARCH Track 1 (0 Neural Parameters).

Evaluates BOTH:
  1. Intrinsic Held-Out Perplexity (word PPL & bits/char) on valid.conllu.zst via a strictly
     normalized, 0-neural-parameter Probabilistic Hopf Tree-Substitution / Bilexical Merge model
     (trained strictly on the indexed training Merge trees with exact OOV character backoff).
  2. External Fluency Perplexity (scored by GPT-2 124M strictly on CPU, zero GPU touch!) +
     Exact Novelty % + 4-gram Novelty % comparing EXARCH Track 1 generated continuations against
     human ground-truth continuations on held-out validation prompts.

Forces CUDA_VISIBLE_DEVICES="" so GPU tasks running in parallel are 100% untouched.
"""

from __future__ import annotations

import os

# Strictly pure CPU — never touch CUDA!
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EXARCH_ROOT = Path(__file__).resolve().parent.parent
OLD_DIR = EXARCH_ROOT / "OLD"
for p in (str(EXARCH_ROOT), str(OLD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from core.corpus import Sentence, read_conllu  # type: ignore
from core.merge import DEP_AFTER, DEP_BEFORE, SO, dependency_to_merge, leaf_spans, order_bit as old_order_bit  # type: ignore

from engine.hopf_markov import DerivationConfig
from engine.orchestrator import AlgebraicDerivationEngine
from engine.subtree_index import HopfSubtreeIndex


# ==============================================================================
# 1. STRICTLY NORMALIZED 0-PARAMETER HOPF-TSG / BILEXICAL MERGE DENSITY
# ==============================================================================

class HopfTreeSubstitutionLM:
    """Zero-neural-parameter, strictly normalized probabilistic Merge + Hopf-TSG density P(T, text).

    Trained directly from the CompactTrees inside a HopfSubtreeIndex (no extra pass over raw data!).
    Assigns a valid normalized probability distribution summing to <= 1 over all Merge trees and
    surface strings via:
      - Bilexical Head-Dependent Merge probabilities P(dep_head, dep_upos, order_bit | head_lemma, head_upos)
        with Witten-Bell hierarchical backoff (head_lemma -> head_upos -> unigram -> char OOV)
      - Stop/Continue branching probability P(continue | head_lemma, head_upos, n_attached_bin)
      - Morphological realization probability P(feats | lemma, upos) * P(form | lemma, feats)
        with exact character-level backoff (-log(96) nats/char) for unseen forms/lemmas
      - Exact Hopf Donor Subtree mixture (Hopf-TSG): when a constituent matches a training donor
        subtree, blends whole-subtree probability P_donor(sub | head_upos) with recursive Merge!
    """

    CHAR_ALPHABET = 96.0  # Printable ASCII backoff -> guaranteed valid lower bound

    def __init__(self, index: HopfSubtreeIndex):
        self.index = index
        self.lexicon = index.lexicon
        self.upos_table = index.upos_table

        # Root distribution
        self.root_counts: Counter = Counter()
        self.root_total = 0

        # Branching stop/continue: key -> [continue_count, stop_count]
        self.branch_lem: Dict[Tuple[int, int], List[int]] = defaultdict(lambda: [0, 0])
        self.branch_upos: Dict[Tuple[int, int], List[int]] = defaultdict(lambda: [0, 0])

        # Bilexical head -> (dep_head_lid, dep_upos_id, order_bit)
        self.dep_by_lem: Dict[int, Counter] = defaultdict(Counter)
        self.dep_by_lem_tot: Counter = Counter()
        self.dep_by_upos: Dict[int, Counter] = defaultdict(Counter)
        self.dep_by_upos_tot: Counter = Counter()
        self.dep_unigram: Counter = Counter()
        self.dep_unigram_tot = 0

        # Feature realization: (lid, uid) -> Counter(fid)
        self.feats_by_lu: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
        self.feats_by_lu_tot: Counter = Counter()
        self.feats_by_u: Dict[int, Counter] = defaultdict(Counter)
        self.feats_by_u_tot: Counter = Counter()

        # Hopf-TSG whole-constituent donor probability: (head_upos_id) -> Counter(compact_tree)
        self.tsg_by_upos: Dict[int, Counter] = defaultdict(Counter)
        self.tsg_by_upos_tot: Counter = Counter()

        self._fit_from_index()

    def _fit_from_index(self) -> None:
        upos_to_id = {u: i for i, u in enumerate(self.upos_table)}

        # Populate Hopf-TSG donor probabilities from indexed donor subtrees
        for d in self.index.donors:
            # Extract head upos_id from compact_tree head spine
            cur = d.compact_tree
            while not isinstance(cur[0], int):
                cur = cur[0]
            h_uid = cur[2]
            self.tsg_by_upos[h_uid][d.compact_tree] += d.count
            self.tsg_by_upos_tot[h_uid] += d.count

        # Walk every indexed training CompactTree to collect exact Merge counts
        def walk_tree(comp: Tuple, is_root: bool) -> Tuple[int, int, int]:
            """Returns (head_lid, head_uid, n_dependents_on_spine)."""
            if isinstance(comp[0], int):
                lid, fid, uid = comp
                if is_root:
                    self.root_counts[(lid, uid)] += 1
                    self.root_total += 1
                # Leaf stops expanding (0 more dependents)
                self.branch_lem[(lid, 0)][1] += 1
                self.branch_upos[(uid, 0)][1] += 1
                self.feats_by_lu[(lid, uid)][fid] += 1
                self.feats_by_lu_tot[(lid, uid)] += 1
                self.feats_by_u[uid][fid] += 1
                self.feats_by_u_tot[uid] += 1
                return lid, uid, 0

            head_c, dep_c, ob = comp
            h_lid, h_uid, k_prev = walk_tree(head_c, False)
            d_lid, d_uid, _ = walk_tree(dep_c, False)
            k_bin = min(k_prev, 4)
            # Record that head continued expanding at step k_bin
            self.branch_lem[(h_lid, k_bin)][0] += 1
            self.branch_upos[(h_uid, k_bin)][0] += 1
            # Record bilexical Merge emission (dep head + direction)
            ob_i = 0 if ob == DEP_BEFORE else 1
            sym = (d_lid, d_uid, ob_i)
            self.dep_by_lem[h_lid][sym] += 1
            self.dep_by_lem_tot[h_lid] += 1
            self.dep_by_upos[h_uid][sym] += 1
            self.dep_by_upos_tot[h_uid] += 1
            self.dep_unigram[sym] += 1
            self.dep_unigram_tot += 1

            if is_root:
                self.root_counts[(h_lid, h_uid)] += 1
                self.root_total += 1
                # Root stops expanding after its final dependent
                k_end = min(k_prev + 1, 4)
                self.branch_lem[(h_lid, k_end)][1] += 1
                self.branch_upos[(h_uid, k_end)][1] += 1
            return h_lid, h_uid, k_prev + 1

        for s in self.index.sentences:
            walk_tree(s.compact_tree, True)

    def _char_backoff_prob(self, text: str) -> float:
        # Strict geometric length prior * uniform printable ASCII characters
        L = max(1, len(text))
        return (0.15 * (0.85 ** (L - 1))) * ((1.0 / self.CHAR_ALPHABET) ** L)

    def _wb_prob(self, count: int, total: int, n_types: int, backoff_p: float) -> float:
        """Witten-Bell smoothed probability (strictly normalized!)."""
        if total <= 0:
            return backoff_p
        lam = total / (total + max(1, n_types))
        return lam * (count / total) + (1.0 - lam) * backoff_p

    def _prob_branch(self, lid: int, uid: int, k_bin: int, is_continue: bool) -> float:
        idx = 0 if is_continue else 1
        u_pair = self.branch_upos.get((uid, k_bin), [1, 1])
        p_u = (u_pair[idx] + 0.5) / (u_pair[0] + u_pair[1] + 1.0)
        l_pair = self.branch_lem.get((lid, k_bin))
        if l_pair is None:
            return p_u
        tot = l_pair[0] + l_pair[1]
        return self._wb_prob(l_pair[idx], tot, 2, p_u)

    def _prob_dep(self, h_lid: int, h_uid: int, d_lid: int, d_uid: int, ob_i: int, dep_lemma_str: str) -> float:
        sym = (d_lid, d_uid, ob_i)
        p_char = 0.5 * (1.0 / max(1, len(self.upos_table))) * self._char_backoff_prob(dep_lemma_str)
        # Level 1: Unigram
        p_uni = self._wb_prob(self.dep_unigram.get(sym, 0), self.dep_unigram_tot, len(self.dep_unigram), p_char)
        # Level 2: Head UPOS
        u_ctr = self.dep_by_upos.get(h_uid)
        if u_ctr is not None:
            p_u = self._wb_prob(u_ctr.get(sym, 0), self.dep_by_upos_tot[h_uid], len(u_ctr), p_uni)
        else:
            p_u = p_uni
        # Level 3: Head Lemma (Bilexical)
        l_ctr = self.dep_by_lem.get(h_lid)
        if l_ctr is not None:
            return self._wb_prob(l_ctr.get(sym, 0), self.dep_by_lem_tot[h_lid], len(l_ctr), p_u)
        return p_u

    def _prob_surface(self, lid: int, uid: int, fid: int, lemma_str: str, feats_str: str, form_str: str, sent_init: bool) -> float:
        # 1. P(feats | lid, uid)
        p_f_base = 1.0 / max(1, len(self.lexicon.feats))
        fu_ctr = self.feats_by_u.get(uid)
        p_fu = self._wb_prob(fu_ctr.get(fid, 0), self.feats_by_u_tot[uid], len(fu_ctr), p_f_base) if fu_ctr else p_f_base
        flu_ctr = self.feats_by_lu.get((lid, uid))
        p_f = self._wb_prob(flu_ctr.get(fid, 0), self.feats_by_lu_tot[(lid, uid)], len(flu_ctr), p_fu) if flu_ctr else p_fu

        # 2. P(form | lemma, feats) via RealizationTable + exact char backoff
        norm_form = form_str
        if sent_init and norm_form[:1].isupper() and not lemma_str[:1].isupper():
            norm_form = norm_form[:1].lower() + norm_form[1:]
        rc = self.index.realization.counts.get((lemma_str, feats_str))
        p_char = self._char_backoff_prob(form_str)
        if rc:
            tot = sum(rc.values())
            p_form = self._wb_prob(rc.get(norm_form, 0), tot, len(rc), p_char)
        else:
            p_form = p_char
        return max(p_f * p_form, 1e-30)

    def score_sentence_nats(self, sent: Sentence) -> Optional[Tuple[float, int, int]]:
        """Return (total_nats, n_tokens, n_chars) for one held-out Sentence under Hopf-TSG."""
        tokens = sent.tokens
        if not (2 <= len(tokens) <= 36):
            return None
        if tokens[0].form == "=" and tokens[-1].form == "=":
            return None

        upos_to_id = {u: i for i, u in enumerate(self.upos_table)}
        heads = [t.head for t in tokens]
        deprels = [t.deprel for t in tokens]
        lids = [self.lexicon.lemma_rank(t.lemma) for t in tokens]
        fids = [self.lexicon.feats_rank(t.feats) for t in tokens]
        trees = dependency_to_merge(heads, deprels, lids, fids)
        if len(trees) != 1:
            return None

        root = trees[0]
        spans = leaf_spans(root)
        tsg_mix = 0.25  # Strict mixture weight between Hopf donor subtree and recursive Merge

        def eval_node(node: SO, is_root: bool) -> Tuple[float, Tuple, int, int, int]:
            """Returns (nats_for_subtree_internals, compact_tuple, head_lid, head_uid, n_deps)."""
            if node.is_leaf:
                tok = tokens[node.inst]
                lid = node.lemma
                fid = node.feats
                uid = upos_to_id.get(tok.upos, 0)
                nats = 0.0
                if is_root:
                    p_char = (1.0 / max(1, len(self.upos_table))) * self._char_backoff_prob(tok.lemma)
                    p_r = self._wb_prob(self.root_counts.get((lid, uid), 0), self.root_total, len(self.root_counts), p_char)
                    nats -= math.log(max(p_r, 1e-30))
                # Stopping decision for leaf head
                nats -= math.log(max(self._prob_branch(lid, uid, 0, is_continue=False), 1e-30))
                # Morphological & surface form realization
                nats -= math.log(self._prob_surface(lid, uid, fid, tok.lemma, tok.feats, tok.form, sent_init=(node.inst == 0)))
                return nats, (lid, fid, uid), lid, uid, 0

            h_nats, h_comp, h_lid, h_uid, k_prev = eval_node(node.head, False)
            d_nats, d_comp, d_lid, d_uid, _ = eval_node(node.dep, False)
            ob = old_order_bit(node, spans)
            ob_opt = ob if ob in (DEP_BEFORE, DEP_AFTER) else None
            ob_i = 0 if ob == DEP_BEFORE else 1
            comp = (h_comp, d_comp, ob_opt)

            # Find dependent head lemma string for OOV char backoff
            dl = node.dep
            while not dl.is_leaf:
                dl = dl.head
            dep_lem_str = tokens[dl.inst].lemma

            k_bin = min(k_prev, 4)
            step_nats = -math.log(max(self._prob_branch(h_lid, h_uid, k_bin, is_continue=True), 1e-30))
            step_nats -= math.log(max(self._prob_dep(h_lid, h_uid, d_lid, d_uid, ob_i, dep_lem_str), 1e-30))
            rec_nats = h_nats + d_nats + step_nats

            # Hopf-TSG mixture on non-root constituents: blend exact donor subtree probability
            if not is_root:
                t_ctr = self.tsg_by_upos.get(h_uid)
                if t_ctr is not None and comp in t_ctr:
                    p_tsg = t_ctr[comp] / max(1, self.tsg_by_upos_tot[h_uid])
                    # Log-sum-exp of strict mixture: (1 - tsg_mix) * exp(-rec_nats) + tsg_mix * p_tsg
                    a = math.log(1.0 - tsg_mix) - rec_nats
                    b = math.log(tsg_mix) + math.log(max(p_tsg, 1e-30))
                    m = max(a, b)
                    rec_nats = -(m + math.log(math.exp(a - m) + math.exp(b - m)))
                else:
                    rec_nats = rec_nats - math.log(1.0 - tsg_mix)

            if is_root:
                hl = node.head
                while not hl.is_leaf:
                    hl = hl.head
                p_char = (1.0 / max(1, len(self.upos_table))) * self._char_backoff_prob(tokens[hl.inst].lemma)
                p_r = self._wb_prob(self.root_counts.get((h_lid, h_uid), 0), self.root_total, len(self.root_counts), p_char)
                rec_nats -= math.log(max(p_r, 1e-30))
                k_end = min(k_prev + 1, 4)
                rec_nats -= math.log(max(self._prob_branch(h_lid, h_uid, k_end, is_continue=False), 1e-30))

            return rec_nats, comp, h_lid, h_uid, k_prev + 1

        total_nats, _, _, _, _ = eval_node(root, True)
        text = sent.text.strip() if sent.text else " ".join(t.form for t in tokens)
        return total_nats, len(tokens), max(1, len(text))


# ==============================================================================
# 2. EXTERNAL GPT-2 FLUENCY PPL + NOVELTY EVALUATOR (PURE CPU)
# ==============================================================================

def ngram_novelty(gen_text: str, host_text: str, n: int = 4) -> float:
    toks_g = re.findall(r"[a-z0-9']+", gen_text.lower())
    toks_h = re.findall(r"[a-z0-9']+", host_text.lower())
    if len(toks_g) < n:
        return 1.0 if toks_g != toks_h else 0.0
    ng_g = [tuple(toks_g[i : i + n]) for i in range(len(toks_g) - n + 1)]
    ng_h = set(tuple(toks_h[i : i + n]) for i in range(max(0, len(toks_h) - n + 1)))
    novel = sum(1 for g in ng_g if g not in ng_h)
    return novel / max(1, len(ng_g))


def load_gpt2_cpu():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    model.eval()
    return tok, model


def gpt2_ppl_texts(tok, model, texts: Sequence[str]) -> Tuple[float, float]:
    """Return (token_level_ppl, bits_per_char) under GPT-2 124M on pure CPU."""
    import torch

    tot_nats = 0.0
    tot_toks = 0
    tot_chars = 0
    with torch.no_grad():
        for txt in texts:
            if not txt.strip():
                continue
            enc = tok(txt, return_tensors="pt", truncation=True, max_length=512)
            ids = enc["input_ids"]
            if ids.shape[1] < 2:
                continue
            out = model(ids, labels=ids)
            n_pred = ids.shape[1] - 1
            tot_nats += float(out.loss.item()) * n_pred
            tot_toks += n_pred
            tot_chars += len(txt)
    ppl = math.exp(tot_nats / max(1, tot_toks))
    bpc = (tot_nats / math.log(2.0)) / max(1, tot_chars)
    return ppl, bpc


def gpt2_conditional_ppl(tok, model, pairs: Sequence[Tuple[str, str]]) -> float:
    """Conditional GPT-2 PPL of continuation given prompt: P(continuation | prompt)."""
    import torch
    import torch.nn.functional as F

    tot_nats = 0.0
    tot_toks = 0
    with torch.no_grad():
        for prompt, cont in pairs:
            if not prompt.strip() or not cont.strip():
                continue
            p_ids = tok(prompt.strip(), return_tensors="pt", truncation=True, max_length=256)["input_ids"]
            full_ids = tok(prompt.strip() + " " + cont.strip(), return_tensors="pt", truncation=True, max_length=512)["input_ids"]
            p_len = p_ids.shape[1]
            if full_ids.shape[1] <= p_len + 1:
                continue
            logits = model(full_ids).logits
            shift_logits = logits[:, p_len - 1 : -1, :]
            shift_labels = full_ids[:, p_len:]
            loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1), reduction="sum")
            tot_nats += float(loss.item())
            tot_toks += int(shift_labels.numel())
    return math.exp(tot_nats / max(1, tot_toks))


def evaluate_corpus(
    name: str,
    index_path: Path,
    valid_conllu_path: Path,
    n_intrinsic: int,
    n_prompts: int,
    gpt2_bundle,
    temperature: float,
) -> Dict:
    print("\n" + "=" * 76)
    print(f"EVALUATING: {name}  ({index_path.name})")
    print("=" * 76, flush=True)

    t0 = time.perf_counter()
    index = HopfSubtreeIndex.load(index_path)
    print(
        f"  Loaded index in {time.perf_counter() - t0:.2f}s | {len(index.sentences):,} train trees | "
        f"{len(index.donors):,} donors",
        flush=True,
    )

    # Load held-out validation sentences grouped by doc_id
    valid_sents: List[Sentence] = []
    docs: Dict[str, List[Sentence]] = defaultdict(list)
    for s in read_conllu(valid_conllu_path):
        if len(s.tokens) >= 2 and not (s.tokens[0].form == "=" and s.tokens[-1].form == "="):
            valid_sents.append(s)
            docs[s.doc_id].append(s)

    # --- PART A: Intrinsic Held-Out Hopf-TSG Perplexity ---
    t_fit = time.perf_counter()
    hopf_lm = HopfTreeSubstitutionLM(index)
    print(f"  Built 0-param Hopf-TSG density in {time.perf_counter() - t_fit:.2f}s", flush=True)

    tot_nats = 0.0
    tot_toks = 0
    tot_chars = 0
    eval_texts_valid: List[str] = []
    n_scored = 0
    for s in valid_sents:
        res = hopf_lm.score_sentence_nats(s)
        if res is None:
            continue
        nats, ntok, nch = res
        tot_nats += nats
        tot_toks += ntok
        tot_chars += nch
        txt = s.text.strip() if s.text else " ".join(t.form for t in s.tokens)
        eval_texts_valid.append(txt)
        n_scored += 1
        if n_scored >= n_intrinsic:
            break

    intrinsic_word_ppl = math.exp(tot_nats / max(1, tot_toks))
    intrinsic_bpc = (tot_nats / math.log(2.0)) / max(1, tot_chars)
    print(
        f"  [Intrinsic Held-Out, n={n_scored} valid sents] "
        f"EXARCH 0-param Hopf-TSG: Word PPL = {intrinsic_word_ppl:.2f} | bpc = {intrinsic_bpc:.4f}",
        flush=True,
    )

    gpt2_valid_ppl = None
    gpt2_valid_bpc = None
    if gpt2_bundle is not None:
        tok, model = gpt2_bundle
        gpt2_valid_ppl, gpt2_valid_bpc = gpt2_ppl_texts(tok, model, eval_texts_valid[: min(200, len(eval_texts_valid))])
        print(
            f"  [Reference Held-Out, n={min(200, len(eval_texts_valid))} valid sents] "
            f"GPT-2 124M (40GB pre-trained): Token PPL = {gpt2_valid_ppl:.2f} | bpc = {gpt2_valid_bpc:.4f}",
            flush=True,
        )

    # --- PART B: External Fluency PPL & Novelty on Held-Out Prompts ---
    cfg = DerivationConfig(temperature=temperature, seed=42)
    engine = AlgebraicDerivationEngine(index=index, config=cfg)

    prompt_pairs_human: List[Tuple[str, str]] = []
    prompt_pairs_exarch: List[Tuple[str, str]] = []
    exarch_cont_only: List[str] = []
    human_cont_only: List[str] = []
    n_gen_sents = 0
    n_novel_sents = 0
    ng4_novelties: List[float] = []
    latencies_ms: List[float] = []
    sample_outputs: List[Dict] = []

    for doc_id, s_list in docs.items():
        if len(s_list) < 3:
            continue
        p_sent = s_list[0]
        if not (5 <= len(p_sent.tokens) <= 28):
            continue
        prompt_txt = p_sent.text.strip() if p_sent.text else " ".join(t.form for t in p_sent.tokens)
        human_txt = " ".join(
            (x.text.strip() if x.text else " ".join(t.form for t in x.tokens)) for x in s_list[1:3]
        )

        tg = time.perf_counter()
        _, gen_sents = engine.generate_continuation(prompt_txt, n_sentences=2, seed=42 + len(prompt_pairs_exarch))
        dt_ms = (time.perf_counter() - tg) * 1000.0
        if not gen_sents:
            continue

        exarch_txt = " ".join(gs.text for gs in gen_sents)
        latencies_ms.append(dt_ms / len(gen_sents))
        for gs in gen_sents:
            n_gen_sents += 1
            if gs.is_novel:
                n_novel_sents += 1
            ng4_novelties.append(ngram_novelty(gs.text, gs.host_text, n=4))

        prompt_pairs_human.append((prompt_txt, human_txt))
        prompt_pairs_exarch.append((prompt_txt, exarch_txt))
        human_cont_only.append(human_txt)
        exarch_cont_only.append(exarch_txt)

        if len(sample_outputs) < 3:
            sample_outputs.append({"prompt": prompt_txt, "exarch": exarch_txt, "human": human_txt})

        if len(prompt_pairs_exarch) >= n_prompts:
            break

    novelty_pct = 100.0 * n_novel_sents / max(1, n_gen_sents)
    mean_4gram_nov = 100.0 * float(np.mean(ng4_novelties)) if ng4_novelties else 0.0
    mean_lat_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0

    ex_cond_ppl = ex_solo_ppl = hu_cond_ppl = hu_solo_ppl = None
    if gpt2_bundle is not None:
        tok, model = gpt2_bundle
        ex_cond_ppl = gpt2_conditional_ppl(tok, model, prompt_pairs_exarch)
        hu_cond_ppl = gpt2_conditional_ppl(tok, model, prompt_pairs_human)
        ex_solo_ppl, _ = gpt2_ppl_texts(tok, model, exarch_cont_only)
        hu_solo_ppl, _ = gpt2_ppl_texts(tok, model, human_cont_only)
        print(
            f"  [External GPT-2 Fluency, n={len(prompt_pairs_exarch)} held-out prompts]\n"
            f"    EXARCH (0 params): Cond PPL = {ex_cond_ppl:.2f} | Standalone PPL = {ex_solo_ppl:.2f} | "
            f"Exact Novelty = {novelty_pct:.1f}% | 4-gram Novelty vs Host = {mean_4gram_nov:.1f}% | {mean_lat_ms:.0f} ms/sent\n"
            f"    Human GroundTruth: Cond PPL = {hu_cond_ppl:.2f} | Standalone PPL = {hu_solo_ppl:.2f}",
            flush=True,
        )

    return {
        "corpus": name,
        "n_intrinsic_sents": n_scored,
        "intrinsic_hopf_tsg_word_ppl": round(intrinsic_word_ppl, 3),
        "intrinsic_hopf_tsg_bpc": round(intrinsic_bpc, 4),
        "gpt2_valid_ref_ppl": round(gpt2_valid_ppl, 3) if gpt2_valid_ppl else None,
        "gpt2_valid_ref_bpc": round(gpt2_valid_bpc, 4) if gpt2_valid_bpc else None,
        "n_generation_prompts": len(prompt_pairs_exarch),
        "exarch_gpt2_cond_ppl": round(ex_cond_ppl, 3) if ex_cond_ppl else None,
        "exarch_gpt2_standalone_ppl": round(ex_solo_ppl, 3) if ex_solo_ppl else None,
        "human_gpt2_cond_ppl": round(hu_cond_ppl, 3) if hu_cond_ppl else None,
        "human_gpt2_standalone_ppl": round(hu_solo_ppl, 3) if hu_solo_ppl else None,
        "exact_novelty_pct": round(novelty_pct, 2),
        "host_4gram_novelty_pct": round(mean_4gram_nov, 2),
        "mean_ms_per_sentence": round(mean_lat_ms, 1),
        "samples": sample_outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EXARCH Track 1 Dual Perplexity Evaluation (Pure CPU)")
    parser.add_argument("--n-intrinsic", type=int, default=600, help="Held-out sentences for intrinsic Hopf-TSG PPL")
    parser.add_argument("--n-prompts", type=int, default=40, help="Held-out prompts for GPT-2 fluency PPL")
    parser.add_argument("--temperature", type=float, default=0.45)
    parser.add_argument("--skip-gpt2", action="store_true")
    parser.add_argument("--out", type=str, default=str(EXARCH_ROOT / "artifacts" / "hopf_ppl_eval.json"))
    args = parser.parse_args()

    gpt2_bundle = None
    if not args.skip_gpt2:
        try:
            print("Loading GPT-2 (124M) strictly on CPU for reference fluency scoring ...", flush=True)
            gpt2_bundle = load_gpt2_cpu()
            print("  GPT-2 124M ready on CPU (CUDA disabled).", flush=True)
        except Exception as exc:
            print(f"  [WARN] Could not load GPT-2 locally ({exc}); running intrinsic Hopf-TSG only.", flush=True)

    results = []
    targets = [
        (
            "TinyStories 1%",
            EXARCH_ROOT / "artifacts" / "ts_full_438k_hopf.pkl.zst",
            OLD_DIR / "data" / "tinystories" / "valid.conllu.zst",
        ),
        (
            "WikiText-103 (~3.7%)",
            EXARCH_ROOT / "artifacts" / "wt103_hopf.pkl.zst",
            OLD_DIR / "data" / "wikitext103_detok" / "valid.conllu.zst",
        ),
    ]
    for name, idx_p, val_p in targets:
        if idx_p.exists() and val_p.exists():
            results.append(
                evaluate_corpus(name, idx_p, val_p, args.n_intrinsic, args.n_prompts, gpt2_bundle, args.temperature)
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full PPL benchmark JSON -> {out_p}")
    print("ALL_HOPF_PPL_EVAL_OK")


if __name__ == "__main__":
    main()
