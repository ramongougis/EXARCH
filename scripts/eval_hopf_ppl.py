# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""scripts/eval_hopf_ppl.py — Dual Pure-CPU Perplexity Benchmark for EXARCH Track 1 (0 Neural Parameters).

Runs in isolated low-RAM subprocess stages (zero torch/index RAM overlap, CUDA_VISIBLE_DEVICES=""):
  Stage 1 (`--stage ts`): Pure-NumPy intrinsic Hopf-TSG PPL & bpc + 30 held-out generations on TinyStories 1%
  Stage 2 (`--stage wt`): Pure-NumPy intrinsic Hopf-TSG PPL & bpc + 30 held-out generations on WikiText-103 (~3.7%)
  Stage 3 (`--stage gpt2`): Offline CPU GPT-2 (124M) scoring of held-out refs, EXARCH generations, & human ground truth
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EXARCH_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = EXARCH_ROOT / "data"
if str(EXARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(EXARCH_ROOT))


# ==============================================================================
# 1. STRICTLY NORMALIZED 0-PARAMETER HOPF-TSG v2 (SIBLING + CHAR-BIGRAM BACKOFF)
# ==============================================================================

class HopfTreeSubstitutionLM:
    """Zero-neural-parameter, strictly normalized Hopf-TSG v2 density P(T, text).

    Upgrades over v1:
      - Empirical corpus character-bigram OOV backoff (strictly normalized over ASCII + <eos>)
        instead of flat 1/96 uniform characters -> dramatically sharper on unseen proper nouns!
      - Sibling-conditioned bilexical Merge probability P(dep | head_lemma, prev_dep_upos)
        backing off smoothly via Witten-Bell -> (head_lemma) -> (head_upos, prev_dep_upos) -> (head_upos) -> unigram -> char-bigram!
    """

    CHAR_ALPHABET = 97.0  # 96 printable ASCII + <eos>

    def __init__(self, index):
        self.index = index
        self.lexicon = index.lexicon
        self.upos_table = index.upos_table

        self.root_counts: Counter = Counter()
        self.root_total = 0

        self.branch_lem: Dict[Tuple[int, int], List[int]] = defaultdict(lambda: [0, 0])
        self.branch_upos: Dict[Tuple[int, int], List[int]] = defaultdict(lambda: [0, 0])

        # Sibling-conditioned + bilexical Merge tables
        self.dep_by_lem_sib: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
        self.dep_by_lem_sib_tot: Counter = Counter()
        self.dep_by_lem: Dict[int, Counter] = defaultdict(Counter)
        self.dep_by_lem_tot: Counter = Counter()
        self.dep_by_upos_sib: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
        self.dep_by_upos_sib_tot: Counter = Counter()
        self.dep_by_upos: Dict[int, Counter] = defaultdict(Counter)
        self.dep_by_upos_tot: Counter = Counter()
        self.dep_unigram: Counter = Counter()
        self.dep_unigram_tot = 0

        # Empirical character-bigram OOV model (fitted strictly on training lexicon lemmas)
        self.char_bg: Dict[str, Counter] = defaultdict(Counter)
        self.char_bg_tot: Counter = Counter()
        self.char_uni: Counter = Counter()
        self.char_uni_tot = 0

        self.feats_by_lu: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
        self.feats_by_lu_tot: Counter = Counter()
        self.feats_by_u: Dict[int, Counter] = defaultdict(Counter)
        self.feats_by_u_tot: Counter = Counter()

        self.tsg_by_upos: Dict[int, Counter] = defaultdict(Counter)
        self.tsg_by_upos_tot: Counter = Counter()

        self._fit_from_index()

    def _fit_from_index(self) -> None:
        from core.merge import DEP_BEFORE

        # Fit empirical character-bigram backoff from training lexicon
        for lid in range(1, len(self.lexicon)):
            w = self.lexicon.lemma_string(lid)
            prev = "^"
            for ch in w:
                self.char_bg[prev][ch] += 1
                self.char_bg_tot[prev] += 1
                self.char_uni[ch] += 1
                self.char_uni_tot += 1
                prev = ch
            self.char_bg[prev]["$"] += 1
            self.char_bg_tot[prev] += 1
            self.char_uni["$"] += 1
            self.char_uni_tot += 1

        for d in self.index.donors:
            cur = d.compact_tree
            while not isinstance(cur[0], int):
                cur = cur[0]
            h_uid = cur[2]
            self.tsg_by_upos[h_uid][d.compact_tree] += d.count
            self.tsg_by_upos_tot[h_uid] += d.count

        def walk_tree(comp: Tuple, is_root: bool) -> Tuple[int, int, int, int]:
            """Returns (head_lid, head_uid, n_deps, last_dep_uid)."""
            if isinstance(comp[0], int):
                lid, fid, uid = comp
                if is_root:
                    self.root_counts[(lid, uid)] += 1
                    self.root_total += 1
                self.branch_lem[(lid, 0)][1] += 1
                self.branch_upos[(uid, 0)][1] += 1
                self.feats_by_lu[(lid, uid)][fid] += 1
                self.feats_by_lu_tot[(lid, uid)] += 1
                self.feats_by_u[uid][fid] += 1
                self.feats_by_u_tot[uid] += 1
                return lid, uid, 0, -1

            head_c, dep_c, ob = comp
            h_lid, h_uid, k_prev, prev_duid = walk_tree(head_c, False)
            d_lid, d_uid, _, _ = walk_tree(dep_c, False)
            k_bin = min(k_prev, 4)
            self.branch_lem[(h_lid, k_bin)][0] += 1
            self.branch_upos[(h_uid, k_bin)][0] += 1
            ob_i = 0 if ob == DEP_BEFORE else 1
            sym = (d_lid, d_uid, ob_i)
            self.dep_by_lem_sib[(h_lid, prev_duid)][sym] += 1
            self.dep_by_lem_sib_tot[(h_lid, prev_duid)] += 1
            self.dep_by_lem[h_lid][sym] += 1
            self.dep_by_lem_tot[h_lid] += 1
            self.dep_by_upos_sib[(h_uid, prev_duid)][sym] += 1
            self.dep_by_upos_sib_tot[(h_uid, prev_duid)] += 1
            self.dep_by_upos[h_uid][sym] += 1
            self.dep_by_upos_tot[h_uid] += 1
            self.dep_unigram[sym] += 1
            self.dep_unigram_tot += 1

            if is_root:
                self.root_counts[(h_lid, h_uid)] += 1
                self.root_total += 1
                k_end = min(k_prev + 1, 4)
                self.branch_lem[(h_lid, k_end)][1] += 1
                self.branch_upos[(h_uid, k_end)][1] += 1
            return h_lid, h_uid, k_prev + 1, d_uid

        for s in self.index.sentences:
            walk_tree(s.compact_tree, True)

    def _char_backoff_prob(self, text: str) -> float:
        """Strictly normalized empirical character-bigram probability with <eos> stop symbol."""
        p_unif = 1.0 / self.CHAR_ALPHABET
        log_p = 0.0
        prev = "^"
        for ch in list(text) + ["$"]:
            p_u = self._wb_prob(self.char_uni.get(ch, 0), self.char_uni_tot, len(self.char_uni), p_unif)
            bg_ctr = self.char_bg.get(prev)
            if bg_ctr is not None:
                p_c = self._wb_prob(bg_ctr.get(ch, 0), self.char_bg_tot[prev], len(bg_ctr), p_u)
            else:
                p_c = p_u
            log_p += math.log(max(p_c, 1e-12))
            prev = ch
        return math.exp(max(log_p, -65.0))

    def _wb_prob(self, count: int, total: int, n_types: int, backoff_p: float) -> float:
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

    def _prob_dep(self, h_lid: int, h_uid: int, prev_duid: int, d_lid: int, d_uid: int, ob_i: int, dep_lemma_str: str) -> float:
        sym = (d_lid, d_uid, ob_i)
        p_char = 0.5 * (1.0 / max(1, len(self.upos_table))) * self._char_backoff_prob(dep_lemma_str)
        p_uni = self._wb_prob(self.dep_unigram.get(sym, 0), self.dep_unigram_tot, len(self.dep_unigram), p_char)
        u_ctr = self.dep_by_upos.get(h_uid)
        p_u = self._wb_prob(u_ctr.get(sym, 0), self.dep_by_upos_tot[h_uid], len(u_ctr), p_uni) if u_ctr else p_uni
        us_ctr = self.dep_by_upos_sib.get((h_uid, prev_duid))
        p_us = self._wb_prob(us_ctr.get(sym, 0), self.dep_by_upos_sib_tot[(h_uid, prev_duid)], len(us_ctr), p_u) if us_ctr else p_u
        l_ctr = self.dep_by_lem.get(h_lid)
        p_l = self._wb_prob(l_ctr.get(sym, 0), self.dep_by_lem_tot[h_lid], len(l_ctr), p_us) if l_ctr else p_us
        ls_ctr = self.dep_by_lem_sib.get((h_lid, prev_duid))
        if ls_ctr is not None:
            return self._wb_prob(ls_ctr.get(sym, 0), self.dep_by_lem_sib_tot[(h_lid, prev_duid)], len(ls_ctr), p_l)
        return p_l

    def _prob_surface(self, lid: int, uid: int, fid: int, lemma_str: str, feats_str: str, form_str: str, sent_init: bool) -> float:
        p_f_base = 1.0 / max(1, len(self.lexicon.feats))
        fu_ctr = self.feats_by_u.get(uid)
        p_fu = self._wb_prob(fu_ctr.get(fid, 0), self.feats_by_u_tot[uid], len(fu_ctr), p_f_base) if fu_ctr else p_f_base
        flu_ctr = self.feats_by_lu.get((lid, uid))
        p_f = self._wb_prob(flu_ctr.get(fid, 0), self.feats_by_lu_tot[(lid, uid)], len(flu_ctr), p_fu) if flu_ctr else p_fu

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

    def score_sentence_nats(self, sent) -> Optional[Tuple[float, int, int]]:
        from core.merge import DEP_AFTER, DEP_BEFORE, dependency_to_merge, leaf_spans, order_bit as old_order_bit  # type: ignore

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
        tsg_mix = 0.25

        def eval_node(node, is_root: bool) -> Tuple[float, Tuple, int, int, int, int]:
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
                nats -= math.log(max(self._prob_branch(lid, uid, 0, is_continue=False), 1e-30))
                nats -= math.log(self._prob_surface(lid, uid, fid, tok.lemma, tok.feats, tok.form, sent_init=(node.inst == 0)))
                return nats, (lid, fid, uid), lid, uid, 0, -1

            h_nats, h_comp, h_lid, h_uid, k_prev, prev_duid = eval_node(node.head, False)
            d_nats, d_comp, d_lid, d_uid, _, _ = eval_node(node.dep, False)
            ob = old_order_bit(node, spans)
            ob_opt = ob if ob in (DEP_BEFORE, DEP_AFTER) else None
            ob_i = 0 if ob == DEP_BEFORE else 1
            comp = (h_comp, d_comp, ob_opt)

            dl = node.dep
            while not dl.is_leaf:
                dl = dl.head
            dep_lem_str = tokens[dl.inst].lemma

            k_bin = min(k_prev, 4)
            step_nats = -math.log(max(self._prob_branch(h_lid, h_uid, k_bin, is_continue=True), 1e-30))
            step_nats -= math.log(max(self._prob_dep(h_lid, h_uid, prev_duid, d_lid, d_uid, ob_i, dep_lem_str), 1e-30))
            rec_nats = h_nats + d_nats + step_nats

            if not is_root:
                t_ctr = self.tsg_by_upos.get(h_uid)
                if t_ctr is not None and comp in t_ctr:
                    p_tsg = t_ctr[comp] / max(1, self.tsg_by_upos_tot[h_uid])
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

            return rec_nats, comp, h_lid, h_uid, k_prev + 1, d_uid

        total_nats, _, _, _, _, _ = eval_node(root, True)
        text = sent.text.strip() if sent.text else " ".join(t.form for t in tokens)
        return total_nats, len(tokens), max(1, len(text))


def ngram_novelty(gen_text: str, host_text: str, n: int = 4) -> float:
    toks_g = re.findall(r"[a-z0-9']+", gen_text.lower())
    toks_h = re.findall(r"[a-z0-9']+", host_text.lower())
    if len(toks_g) < n:
        return 1.0 if toks_g != toks_h else 0.0
    ng_g = [tuple(toks_g[i : i + n]) for i in range(len(toks_g) - n + 1)]
    ng_h = set(tuple(toks_h[i : i + n]) for i in range(max(0, len(toks_h) - n + 1)))
    novel = sum(1 for g in ng_g if g not in ng_h)
    return novel / max(1, len(ng_g))


def run_exarch_stage(
    name: str,
    index_path: Path,
    valid_conllu_path: Path,
    n_intrinsic: int,
    n_prompts: int,
    temperature: float,
    out_path: Path,
) -> None:
    from core.corpus import read_conllu  # type: ignore
    from engine.hopf_markov import DerivationConfig
    from engine.orchestrator import AlgebraicDerivationEngine
    from engine.subtree_index import HopfSubtreeIndex

    print("\n" + "=" * 76)
    print(f"STAGE EXARCH (PURE NUMPY, 0 TORCH): {name}")
    print("=" * 76, flush=True)

    t0 = time.perf_counter()
    index = HopfSubtreeIndex.load(index_path)
    print(
        f"  Loaded {index_path.name} in {time.perf_counter() - t0:.2f}s | "
        f"{len(index.sentences):,} train trees | {len(index.donors):,} donors",
        flush=True,
    )

    valid_sents = []
    docs = defaultdict(list)
    for s in read_conllu(valid_conllu_path):
        if len(s.tokens) >= 2 and not (s.tokens[0].form == "=" and s.tokens[-1].form == "="):
            valid_sents.append(s)
            docs[s.doc_id].append(s)

    t_fit = time.perf_counter()
    hopf_lm = HopfTreeSubstitutionLM(index)
    print(f"  Built 0-param Hopf-TSG density in {time.perf_counter() - t_fit:.2f}s", flush=True)

    tot_nats = 0.0
    tot_toks = 0
    tot_chars = 0
    valid_texts_ref: List[str] = []
    n_scored = 0
    for s in valid_sents:
        res = hopf_lm.score_sentence_nats(s)
        if res is None:
            continue
        nats, ntok, nch = res
        tot_nats += nats
        tot_toks += ntok
        tot_chars += nch
        if len(valid_texts_ref) < 200:
            valid_texts_ref.append(s.text.strip() if s.text else " ".join(t.form for t in s.tokens))
        n_scored += 1
        if n_scored >= n_intrinsic:
            break

    intrinsic_word_ppl = math.exp(tot_nats / max(1, tot_toks))
    intrinsic_bpc = (tot_nats / math.log(2.0)) / max(1, tot_chars)
    print(
        f"  [Intrinsic Held-Out, n={n_scored}] "
        f"EXARCH 0-param Hopf-TSG: Word PPL = {intrinsic_word_ppl:.2f} | bpc = {intrinsic_bpc:.4f}",
        flush=True,
    )

    # Generate held-out continuations
    cfg = DerivationConfig(temperature=temperature, seed=42)
    engine = AlgebraicDerivationEngine(index=index, config=cfg)

    pairs: List[Dict] = []
    n_gen_sents = 0
    n_novel_sents = 0
    ng4_novelties: List[float] = []
    latencies_ms: List[float] = []

    for _doc_id, s_list in docs.items():
        if len(s_list) < 3:
            continue
        p_sent = s_list[0]
        if not (5 <= len(p_sent.tokens) <= 28):
            continue
        prompt_txt = p_sent.text.strip() if p_sent.text else " ".join(t.form for t in p_sent.tokens)
        human_txt = " ".join((x.text.strip() if x.text else " ".join(t.form for t in x.tokens)) for x in s_list[1:3])

        tg = time.perf_counter()
        _, gen_sents = engine.generate_continuation(prompt_txt, n_sentences=2, seed=42 + len(pairs))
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

        pairs.append({"prompt": prompt_txt, "exarch": exarch_txt, "human": human_txt})
        if len(pairs) >= n_prompts:
            break

    novelty_pct = 100.0 * n_novel_sents / max(1, n_gen_sents)
    mean_4gram_nov = 100.0 * float(np.mean(ng4_novelties)) if ng4_novelties else 0.0
    mean_lat_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    print(
        f"  [Generated {len(pairs)} held-out continuations] "
        f"Exact Novelty = {novelty_pct:.1f}% | 4-gram Novelty vs Host = {mean_4gram_nov:.1f}% | "
        f"Mean Latency = {mean_lat_ms:.0f} ms/sent",
        flush=True,
    )

    payload = {
        "corpus": name,
        "n_intrinsic_sents": n_scored,
        "intrinsic_hopf_tsg_word_ppl": round(intrinsic_word_ppl, 3),
        "intrinsic_hopf_tsg_bpc": round(intrinsic_bpc, 4),
        "n_generation_prompts": len(pairs),
        "exact_novelty_pct": round(novelty_pct, 2),
        "host_4gram_novelty_pct": round(mean_4gram_nov, 2),
        "mean_ms_per_sentence": round(mean_lat_ms, 1),
        "valid_texts_ref": valid_texts_ref,
        "pairs": pairs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_gpt2_stage(stage_files: List[Path], final_out: Path) -> None:
    import torch
    import torch.nn.functional as F
    import torch.utils._triton as _triton_mod

    # Prevent torchao import hooks from probing CUDA when CUDA_VISIBLE_DEVICES=""
    torch.cuda.is_available = lambda: False
    _triton_mod.has_triton = lambda: False
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    print("\n" + "=" * 76)
    print("STAGE GPT-2 (124M, STRICTLY CPU & OFFLINE CACHE)")
    print("=" * 76, flush=True)

    tok = GPT2Tokenizer.from_pretrained("gpt2", local_files_only=True)
    model = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True)
    model.eval()
    print("  Loaded cached GPT-2 124M on CPU cleanly.", flush=True)

    def ppl_texts(texts: Sequence[str]) -> Tuple[float, float]:
        tot_nats = 0.0
        tot_toks = 0
        tot_chars = 0
        with torch.no_grad():
            for txt in texts:
                if not txt.strip():
                    continue
                ids = tok(txt, return_tensors="pt", truncation=True, max_length=512)["input_ids"]
                if ids.shape[1] < 2:
                    continue
                out = model(ids, labels=ids)
                n_pred = ids.shape[1] - 1
                tot_nats += float(out.loss.item()) * n_pred
                tot_toks += n_pred
                tot_chars += len(txt)
        return math.exp(tot_nats / max(1, tot_toks)), (tot_nats / math.log(2.0)) / max(1, tot_chars)

    def cond_ppl(pairs: Sequence[Dict], key: str) -> float:
        tot_nats = 0.0
        tot_toks = 0
        with torch.no_grad():
            for item in pairs:
                prompt, cont = item["prompt"].strip(), item[key].strip()
                if not prompt or not cont:
                    continue
                p_ids = tok(prompt, return_tensors="pt", truncation=True, max_length=256)["input_ids"]
                full_ids = tok(prompt + " " + cont, return_tensors="pt", truncation=True, max_length=512)["input_ids"]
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

    summary_rows = []
    for sf in stage_files:
        if not sf.exists():
            continue
        data = json.loads(sf.read_text(encoding="utf-8"))
        val_ppl, val_bpc = ppl_texts(data["valid_texts_ref"])
        ex_cond = cond_ppl(data["pairs"], "exarch")
        hu_cond = cond_ppl(data["pairs"], "human")
        ex_solo, _ = ppl_texts([p["exarch"] for p in data["pairs"]])
        hu_solo, _ = ppl_texts([p["human"] for p in data["pairs"]])

        row = {
            "corpus": data["corpus"],
            "n_intrinsic_sents": data["n_intrinsic_sents"],
            "intrinsic_hopf_tsg_word_ppl": data["intrinsic_hopf_tsg_word_ppl"],
            "intrinsic_hopf_tsg_bpc": data["intrinsic_hopf_tsg_bpc"],
            "gpt2_valid_ref_ppl": round(val_ppl, 3),
            "gpt2_valid_ref_bpc": round(val_bpc, 4),
            "n_generation_prompts": data["n_generation_prompts"],
            "exarch_gpt2_cond_ppl": round(ex_cond, 3),
            "exarch_gpt2_standalone_ppl": round(ex_solo, 3),
            "human_gpt2_cond_ppl": round(hu_cond, 3),
            "human_gpt2_standalone_ppl": round(hu_solo, 3),
            "exact_novelty_pct": data["exact_novelty_pct"],
            "host_4gram_novelty_pct": data["host_4gram_novelty_pct"],
            "mean_ms_per_sentence": data["mean_ms_per_sentence"],
            "samples": data["pairs"][:3],
        }
        summary_rows.append(row)
        print(
            f"\n  === {row['corpus']} ===\n"
            f"    Intrinsic Held-Out  : EXARCH 0-param Hopf-TSG Word PPL = {row['intrinsic_hopf_tsg_word_ppl']:.2f} "
            f"(bpc = {row['intrinsic_hopf_tsg_bpc']:.4f})\n"
            f"    GPT-2 124M Held-Out : Token PPL = {row['gpt2_valid_ref_ppl']:.2f} "
            f"(bpc = {row['gpt2_valid_ref_bpc']:.4f})\n"
            f"    Fluency (EXARCH)    : Cond GPT-2 PPL = {row['exarch_gpt2_cond_ppl']:.2f} | "
            f"Standalone = {row['exarch_gpt2_standalone_ppl']:.2f} | "
            f"Exact Novelty = {row['exact_novelty_pct']:.1f}% | 4-gram Novelty vs Host = {row['host_4gram_novelty_pct']:.1f}%\n"
            f"    Fluency (Human Ref) : Cond GPT-2 PPL = {row['human_gpt2_cond_ppl']:.2f} | "
            f"Standalone = {row['human_gpt2_standalone_ppl']:.2f}",
            flush=True,
        )

    final_out.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"\nSaved full PPL comparison JSON -> {final_out}")
    print("ALL_HOPF_PPL_EVAL_OK")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "ts", "wt", "gpt2"], default="all")
    parser.add_argument("--n-intrinsic", type=int, default=600)
    parser.add_argument("--n-prompts", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=0.45)
    args = parser.parse_args()

    art_dir = EXARCH_ROOT / "artifacts"
    ts_tmp = art_dir / "_ppl_stage_ts.json"
    wt_tmp = art_dir / "_ppl_stage_wt.json"
    final_out = art_dir / "hopf_ppl_eval.json"

    if args.stage == "all":
        for st in ("ts", "wt", "gpt2"):
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--stage", st,
                "--n-intrinsic", str(args.n_intrinsic),
                "--n-prompts", str(args.n_prompts),
                "--temperature", str(args.temperature),
            ]
            subprocess.run(cmd, check=True)
        return

    if args.stage == "ts":
        run_exarch_stage(
            "TinyStories 1%",
            art_dir / "ts_full_438k_hopf.pkl.zst",
            DATA_DIR / "tinystories" / "valid.conllu.zst",
            args.n_intrinsic,
            args.n_prompts,
            args.temperature,
            ts_tmp,
        )
    elif args.stage == "wt":
        run_exarch_stage(
            "WikiText-103 (~3.7%)",
            art_dir / "wt103_hopf.pkl.zst",
            DATA_DIR / "wikitext103_detok" / "valid.conllu.zst",
            args.n_intrinsic,
            args.n_prompts,
            args.temperature,
            wt_tmp,
        )
    elif args.stage == "gpt2":
        run_gpt2_stage([ts_tmp, wt_tmp], final_out)


if __name__ == "__main__":
    main()
