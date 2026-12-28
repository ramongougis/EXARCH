# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""scripts/eval_hopf_ppl.py — Strictly Normalized Direct Held-Out Density (bpc) Benchmark for EXARCH.

Evaluates ALL models directly on the EXACT SAME unseen human validation sentences using
tokenization-independent Bits Per Character (bpc, lower = better) — zero external-model grading:

  1. EXARCH Mode A (Pure Leaf-by-Leaf Merge, 0 donor subtrees, 0 neural params)
  2. EXARCH Mode B (Hopf Coproduct Delta^c Subtree Substitution, 0 neural params)
  3. EXARCH Mode C (Minimalist Phase Clause Assembly: SUBJ + v*P + PP + CP, 0 neural params)
  4. Same-Data Surface Word 3-gram LM (Witten-Bell + char-bigram OOV control on exact same slice)
  5. GPT-2 124M (40 GB WebText pre-trained neural reference, strictly CPU & offline cache)

Runs in 3 isolated low-RAM subprocess stages (CUDA_VISIBLE_DEVICES=""):
  Stage 1 (`--stage ts`): TinyStories 1% (20.7 MB raw, n=600 unseen valid sentences)
  Stage 2 (`--stage wt`): WikiText-103 ~3.7% (19.2 MB raw, n=600 unseen valid sentences)
  Stage 3 (`--stage gpt2`): Offline CPU GPT-2 124M bpc on the exact same 600 unseen sentences per corpus
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

EXARCH_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = EXARCH_ROOT / "data"
if str(EXARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(EXARCH_ROOT))


# ==============================================================================
# 1. STRICTLY NORMALIZED 0-PARAMETER HOPF-TSG DENSITY FOR MODES A, B, AND C
# ==============================================================================

class HopfDensityEvaluator:
    """Strictly normalized zero-parameter generative probabilities P(T, text) for Modes A, B, and C.

    Every mode defines a proper probability distribution summing to <= 1 over all finite trees & strings
    (with empirical character-bigram OOV backoff over printable ASCII + <eos>):
      - Mode A: Pure leaf-by-leaf bilexical Merge steps (tsg_mix = 0.0, no multi-word subtrees).
      - Mode B: Hopf contraction coproduct Delta^c subtree substitution (mixture over all slot donors).
      - Mode C: Minimalist Phase Clause Assembly (clause-level SUBJ / v*P / PP / CP phase bank mixture
                with verb-role bigram conditioning at the clause spine, backing off to bilexical Merge).
    """

    CHAR_ALPHABET = 97.0  # 96 printable ASCII + <eos>

    def __init__(self, index):
        self.index = index
        self.lexicon = index.lexicon
        self.upos_table = index.upos_table
        self.upos_to_id = {u: i for i, u in enumerate(self.upos_table)}

        self.root_counts: Counter = Counter()
        self.root_total = 0

        self.branch_lem: Dict[Tuple[int, int], List[int]] = defaultdict(lambda: [0, 0])
        self.branch_upos: Dict[Tuple[int, int], List[int]] = defaultdict(lambda: [0, 0])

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

        # Empirical character-bigram OOV model (fitted strictly on training lexicon)
        self.char_bg: Dict[str, Counter] = defaultdict(Counter)
        self.char_bg_tot: Counter = Counter()
        self.char_uni: Counter = Counter()
        self.char_uni_tot = 0

        self.feats_by_lu: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
        self.feats_by_lu_tot: Counter = Counter()
        self.feats_by_u: Dict[int, Counter] = defaultdict(Counter)
        self.feats_by_u_tot: Counter = Counter()

        # Mode B: All slot-typed Hopf donor subtrees (indexed by head_upos_id)
        self.mode_b_donors: Dict[int, Counter] = defaultdict(Counter)
        self.mode_b_donors_tot: Counter = Counter()

        # Mode C: Phase-bank subtrees (SUBJ DP, v*P, PP, CP) + head-lemma-conditioned phase priors
        self.mode_c_phases: Dict[str, Counter] = defaultdict(Counter)
        self.mode_c_phases_tot: Counter = Counter()
        self.mode_c_by_parent_lem: Dict[Tuple[int, str], Counter] = defaultdict(Counter)
        self.mode_c_by_parent_lem_tot: Counter = Counter()

        self._fit_from_index()

    def _fit_from_index(self) -> None:
        from core.merge import DEP_BEFORE

        # 1. Empirical character-bigram backoff from training lexicon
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

        # 2. Populate Mode B donor bank & Mode C phase bank (strictly from training donors)
        for d in self.index.donors:
            cur = d.compact_tree
            while not isinstance(cur[0], int):
                cur = cur[0]
            h_uid = cur[2]
            self.mode_b_donors[h_uid][d.compact_tree] += d.count
            self.mode_b_donors_tot[h_uid] += d.count

            sig = d.slot_sig
            kind = sig[0]
            phase_cat: Optional[str] = None
            if kind == "vP":
                phase_cat = "vP"
            elif kind == "CP":
                phase_cat = "CP"
            elif kind in ("NOUN", "PROPN"):
                phase_cat = "PP" if bool(sig[1]) else "DP"
            if phase_cat is not None:
                self.mode_c_phases[phase_cat][d.compact_tree] += d.count
                self.mode_c_phases_tot[phase_cat] += d.count

        # 3. Walk all training Merge trees for Mode A bilexical tables + Mode C parent-conditioned phases
        def walk_tree(comp: Tuple, is_root: bool) -> Tuple[int, int, int, int]:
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

            # Record Mode C verb/parent -> phase attachment counts for phase-bank conditioning
            for pcat in ("DP", "PP", "vP", "CP"):
                if dep_c in self.mode_c_phases[pcat]:
                    self.mode_c_by_parent_lem[(h_lid, pcat)][dep_c] += 1
                    self.mode_c_by_parent_lem_tot[(h_lid, pcat)] += 1
                    break

            if is_root:
                self.root_counts[(h_lid, h_uid)] += 1
                self.root_total += 1
                k_end = min(k_prev + 1, 4)
                self.branch_lem[(h_lid, k_end)][1] += 1
                self.branch_upos[(h_uid, k_end)][1] += 1
            return h_lid, h_uid, k_prev + 1, d_uid

        for s in self.index.sentences:
            walk_tree(s.compact_tree, True)

    def _wb_prob(self, count: int, total: int, n_types: int, backoff_p: float) -> float:
        if total <= 0:
            return backoff_p
        lam = total / (total + max(1, n_types))
        return lam * (count / total) + (1.0 - lam) * backoff_p

    def _char_backoff_prob(self, text: str) -> float:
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

    def _prob_branch(self, lid: int, uid: int, k_bin: int, is_continue: bool) -> float:
        idx = 0 if is_continue else 1
        u_pair = self.branch_upos.get((uid, k_bin), [1, 1])
        p_u = (u_pair[idx] + 0.5) / (u_pair[0] + u_pair[1] + 1.0)
        l_pair = self.branch_lem.get((lid, k_bin))
        if l_pair is None:
            return p_u
        return self._wb_prob(l_pair[idx], l_pair[0] + l_pair[1], 2, p_u)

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

    @staticmethod
    def _log_mix(w_a: float, nats_a: float, w_b: float, p_b: float) -> float:
        a = math.log(w_a) - nats_a
        b = math.log(w_b) + math.log(max(p_b, 1e-30))
        m = max(a, b)
        return -(m + math.log(math.exp(a - m) + math.exp(b - m)))

    def score_sentence_modes(self, sent) -> Optional[Tuple[float, float, float, int, int, str]]:
        """Return (nats_mode_a, nats_mode_b, nats_mode_c, n_tokens, n_chars, text) on an unseen sentence."""
        from core.merge import DEP_AFTER, DEP_BEFORE, dependency_to_merge, leaf_spans, order_bit as old_order_bit

        tokens = sent.tokens
        if not (2 <= len(tokens) <= 36):
            return None
        if tokens[0].form == "=" and tokens[-1].form == "=":
            return None

        heads = [t.head for t in tokens]
        deprels = [t.deprel for t in tokens]
        lids = [self.lexicon.lemma_rank(t.lemma) for t in tokens]
        fids = [self.lexicon.feats_rank(t.feats) for t in tokens]
        trees = dependency_to_merge(heads, deprels, lids, fids)
        if len(trees) != 1:
            return None

        root = trees[0]
        spans = leaf_spans(root)
        mix_b = 0.25
        mix_c = 0.30

        def eval_node(node, is_root: bool) -> Tuple[float, float, float, Tuple, int, int, int, int]:
            if node.is_leaf:
                tok = tokens[node.inst]
                lid = node.lemma
                fid = node.feats
                uid = self.upos_to_id.get(tok.upos, 0)
                nats = 0.0
                if is_root:
                    p_char = (1.0 / max(1, len(self.upos_table))) * self._char_backoff_prob(tok.lemma)
                    p_r = self._wb_prob(self.root_counts.get((lid, uid), 0), self.root_total, len(self.root_counts), p_char)
                    nats -= math.log(max(p_r, 1e-30))
                nats -= math.log(max(self._prob_branch(lid, uid, 0, is_continue=False), 1e-30))
                nats -= math.log(self._prob_surface(lid, uid, fid, tok.lemma, tok.feats, tok.form, sent_init=(node.inst == 0)))
                return nats, nats, nats, (lid, fid, uid), lid, uid, 0, -1

            ha, hb, hc, h_comp, h_lid, h_uid, k_prev, prev_duid = eval_node(node.head, False)
            da, db, dc, d_comp, d_lid, d_uid, _, _ = eval_node(node.dep, False)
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

            # Mode A: Pure leaf-by-leaf bilexical Merge (0 subtree shortcuts)
            rec_a = ha + da + step_nats

            # Mode B: Hopf contraction coproduct Delta^c subtree substitution at every internal constituent
            rec_b = hb + db + step_nats
            if not is_root:
                t_ctr = self.mode_b_donors.get(h_uid)
                if t_ctr is not None and comp in t_ctr:
                    p_tsg = t_ctr[comp] / max(1, self.mode_b_donors_tot[h_uid])
                    rec_b = self._log_mix(1.0 - mix_b, rec_b, mix_b, p_tsg)
                else:
                    rec_b = rec_b - math.log(1.0 - mix_b)

            # Mode C: Minimalist Phase Clause Assembly (conditions DP/PP/vP/CP phases directly on governing parent!)
            # Decide if dep_c is generated as a whole Phase piece conditioned on parent head lemma (h_lid)
            dep_phase_cat: Optional[str] = None
            for pcat in ("DP", "PP", "vP", "CP"):
                if d_comp in self.mode_c_phases[pcat]:
                    dep_phase_cat = pcat
                    break
            if dep_phase_cat is not None:
                # Strictly normalized phase probability: WB(parent_lem -> phase | global phase prior)
                p_global = self.mode_c_phases[dep_phase_cat][d_comp] / max(1, self.mode_c_phases_tot[dep_phase_cat])
                pl_ctr = self.mode_c_by_parent_lem.get((h_lid, dep_phase_cat))
                if pl_ctr is not None:
                    p_phase = self._wb_prob(
                        pl_ctr.get(d_comp, 0),
                        self.mode_c_by_parent_lem_tot[(h_lid, dep_phase_cat)],
                        len(pl_ctr),
                        p_global,
                    )
                else:
                    p_phase = p_global
                # 1/4 prior over phase categories (DP/PP/vP/CP) keeps mixture strictly <= 1!
                p_dep_c_whole = 0.25 * p_phase
                # Also account for generating the attachment branch decision + order bit (0.5)
                branch_only = -math.log(max(self._prob_branch(h_lid, h_uid, k_bin, is_continue=True), 1e-30)) - math.log(0.5)
                # Marginalize over (step-by-step Merge) vs (whole Phase emission)
                rec_c_dep = self._log_mix(1.0 - mix_c, dc + step_nats, mix_c, p_dep_c_whole * math.exp(-branch_only))
                rec_c = hc + rec_c_dep
            else:
                rec_c = hc + dc + step_nats - math.log(1.0 - mix_c)

            if is_root:
                hl = node.head
                while not hl.is_leaf:
                    hl = hl.head
                p_char = (1.0 / max(1, len(self.upos_table))) * self._char_backoff_prob(tokens[hl.inst].lemma)
                p_r = self._wb_prob(self.root_counts.get((h_lid, h_uid), 0), self.root_total, len(self.root_counts), p_char)
                root_end = -math.log(max(p_r, 1e-30)) - math.log(
                    max(self._prob_branch(h_lid, h_uid, min(k_prev + 1, 4), is_continue=False), 1e-30)
                )
                rec_a += root_end
                rec_b += root_end
                rec_c += root_end

            return rec_a, rec_b, rec_c, comp, h_lid, h_uid, k_prev + 1, d_uid

        na, nb, nc, _, _, _, _, _ = eval_node(root, True)
        text = sent.text.strip() if sent.text else " ".join(t.form for t in tokens)
        return na, nb, nc, len(tokens), max(1, len(text)), text


# ==============================================================================
# 2. DATA-MATCHED FLAT SURFACE WORD 3-GRAM CONTROL (EXACT SAME TRAINING SLICE!)
# ==============================================================================

class FlatTrigramControlLM:
    """Strictly normalized flat word 3-gram LM (Witten-Bell + char-bigram OOV) on the exact same training sentences."""

    CHAR_ALPHABET = 97.0

    def __init__(self, index):
        self.uni: Counter = Counter()
        self.uni_tot = 0
        self.bi: Dict[str, Counter] = defaultdict(Counter)
        self.bi_tot: Counter = Counter()
        self.tri: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        self.tri_tot: Counter = Counter()
        self.char_bg: Dict[str, Counter] = defaultdict(Counter)
        self.char_bg_tot: Counter = Counter()
        self.char_uni: Counter = Counter()
        self.char_uni_tot = 0

        vocab_seen: set = set()
        for s in index.sentences:
            words = s.surface_text.strip().split()
            seq = ["<s>", "<s>"] + words + ["</s>"]
            for i in range(2, len(seq)):
                w0, w1, w2 = seq[i - 2], seq[i - 1], seq[i]
                self.uni[w2] += 1
                self.uni_tot += 1
                self.bi[w1][w2] += 1
                self.bi_tot[w1] += 1
                self.tri[(w0, w1)][w2] += 1
                self.tri_tot[(w0, w1)] += 1
            for w in words:
                if w not in vocab_seen:
                    vocab_seen.add(w)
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

    @staticmethod
    def _wb(cnt: int, tot: int, n_types: int, backoff: float) -> float:
        if tot <= 0:
            return backoff
        lam = tot / (tot + max(1, n_types))
        return lam * (cnt / tot) + (1.0 - lam) * backoff

    def _char_p(self, w: str) -> float:
        p_unif = 1.0 / self.CHAR_ALPHABET
        lp = 0.0
        prev = "^"
        for ch in list(w) + ["$"]:
            pu = self._wb(self.char_uni.get(ch, 0), self.char_uni_tot, len(self.char_uni), p_unif)
            bc = self.char_bg.get(prev)
            pc = self._wb(bc.get(ch, 0), self.char_bg_tot[prev], len(bc), pu) if bc else pu
            lp += math.log(max(pc, 1e-12))
            prev = ch
        return math.exp(max(lp, -65.0))

    def score_text_nats(self, text: str) -> float:
        words = text.strip().split()
        seq = ["<s>", "<s>"] + words + ["</s>"]
        nats = 0.0
        for i in range(2, len(seq)):
            w0, w1, w2 = seq[i - 2], seq[i - 1], seq[i]
            p_oov = 1.0 / max(1, len(self.uni)) if w2 == "</s>" else self._char_p(w2)
            p1 = self._wb(self.uni.get(w2, 0), self.uni_tot, len(self.uni), p_oov)
            b_ctr = self.bi.get(w1)
            p2 = self._wb(b_ctr.get(w2, 0), self.bi_tot[w1], len(b_ctr), p1) if b_ctr else p1
            t_ctr = self.tri.get((w0, w1))
            p3 = self._wb(t_ctr.get(w2, 0), self.tri_tot[(w0, w1)], len(t_ctr), p2) if t_ctr else p2
            nats -= math.log(max(p3, 1e-30))
        return nats


# ==============================================================================
# 3. SUBPROCESS BENCHMARK STAGES
# ==============================================================================

def run_exarch_stage(name: str, index_path: Path, valid_conllu_path: Path, n_intrinsic: int, out_path: Path) -> None:
    from core.corpus import read_conllu
    from engine.subtree_index import HopfSubtreeIndex

    print("\n" + "=" * 76)
    print(f"DIRECT HELD-OUT DENSITY STAGE (0 TORCH): {name}")
    print("=" * 76, flush=True)

    t0 = time.perf_counter()
    index = HopfSubtreeIndex.load(index_path)
    print(
        f"  Loaded {index_path.name} in {time.perf_counter() - t0:.2f}s | "
        f"{len(index.sentences):,} train trees | {len(index.donors):,} donors",
        flush=True,
    )

    valid_sents = [
        s for s in read_conllu(valid_conllu_path)
        if len(s.tokens) >= 2 and not (s.tokens[0].form == "=" and s.tokens[-1].form == "=")
    ]

    t_fit = time.perf_counter()
    hopf_eval = HopfDensityEvaluator(index)
    tri_lm = FlatTrigramControlLM(index)
    print(f"  Built Modes A/B/C + same-data 3-gram control in {time.perf_counter() - t_fit:.2f}s", flush=True)

    nats_a = nats_b = nats_c = nats_3g = 0.0
    tot_toks = tot_chars = 0
    scored_texts: List[str] = []

    for s in valid_sents:
        res = hopf_eval.score_sentence_modes(s)
        if res is None:
            continue
        na, nb, nc, ntok, nch, txt = res
        nats_a += na
        nats_b += nb
        nats_c += nc
        nats_3g += tri_lm.score_text_nats(txt)
        tot_toks += ntok
        tot_chars += nch
        scored_texts.append(txt)
        if len(scored_texts) >= n_intrinsic:
            break

    ln2 = math.log(2.0)
    res_dict = {
        "corpus": name,
        "n_unseen_sents": len(scored_texts),
        "n_train_trees": len(index.sentences),
        "mode_a_bpc": round((nats_a / ln2) / max(1, tot_chars), 4),
        "mode_a_word_ppl": round(math.exp(nats_a / max(1, tot_toks)), 2),
        "mode_b_bpc": round((nats_b / ln2) / max(1, tot_chars), 4),
        "mode_b_word_ppl": round(math.exp(nats_b / max(1, tot_toks)), 2),
        "mode_c_bpc": round((nats_c / ln2) / max(1, tot_chars), 4),
        "mode_c_word_ppl": round(math.exp(nats_c / max(1, tot_toks)), 2),
        "trigram_same_data_bpc": round((nats_3g / ln2) / max(1, tot_chars), 4),
        "trigram_same_data_word_ppl": round(math.exp(nats_3g / max(1, tot_toks)), 2),
        "scored_texts": scored_texts,
    }
    print(
        f"  [n={res_dict['n_unseen_sents']} unseen human valid sentences]\n"
        f"    EXARCH Mode A (Leaf Merge)     : {res_dict['mode_a_bpc']:.4f} bpc (Word PPL {res_dict['mode_a_word_ppl']:.2f})\n"
        f"    EXARCH Mode B (Hopf Delta^c)   : {res_dict['mode_b_bpc']:.4f} bpc (Word PPL {res_dict['mode_b_word_ppl']:.2f})\n"
        f"    EXARCH Mode C (Phase Assembly) : {res_dict['mode_c_bpc']:.4f} bpc (Word PPL {res_dict['mode_c_word_ppl']:.2f})\n"
        f"    Flat 3-gram (Exact Same Slice) : {res_dict['trigram_same_data_bpc']:.4f} bpc (Word PPL {res_dict['trigram_same_data_word_ppl']:.2f})",
        flush=True,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res_dict, indent=2), encoding="utf-8")


def run_gpt2_stage(stage_files: List[Path], final_out: Path) -> None:
    import torch
    import torch.utils._triton as _triton_mod

    torch.cuda.is_available = lambda: False
    _triton_mod.has_triton = lambda: False
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    print("\n" + "=" * 76)
    print("STAGE GPT-2 124M REFERENCE (EXACT SAME 600 UNSEEN SENTENCES, CPU OFFLINE)")
    print("=" * 76, flush=True)

    tok = GPT2Tokenizer.from_pretrained("gpt2", local_files_only=True)
    model = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True)
    model.eval()

    summary_rows = []
    for sf in stage_files:
        if not sf.exists():
            continue
        data = json.loads(sf.read_text(encoding="utf-8"))
        tot_nats = 0.0
        tot_toks = 0
        tot_chars = 0
        with torch.no_grad():
            for txt in data["scored_texts"]:
                ids = tok(txt, return_tensors="pt", truncation=True, max_length=512)["input_ids"]
                if ids.shape[1] < 2:
                    continue
                out = model(ids, labels=ids)
                n_pred = ids.shape[1] - 1
                tot_nats += float(out.loss.item()) * n_pred
                tot_toks += n_pred
                tot_chars += len(txt)

        gpt2_bpc = (tot_nats / math.log(2.0)) / max(1, tot_chars)
        gpt2_ppl = math.exp(tot_nats / max(1, tot_toks))

        row = {
            "corpus": data["corpus"],
            "n_unseen_sents": data["n_unseen_sents"],
            "n_train_trees": data["n_train_trees"],
            "mode_a_bpc": data["mode_a_bpc"],
            "mode_a_word_ppl": data["mode_a_word_ppl"],
            "mode_b_bpc": data["mode_b_bpc"],
            "mode_b_word_ppl": data["mode_b_word_ppl"],
            "mode_c_bpc": data["mode_c_bpc"],
            "mode_c_word_ppl": data["mode_c_word_ppl"],
            "trigram_same_data_bpc": data["trigram_same_data_bpc"],
            "trigram_same_data_word_ppl": data["trigram_same_data_word_ppl"],
            "gpt2_124m_bpc": round(gpt2_bpc, 4),
            "gpt2_124m_token_ppl": round(gpt2_ppl, 2),
        }
        summary_rows.append(row)
        print(
            f"\n  === {row['corpus']} (n={row['n_unseen_sents']} exact same unseen human sentences) ===\n"
            f"    EXARCH Mode A (Leaf Merge, 0p)   : {row['mode_a_bpc']:.4f} bpc\n"
            f"    EXARCH Mode B (Hopf Delta^c, 0p) : {row['mode_b_bpc']:.4f} bpc\n"
            f"    EXARCH Mode C (Phase Bank, 0p)   : {row['mode_c_bpc']:.4f} bpc\n"
            f"    Flat 3-gram (Same Data Slice)    : {row['trigram_same_data_bpc']:.4f} bpc\n"
            f"    GPT-2 124M (40 GB WebText Ref)   : {row['gpt2_124m_bpc']:.4f} bpc",
            flush=True,
        )

    final_out.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"\nSaved direct bpc comparison -> {final_out}")
    print("ALL_DIRECT_BPC_EVAL_OK")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "ts", "wt", "gpt2"], default="all")
    parser.add_argument("--n-intrinsic", type=int, default=600)
    args = parser.parse_args()

    art_dir = EXARCH_ROOT / "artifacts"
    ts_tmp = art_dir / "_bpc_stage_ts.json"
    wt_tmp = art_dir / "_bpc_stage_wt.json"
    final_out = art_dir / "hopf_ppl_eval.json"

    if args.stage == "all":
        for st in ("ts", "wt", "gpt2"):
            subprocess.run(
                [sys.executable, "-u", str(Path(__file__).resolve()), "--stage", st, "--n-intrinsic", str(args.n_intrinsic)],
                check=True,
            )
        return

    if args.stage == "ts":
        run_exarch_stage("TinyStories 1%", art_dir / "ts_full_438k_hopf.pkl.zst", DATA_DIR / "tinystories" / "valid.conllu.zst", args.n_intrinsic, ts_tmp)
    elif args.stage == "wt":
        run_exarch_stage("WikiText-103 (~3.7%)", art_dir / "wt103_hopf.pkl.zst", DATA_DIR / "wikitext103_detok" / "valid.conllu.zst", args.n_intrinsic, wt_tmp)
    elif args.stage == "gpt2":
        run_gpt2_stage([ts_tmp, wt_tmp], final_out)


if __name__ == "__main__":
    main()
