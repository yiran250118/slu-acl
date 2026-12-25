"""Disagreement-Gated Margin Product-of-Experts (CompPoE) Cross-Scoring and Fusion Diagnostics."""
from __future__ import annotations

import copy
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from scipy.stats import binomtest as _scipy_binomtest
except ImportError:
    _scipy_binomtest = None

from comppoe.constrained_decode import decode_exact_k_intents
from comppoe.data import factorized_slots_first_target, format_slots_first_prompt


def _logaddexp(a: float, b: float) -> float:
    hi = max(a, b)
    if not math.isfinite(hi):
        return hi
    return hi + math.log1p(math.exp(-abs(a - b)))


# ---------------------------------------------------------------------------
# View D & View G Candidate Log-Probability Evaluators
# ---------------------------------------------------------------------------

def score_view_d_slots(
    view_d_record: Dict[str, Any],
    slots: Sequence[Sequence[Any]],
    type_to_idx: Dict[str, int],
    crf: Optional[Any] = None,
) -> float:
    """Compute l_D(S | x) via exact BIO-CRF log-probability (if CRF head) or O(N) emission sum."""
    bio_lp = view_d_record["bio_log_probs"]
    length = bio_lp.shape[0]
    tag_ids = [0] * length
    for a, b, kind in slots:
        a_i, b_i, k_s = int(a), int(b), str(kind)
        if k_s in type_to_idx and 0 <= a_i < b_i <= length:
            ti = type_to_idx[k_s]
            tag_ids[a_i] = 1 + 2 * ti
            for pos in range(a_i + 1, b_i):
                tag_ids[pos] = 2 + 2 * ti
    if crf is not None and view_d_record.get("is_crf"):
        dev = crf.transitions.device
        em = torch.as_tensor(bio_lp, dtype=torch.float32, device=dev).unsqueeze(0)
        tags = torch.tensor(tag_ids, dtype=torch.long, device=dev).unsqueeze(0)
        mask = torch.ones((1, length), dtype=torch.bool, device=dev)
        with torch.no_grad():
            return float(crf.log_prob(em, tags, mask).item())
    return float(sum(bio_lp[i, tid] for i, tid in enumerate(tag_ids)))


def score_view_d_intents(
    intent_logits: np.ndarray,
    intent_to_idx: Dict[str, int],
    cand_intents: Sequence[str],
) -> float:
    """Compute l_D(I | x) = sum_{c in I_vocab} log p_D(I_c | x)."""
    chosen = set(cand_intents)
    total = 0.0
    for name, idx in intent_to_idx.items():
        z = float(intent_logits[idx])
        if name in chosen:
            total += -math.log1p(math.exp(-z)) if z >= 0 else (z - math.log1p(math.exp(z)))
        else:
            total += (-z - math.log1p(math.exp(-z))) if z >= 0 else -math.log1p(math.exp(z))
    return total


@torch.inference_mode()
def teacher_force_view_g(
    model_g: Any,
    tokenizer: Any,
    queries: Sequence[Tuple[Sequence[str], Sequence[Sequence[Any]], Sequence[str]]],
    device: torch.device,
    include_intent_list: bool = False,
    schema_intents: Optional[Sequence[str]] = None,
    batch_size: int = 32,
    adapter_name: Optional[str] = None,
) -> List[Tuple[float, float, float]]:
    """Batched single-pass teacher-forcing returning (slot_logp, intent_logp, total_logp)."""
    if not queries:
        return []
    if adapter_name is not None and hasattr(model_g, "set_adapter"):
        model_g.set_adapter(adapter_name)
    model_g.eval()

    intent_list = sorted(schema_intents) if (include_intent_list and schema_intents is not None) else None
    eos = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id
    items: List[Tuple[int, List[int], int, int]] = []

    for idx, (tokens, slots, intents) in enumerate(queries):
        prompt = format_slots_first_prompt(tokenizer, tokens, intent_list=intent_list)
        ans = factorized_slots_first_target({"tokens": list(tokens), "slots": list(slots), "intents": list(intents)})
        split_char = ans.rfind(',"intents":')
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        enc_ans = tokenizer(ans + eos, add_special_tokens=False, return_offsets_mapping=True)
        ans_ids, offsets = enc_ans["input_ids"], enc_ans["offset_mapping"]
        intent_tok_offset = next(
            (ti for ti, (c0, c1) in enumerate(offsets) if c0 >= split_char and (c1 > c0 or ti == len(ans_ids) - 1)),
            len(ans_ids),
        )
        items.append((idx, prompt_ids + ans_ids, len(prompt_ids), len(prompt_ids) + intent_tok_offset))

    items.sort(key=lambda x: len(x[1]), reverse=True)
    results: List[Optional[Tuple[float, float, float]]] = [None] * len(queries)

    base = model_g.get_base_model() if hasattr(model_g, "get_base_model") else model_g
    amp_enabled = device.type == "cuda"

    cursor = 0
    while cursor < len(items):
        rem = min(batch_size, len(items) - cursor)
        max_len = len(items[cursor][1])
        step_bs = min(rem, max(1, 6144 // max(1, max_len)))
        chunk = items[cursor:cursor + step_bs]
        cursor += step_bs

        in_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), max_len), dtype=torch.long)
        for bi, (_, seq, _, _) in enumerate(chunk):
            in_ids[bi, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn[bi, :len(seq)] = 1

        in_dev = in_ids.to(device)
        attn_dev = attn.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            hidden = base.model(input_ids=in_dev, attention_mask=attn_dev, use_cache=False).last_hidden_state

        for bi, (orig_idx, seq, plen, ipos) in enumerate(chunk):
            ans_h = hidden[bi, plen - 1:len(seq) - 1, :]
            ans_y = in_dev[bi, plen:len(seq)]
            lp_chunks = []
            for st in range(0, ans_h.size(0), 256):
                logits = base.lm_head(ans_h[st:st + 256]).float()
                lp_chunks.append(-F.cross_entropy(logits, ans_y[st:st + 256], reduction="none"))
            token_lp = torch.cat(lp_chunks, dim=0) if lp_chunks else ans_h.new_zeros((0,), dtype=torch.float32)
            split_rel = max(0, min(len(token_lp), ipos - plen))
            slot_lp = float(token_lp[:split_rel].sum().item())
            intent_lp = float(token_lp[split_rel:].sum().item())
            results[orig_idx] = (slot_lp, intent_lp, slot_lp + intent_lp)
        del hidden, in_dev, attn_dev

    return [r for r in results if r is not None]


@torch.inference_mode()
def score_intent_candidates_kv(
    model_g: Any,
    tokenizer: Any,
    tokens: Sequence[str],
    slots: Sequence[Sequence[Any]],
    cand_intent_lists: Sequence[Sequence[str]],
    device: torch.device,
    include_intent_list: bool = False,
    schema_intents: Optional[Sequence[str]] = None,
    adapter_name: Optional[str] = None,
    micro_bs: int = 32,
) -> List[float]:
    """Score candidate intent lists via one shared prefix KV-cache pass."""
    if not cand_intent_lists:
        return []
    if adapter_name is not None and hasattr(model_g, "set_adapter"):
        model_g.set_adapter(adapter_name)
    model_g.eval()
    base = model_g.get_base_model() if hasattr(model_g, "get_base_model") else model_g

    intent_list = sorted(schema_intents) if (include_intent_list and schema_intents is not None) else None
    prompt_str = format_slots_first_prompt(tokenizer, tokens, intent_list=intent_list)
    slots_prefix = factorized_slots_first_target({"tokens": list(tokens), "slots": list(slots), "intents": []})[:-2]
    prefix_str = prompt_str + slots_prefix
    eos, pad_id = tokenizer.eos_token, tokenizer.pad_token_id

    seqs = [
        tokenizer.encode(
            prefix_str + json.dumps(list(clist), ensure_ascii=False, separators=(",", ":"))[1:] + "}" + eos,
            add_special_tokens=False,
        )
        for clist in cand_intent_lists
    ]
    min_len = min(len(s) for s in seqs)
    lcp = 0
    while lcp < min_len - 1 and all(s[lcp] == seqs[0][lcp] for s in seqs[1:]):
        lcp += 1
    pref_len = max(1, lcp - 1)
    pref_ids = torch.tensor([seqs[0][:pref_len]], dtype=torch.long, device=device)
    amp_enabled = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        base_kv = base.model(input_ids=pref_ids, use_cache=True).past_key_values
    del pref_ids

    sufs = [s[pref_len:] for s in seqs]
    scores: List[float] = []
    for s0 in range(0, len(sufs), micro_bs):
        chunk = sufs[s0:s0 + micro_bs]
        bsz = len(chunk)
        max_suf = max(len(x) for x in chunk)
        in_ids = torch.full((bsz, max_suf), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((bsz, pref_len + max_suf), dtype=torch.long, device=device)
        attn[:, :pref_len] = 1
        for bi, x in enumerate(chunk):
            in_ids[bi, :len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            attn[bi, pref_len:pref_len + len(x)] = 1
        kv = copy.deepcopy(base_kv)
        kv.batch_repeat_interleave(bsz)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            hidden = base.model(
                input_ids=in_ids, attention_mask=attn, past_key_values=kv, use_cache=False
            ).last_hidden_state
        for bi, x in enumerate(chunk):
            L = len(x)
            logits = base.lm_head(hidden[bi, :L - 1, :]).float()
            scores.append(float(-F.cross_entropy(logits, in_ids[bi, 1:L], reduction="sum").item()))
        del hidden, kv, in_ids, attn
    del base_kv
    return scores


@torch.inference_mode()
def verify_subset_prefix_fixed(
    model_g: Any,
    tokenizer: Any,
    tokens: Sequence[str],
    slots: Sequence[Sequence[Any]],
    init_intents: Sequence[str],
    exact_k: int,
    schema: Dict[str, Any],
    device: torch.device,
    include_intent_list: bool = False,
    adapter_name: Optional[str] = None,
    canonical_sort: bool = False,
) -> List[str]:
    """Blind prefix-fixed exact-label consensus verification via shared KV-cache."""
    schema_intents = sorted(schema["intents"])
    cur = list(init_intents)
    for _ in range(max(0, int(exact_k) - len(cur))):
        cur_set = set(cur)
        cands = [c for c in schema_intents if c not in cur_set]
        if not cands:
            break
        cand_lists = [sorted(cur_set | {c}) if canonical_sort else (cur + [c]) for c in cands]
        lps = score_intent_candidates_kv(
            model_g,
            tokenizer,
            tokens,
            slots,
            cand_lists,
            device=device,
            include_intent_list=include_intent_list,
            schema_intents=schema_intents,
            adapter_name=adapter_name,
        )
        best_c = cands[int(np.argmax(lps))]
        cur = sorted(cur_set | {best_c}) if canonical_sort else (cur + [best_c])
    return sorted(set(cur))


# ---------------------------------------------------------------------------
# Cross-Scoring Record Builder, Dev Temperature Calibration, & McNemar Audit
# ---------------------------------------------------------------------------

def build_cross_score_records(
    rows: Sequence[Dict[str, Any]],
    view_d_preds: Dict[str, Dict[str, Any]],
    view_g_preds: Dict[str, Dict[str, Any]],
    model_g: Any,
    tokenizer_g: Any,
    schema: Dict[str, Any],
    device: torch.device,
    intent_only: bool = False,
    include_intent_list: bool = False,
    batch_size: int = 32,
    view_g_adapter_name: Optional[str] = None,
    crf_d: Optional[Any] = None,
    verify_subsets: bool = True,
    verify_mode: str = "exact_k",
) -> List[Dict[str, Any]]:
    """Run the Disagreement Gate, cross-score disputes, and run CompPoE-Verify on I_G ⊂neq I_D."""
    slot_types = sorted(schema["slot_types"])
    type_to_idx = {t: i for i, t in enumerate(slot_types)}
    intents_vocab = sorted(schema["intents"])
    intent_to_idx = {t: i for i, t in enumerate(intents_vocab)}
    intent_list_g = intents_vocab if include_intent_list else None

    tf_queries: List[Tuple[Sequence[str], Sequence[Sequence[Any]], Sequence[str]]] = []
    tf_map: List[Tuple[int, str]] = []
    records: List[Dict[str, Any]] = []

    for ri, row in enumerate(rows):
        uid = row["id"]
        words = row["tokens"]
        rd = view_d_preds[uid]
        rg = view_g_preds[uid]
        g_err = bool(rg.get("error"))

        d_intents = sorted(rd["intents"])
        d_slots = sorted((int(a), int(b), str(k)) for a, b, k in rd["slots"])
        g_intents = sorted(rg["intents"]) if not g_err else d_intents
        g_slots = sorted((int(a), int(b), str(k)) for a, b, k in rg["slots"]) if not g_err else d_slots

        int_dispute = d_intents != g_intents
        slot_dispute = (not intent_only) and (d_slots != g_slots)
        is_strict_subset = (not g_err) and (set(g_intents) < set(d_intents))

        g_verified: Optional[List[str]] = None
        verify_consensus = False
        if verify_subsets and is_strict_subset:
            if verify_mode == "prefix_kv":
                g_verified = verify_subset_prefix_fixed(
                    model_g,
                    tokenizer_g,
                    words,
                    g_slots,
                    init_intents=g_intents,
                    exact_k=len(d_intents),
                    schema=schema,
                    device=device,
                    include_intent_list=include_intent_list,
                    adapter_name=view_g_adapter_name,
                )
            else:
                g_verified = decode_exact_k_intents(
                    model_g,
                    tokenizer_g,
                    words,
                    g_slots,
                    exact_k=len(d_intents),
                    schema=schema,
                    device=device,
                    intent_list=intent_list_g,
                    adapter_name=view_g_adapter_name,
                )
            verify_consensus = g_verified is not None and g_verified == d_intents

        rec: Dict[str, Any] = {
            "id": uid,
            "tokens": words,
            "gold_intents": sorted(row.get("intents", [])),
            "gold_slots": [[int(a), int(b), str(k)] for a, b, k in row.get("slots", [])],
            "d_intents": d_intents,
            "d_slots": [list(x) for x in d_slots],
            "g_intents": g_intents,
            "g_slots": [list(x) for x in g_slots],
            "int_dispute": int_dispute,
            "slot_dispute": slot_dispute,
            "subset_trigger": is_strict_subset,
            "g_verified_intents": g_verified,
            "verify_consensus": verify_consensus,
            "int_scores": {},
            "whole_slot_scores": {},
        }

        if int_dispute:
            rec["int_scores"] = {
                "d_lp_D": score_view_d_intents(rd["intent_logits"], intent_to_idx, d_intents),
                "d_lp_G": score_view_d_intents(rd["intent_logits"], intent_to_idx, g_intents),
            }
            tf_map.append((ri, "int_D_on_Gsl"))
            tf_queries.append((words, g_slots, d_intents))
            tf_map.append((ri, "int_G_on_Gsl"))
            tf_queries.append((words, g_slots, g_intents))
            if slot_dispute:
                tf_map.append((ri, "int_D_on_Dsl"))
                tf_queries.append((words, d_slots, d_intents))
                tf_map.append((ri, "int_G_on_Dsl"))
                tf_queries.append((words, d_slots, g_intents))

        if slot_dispute:
            rec["whole_slot_scores"] = {
                "d_lp_D": score_view_d_slots(rd, d_slots, type_to_idx, crf=crf_d),
                "d_lp_G": score_view_d_slots(rd, g_slots, type_to_idx, crf=crf_d),
            }
            tf_map.append((ri, "slot_D"))
            tf_queries.append((words, d_slots, g_intents))
            tf_map.append((ri, "slot_G"))
            tf_queries.append((words, g_slots, g_intents))

        records.append(rec)

    tf_scores = teacher_force_view_g(
        model_g,
        tokenizer_g,
        tf_queries,
        device=device,
        include_intent_list=include_intent_list,
        schema_intents=intents_vocab,
        batch_size=batch_size,
        adapter_name=view_g_adapter_name,
    )

    for (ri, kind), (sl_lp, in_lp, tot_lp) in zip(tf_map, tf_scores):
        rec = records[ri]
        if kind == "int_D_on_Gsl":
            rec["int_scores"]["g_lp_D_on_Gsl"] = in_lp
        elif kind == "int_G_on_Gsl":
            rec["int_scores"]["g_lp_G_on_Gsl"] = in_lp
        elif kind == "int_D_on_Dsl":
            rec["int_scores"]["g_lp_D_on_Dsl"] = in_lp
        elif kind == "int_G_on_Dsl":
            rec["int_scores"]["g_lp_G_on_Dsl"] = in_lp
        elif kind == "slot_D":
            rec["whole_slot_scores"]["g_lp_D"] = sl_lp
            rec["whole_slot_scores"]["g_tot_D"] = tot_lp
        elif kind == "slot_G":
            rec["whole_slot_scores"]["g_lp_G"] = sl_lp
            rec["whole_slot_scores"]["g_tot_G"] = tot_lp

    return records


def _view_g_intent_score(int_scores: Dict[str, float], candidate: str) -> float:
    k_g = f"g_lp_{candidate}_on_Gsl"
    k_d = f"g_lp_{candidate}_on_Dsl"
    return 0.5 * (int_scores[k_g] + int_scores[k_d]) if int_scores.get(k_d) is not None else int_scores[k_g]


def fit_dev_temperature_ratios(dev_records: Sequence[Dict[str, Any]]) -> Tuple[float, float]:
    """Fit 2 scalar temperature ratios (alpha_int, alpha_slot) strictly on Dev disputes."""
    grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
    best_alpha_int, best_ia = 1.0, -1
    for alpha in grid:
        ia_hits = 0
        for rec in dev_records:
            gi = set(rec["gold_intents"])
            di, g_int = set(rec["d_intents"]), set(rec["g_intents"])
            if not rec["int_dispute"]:
                pred_i = di
            else:
                sc = rec["int_scores"]
                dd, dg = sc["d_lp_D"], sc["d_lp_G"]
                gd, gg = _view_g_intent_score(sc, "D"), _view_g_intent_score(sc, "G")
                pred_i = di if (alpha * (dd - dg) >= (gg - gd)) else g_int
            ia_hits += int(pred_i == gi)
        if ia_hits > best_ia:
            best_ia, best_alpha_int = ia_hits, alpha

    best_alpha_slot, best_oa = 1.0, -1
    for alpha in grid:
        oa_hits = 0
        for rec in dev_records:
            gi = set(rec["gold_intents"])
            gs = {(int(a), int(b), str(k)) for a, b, k in rec["gold_slots"]}
            di, g_int = set(rec["d_intents"]), set(rec["g_intents"])
            ds = {(int(a), int(b), str(k)) for a, b, k in rec["d_slots"]}
            g_sl = {(int(a), int(b), str(k)) for a, b, k in rec["g_slots"]}
            if not rec["int_dispute"]:
                pred_i = di
            else:
                sc = rec["int_scores"]
                dd, dg = sc["d_lp_D"], sc["d_lp_G"]
                gd, gg = _view_g_intent_score(sc, "D"), _view_g_intent_score(sc, "G")
                pred_i = di if (best_alpha_int * (dd - dg) >= (gg - gd)) else g_int
            if not rec["slot_dispute"]:
                pred_s = ds
            else:
                ws = rec.get("whole_slot_scores") or rec["slot_scores"]
                dd, dg, gd, gg = ws["d_lp_D"], ws["d_lp_G"], ws["g_lp_D"], ws["g_lp_G"]
                pred_s = ds if (alpha * (dd - dg) >= (gg - gd)) else g_sl
            oa_hits += int(pred_i == gi and pred_s == gs)
        if oa_hits > best_oa:
            best_oa, best_alpha_slot = oa_hits, alpha
    return best_alpha_int, best_alpha_slot


def mcnemar_exact(hits_a: Sequence[int], hits_b: Sequence[int]) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired sentence-level accuracy indicators."""
    win = sum(1 for x, y in zip(hits_a, hits_b) if x and not y)
    loss = sum(1 for x, y in zip(hits_a, hits_b) if (not x) and y)
    n = win + loss
    if n == 0:
        pval = 1.0
    elif _scipy_binomtest is not None:
        pval = float(_scipy_binomtest(win, n, 0.5).pvalue)
    else:
        k = min(win, loss)
        pval = float(min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0))
    return {"win": win, "loss": loss, "p_value": pval}


def evaluate_fusion_records(
    rows: Sequence[Dict[str, Any]],
    records: Sequence[Dict[str, Any]],
    intent_only: bool = False,
    dev_calibrated_alphas: Tuple[float, float] = (1.0, 1.0),
    lambda_grid: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
) -> Dict[str, Any]:
    """Evaluate standalone views, CompPoE (Margin PoE), fusion baselines, kappa, and McNemar tests."""
    alpha_int, alpha_slot = dev_calibrated_alphas
    n = len(rows)
    rules = ["ViewD", "ViewG", "RerankG", "SelfConf", "LinearMoE", "DevCalPoE", "CompPoE", "CompPoE_Verify"]
    hits: Dict[str, List[int]] = {k: [] for k in rules}
    sf1_counts: Dict[str, List[int]] = {k: [0, 0, 0] for k in rules}
    ia_counts: Dict[str, int] = {k: 0 for k in rules}
    lambda_hits: Dict[float, int] = {float(lam): 0 for lam in lambda_grid}

    for row, rec in zip(rows, records):
        gi = set(rec["gold_intents"])
        gs = {(int(a), int(b), str(k)) for a, b, k in rec["gold_slots"]}
        di, gi_p = set(rec["d_intents"]), set(rec["g_intents"])
        ds = {(int(a), int(b), str(k)) for a, b, k in rec["d_slots"]}
        gs_p = {(int(a), int(b), str(k)) for a, b, k in rec["g_slots"]}

        if not rec["int_dispute"]:
            idec = {k: di for k in rules}
            int_lam = {float(lam): di for lam in lambda_grid}
        else:
            sc = rec["int_scores"]
            dd, dg = sc["d_lp_D"], sc["d_lp_G"]
            gd, gg = _view_g_intent_score(sc, "D"), _view_g_intent_score(sc, "G")
            margin_d = dd - dg
            margin_g = gg - gd
            poe_i = di if margin_d >= margin_g else gi_p
            idec = {
                "ViewD": di,
                "ViewG": gi_p,
                "RerankG": di if gd >= gg else gi_p,
                "SelfConf": di if dd >= gg else gi_p,
                "LinearMoE": di if _logaddexp(dd, gd) >= _logaddexp(dg, gg) else gi_p,
                "DevCalPoE": di if (alpha_int * margin_d >= margin_g) else gi_p,
                "CompPoE": poe_i,
                "CompPoE_Verify": di if rec.get("verify_consensus") else poe_i,
            }
            int_lam = {float(lam): (di if margin_d >= float(lam) * margin_g else gi_p) for lam in lambda_grid}

        if intent_only:
            for k in rules:
                ok = int(idec[k] == gi)
                hits[k].append(ok)
                ia_counts[k] += ok
            for lam in lambda_grid:
                lambda_hits[float(lam)] += int(int_lam[float(lam)] == gi)
        else:
            if not rec["slot_dispute"]:
                sdec = {k: ds for k in rules}
                slot_lam = {float(lam): ds for lam in lambda_grid}
            else:
                ws = rec.get("whole_slot_scores") or rec["slot_scores"]
                dd, dg, gd, gg = ws["d_lp_D"], ws["d_lp_G"], ws["g_lp_D"], ws["g_lp_G"]
                margin_d = dd - dg
                margin_g = gg - gd
                poe_s = ds if margin_d >= margin_g else gs_p
                sdec = {
                    "ViewD": ds,
                    "ViewG": gs_p,
                    "RerankG": ds if gd >= gg else gs_p,
                    "SelfConf": ds if dd >= gg else gs_p,
                    "LinearMoE": ds if _logaddexp(dd, gd) >= _logaddexp(dg, gg) else gs_p,
                    "DevCalPoE": ds if (alpha_slot * margin_d >= margin_g) else gs_p,
                    "CompPoE": poe_s,
                    "CompPoE_Verify": poe_s,
                }
                slot_lam = {float(lam): (ds if margin_d >= float(lam) * margin_g else gs_p) for lam in lambda_grid}

            for k in rules:
                ie = idec[k] == gi
                se = sdec[k] == gs
                ia_counts[k] += int(ie)
                hits[k].append(int(ie and se))
                sf1_counts[k][0] += len(sdec[k] & gs)
                sf1_counts[k][1] += len(sdec[k] - gs)
                sf1_counts[k][2] += len(gs - sdec[k])
            for lam in lambda_grid:
                lambda_hits[float(lam)] += int(int_lam[float(lam)] == gi and slot_lam[float(lam)] == gs)

    both_ok = sum(a and b for a, b in zip(hits["ViewD"], hits["ViewG"]))
    both_err = sum((not a) and (not b) for a, b in zip(hits["ViewD"], hits["ViewG"]))
    only_d = sum(a and (not b) for a, b in zip(hits["ViewD"], hits["ViewG"]))
    only_g = sum((not a) and b for a, b in zip(hits["ViewD"], hits["ViewG"]))
    po = (both_ok + both_err) / max(1, n)
    pe = ((both_ok + only_d) / max(1, n)) * ((both_ok + only_g) / max(1, n)) + (
        (both_err + only_g) / max(1, n)
    ) * ((both_err + only_d) / max(1, n))
    kappa = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0

    metrics: Dict[str, Dict[str, float]] = {}
    for k in rules:
        if intent_only:
            metrics[k] = {"IA": round(100.0 * sum(hits[k]) / max(1, n), 2)}
        else:
            tp, fp, fn = sf1_counts[k]
            denom = 2 * tp + fp + fn
            sf1 = 100.0 * (2 * tp / denom) if denom else 100.0
            metrics[k] = {
                "OA": round(100.0 * sum(hits[k]) / max(1, n), 2),
                "SF1": round(sf1, 2),
                "IA": round(100.0 * ia_counts[k] / max(1, n), 2),
            }

    n_comp = only_d + only_g
    comp_resolved = sum(
        h_poe for h_d, h_g, h_poe in zip(hits["ViewD"], hits["ViewG"], hits["CompPoE"]) if h_d != h_g
    )

    sub_trigs = sum(1 for r in records if r.get("subset_trigger"))
    cons_hits = sum(1 for r in records if r.get("verify_consensus"))
    cons_ok = sum(1 for r in records if r.get("verify_consensus") and set(r["d_intents"]) == set(r["gold_intents"]))

    summary: Dict[str, Any] = {
        "n": n,
        "dispute_rate_pct": round(
            100.0 * sum(1 for r in records if r["int_dispute"] or r["slot_dispute"]) / max(1, n), 2
        ),
        "verify_diagnostics": {
            "subset_triggers": sub_trigs,
            "trigger_rate_pct": round(100.0 * sub_trigs / max(1, n), 2),
            "consensus_hits": cons_hits,
            "consensus_precision_pct": round(100.0 * cons_ok / max(1, cons_hits), 2),
        },
        "kappa": round(kappa, 4),
        "complementary_count": n_comp,
        "complementary_resolution_pct": round(100.0 * comp_resolved / max(1, n_comp), 2) if n_comp else 100.0,
        "oracle_union_pct": round(100.0 * (both_ok + n_comp) / max(1, n), 2),
        "metrics": metrics,
        "lambda_sweep_acc": {str(lam): round(100.0 * cnt / max(1, n), 2) for lam, cnt in lambda_hits.items()},
        "mcnemar_comppoe_vs": {
            k: mcnemar_exact(hits["CompPoE"], hits[k])
            for k in ["ViewD", "ViewG", "RerankG", "SelfConf", "LinearMoE"]
        },
        "mcnemar_verify_vs": {
            k: mcnemar_exact(hits["CompPoE_Verify"], hits[k])
            for k in ["CompPoE", "ViewD", "ViewG", "RerankG", "SelfConf", "LinearMoE"]
        },
    }

    if intent_only:
        for sub_name, mask_fn in [
            ("overlap", lambda r0: not r0.get("zero_overlap")),
            ("zero_overlap", lambda r0: bool(r0.get("zero_overlap"))),
            ("in_vocab_zero_overlap", lambda r0: bool(r0.get("zero_overlap")) and bool(r0.get("in_vocab", True))),
            (
                "in_vocab_zo_k2",
                lambda r0: bool(r0.get("zero_overlap"))
                and bool(r0.get("in_vocab", True))
                and len(set(r0.get("intents", []))) == 2,
            ),
            (
                "in_vocab_zo_k3",
                lambda r0: bool(r0.get("zero_overlap"))
                and bool(r0.get("in_vocab", True))
                and len(set(r0.get("intents", []))) == 3,
            ),
        ]:
            idxs = [i for i, r0 in enumerate(rows) if mask_fn(r0)]
            if not idxs:
                continue
            sub_summary: Dict[str, Any] = {
                "n": len(idxs),
                "acc": {k: round(100.0 * sum(hits[k][i] for i in idxs) / len(idxs), 2) for k in rules},
                "mcnemar_comppoe_vs_viewg": mcnemar_exact(
                    [hits["CompPoE"][i] for i in idxs], [hits["ViewG"][i] for i in idxs]
                ),
            }
            summary[sub_name] = sub_summary

    return summary
