#!/usr/bin/env python3
"""Full Capacity-Matched Homogeneous Ensemble Controls (2xG and 2xD, 83.9M LoRA parity)
across Full 5-Fold NLU++ (n=3,077) and MixSNIPS (Dev/Test/Unseen/BlendSNIPS) on Llama-3.1-8B.

Stages (auto-resumable, checkpointing every fold & stage to Drive):
  Stage 1: NLU++ Full 5-Fold 2xG (reuses saved s=42 f0..f4 + s=123 f0; trains s=123 f1..f4)
  Stage 2: MixSNIPS 2xG + exact paired D+G comparison (reuses saved s=42; trains s=123 1 ep)
  Stage 3: MixSNIPS 2xD + exact paired D+G comparison (reuses saved s=42; trains s=123 2 ep)
  Stage 4: NLU++ Full 5-Fold 2xD (runs automatically if elapsed < --max-hours-for-stage4)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import transformers
from peft import PeftModel
from scipy.stats import binomtest

transformers.logging.set_verbosity_error()

REPO_ROOT = Path("/content/slu-acl")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from comppoe.data import compute_slu_metrics, load_benchmark_splits, load_nlupp_fold
from comppoe.poe_fusion import (
    _view_g_intent_score,
    build_cross_score_records,
    evaluate_fusion_records,
    mcnemar_exact,
    score_view_d_intents,
    score_view_d_slots,
    teacher_force_view_g,
)
from comppoe.view_d import (
    build_and_load_view_d_heads,
    load_base_causal_lm,
    load_tokenizer,
    predict_view_d,
    train_view_d,
)
from comppoe.view_g import generate_view_g, train_view_g


def realized_gain(a_fus: float, a1: float, a2: float, a_or: float) -> float:
    best = max(a1, a2)
    denom = a_or - best
    return round(100.0 * (a_fus - best) / denom, 1) if denom > 1e-6 else 0.0


def mcnemar_from_hits(a_hits: Sequence[int], b_hits: Sequence[int]) -> Dict[str, Any]:
    w = sum(1 for a, b in zip(a_hits, b_hits) if a == 1 and b == 0)
    l = sum(1 for a, b in zip(a_hits, b_hits) if a == 0 and b == 1)
    p = float(binomtest(min(w, l), w + l, 0.5, alternative="two-sided").pvalue) if (w + l) > 0 else 1.0
    return {"win": w, "loss": l, "p_value": p}


def poe_decide_record(rec: Dict[str, Any]) -> Tuple[List[str], List[List[Any]]]:
    di = sorted(set(rec["d_intents"]))
    gi = sorted(set(rec["g_intents"]))
    ds = [list(x) for x in rec.get("d_slots", [])]
    gs = [list(x) for x in rec.get("g_slots", [])]
    if not rec.get("int_dispute", False):
        pi = di
    else:
        sc = rec["int_scores"]
        dd, dg = sc["d_lp_D"], sc["d_lp_G"]
        gd, gg = _view_g_intent_score(sc, "D"), _view_g_intent_score(sc, "G")
        pi = di if (dd + gd) >= (dg + gg) else gi
    if not rec.get("slot_dispute", False):
        ps = ds
    else:
        ws = rec["whole_slot_scores"]
        ps = ds if (ws["d_lp_D"] + ws["g_lp_D"]) >= (ws["d_lp_G"] + ws["g_lp_G"]) else gs
    return pi, ps


def fuse_homogeneous_pair(
    rows: Sequence[Dict[str, Any]],
    p1: Dict[str, Dict[str, Any]],
    p2: Dict[str, Dict[str, Any]],
    s1_fn: Callable[[str, Dict[str, Any], List[str], List[Tuple[int, int, str]]], float],
    s2_fn: Callable[[str, Dict[str, Any], List[str], List[Tuple[int, int, str]]], float],
    intent_only: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], List[int], List[int], List[int]]:
    """Fuse two same-family experts via equal-weight Margin PoE and return full stats + predictions."""
    hits1, hits2, hits_poe = [], [], []
    poe_preds: Dict[str, Dict[str, Any]] = {}

    for r in rows:
        uid = str(r["id"])
        gi = set(r["intents"])
        gs = {(int(a), int(b), str(k)) for a, b, k in r.get("slots", [])}
        i1 = sorted(set(p1[uid]["intents"]))
        i2 = sorted(set(p2[uid]["intents"]))
        sl1 = sorted((int(a), int(b), str(k)) for a, b, k in p1[uid].get("slots", []))
        sl2 = sorted((int(a), int(b), str(k)) for a, b, k in p2[uid].get("slots", []))

        if i1 == i2:
            pi = list(i1)
        else:
            l1_1, l1_2 = s1_fn("int", r, i1, sl1), s1_fn("int", r, i2, sl2)
            l2_1, l2_2 = s2_fn("int", r, i1, sl1), s2_fn("int", r, i2, sl2)
            pi = list(i1) if (l1_1 + l2_1) >= (l1_2 + l2_2) else list(i2)

        if intent_only:
            ps_list: List[List[Any]] = []
            h1, h2, hp = int(set(i1) == gi), int(set(i2) == gi), int(set(pi) == gi)
        else:
            if sl1 == sl2:
                ps = list(sl1)
            else:
                l1_1, l1_2 = s1_fn("slot", r, i1, sl1), s1_fn("slot", r, i2, sl2)
                l2_1, l2_2 = s2_fn("slot", r, i1, sl1), s2_fn("slot", r, i2, sl2)
                ps = list(sl1) if (l1_1 + l2_1) >= (l1_2 + l2_2) else list(sl2)
            ps_list = [[a, b, k] for a, b, k in ps]
            h1 = int(set(i1) == gi and set(sl1) == gs)
            h2 = int(set(i2) == gi and set(sl2) == gs)
            hp = int(set(pi) == gi and set(ps) == gs)

        poe_preds[uid] = {"intents": pi, "slots": ps_list}
        hits1.append(h1)
        hits2.append(h2)
        hits_poe.append(hp)

    def stats_sub(idxs: Sequence[int]) -> Dict[str, Any]:
        n = len(idxs)
        h1 = [hits1[k] for k in idxs]
        h2 = [hits2[k] for k in idxs]
        hp = [hits_poe[k] for k in idxs]
        a1, a2, ap = 100.0 * sum(h1) / n, 100.0 * sum(h2) / n, 100.0 * sum(hp) / n
        bok = sum(x and y for x, y in zip(h1, h2))
        berr = sum((not x) and (not y) for x, y in zip(h1, h2))
        o1 = sum(x and (not y) for x, y in zip(h1, h2))
        o2 = sum((not x) and y for x, y in zip(h1, h2))
        po = (bok + berr) / n
        pe = ((bok + o1) / n) * ((bok + o2) / n) + ((berr + o2) / n) * ((berr + o1) / n)
        kap = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0
        aor = 100.0 * (bok + o1 + o2) / n
        sub_rows = [rows[k] for k in idxs]
        slu_poe = compute_slu_metrics(sub_rows, poe_preds, intent_only=intent_only)
        slu_m1 = compute_slu_metrics(sub_rows, p1, intent_only=intent_only)
        slu_m2 = compute_slu_metrics(sub_rows, p2, intent_only=intent_only)
        return {
            "n": n,
            "m1": round(a1, 2),
            "m2": round(a2, 2),
            "poe": round(ap, 2),
            "poe_metrics": slu_poe,
            "m1_metrics": slu_m1,
            "m2_metrics": slu_m2,
            "oracle": round(aor, 2),
            "double_fault": round(100.0 * berr / n, 2),
            "R": realized_gain(ap, a1, a2, aor),
            "kappa": round(kap, 4),
            "contingency": {"both_ok": bok, "only_m1": o1, "only_m2": o2, "both_err": berr},
        }

    out = stats_sub(list(range(len(rows))))
    if intent_only:
        zo_idx = [k for k, r in enumerate(rows) if r.get("zero_overlap")]
        k3_idx = [
            k for k, r in enumerate(rows)
            if r.get("zero_overlap") and r.get("in_vocab", True) and len(set(r["intents"])) == 3
        ]
        if zo_idx:
            out["zo"] = stats_sub(zo_idx)
        if k3_idx:
            out["k3"] = stats_sub(k3_idx)
    return out, poe_preds, hits1, hits2, hits_poe


def eval_2xG_on_split(
    peft_model: Any,
    tok: Any,
    rows: Sequence[Dict[str, Any]],
    schema: Dict[str, Any],
    device: torch.device,
    adapter1: str,
    adapter2: str,
    intent_only: bool = False,
    allow_empty_intents: bool = False,
    p_g1_cached: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], List[int], List[int], List[int]]:
    max_new = 192 if intent_only else 384
    if p_g1_cached is None:
        p_g1, _ = generate_view_g(
            peft_model, tok, rows, schema, device, batch_size=48, max_new_tokens=max_new,
            intent_only=intent_only, allow_empty_intents=allow_empty_intents,
            use_constrained_fallback=True, adapter_name=adapter1,
        )
    else:
        p_g1 = p_g1_cached
    p_g2, _ = generate_view_g(
        peft_model, tok, rows, schema, device, batch_size=48, max_new_tokens=max_new,
        intent_only=intent_only, allow_empty_intents=allow_empty_intents,
        use_constrained_fallback=True, adapter_name=adapter2,
    )

    tf_q1, tf_q2, tf_keys = [], [], []
    for r in rows:
        uid = str(r["id"])
        i1 = sorted(set(p_g1[uid]["intents"]))
        i2 = sorted(set(p_g2[uid]["intents"]))
        s1 = sorted((int(a), int(b), str(k)) for a, b, k in p_g1[uid].get("slots", []))
        s2 = sorted((int(a), int(b), str(k)) for a, b, k in p_g2[uid].get("slots", []))
        if i1 != i2:
            for tag, il, sl in [("i1_s1", i1, s1), ("i2_s1", i2, s1), ("i1_s2", i1, s2), ("i2_s2", i2, s2)]:
                tf_keys.append((uid, tag))
                tf_q1.append((r["tokens"], sl, il))
                tf_q2.append((r["tokens"], sl, il))
        if (not intent_only) and s1 != s2:
            for tag, il, sl in [("s1", i1, s1), ("s2", i2, s2)]:
                tf_keys.append((uid, tag))
                tf_q1.append((r["tokens"], sl, il))
                tf_q2.append((r["tokens"], sl, il))

    sc1_raw = teacher_force_view_g(peft_model, tok, tf_q1, device, batch_size=32, adapter_name=adapter1) if tf_q1 else []
    sc2_raw = teacher_force_view_g(peft_model, tok, tf_q2, device, batch_size=32, adapter_name=adapter2) if tf_q2 else []
    map1 = {k: v for k, v in zip(tf_keys, sc1_raw)}
    map2 = {k: v for k, v in zip(tf_keys, sc2_raw)}

    def sc_g(mp: Dict[Tuple[str, str], Tuple[float, float]]):
        def fn(kind: str, r: Dict[str, Any], ilist: List[str], slist: List[Tuple[int, int, str]]) -> float:
            uid = str(r["id"])
            i1 = sorted(set(p_g1[uid]["intents"]))
            if kind == "int":
                k = "i1" if ilist == i1 else "i2"
                return 0.5 * (mp[(uid, f"{k}_s1")][1] + mp[(uid, f"{k}_s2")][1])
            s1 = sorted((int(a), int(b), str(k)) for a, b, k in p_g1[uid].get("slots", []))
            return mp[(uid, "s1" if slist == s1 else "s2")][0]
        return fn

    stats, poe_preds, h1, h2, hp = fuse_homogeneous_pair(
        rows, p_g1, p_g2, sc_g(map1), sc_g(map2), intent_only=intent_only
    )
    return stats, p_g1, p_g2, poe_preds, h1, h2, hp


def eval_2xD_on_split(
    peft_model: Any,
    heads1: Any,
    heads2: Any,
    tok: Any,
    rows: Sequence[Dict[str, Any]],
    schema: Dict[str, Any],
    device: torch.device,
    adapter1: str,
    adapter2: str,
    intent_only: bool = False,
    allow_empty_intents: bool = False,
    p_d1_cached: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], List[int], List[int], List[int]]:
    if p_d1_cached is None:
        p_d1 = predict_view_d(
            peft_model, heads1, tok, schema, rows, device, batch_size=32,
            allow_empty_intents=allow_empty_intents, adapter_name=adapter1,
        )
    else:
        p_d1 = p_d1_cached
    p_d2 = predict_view_d(
        peft_model, heads2, tok, schema, rows, device, batch_size=32,
        allow_empty_intents=allow_empty_intents, adapter_name=adapter2,
    )

    i2idx = {lab: idx for idx, lab in enumerate(schema["intents"])}
    t2idx = {st: idx for idx, st in enumerate(schema["slot_types"])}

    def sc_d(preds: Dict[str, Dict[str, Any]], heads_obj: Any):
        crf_m = getattr(heads_obj, "crf", None)
        def fn(kind: str, r: Dict[str, Any], ilist: List[str], slist: List[Tuple[int, int, str]]) -> float:
            rec = preds[str(r["id"])]
            if kind == "int":
                return score_view_d_intents(rec["intent_logits"], i2idx, ilist)
            return score_view_d_slots(rec, slist, t2idx, crf=crf_m)
        return fn

    stats, poe_preds, h1, h2, hp = fuse_homogeneous_pair(
        rows, p_d1, p_d2, sc_d(p_d1, heads1), sc_d(p_d2, heads2), intent_only=intent_only
    )
    return stats, p_d1, p_d2, poe_preds, h1, h2, hp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="unsloth/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--tw", type=Path, default=Path("/content/drive/MyDrive/thesis_work"))
    parser.add_argument("--max-hours-for-stage4", type=float, default=2.90)
    args = parser.parse_args()

    t_start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")

    tw = args.tw
    out_dir = tw / "paper2_acl40" / "full_capacity_controls"
    out_dir.mkdir(parents=True, exist_ok=True)
    master_out = out_dir / "all_capacity_controls_summary.json"
    master: Dict[str, Any] = json.loads(master_out.read_text(encoding="utf-8")) if master_out.exists() else {}

    def save_master() -> None:
        master["elapsed_minutes"] = round((time.time() - t_start) / 60.0, 2)
        master_out.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")

    # =========================================================================
    # STAGE 1: NLU++ FULL 5-FOLD (n=3,077) 2xG CAPACITY CONTROL
    # =========================================================================
    print("\n================ STAGE 1: NLU++ Full 5-Fold 2xG ================", flush=True)
    st1_file = out_dir / "nlupp_5fold_2xG_results.json"
    if not st1_file.exists():
        # Step 1a: Train seed=123 View G for folds 1..4 (reuse saved f0 vg_s123 and all s=42 f0..f4)
        vg123_dirs: Dict[int, Path] = {}
        for fold in range(5):
            if fold == 0 and (tw / "paper2_acl40/llama_nlupp_f0_controls/vg_s123/lora_g/adapter_config.json").exists():
                vg123_dirs[fold] = tw / "paper2_acl40/llama_nlupp_f0_controls/vg_s123"
                print(f"  [NLU++ F0] Reusing saved vg_s123: {vg123_dirs[fold]}", flush=True)
                continue
            d_out = out_dir / f"nlupp_vg_f{fold}_s123"
            vg123_dirs[fold] = d_out
            if not (d_out / "lora_g/adapter_config.json").exists():
                tf0 = time.time()
                tr_f, _, sch_f = load_nlupp_fold(REPO_ROOT / "datasets", fold)
                print(f"  [NLU++ F{fold}] Training View G s=123 (4 ep, n={len(tr_f)})...", flush=True)
                train_view_g(
                    model_name_or_path=args.model, train_rows=tr_f, dev_rows=None, schema=sch_f,
                    output_dir=d_out, device=device, seed=123, epochs=4, lr=2e-4,
                    lora_r=16, lora_alpha=32, global_batch_size=32, micro_batch_size=8,
                    max_tokens_per_microbatch=2048, augment=False, include_intent_list=False,
                    allow_empty_intents=True,
                )
                print(f"  [NLU++ F{fold}] Trained vg_s123 in {(time.time()-tf0)/60:.1f} min", flush=True)
                gc.collect()
                torch.cuda.empty_cache()

        # Step 1b: Evaluate 2xG across all 5 folds and pair with saved D+G Margin PoE (72.60%)
        tok = load_tokenizer(args.model)
        base = load_base_causal_lm(args.model, gradient_checkpointing=False, dtype=torch.bfloat16).to(device)
        base.eval()

        per_fold: Dict[str, Any] = {}
        pooled_rows: List[Dict[str, Any]] = []
        pooled_p1: Dict[str, Dict[str, Any]] = {}
        pooled_p2: Dict[str, Dict[str, Any]] = {}
        pooled_poe: Dict[str, Dict[str, Any]] = {}
        pooled_h1: List[int] = []
        pooled_h2: List[int] = []
        pooled_h2g: List[int] = []
        pooled_hdg: List[int] = []

        for fold in range(5):
            _, ev_f, sch_f = load_nlupp_fold(REPO_ROOT / "datasets", fold)
            test_rows = ev_f[f"fold{fold}"][0]
            vg42_dir = tw / f"a100_final_backups/simple_crf_a100/llama31_nlupp_vg_f{fold}"
            vg123_dir = vg123_dirs[fold]

            # Load saved D+G Margin PoE records (exact Table 1 benchmark!)
            rec_path = tw / f"a100_final_backups/simple_crf_a100/llama31_nlupp_fold{fold}_crf.json"
            saved_recs = json.loads(rec_path.read_text(encoding="utf-8"))["records"]
            rec_by_id = {str(x["id"]): x for x in saved_recs}

            peft_m = PeftModel.from_pretrained(base, str(vg42_dir / "lora_g"), adapter_name="vg42", is_trainable=False)
            peft_m.load_adapter(str(vg123_dir / "lora_g"), adapter_name="vg123", is_trainable=False)
            peft_m.to(device).eval()

            # Reuse exact saved g_intents/g_slots from simple_crf_a100 if IDs match, or generate cleanly?
            # Generate freshly from vg42 & vg123 under identical batched decoding for 100% symmetry!
            st_f, p1_f, p2_f, poe_f, h1_f, h2_f, h2g_f = eval_2xG_on_split(
                peft_m, tok, test_rows, sch_f, device, "vg42", "vg123",
                intent_only=False, allow_empty_intents=True,
            )

            # Compute paired D+G Margin PoE hit array on identical utterance order
            hdg_f = []
            for r in test_rows:
                rec = rec_by_id[str(r["id"])]
                pi_dg, ps_dg = poe_decide_record(rec)
                gi = set(r["intents"])
                gs = {(int(a), int(b), str(k)) for a, b, k in r.get("slots", [])}
                ps_set = {(int(a), int(b), str(k)) for a, b, k in ps_dg}
                hdg_f.append(int(set(pi_dg) == gi and ps_set == gs))

            st_f["dg_poe_oa"] = round(100.0 * sum(hdg_f) / len(hdg_f), 2)
            st_f["mcnemar_dg_vs_2xG"] = mcnemar_from_hits(hdg_f, h2g_f)
            per_fold[f"fold{fold}"] = st_f
            print(
                f"  [NLU++ F{fold}] m1={st_f['m1']:.2f} m2={st_f['m2']:.2f} | 2xG={st_f['poe']:.2f} (SF1={st_f['poe_metrics']['SF1']:.2f}, IA={st_f['poe_metrics']['IA']:.2f}, k={st_f['kappa']:.3f}) "
                f"| D+G={st_f['dg_poe_oa']:.2f} | McNemar D+G vs 2xG: {st_f['mcnemar_dg_vs_2xG']}",
                flush=True,
            )

            for r in test_rows:
                uid = str(r["id"])
                new_id = f"f{fold}_{uid}"
                nr = dict(r)
                nr["id"] = new_id
                pooled_rows.append(nr)
                pooled_p1[new_id] = p1_f[uid]
                pooled_p2[new_id] = p2_f[uid]
                pooled_poe[new_id] = poe_f[uid]
            pooled_h1.extend(h1_f)
            pooled_h2.extend(h2_f)
            pooled_h2g.extend(h2g_f)
            pooled_hdg.extend(hdg_f)

            del peft_m
            gc.collect()
            torch.cuda.empty_cache()

        del base
        gc.collect()
        torch.cuda.empty_cache()

        n_tot = len(pooled_rows)
        bok = sum(x and y for x, y in zip(pooled_h1, pooled_h2))
        berr = sum((not x) and (not y) for x, y in zip(pooled_h1, pooled_h2))
        o1 = sum(x and (not y) for x, y in zip(pooled_h1, pooled_h2))
        o2 = sum((not x) and y for x, y in zip(pooled_h1, pooled_h2))
        po = (bok + berr) / n_tot
        pe = ((bok + o1) / n_tot) * ((bok + o2) / n_tot) + ((berr + o2) / n_tot) * ((berr + o1) / n_tot)
        kap = (po - pe) / (1.0 - pe)
        mul_rows = [r for r in pooled_rows if len(set(r["intents"])) >= 2]
        k0_rows = [r for r in pooled_rows if len(set(r["intents"])) == 0]
        pooled_summary = {
            "n": n_tot,
            "m1_oa": round(100.0 * sum(pooled_h1) / n_tot, 2),
            "m2_oa": round(100.0 * sum(pooled_h2) / n_tot, 2),
            "2xG_oa": round(100.0 * sum(pooled_h2g) / n_tot, 2),
            "2xG_metrics": compute_slu_metrics(pooled_rows, pooled_poe, intent_only=False),
            "2xG_multi_oa": compute_slu_metrics(mul_rows, pooled_poe, intent_only=False)["OA"],
            "2xG_k0_ia": compute_slu_metrics(k0_rows, pooled_poe, intent_only=False)["IA"],
            "oracle_union": round(100.0 * (bok + o1 + o2) / n_tot, 2),
            "double_fault": round(100.0 * berr / n_tot, 2),
            "kappa": round(kap, 4),
            "contingency": {"both_ok": bok, "only_m1": o1, "only_m2": o2, "both_err": berr},
            "dg_poe_oa": round(100.0 * sum(pooled_hdg) / n_tot, 2),
            "mcnemar_dg_vs_2xG": mcnemar_from_hits(pooled_hdg, pooled_h2g),
            "fold_wins_dg_vs_2xG": sum(1 for f in range(5) if per_fold[f"fold{f}"]["dg_poe_oa"] > per_fold[f"fold{f}"]["poe"]),
        }
        st1_out = {"pooled": pooled_summary, "per_fold": per_fold}
        st1_file.write_text(json.dumps(st1_out, indent=2) + "\n", encoding="utf-8")
        print(f"\n>>> [STAGE 1 DONE | {(time.time()-t_start)/60:.1f}m] NLU++ 5-Fold Pooled 2xG: {json.dumps(pooled_summary)}", flush=True)
    else:
        st1_out = json.loads(st1_file.read_text(encoding="utf-8"))
        print("  Reusing existing Stage 1 result:", st1_out["pooled"], flush=True)
    master["nlupp_5fold_2xG"] = st1_out
    save_master()

    # =========================================================================
    # STAGE 2: MixSNIPS 2xG + EXACT PAIRED D+G COMPARISON
    # =========================================================================
    print("\n================ STAGE 2: MixSNIPS 2xG + Paired D+G ================", flush=True)
    st2_file = out_dir / "mixsnips_2xG_and_DG_results.json"
    sn_train, sn_eval, sn_schema = load_benchmark_splits(REPO_ROOT / "datasets", "mixsnips")
    sn_vg42_dir = tw / "a100_final_backups/acl_ablations_a100/mixsnips_0x_slots_first_vg"
    sn_vd42_dir = tw / "a100_acl40_final/mixsnips_0x_vd_crf_s42"
    sn_vg123_dir = out_dir / "mixsnips_vg_s123"

    if not st2_file.exists():
        if not (sn_vg123_dir / "lora_g/adapter_config.json").exists():
            t2 = time.time()
            print(f"  [MixSNIPS] Training View G s=123 (1 ep, n={len(sn_train)})...", flush=True)
            train_view_g(
                model_name_or_path=args.model, train_rows=sn_train, dev_rows=None, schema=sn_schema,
                output_dir=sn_vg123_dir, device=device, seed=123, epochs=1, lr=2e-4,
                lora_r=16, lora_alpha=32, global_batch_size=32, micro_batch_size=8,
                max_tokens_per_microbatch=2048, augment=False, include_intent_list=False,
                allow_empty_intents=False,
            )
            print(f"  [MixSNIPS] Trained vg_s123 in {(time.time()-t2)/60:.1f} min", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

        tok = load_tokenizer(args.model)
        base = load_base_causal_lm(args.model, gradient_checkpointing=False, dtype=torch.bfloat16).to(device)
        heads42 = build_and_load_view_d_heads(base, tok, sn_schema, device, heads_path=sn_vd42_dir / "context_heads.pt", head_type="crf")
        peft_m = PeftModel.from_pretrained(base, str(sn_vg42_dir / "lora_g"), adapter_name="vg42", is_trainable=False)
        peft_m.load_adapter(str(sn_vg123_dir / "lora_g"), adapter_name="vg123", is_trainable=False)
        peft_m.load_adapter(str(sn_vd42_dir / "lora_d"), adapter_name="vd42", is_trainable=False)
        peft_m.to(device).eval()
        heads42.eval()

        st2_splits: Dict[str, Any] = {}
        dg_hits_cache: Dict[str, Dict[str, List[int]]] = {}
        for sp_name in ["test", "unseen_2clause", "blendx_ood", "dev"]:
            rows, intent_only = sn_eval[sp_name]
            st_2g, p_g42, p_g123, poe_2g, h1, h2, h2g = eval_2xG_on_split(
                peft_m, tok, rows, sn_schema, device, "vg42", "vg123",
                intent_only=intent_only, allow_empty_intents=False,
            )
            p_d42 = predict_view_d(
                peft_m, heads42, tok, sn_schema, rows, device, batch_size=32,
                allow_empty_intents=False, adapter_name="vd42",
            )
            recs_dg = build_cross_score_records(
                rows, p_d42, p_g42, model_g=peft_m, tokenizer_g=tok, schema=sn_schema, device=device,
                intent_only=intent_only, batch_size=32, view_g_adapter_name="vg42",
                crf_d=getattr(heads42, "crf", None), verify_subsets=True, verify_mode="exact_k",
            )
            ev_dg = evaluate_fusion_records(rows, recs_dg, intent_only=intent_only)

            # Build paired binary hits for D+G PoE and D+G Full
            hdg_poe, hdg_full = [], []
            for r, rec in zip(rows, recs_dg):
                gi = set(r["intents"])
                gs = {(int(a), int(b), str(k)) for a, b, k in r.get("slots", [])}
                pi_p, ps_p = poe_decide_record(rec)
                pi_f = sorted(set(rec["d_intents"])) if (rec.get("subset_trigger") and rec.get("verify_consensus")) else pi_p
                if intent_only:
                    hdg_poe.append(int(set(pi_p) == gi))
                    hdg_full.append(int(set(pi_f) == gi))
                else:
                    ps_set = {(int(a), int(b), str(k)) for a, b, k in ps_p}
                    hdg_poe.append(int(set(pi_p) == gi and ps_set == gs))
                    hdg_full.append(int(set(pi_f) == gi and ps_set == gs))

            dg_hits_cache[sp_name] = {"poe": hdg_poe, "full": hdg_full}
            mc_poe = mcnemar_from_hits(hdg_poe, h2g)
            mc_full = mcnemar_from_hits(hdg_full, h2g)
            entry = {
                "2xG": st_2g,
                "DG_metrics": ev_dg["metrics"],
                "DG_kappa": ev_dg["kappa"],
                "DG_oracle": ev_dg["oracle_union_pct"],
                "mcnemar_DG_poe_vs_2xG": mc_poe,
                "mcnemar_DG_full_vs_2xG": mc_full,
            }
            if intent_only:
                zo_idx = [k for k, r in enumerate(rows) if r.get("zero_overlap")]
                k3_idx = [k for k, r in enumerate(rows) if r.get("zero_overlap") and r.get("in_vocab", True) and len(set(r["intents"])) == 3]
                entry["mcnemar_zo_DG_full_vs_2xG"] = mcnemar_from_hits([hdg_full[k] for k in zo_idx], [h2g[k] for k in zo_idx])
                entry["mcnemar_zo_DG_poe_vs_2xG"] = mcnemar_from_hits([hdg_poe[k] for k in zo_idx], [h2g[k] for k in zo_idx])
                entry["mcnemar_k3_DG_full_vs_2xG"] = mcnemar_from_hits([hdg_full[k] for k in k3_idx], [h2g[k] for k in k3_idx])
            st2_splits[sp_name] = entry
            print(
                f"  [MixSNIPS {sp_name}] 2xG={st_2g['poe']:.2f} (m1={st_2g['m1']:.2f}, m2={st_2g['m2']:.2f}, k={st_2g['kappa']:.3f}) "
                f"| D+G PoE={ev_dg['metrics']['CompPoE']} Full={ev_dg['metrics'].get('CompPoE_Verify')} "
                f"| McNemar PoE vs 2xG={mc_poe}",
                flush=True,
            )

        st2_out = {"splits": st2_splits}
        st2_file.write_text(json.dumps(st2_out, indent=2) + "\n", encoding="utf-8")
        (out_dir / "mixsnips_dg_hits_cache.json").write_text(json.dumps(dg_hits_cache), encoding="utf-8")
        del peft_m, heads42, base
        gc.collect()
        torch.cuda.empty_cache()
        print(f"\n>>> [STAGE 2 DONE | {(time.time()-t_start)/60:.1f}m] MixSNIPS 2xG saved!", flush=True)
    else:
        st2_out = json.loads(st2_file.read_text(encoding="utf-8"))
        dg_hits_cache = json.loads((out_dir / "mixsnips_dg_hits_cache.json").read_text(encoding="utf-8"))
        print("  Reusing existing Stage 2 result.", flush=True)
    master["mixsnips_2xG_and_DG"] = st2_out
    save_master()

    # =========================================================================
    # STAGE 3: MixSNIPS 2xD CAPACITY CONTROL
    # =========================================================================
    print("\n================ STAGE 3: MixSNIPS 2xD ================", flush=True)
    st3_file = out_dir / "mixsnips_2xD_results.json"
    sn_vd123_dir = out_dir / "mixsnips_vd_crf_s123"
    if not st3_file.exists():
        if not (sn_vd123_dir / "lora_d/adapter_config.json").exists():
            t3 = time.time()
            print(f"  [MixSNIPS] Training View D BIO-CRF s=123 (2 ep, n={len(sn_train)})...", flush=True)
            train_view_d(
                model_name_or_path=args.model, train_rows=sn_train, dev_rows=sn_eval["dev"][0], schema=sn_schema,
                output_dir=sn_vd123_dir, device=device, seed=123, epochs=2, lr=1e-4, head_lr_multiplier=10.0,
                lora_r=16, lora_alpha=32, global_batch_size=48, micro_batch_size=8,
                max_tokens_per_microbatch=2048, head_type="crf", loss_mode="exact_nll",
                schema_intent_bridge=True, allow_empty_intents=False,
            )
            print(f"  [MixSNIPS] Trained vd_s123 in {(time.time()-t3)/60:.1f} min", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

        tok = load_tokenizer(args.model)
        base = load_base_causal_lm(args.model, gradient_checkpointing=False, dtype=torch.bfloat16).to(device)
        heads42 = build_and_load_view_d_heads(base, tok, sn_schema, device, heads_path=sn_vd42_dir / "context_heads.pt", head_type="crf")
        heads123 = build_and_load_view_d_heads(base, tok, sn_schema, device, heads_path=sn_vd123_dir / "context_heads.pt", head_type="crf")
        peft_m = PeftModel.from_pretrained(base, str(sn_vd42_dir / "lora_d"), adapter_name="vd42", is_trainable=False)
        peft_m.load_adapter(str(sn_vd123_dir / "lora_d"), adapter_name="vd123", is_trainable=False)
        peft_m.to(device).eval()
        heads42.eval()
        heads123.eval()

        st3_splits: Dict[str, Any] = {}
        for sp_name in ["test", "unseen_2clause", "blendx_ood", "dev"]:
            rows, intent_only = sn_eval[sp_name]
            st_2d, _, _, _, _, _, h2d = eval_2xD_on_split(
                peft_m, heads42, heads123, tok, rows, sn_schema, device, "vd42", "vd123",
                intent_only=intent_only, allow_empty_intents=False,
            )
            entry: Dict[str, Any] = {"2xD": st_2d}
            if sp_name in dg_hits_cache:
                entry["mcnemar_DG_poe_vs_2xD"] = mcnemar_from_hits(dg_hits_cache[sp_name]["poe"], h2d)
                entry["mcnemar_DG_full_vs_2xD"] = mcnemar_from_hits(dg_hits_cache[sp_name]["full"], h2d)
                if intent_only:
                    zo_idx = [k for k, r in enumerate(rows) if r.get("zero_overlap")]
                    k3_idx = [k for k, r in enumerate(rows) if r.get("zero_overlap") and r.get("in_vocab", True) and len(set(r["intents"])) == 3]
                    entry["mcnemar_zo_DG_poe_vs_2xD"] = mcnemar_from_hits([dg_hits_cache[sp_name]["poe"][k] for k in zo_idx], [h2d[k] for k in zo_idx])
                    entry["mcnemar_zo_DG_full_vs_2xD"] = mcnemar_from_hits([dg_hits_cache[sp_name]["full"][k] for k in zo_idx], [h2d[k] for k in zo_idx])
                    entry["mcnemar_k3_DG_full_vs_2xD"] = mcnemar_from_hits([dg_hits_cache[sp_name]["full"][k] for k in k3_idx], [h2d[k] for k in k3_idx])
            st3_splits[sp_name] = entry
            print(
                f"  [MixSNIPS {sp_name}] 2xD={st_2d['poe']:.2f} (m1={st_2d['m1']:.2f}, m2={st_2d['m2']:.2f}, k={st_2d['kappa']:.3f}) "
                f"| McNemar PoE vs 2xD={entry.get('mcnemar_DG_poe_vs_2xD')}",
                flush=True,
            )

        st3_out = {"splits": st3_splits}
        st3_file.write_text(json.dumps(st3_out, indent=2) + "\n", encoding="utf-8")
        del peft_m, heads42, heads123, base
        gc.collect()
        torch.cuda.empty_cache()
        print(f"\n>>> [STAGE 3 DONE | {(time.time()-t_start)/60:.1f}m] MixSNIPS 2xD saved!", flush=True)
    else:
        st3_out = json.loads(st3_file.read_text(encoding="utf-8"))
        print("  Reusing existing Stage 3 result.", flush=True)
    master["mixsnips_2xD"] = st3_out
    save_master()

    # =========================================================================
    # STAGE 4 (TIME-BUDGETED BONUS): NLU++ FULL 5-FOLD 2xD CAPACITY CONTROL
    # =========================================================================
    elapsed_h = (time.time() - t_start) / 3600.0
    print(f"\n=== Elapsed after Stages 1-3: {elapsed_h:.2f}h (threshold for Stage 4: {args.max_hours_for_stage4:.2f}h) ===", flush=True)
    st4_file = out_dir / "nlupp_5fold_2xD_results.json"
    if not st4_file.exists() and elapsed_h < args.max_hours_for_stage4:
        print("\n================ STAGE 4: NLU++ Full 5-Fold 2xD ================", flush=True)
        vd42_dirs: Dict[int, Path] = {}
        vd123_dirs: Dict[int, Path] = {}
        for fold in range(5):
            if fold == 0 and (tw / "a100_acl40_final/nlupp_suite/f0_crf_exact_nll/lora_d/adapter_config.json").exists():
                vd42_dirs[0] = tw / "a100_acl40_final/nlupp_suite/f0_crf_exact_nll"
                vd123_dirs[0] = tw / "paper2_acl40/llama_nlupp_f0_controls/vd_s123"
                continue
            tr_f, _, sch_f = load_nlupp_fold(REPO_ROOT / "datasets", fold)
            for sd, dmap in [(42, vd42_dirs), (123, vd123_dirs)]:
                d_out = out_dir / f"nlupp_vd_f{fold}_s{sd}"
                dmap[fold] = d_out
                if not (d_out / "lora_d/adapter_config.json").exists():
                    train_view_d(
                        model_name_or_path=args.model, train_rows=tr_f, dev_rows=None, schema=sch_f,
                        output_dir=d_out, device=device, seed=sd, epochs=5, lr=1e-4, head_lr_multiplier=10.0,
                        lora_r=16, lora_alpha=32, global_batch_size=48, micro_batch_size=8,
                        max_tokens_per_microbatch=2048, head_type="crf", loss_mode="exact_nll",
                        schema_intent_bridge=True, allow_empty_intents=True,
                    )
                    gc.collect()
                    torch.cuda.empty_cache()

        tok = load_tokenizer(args.model)
        base = load_base_causal_lm(args.model, gradient_checkpointing=False, dtype=torch.bfloat16).to(device)
        base.eval()
        per_fold_d: Dict[str, Any] = {}
        pooled_rows_d: List[Dict[str, Any]] = []
        pooled_poe_d: Dict[str, Dict[str, Any]] = {}
        ph1_d, ph2_d, ph2d, phdg_d = [], [], [], []
        for fold in range(5):
            _, ev_f, sch_f = load_nlupp_fold(REPO_ROOT / "datasets", fold)
            test_rows = ev_f[f"fold{fold}"][0]
            rec_by_id = {
                str(x["id"]): x
                for x in json.loads((tw / f"a100_final_backups/simple_crf_a100/llama31_nlupp_fold{fold}_crf.json").read_text(encoding="utf-8"))["records"]
            }
            h42 = build_and_load_view_d_heads(base, tok, sch_f, device, heads_path=vd42_dirs[fold] / "context_heads.pt", head_type="crf")
            h123 = build_and_load_view_d_heads(base, tok, sch_f, device, heads_path=vd123_dirs[fold] / "context_heads.pt", head_type="crf")
            pm = PeftModel.from_pretrained(base, str(vd42_dirs[fold] / "lora_d"), adapter_name="vd42", is_trainable=False)
            pm.load_adapter(str(vd123_dirs[fold] / "lora_d"), adapter_name="vd123", is_trainable=False)
            pm.to(device).eval()
            h42.eval()
            h123.eval()

            st_f, _, _, poe_f, h1_f, h2_f, h2d_f = eval_2xD_on_split(
                pm, h42, h123, tok, test_rows, sch_f, device, "vd42", "vd123",
                intent_only=False, allow_empty_intents=True,
            )
            hdg_f = []
            for r in test_rows:
                rec = rec_by_id[str(r["id"])]
                pi_dg, ps_dg = poe_decide_record(rec)
                gi = set(r["intents"])
                gs = {(int(a), int(b), str(k)) for a, b, k in r.get("slots", [])}
                ps_set = {(int(a), int(b), str(k)) for a, b, k in ps_dg}
                hdg_f.append(int(set(pi_dg) == gi and ps_set == gs))

            st_f["mcnemar_dg_vs_2xD"] = mcnemar_from_hits(hdg_f, h2d_f)
            per_fold_d[f"fold{fold}"] = st_f
            for r in test_rows:
                uid = str(r["id"])
                nid = f"f{fold}_{uid}"
                nr = dict(r)
                nr["id"] = nid
                pooled_rows_d.append(nr)
                pooled_poe_d[nid] = poe_f[uid]
            ph1_d.extend(h1_f)
            ph2_d.extend(h2_f)
            ph2d.extend(h2d_f)
            phdg_d.extend(hdg_f)
            del pm, h42, h123
            gc.collect()
            torch.cuda.empty_cache()

        del base
        gc.collect()
        torch.cuda.empty_cache()

        n_tot = len(pooled_rows_d)
        bok = sum(x and y for x, y in zip(ph1_d, ph2_d))
        berr = sum((not x) and (not y) for x, y in zip(ph1_d, ph2_d))
        o1 = sum(x and (not y) for x, y in zip(ph1_d, ph2_d))
        o2 = sum((not x) and y for x, y in zip(ph1_d, ph2_d))
        po = (bok + berr) / n_tot
        pe = ((bok + o1) / n_tot) * ((bok + o2) / n_tot) + ((berr + o2) / n_tot) * ((berr + o1) / n_tot)
        kap = (po - pe) / (1.0 - pe)
        st4_out = {
            "pooled": {
                "n": n_tot,
                "m1_oa": round(100.0 * sum(ph1_d) / n_tot, 2),
                "m2_oa": round(100.0 * sum(ph2_d) / n_tot, 2),
                "2xD_oa": round(100.0 * sum(ph2d) / n_tot, 2),
                "2xD_metrics": compute_slu_metrics(pooled_rows_d, pooled_poe_d, intent_only=False),
                "oracle_union": round(100.0 * (bok + o1 + o2) / n_tot, 2),
                "kappa": round(kap, 4),
                "dg_poe_oa": round(100.0 * sum(phdg_d) / n_tot, 2),
                "mcnemar_dg_vs_2xD": mcnemar_from_hits(phdg_d, ph2d),
            },
            "per_fold": per_fold_d,
        }
        st4_file.write_text(json.dumps(st4_out, indent=2) + "\n", encoding="utf-8")
        master["nlupp_5fold_2xD"] = st4_out
        save_master()
        print(f"\n>>> [STAGE 4 DONE | {(time.time()-t_start)/60:.1f}m] NLU++ 5-Fold Pooled 2xD: {json.dumps(st4_out['pooled'])}", flush=True)

    print(f"\n=== ALL CAPACITY CONTROLS COMPLETE in {(time.time()-t_start)/60:.1f} minutes ===", flush=True)


if __name__ == "__main__":
    main()
