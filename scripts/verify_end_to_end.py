#!/usr/bin/env python3
"""End-to-end GPU verification suite for CompPoE across all datasets and core modules."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch
from transformers import LogitsProcessorList

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from comppoe.constrained_decode import ExactSourceLatticeProcessor
from comppoe.data import (
    factorized_slots_first_target,
    format_slots_first_prompt,
    load_benchmark_splits,
    load_nlupp_fold,
    parse_factorized,
    spans_to_bio,
)
from comppoe.pipeline import SingleBackboneCompPoE
from comppoe.view_d import train_view_d
from comppoe.view_g import train_view_g


def verify_datasets_and_bijection(datasets_root: Path) -> dict:
    print("[1/5] Verifying all 4 dataset regimes & 1-to-1 Slots-First JSON <-> BIO bijection...", flush=True)
    stats = {}
    for ds_name in ("mixatis", "mixsnips"):
        train_rows, eval_splits, schema = load_benchmark_splits(datasets_root, ds_name)
        checked = 0
        for row in train_rows:
            js = factorized_slots_first_target(row)
            parsed, err = parse_factorized(js, row["tokens"], schema, allow_empty_intents=False)
            assert err is None, f"{ds_name} train {row['id']} bijection error: {err}"
            assert set(parsed["intents"]) == set(row["intents"])
            assert spans_to_bio(len(row["tokens"]), parsed["slots"]) == spans_to_bio(len(row["tokens"]), row["slots"])
            checked += 1

        eval_rows = [r for _, (rows, io) in eval_splits.items() if not io for r in rows]
        full_gold_schema = {
            "intents": sorted(set(schema["intents"]) | {k for r in eval_rows for k in r["intents"]}),
            "slot_types": sorted(set(schema["slot_types"]) | {s[2] for r in eval_rows for s in r["slots"]}),
        }
        for row in eval_rows:
            js = factorized_slots_first_target(row)
            parsed, err = parse_factorized(js, row["tokens"], full_gold_schema, allow_empty_intents=False)
            assert err is None, f"{ds_name} eval {row['id']} bijection error: {err}"
            assert set(parsed["intents"]) == set(row["intents"])
            assert spans_to_bio(len(row["tokens"]), parsed["slots"]) == spans_to_bio(len(row["tokens"]), row["slots"])
            checked += 1

        stats[ds_name] = {
            "train": len(train_rows),
            "splits": {k: len(v[0]) for k, v in eval_splits.items()},
            "train_intents": len(schema["intents"]),
            "train_slot_types": len(schema["slot_types"]),
            "bijection_checked": checked,
        }

    nlupp_total = 0
    nlupp_checked = 0
    all_nlupp_rows = []
    for fold_idx in range(5):
        _, ev, _ = load_nlupp_fold(datasets_root, fold_idx)
        all_nlupp_rows.extend(ev[f"fold{fold_idx}"][0])
    nlupp_gold_schema = {
        "intents": sorted({k for r in all_nlupp_rows for k in r["intents"]}),
        "slot_types": sorted({s[2] for r in all_nlupp_rows for s in r["slots"]}),
    }
    for fold_idx in range(5):
        tr, ev, sc = load_nlupp_fold(datasets_root, fold_idx)
        for row in tr[:300]:
            js = factorized_slots_first_target(row)
            parsed, err = parse_factorized(js, row["tokens"], sc, allow_empty_intents=True)
            assert err is None, f"NLU++ train {row['id']} bijection error: {err}"
        fold_rows = ev[f"fold{fold_idx}"][0]
        nlupp_total += len(fold_rows)
        for row in fold_rows:
            js = factorized_slots_first_target(row)
            parsed, err = parse_factorized(js, row["tokens"], nlupp_gold_schema, allow_empty_intents=True)
            assert err is None, f"NLU++ eval {row['id']} bijection error: {err}"
            assert set(parsed["intents"]) == set(row["intents"])
            assert spans_to_bio(len(row["tokens"]), parsed["slots"]) == spans_to_bio(len(row["tokens"]), row["slots"])
            nlupp_checked += 1
    assert nlupp_total == 3077, f"Expected 3077 NLU++ rows, got {nlupp_total}"
    stats["nlupp_5fold"] = {"total_oof_rows": nlupp_total, "bijection_checked": nlupp_checked}
    print("  -> Dataset & bijection verification PASSED:", json.dumps(stats), flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CompPoE end-to-end on CUDA GPU")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--datasets-root", type=Path, default=REPO_ROOT / "datasets")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "e2e_verify")
    parser.add_argument("--train-subset", type=int, default=192)
    parser.add_argument("--train-steps", type=int, default=8)
    parser.add_argument("--eval-subset", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA GPU is required for end-to-end verification"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    gpu_name = torch.cuda.get_device_name(device)
    print(f"=== CompPoE End-to-End GPU Verification on {gpu_name} ===", flush=True)

    # Step 1: Datasets & Bijection
    ds_stats = verify_datasets_and_bijection(args.datasets_root)

    train_rows, eval_splits, schema = load_benchmark_splits(args.datasets_root, "mixatis")
    sub_train = train_rows[:args.train_subset]
    sub_dev = eval_splits["dev"][0][:args.eval_subset]
    sub_splits = {k: (rows[:args.eval_subset], io) for k, (rows, io) in eval_splits.items()}

    vd_dir = args.output_dir / "view_d"
    vg_dir = args.output_dir / "view_g"
    eval_dir = args.output_dir / "comppoe_eval"

    # Step 2: View D Training & Checkpoint Save
    print(f"\n[2/5] Training View D (Two-Read Echo + LoRA-D + ContextHeads) for {args.train_steps} steps...", flush=True)
    vd_manifest = train_view_d(
        model_name_or_path=args.model,
        train_rows=sub_train,
        dev_rows=sub_dev[:16],
        schema=schema,
        output_dir=vd_dir,
        device=device,
        cache_dir=args.cache_dir,
        seed=42,
        epochs=1,
        max_steps=args.train_steps,
        global_batch_size=24,
        micro_batch_size=4,
        augment=True,
        log_every=2,
    )
    assert (vd_dir / "lora_d" / "adapter_config.json").exists()
    assert (vd_dir / "context_heads.pt").exists()
    assert vd_manifest["trainable_head_params"] < 1_000_000, "View D heads must be <1M parameters"

    # Step 3: View G Training & Checkpoint Save
    print(f"\n[3/5] Training View G (Slots-First JSON + LoRA-G) for {args.train_steps} steps...", flush=True)
    vg_manifest = train_view_g(
        model_name_or_path=args.model,
        train_rows=sub_train,
        dev_rows=sub_dev[:16],
        schema=schema,
        output_dir=vg_dir,
        device=device,
        cache_dir=args.cache_dir,
        seed=42,
        epochs=1,
        max_steps=args.train_steps,
        global_batch_size=16,
        micro_batch_size=4,
        augment=True,
        log_every=2,
    )
    assert (vg_dir / "lora_g" / "adapter_config.json").exists()

    # Step 4 & 5: Single-Backbone Dual-Adapter Loading, Forced Lattice Decode Check, & Margin PoE
    print("\n[4/5] Loading Single-Frozen-LLM Dual-LoRA Pipeline & verifying ExactSourceLatticeProcessor...", flush=True)
    pipeline = SingleBackboneCompPoE(
        model_name_or_path=args.model,
        view_d_dir=vd_dir,
        view_g_dir=vg_dir,
        schema=schema,
        device=device,
        cache_dir=args.cache_dir,
    )

    # Explicitly test byte-level prefix-constrained decoding on repeated-mention query ("list airports in la and list la")
    pipeline.model.set_adapter("view_g")
    probe_tokens = ["list", "airports", "in", "la", "and", "list", "la"]
    prompt_ids = pipeline.tokenizer.encode(
        format_slots_first_prompt(pipeline.tokenizer, probe_tokens), add_special_tokens=False
    )
    in_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    processor = ExactSourceLatticeProcessor(pipeline.tokenizer, probe_tokens, schema, prompt_len=len(prompt_ids))
    with torch.inference_mode():
        gen = pipeline.model.generate(
            input_ids=in_ids,
            attention_mask=torch.ones_like(in_ids),
            max_new_tokens=160,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=pipeline.tokenizer.pad_token_id,
            eos_token_id=pipeline.tokenizer.eos_token_id,
            logits_processor=LogitsProcessorList([processor]),
            use_cache=True,
        )
    out_ids = gen[0, len(prompt_ids):].detach().cpu().tolist()
    if pipeline.tokenizer.eos_token_id in out_ids:
        out_ids = out_ids[:out_ids.index(pipeline.tokenizer.eos_token_id)]
    constrained_raw = pipeline.tokenizer.decode(out_ids, skip_special_tokens=True).strip()
    parsed_probe, probe_err = parse_factorized(constrained_raw, probe_tokens, schema)
    assert probe_err is None, f"Constrained decoder produced invalid output: {probe_err} | raw={constrained_raw}"
    print(f"  -> Forced prefix-constrained output on repeated mention query: {constrained_raw}", flush=True)

    print("\n[5/5] Evaluating Disagreement-Gated Margin PoE across Dev / Test / Unseen 2-Clause / BlendX OOD...", flush=True)
    eval_summary = pipeline.evaluate_splits(sub_splits, output_dir=eval_dir, batch_size_d=16, batch_size_g=16, batch_size_poe=16)

    for sp_name, sp_res in eval_summary["splits"].items():
        assert sp_res["lazy_constrained_repair"]["valid_rate_pct"] == 100.0, f"{sp_name} valid rate < 100%"

    del pipeline
    torch.cuda.empty_cache()

    # Step 6: Worst-Case 100th-Percentile Sequence Length & Late-Stage Transition Anti-OOM Stress Test
    print("\n[6/6] Running 100th-percentile sequence-length & post-training eval anti-OOM stress test (NLU++ 62 intents + longest utterances)...", flush=True)
    nlupp_tr, nlupp_ev, nlupp_schema = load_nlupp_fold(args.datasets_root, 0)
    longest_nlupp_tr = sorted(nlupp_tr, key=lambda r: len(r["tokens"]), reverse=True)[:48]
    longest_nlupp_ev = sorted(nlupp_ev["fold0"][0], key=lambda r: len(r["tokens"]), reverse=True)[:24]

    stress_dir = args.output_dir / "stress_oom_guard"
    stress_vd = train_view_d(
        model_name_or_path=args.model,
        train_rows=longest_nlupp_tr,
        dev_rows=longest_nlupp_ev,
        schema=nlupp_schema,
        output_dir=stress_dir / "view_d",
        device=device,
        cache_dir=args.cache_dir,
        seed=42,
        epochs=1,
        max_steps=2,
        global_batch_size=48,
        micro_batch_size=6,
        augment=False,
        allow_empty_intents=True,
        log_every=1,
    )
    stress_vg = train_view_g(
        model_name_or_path=args.model,
        train_rows=longest_nlupp_tr,
        dev_rows=longest_nlupp_ev,
        schema=nlupp_schema,
        output_dir=stress_dir / "view_g",
        device=device,
        cache_dir=args.cache_dir,
        seed=42,
        epochs=1,
        max_steps=2,
        global_batch_size=32,
        micro_batch_size=4,
        augment=False,
        allow_empty_intents=True,
        log_every=1,
    )
    print(
        f"  -> Worst-case anti-OOM stress PASSED! Peak VRAM: View D={stress_vd['peak_vram_gib']} GiB, "
        f"View G={stress_vg['peak_vram_gib']} GiB (on 40 GiB A100)",
        flush=True,
    )

    report = {
        "status": "PASSED",
        "gpu": gpu_name,
        "model": args.model,
        "total_seconds": round(time.time() - t0, 2),
        "dataset_checks": ds_stats,
        "view_d_train": {
            "trainable_lora_params": vd_manifest["trainable_lora_params"],
            "trainable_head_params": vd_manifest["trainable_head_params"],
            "peak_vram_gib": vd_manifest["peak_vram_gib"],
        },
        "view_g_train": {
            "trainable_lora_params": vg_manifest["trainable_lora_params"],
            "peak_vram_gib": vg_manifest["peak_vram_gib"],
        },
        "worst_case_oom_stress_nlupp_62intents": {
            "max_train_words": max(len(r["tokens"]) for r in longest_nlupp_tr),
            "view_d_peak_vram_gib": stress_vd["peak_vram_gib"],
            "view_g_peak_vram_gib": stress_vg["peak_vram_gib"],
        },
        "constrained_probe_output": constrained_raw,
        "constrained_probe_parsed": parsed_probe,
        "dual_adapter_inference": {
            "adapter_switch_ms": eval_summary["adapter_switch_ms"],
            "peak_vram_gib": eval_summary["peak_vram_gib"],
            "splits": {
                k: {
                    "metrics": v["metrics"],
                    "dispute_rate_pct": v["dispute_rate_pct"],
                    "valid_rate_pct": v["lazy_constrained_repair"]["valid_rate_pct"],
                }
                for k, v in eval_summary["splits"].items()
            },
        },
    }
    report_path = args.output_dir / "verification_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== ALL 6 VERIFICATION STAGES PASSED in {report['total_seconds']}s ===", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
