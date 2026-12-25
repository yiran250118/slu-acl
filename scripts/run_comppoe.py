#!/usr/bin/env python3
"""Unified CLI for training View D, training View G, and evaluating CompPoE."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from comppoe.data import load_benchmark_splits, load_nlupp_fold
from comppoe.pipeline import SingleBackboneCompPoE
from comppoe.view_d import train_view_d
from comppoe.view_g import train_view_g


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CompPoE: Complementary-Paradigm Product-of-Experts for Multi-Intent SLU")
    p.add_argument("--stage", choices=["all", "train-view-d", "train-view-g", "evaluate"], default="all")
    p.add_argument("--dataset", choices=["mixatis", "mixsnips", "nlupp"], default="mixatis")
    p.add_argument("--nlupp-fold", type=int, default=0, help="Fold index 0..4 when --dataset nlupp")
    p.add_argument("--datasets-root", type=Path, default=REPO_ROOT / "datasets")
    p.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--cache-dir", type=str, default=None, help="Optional HuggingFace cache directory")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--view-d-dir", type=Path, default=None, help="Override View D checkpoint directory for evaluation")
    p.add_argument("--view-g-dir", type=Path, default=None, help="Override View G checkpoint directory for evaluation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    p.add_argument("--head-type", choices=["factored_crf", "crf", "linear", "context"], default="crf",
                   help="View D classification head: factored-energy BIO-CRF, minimal linear+BIO-CRF, 2-layer linear, or context head")
    p.add_argument("--loss-mode", choices=["exact_nll", "scaled"], default="exact_nll",
                   help="View D objective: Exact Joint NLL (default) or legacy word-scaled BCE")
    p.add_argument("--single-read", action="store_true", help="Single-read causal ablation for View D (no input repetition)")
    p.add_argument("--augment", action="store_true", help="Enable optional in-split training augmentations (default: unaugmented 0x)")
    p.add_argument("--no-augment", action="store_true", help="Keep unaugmented 0x training (default; retained for compatibility)")
    p.add_argument("--no-intent-bridge", action="store_true", help="Omit rotated Possible intents bridge in View D")
    p.add_argument("--view-g-intent-list", action="store_true", help="Append rotated Possible intents to View G prompt")
    p.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing (use on <32GB GPUs; disabled by default on A100-40GB for ~5x speedup)")

    p.add_argument("--epochs-d", type=int, default=None, help="View D epochs (defaults: 2 MixATIS/MixSNIPS 0x, 1 augmented, 3 NLU++)")
    p.add_argument("--epochs-g", type=int, default=None, help="View G epochs (defaults: 2 MixATIS 0x, 1 MixSNIPS/augmented, 3 NLU++)")
    p.add_argument("--max-steps-d", type=int, default=None)
    p.add_argument("--max-steps-g", type=int, default=None)
    p.add_argument("--micro-bs-d", type=int, default=8)
    p.add_argument("--micro-bs-g", type=int, default=8)
    p.add_argument("--verify-mode", choices=["exact_k", "prefix_kv"], default="exact_k",
                   help="Subset consensus verification mode: exact_k (Eq. 5 constrained decode) or prefix_kv (4.3x faster shared KV-cache prefix scoring)")
    p.add_argument("--eval-limit", type=int, default=None, help="Optional row cap per split for quick checks")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)

    is_nlupp = args.dataset == "nlupp"
    if is_nlupp:
        train_rows, eval_splits, schema = load_nlupp_fold(args.datasets_root, args.nlupp_fold)
        default_ep_d, default_ep_g = 3, 3
        augment = False
        allow_empty_intents = True
        dev_rows = None
    else:
        train_rows, eval_splits, schema = load_benchmark_splits(args.datasets_root, args.dataset)
        augment = bool(args.augment and not args.no_augment)
        default_ep_d = 1 if augment else 2
        default_ep_g = 1 if augment else (2 if args.dataset == "mixatis" else 1)
        allow_empty_intents = False
        dev_rows = eval_splits["dev"][0]

    if args.eval_limit is not None:
        eval_splits = {k: (rows[:args.eval_limit], io) for k, (rows, io) in eval_splits.items()}
        if dev_rows is not None:
            dev_rows = dev_rows[:args.eval_limit]

    epochs_d = args.epochs_d if args.epochs_d is not None else default_ep_d
    epochs_g = args.epochs_g if args.epochs_g is not None else default_ep_g

    vd_dir = args.view_d_dir or (args.output_dir / "view_d")
    vg_dir = args.view_g_dir or (args.output_dir / "view_g")
    eval_dir = args.output_dir / "comppoe_eval"

    if args.stage in ("all", "train-view-d"):
        train_view_d(
            model_name_or_path=args.model,
            train_rows=train_rows,
            dev_rows=dev_rows,
            schema=schema,
            output_dir=vd_dir,
            device=device,
            cache_dir=args.cache_dir,
            seed=args.seed,
            epochs=epochs_d,
            max_steps=args.max_steps_d,
            micro_batch_size=args.micro_bs_d,
            head_type=args.head_type,
            loss_mode=args.loss_mode,
            single_read=args.single_read,
            augment=augment,
            schema_intent_bridge=not args.no_intent_bridge,
            allow_empty_intents=allow_empty_intents,
            gradient_checkpointing=args.grad_ckpt,
        )

    if args.stage in ("all", "train-view-g"):
        train_view_g(
            model_name_or_path=args.model,
            train_rows=train_rows,
            dev_rows=dev_rows,
            schema=schema,
            output_dir=vg_dir,
            device=device,
            cache_dir=args.cache_dir,
            seed=args.seed,
            epochs=epochs_g,
            max_steps=args.max_steps_g,
            micro_batch_size=args.micro_bs_g,
            augment=augment,
            include_intent_list=args.view_g_intent_list,
            allow_empty_intents=allow_empty_intents,
            gradient_checkpointing=args.grad_ckpt,
        )

    if args.stage in ("all", "evaluate"):
        pipeline = SingleBackboneCompPoE(
            model_name_or_path=args.model,
            view_d_dir=vd_dir,
            view_g_dir=vg_dir,
            schema=schema,
            device=device,
            cache_dir=args.cache_dir,
            schema_intent_bridge=not args.no_intent_bridge,
            include_intent_list_g=args.view_g_intent_list,
            allow_empty_intents=allow_empty_intents,
        )
        summary = pipeline.evaluate_splits(eval_splits, output_dir=eval_dir, verify_mode=args.verify_mode)
        print("\n=== CompPoE Evaluation Complete ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
