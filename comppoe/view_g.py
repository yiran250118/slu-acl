"""View G: Slots-First Autoregressive JSON Parser with Lazy Prefix-Constrained Decoding."""
from __future__ import annotations

import gc
import inspect
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from peft import LoraConfig, get_peft_model
import torch
import torch.nn.functional as F
from transformers import get_cosine_schedule_with_warmup, set_seed

from comppoe.constrained_decode import repair_failed_predictions
from comppoe.data import (
    RequestRotation,
    SchemaRoleBalance,
    build_occurrence_acceptance_map,
    compute_slu_metrics,
    factorized_slots_first_target,
    format_slots_first_prompt,
    make_context_role_aux,
    parse_factorized,
)
from comppoe.view_d import (
    LORA_TARGET_MODULES,
    _disable_activation_checkpointing,
    init_and_reset_cuda_peaks,
    load_base_causal_lm,
    load_tokenizer,
)


# ---------------------------------------------------------------------------
# Dataset Construction, Length-Grouped Batching, and Sparse LM-Head Loss
# ---------------------------------------------------------------------------

def build_view_g_items(
    train_rows: Sequence[Dict[str, Any]],
    schema: Dict[str, Any],
    tokenizer: Any,
    augment: bool = True,
    include_intent_list: bool = False,
    allow_empty_intents: bool = False,
    max_length: int = 1024,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build primary Slots-First JSON items with attached auxiliaries sharing the primary token denominator."""
    eos = tokenizer.eos_token
    intent_list = sorted(schema["intents"]) if include_intent_list else None
    rotation = RequestRotation(train_rows) if augment else None
    balancer = SchemaRoleBalance(schema) if augment else None
    occ_map = build_occurrence_acceptance_map(train_rows, tokenizer, fraction=0.25) if augment else {}

    primary_items: List[Dict[str, Any]] = []
    stats = {"primary_orig": 0, "primary_rot": 0, "role_aux": 0, "occ_acc": 0, "max_seq_len": 0}

    def encode_pair(prompt_str: str, target_str: str, apply_balance: bool) -> Dict[str, Any]:
        prefix_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        enc_ans = tokenizer(target_str + eos, add_special_tokens=False, return_offsets_mapping=True)
        ans_ids = enc_ans["input_ids"]
        full_ids = prefix_ids + ans_ids
        if len(full_ids) > max_length:
            raise ValueError(f"View G training example ({len(full_ids)} tokens) exceeds max_length={max_length}")
        labels = [-100] * len(prefix_ids) + ans_ids
        if apply_balance and balancer is not None:
            w_ans = balancer.weights(target_str, enc_ans["offset_mapping"])
            weights = [0.0] * len(prefix_ids) + w_ans
        else:
            weights = [0.0] * len(prefix_ids) + [1.0] * len(ans_ids)
        stats["max_seq_len"] = max(stats["max_seq_len"], len(full_ids))
        return {"input_ids": full_ids, "labels": labels, "weights": weights, "length": len(full_ids)}

    for idx, row in enumerate(train_rows):
        uid = str(row["id"])
        p0 = format_slots_first_prompt(tokenizer, row["tokens"], intent_list=intent_list)
        a0 = factorized_slots_first_target(row)
        if idx == 0:
            chk, err = parse_factorized(a0, row["tokens"], schema, allow_empty_intents=allow_empty_intents)
            if err is not None or set(chk["intents"]) != set(row["intents"]) or sorted(chk["slots"]) != sorted(
                [[int(a), int(b), str(k)] for a, b, k in row["slots"]]
            ):
                raise AssertionError(f"Slots-First JSON bijection check failed on row {uid}: {err}")
        item0 = encode_pair(p0, a0, apply_balance=True)
        item0["aux"] = []
        if uid in occ_map:
            acc_p, acc_a = occ_map[uid]
            item0["aux"].append(encode_pair(acc_p, acc_a, apply_balance=False))
            stats["occ_acc"] += 1
        primary_items.append(item0)
        stats["primary_orig"] += 1

        if rotation is not None:
            view1 = rotation.rotate(row)
            p1 = format_slots_first_prompt(tokenizer, view1["tokens"], intent_list=intent_list)
            a1 = factorized_slots_first_target(view1)
            item1 = encode_pair(p1, a1, apply_balance=True)
            item1["aux"] = []
            aux = make_context_role_aux(uid, view1, schema, tokenizer, fraction=0.25)
            if aux is not None:
                item1["aux"].append(encode_pair(aux[0], aux[1], apply_balance=False))
                stats["role_aux"] += 1
            primary_items.append(item1)
            stats["primary_rot"] += 1

    return primary_items, stats


def _make_grouped_steps_g(
    items: Sequence[Dict[str, Any]],
    micro_bs: int,
    accum: int,
    seed: int,
    worst_case_first: bool = False,
) -> List[List[List[int]]]:
    rng = random.Random(seed)
    indices = list(range(len(items)))
    rng.shuffle(indices)
    mega = micro_bs * accum * 24
    microbatches: List[List[int]] = []
    for start in range(0, len(indices), mega):
        chunk = sorted(indices[start:start + mega], key=lambda idx: items[idx]["length"], reverse=True)
        for m in range(0, len(chunk), micro_bs):
            microbatches.append(chunk[m:m + micro_bs])
    rng.shuffle(microbatches)
    steps = [microbatches[s:s + accum] for s in range(0, len(microbatches), accum)]
    if worst_case_first and len(steps) > 1:
        max_idx = max(
            range(len(steps)),
            key=lambda idx: max(items[i]["length"] * len(mb) for mb in steps[idx] for i in mb),
        )
        steps[0], steps[max_idx] = steps[max_idx], steps[0]
    return steps


def _split_item_dicts(
    batch_items: Sequence[Dict[str, Any]],
    max_padded_tokens: int,
) -> List[List[Dict[str, Any]]]:
    if not batch_items:
        return []
    max_len = ((max(it["length"] for it in batch_items) + 7) // 8) * 8
    safe_bs = max(1, max_padded_tokens // max(1, max_len))
    if len(batch_items) <= safe_bs:
        return [list(batch_items)]
    return [list(batch_items[s:s + safe_bs]) for s in range(0, len(batch_items), safe_bs)]


def collate_view_g(batch_items: Sequence[Dict[str, Any]], pad_token_id: int) -> Dict[str, torch.Tensor]:
    max_len = ((max(it["length"] for it in batch_items) + 7) // 8) * 8
    bsz = len(batch_items)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    weights = torch.zeros((bsz, max_len), dtype=torch.float32)
    for row_idx, item in enumerate(batch_items):
        L = item["length"]
        input_ids[row_idx, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[row_idx, :L] = 1
        labels[row_idx, :L] = torch.tensor(item["labels"], dtype=torch.long)
        weights[row_idx, :L] = torch.tensor(item["weights"], dtype=torch.float32)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "weights": weights,
    }


def sparse_weighted_sft_loss(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    chunk_tokens: int = 512,
) -> Tuple[torch.Tensor, float]:
    """Compute cross-entropy only on target tokens in chunks to avoid full-vocab logit materialization."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    ).last_hidden_state[:, :-1, :]
    shift_y = labels[:, 1:]
    shift_w = weights[:, 1:]
    mask = shift_y.ne(-100)
    if not mask.any():
        return hidden.sum() * 0.0, 0.0
    sel_h = hidden[mask]
    sel_y = shift_y[mask]
    sel_w = shift_w[mask].to(torch.float32)
    weighted_sum = sel_h.new_zeros((), dtype=torch.float32)
    for start in range(0, sel_h.size(0), chunk_tokens):
        logits = base.lm_head(sel_h[start:start + chunk_tokens]).float()
        ce = F.cross_entropy(logits, sel_y[start:start + chunk_tokens], reduction="none")
        weighted_sum = weighted_sum + (ce * sel_w[start:start + chunk_tokens]).sum()
    return weighted_sum, float(sel_w.sum().detach().item())


# ---------------------------------------------------------------------------
# Batched Greedy Decoding + Lazy Prefix-Constrained Fallback
# ---------------------------------------------------------------------------

@torch.inference_mode()
def generate_view_g(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Dict[str, Any]],
    schema: Dict[str, Any],
    device: torch.device,
    batch_size: int = 48,
    max_prompt_tokens_per_batch: int = 12288,
    max_new_tokens: int = 384,
    include_intent_list: bool = False,
    allow_empty_intents: bool = False,
    intent_only: bool = False,
    use_constrained_fallback: bool = True,
    adapter_name: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Run View G two-step inference: batched greedy decoding + lazy source-lattice fallback."""
    if adapter_name is not None and hasattr(model, "set_adapter"):
        model.set_adapter(adapter_name)
    model.eval()
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    prev_model_cache = getattr(model.config, "use_cache", True)
    prev_base_cache = getattr(base.config, "use_cache", True)
    model.config.use_cache = True
    base.config.use_cache = True
    supports_logits_to_keep = "logits_to_keep" in inspect.signature(base.forward).parameters

    intent_list = sorted(schema["intents"]) if include_intent_list else None
    pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id
    encoded = [
        (
            idx,
            row["id"],
            list(row["tokens"]),
            tokenizer.encode(
                format_slots_first_prompt(tokenizer, row["tokens"], intent_list=intent_list),
                add_special_tokens=False,
            ),
        )
        for idx, row in enumerate(rows)
    ]
    encoded.sort(key=lambda x: len(x[3]), reverse=True)
    raw_records: List[Optional[Dict[str, Any]]] = [None] * len(rows)

    cursor = 0
    while cursor < len(encoded):
        rem = min(batch_size, len(encoded) - cursor)
        max_prompt = len(encoded[cursor][3])
        step_bs = min(rem, max(1, max_prompt_tokens_per_batch // max(1, max_prompt)))
        chunk = encoded[cursor:cursor + step_bs]
        cursor += step_bs

        in_ids = torch.full((len(chunk), max_prompt), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(chunk), max_prompt), dtype=torch.long, device=device)
        max_words = 1
        for bi, (_, _, toks, pids) in enumerate(chunk):
            L = len(pids)
            max_words = max(max_words, len(toks))
            in_ids[bi, max_prompt - L:] = torch.tensor(pids, dtype=torch.long, device=device)
            attn[bi, max_prompt - L:] = 1

        chunk_max_new = (
            min(max_new_tokens, 128)
            if intent_only
            else min(max_new_tokens, max(96, 64 + 16 * max_words))
        )
        gen_kwargs: Dict[str, Any] = {
            "input_ids": in_ids,
            "attention_mask": attn,
            "max_new_tokens": chunk_max_new,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
            "use_cache": True,
        }
        if supports_logits_to_keep:
            gen_kwargs["logits_to_keep"] = 1

        gen = model.generate(**gen_kwargs)
        for bi, (orig_idx, uid, tokens, _) in enumerate(chunk):
            new_toks = gen[bi, max_prompt:].detach().cpu().tolist()
            ended = eos_id in new_toks
            if ended:
                new_toks = new_toks[:new_toks.index(eos_id)]
            raw_text = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
            pred, err = parse_factorized(raw_text, tokens, schema, allow_empty_intents=allow_empty_intents)
            raw_records[orig_idx] = {
                "id": uid,
                "tokens": tokens,
                "raw": raw_text,
                "ended": ended,
                "prediction": pred,
                "error": err,
                "repaired": False,
            }
        del gen, in_ids, attn

    records: List[Dict[str, Any]] = [r for r in raw_records if r is not None]
    repair_stats: Dict[str, Any] = {
        "num_total": len(records),
        "num_failed_unconstrained": sum(1 for r in records if r.get("error")),
        "num_repaired": 0,
        "valid_rate_pct": round(
            100.0 * sum(1 for r in records if not r.get("error")) / max(1, len(records)), 2
        ),
        "repair_seconds": 0.0,
    }

    if intent_only:
        allowed = set(schema["intents"])
        fixed = 0
        for rec in records:
            if rec.get("error"):
                try:
                    val = json.loads(rec["raw"])
                    if isinstance(val, dict) and isinstance(val.get("intents"), list):
                        clean_intents = sorted({x for x in val["intents"] if isinstance(x, str) and x in allowed})
                        if clean_intents or allow_empty_intents:
                            rec["prediction"] = {"intents": clean_intents, "slots": []}
                            rec["error"] = None
                            rec["repaired"] = True
                            fixed += 1
                except Exception:
                    pass
        if use_constrained_fallback and any(r.get("error") for r in records):
            records, sub_stats = repair_failed_predictions(
                model,
                tokenizer,
                records,
                schema,
                device=device,
                intent_list=intent_list,
                allow_empty_intents=allow_empty_intents,
                max_new_tokens=max_new_tokens,
            )
            fixed += sub_stats["num_repaired"]
            repair_stats["repair_seconds"] = sub_stats["repair_seconds"]
        repair_stats["num_repaired"] = fixed
        repair_stats["valid_rate_pct"] = round(
            100.0 * sum(1 for r in records if not r.get("error")) / max(1, len(records)), 2
        )
    elif use_constrained_fallback:
        records, repair_stats = repair_failed_predictions(
            model,
            tokenizer,
            records,
            schema,
            device=device,
            intent_list=intent_list,
            allow_empty_intents=allow_empty_intents,
            max_new_tokens=max_new_tokens,
        )

    model.config.use_cache = prev_model_cache
    base.config.use_cache = prev_base_cache

    by_id = {
        rec["id"]: {
            "id": rec["id"],
            "intents": rec["prediction"]["intents"],
            "slots": rec["prediction"]["slots"],
            "raw": rec["raw"],
            "error": rec["error"],
            "repaired": rec.get("repaired", False),
        }
        for rec in records
    }
    return by_id, repair_stats


# ---------------------------------------------------------------------------
# View G Training & Checkpoint Persistence
# ---------------------------------------------------------------------------

def save_view_g_checkpoint(
    out_dir: Path | str,
    peft_model: Any,
    schema: Dict[str, Any],
    manifest: Dict[str, Any],
    adapter_name: str = "default",
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lora_dir = out / "lora_g"
    peft_model.save_pretrained(str(lora_dir), selected_adapters=[adapter_name])
    sub = lora_dir / adapter_name
    if adapter_name != "default" and sub.exists():
        for f in sub.iterdir():
            f.replace(lora_dir / f.name)
        sub.rmdir()
    (out / "schema.json").write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "train_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def train_view_g(
    model_name_or_path: str,
    train_rows: Sequence[Dict[str, Any]],
    dev_rows: Optional[Sequence[Dict[str, Any]]],
    schema: Dict[str, Any],
    output_dir: Path | str,
    device: torch.device,
    cache_dir: Optional[str] = None,
    seed: int = 42,
    epochs: int = 1,
    max_steps: Optional[int] = None,
    lr: Optional[float] = None,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    global_batch_size: Optional[int] = None,
    micro_batch_size: int = 8,
    max_tokens_per_microbatch: int = 1850,
    augment: bool = False,
    include_intent_list: bool = False,
    allow_empty_intents: bool = False,
    gradient_checkpointing: bool = False,
    log_every: int = 50,
) -> Dict[str, Any]:
    """Train View G (LoRA-G Slots-First JSON parser) in bfloat16."""
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = init_and_reset_cuda_peaks(device)

    tokenizer = load_tokenizer(model_name_or_path, cache_dir=cache_dir)
    items, data_stats = build_view_g_items(
        train_rows,
        schema,
        tokenizer,
        augment=augment,
        include_intent_list=include_intent_list,
        allow_empty_intents=allow_empty_intents,
    )

    base = load_base_causal_lm(
        model_name_or_path,
        cache_dir=cache_dir,
        gradient_checkpointing=gradient_checkpointing,
    )
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=LORA_TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base, lora_cfg).to(device)

    resolved_lr = lr if lr is not None else (1e-4 if augment else 2e-4)
    resolved_gbs = global_batch_size if global_batch_size is not None else (48 if augment else 32)
    accum = max(1, resolved_gbs // micro_batch_size)
    ep_steps = [
        _make_grouped_steps_g(items, micro_batch_size, accum, seed + ep, worst_case_first=(ep == 0))
        for ep in range(epochs)
    ]
    total_steps = sum(len(s) for s in ep_steps)
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)

    use_fused = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=resolved_lr,
        weight_decay=0.01,
        fused=use_fused,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, math.ceil(0.05 * total_steps)), total_steps)

    amp_enabled = device.type == "cuda"
    t0 = time.time()
    gstep = 0

    for ep in range(epochs):
        peft_model.train()
        base.config.use_cache = False
        peft_model.config.use_cache = False
        running_loss = 0.0
        running_steps = 0
        for step_mbs in ep_steps[ep]:
            if max_steps is not None and gstep >= max_steps:
                break
            gstep += 1
            optimizer.zero_grad(set_to_none=True)
            primary_mass = max(1.0, sum(sum(items[i]["weights"][1:]) for mb in step_mbs for i in mb))
            step_loss_val = 0.0
            step_aux_items: List[Dict[str, Any]] = []

            for mb in step_mbs:
                mb_items = [items[i] for i in mb]
                for it in mb_items:
                    if it.get("aux"):
                        step_aux_items.extend(it["aux"])
                for sub_chunk in _split_item_dicts(mb_items, max_tokens_per_microbatch):
                    batch = collate_view_g(sub_chunk, tokenizer.pad_token_id)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        w_sum, _ = sparse_weighted_sft_loss(
                            peft_model,
                            batch["input_ids"].to(device, non_blocking=True),
                            batch["attention_mask"].to(device, non_blocking=True),
                            batch["labels"].to(device, non_blocking=True),
                            batch["weights"].to(device, non_blocking=True),
                        )
                        loss = w_sum / float(primary_mass)
                    loss.backward()
                    step_loss_val += float(loss.detach().item())
                    del batch, w_sum, loss

            if step_aux_items:
                step_aux_items.sort(key=lambda x: x["length"], reverse=True)
                for a_start in range(0, len(step_aux_items), micro_batch_size):
                    a_raw = step_aux_items[a_start:a_start + micro_batch_size]
                    for sub_aux in _split_item_dicts(a_raw, max_tokens_per_microbatch):
                        a_batch = collate_view_g(sub_aux, tokenizer.pad_token_id)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                            a_w_sum, _ = sparse_weighted_sft_loss(
                                peft_model,
                                a_batch["input_ids"].to(device, non_blocking=True),
                                a_batch["attention_mask"].to(device, non_blocking=True),
                                a_batch["labels"].to(device, non_blocking=True),
                                a_batch["weights"].to(device, non_blocking=True),
                            )
                            a_loss = a_w_sum / float(primary_mass)
                        a_loss.backward()
                        step_loss_val += float(a_loss.detach().item())
                        del a_batch, a_w_sum, a_loss

            torch.nn.utils.clip_grad_norm_([p for p in peft_model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            running_loss += step_loss_val
            running_steps += 1
            if gstep <= 2 or gstep % log_every == 0 or gstep == total_steps:
                vram = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
                print(
                    f"[View G | ep {ep + 1}/{epochs} | step {gstep}/{total_steps} | "
                    f"{time.time() - t0:.1f}s | peak VRAM {vram:.2f} GiB] loss={running_loss / running_steps:.4f}",
                    flush=True,
                )
                running_loss = 0.0
                running_steps = 0
        if max_steps is not None and gstep >= max_steps:
            break

    trainable_lora_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    train_peak_vram = round(
        (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0, 3
    )

    # Free optimizer & scheduler states BEFORE running post-training Dev generation to prevent late-stage OOM
    del optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dev_metrics = None
    dev_repair = None
    if dev_rows:
        if gradient_checkpointing:
            _disable_activation_checkpointing(base)
        dev_preds, dev_repair = generate_view_g(
            peft_model,
            tokenizer,
            dev_rows,
            schema,
            device=device,
            include_intent_list=include_intent_list,
            allow_empty_intents=allow_empty_intents,
            use_constrained_fallback=(max_steps is None),
        )
        dev_metrics = compute_slu_metrics(dev_rows, dev_preds)
        del dev_preds
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[View G | Dev] {dev_metrics} repair={dev_repair}", flush=True)

    eval_peak_vram = round(
        (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0, 3
    )
    manifest = {
        "view": "view_g",
        "model": model_name_or_path,
        "seed": seed,
        "epochs": epochs,
        "global_steps": gstep,
        "lr": resolved_lr,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "global_batch_size": resolved_gbs,
        "augment": augment,
        "data_stats": data_stats,
        "include_intent_list": include_intent_list,
        "allow_empty_intents": allow_empty_intents,
        "trainable_lora_params": trainable_lora_params,
        "train_peak_vram_gib": train_peak_vram,
        "peak_vram_gib": max(train_peak_vram, eval_peak_vram),
        "elapsed_seconds": round(time.time() - t0, 2),
        "dev": dev_metrics,
        "dev_repair": dev_repair,
    }
    save_view_g_checkpoint(output_dir, peft_model, schema, manifest)

    del peft_model, base
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return manifest
