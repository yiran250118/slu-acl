"""Single-Frozen-LLM Dual-Adapter CompPoE Pipeline (LoRA-D + LoRA-G + Margin PoE)."""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, Optional, Sequence, Tuple

from peft import PeftModel
import torch

from comppoe.poe_fusion import (
    build_cross_score_records,
    evaluate_fusion_records,
    fit_dev_temperature_ratios,
)
from comppoe.view_d import (
    build_and_load_view_d_heads,
    init_and_reset_cuda_peaks,
    load_base_causal_lm,
    load_tokenizer,
    predict_view_d,
)
from comppoe.view_g import generate_view_g


class SingleBackboneCompPoE:
    """Single frozen CausalLM hosting isolated rank-16 LoRA-D and LoRA-G adapters."""

    def __init__(
        self,
        model_name_or_path: str,
        view_d_dir: Path | str,
        view_g_dir: Path | str,
        schema: Dict[str, Any],
        device: torch.device,
        cache_dir: Optional[str] = None,
        schema_intent_bridge: bool = True,
        include_intent_list_g: bool = False,
        allow_empty_intents: bool = False,
    ):
        self.model_name_or_path = model_name_or_path
        self.view_d_dir = Path(view_d_dir)
        self.view_g_dir = Path(view_g_dir)
        self.schema = schema
        self.schema_intent_bridge = schema_intent_bridge
        self.include_intent_list_g = include_intent_list_g
        self.allow_empty_intents = allow_empty_intents
        self.head_type = "crf"
        self.single_read = False
        manifest_path = self.view_d_dir / "train_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.head_type = str(manifest.get("head_type", "context"))
            self.single_read = bool(manifest.get("single_read", False))
            if "schema_intent_bridge" in manifest:
                self.schema_intent_bridge = bool(manifest["schema_intent_bridge"])
        self.device = init_and_reset_cuda_peaks(device)

        self.tokenizer = load_tokenizer(model_name_or_path, cache_dir=cache_dir)
        base = load_base_causal_lm(
            model_name_or_path,
            cache_dir=cache_dir,
            gradient_checkpointing=False,
            dtype=torch.bfloat16,
        )
        self.heads_d = build_and_load_view_d_heads(
            base,
            self.tokenizer,
            schema,
            device=device,
            heads_path=self.view_d_dir / "context_heads.pt",
            head_type=self.head_type,
        )

        peft_model = PeftModel.from_pretrained(
            base,
            str(self.view_d_dir / "lora_d"),
            adapter_name="view_d",
            is_trainable=False,
        )
        peft_model.load_adapter(
            str(self.view_g_dir / "lora_g"),
            adapter_name="view_g",
            is_trainable=False,
        )
        self.model = peft_model.to(device)
        self.model.eval()
        self.heads_d.eval()

    def measure_adapter_switch_ms(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        self.model.set_adapter("view_g")
        self.model.set_adapter("view_d")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return round(500.0 * (time.perf_counter() - t0), 3)

    def evaluate_splits(
        self,
        splits: Dict[str, Tuple[Sequence[Dict[str, Any]], bool]],
        output_dir: Optional[Path | str] = None,
        batch_size_d: int = 32,
        batch_size_g: int = 48,
        batch_size_poe: int = 32,
        verify_subsets: bool = True,
        verify_mode: str = "exact_k",
    ) -> Dict[str, Any]:
        out_path = Path(output_dir) if output_dir is not None else None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)

        raw_records_by_split: Dict[str, Any] = {}
        repair_by_split: Dict[str, Any] = {}

        for split_name, (rows, intent_only) in splits.items():
            vd_preds = predict_view_d(
                self.model,
                self.heads_d,
                self.tokenizer,
                self.schema,
                rows,
                device=self.device,
                batch_size=batch_size_d,
                schema_intent_bridge=self.schema_intent_bridge,
                single_read=self.single_read,
                allow_empty_intents=self.allow_empty_intents,
                adapter_name="view_d",
            )
            vg_preds, repair_stats = generate_view_g(
                self.model,
                self.tokenizer,
                rows,
                self.schema,
                device=self.device,
                batch_size=batch_size_g,
                max_new_tokens=192 if intent_only else 384,
                include_intent_list=self.include_intent_list_g,
                allow_empty_intents=self.allow_empty_intents,
                intent_only=intent_only,
                use_constrained_fallback=True,
                adapter_name="view_g",
            )
            records = build_cross_score_records(
                rows,
                vd_preds,
                vg_preds,
                model_g=self.model,
                tokenizer_g=self.tokenizer,
                schema=self.schema,
                device=self.device,
                intent_only=intent_only,
                include_intent_list=self.include_intent_list_g,
                batch_size=batch_size_poe,
                view_g_adapter_name="view_g",
                crf_d=getattr(self.heads_d, "crf", None),
                verify_subsets=verify_subsets,
                verify_mode=verify_mode,
            )
            raw_records_by_split[split_name] = records
            repair_by_split[split_name] = repair_stats
            del vd_preds, vg_preds
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            if out_path is not None:
                (out_path / f"{split_name}_cross_scores.json").write_text(
                    json.dumps(records, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )

        dev_alphas = (
            fit_dev_temperature_ratios(raw_records_by_split["dev"])
            if "dev" in raw_records_by_split
            else (1.0, 1.0)
        )

        split_summaries: Dict[str, Any] = {}
        for split_name, (rows, intent_only) in splits.items():
            audit = evaluate_fusion_records(
                rows,
                raw_records_by_split[split_name],
                intent_only=intent_only,
                dev_calibrated_alphas=dev_alphas,
            )
            audit["lazy_constrained_repair"] = repair_by_split[split_name]
            split_summaries[split_name] = audit
            print(
                f"[CompPoE | {split_name}] ViewD={audit['metrics']['ViewD']} | "
                f"ViewG={audit['metrics']['ViewG']} | CompPoE={audit['metrics']['CompPoE']} | "
                f"CompPoE-Verify={audit['metrics']['CompPoE_Verify']} | "
                f"kappa={audit['kappa']} | repair={repair_by_split[split_name]['num_repaired']}/"
                f"{repair_by_split[split_name]['num_failed_unconstrained']}",
                flush=True,
            )

        peak_vram = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024 ** 3), 3)
            if self.device.type == "cuda"
            else 0.0
        )
        full_summary = {
            "model": self.model_name_or_path,
            "dev_calibrated_alphas": list(dev_alphas),
            "adapter_switch_ms": self.measure_adapter_switch_ms(),
            "peak_vram_gib": peak_vram,
            "splits": split_summaries,
        }
        if out_path is not None:
            (out_path / "comppoe_summary.json").write_text(
                json.dumps(full_summary, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return full_summary
