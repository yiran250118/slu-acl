# CompPoE: Complementary-Paradigm Product-of-Experts on a Single Frozen LLM for Compositional Multi-Intent SLU

Official PyTorch implementation of **CompPoE** (*Complementary-Paradigm Product-of-Experts on a Single Frozen LLM for Compositional Multi-Intent SLU*).

## Overview

Multi-intent Spoken Language Understanding (SLU) jointly detects an utterance's active intent set $I \subseteq \mathcal{I}$ and word-level BIO slot tags $S = (t_1, \dots, t_N) \in \mathcal{S}^N$. Rather than training two separate backbones or a single shared multi-task adapter, **CompPoE** freezes a single decoder-only LLM (`meta-llama/Llama-3.1-8B-Instruct` or `Qwen/Qwen2.5-7B-Instruct`) in `bfloat16` and attaches two isolated rank-16 LoRA adapters (`1.04%` trainable parameters combined):

1. **View D (`comppoe/view_d.py`) — Two-Read Echo Parallel Tagger (`LoRA-D` + `<1M` Head):**
   Preserves causal masking via two-read input presentation, pairing a minimal 2-linear-layer + exact BIO linear-chain CRF head (`--head-type crf`, default) or pure 2-linear head (`--head-type linear`) trained with **Exact Joint Negative Log-Likelihood** ($\mathcal{L}_D = -\ell_D(S^\star\mid x) - \ell_D(I^\star\mid x)$, zero augmentation). An optional context-factorized head (`--head-type context`) is also included for reproducing open-domain multi-word span experiments.
2. **View G (`comppoe/view_g.py`, `comppoe/constrained_decode.py`) — Slots-First Constrained JSON Parser (`LoRA-G`):**
   Generates canonical left-to-right `{"slots": [[text, occ, entity, role], ...], "intents": [...]}` frames using **two-step lazy byte-level prefix-constrained decoding** (`ExactSourceLatticeProcessor` with pre-indexed 1-byte $T_1$ and 2-byte $T_2$ token tables, plus `ExactKSourceLatticeState` for Oracle-$K$ diagnostics), guaranteeing `100%` valid spans and a 1-to-1 bijection between canonical slot JSON and legal BIO sequences at `<1%` latency overhead.
3. **Cross-Paradigm Verification & Disagreement-Gated Margin PoE (`comppoe/poe_fusion.py`, `comppoe/pipeline.py`):**
   Exits at zero extra cost whenever both views agree ($u_D = u_G$). On strict subset disputes ($I_G \subsetneq I_D$, the structural signature of autoregressive premature stopping), blind subset consensus verification runs either constrained exact-$|I_D|$ decoding (`--verify-mode exact_k`, default) or $4.3$--$4.6\times$ faster shared-prefix KV-cached exact-label scoring (`--verify-mode prefix_kv`), accepting $I_D$ iff both independent factorizations reach exact set consensus. On all remaining disagreements, each view cross-scores the competing candidate in the shared bijective space and equal-weight within-view margin Product-of-Experts selects $\hat{u}$:
   $$\hat{u} = u_D \iff \underbrace{\ell_D(u_D \mid x) - \ell_D(u_G \mid x)}_{\Delta_D} > \underbrace{\ell_G(u_G \mid x) - \ell_G(u_D \mid x)}_{\Delta_G}.$$

---

## Repository Structure

```text
.
├── comppoe/
│   ├── __init__.py
│   ├── data.py                 # Benchmark loaders, Slots-First JSON <-> BIO bijection, augmentations, metrics
│   ├── view_d.py               # Two-Read Echo Parallel Tagger (LoRA-D, ContextHeads, BIO Viterbi, trainer)
│   ├── view_g.py               # Slots-First JSON Parser (LoRA-G, sparse LM-head SFT trainer, batched generator)
│   ├── constrained_decode.py   # Two-step lazy byte-level prefix-constrained source-lattice decoder (T1, T2)
│   ├── poe_fusion.py           # Disagreement-Gated Margin PoE cross-scoring, fusion baselines, McNemar tests
│   └── pipeline.py             # Single-frozen-LLM dual-adapter inference & multi-split evaluation engine
├── datasets/
│   ├── MixATIS_clean/          # Standard MixATIS train / dev / test splits (.json.gz)
│   ├── MixSNIPS_clean/         # Standard MixSNIPS train / dev / test splits (.json.gz)
│   ├── blind_data/             # Unseen 2-Clause holdouts & BlendX OOD splits (.jsonl)
│   └── NLUpp/                  # Natural multi-intent NLU++ (Banking + Hotels, 20 official folds -> 5-fold CV)
├── scripts/
│   ├── run_comppoe.py          # Unified CLI for training View D, View G, and evaluating CompPoE
│   └── verify_end_to_end.py    # End-to-end GPU verification across all datasets and core modules
└── requirements.txt
```

---

## Installation

Requires Python 3.10+ and a CUDA GPU supporting `bfloat16` (e.g., `NVIDIA A100-40GB`):

```bash
pip install -r requirements.txt
```

---

## Quick Verification (Single GPU)

To verify dataset integrity, 1-to-1 JSON-to-BIO bijection across all four benchmark regimes, View D training, View G training, byte-level prefix-constrained decoding, and single-backbone dual-adapter Margin PoE fusion end-to-end in ~2 minutes:

```bash
python scripts/verify_end_to_end.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --output-dir outputs/e2e_verify
```

---

## Training and Evaluation

### 1. Standard & Compositional OOD Benchmarks (`MixATIS` / `MixSNIPS`)

`scripts/run_comppoe.py` trains `LoRA-D` (View D) and `LoRA-G` (View G) and automatically evaluates single-backbone **CompPoE** across official **Dev**, **Test**, **Unseen 2-Clause**, and **BlendX OOD** (including Zero-Overlap and $K$-intent breakdowns):

```bash
# MixATIS (Default: Unaugmented 0x, Minimal Linear+CRF + Exact Joint NLL)
python scripts/run_comppoe.py \
  --dataset mixatis \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --head-type crf \
  --seed 42 \
  --output-dir outputs/mixatis_llama_0x_crf_s42

# MixSNIPS (Default: Unaugmented 0x, Minimal Linear+CRF or 2-Layer Linear)
python scripts/run_comppoe.py \
  --dataset mixsnips \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --head-type linear \
  --seed 42 \
  --output-dir outputs/mixsnips_llama_0x_linear_s42

# MixSNIPS (Optional In-Split Augmented Training with Context-Factorized Head)
python scripts/run_comppoe.py \
  --dataset mixsnips \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --head-type context \
  --loss-mode scaled \
  --augment \
  --seed 42 \
  --output-dir outputs/mixsnips_llama_ctx_aug_s42
```

> **Memory & Speed Note:** On `NVIDIA A100-40GB`, gradient checkpointing is disabled by default (`~28–31 GiB` peak training VRAM, `~5×` faster). Pass `--grad-ckpt` on smaller GPUs (`24 GiB`).

### 2. Natural Multi-Intent Dialogue (`NLU++` 5-Fold Cross-Validation)

```bash
for FOLD in 0 1 2 3 4; do
  python scripts/run_comppoe.py \
    --dataset nlupp \
    --nlupp-fold ${FOLD} \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --seed 42 \
    --output-dir outputs/nlupp_llama_fold${FOLD}
done
```

### 3. Standalone Evaluation from Saved Adapters

Both adapters load simultaneously onto a single frozen `bfloat16` LLM (`~17.9 GiB` peak VRAM on `Llama-3.1-8B`):

```bash
python scripts/run_comppoe.py \
  --stage evaluate \
  --dataset mixsnips \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --view-d-dir outputs/mixsnips_llama_s42/view_d \
  --view-g-dir outputs/mixsnips_llama_s42/view_g \
  --output-dir outputs/mixsnips_llama_s42
```

Evaluation writes per-utterance cross-view scores (`<split>_cross_scores.json`) and complete metrics, fusion rule comparisons (`ViewD`, `ViewG`, `RerankG`, `SelfConf`, `LinearMoE`, `DevCalPoE`, `CompPoE`, `CompPoE_Verify`), verification diagnostics, $\lambda$-sensitivity sweeps, Cohen's $\kappa$, and exact two-sided McNemar $p$-values (`comppoe_summary.json`).
