# CompPoE: Complementary Output Factorizations on a Single Frozen LLM for Joint Multi-Intent Spoken Language Understanding

Official PyTorch implementation, sealed **ACL 2026 (Machine Learning for NLP)** manuscript, and saved evaluation summaries for **CompPoE** (*Complementary Output Factorizations on a Single Frozen LLM for Joint Multi-Intent Spoken Language Understanding*).

## Overview

When pretrained weights and LoRA parameter budgets are held fixed on a single frozen 7B–8B LLM (`17.9 GiB` inference memory), pairing two isolated rank-16 output factorizations yields substantial error diversity ($\kappa = 0.45$–$0.66$) without the generative degradation observed in shared adapters:

1. **View D (`comppoe/view_d.py`) — Two-Read Echo BIO-CRF Tagger (`LoRA-D`, `r=16`):**
   Recovers bidirectional context via Two-Read Echo repetition without unmasking pretrained causal attention, pairing linear intent logits (independent Bernoulli) and a BIO-masked linear-chain CRF trained under **Exact Joint Negative Log-Likelihood** (zero augmentation).
2. **View G (`comppoe/view_g.py`, `comppoe/constrained_decode.py`) — Slots-First Lazy-Constrained JSON Parser (`LoRA-G`, `r=16`):**
   Generates canonical left-to-right `{"slots": [[text, occ, entity, role], ...], "intents": [...]}` outputs with fast batched greedy decoding, invoking a byte-level prefix automaton (`ExactSourceLatticeProcessor`) only on malformed outputs (1.2% MixSNIPS, 2.9% NLU++, 9.7–11.0% MixATIS) to guarantee a 1-to-1 bijection between canonical slot serializations and legal BIO sequences.
3. **Disagreement-Gated Margin PoE & Optional Blind Subset Verification (`comppoe/poe_fusion.py`, `comppoe/pipeline.py`):**
   - Exits at zero extra cost on agreements ($u_D = u_G$).
   - On disagreements, parameter-free equal-weight **Margin PoE** selects $u_D \iff \Delta_D > \Delta_G$.
   - **Proposition 1:** Candidate-normalized linear pooling is *mathematically identical* to equal-weight Margin PoE (`0.00%` discrepancy), whereas unnormalized linear pooling matches confidence-based selection under an explicit margin-separation bound (`587/587 = 100.0%` when satisfied; `669/672 = 99.6%` across sharp-margin $\Delta{\ge}4$ disputes; `94–100%` across all Llama disputes).
   - Under phrasing shift, optional blind exact-$|I_D|$ consensus verification (or `4.3–4.6×` faster `Prefix-KV`) recovers premature-stopping omissions while minimizing worst-case shift regret (`0.39 pp`) over evaluated fixed policies.

## Headline Results (Unified BIO-CRF, Zero Augmentation)

| Benchmark | Backbone | View D | View G | Margin PoE (w/o Ver.) | CompPoE (Full) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **NLU++ 5-Fold CV** ($n{=}3{,}077$, OA) | Llama-3.1-8B | 65.06 | 69.87 | **72.60** (+2.73) | 72.18 |
| **NLU++ 5-Fold CV** ($n{=}3{,}077$, OA) | Qwen2.5-7B | 65.49 | 68.70 | **71.37** (+2.67) | 71.21 |
| **MixSNIPS Test** ($n{=}2{,}199$, OA) | Llama-3.1-8B | 82.99 | 84.04 | **86.49** (+2.45) | 86.31 |
| **MixSNIPS Test** ($n{=}2{,}199$, OA) | Qwen2.5-7B | 83.77 | 83.67 | **86.72** (+2.95) | 86.54 |
| **BlendSNIPS ZO** ($n{=}1{,}796$, IA) | Llama / Qwen | 89.09 / 90.81 | 89.81 / 89.70 | 91.98 / 92.59 | **92.65 / 93.71** |
| **BlendATIS $K{=}3$** ($n{=}185$, IA) | Llama / Qwen | 68.11 / **69.73** | 53.51 / 52.43 | 58.38 / 61.08 | **72.43** / 67.03 |

### Capacity-Matched Homogeneous vs. Heterogeneous Controls (`Llama-3.1-8B`, 83.9M LoRA)

| Benchmark / Split | $2\times$View D | $2\times$View G | Isolated `D+G` | $\kappa\downarrow$ (`D+G` vs. Homog.) | Exact McNemar (`D+G` vs. $2\times$D / $2\times$G) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NLU++ 5-Fold OOF** ($n{=}3{,}077$, OA) | -- | 71.24 | **72.60** | **.530** vs. .766 | -- / `186:144`, **$p=0.0239$** (5/5 folds) |
| **MixSNIPS Dev** ($n{=}2{,}198$, OA) | 84.03 | 84.44 | **86.03** | **.651** vs. .765 / .768 | **$p=8.1{\times}10^{-7}$** / **$p=1.7{\times}10^{-3}$** |
| **MixSNIPS Test** ($n{=}2{,}199$, OA) | 84.49 | 85.68 | **86.54** (PoE) | **.566** vs. .693 / .737 | **$p=1.4{\times}10^{-6}$** / `77:58` ($p=0.121$) |
| **MixSNIPS Unseen** ($n{=}333$, OA) | 84.38 | 84.08 | **85.59** | .633 vs. .624 / .686 | `9:5` ($p=0.424$) / `13:8` ($p=0.383$) |
| **BlendSNIPS All** ($n{=}2{,}615$, IA) | 92.24 | 92.54 | **94.26** (Full) | **.478** vs. .669 / .698 | **$p=1.3{\times}10^{-6}$** / **$p=1.1{\times}10^{-5}$** |
| **BlendSNIPS ZO** ($n{=}1{,}796$, IA) | 89.92 | 90.03 | **92.59** (Full) | -- | **$p=5.3{\times}10^{-6}$** / **$p=4.7{\times}10^{-6}$** |
| **MixATIS Test / BlendATIS All** | 50.72 / 73.69 | 59.54 / 71.38 | **59.90 / 76.98** | **.655** vs. .896 / .861 | Beats `Shared r=32` (`57.13` Test) |

## Repository Structure

```text
.
├── comppoe/
│   ├── data.py                         # Loaders, canonical Slots-First JSON <-> BIO bijection, metrics
│   ├── view_d.py                       # Two-Read Echo BIO-CRF tagger & Exact Joint NLL trainer
│   ├── view_g.py                       # Slots-First JSON parser & sparse LM-head trainer
│   ├── constrained_decode.py           # Lazy byte-level prefix automaton (T1/T2 tables)
│   ├── poe_fusion.py                   # Margin PoE, Linear Pooling, Self-Conf, Dev-Cal, McNemar
│   └── pipeline.py                     # Single-frozen-LLM dual-adapter inference engine
├── datasets/                           # MixATIS, MixSNIPS, NLU++, Unseen 2-Clause, BlendX
├── scripts/
│   ├── run_comppoe.py                  # Unified train & evaluate CLI
│   ├── run_capacity_controls.py        # Full 5-fold NLU++ 2xG and MixSNIPS 2xG/2xD capacity controls
│   ├── verify_end_to_end.py            # Fast single-GPU end-to-end verification
│   └── analyze_comppoe_mechanisms.py   # Zero-GPU Prop. 1 & error-gain decomposition verifier
├── results/                            # Saved BIO-CRF summaries, Prop. 1 audit & full_capacity_controls/
├── paper/
│   ├── main.tex / appendix.tex / references.bib
│   ├── acl.sty / acl_natbib.bst / build.py
│   ├── acl-draft.pdf                   # Compiled 15-page PDF (8 main + Lim/Eth/Refs/App.)
│   ├── acl-draft-overleaf.zip          # Self-contained Overleaf upload package
│   └── figures/                        # Vector PDFs + figure generation scripts
└── requirements.txt
```

## Installation & Quick Reproduction

```bash
pip install -r requirements.txt

# 1. Verify exact error-gain decomposition and Proposition 1 saturation audit (CPU-only)
python scripts/analyze_comppoe_mechanisms.py

# 2. Rebuild ACL PDF & Overleaf ZIP (enforces <= 8 main pages, 0 overfull hboxes)
cd paper && python build.py --offline

# 3. Train & evaluate CompPoE (single bfloat16 GPU, e.g. A100-40GB; pass --grad-ckpt for 24GB)
python scripts/run_comppoe.py \
  --dataset mixsnips \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --head-type crf \
  --seed 42 \
  --output-dir outputs/mixsnips_llama_crf_s42

# 4. NLU++ 5-fold cross-validation
for FOLD in 0 1 2 3 4; do
  python scripts/run_comppoe.py \
    --dataset nlupp \
    --nlupp-fold ${FOLD} \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --head-type crf \
    --seed 42 \
    --output-dir outputs/nlupp_llama_fold${FOLD}
done

# 5. Capacity-matched homogeneous controls (NLU++ 5-fold 2xG + MixSNIPS 2xG/2xD)
python scripts/run_capacity_controls.py --model unsloth/Meta-Llama-3.1-8B-Instruct
```
