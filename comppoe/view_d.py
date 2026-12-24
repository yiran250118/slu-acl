"""View D: Two-Read Echo Parallel Tagger with Minimal Linear/CRF or Context Heads (<1M params)."""
from __future__ import annotations

from bisect import bisect_right
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from peft import LoraConfig, PeftModel, get_peft_model
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed
from transformers.trainer_pt_utils import LengthGroupedSampler

from comppoe.data import AmbiguousMentionViews, bio_spans, compute_slu_metrics


LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------------------
# Two-Read Echo Tokenization & Rotated Schema Intent Bridge
# ---------------------------------------------------------------------------

class IntentBridge:
    """Deterministic SHA-256 rotated intent inventory inserted between Read 1 and Read 2."""

    def __init__(self, tokenizer: Any, labels: Sequence[str]):
        def encode(text: str) -> List[int]:
            return tokenizer.encode(text, add_special_tokens=False)

        words = [
            re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).replace("_", " ").lower().split()
            for name in labels
        ]
        if words and all(len(parts) > 1 and parts[0] == words[0][0] for parts in words):
            words = [parts[1:] for parts in words]
        names = [encode(" " + " ".join(parts)) for parts in words]
        prefix, separator = encode("\nPossible intents:"), encode(";")
        self.rotations: List[Tuple[List[int], List[int]]] = []
        for rotation in range(len(names)):
            tokens = list(prefix)
            positions = [0] * len(names)
            for offset in range(len(names)):
                label_idx = (rotation + offset) % len(names)
                if offset:
                    tokens.extend(separator)
                tokens.extend(names[label_idx])
                positions[label_idx] = len(tokens) - 1
            self.rotations.append((tokens, positions))

    def insert(self, item: Dict[str, Any], words: Sequence[str], max_length: int) -> Dict[str, Any]:
        digest = hashlib.sha256(" ".join(words).encode("utf-8")).digest()
        tokens, positions = self.rotations[int.from_bytes(digest[:8], "big") % len(self.rotations)]
        start = item["first_positions"][-1] + 1
        width = len(tokens)
        if len(item["input_ids"]) + width > max_length:
            raise ValueError(f"Sequence with intent bridge ({len(item['input_ids']) + width}) exceeds max_length={max_length}")
        for key, filler in (("input_ids", tokens), ("attention_mask", [1] * width), ("token_type_ids", [0] * width)):
            if key in item:
                item[key][start:start] = filler
        item["second_positions"] = [pos + width for pos in item["second_positions"]]
        item["schema_intent_positions"] = [start + pos for pos in positions]
        return item


def aligned_read_positions(
    reads: Tuple[Sequence[str], Sequence[str]],
    read_starts: Sequence[int],
    offsets: Sequence[Tuple[int, int]],
) -> List[List[int]]:
    starts: List[int] = []
    ends: List[int] = []
    for words, cursor in zip(reads, read_starts):
        for word in words:
            starts.append(cursor)
            ends.append(cursor + len(word))
            cursor += len(word) + 1
    positions = [-1] * len(starts)
    for token_index, (left, right) in enumerate(offsets):
        word = bisect_right(ends, left)
        while word < len(starts) and starts[word] < right:
            positions[word] = token_index
            word += 1
    if -1 in positions:
        raise ValueError("Failed to align every whitespace word to its final overlapping subword token")
    split = len(reads[0])
    return [positions[:split], positions[split:]]


def encode_single_read_utterance(
    tokens: Sequence[str],
    tokenizer: Any,
    max_length: int = 1024,
) -> Dict[str, Any]:
    """Single-read causal ablation encoding (no input repetition)."""
    text = " ".join(tokens)
    prefix = "Read the utterance and identify its intents and word-level slots.\nUtterance: "
    full = prefix + text
    encoded = tokenizer(full, add_special_tokens=True, return_offsets_mapping=True)
    offsets = encoded.pop("offset_mapping")
    positions = aligned_read_positions((tokens, tokens), [len(prefix), len(prefix)], offsets)
    if len(encoded["input_ids"]) > max_length:
        raise ValueError(f"Utterance subword length ({len(encoded['input_ids'])}) exceeds max_length={max_length}")
    return {
        **encoded,
        "first_positions": positions[0],
        "second_positions": positions[1],
    }


def encode_two_read_utterance(
    tokens: Sequence[str],
    tokenizer: Any,
    max_length: int = 1024,
    intent_bridge: Optional[IntentBridge] = None,
) -> Dict[str, Any]:
    text = " ".join(tokens)
    prefix = "Read the utterance and identify its intents and word-level slots.\nUtterance: "
    middle = "\nRead the same utterance again:\n"
    full = prefix + text + middle + text
    encoded = tokenizer(full, add_special_tokens=True, return_offsets_mapping=True)
    offsets = encoded.pop("offset_mapping")
    starts = [len(prefix), len(prefix) + len(text) + len(middle)]
    positions = aligned_read_positions((tokens, tokens), starts, offsets)
    if len(encoded["input_ids"]) > max_length:
        raise ValueError(f"Utterance subword length ({len(encoded['input_ids'])}) exceeds max_length={max_length}")
    item: Dict[str, Any] = {
        **encoded,
        "first_positions": positions[0],
        "second_positions": positions[1],
    }
    return intent_bridge.insert(item, tokens, max_length) if intent_bridge is not None else item


class TagExamples(torch.utils.data.Dataset):
    """Dataset of Two-Read Echo encoded utterances with BIO and multi-label intent targets."""

    def __init__(
        self,
        rows: Sequence[Dict[str, Any]],
        tokenizer: Any,
        schema: Dict[str, Any],
        max_length: int = 1024,
        schema_intent_bridge: bool = True,
        single_read: bool = False,
        augment: bool = False,
    ):
        sorted_intents = sorted(schema["intents"])
        sorted_types = sorted(schema["slot_types"])
        type_to_idx = {t: i for i, t in enumerate(sorted_types)}
        intent_bridge = IntentBridge(tokenizer, sorted_intents) if (schema_intent_bridge and not single_read) else None

        active_rows: List[Dict[str, Any]] = []
        self.augment_stats: Optional[Dict[str, Any]] = None
        if augment:
            amb = AmbiguousMentionViews(rows)
            for row in rows:
                active_rows.append(row)
                active_rows.append(amb.view(row))
            self.augment_stats = amb.stats()
        else:
            active_rows = list(rows)

        self.items: List[Dict[str, Any]] = []
        for row in active_rows:
            if single_read:
                item = encode_single_read_utterance(row["tokens"], tokenizer, max_length=max_length)
            else:
                item = encode_two_read_utterance(
                    row["tokens"], tokenizer, max_length=max_length, intent_bridge=intent_bridge
                )
            labels = [0] * len(row["tokens"])
            for a, b, k in row.get("slots", []):
                a_i, b_i, k_s = int(a), int(b), str(k)
                if k_s in type_to_idx:
                    t = type_to_idx[k_s]
                    labels[a_i] = 1 + 2 * t
                    for pos in range(a_i + 1, b_i):
                        labels[pos] = 2 + 2 * t
            row_intents = set(row.get("intents", []))
            item["labels"] = labels
            item["intent_targets"] = [float(k in row_intents) for k in sorted_intents]
            self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


class TagCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, items: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_seq = max(len(x["input_ids"]) for x in items)
        max_words = max(len(x["labels"]) for x in items)
        batch = {
            "input_ids": torch.tensor(
                [x["input_ids"] + [self.pad_token_id] * (max_seq - len(x["input_ids"])) for x in items],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                [x["attention_mask"] + [0] * (max_seq - len(x["attention_mask"])) for x in items],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                [x["labels"] + [-100] * (max_words - len(x["labels"])) for x in items],
                dtype=torch.long,
            ),
            "first_positions": torch.tensor(
                [x["first_positions"] + [0] * (max_words - len(x["first_positions"])) for x in items],
                dtype=torch.long,
            ),
            "second_positions": torch.tensor(
                [x["second_positions"] + [0] * (max_words - len(x["second_positions"])) for x in items],
                dtype=torch.long,
            ),
            "intent_targets": torch.tensor([x["intent_targets"] for x in items], dtype=torch.float32),
        }
        if "schema_intent_positions" in items[0]:
            batch["schema_intent_positions"] = torch.tensor(
                [x["schema_intent_positions"] for x in items], dtype=torch.long
            )
        return batch


# ---------------------------------------------------------------------------
# Minimal Linear / Exact BIO Linear-Chain CRF Heads & Optional Context Heads
# ---------------------------------------------------------------------------

class ExactBIOLinearCRF(nn.Module):
    """Exact BIO-constrained linear-chain CRF over states: 0=O, 1+2k=B-k, 2+2k=I-k."""

    NEG_INF = -1e4

    def __init__(self, num_slot_types: int):
        super().__init__()
        self.num_slot_types = int(num_slot_types)
        self.num_tags = 1 + 2 * self.num_slot_types
        self.start_transitions = nn.Parameter(torch.zeros(self.num_tags))
        self.end_transitions = nn.Parameter(torch.zeros(self.num_tags))
        self.transitions = nn.Parameter(torch.zeros(self.num_tags, self.num_tags))

        start_legal = torch.ones(self.num_tags, dtype=torch.bool)
        for k in range(self.num_slot_types):
            start_legal[2 + 2 * k] = False

        trans_legal = torch.zeros(self.num_tags, self.num_tags, dtype=torch.bool)
        trans_legal[:, 0] = True
        for k in range(self.num_slot_types):
            b_idx, i_idx = 1 + 2 * k, 2 + 2 * k
            trans_legal[:, b_idx] = True
            trans_legal[b_idx, i_idx] = True
            trans_legal[i_idx, i_idx] = True

        self.register_buffer("start_legal", start_legal)
        self.register_buffer("trans_legal", trans_legal)

    def _masked_params(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        neg = self.start_transitions.new_tensor(self.NEG_INF, dtype=torch.float32)
        st = torch.where(self.start_legal, self.start_transitions.float(), neg)
        tr = torch.where(self.trans_legal, self.transitions.float(), neg)
        return st, tr, self.end_transitions.float()

    def log_partition(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        em = emissions.float()
        st, tr, et = self._masked_params()
        _, seq_len, _ = em.shape
        alpha = em[:, 0, :] + st.unsqueeze(0)
        for t in range(1, seq_len):
            scores = alpha.unsqueeze(2) + tr.unsqueeze(0) + em[:, t, :].unsqueeze(1)
            next_alpha = torch.logsumexp(scores, dim=1)
            alpha = torch.where(mask[:, t].unsqueeze(1), next_alpha, alpha)
        return torch.logsumexp(alpha + et.unsqueeze(0), dim=1)

    def sequence_score(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        em = emissions.float()
        st, tr, et = self._masked_params()
        bsz, seq_len, _ = em.shape
        safe_tags = tags.clamp_min(0)
        b_idx = torch.arange(bsz, device=em.device)
        score = st[safe_tags[:, 0]] + em[b_idx, 0, safe_tags[:, 0]]
        for t in range(1, seq_len):
            step = tr[safe_tags[:, t - 1], safe_tags[:, t]] + em[b_idx, t, safe_tags[:, t]]
            score = score + step * mask[:, t].float()
        last_pos = mask.long().sum(dim=1).clamp_min(1) - 1
        return score + et[safe_tags[b_idx, last_pos]]

    def log_prob(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.sequence_score(emissions, tags, mask) - self.log_partition(emissions, mask)

    @torch.no_grad()
    def viterbi_decode(self, emissions: torch.Tensor, length: int, slot_types: Sequence[str]) -> List[str]:
        if length == 0:
            return []
        em = emissions[:length].detach().float().cpu()
        st, tr, et = [x.detach().float().cpu() for x in self._masked_params()]
        prev = em[0] + st
        back: List[torch.Tensor] = []
        for t in range(1, length):
            best_prev, argmax_prev = (prev.unsqueeze(1) + tr).max(dim=0)
            prev = best_prev + em[t]
            back.append(argmax_prev)
        state = int((prev + et).argmax().item())
        path = [state]
        for bp in reversed(back):
            state = int(bp[state].item())
            path.append(state)
        return ["O" if s == 0 else ("B-" if s % 2 else "I-") + slot_types[(s - 1) // 2] for s in reversed(path)]


class VanillaLinearHeads(nn.Module):
    """Minimal 2-linear-layer View D head: linear BIO emissions + mean-pooled linear multi-intent."""

    head_type = "linear"

    def __init__(self, hidden: int, num_types: int, num_intents: int):
        super().__init__()
        self.slot_proj = nn.Linear(hidden, 1 + 2 * num_types)
        self.intent_proj = nn.Linear(hidden, num_intents)

    def forward(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        whole: torch.Tensor,
        word_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        del first, whole
        emissions = F.log_softmax(self.slot_proj(second.float()), dim=-1)
        pooled = (second.float() * word_mask[..., None].float()).sum(dim=1) / word_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
        return emissions, self.intent_proj(pooled), None


class FactoredCRFHeads(nn.Module):
    """Minimal factored-energy BIO linear-chain CRF View D head (<0.25M-0.63M params):
      - Boundary O/B/I unary potentials from [h1; h2] (Read-1 / Read-2 contrast)
      - Shared B/I slot-type unary potentials from h2
      - Exact BIO-constrained linear-chain CRF global normalization
      - Independent Bernoulli multi-intent classifier from mean-pooled h2
    """

    head_type = "factored_crf"

    def __init__(self, hidden: int, num_types: int, num_intents: int):
        super().__init__()
        self.boundary = nn.Linear(2 * hidden, 3)
        self.slot_type = nn.Linear(hidden, num_types)
        self.crf = ExactBIOLinearCRF(num_types)
        self.intent_proj = nn.Linear(hidden, num_intents)

    def forward(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        whole: torch.Tensor,
        word_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        del whole
        b = self.boundary(torch.cat([first, second], dim=-1).float())
        q = self.slot_type(second.float())
        entity = torch.stack([b[..., 1:2] + q, b[..., 2:3] + q], dim=-1).flatten(-2)
        emissions = torch.cat([b[..., :1], entity], dim=-1)
        pooled = (second.float() * word_mask[..., None].float()).sum(dim=1) / word_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
        return emissions, self.intent_proj(pooled), None


class SimpleCRFHeads(nn.Module):
    """Minimal 2-linear-layer + exact BIO linear-chain CRF View D head."""

    head_type = "crf"

    def __init__(self, hidden: int, num_types: int, num_intents: int):
        super().__init__()
        self.slot_proj = nn.Linear(hidden, 1 + 2 * num_types)
        self.crf = ExactBIOLinearCRF(num_types)
        self.intent_proj = nn.Linear(hidden, num_intents)

    def forward(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        whole: torch.Tensor,
        word_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        del first, whole
        emissions = self.slot_proj(second.float())
        pooled = (second.float() * word_mask[..., None].float()).sum(dim=1) / word_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
        return emissions, self.intent_proj(pooled), None


def _peer_starts(boundaries: torch.Tensor, valid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    batch, width = boundaries.shape
    pos = torch.arange(width, device=boundaries.device).expand(batch, -1)
    begin = valid & (boundaries == 1)
    anchor = torch.where(valid & (boundaries != 2), pos, -1).cummax(1).values
    starts = torch.where(begin, pos, -1)
    last = starts.cummax(1).values
    left = last.gather(1, (anchor - 1).clamp(min=0))
    left = left.masked_fill(anchor <= 0, -1)
    next_begin = torch.where(begin, pos, width).flip((1,)).cummin(1).values.flip((1,))
    right = torch.cat((next_begin[:, 1:], torch.full_like(next_begin[:, :1], width)), dim=1)
    return left, right


class OrderedRoleContext(nn.Module):
    """Low-rank multi-entity role-order residual (Delta^ord, rank 32)."""

    def __init__(self, hidden: int, num_types: int, rank: int = 32):
        super().__init__()
        self.source = nn.Linear(hidden, rank, bias=False)
        self.target = nn.Linear(hidden, rank, bias=False)
        self.output = nn.Linear(rank, num_types, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, emissions: torch.Tensor, words: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=words.device.type, enabled=False):
            entity = emissions[..., 1:].float().unflatten(-1, (-1, 2))
            mass = entity.logsumexp(-2, keepdim=True)
            with torch.no_grad():
                boundary = torch.cat((emissions[..., :1], mass.squeeze(-2)), dim=-1).argmax(-1)
                earlier, _ = _peer_starts(boundary, valid)
            z = F.layer_norm(words.float(), (words.shape[-1],))
            projected = self.source(z)
            row = torch.arange(z.shape[0], device=z.device)[:, None]
            pos = torch.arange(z.shape[1], device=z.device)[None, :]
            anchor = earlier.clamp_min(0)
            prefix = F.pad(projected.cumsum(1), (0, 0, 1, 0))
            gap = pos - anchor - 1
            between = (prefix[:, :-1] - prefix[row, anchor + 1]) / gap.clamp_min(1)[..., None]
            active = (earlier >= 0) & (gap >= 1) & valid
            source = projected[row, anchor] - between
            bias = self.output(source * self.target(z)) * active[..., None]
            shifted = entity + bias[..., None]
            adjusted = shifted - (shifted.logsumexp(-2, keepdim=True) - mass)
            return torch.cat((emissions[..., :1], adjusted.flatten(-2)), dim=-1)


class TypedAdjacentEmissions(nn.Module):
    """Low-rank adjacent token transition residual (Delta^adj, rank 32)."""

    def __init__(self, hidden: int, num_types: int, rank: int = 32):
        super().__init__()
        self.left = nn.Linear(hidden, rank, bias=False)
        self.right = nn.Linear(hidden, rank, bias=False)
        self.typed_tags = nn.Linear(rank, num_types * 2, bias=False)
        nn.init.zeros_(self.typed_tags.weight)

    def forward(self, base: torch.Tensor, words: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=words.device.type, enabled=False):
            normalized = F.layer_norm(words.float(), (words.shape[-1],))
            pairs = self.left(normalized[:, :-1]) * self.right(normalized[:, 1:])
            valid = mask[:, :-1] & mask[:, 1:]
            adjustment = F.pad(self.typed_tags(pairs) * valid[..., None], (1, 0, 1, 0))
            return F.log_softmax(base.float() + adjustment, dim=-1)


class IntentNameEvidence(nn.Module):
    """Cosine matching between Read-2 word states and mean-centered label-name prototypes."""

    def __init__(self, labels: Sequence[str], tokenizer: Any, embeddings: nn.Embedding):
        super().__init__()
        fields = [
            re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", label).replace("_", " ").lower().split()
            for label in labels
        ]
        if fields and all(len(parts) > 1 and parts[0] == fields[0][0] for parts in fields):
            fields = [parts[1:] for parts in fields]
        with torch.no_grad():
            prototypes = []
            for parts in fields:
                ids = tokenizer.encode(" " + " ".join(parts), add_special_tokens=False)
                prototypes.append(embeddings.weight[ids].float().mean(0))
            vectors = torch.stack(prototypes)
            centered = vectors - vectors.mean(0) if len(prototypes) > 1 else vectors
            self.register_buffer("directions", F.normalize(centered, dim=-1))
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, words: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=words.device.type, enabled=False):
            evidence = F.linear(F.normalize(words.float(), dim=-1), self.directions.float()) * (words.shape[-1] ** 0.5)
            pooled = evidence.masked_fill(~mask[..., None], -torch.inf).logsumexp(dim=1)
            return self.scale * (pooled - mask.sum(1, keepdim=True).clamp_min(1).float().log())


class ContextHeads(nn.Module):
    """Lightweight context-factorized classification heads (<1M parameters) for View D."""

    head_type = "context"

    def __init__(self, hidden: int, num_types: int, num_intents: int, rank: int = 32):
        super().__init__()
        self.gate = nn.Linear(hidden * 2, 1)
        self.boundary = nn.Linear(hidden, 3)
        self.kind = nn.Linear(hidden, num_types)
        self.intent = nn.Linear(hidden, num_intents)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.0)

        self.ordered_role = OrderedRoleContext(hidden, num_types, rank=rank)
        self.typed_adjacent = TypedAdjacentEmissions(hidden, num_types, rank=rank)
        self.schema_intent_query = nn.Parameter(torch.zeros(hidden))
        self.prefix_role_weight = nn.Parameter(torch.zeros(num_types))
        self.intent_names: Optional[IntentNameEvidence] = None

    def attach_intent_names(self, labels: Sequence[str], tokenizer: Any, embeddings: nn.Embedding) -> None:
        self.intent_names = IntentNameEvidence(labels, tokenizer, embeddings)

    def forward(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        whole: torch.Tensor,
        word_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        delta = second - first
        g = torch.sigmoid(self.gate(torch.cat([first, delta], dim=-1)))
        context = first + g * delta

        boundary_logits = self.boundary(context).float()
        role_logits = self.kind(second).float()
        type_mass = role_logits.logsumexp(-1, keepdim=True) - math.log(max(1, role_logits.size(-1)))
        boundary_logits = torch.cat((boundary_logits[..., :1], boundary_logits[..., 1:] + type_mass), dim=-1)

        prefix_logits = self.kind(first).float()
        role_logits = role_logits + self.prefix_role_weight.tanh() * (prefix_logits - role_logits)

        b = boundary_logits.log_softmax(-1)
        q = role_logits.log_softmax(-1)
        entity = torch.stack([b[..., 1, None] + q, b[..., 2, None] + q], dim=-1).flatten(-2)

        intent_logits = self.intent(whole)
        if self.intent_names is not None:
            intent_logits = intent_logits + self.intent_names(second, word_mask)

        emissions = torch.cat([b[..., :1], entity], dim=-1)
        emissions = self.typed_adjacent(emissions, second, word_mask)
        emissions = self.ordered_role(emissions, second, word_mask)
        return emissions, intent_logits, g


def view_d_objective(
    log_probs: torch.Tensor,
    intent_logits: torch.Tensor,
    labels: torch.Tensor,
    intent_targets: torch.Tensor,
    loss_mode: str = "exact_nll",
    crf: Optional[ExactBIOLinearCRF] = None,
) -> torch.Tensor:
    """Exact Joint Negative Log-Likelihood matching Margin PoE (or legacy word-scaled BCE)."""
    valid = labels != -100
    if crf is not None:
        slot_loss = -crf.log_prob(log_probs, labels, valid).sum()
    else:
        slot_loss = F.nll_loss(
            log_probs.reshape(-1, log_probs.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
    if loss_mode == "scaled":
        intent_bce = F.binary_cross_entropy_with_logits(intent_logits.float(), intent_targets.float(), reduction="none").mean(-1)
        return slot_loss + (intent_bce * valid.sum(-1)).sum()
    intent_loss = F.binary_cross_entropy_with_logits(intent_logits.float(), intent_targets.float(), reduction="sum")
    return slot_loss + intent_loss


def bio_viterbi(log_probs: torch.Tensor, slot_types: Sequence[str]) -> List[str]:
    """Exact BIO-constrained Viterbi decoding prohibiting orphan or type-changing I-tags."""
    scores = log_probs.detach().float().cpu().numpy()
    length, num_states = scores.shape
    if length == 0:
        return []
    begin = np.arange(1, num_states, 2)
    inside = begin + 1
    previous = scores[0].copy()
    previous[inside] = -np.inf
    back = np.empty((length - 1, num_states), dtype=np.int32)
    for step, emission in enumerate(scores[1:]):
        best = int(previous.argmax())
        predecessor = back[step]
        predecessor.fill(best)
        predecessor[inside] = begin + (previous[inside] > previous[begin])
        previous = previous[predecessor] + emission
    state = int(previous.argmax())
    path = [state]
    for predecessor in back[::-1]:
        state = int(predecessor[state])
        path.append(state)
    return ["O" if s == 0 else ("B-" if s % 2 else "I-") + slot_types[(s - 1) // 2] for s in reversed(path)]


def _unwrap_transformer(model: Any) -> Any:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model if hasattr(base, "model") else base


def forward_view_d(
    causal_lm: Any,
    heads: nn.Module,
    batch: Dict[str, torch.Tensor],
    loss_mode: str = "exact_nll",
) -> Dict[str, Optional[torch.Tensor]]:
    transformer = _unwrap_transformer(causal_lm)
    hidden = transformer(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
    ).last_hidden_state

    fp, sp = batch["first_positions"], batch["second_positions"]
    labels = batch.get("labels")
    row_idx = torch.arange(len(hidden), device=hidden.device)[:, None]
    first = hidden[row_idx, fp].float()
    second = hidden[row_idx, sp].float()

    word_mask = (labels != -100) if labels is not None else (sp > 0)
    lengths = word_mask.sum(-1).clamp_min(1)
    last_first_pos = fp.gather(1, (lengths - 1)[:, None]).squeeze(1)
    whole = hidden[torch.arange(len(hidden), device=hidden.device), last_first_pos].float()

    log_probs, intent_logits, _ = heads(first, second, whole, word_mask)
    schema_pos = batch.get("schema_intent_positions")
    if schema_pos is not None and hasattr(heads, "schema_intent_query"):
        names = hidden[row_idx, schema_pos].float()
        with torch.amp.autocast(device_type=hidden.device.type, enabled=False):
            intent_logits = intent_logits + F.layer_norm(names, (names.shape[-1],)) @ heads.schema_intent_query.float()

    loss_sum = (
        view_d_objective(
            log_probs,
            intent_logits,
            labels,
            batch["intent_targets"],
            loss_mode=loss_mode,
            crf=getattr(heads, "crf", None),
        )
        if labels is not None and "intent_targets" in batch
        else None
    )
    return {"log_probs": log_probs, "intent_logits": intent_logits, "loss_sum": loss_sum}


# ---------------------------------------------------------------------------
# Model Loading, Training, Saving, and Batched Prediction
# ---------------------------------------------------------------------------

def load_tokenizer(model_name_or_path: str, cache_dir: Optional[str] = None) -> Any:
    is_local = Path(model_name_or_path).exists()
    tok = AutoTokenizer.from_pretrained(
        model_name_or_path,
        cache_dir=cache_dir,
        local_files_only=is_local,
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def init_and_reset_cuda_peaks(device: torch.device) -> torch.device:
    """Normalize CUDA device, initialize CUDA context in fresh processes, and reset peak stats."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return device
    torch.cuda.init()
    idx = device.index if device.index is not None else torch.cuda.current_device()
    norm_dev = torch.device("cuda", idx)
    torch.cuda.set_device(norm_dev)
    torch.cuda.reset_peak_memory_stats(norm_dev)
    return norm_dev


def _enable_activation_checkpointing(base: Any) -> None:
    kwargs = {"use_reentrant": False}
    if hasattr(base, "activation_checkpointing_enable"):
        base.activation_checkpointing_enable(activation_checkpointing_kwargs=kwargs)
    else:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()


def _disable_activation_checkpointing(base: Any) -> None:
    if hasattr(base, "activation_checkpointing_disable"):
        base.activation_checkpointing_disable()
    elif hasattr(base, "gradient_checkpointing_disable"):
        base.gradient_checkpointing_disable()


def load_base_causal_lm(
    model_name_or_path: str,
    cache_dir: Optional[str] = None,
    gradient_checkpointing: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> Any:
    is_local = Path(model_name_or_path).exists()
    base = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        dtype=dtype,
        attn_implementation="sdpa",
        cache_dir=cache_dir,
        local_files_only=is_local,
    )
    base.config.use_cache = not gradient_checkpointing
    if gradient_checkpointing:
        _enable_activation_checkpointing(base)
    return base


def _split_by_token_budget(
    items: Sequence[Dict[str, Any]],
    indices: Sequence[int],
    max_padded_tokens: int,
    len_fn: Any,
) -> List[List[int]]:
    """Split a microbatch if padded token count (bs * max_seq_len) exceeds max_padded_tokens."""
    if not indices:
        return []
    max_len = max(len_fn(items[i]) for i in indices)
    safe_bs = max(1, max_padded_tokens // max(1, max_len))
    if len(indices) <= safe_bs:
        return [list(indices)]
    return [list(indices[s:s + safe_bs]) for s in range(0, len(indices), safe_bs)]


def _make_length_grouped_steps(
    items: Sequence[Dict[str, Any]],
    micro_bs: int,
    accum: int,
    seed: int,
    worst_case_first: bool = False,
) -> List[List[List[int]]]:
    step_bs = micro_bs * accum
    lengths = [len(x["input_ids"]) for x in items]
    gen = torch.Generator()
    gen.manual_seed(seed)
    order = list(LengthGroupedSampler(batch_size=step_bs, lengths=lengths, generator=gen))
    steps: List[List[List[int]]] = []
    for s in range(0, len(order), step_bs):
        chunk = order[s:s + step_bs]
        steps.append([chunk[m:m + micro_bs] for m in range(0, len(chunk), micro_bs)])
    if worst_case_first and len(steps) > 1:
        max_idx = max(
            range(len(steps)),
            key=lambda idx: max(len(items[i]["input_ids"]) * len(mb) for mb in steps[idx] for i in mb),
        )
        steps[0], steps[max_idx] = steps[max_idx], steps[0]
    return steps


def save_view_d_checkpoint(
    out_dir: Path | str,
    peft_model: Any,
    heads: ContextHeads,
    schema: Dict[str, Any],
    manifest: Dict[str, Any],
    adapter_name: str = "default",
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lora_dir = out / "lora_d"
    peft_model.save_pretrained(str(lora_dir), selected_adapters=[adapter_name])
    sub = lora_dir / adapter_name
    if adapter_name != "default" and sub.exists():
        for f in sub.iterdir():
            f.replace(lora_dir / f.name)
        sub.rmdir()
    torch.save(heads.state_dict(), out / "context_heads.pt")
    (out / "schema.json").write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "train_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_and_load_view_d_heads(
    base_model: Any,
    tokenizer: Any,
    schema: Dict[str, Any],
    device: torch.device,
    heads_path: Optional[Path | str] = None,
    head_type: str = "crf",
    rank: int = 32,
) -> nn.Module:
    hidden = base_model.config.hidden_size
    num_types = len(schema["slot_types"])
    num_intents = len(schema["intents"])
    if head_type == "factored_crf":
        heads: nn.Module = FactoredCRFHeads(hidden=hidden, num_types=num_types, num_intents=num_intents)
    elif head_type == "crf":
        heads = SimpleCRFHeads(hidden=hidden, num_types=num_types, num_intents=num_intents)
    elif head_type == "linear":
        heads = VanillaLinearHeads(hidden=hidden, num_types=num_types, num_intents=num_intents)
    elif head_type == "context":
        heads = ContextHeads(hidden=hidden, num_types=num_types, num_intents=num_intents, rank=rank)
        heads.attach_intent_names(sorted(schema["intents"]), tokenizer, base_model.get_input_embeddings())
    else:
        raise ValueError(f"Unknown View D head_type={head_type!r}; expected 'factored_crf', 'crf', 'linear', or 'context'")
    if heads_path is not None:
        state = torch.load(Path(heads_path), map_location="cpu", weights_only=True)
        heads.load_state_dict(state, strict=True)
    return heads.to(device)


@torch.inference_mode()
def predict_view_d(
    peft_model: Any,
    heads: nn.Module,
    tokenizer: Any,
    schema: Dict[str, Any],
    rows: Sequence[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
    schema_intent_bridge: bool = True,
    single_read: bool = False,
    allow_empty_intents: bool = False,
    adapter_name: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run batched View D inference returning BIO Viterbi spans, intents, and slot/intent scores."""
    if adapter_name is not None and hasattr(peft_model, "set_adapter"):
        peft_model.set_adapter(adapter_name)
    peft_model.eval()
    heads.eval()

    types = sorted(schema["slot_types"])
    intents = sorted(schema["intents"])
    inputs = [{"id": r["id"], "tokens": list(r["tokens"]), "intents": [], "slots": []} for r in rows]
    ds = TagExamples(
        inputs,
        tokenizer,
        schema,
        max_length=1024,
        schema_intent_bridge=schema_intent_bridge,
        single_read=single_read,
        augment=False,
    )
    collate = TagCollator(tokenizer.pad_token_id)

    crf_mod: Optional[ExactBIOLinearCRF] = getattr(heads, "crf", None)
    amp_enabled = device.type == "cuda"
    out: Dict[str, Dict[str, Any]] = {}
    cursor = 0
    while cursor < len(rows):
        rem = min(batch_size, len(rows) - cursor)
        max_seq = max(len(ds.items[cursor + k]["input_ids"]) for k in range(rem))
        step_bs = min(rem, max(1, 8192 // max(1, max_seq)))
        sub_rows = rows[cursor:cursor + step_bs]
        batch = {
            k: v.to(device)
            for k, v in collate(ds.items[cursor:cursor + step_bs]).items()
            if k not in ("labels", "intent_targets")
        }
        cursor += step_bs
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            pred = forward_view_d(peft_model, heads, batch)
        emissions = pred["log_probs"].detach().float().cpu()
        logits = pred["intent_logits"].detach().float().cpu()
        del pred, batch
        probs = logits.sigmoid()

        for j, row in enumerate(sub_rows):
            L = len(row["tokens"])
            em = emissions[j, :L]
            tags = crf_mod.viterbi_decode(em, L, types) if crf_mod is not None else bio_viterbi(em, types)
            chosen = (probs[j] >= 0.5).nonzero().flatten().tolist()
            if not chosen and not allow_empty_intents and len(intents) > 0:
                chosen = [int(probs[j].argmax().item())]
            rec: Dict[str, Any] = {
                "id": row["id"],
                "intents": sorted(intents[i] for i in chosen),
                "slots": [[int(a), int(b), str(k)] for a, b, k in bio_spans(tags)],
                "bio_log_probs": em.numpy(),
                "intent_logits": logits[j].numpy(),
            }
            if crf_mod is not None:
                rec["is_crf"] = True
            out[row["id"]] = rec
    return out


def train_view_d(
    model_name_or_path: str,
    train_rows: Sequence[Dict[str, Any]],
    dev_rows: Optional[Sequence[Dict[str, Any]]],
    schema: Dict[str, Any],
    output_dir: Path | str,
    device: torch.device,
    cache_dir: Optional[str] = None,
    seed: int = 42,
    epochs: int = 2,
    max_steps: Optional[int] = None,
    lr: float = 1e-4,
    head_lr_multiplier: float = 10.0,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    global_batch_size: int = 48,
    micro_batch_size: int = 8,
    max_tokens_per_microbatch: int = 1850,
    head_type: str = "crf",
    loss_mode: str = "exact_nll",
    single_read: bool = False,
    augment: bool = False,
    schema_intent_bridge: bool = True,
    allow_empty_intents: bool = False,
    gradient_checkpointing: bool = False,
    log_every: int = 50,
) -> Dict[str, Any]:
    """Train View D (LoRA-D + head) in bfloat16 and select best epoch on Dev OA if provided."""
    set_seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = init_and_reset_cuda_peaks(device)

    tokenizer = load_tokenizer(model_name_or_path, cache_dir=cache_dir)
    ds = TagExamples(
        train_rows,
        tokenizer,
        schema,
        max_length=1024,
        schema_intent_bridge=schema_intent_bridge,
        single_read=single_read,
        augment=augment,
    )
    collator = TagCollator(tokenizer.pad_token_id)

    base = load_base_causal_lm(
        model_name_or_path,
        cache_dir=cache_dir,
        gradient_checkpointing=gradient_checkpointing,
    )
    heads = build_and_load_view_d_heads(base, tokenizer, schema, device=device, head_type=head_type)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=LORA_TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base, lora_cfg).to(device)

    accum = max(1, global_batch_size // micro_batch_size)
    ep_steps = [
        _make_length_grouped_steps(ds.items, micro_batch_size, accum, seed + ep, worst_case_first=(ep == 0))
        for ep in range(epochs)
    ]
    total_steps = sum(len(s) for s in ep_steps)
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)

    use_fused = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in heads.parameters() if p.requires_grad], "lr": lr * head_lr_multiplier},
            {"params": [p for p in peft_model.parameters() if p.requires_grad], "lr": lr},
        ],
        weight_decay=0.01,
        fused=use_fused,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, math.ceil(0.05 * total_steps)), total_steps)

    amp_enabled = device.type == "cuda"
    t0 = time.time()
    gstep = 0
    best_dev_oa = -1.0
    history: List[Dict[str, Any]] = []

    for ep in range(epochs):
        peft_model.train()
        heads.train()
        running_loss = 0.0
        running_steps = 0
        for step_mbs in ep_steps[ep]:
            if max_steps is not None and gstep >= max_steps:
                break
            gstep += 1
            optimizer.zero_grad(set_to_none=True)
            safe_mbs = [
                sub_mb
                for mb in step_mbs
                for sub_mb in _split_by_token_budget(
                    ds.items, mb, max_tokens_per_microbatch, lambda x: len(x["input_ids"])
                )
            ]
            collated_mbs = [collator([ds.items[i] for i in mb]) for mb in safe_mbs]
            total_words = max(1, sum(int((b["labels"] != -100).sum().item()) for b in collated_mbs))
            step_loss_val = 0.0
            for b in collated_mbs:
                b_dev = {k: v.to(device, non_blocking=True) for k, v in b.items()}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    loss = forward_view_d(peft_model, heads, b_dev, loss_mode=loss_mode)["loss_sum"] / float(total_words)
                loss.backward()
                step_loss_val += float(loss.detach().item())
                del b_dev, loss
            trainable_params = [p for p in peft_model.parameters() if p.requires_grad] + [
                p for p in heads.parameters() if p.requires_grad
            ]
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            running_loss += step_loss_val
            running_steps += 1
            if gstep <= 2 or gstep % log_every == 0 or gstep == total_steps:
                vram = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
                print(
                    f"[View D | ep {ep + 1}/{epochs} | step {gstep}/{total_steps} | "
                    f"{time.time() - t0:.1f}s | peak VRAM {vram:.2f} GiB] loss={running_loss / running_steps:.4f}",
                    flush=True,
                )
                running_loss = 0.0
                running_steps = 0

        dev_metrics = None
        if dev_rows:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            dev_preds = predict_view_d(
                peft_model,
                heads,
                tokenizer,
                schema,
                dev_rows,
                device=device,
                schema_intent_bridge=schema_intent_bridge,
                single_read=single_read,
                allow_empty_intents=allow_empty_intents,
            )
            dev_metrics = compute_slu_metrics(dev_rows, dev_preds)
            del dev_preds
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"[View D | ep {ep + 1} Dev] {dev_metrics}", flush=True)

        ep_record = {"epoch": ep + 1, "global_step": gstep, "dev": dev_metrics}
        history.append(ep_record)

        cur_oa = dev_metrics["OA"] if dev_metrics is not None else float(ep + 1)
        if cur_oa >= best_dev_oa:
            best_dev_oa = cur_oa
            manifest = {
                "view": "view_d",
                "model": model_name_or_path,
                "seed": seed,
                "epochs": epochs,
                "best_epoch": ep + 1,
                "global_steps": gstep,
                "lr": lr,
                "head_lr_multiplier": head_lr_multiplier,
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "global_batch_size": global_batch_size,
                "head_type": head_type,
                "loss_mode": loss_mode,
                "single_read": single_read,
                "augment": augment,
                "augment_stats": ds.augment_stats,
                "schema_intent_bridge": schema_intent_bridge,
                "allow_empty_intents": allow_empty_intents,
                "trainable_lora_params": sum(p.numel() for p in peft_model.parameters() if p.requires_grad),
                "trainable_head_params": sum(p.numel() for p in heads.parameters() if p.requires_grad),
                "peak_vram_gib": round(
                    (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0, 3
                ),
                "elapsed_seconds": round(time.time() - t0, 2),
                "history": history,
            }
            save_view_d_checkpoint(output_dir, peft_model, heads, schema, manifest)

        if max_steps is not None and gstep >= max_steps:
            break

    del peft_model, base, heads, optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return json.loads((Path(output_dir) / "train_manifest.json").read_text(encoding="utf-8"))
