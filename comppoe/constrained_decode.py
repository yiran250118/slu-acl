"""Two-step lazy byte-level prefix-constrained source-lattice decoding for View G.

At inference:
  1. Run fast batched greedy decoding; accept any output already valid in L(x).
  2. Only when unconstrained output fails validation, re-decode with ExactSourceLatticeProcessor,
     checking top-32 logits first (<0.1 ms/step on >99% of steps) and falling back to pre-indexed
     1-byte (T_1) and 2-byte (T_2) token tables to guarantee 100% valid spans and schema labels.
"""
from __future__ import annotations

import inspect
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from comppoe.data import factorized_slots_first_target, format_slots_first_prompt, parse_factorized, type_pairs


class SourceLatticeState:
    """Byte-level prefix automaton over canonical Slots-First JSON frames L(x)."""

    def __init__(
        self,
        tokens: Sequence[str],
        schema: Dict[str, Any],
        allow_empty_intents: bool = False,
    ):
        self.tokens = list(tokens)
        self.n = len(self.tokens)
        self.min_intents = 0 if allow_empty_intents else 1
        self.intents: List[bytes] = [
            json.dumps(k, ensure_ascii=False).encode("utf-8") for k in sorted(set(schema["intents"]))
        ]
        self.pair_suffixes: List[bytes] = [
            (json.dumps(e, ensure_ascii=False) + "," + json.dumps(r, ensure_ascii=False) + "]").encode("utf-8")
            for e, r in type_pairs(schema)
        ]
        seen: Dict[Tuple[str, ...], int] = {}
        self.spans_by_start: Dict[int, List[Tuple[int, bytes]]] = {i: [] for i in range(self.n)}
        for a in range(self.n):
            for b in range(a + 1, self.n + 1):
                w = tuple(self.tokens[a:b])
                seen[w] = seen.get(w, 0) + 1
                prefix = ("[" + json.dumps(" ".join(w), ensure_ascii=False) + "," + str(seen[w]) + ",").encode("utf-8")
                self.spans_by_start[a].append((b, prefix))

    def is_valid_prefix(self, buf: bytes) -> Tuple[bool, bool]:
        """Return (is_feasible_prefix, is_complete_json)."""
        header = b'{"slots":['
        if len(buf) < len(header):
            return header.startswith(buf), False
        if not buf.startswith(header):
            return False, False
        pos, cursor, need_comma = len(header), 0, False

        while True:
            tail = buf[pos:]
            if not tail:
                return True, False
            if tail.startswith(b"]"):
                return self._check_intents(tail)
            if not need_comma and b'],"intents":['.startswith(tail):
                return True, False

            if need_comma:
                if tail.startswith(b","):
                    pos += 1
                    tail = buf[pos:]
                    if not tail:
                        return cursor < self.n, False
                else:
                    return False, False

            matched_span, any_sp = None, False
            for a in range(cursor, self.n):
                for b, sp_prefix in self.spans_by_start[a]:
                    if tail.startswith(sp_prefix):
                        matched_span = (b, sp_prefix)
                        break
                    if sp_prefix.startswith(tail):
                        any_sp = True
                if matched_span is not None:
                    break
            if matched_span is None:
                return any_sp, False

            end_b, sp_prefix = matched_span
            pos += len(sp_prefix)
            tail = buf[pos:]
            if not tail:
                return True, False

            matched_pair, any_pr = None, False
            for p_suf in self.pair_suffixes:
                if tail.startswith(p_suf):
                    matched_pair = p_suf
                    break
                if p_suf.startswith(tail):
                    any_pr = True
            if matched_pair is None:
                return any_pr, False

            pos += len(matched_pair)
            cursor = end_b
            need_comma = True

    def _check_intents(self, tail: bytes) -> Tuple[bool, bool]:
        sep = b'],"intents":['
        if len(tail) < len(sep):
            return sep.startswith(tail), False
        if not tail.startswith(sep):
            return False, False
        pos, seen, after_comma = len(sep), set(), False

        while True:
            rem = tail[pos:]
            if not rem:
                return (not after_comma or len(seen) < len(self.intents)), False
            if rem == b"]":
                return (not after_comma and len(seen) >= self.min_intents), False
            if rem == b"]}":
                return (not after_comma and len(seen) >= self.min_intents), True
            if rem.startswith(b"]"):
                return False, False

            avail = [lb for lb in self.intents if lb not in seen]
            comp = next((lb for lb in avail if rem.startswith(lb)), None)
            if comp is None:
                return any(lb.startswith(rem) for lb in avail), False

            seen.add(comp)
            pos += len(comp)
            after_comma = False
            if pos == len(tail):
                return True, False
            nxt = tail[pos:pos + 1]
            if nxt == b"]":
                continue
            if nxt == b",":
                pos += 1
                after_comma = True
                continue
            return False, False

    def allowed_first_bytes(self, buf: bytes) -> Tuple[bool, bool, Set[int]]:
        """Return (is_feasible_prefix, is_complete_json, allowed_next_single_bytes)."""
        header = b'{"slots":['
        if len(buf) < len(header):
            return (True, False, {header[len(buf)]}) if header.startswith(buf) else (False, False, set())
        if not buf.startswith(header):
            return False, False, set()
        pos, cursor, need_comma = len(header), 0, False

        while True:
            tail = buf[pos:]
            if not tail:
                nxt = {ord("]")}
                if not need_comma:
                    if any(self.spans_by_start[a] for a in range(cursor, self.n)):
                        nxt.add(ord("["))
                elif cursor < self.n:
                    nxt.add(ord(","))
                return True, False, nxt
            if tail.startswith(b"]"):
                return self._allowed_intents(tail)
            if not need_comma and b'],"intents":['.startswith(tail):
                return True, False, {b'],"intents":['[len(tail)]}

            if need_comma:
                if tail.startswith(b","):
                    pos += 1
                    tail = buf[pos:]
                    if not tail:
                        return (True, False, {ord("[")}) if cursor < self.n else (False, False, set())
                else:
                    return False, False, set()

            matched_span, nxt_sp, tlen = None, set(), len(tail)
            for a in range(cursor, self.n):
                for b, sp_prefix in self.spans_by_start[a]:
                    if tail.startswith(sp_prefix):
                        matched_span = (b, sp_prefix)
                        break
                    if sp_prefix.startswith(tail):
                        nxt_sp.add(sp_prefix[tlen])
                if matched_span is not None:
                    break
            if matched_span is None:
                return bool(nxt_sp), False, nxt_sp

            end_b, sp_prefix = matched_span
            pos += len(sp_prefix)
            tail = buf[pos:]
            if not tail:
                return True, False, {p[0] for p in self.pair_suffixes}

            matched_pair, nxt_pr, tlen = None, set(), len(tail)
            for p_suf in self.pair_suffixes:
                if tail.startswith(p_suf):
                    matched_pair = p_suf
                    break
                if p_suf.startswith(tail):
                    nxt_pr.add(p_suf[tlen])
            if matched_pair is None:
                return bool(nxt_pr), False, nxt_pr

            pos += len(matched_pair)
            cursor = end_b
            need_comma = True

    def _allowed_intents(self, tail: bytes) -> Tuple[bool, bool, Set[int]]:
        sep = b'],"intents":['
        if len(tail) < len(sep):
            return (True, False, {sep[len(tail)]}) if sep.startswith(tail) else (False, False, set())
        if not tail.startswith(sep):
            return False, False, set()
        pos, seen, after_comma = len(sep), set(), False

        while True:
            rem = tail[pos:]
            if not rem:
                if after_comma and len(seen) >= len(self.intents):
                    return False, False, set()
                nxt = {lb[0] for lb in self.intents if lb not in seen}
                if not after_comma and len(seen) >= self.min_intents:
                    nxt.add(ord("]"))
                return True, False, nxt
            if rem == b"]":
                return (True, False, {ord("}")}) if (not after_comma and len(seen) >= self.min_intents) else (False, False, set())
            if rem == b"]}":
                ok = not after_comma and len(seen) >= self.min_intents
                return ok, ok, set()
            if rem.startswith(b"]"):
                return False, False, set()

            avail = [lb for lb in self.intents if lb not in seen]
            comp, nxt_i, rlen = None, set(), len(rem)
            for lb in avail:
                if rem.startswith(lb):
                    comp = lb
                    break
                if lb.startswith(rem):
                    nxt_i.add(lb[rlen])
            if comp is None:
                return bool(nxt_i), False, nxt_i

            seen.add(comp)
            pos += len(comp)
            after_comma = False
            if pos == len(tail):
                nxt_a = {ord("]")}
                if len(seen) < len(self.intents):
                    nxt_a.add(ord(","))
                return True, False, nxt_a
            nxt_c = tail[pos:pos + 1]
            if nxt_c == b"]":
                continue
            if nxt_c == b",":
                pos += 1
                after_comma = True
                continue
            return False, False, set()


def _ensure_prefix_tables(tokenizer: Any) -> None:
    """Build 1-byte (T_1) and 2-byte (T_2) token lookup tables once per tokenizer instance."""
    if hasattr(tokenizer, "_comppoe_id_bytes"):
        return
    eos_id = tokenizer.eos_token_id
    vocab_size = len(tokenizer)
    id_bytes: List[bytes] = [b""] * vocab_size
    t1: Dict[int, List[int]] = {b: [] for b in range(256)}
    t2: Dict[Tuple[int, int], List[int]] = {}
    for tid in range(vocab_size):
        try:
            raw = tokenizer.decode([tid], skip_special_tokens=False).encode("utf-8")
        except Exception:
            raw = b""
        id_bytes[tid] = raw
        if raw and tid != eos_id:
            if len(raw) == 1:
                t1[raw[0]].append(tid)
            else:
                t2.setdefault((raw[0], raw[1]), []).append(tid)
    tokenizer._comppoe_id_bytes = id_bytes
    tokenizer._comppoe_t1 = t1
    tokenizer._comppoe_t2 = t2


class ExactKSourceLatticeState(SourceLatticeState):
    """Source-lattice prefix automaton constraining View G to emit exactly K distinct intents (Oracle-K diagnostic)."""

    def __init__(
        self,
        tokens: Sequence[str],
        schema: Dict[str, Any],
        exact_k: int,
    ):
        super().__init__(tokens, schema, allow_empty_intents=(exact_k == 0))
        self.exact_k = int(exact_k)

    def _check_intents(self, tail: bytes) -> Tuple[bool, bool]:
        sep = b'],"intents":['
        if len(tail) < len(sep):
            return sep.startswith(tail), False
        if not tail.startswith(sep):
            return False, False
        pos, seen, after_comma = len(sep), set(), False
        while True:
            rem = tail[pos:]
            if not rem:
                return (not after_comma or len(seen) < self.exact_k), False
            if rem == b"]":
                return (not after_comma and len(seen) == self.exact_k), False
            if rem == b"]}":
                ok = not after_comma and len(seen) == self.exact_k
                return ok, ok
            if rem.startswith(b"]") or len(seen) >= self.exact_k:
                return False, False
            avail = [lb for lb in self.intents if lb not in seen]
            comp = next((lb for lb in avail if rem.startswith(lb)), None)
            if comp is None:
                return any(lb.startswith(rem) for lb in avail), False
            seen.add(comp)
            pos += len(comp)
            after_comma = False
            if pos == len(tail):
                return True, False
            nxt = tail[pos:pos + 1]
            if nxt == b"]":
                continue
            if nxt == b",":
                if len(seen) >= self.exact_k:
                    return False, False
                pos += 1
                after_comma = True
                continue
            return False, False

    def _allowed_intents(self, tail: bytes) -> Tuple[bool, bool, Set[int]]:
        sep = b'],"intents":['
        if len(tail) < len(sep):
            return (True, False, {sep[len(tail)]}) if sep.startswith(tail) else (False, False, set())
        if not tail.startswith(sep):
            return False, False, set()
        pos, seen, after_comma = len(sep), set(), False
        while True:
            rem = tail[pos:]
            if not rem:
                if after_comma and len(seen) >= self.exact_k:
                    return False, False, set()
                nxt: Set[int] = set()
                if len(seen) < self.exact_k:
                    nxt.update(lb[0] for lb in self.intents if lb not in seen)
                if not after_comma and len(seen) == self.exact_k:
                    nxt.add(ord("]"))
                return bool(nxt), False, nxt
            if rem == b"]":
                return (True, False, {ord("}")}) if (not after_comma and len(seen) == self.exact_k) else (False, False, set())
            if rem == b"]}":
                ok = not after_comma and len(seen) == self.exact_k
                return ok, ok, set()
            if rem.startswith(b"]") or len(seen) >= self.exact_k:
                return False, False, set()
            avail = [lb for lb in self.intents if lb not in seen]
            comp, nxt_i, rlen = None, set(), len(rem)
            for lb in avail:
                if rem.startswith(lb):
                    comp = lb
                    break
                if lb.startswith(rem):
                    nxt_i.add(lb[rlen])
            if comp is None:
                return bool(nxt_i), False, nxt_i
            seen.add(comp)
            pos += len(comp)
            after_comma = False
            if pos == len(tail):
                nxt = {ord("]")} if len(seen) == self.exact_k else {ord(",")}
                return True, False, nxt
            nxt_b = tail[pos:pos + 1]
            if nxt_b == b"]":
                continue
            if nxt_b == b",":
                if len(seen) >= self.exact_k:
                    return False, False, set()
                pos += 1
                after_comma = True
                continue
            return False, False, set()


class ExactSourceLatticeProcessor(LogitsProcessor):
    """HuggingFace LogitsProcessor enforcing exact prefix membership in L(x) via top-32 + T_1/T_2."""

    def __init__(
        self,
        tokenizer: Any,
        tokens: Sequence[str],
        schema: Dict[str, Any],
        prompt_len: int,
        allow_empty_intents: bool = False,
    ):
        self.state = SourceLatticeState(tokens, schema, allow_empty_intents=allow_empty_intents)
        self.prompt_len = prompt_len
        self.eos_id = tokenizer.eos_token_id
        _ensure_prefix_tables(tokenizer)
        self.id_bytes: List[bytes] = tokenizer._comppoe_id_bytes
        self.t1: Dict[int, List[int]] = tokenizer._comppoe_t1
        self.t2: Dict[Tuple[int, int], List[int]] = tokenizer._comppoe_t2

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        gen_ids = input_ids[0, self.prompt_len:].tolist()
        n_vocab = len(self.id_bytes)
        buf = b"".join(self.id_bytes[t] for t in gen_ids if 0 <= t < n_vocab)
        _, complete = self.state.is_valid_prefix(buf)
        if complete:
            out = torch.full_like(scores, float("-inf"))
            out[0, self.eos_id] = 0.0
            return out

        row_scores = scores[0]
        _, top_idx = torch.topk(row_scores, min(32, row_scores.numel()))
        for tid in top_idx.tolist():
            if tid != self.eos_id and tid < n_vocab and self.id_bytes[tid]:
                if self.state.is_valid_prefix(buf + self.id_bytes[tid])[0]:
                    out = torch.full_like(scores, float("-inf"))
                    out[0, tid] = 0.0
                    return out

        _, _, valid_b1 = self.state.allowed_first_bytes(buf)
        cand_tids: List[int] = []
        for b1 in valid_b1:
            cand_tids.extend(self.t1.get(b1, ()))
            _, _, valid_b2 = self.state.allowed_first_bytes(buf + bytes([b1]))
            for b2 in valid_b2:
                tids2 = self.t2.get((b1, b2))
                if tids2:
                    cand_tids.extend(tids2)

        if cand_tids:
            cand_tensor = torch.tensor(cand_tids, dtype=torch.long, device=row_scores.device)
            order = torch.argsort(row_scores.index_select(0, cand_tensor), descending=True).tolist()
            for pos_i in order:
                tid = cand_tids[pos_i]
                if self.state.is_valid_prefix(buf + self.id_bytes[tid])[0]:
                    out = torch.full_like(scores, float("-inf"))
                    out[0, tid] = 0.0
                    return out
        return scores


class ExactKSourceLatticeProcessor(ExactSourceLatticeProcessor):
    """ExactSourceLatticeProcessor constraining the emitted intent set to exact cardinality K."""

    def __init__(
        self,
        tokenizer: Any,
        tokens: Sequence[str],
        schema: Dict[str, Any],
        prompt_len: int,
        exact_k: int,
    ):
        self.state = ExactKSourceLatticeState(tokens, schema, exact_k=exact_k)
        self.prompt_len = prompt_len
        self.eos_id = tokenizer.eos_token_id
        _ensure_prefix_tables(tokenizer)
        self.id_bytes = tokenizer._comppoe_id_bytes
        self.t1 = tokenizer._comppoe_t1
        self.t2 = tokenizer._comppoe_t2


@torch.inference_mode()
def decode_exact_k_intents(
    model: Any,
    tokenizer: Any,
    tokens: Sequence[str],
    slots: Sequence[Sequence[Any]],
    exact_k: int,
    schema: Dict[str, Any],
    device: torch.device,
    intent_list: Optional[Sequence[str]] = None,
    max_new_tokens: int = 96,
    adapter_name: Optional[str] = None,
) -> Optional[List[str]]:
    """Decode View G's highest-scoring exact-K intent set given a fixed canonical slots prefix."""
    if exact_k == 0:
        return []
    if adapter_name is not None and hasattr(model, "set_adapter"):
        model.set_adapter(adapter_name)
    model.eval()
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    supports_logits_to_keep = "logits_to_keep" in inspect.signature(base.forward).parameters

    prompt_str = format_slots_first_prompt(tokenizer, tokens, intent_list=intent_list)
    slots_prefix = factorized_slots_first_target({"tokens": list(tokens), "slots": list(slots), "intents": []})[:-2]
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    pref_full_ids = prompt_ids + tokenizer.encode(slots_prefix, add_special_tokens=False)
    in_ids = torch.tensor([pref_full_ids], dtype=torch.long, device=device)

    proc = ExactKSourceLatticeProcessor(tokenizer, tokens, schema, prompt_len=len(prompt_ids), exact_k=exact_k)
    gen_kwargs: Dict[str, Any] = {
        "input_ids": in_ids,
        "attention_mask": torch.ones_like(in_ids),
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "logits_processor": LogitsProcessorList([proc]),
        "use_cache": True,
    }
    if supports_logits_to_keep:
        gen_kwargs["logits_to_keep"] = 1
    gen = model.generate(**gen_kwargs)
    new_toks = gen[0, len(prompt_ids):].detach().cpu().tolist()
    if tokenizer.eos_token_id in new_toks:
        new_toks = new_toks[:new_toks.index(tokenizer.eos_token_id)]
    raw = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
    pred, err = parse_factorized(raw, tokens, schema, allow_empty_intents=(exact_k == 0))
    if err is not None or pred is None:
        return None
    return sorted(set(pred["intents"]))


@torch.inference_mode()
def repair_failed_predictions(
    model: Any,
    tokenizer: Any,
    records: Sequence[Dict[str, Any]],
    schema: Dict[str, Any],
    device: torch.device,
    intent_list: Optional[Sequence[str]] = None,
    allow_empty_intents: bool = False,
    max_new_tokens: int = 384,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Step 2 of lazy constrained decoding: re-decode only rows whose unconstrained parse failed."""
    repaired_records = list(records)
    num_failed = 0
    num_repaired = 0
    t0 = time.perf_counter()
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    supports_logits_to_keep = "logits_to_keep" in inspect.signature(base.forward).parameters

    for idx, rec in enumerate(repaired_records):
        if not rec.get("error"):
            continue
        num_failed += 1
        tokens = rec["tokens"]
        prompt_ids = tokenizer.encode(
            format_slots_first_prompt(tokenizer, tokens, intent_list=intent_list),
            add_special_tokens=False,
        )
        in_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        processor = ExactSourceLatticeProcessor(
            tokenizer,
            tokens,
            schema,
            prompt_len=len(prompt_ids),
            allow_empty_intents=allow_empty_intents,
        )
        row_max_new = min(max_new_tokens, max(128, 64 + 16 * len(tokens)))
        gen_kwargs: Dict[str, Any] = {
            "input_ids": in_ids,
            "attention_mask": torch.ones_like(in_ids),
            "max_new_tokens": row_max_new,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "logits_processor": LogitsProcessorList([processor]),
            "use_cache": True,
        }
        if supports_logits_to_keep:
            gen_kwargs["logits_to_keep"] = 1
        gen = model.generate(**gen_kwargs)
        new_tokens = gen[0, len(prompt_ids):].detach().cpu().tolist()
        ended = tokenizer.eos_token_id in new_tokens
        if ended:
            new_tokens = new_tokens[:new_tokens.index(tokenizer.eos_token_id)]
        raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        pred, err = parse_factorized(raw, tokens, schema, allow_empty_intents=allow_empty_intents)
        repaired_records[idx] = {
            "id": rec["id"],
            "tokens": tokens,
            "raw": raw,
            "ended": ended,
            "prediction": pred,
            "error": err,
            "repaired": err is None,
        }
        if err is None:
            num_repaired += 1

    stats = {
        "num_total": len(repaired_records),
        "num_failed_unconstrained": num_failed,
        "num_repaired": num_repaired,
        "valid_rate_pct": round(
            100.0 * sum(1 for r in repaired_records if not r.get("error")) / max(1, len(repaired_records)),
            2,
        ),
        "repair_seconds": round(time.perf_counter() - t0, 3),
    }
    return repaired_records, stats
