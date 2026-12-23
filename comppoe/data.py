"""Data loading, canonical Slots-First JSON bijection, in-split augmentations, and SLU metrics."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


SLOTS_FIRST_SYSTEM_PROMPT = (
    "Identify every intent and slot using the dataset's label names. Return only a JSON object "
    "with keys slots and intents, in that order. intents is a list of distinct intent labels. "
    "slots is a list of [text,occurrence,entity,role] records in left-to-right source order. "
    "Copy text exactly from the utterance. occurrence is the ONE-BASED index of that exact "
    "contiguous word sequence, counting all occurrences from left to right including unlabeled "
    "ones. Use 1 for unique text. No duplicate or overlapping slots. No explanations. "
    "entity is the final component of the slot label; role is its preceding prefix, without "
    "the final dot. Use an empty string for a label with no prefix. Only use entity and role "
    "pairs from the dataset labels."
)


# ---------------------------------------------------------------------------
# Basic I/O & BIO Span Utilities
# ---------------------------------------------------------------------------

def read_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    p = Path(path)
    opener = (lambda f: gzip.open(f, "rt", encoding="utf-8")) if p.suffix == ".gz" else (lambda f: open(f, "r", encoding="utf-8"))
    rows: List[Dict[str, Any]] = []
    with opener(p) as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path | str, rows: Iterable[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def bio_spans(tags: Sequence[str]) -> List[List[Any]]:
    """Extract [start, end, slot_type] spans from a word-level BIO sequence."""
    spans: List[List[Any]] = []
    start: Optional[int] = None
    kind: Optional[str] = None
    for idx, tag in enumerate(list(tags) + ["O"]):
        if tag != "O" and not (tag.startswith("B-") or tag.startswith("I-")):
            raise ValueError(f"Invalid BIO tag: {tag}")
        next_kind = None if tag == "O" else tag[2:]
        if start is not None and (tag == "O" or tag.startswith("B-") or next_kind != kind):
            spans.append([start, idx, kind])
            start = None
        if tag != "O" and start is None:
            start, kind = idx, next_kind
    return spans


def spans_to_bio(length: int, spans: Sequence[Sequence[Any]]) -> List[str]:
    """Convert non-overlapping [start, end, slot_type] spans to a word-level BIO sequence."""
    tags = ["O"] * length
    for a, b, kind in spans:
        a_i, b_i = int(a), int(b)
        if 0 <= a_i < b_i <= length:
            tags[a_i] = f"B-{kind}"
            for pos in range(a_i + 1, b_i):
                tags[pos] = f"I-{kind}"
    return tags


def normalize_raw_mix_rows(raw_rows: Sequence[Dict[str, Any]], split: str) -> List[Dict[str, Any]]:
    """Normalize standard MixATIS_clean / MixSNIPS_clean JSON entries."""
    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_rows):
        tokens = item["utterance"].split()
        tags = item["slots"].split()
        if len(tokens) != len(tags):
            raise ValueError(f"{split}:{idx} token/tag length mismatch ({len(tokens)} vs {len(tags)})")
        intents = sorted({x for x in item["intent(s)"].split("#") if x})
        row: Dict[str, Any] = {
            "id": f"{split}-{idx}",
            "tokens": tokens,
            "intents": intents,
            "slots": bio_spans(tags),
            "bio": tags,
        }
        sub = item.get("sub_utterance")
        if isinstance(sub, dict):
            row["chain"] = {k: v for k, v in sub.items() if v is not None}
        normalized.append(row)
    return normalized


def load_benchmark_splits(
    datasets_root: Path | str,
    dataset_name: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Tuple[List[Dict[str, Any]], bool]], Dict[str, List[str]]]:
    """Load train rows, evaluation splits {(name -> (rows, intent_only))}, and schema for MixATIS / MixSNIPS."""
    root = Path(datasets_root)
    canon = {
        "mixatis": "MixATIS_clean",
        "mixatis_clean": "MixATIS_clean",
        "mixsnips": "MixSNIPS_clean",
        "mixsnips_clean": "MixSNIPS_clean",
    }.get(dataset_name.lower(), dataset_name)

    ds_dir = root / canon
    splits_raw: Dict[str, List[Dict[str, Any]]] = {}
    for split in ("train", "dev", "test"):
        gz_path = ds_dir / f"{split}.json.gz"
        json_path = ds_dir / f"{split}.json"
        jsonl_path = ds_dir / f"{split}.jsonl"
        if gz_path.exists():
            with gzip.open(gz_path, "rt", encoding="utf-8") as f:
                splits_raw[split] = normalize_raw_mix_rows(json.load(f), split)
        elif json_path.exists():
            splits_raw[split] = normalize_raw_mix_rows(json.loads(json_path.read_text(encoding="utf-8")), split)
        elif jsonl_path.exists():
            splits_raw[split] = read_jsonl(jsonl_path)
        else:
            raise FileNotFoundError(f"Missing {split} split under {ds_dir}")

    train_rows = splits_raw["train"]
    schema_path = ds_dir / "schema.json"
    if schema_path.exists():
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    else:
        schema = {
            "intents": sorted({k for r in train_rows for k in r["intents"]}),
            "slot_types": sorted({s[2] for r in train_rows for s in r["slots"]}),
        }

    eval_splits: Dict[str, Tuple[List[Dict[str, Any]], bool]] = {
        "dev": (splits_raw["dev"], False),
        "test": (splits_raw["test"], False),
    }

    blind_dir = root / "blind_data"
    prefix = "mixatis" if "atis" in canon.lower() else ("mixsnips" if "snips" in canon.lower() else "")
    if prefix and blind_dir.exists():
        unseen_path = blind_dir / f"{prefix}_blind_composed.jsonl"
        blendx_path = blind_dir / f"{prefix}_blendx.jsonl"
        if unseen_path.exists():
            eval_splits["unseen_2clause"] = (read_jsonl(unseen_path), False)
        if blendx_path.exists():
            eval_splits["blendx_ood"] = (read_jsonl(blendx_path), True)

    return train_rows, eval_splits, schema


def load_nlupp_fold(
    datasets_root: Path | str,
    fold_idx: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Tuple[List[Dict[str, Any]], bool]], Dict[str, List[str]]]:
    """Load one of the 5 disjoint NLU++ folds (fold_idx in 0..4, grouping official folds 4*k..4*k+3)."""
    if not 0 <= fold_idx < 5:
        raise ValueError(f"fold_idx must be in 0..4, got {fold_idx}")
    nlupp_dir = Path(datasets_root) / "NLUpp"
    all_rows = read_jsonl(nlupp_dir / "all_20folds.jsonl.gz")
    train_rows = [r for r in all_rows if int(r["fold5"]) != fold_idx]
    test_rows = [r for r in all_rows if int(r["fold5"]) == fold_idx]
    schema = {
        "intents": sorted({k for r in train_rows for k in r["intents"]}),
        "slot_types": sorted({s[2] for r in train_rows for s in r["slots"]}),
    }
    return train_rows, {f"fold{fold_idx}": (test_rows, False)}, schema


# ---------------------------------------------------------------------------
# Canonical Slots-First JSON Bijection & Prompt Formatting
# ---------------------------------------------------------------------------

def split_slot_type(label: str) -> Tuple[str, str]:
    """Split 'fromloc.city_name' -> ('city_name', 'fromloc'); 'artist' -> ('artist', '')."""
    prefix, dot, entity = label.rpartition(".")
    return (entity, prefix) if dot else (label, "")


def join_slot_type(entity: str, role: str) -> str:
    return f"{role}.{entity}" if role else entity


def type_pairs(schema: Dict[str, Any]) -> List[Tuple[str, str]]:
    return sorted({split_slot_type(label) for label in schema["slot_types"]})


def occurrences(tokens: Sequence[str], phrase: Sequence[str]) -> List[Tuple[int, int]]:
    width = len(phrase)
    if width <= 0:
        return []
    target = list(phrase)
    toks = list(tokens)
    return [(i, i + width) for i in range(len(toks) - width + 1) if toks[i:i + width] == target]


def factorized_slots_first_target(row: Dict[str, Any]) -> str:
    """Serialize a frame into canonical left-to-right Slots-First JSON."""
    records = []
    tokens = row["tokens"]
    for a, b, label in sorted(row["slots"], key=lambda s: (int(s[0]), int(s[1]), str(s[2]))):
        a_i, b_i = int(a), int(b)
        words = tokens[a_i:b_i]
        occ = occurrences(tokens, words).index((a_i, b_i)) + 1
        entity, role = split_slot_type(str(label))
        records.append([" ".join(words), occ, entity, role])
    intents = sorted(set(row["intents"]))
    return json.dumps({"slots": records, "intents": intents}, ensure_ascii=False, separators=(",", ":"))


def parse_factorized(
    text: str,
    tokens: Sequence[str],
    schema: Dict[str, Any],
    allow_empty_intents: bool = False,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Strictly parse and validate a Slots-First JSON string back into BIO-aligned spans & intents."""
    try:
        value = json.loads(text.strip())
        if not isinstance(value, dict) or list(value.keys()) != ["slots", "intents"]:
            raise ValueError("JSON keys must be ['slots', 'intents'] in exact order")
    except (ValueError, TypeError) as err:
        return {"intents": [], "slots": []}, f"json:{err}"

    allowed_intents = set(schema["intents"])
    allowed_slots = set(schema["slot_types"])
    errors: List[str] = []
    intents: List[str] = []
    spans: List[List[Any]] = []

    raw_intents = value.get("intents")
    if not isinstance(raw_intents, list) or not all(isinstance(x, str) for x in raw_intents):
        errors.append("intents:list_of_str_required")
    elif len(raw_intents) != len(set(raw_intents)):
        errors.append("intents:duplicate")
    elif not allow_empty_intents and len(raw_intents) == 0:
        errors.append("intents:empty")
    elif not set(raw_intents) <= allowed_intents:
        errors.append("intents:unknown_label")
    else:
        intents = sorted(raw_intents)

    raw_slots = value.get("slots")
    if not isinstance(raw_slots, list):
        errors.append("slots:list_required")
    else:
        prev_end = 0
        for item in raw_slots:
            if not isinstance(item, list) or len(item) != 4:
                errors.append("slots:record_shape")
                spans = []
                break
            surface, ordinal, entity, role = item
            if (
                not isinstance(surface, str)
                or not surface.strip()
                or type(ordinal) is not int
                or not isinstance(entity, str)
                or not isinstance(role, str)
            ):
                errors.append("slots:field_types")
                spans = []
                break
            kind = join_slot_type(entity, role)
            if kind not in allowed_slots:
                errors.append("slots:unknown_type")
                spans = []
                break
            found = occurrences(tokens, surface.split())
            if not (1 <= ordinal <= len(found)):
                errors.append("slots:occurrence_range")
                spans = []
                break
            start, end = found[ordinal - 1]
            if start < prev_end:
                errors.append("slots:overlap_or_unordered")
                spans = []
                break
            prev_end = end
            spans.append([start, end, kind])

    return {"intents": intents, "slots": spans}, (";".join(errors) if errors else None)


def humanize_intent_label(name: str) -> str:
    parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).replace("_", " ").lower().split()
    return " ".join(parts)


def rotated_intent_list_str(words: Sequence[str], labels: Sequence[str]) -> str:
    """Deterministic SHA-256 cyclic rotation of schema intent names to eliminate list-position bias."""
    sorted_labels = sorted(labels)
    if not sorted_labels:
        return ""
    digest = hashlib.sha256(" ".join(words).encode("utf-8")).digest()
    rot = int.from_bytes(digest[:8], "big") % len(sorted_labels)
    rotated = sorted_labels[rot:] + sorted_labels[:rot]
    return "; ".join(rotated)


def format_slots_first_prompt(
    tokenizer: Any,
    tokens: Sequence[str],
    intent_list: Optional[Sequence[str]] = None,
) -> str:
    user_msg = "Utterance: " + " ".join(tokens)
    if intent_list is not None:
        user_msg += "\nPossible intents: " + rotated_intent_list_str(tokens, intent_list)
    messages = [
        {"role": "system", "content": SLOTS_FIRST_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------------------
# In-Split Training Augmentations (View D & View G)
# ---------------------------------------------------------------------------

class AmbiguousMentionViews:
    """In-split mention substitution for View D using lexically ambiguous training surfaces."""

    def __init__(self, rows: Sequence[Dict[str, Any]]):
        roles: Dict[Tuple[str, ...], set] = defaultdict(set)
        for row in rows:
            for a, b, t in row["slots"]:
                roles[tuple(row["tokens"][int(a):int(b)])].add(str(t))
        by_type: Dict[Tuple[str, int], List[Tuple[str, ...]]] = defaultdict(list)
        for words, labels in roles.items():
            if len(labels) > 1:
                for t in labels:
                    by_type[(t, len(words))].append(words)
        self.pool = {k: sorted(v) for k, v in by_type.items()}
        self.changed: Counter = Counter()
        self.seen = 0
        self.ambiguous_surfaces = sum(len(v) > 1 for v in roles.values())

    def replacement(self, row: Dict[str, Any]):
        words = row["tokens"]
        eligible = []
        for a, b, t in row["slots"]:
            a_i, b_i, t_s = int(a), int(b), str(t)
            name = tuple(words[a_i:b_i])
            donors = self.pool.get((t_s, b_i - a_i), [])
            if not donors:
                continue
            pos = bisect_left(donors, name)
            contains = pos < len(donors) and donors[pos] == name
            if len(donors) > int(contains):
                eligible.append((a_i, b_i, t_s, donors, pos, contains))
        if not eligible:
            return None
        digest = hashlib.sha256(("mention-ambiguity-v1\0" + str(row["id"])).encode("utf-8")).digest()
        a_i, b_i, t_s, donors, pos, contains = eligible[int.from_bytes(digest[:8], "big") % len(eligible)]
        j = int.from_bytes(digest[8:16], "big") % (len(donors) - int(contains))
        donor = donors[j + int(contains and j >= pos)]
        return a_i, b_i, t_s, donor

    def view(self, row: Dict[str, Any]) -> Dict[str, Any]:
        self.seen += 1
        rep = self.replacement(row)
        if rep is None:
            return row
        a_i, b_i, t_s, donor = rep
        self.changed[t_s] += 1
        return {**row, "tokens": list(row["tokens"][:a_i]) + list(donor) + list(row["tokens"][b_i:])}

    def stats(self) -> Dict[str, Any]:
        return {
            "rows": self.seen,
            "changed": sum(self.changed.values()),
            "ambiguous_surfaces": self.ambiguous_surfaces,
            "changed_by_role": dict(self.changed),
        }


def owned_clauses(row: Dict[str, Any]) -> List[Tuple[int, int, str, str]]:
    """Align train-only sub_utterance clauses to unique contiguous non-overlapping token spans."""
    chain = row.get("chain")
    if not isinstance(chain, dict) or set(chain) != set(row["intents"]):
        return []
    chunks: List[Tuple[int, int, str, str]] = []
    for intent, text in chain.items():
        spans = occurrences(row["tokens"], str(text).split())
        if len(spans) != 1:
            return []
        chunks.append((spans[0][0], spans[0][1], str(intent), str(text)))
    chunks.sort()
    if any(x[1] > y[0] for x, y in zip(chunks, chunks[1:])):
        return []
    if any(sum(a <= int(s) < int(e) <= b for a, b, _, _ in chunks) != 1 for s, e, _ in row["slots"]):
        return []
    return chunks


class RequestRotation:
    """Deterministic cyclic clause rotation using the most frequent observed training connector."""

    def __init__(self, train_rows: Sequence[Dict[str, Any]]):
        counts: Counter = Counter()
        for row in train_rows:
            parts = owned_clauses(row)
            for left, right in zip(parts, parts[1:]):
                counts[tuple(row["tokens"][left[1]:right[0]])] += 1
        self.separator: Optional[Tuple[str, ...]] = (
            min(counts, key=lambda w: (-counts[w], w)) if counts else None
        )

    def rotate(self, row: Dict[str, Any]) -> Dict[str, Any]:
        if self.separator is None:
            return dict(row)
        chunks = owned_clauses(row)
        if len(chunks) < 2:
            return dict(row)
        tokens: List[str] = []
        mapping: Dict[int, int] = {}
        new_chain: Dict[str, str] = {}
        for start, end, intent, text in chunks[1:] + chunks[:1]:
            if tokens:
                tokens.extend(self.separator)
            for old in range(start, end):
                mapping[old] = len(tokens)
                tokens.append(row["tokens"][old])
            new_chain[intent] = text
        slots = sorted([[mapping[int(s)], mapping[int(e) - 1] + 1, str(k)] for s, e, k in row["slots"]])
        tags = spans_to_bio(len(tokens), slots)
        return {
            "id": f"{row['id']}-rotated",
            "tokens": tokens,
            "intents": list(row["intents"]),
            "slots": slots,
            "bio": tags,
            "chain": new_chain,
        }


def _record_char_ranges(text: str) -> List[Dict[str, Any]]:
    val = json.loads(text)
    enc = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    built = '{"slots":['
    out = []
    for i, slot in enumerate(val["slots"]):
        _, _, entity, role = slot
        if i:
            built += ","
        start = len(built)
        built += "[" + ",".join(enc(x) for x in slot[:3]) + ","
        role_start = len(built)
        built += enc(role)
        role_end = len(built)
        built += "]"
        out.append({
            "start": start,
            "end": len(built),
            "role_start": role_start,
            "role_end": role_end,
            "entity": entity,
            "role": role,
        })
    return out


class SchemaRoleBalance:
    """Redistribute 50% of each multi-role family slot record's CE mass onto its role field."""

    def __init__(self, schema: Dict[str, Any]):
        roles: Dict[str, set] = defaultdict(set)
        for k in schema["slot_types"]:
            ent, role = split_slot_type(k)
            roles[ent].add(role)
        self.eligible = {k for k, v in roles.items() if len(v) > 1}

    def weights(self, text: str, offsets: Sequence[Tuple[int, int]]) -> List[float]:
        weights = [1.0] * len(offsets)
        if not self.eligible:
            return weights
        for rec in _record_char_ranges(text):
            if rec["entity"] not in self.eligible:
                continue
            memberships = []
            for a, b in offsets:
                if b <= a:
                    memberships.append((0.0, 0.0))
                    continue
                all_p = max(0, min(b, rec["end"]) - max(a, rec["start"])) / (b - a)
                role_p = max(0, min(b, rec["role_end"]) - max(a, rec["role_start"])) / (b - a)
                memberships.append((role_p, all_p - role_p))
            r_mass = sum(x for x, _ in memberships)
            o_mass = sum(y for _, y in memberships)
            if min(r_mass, o_mass) <= 0:
                continue
            half = 0.5 * (r_mass + o_mass)
            rf, of = half / r_mass, half / o_mass
            for i, (r, o) in enumerate(memberships):
                weights[i] += r * (rf - 1.0) + o * (of - 1.0)
        return weights


def build_occurrence_acceptance_map(
    train_rows: Sequence[Dict[str, Any]],
    tokenizer: Any,
    fraction: float = 0.25,
) -> Dict[str, Tuple[str, str]]:
    """25%-sampled balanced positive/negative occurrence-acceptance auxiliary map {row_id: (prompt, ans)}."""
    def stable(*vals: Any) -> str:
        return hashlib.sha256(
            json.dumps(["occurrence_acceptance_v1", *vals], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    surface_set = {
        tuple(r["tokens"][int(a):int(b)])
        for r in train_rows
        for a, b, _ in r["slots"]
        if int(b) > int(a)
    }
    widths_by_first: Dict[str, set] = defaultdict(set)
    for surf in surface_set:
        widths_by_first[surf[0]].add(len(surf))
    widths_sorted = {w: sorted(ws) for w, ws in widths_by_first.items()}

    negatives: Dict[str, List[Tuple[int, int, Optional[str]]]] = {}
    ambiguous = set()
    for r in train_rows:
        cands = []
        toks_t = tuple(r["tokens"])
        n_tok = len(toks_t)
        bio = r.get("bio") or spans_to_bio(n_tok, r["slots"])
        for a, w in enumerate(toks_t):
            for width in widths_sorted.get(w, ()):
                b = a + width
                if b <= n_tok and toks_t[a:b] in surface_set and all(t == "O" for t in bio[a:b]):
                    cands.append((a, b, None))
                    ambiguous.add(toks_t[a:b])
        negatives[str(r["id"])] = cands

    pools: Dict[bool, List[Tuple[str, Dict[str, Any], Tuple[int, int, Optional[str]]]]] = {False: [], True: []}
    for r in train_rows:
        uid = str(r["id"])
        neg = int(stable("sign", uid), 16) % 2 == 0
        choices = negatives[uid] if neg else [
            (int(s[0]), int(s[1]), str(s[2]))
            for s in r["slots"]
            if tuple(r["tokens"][int(s[0]):int(s[1])]) in ambiguous
        ]
        if not choices:
            continue
        sel = min(choices, key=lambda x: stable("mention", uid, x))
        pools[neg].append((stable("select", uid), r, sel))

    count = min(len(pools[False]), len(pools[True]), math.floor(len(train_rows) * fraction / 2))
    instruction = (
        "Decide whether the specified occurrence is an annotated slot in this utterance. "
        "Use its surrounding context, not whether the same text can be a slot elsewhere. "
        "Return only JSON with key type: the complete dataset slot label for this exact "
        "mention, or null when this occurrence is not a slot. The occurrence index is "
        "ONE-BASED over all exact contiguous word-sequence matches from left to right."
    )
    out: Dict[str, Tuple[str, str]] = {}
    for neg in (False, True):
        for _, r, (a, b, kind) in sorted(pools[neg], key=lambda x: x[0])[:count]:
            surf_toks = r["tokens"][a:b]
            occ = occurrences(r["tokens"], surf_toks).index((a, b)) + 1
            query = json.dumps({"text": " ".join(surf_toks), "occurrence": occ}, ensure_ascii=False, separators=(",", ":"))
            messages = [
                {"role": "system", "content": instruction},
                {"role": "user", "content": "Utterance: " + " ".join(r["tokens"]) + "\nQuery: " + query},
            ]
            try:
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ans = json.dumps({"type": kind}, ensure_ascii=False, separators=(",", ":"))
            out[str(r["id"])] = (prompt_text, ans)
    return out


def _hash_u01(key: str) -> float:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") / (2 ** 64)


def make_context_role_aux(
    original_id: str,
    view: Dict[str, Any],
    schema: Dict[str, Any],
    tokenizer: Any,
    fraction: float = 0.25,
) -> Optional[Tuple[str, str]]:
    """25%-sampled delexicalized context-role disambiguation prompt on multi-role entity families."""
    def family(label: str) -> str:
        return split_slot_type(label)[0]

    if _hash_u01("context_role_aux_v1|select|" + str(original_id)) >= fraction:
        return None
    clauses = owned_clauses(view)
    if not clauses:
        return None
    groups: Dict[str, set] = defaultdict(set)
    for k in schema["slot_types"]:
        groups[family(k)].add(k)
    sorted_slots = sorted([[int(a), int(b), str(k)] for a, b, k in view["slots"]])
    eligible = [s for s in sorted_slots if len(groups[family(s[2])]) > 1]
    if not eligible:
        return None
    if any("[TARGET" in t or "[ENTITY" in t for t in view["tokens"]):
        return None

    selected = eligible[int(_hash_u01("context_role_aux_v1|anchor|" + str(original_id)) * len(eligible))]
    a, b, kind = selected
    same_fam = [s for s in sorted_slots if family(s[2]) == family(kind) and s[2] != kind]

    if same_fam:
        second = same_fam[int(_hash_u01("context_role_pair_v1|" + str(original_id)) * len(same_fam))]
        targets = sorted([[a, b, kind], list(second)])
        answers = []
        for left, right, label in targets:
            owners = [i for l, r, i, _ in clauses if l <= left < right <= r]
            if len(owners) != 1:
                return None
            answers.append({"intent": owners[0], "type": label})
        words: List[str] = []
        cursor = 0
        for left, right, label in sorted_slots:
            words.extend(view["tokens"][cursor:left])
            slot = [left, right, label]
            marker = f"TARGET{targets.index(slot) + 1}" if slot in targets else "ENTITY"
            words.append(f"[{marker}:{family(label)}]")
            words.append(f"[/{marker}]")
            cursor = right
        words.extend(view["tokens"][cursor:])
        instruction = (
            "Identify the intent and full slot type of TARGET1 and TARGET2. "
            "Typed markers give only coarse entity families, not their semantic roles. "
            "Use the surrounding mixed-intent context for each marked occurrence. "
            "Return only a JSON list of two objects with keys intent and type, "
            "in TARGET1 then TARGET2 order, using the dataset label names."
        )
        ans = json.dumps(answers, ensure_ascii=False, separators=(",", ":"))
    else:
        owners = [i for l, r, i, _ in clauses if l <= a < b <= r]
        if len(owners) != 1:
            return None
        words = []
        cursor = 0
        for left, right, label in sorted_slots:
            words.extend(view["tokens"][cursor:left])
            marker = "TARGET" if [left, right, label] == list(selected) else "ENTITY"
            words.append(f"[{marker}:{family(label)}]")
            words.append(f"[/{marker}]")
            cursor = right
        words.extend(view["tokens"][cursor:])
        instruction = (
            "Identify the intent and full slot type of the single TARGET mention. "
            "Typed markers give only coarse entity families, not their semantic roles. "
            "Use the surrounding mixed-intent context. Return only JSON with keys intent and type "
            "using the dataset label names."
        )
        ans = json.dumps({"intent": owners[0], "type": kind}, ensure_ascii=False, separators=(",", ":"))

    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": "Utterance: " + " ".join(words)},
    ]
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt_text, ans


# ---------------------------------------------------------------------------
# Official SLU Evaluation Metrics (OA, Slot Micro-F1, Intent Exact Match)
# ---------------------------------------------------------------------------

def compute_slu_metrics(
    gold_rows: Sequence[Dict[str, Any]],
    predictions_by_id: Dict[str, Dict[str, Any]],
    intent_only: bool = False,
) -> Dict[str, float]:
    """Compute Sentence-Level Overall Accuracy (OA), Slot Micro-F1 (SF1), and Exact Intent Accuracy (IA)."""
    n = len(gold_rows)
    if n == 0:
        return {"IA": 0.0} if intent_only else {"OA": 0.0, "SF1": 0.0, "IA": 0.0}

    oa_hits = 0
    ia_hits = 0
    tp = fp = fn = 0

    for row in gold_rows:
        pred = predictions_by_id.get(row["id"], {"intents": [], "slots": []})
        gold_intents = set(row.get("intents", []))
        pred_intents = set(pred.get("intents", []))
        i_match = pred_intents == gold_intents
        ia_hits += int(i_match)

        if not intent_only:
            gold_slots = {(int(a), int(b), str(k)) for a, b, k in row.get("slots", [])}
            pred_slots = {(int(a), int(b), str(k)) for a, b, k in pred.get("slots", [])}
            s_match = pred_slots == gold_slots
            oa_hits += int(i_match and s_match)
            tp += len(pred_slots & gold_slots)
            fp += len(pred_slots - gold_slots)
            fn += len(gold_slots - pred_slots)

    ia = round(100.0 * ia_hits / n, 2)
    if intent_only:
        return {"IA": ia}
    denom = 2 * tp + fp + fn
    sf1 = round(100.0 * (2 * tp / denom), 2) if denom > 0 else 100.0
    oa = round(100.0 * oa_hits / n, 2)
    return {"OA": oa, "SF1": sf1, "IA": ia}
