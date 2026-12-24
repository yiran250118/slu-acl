"""CompPoE: Complementary-Paradigm Product-of-Experts on a Single Frozen LLM."""

from comppoe.constrained_decode import (
    ExactKSourceLatticeProcessor,
    ExactKSourceLatticeState,
    ExactSourceLatticeProcessor,
    SourceLatticeState,
    decode_exact_k_intents,
    repair_failed_predictions,
)
from comppoe.data import (
    SLOTS_FIRST_SYSTEM_PROMPT,
    AmbiguousMentionViews,
    bio_spans,
    compute_slu_metrics,
    factorized_slots_first_target,
    format_slots_first_prompt,
    load_benchmark_splits,
    load_nlupp_fold,
    parse_factorized,
    spans_to_bio,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "SLOTS_FIRST_SYSTEM_PROMPT",
    "AmbiguousMentionViews",
    "ExactKSourceLatticeProcessor",
    "ExactKSourceLatticeState",
    "ExactSourceLatticeProcessor",
    "SourceLatticeState",
    "bio_spans",
    "compute_slu_metrics",
    "decode_exact_k_intents",
    "factorized_slots_first_target",
    "format_slots_first_prompt",
    "load_benchmark_splits",
    "load_nlupp_fold",
    "parse_factorized",
    "repair_failed_predictions",
    "spans_to_bio",
]
