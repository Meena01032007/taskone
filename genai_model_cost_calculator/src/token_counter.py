"""Token estimation (Method A) and authoritative API usage extraction (Method B)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from src.error_handler import ValidationError
from src.pricing_manager import ModelConfig

APPROXIMATE_ESTIMATE_LABEL = "Approximate token estimate — not provider-reported usage."
EXACT_PRE_REQUEST_LABEL = "Model-specific pre-request estimate — not provider-reported usage."
ACTUAL_USAGE_LABEL = "Actual Groq API-reported usage."

try:
    import tiktoken  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dependency fallback
    tiktoken = None


@dataclass(frozen=True)
class PreRequestTokenEstimate:
    """Result of Method A: Pre-request token estimation."""

    model_id: str
    estimated_tokens: Optional[int]
    is_exact_tokenizer: bool
    is_approximate: bool
    tokenizer_used: Optional[str]
    label: str
    supported: bool
    uncertainty: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ActualTokenUsage:
    """Result of Method B: Authoritative Groq API-reported token usage."""

    input_tokens: Optional[int]
    output_tokens: Optional[int]
    total_tokens: Optional[int]
    usage_available: bool
    label: str = ACTUAL_USAGE_LABEL
    uncertainty: List[str] = field(default_factory=list)


def _subword_heuristic_count(text: str) -> int:
    """Deterministic regex subword heuristic when no BPE library is available.

    Never represented as actual token usage; only used as an approximate pre-request
    estimate when an exact model-compatible tokenizer is unavailable.
    """
    if not text:
        return 0
    chunks = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    # Approximate ~1.3 tokens per word/punctuation unit for English-like subwords.
    approx = sum(max(1, (len(chunk) + 3) // 4) for chunk in chunks)
    return max(1, approx)


def estimate_tokens_pre_request(
    prompt: str,
    model_config: Optional[ModelConfig],
    *,
    verified_tokenizers: Optional[Dict[str, Callable[[str], int]]] = None,
) -> PreRequestTokenEstimate:
    """Method A: Estimate prompt tokens before calling Groq.

    - Uses a model-specific tokenizer ONLY when its compatibility is established.
    - For known models without an exact offline tokenizer, provides a clearly labeled
      approximate estimate.
    - For unknown models or explicitly unsupported tokenizers, returns None instead
      of fabricating a token count.
    """
    if not isinstance(prompt, str):
        raise ValidationError("Prompt must be a string for token estimation.")

    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        raise ValidationError("Prompt cannot be empty for token estimation.")

    if model_config is None:
        return PreRequestTokenEstimate(
            model_id="unknown",
            estimated_tokens=None,
            is_exact_tokenizer=False,
            is_approximate=False,
            tokenizer_used=None,
            label="Tokenizer unavailable for unknown model.",
            supported=False,
            uncertainty=[
                "Unknown model: no compatible tokenizer is established; token estimate omitted."
            ],
        )

    if model_config.tokenizer_type in {"unsupported", "unknown", ""}:
        return PreRequestTokenEstimate(
            model_id=model_config.id,
            estimated_tokens=None,
            is_exact_tokenizer=False,
            is_approximate=False,
            tokenizer_used=None,
            label="Unsupported tokenizer — pre-request estimate unavailable.",
            supported=False,
            uncertainty=[
                f"No compatible tokenizer is available for '{model_config.id}'; token count not fabricated."
            ],
        )

    # Path 1: Established model-specific tokenizer supplied/verified for this model.
    if (
        model_config.exact_local_tokenizer_available
        and verified_tokenizers
        and model_config.tokenizer_type in verified_tokenizers
    ):
        count = verified_tokenizers[model_config.tokenizer_type](prompt)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValidationError("Tokenizer returned an invalid token count.")
        return PreRequestTokenEstimate(
            model_id=model_config.id,
            estimated_tokens=count,
            is_exact_tokenizer=True,
            is_approximate=False,
            tokenizer_used=model_config.tokenizer_type,
            label=EXACT_PRE_REQUEST_LABEL,
            supported=True,
            uncertainty=[],
        )

    # Path 2: Configured model without an exact offline model-specific tokenizer.
    if tiktoken is not None:
        try:
            encoding = tiktoken.get_encoding("cl100k_base")
            approx_count = len(encoding.encode(prompt))
            tokenizer_name = "tiktoken:cl100k_base (approximate fallback)"
        except Exception:
            approx_count = _subword_heuristic_count(prompt)
            tokenizer_name = "subword_heuristic (approximate fallback)"
    else:
        approx_count = _subword_heuristic_count(prompt)
        tokenizer_name = "subword_heuristic (approximate fallback)"

    return PreRequestTokenEstimate(
        model_id=model_config.id,
        estimated_tokens=approx_count,
        is_exact_tokenizer=False,
        is_approximate=True,
        tokenizer_used=tokenizer_name,
        label=APPROXIMATE_ESTIMATE_LABEL,
        supported=True,
        uncertainty=[
            f"Exact local tokenizer for '{model_config.id}' is not bundled; pre-request count is an approximate estimate and must not be treated as billing usage."
        ],
    )


def extract_actual_usage(usage_obj: Any) -> ActualTokenUsage:
    """Method B: Extract authoritative input, output, and total tokens from Groq response.usage.

    Never invents missing usage values and never substitutes pre-request estimates.
    """
    if usage_obj is None:
        return ActualTokenUsage(
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
            usage_available=False,
            uncertainty=[
                "Groq API response did not include usage metadata; actual token counts are unavailable."
            ],
        )

    def _read_attr(obj: Any, key: str) -> Any:
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    raw_prompt = _read_attr(usage_obj, "prompt_tokens")
    raw_completion = _read_attr(usage_obj, "completion_tokens")
    raw_total = _read_attr(usage_obj, "total_tokens")

    if raw_prompt is None or raw_completion is None:
        return ActualTokenUsage(
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
            usage_available=False,
            uncertainty=[
                "Groq usage metadata was incomplete (missing prompt_tokens or completion_tokens)."
            ],
        )

    for name, val in (
        ("prompt_tokens", raw_prompt),
        ("completion_tokens", raw_completion),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValidationError(
                f"Provider returned invalid {name}: {val}. Negative or non-integer token counts are rejected."
            )

    uncertainty: List[str] = []
    expected_total = raw_prompt + raw_completion

    if raw_total is None:
        total_tokens = expected_total
        uncertainty.append(
            "Provider omitted total_tokens; computed total_tokens as prompt_tokens + completion_tokens."
        )
    else:
        if isinstance(raw_total, bool) or not isinstance(raw_total, int) or raw_total < 0:
            raise ValidationError(
                f"Provider returned invalid total_tokens: {raw_total}."
            )
        if raw_total != expected_total:
            raise ValidationError(
                f"Provider usage inconsistency: total_tokens ({raw_total}) != prompt_tokens + completion_tokens ({expected_total})."
            )
        total_tokens = raw_total

    return ActualTokenUsage(
        input_tokens=raw_prompt,
        output_tokens=raw_completion,
        total_tokens=total_tokens,
        usage_available=True,
        uncertainty=uncertainty,
    )
