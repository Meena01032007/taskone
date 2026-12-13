"""Tests for pre-request token estimation (Method A) and actual API usage (Method B)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.error_handler import ValidationError
from src.pricing_manager import ModelConfig
from src.token_counter import (
    APPROXIMATE_ESTIMATE_LABEL,
    estimate_tokens_pre_request,
    extract_actual_usage,
)


def test_pre_request_estimate_labeled_approximate_for_unverified_local() -> None:
    """Method A must clearly label approximate estimates when exact model tokenizer is absent."""
    model = ModelConfig(
        id="openai/gpt-oss-120b",
        display_name="GPT-OSS 120B",
        family="gpt-oss",
        tokenizer_type="gpt_oss_unverified_local",
        exact_local_tokenizer_available=False,
    )

    estimate = estimate_tokens_pre_request(
        "Explain how token pricing works in generative AI.", model
    )
    assert estimate.supported is True
    assert estimate.estimated_tokens is not None
    assert estimate.estimated_tokens > 0
    assert estimate.is_exact_tokenizer is False
    assert estimate.is_approximate is True
    assert estimate.label == APPROXIMATE_ESTIMATE_LABEL


def test_pre_request_verified_tokenizer_when_established() -> None:
    """Method A uses exact model-specific tokenizer only when established."""
    model = ModelConfig(
        id="verified-custom-model",
        display_name="Verified Custom",
        family="custom",
        tokenizer_type="exact_test_tok",
        exact_local_tokenizer_available=True,
    )

    estimate = estimate_tokens_pre_request(
        "hello world test",
        model,
        verified_tokenizers={"exact_test_tok": lambda text: 4},
    )
    assert estimate.is_exact_tokenizer is True
    assert estimate.is_approximate is False
    assert estimate.estimated_tokens == 4


def test_unsupported_tokenizer_does_not_fabricate_count() -> None:
    """ACCEPTANCE TEST 5: Unsupported tokenizer or unknown model yields None, never a fake count."""
    unsupported_model = ModelConfig(
        id="unsupported-tokenizer-model",
        display_name="Unsupported",
        family="custom",
        tokenizer_type="unsupported",
        exact_local_tokenizer_available=False,
    )

    res1 = estimate_tokens_pre_request("Test prompt", unsupported_model)
    assert res1.supported is False
    assert res1.estimated_tokens is None
    assert len(res1.uncertainty) >= 1

    res2 = estimate_tokens_pre_request("Test prompt", None)
    assert res2.supported is False
    assert res2.estimated_tokens is None


def test_actual_api_usage_extraction_and_missing_usage() -> None:
    """Method B extracts provider usage authoritatively and handles missing usage safely."""
    usage_obj = SimpleNamespace(prompt_tokens=42, completion_tokens=18, total_tokens=60)
    actual = extract_actual_usage(usage_obj)
    assert actual.usage_available is True
    assert actual.input_tokens == 42
    assert actual.output_tokens == 18
    assert actual.total_tokens == 60

    missing = extract_actual_usage(None)
    assert missing.usage_available is False
    assert missing.input_tokens is None
    assert missing.output_tokens is None
    assert missing.total_tokens is None
    assert len(missing.uncertainty) >= 1

    bad_usage = SimpleNamespace(prompt_tokens=-5, completion_tokens=10, total_tokens=5)
    with pytest.raises(ValidationError):
        extract_actual_usage(bad_usage)
