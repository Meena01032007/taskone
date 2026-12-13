"""Tests for Pydantic output contract validation and prompt input validation."""

from __future__ import annotations

from decimal import Decimal

import pytest

from src.error_handler import OutputValidationError, ValidationError
from src.validator import (
    parse_and_validate_ai_explanation,
    validate_structured_output,
    validate_user_prompt,
)


def test_valid_structured_output_contract() -> None:
    """Valid complete payload passes Pydantic validation and serializes cleanly."""
    payload = {
        "model": "openai/gpt-oss-120b",
        "input_tokens": 120,
        "output_tokens": 80,
        "total_tokens": 200,
        "input_cost": Decimal("0.0000708"),
        "output_cost": Decimal("0.0000632"),
        "estimated_cost": Decimal("0.0001340"),
        "currency": "USD",
        "status": "success",
        "uncertainty": [],
        "prompt_version": "1.0",
    }
    validated = validate_structured_output(payload)
    assert validated.total_tokens == 200
    assert validated.status == "success"
    dumped = validated.model_dump(mode="json")
    assert dumped["estimated_cost"] == pytest.approx(0.000134)


def test_incomplete_prompt_rejected() -> None:
    """ACCEPTANCE TEST 2: Empty or whitespace-only prompts must fail validation."""
    with pytest.raises(ValidationError):
        validate_user_prompt("")
    with pytest.raises(ValidationError):
        validate_user_prompt("   \n\t  ")


def test_malformed_token_consistency_rejected() -> None:
    """ACCEPTANCE TEST 3: Mismatched total_tokens and negative tokens must be rejected."""
    with pytest.raises(OutputValidationError):
        validate_structured_output(
            {
                "model": "openai/gpt-oss-120b",
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 999,
                "input_cost": Decimal("0.0001"),
                "output_cost": Decimal("0.0001"),
                "estimated_cost": Decimal("0.0002"),
                "currency": "USD",
                "status": "success",
                "uncertainty": [],
                "prompt_version": "1.0",
            }
        )

    with pytest.raises(OutputValidationError):
        validate_structured_output(
            {
                "model": "openai/gpt-oss-120b",
                "input_tokens": -1,
                "output_tokens": 50,
                "total_tokens": 49,
                "input_cost": None,
                "output_cost": None,
                "estimated_cost": None,
                "currency": "USD",
                "status": "error",
                "uncertainty": ["Invalid token count"],
                "prompt_version": "1.0",
            }
        )


def test_success_status_blocked_when_cost_missing() -> None:
    """ACCEPTANCE TEST 5: Cannot report status='success' when monetary costs are null."""
    with pytest.raises(OutputValidationError):
        validate_structured_output(
            {
                "model": "qwen/qwen3.6-27b",
                "input_tokens": 50,
                "output_tokens": 25,
                "total_tokens": 75,
                "input_cost": None,
                "output_cost": None,
                "estimated_cost": None,
                "currency": "USD",
                "status": "success",
                "uncertainty": ["Missing pricing"],
                "prompt_version": "1.0",
            }
        )

    valid_missing = validate_structured_output(
        {
            "model": "qwen/qwen3.6-27b",
            "input_tokens": 50,
            "output_tokens": 25,
            "total_tokens": 75,
            "input_cost": None,
            "output_cost": None,
            "estimated_cost": None,
            "currency": "USD",
            "status": "pricing_unavailable",
            "uncertainty": ["Missing pricing rates for qwen/qwen3.6-27b."],
            "prompt_version": "1.0",
        }
    )
    assert valid_missing.status == "pricing_unavailable"
    assert valid_missing.estimated_cost is None


def test_malformed_ai_explanation_rejected() -> None:
    """Malformed AI explanation JSON must be rejected cleanly."""
    with pytest.raises(OutputValidationError):
        parse_and_validate_ai_explanation("This is not JSON at all.")

    with pytest.raises(OutputValidationError):
        parse_and_validate_ai_explanation('{"explanation": "incomplete keys"}')
