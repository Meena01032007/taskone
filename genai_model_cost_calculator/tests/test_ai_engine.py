"""Tests for Groq API integration, error handling, fallbacks, and Acceptance Test 1."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.ai_engine import GroqAIEngine, PromptManager
from src.calculator import calculate_cost
from src.error_handler import (
    AuthenticationError,
    EmptyResponseError,
    ModelNotFoundError,
    RateLimitError,
    ValidationError,
)
from src.output_formatter import format_structured_result
from src.pricing_manager import PricingManager


def _make_mock_groq_response(
    content: str = "Groq model response text.",
    prompt_tokens: int = 120,
    completion_tokens: int = 80,
    total_tokens: int = 200,
    include_usage: bool = True,
) -> SimpleNamespace:
    usage = (
        SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
        if include_usage
        else None
    )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        usage=usage,
    )


def test_acceptance_1_normal_input_end_to_end(
    temp_pricing_manager: PricingManager,
) -> None:
    """ACCEPTANCE TEST 1: Normal input -> mocked Groq API -> usage -> cost -> valid JSON."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _make_mock_groq_response(
        content="Python is a high-level programming language.",
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
    )

    engine = GroqAIEngine(
        pricing_manager=temp_pricing_manager,
        prompt_manager=PromptManager(),
        client=mock_client,
    )

    gen = engine.generate_response(
        prompt="What is Python?",
        model_id="openai/gpt-oss-120b",
    )
    assert gen.usage.usage_available is True
    assert gen.usage.input_tokens == 100
    assert gen.usage.output_tokens == 50
    assert gen.usage.total_tokens == 150

    pricing = temp_pricing_manager.get_model_pricing("openai/gpt-oss-120b")
    cost = calculate_cost(
        model_id="openai/gpt-oss-120b",
        input_tokens=gen.usage.input_tokens or 0,
        output_tokens=gen.usage.output_tokens or 0,
        pricing=pricing,
    )
    formatted = format_structured_result(
        model_id="openai/gpt-oss-120b",
        currency=pricing.currency,
        prompt_version="1.0",
        usage=gen.usage,
        cost_breakdown=cost,
    )

    assert formatted.structured_output.status == "success"
    assert formatted.structured_output.total_tokens == 150
    assert formatted.structured_output.estimated_cost is not None
    assert float(formatted.structured_output.estimated_cost) == pytest.approx(0.0000685)


def test_multi_turn_conversation_history_preserved(
    temp_pricing_manager: PricingManager,
) -> None:
    """Follow-up messages preserve chronological conversation history cleanly."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _make_mock_groq_response(
        content="Here is the follow-up explanation.",
        prompt_tokens=180,
        completion_tokens=40,
        total_tokens=220,
    )
    engine = GroqAIEngine(
        pricing_manager=temp_pricing_manager,
        client=mock_client,
    )
    prior = [
        {"role": "user", "content": "What is Python?"},
        {"role": "assistant", "content": "Python is a programming language."},
    ]
    res = engine.generate_response(
        prompt="Give a short example.",
        model_id="openai/gpt-oss-120b",
        conversation_history=prior,
    )
    assert res.response_text == "Here is the follow-up explanation."
    sent_messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
    assert [m["role"] for m in sent_messages] == ["system", "user", "assistant", "user"]
    assert "What is Python?" in sent_messages[1]["content"]
    assert sent_messages[2]["content"] == "Python is a programming language."
    assert "Give a short example." in sent_messages[3]["content"]


def test_acceptance_2_incomplete_input_blocks_api_call(
    temp_pricing_manager: PricingManager,
) -> None:
    """ACCEPTANCE TEST 2: Empty prompt is rejected before calling Groq API."""
    mock_client = MagicMock()
    engine = GroqAIEngine(
        pricing_manager=temp_pricing_manager,
        client=mock_client,
    )

    with pytest.raises(ValidationError):
        engine.generate_response(prompt="   ", model_id="openai/gpt-oss-120b")

    mock_client.chat.completions.create.assert_not_called()


def test_acceptance_5_unknown_model_and_missing_usage(
    temp_pricing_manager: PricingManager,
) -> None:
    """ACCEPTANCE TEST 5: Unknown model rejected; missing usage reports usage_unavailable."""
    mock_client = MagicMock()
    engine = GroqAIEngine(
        pricing_manager=temp_pricing_manager,
        client=mock_client,
    )

    with pytest.raises(ModelNotFoundError):
        engine.generate_response(
            prompt="Hello",
            model_id="non-existent-model-999b",
        )
    mock_client.chat.completions.create.assert_not_called()

    # Now test valid model where provider omits usage metadata.
    mock_client.chat.completions.create.return_value = _make_mock_groq_response(
        include_usage=False
    )
    gen = engine.generate_response(
        prompt="Hello",
        model_id="qwen/qwen3.6-27b",
    )
    assert gen.usage.usage_available is False

    formatted = format_structured_result(
        model_id="qwen/qwen3.6-27b",
        currency="USD",
        prompt_version="1.0",
        usage=gen.usage,
        cost_breakdown=None,
    )
    assert formatted.structured_output.status == "usage_unavailable"
    assert formatted.structured_output.input_tokens is None
    assert formatted.structured_output.estimated_cost is None


def test_groq_error_handling_and_explanation_fallback(
    temp_pricing_manager: PricingManager,
) -> None:
    """Verify auth errors, bounded retries on rate limits, empty response, and AI explanation fallback."""
    mock_client = MagicMock()
    engine = GroqAIEngine(
        pricing_manager=temp_pricing_manager,
        client=mock_client,
        max_retries=1,
    )

    # 401 authentication error must not retry infinitely and must not leak key.
    auth_err = Exception("Error code: 401 - Invalid API Key gsk_secret1234567890abcd")
    setattr(auth_err, "status_code", 401)
    mock_client.chat.completions.create.side_effect = auth_err
    with pytest.raises(AuthenticationError) as exc_info:
        engine.generate_response(prompt="Test", model_id="openai/gpt-oss-120b")
    assert "gsk_secret" not in str(exc_info.value)
    assert mock_client.chat.completions.create.call_count == 1

    # Rate limit retries at most max_retries + 1 times, never indefinitely.
    mock_client.chat.completions.create.reset_mock()
    rl_err = Exception("Rate limit exceeded")
    setattr(rl_err, "status_code", 429)
    mock_client.chat.completions.create.side_effect = rl_err
    with pytest.raises(RateLimitError):
        engine.generate_response(prompt="Test", model_id="openai/gpt-oss-120b")
    assert mock_client.chat.completions.create.call_count == 2

    # Empty response raises EmptyResponseError.
    mock_client.chat.completions.create.side_effect = None
    mock_client.chat.completions.create.return_value = _make_mock_groq_response(
        content="   "
    )
    with pytest.raises(EmptyResponseError):
        engine.generate_response(prompt="Test", model_id="openai/gpt-oss-120b")

    # Malformed AI explanation triggers deterministic fallback cleanly.
    mock_client.chat.completions.create.return_value = _make_mock_groq_response(
        content="not valid json"
    )
    expl, version, warning = engine.generate_cost_explanation(
        model_id="openai/gpt-oss-120b",
        trusted_cost_context={"total_cost": "0.0001"},
        untrusted_user_prompt="Hello",
    )
    assert expl is None
    assert version == "1.0"
    assert warning is not None
    assert "unavailable" in warning.lower()


def test_groq_model_not_found_and_live_verification(
    temp_pricing_manager: PricingManager,
) -> None:
    """Verify Groq model_not_found error mapping and models.list() support check."""
    mock_client = MagicMock()
    engine = GroqAIEngine(
        pricing_manager=temp_pricing_manager,
        client=mock_client,
        max_retries=1,
    )

    # Mock Groq 404 model_not_found error on a configured model -> ModelNotFoundError, no retries.
    not_found_err = Exception(
        "Error code: 404 - {'error': {'message': 'The model does not exist', 'code': 'model_not_found'}}"
    )
    setattr(not_found_err, "status_code", 404)
    mock_client.chat.completions.create.side_effect = not_found_err
    with pytest.raises(ModelNotFoundError):
        engine.generate_response(prompt="Test", model_id="openai/gpt-oss-120b")
    assert mock_client.chat.completions.create.call_count == 1

    # Mock client.models.list() for live model support verification.
    mock_client.models.list.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(id="openai/gpt-oss-120b"),
        ]
    )
    ok_supported, msg_supported = engine.verify_model_supported("openai/gpt-oss-120b")
    assert ok_supported is True
    assert "openai/gpt-oss-120b" in msg_supported

    ok_missing, msg_missing = engine.verify_model_supported("qwen/qwen3.6-27b")
    assert ok_missing is False
    assert "unsupported" in msg_missing.lower()


def test_qwen_response_with_actual_usage_and_unverified_pricing(
    temp_pricing_manager: PricingManager,
) -> None:
    """Qwen 3.6 27B extracts actual usage cleanly while reporting missing pricing."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _make_mock_groq_response(
        content="Qwen response content.",
        prompt_tokens=125,
        completion_tokens=340,
        total_tokens=465,
    )
    engine = GroqAIEngine(
        pricing_manager=temp_pricing_manager,
        client=mock_client,
    )

    gen = engine.generate_response(prompt="Test Qwen", model_id="qwen/qwen3.6-27b")
    assert gen.response_text == "Qwen response content."
    assert gen.usage.usage_available is True
    assert gen.usage.input_tokens == 125
    assert gen.usage.output_tokens == 340
    assert gen.usage.total_tokens == 465

    qwen_pricing = temp_pricing_manager.get_model_pricing("qwen/qwen3.6-27b")
    cost = calculate_cost(
        model_id="qwen/qwen3.6-27b",
        input_tokens=gen.usage.input_tokens or 0,
        output_tokens=gen.usage.output_tokens or 0,
        pricing=qwen_pricing,
    )
    assert cost.pricing_available is False
    assert cost.total_cost is None
    assert qwen_pricing.is_verified is False
