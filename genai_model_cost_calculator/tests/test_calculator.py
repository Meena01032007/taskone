"""Unit and acceptance tests for PricingManager and Cost Calculation Engine."""

from __future__ import annotations

from decimal import Decimal

import pytest

from src.calculator import (
    calculate_bulk_projection,
    calculate_cost,
    calculate_savings_analysis,
    compare_models,
    evaluate_token_scenarios,
    format_decimal_cost,
    summarize_conversation_usage,
)
from src.error_handler import PricingError, ValidationError
from src.pricing_manager import ModelPricing, PricingManager


def test_decimal_cost_calculation_precision() -> None:
    """Verify exact Decimal arithmetic without floating-point drift."""
    pricing = ModelPricing(
        model_id="openai/gpt-oss-120b",
        currency="USD",
        price_unit="per_million_tokens",
        input_rate=Decimal("0.59"),
        output_rate=Decimal("0.79"),
        pricing_source="test-fixture",
        last_verified="2026-12-13",
        pricing_type="user-configured",
    )

    result = calculate_cost(
        model_id="openai/gpt-oss-120b",
        input_tokens=1500,
        output_tokens=500,
        pricing=pricing,
        request_count=100,
    )

    assert result.pricing_available is True
    assert result.input_cost == Decimal("0.000885")
    assert result.output_cost == Decimal("0.000395")
    assert result.total_cost == Decimal("0.001280")
    assert result.projected_cost == Decimal("0.128000")
    assert result.total_tokens == 2000
    assert format_decimal_cost(result.total_cost, "USD") == "USD 0.001280"


def test_missing_pricing_produces_unavailable_cost() -> None:
    """ACCEPTANCE TEST 5 (partial): Missing pricing must not calculate or invent cost."""
    pricing = ModelPricing(
        model_id="qwen/qwen3.6-27b",
        currency="USD",
        price_unit="per_million_tokens",
        input_rate=None,
        output_rate=Decimal("0.40"),
        pricing_source=None,
        last_verified=None,
        pricing_type="unverified",
    )

    result = calculate_cost(
        model_id="qwen/qwen3.6-27b",
        input_tokens=100,
        output_tokens=50,
        pricing=pricing,
    )

    assert result.pricing_available is False
    assert result.input_cost is None
    assert result.total_cost is None
    assert result.projected_cost is None
    assert format_decimal_cost(result.total_cost, "USD") == "Pricing unavailable"
    assert "input_rate" in result.missing_pricing_fields
    assert any("missing" in msg.lower() for msg in result.uncertainty)


def test_default_repo_config_has_exact_two_models_and_official_gpt_pricing() -> None:
    """Default repo config must contain ONLY GPT-OSS 120B (verified) and Qwen 3.6 27B (unverified)."""
    pm = PricingManager()
    models = pm.load_models(include_disabled=True)
    assert [m.id for m in models] == ["openai/gpt-oss-120b", "qwen/qwen3.6-27b"]

    gpt_pricing = pm.get_model_pricing("openai/gpt-oss-120b")
    assert gpt_pricing.input_rate == Decimal("0.33")
    assert gpt_pricing.output_rate == Decimal("0.71")
    assert gpt_pricing.is_verified is True

    gpt_cost = calculate_cost(
        model_id="openai/gpt-oss-120b",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        pricing=gpt_pricing,
    )
    assert gpt_cost.input_cost == Decimal("0.33")
    assert gpt_cost.output_cost == Decimal("0.71")
    assert gpt_cost.total_cost == Decimal("1.04")

    qwen_pricing = pm.get_model_pricing("qwen/qwen3.6-27b")
    assert qwen_pricing.input_rate is None
    assert qwen_pricing.output_rate is None
    assert qwen_pricing.is_complete is False

    qwen_breakdown = calculate_cost(
        model_id="qwen/qwen3.6-27b",
        input_tokens=250,
        output_tokens=100,
        pricing=qwen_pricing,
    )
    assert qwen_breakdown.pricing_available is False
    assert qwen_breakdown.total_cost is None
    assert format_decimal_cost(qwen_breakdown.total_cost, qwen_pricing.currency) == "Pricing unavailable"


def test_malformed_negative_inputs_rejected() -> None:
    """ACCEPTANCE TEST 3: Negative tokens and negative pricing must be rejected."""
    valid_pricing = ModelPricing(
        model_id="openai/gpt-oss-120b",
        currency="USD",
        price_unit="per_million_tokens",
        input_rate=Decimal("0.50"),
        output_rate=Decimal("0.50"),
        pricing_source=None,
        last_verified=None,
        pricing_type="user-configured",
    )

    with pytest.raises(ValidationError):
        calculate_cost(
            model_id="openai/gpt-oss-120b",
            input_tokens=-10,
            output_tokens=20,
            pricing=valid_pricing,
        )

    with pytest.raises(ValidationError):
        calculate_cost(
            model_id="openai/gpt-oss-120b",
            input_tokens=10,
            output_tokens=20,
            pricing=valid_pricing,
            request_count=0,
        )

    bad_pricing = ModelPricing(
        model_id="openai/gpt-oss-120b",
        currency="USD",
        price_unit="per_million_tokens",
        input_rate=Decimal("-0.10"),
        output_rate=Decimal("0.50"),
        pricing_source=None,
        last_verified=None,
        pricing_type="user-configured",
    )
    with pytest.raises(PricingError):
        calculate_cost(
            model_id="openai/gpt-oss-120b",
            input_tokens=10,
            output_tokens=20,
            pricing=bad_pricing,
        )


def test_pricing_manager_update_and_comparison(
    temp_pricing_manager: PricingManager,
) -> None:
    """Verify pricing persistence, validation, and two-model comparison."""
    # Initially qwen/qwen3.6-27b has unverified null pricing, so comparison excludes it.
    initial_cmp = compare_models(
        pricing_map=temp_pricing_manager.list_all_pricing(),
        assumed_input_tokens=1000,
        assumed_output_tokens=500,
    )
    assert len(initial_cmp["comparable"]) == 1
    assert len(initial_cmp["excluded"]) == 1

    # Negative pricing update must be rejected.
    with pytest.raises(PricingError):
        temp_pricing_manager.update_model_pricing(
            "qwen/qwen3.6-27b", -0.05, 0.08
        )

    # Valid pricing update persists for Qwen 3.6 27B and enables two-model comparison.
    updated = temp_pricing_manager.update_model_pricing(
        "qwen/qwen3.6-27b",
        "0.20",
        "0.40",
        pricing_type="user-configured",
        pricing_source="User Manual Input",
        last_verified="2026-12-13",
    )
    assert updated.is_complete is True
    assert updated.input_rate == Decimal("0.20")
    assert updated.output_rate == Decimal("0.40")

    qwen_calc = calculate_cost(
        model_id="qwen/qwen3.6-27b",
        input_tokens=1000,
        output_tokens=500,
        pricing=updated,
    )
    assert qwen_calc.input_cost == Decimal("0.00020")
    assert qwen_calc.output_cost == Decimal("0.00020")
    assert qwen_calc.total_cost == Decimal("0.00040")

    after_cmp = compare_models(
        pricing_map=temp_pricing_manager.list_all_pricing(),
        assumed_input_tokens=1_000_000,
        assumed_output_tokens=1_000_000,
    )
    assert len(after_cmp["comparable"]) == 2
    assert after_cmp["comparable"][0].model_id == "qwen/qwen3.6-27b"
    assert after_cmp["comparable"][0].total_cost == Decimal("0.60")
    assert after_cmp["comparable"][1].model_id == "openai/gpt-oss-120b"
    assert after_cmp["comparable"][1].total_cost == Decimal("1.04")


def test_dynamic_model_enable_disable_and_replace(
    temp_pricing_manager: PricingManager,
) -> None:
    """Verify model enable/disable status updates without inventing replacement pricing."""
    disabled = temp_pricing_manager.set_model_enabled("qwen/qwen3.6-27b", False)
    assert disabled.enabled is False
    assert temp_pricing_manager.is_supported_model("qwen/qwen3.6-27b") is False

    enabled = temp_pricing_manager.set_model_enabled("qwen/qwen3.6-27b", True)
    assert enabled.enabled is True
    assert temp_pricing_manager.is_supported_model("qwen/qwen3.6-27b") is True


def test_zero_tokens_and_large_volume_decimal_precision() -> None:
    """Verify zero token usage, large request volumes, and exact Decimal precision."""
    pricing = ModelPricing(
        model_id="precision-model",
        currency="USD",
        price_unit="per_million_tokens",
        input_rate=Decimal("0.15"),
        output_rate=Decimal("0.35"),
        pricing_source="illustrative-test",
        last_verified="2026-12-13",
        pricing_type="illustrative",
    )

    zero_res = calculate_cost(
        model_id="precision-model",
        input_tokens=0,
        output_tokens=0,
        pricing=pricing,
        request_count=100,
    )
    assert zero_res.input_cost == Decimal("0")
    assert zero_res.output_cost == Decimal("0")
    assert zero_res.total_cost == Decimal("0")
    assert zero_res.projected_cost == Decimal("0")

    # 3 input tokens @ $0.15/1M + 7 output tokens @ $0.35/1M = 0.0000029 per req
    # Across 1,000,000 requests -> exact Decimal("2.9000000") with zero float drift.
    large_res = calculate_cost(
        model_id="precision-model",
        input_tokens=3,
        output_tokens=7,
        pricing=pricing,
        request_count=1_000_000,
    )
    assert large_res.input_cost == Decimal("0.00000045")
    assert large_res.output_cost == Decimal("0.00000245")
    assert large_res.total_cost == Decimal("0.00000290")
    assert large_res.projected_cost == Decimal("2.90000000")


def test_bulk_projection_tiers_and_timeframes() -> None:
    """Verify preset bulk volumes and 7d / 30d / 365d timeframe projections."""
    pricing = ModelPricing(
        model_id="bulk-model",
        currency="USD",
        price_unit="per_million_tokens",
        input_rate=Decimal("0.50"),
        output_rate=Decimal("1.00"),
        pricing_source="illustrative-test",
        last_verified="2026-12-13",
        pricing_type="illustrative",
    )

    # 1,000 in * 0.50 / 1M = 0.0005; 500 out * 1.00 / 1M = 0.0005 -> 0.001 per req
    proj = calculate_bulk_projection(
        model_id="bulk-model",
        input_tokens=1000,
        output_tokens=500,
        pricing=pricing,
        avg_requests_per_day=100,
        custom_request_count=25000,
    )
    assert proj.pricing_available is True
    assert proj.cost_per_request == Decimal("0.001")
    assert proj.tier_costs[1] == Decimal("0.001")
    assert proj.tier_costs[10] == Decimal("0.010")
    assert proj.tier_costs[100] == Decimal("0.100")
    assert proj.tier_costs[1000] == Decimal("1.000")
    assert proj.tier_costs[10000] == Decimal("10.000")
    assert proj.custom_total_cost == Decimal("25.000")
    assert proj.daily_cost == Decimal("0.100")
    assert proj.weekly_cost == Decimal("0.700")
    assert proj.monthly_cost == Decimal("3.000")
    assert proj.annual_cost == Decimal("36.500")


def test_comparison_does_not_label_unverified_as_cheapest_verified() -> None:
    """Unverified/illustrative cheaper models must NOT be labeled cheapest verified."""
    pricing_map = {
        "unverified-cheap": ModelPricing(
            model_id="unverified-cheap",
            currency="USD",
            price_unit="per_million_tokens",
            input_rate=Decimal("0.01"),
            output_rate=Decimal("0.01"),
            pricing_source="illustrative",
            last_verified=None,
            pricing_type="illustrative",
        ),
        "verified-a": ModelPricing(
            model_id="verified-a",
            currency="USD",
            price_unit="per_million_tokens",
            input_rate=Decimal("0.50"),
            output_rate=Decimal("0.50"),
            pricing_source="provider-docs",
            last_verified="2026-12-13",
            pricing_type="verified",
        ),
        "verified-b": ModelPricing(
            model_id="verified-b",
            currency="USD",
            price_unit="per_million_tokens",
            input_rate=Decimal("1.00"),
            output_rate=Decimal("1.00"),
            pricing_source="provider-docs",
            last_verified="2026-12-13",
            pricing_type="verified",
        ),
    }

    cmp_res = compare_models(
        pricing_map=pricing_map,
        assumed_input_tokens=1_000_000,
        assumed_output_tokens=1_000_000,
    )
    assert cmp_res["cheapest_verified"].model_id == "verified-a"
    assert cmp_res["highest_verified"].model_id == "verified-b"
    assert cmp_res["verified_cost_difference"] == Decimal("1.00")
    assert cmp_res["verified_percentage_savings"] == Decimal("50.00")


def test_savings_analysis_savings_additional_expense_and_missing_pricing() -> None:
    """Verify percentage savings, higher-cost alternative reporting, and missing pricing block."""
    expensive = ModelPricing(
        model_id="model-expensive",
        currency="USD",
        price_unit="per_million_tokens",
        input_rate=Decimal("1.00"),
        output_rate=Decimal("1.00"),
        pricing_source="provider-docs",
        last_verified="2026-12-13",
        pricing_type="verified",
    )
    cheap = ModelPricing(
        model_id="model-cheap",
        currency="USD",
        price_unit="per_million_tokens",
        input_rate=Decimal("0.25"),
        output_rate=Decimal("0.25"),
        pricing_source="provider-docs",
        last_verified="2026-12-13",
        pricing_type="verified",
    )
    missing = ModelPricing(
        model_id="model-missing",
        currency="USD",
        price_unit="per_million_tokens",
        input_rate=None,
        output_rate=None,
        pricing_source=None,
        last_verified=None,
        pricing_type="unconfigured",
    )

    # Case 1: Switching from expensive to cheap -> 75% savings
    saved = calculate_savings_analysis(
        current_model_id="model-expensive",
        current_pricing=expensive,
        alternative_model_id="model-cheap",
        alternative_pricing=cheap,
        input_tokens=500_000,
        output_tokens=500_000,
        request_volume=10,
        avg_requests_per_day=10,
    )
    assert saved.comparable is True
    assert saved.outcome == "savings"
    assert saved.current_total_cost == Decimal("10.00")
    assert saved.alternative_total_cost == Decimal("2.50")
    assert saved.absolute_savings == Decimal("7.50")
    assert saved.percentage_change == Decimal("75.00")
    assert saved.monthly_difference == Decimal("225.00")
    assert saved.annual_difference == Decimal("2737.50")

    # Case 2: Switching from cheap to expensive -> additional expense (300% increase)
    costlier = calculate_savings_analysis(
        current_model_id="model-cheap",
        current_pricing=cheap,
        alternative_model_id="model-expensive",
        alternative_pricing=expensive,
        input_tokens=500_000,
        output_tokens=500_000,
        request_volume=10,
        avg_requests_per_day=10,
    )
    assert costlier.comparable is True
    assert costlier.outcome == "additional_expense"
    assert costlier.absolute_savings == Decimal("0")
    assert costlier.additional_expense == Decimal("7.50")
    assert costlier.percentage_change == Decimal("300.00")

    # Case 3: Missing pricing -> blocked
    blocked = calculate_savings_analysis(
        current_model_id="model-expensive",
        current_pricing=expensive,
        alternative_model_id="model-missing",
        alternative_pricing=missing,
        input_tokens=1000,
        output_tokens=500,
        request_volume=10,
    )
    assert blocked.comparable is False
    assert blocked.outcome == "pricing_unavailable"
    assert blocked.absolute_savings is None


def test_evaluate_token_scenarios_and_provider_metadata(
    temp_pricing_manager: PricingManager,
) -> None:
    """Verify multi-scenario cost evaluation and provider/availability metadata."""
    info = temp_pricing_manager.get_model_info("openai/gpt-oss-120b")
    assert info.provider == "groq"
    assert info.availability_status == "needs_account_check"

    pricing_map = temp_pricing_manager.list_all_pricing()
    rows = evaluate_token_scenarios(pricing_map=pricing_map)
    # 3 default scenarios * 2 pricing entries in fixture = 6 rows
    assert len(rows) == 6
    assert any(r.pricing_available for r in rows)
    assert any(not r.pricing_available and r.total_cost is None for r in rows)


def test_conversation_cumulative_usage_and_clear_state(
    temp_pricing_manager: PricingManager,
) -> None:
    """Verify per-response vs cumulative conversation usage and clearing behavior."""
    from src.token_counter import ActualTokenUsage

    gpt_pricing = temp_pricing_manager.get_model_pricing("openai/gpt-oss-120b")
    qwen_pricing = temp_pricing_manager.get_model_pricing("qwen/qwen3.6-27b")

    u1 = ActualTokenUsage(input_tokens=100, output_tokens=50, total_tokens=150, usage_available=True)
    c1 = calculate_cost(
        model_id="openai/gpt-oss-120b",
        input_tokens=100,
        output_tokens=50,
        pricing=gpt_pricing,
    )
    u2 = ActualTokenUsage(input_tokens=200, output_tokens=100, total_tokens=300, usage_available=True)
    c2 = calculate_cost(
        model_id="openai/gpt-oss-120b",
        input_tokens=200,
        output_tokens=100,
        pricing=gpt_pricing,
    )

    # All turns verified -> cumulative cost is summed accurately
    summary = summarize_conversation_usage(
        [
            {"usage": u1, "cost_breakdown": c1, "pricing_verified": gpt_pricing.is_verified},
            {"usage": u2, "cost_breakdown": c2, "pricing_verified": gpt_pricing.is_verified},
        ]
    )
    assert summary.request_count == 2
    assert summary.total_prompt_tokens == 300
    assert summary.total_generated_tokens == 150
    assert summary.total_tokens == 450
    assert summary.all_costs_available is True
    assert summary.total_cost == (c1.total_cost + c2.total_cost)

    # If a Qwen turn with unverified/missing pricing is present, tokens still sum but total cost is unavailable
    u3 = ActualTokenUsage(input_tokens=50, output_tokens=25, total_tokens=75, usage_available=True)
    c3 = calculate_cost(
        model_id="qwen/qwen3.6-27b",
        input_tokens=50,
        output_tokens=25,
        pricing=qwen_pricing,
    )
    mixed_summary = summarize_conversation_usage(
        [
            {"usage": u1, "cost_breakdown": c1, "pricing_verified": gpt_pricing.is_verified},
            {"usage": u3, "cost_breakdown": c3, "pricing_verified": qwen_pricing.is_verified},
        ]
    )
    assert mixed_summary.total_tokens == 225
    assert mixed_summary.all_costs_available is False
    assert mixed_summary.total_cost is None

    # Clearing conversation turns resets cumulative usage without touching pricing config
    cleared_summary = summarize_conversation_usage([])
    assert cleared_summary.request_count == 0
    assert cleared_summary.total_tokens is None
    assert cleared_summary.total_cost is None
    assert temp_pricing_manager.get_model_pricing("openai/gpt-oss-120b").is_verified is True
