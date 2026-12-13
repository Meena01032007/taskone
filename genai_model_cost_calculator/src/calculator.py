"""Deterministic Decimal-based cost calculation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, List, Optional, Sequence, Tuple

from src.error_handler import PricingError, ValidationError
from src.pricing_manager import ModelPricing

ONE_MILLION = Decimal("1000000")
DAYS_PER_WEEK = Decimal("7")
DAYS_PER_MONTH = Decimal("30")
DAYS_PER_YEAR = Decimal("365")
PRESET_BULK_VOLUMES: Tuple[int, ...] = (1, 10, 100, 1000, 10000)
DEFAULT_TOKEN_SCENARIOS: Tuple[Tuple[str, int, int], ...] = (
    ("Scenario A (Short)", 500, 200),
    ("Scenario B (Standard)", 1000, 500),
    ("Scenario C (Detailed)", 5000, 2000),
)


def _validate_non_negative_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{field_name} must be an integer.")
    if value < 0:
        raise ValidationError(f"{field_name} cannot be negative (received {value}).")
    return value


def _validate_positive_int(value: int, field_name: str) -> int:
    validated = _validate_non_negative_int(value, field_name)
    if validated < 1:
        raise ValidationError(f"{field_name} must be at least 1 (received {value}).")
    return validated


def _validate_optional_decimal_rate(
    rate: Optional[Decimal], field_name: str
) -> Optional[Decimal]:
    if rate is None:
        return None
    if isinstance(rate, bool):
        raise PricingError(f"{field_name} cannot be a boolean.")
    dec = rate if isinstance(rate, Decimal) else Decimal(str(rate))
    if not dec.is_finite():
        raise PricingError(f"{field_name} must be a finite number.")
    if dec < Decimal("0"):
        raise PricingError(f"{field_name} cannot be negative (received {dec}).")
    return dec


@dataclass(frozen=True)
class CostBreakdown:
    """Deterministic cost calculation result using Decimal arithmetic."""

    model_id: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    request_count: int
    currency: str
    input_rate: Optional[Decimal]
    output_rate: Optional[Decimal]
    input_cost: Optional[Decimal]
    output_cost: Optional[Decimal]
    total_cost: Optional[Decimal]
    projected_cost: Optional[Decimal]
    pricing_available: bool
    pricing_type: str
    missing_pricing_fields: List[str] = field(default_factory=list)
    uncertainty: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ModelComparisonRow:
    """Single row for comparing costs across models under identical token assumptions."""

    model_id: str
    input_rate: Decimal
    output_rate: Decimal
    input_cost: Decimal
    output_cost: Decimal
    total_cost: Decimal
    projected_cost: Decimal
    currency: str
    pricing_type: str
    is_verified: bool
    pricing_source: Optional[str]


def calculate_cost(
    *,
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    pricing: ModelPricing,
    request_count: int = 1,
) -> CostBreakdown:
    """Calculate input, output, total, and projected costs deterministically in Decimal.

    Never invents missing pricing: if either rate is None, dependent monetary totals
    remain None and explicit uncertainty messages are returned.
    """
    valid_in = _validate_non_negative_int(input_tokens, "input_tokens")
    valid_out = _validate_non_negative_int(output_tokens, "output_tokens")
    valid_reqs = _validate_positive_int(request_count, "request_count")

    in_rate = _validate_optional_decimal_rate(pricing.input_rate, "input_rate")
    out_rate = _validate_optional_decimal_rate(pricing.output_rate, "output_rate")

    missing_fields: List[str] = []
    uncertainty: List[str] = list(pricing.warnings)

    if in_rate is None:
        missing_fields.append("input_rate")
        input_cost: Optional[Decimal] = None
    else:
        input_cost = (Decimal(valid_in) * in_rate) / ONE_MILLION

    if out_rate is None:
        missing_fields.append("output_rate")
        output_cost: Optional[Decimal] = None
    else:
        output_cost = (Decimal(valid_out) * out_rate) / ONE_MILLION

    pricing_available = in_rate is not None and out_rate is not None
    if pricing_available and input_cost is not None and output_cost is not None:
        total_cost: Optional[Decimal] = input_cost + output_cost
        projected_cost: Optional[Decimal] = total_cost * Decimal(valid_reqs)
    else:
        total_cost = None
        projected_cost = None
        uncertainty.append(
            f"Monetary cost unavailable for '{model_id}' because required pricing rates are missing: {', '.join(missing_fields)}."
        )

    # Deduplicate uncertainty messages while preserving order.
    deduped_uncertainty = list(dict.fromkeys(uncertainty))

    return CostBreakdown(
        model_id=model_id,
        input_tokens=valid_in,
        output_tokens=valid_out,
        total_tokens=valid_in + valid_out,
        request_count=valid_reqs,
        currency=pricing.currency,
        input_rate=in_rate,
        output_rate=out_rate,
        input_cost=input_cost,
        output_cost=output_cost,
        total_cost=total_cost,
        projected_cost=projected_cost,
        pricing_available=pricing_available,
        pricing_type=pricing.pricing_type,
        missing_pricing_fields=missing_fields,
        uncertainty=deduped_uncertainty,
    )


def compare_models(
    *,
    pricing_map: Dict[str, ModelPricing],
    assumed_input_tokens: int,
    assumed_output_tokens: int,
    request_count: int = 1,
    selected_model_ids: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Compare models with complete pricing under identical token assumptions.

    Strictly never labels an unverified or incomplete model as the cheapest verified winner.
    """
    valid_in = _validate_non_negative_int(assumed_input_tokens, "assumed_input_tokens")
    valid_out = _validate_non_negative_int(assumed_output_tokens, "assumed_output_tokens")
    valid_reqs = _validate_positive_int(request_count, "request_count")

    if selected_model_ids is not None:
        target_ids = list(dict.fromkeys(selected_model_ids))
        filtered_map = {
            mid: pricing_map[mid] for mid in target_ids if mid in pricing_map
        }
    else:
        filtered_map = pricing_map

    comparable: List[ModelComparisonRow] = []
    excluded: List[Dict[str, object]] = []

    for model_id, pricing in filtered_map.items():
        if not pricing.is_complete:
            excluded.append(
                {
                    "model_id": model_id,
                    "missing_fields": pricing.missing_fields,
                    "reason": f"Pricing unavailable (missing {', '.join(pricing.missing_fields)})",
                }
            )
            continue

        breakdown = calculate_cost(
            model_id=model_id,
            input_tokens=valid_in,
            output_tokens=valid_out,
            pricing=pricing,
            request_count=valid_reqs,
        )
        if (
            breakdown.input_rate is not None
            and breakdown.output_rate is not None
            and breakdown.input_cost is not None
            and breakdown.output_cost is not None
            and breakdown.total_cost is not None
            and breakdown.projected_cost is not None
        ):
            comparable.append(
                ModelComparisonRow(
                    model_id=model_id,
                    input_rate=breakdown.input_rate,
                    output_rate=breakdown.output_rate,
                    input_cost=breakdown.input_cost,
                    output_cost=breakdown.output_cost,
                    total_cost=breakdown.total_cost,
                    projected_cost=breakdown.projected_cost,
                    currency=breakdown.currency,
                    pricing_type=pricing.pricing_type,
                    is_verified=pricing.is_verified,
                    pricing_source=pricing.pricing_source,
                )
            )

    comparable.sort(key=lambda row: row.total_cost)

    verified_rows = [row for row in comparable if row.is_verified]
    cheapest_verified = verified_rows[0] if verified_rows else None
    highest_verified = verified_rows[-1] if verified_rows else None

    verified_cost_diff: Optional[Decimal] = None
    verified_pct_savings: Optional[Decimal] = None
    if cheapest_verified is not None and highest_verified is not None:
        verified_cost_diff = highest_verified.total_cost - cheapest_verified.total_cost
        if highest_verified.total_cost > Decimal("0"):
            verified_pct_savings = (
                verified_cost_diff / highest_verified.total_cost
            ) * Decimal("100")
        else:
            verified_pct_savings = Decimal("0")

    lowest_any = comparable[0] if comparable else None
    highest_any = comparable[-1] if comparable else None
    any_cost_diff: Optional[Decimal] = None
    any_pct_savings: Optional[Decimal] = None
    if lowest_any is not None and highest_any is not None:
        any_cost_diff = highest_any.total_cost - lowest_any.total_cost
        if highest_any.total_cost > Decimal("0"):
            any_pct_savings = (any_cost_diff / highest_any.total_cost) * Decimal("100")
        else:
            any_pct_savings = Decimal("0")

    return {
        "comparable": comparable,
        "excluded": excluded,
        "cheapest_verified": cheapest_verified,
        "highest_verified": highest_verified,
        "verified_cost_difference": verified_cost_diff,
        "verified_percentage_savings": verified_pct_savings,
        "lowest_configured_any": lowest_any,
        "highest_configured_any": highest_any,
        "any_cost_difference": any_cost_diff,
        "any_percentage_savings": any_pct_savings,
    }


@dataclass(frozen=True)
class BulkProjectionResult:
    """Deterministic bulk volume and timeframe projection (30-day month, 365-day year)."""

    model_id: str
    currency: str
    pricing_available: bool
    pricing_type: str
    cost_per_request: Optional[Decimal]
    tier_costs: Dict[int, Optional[Decimal]]
    custom_request_count: int
    custom_total_cost: Optional[Decimal]
    avg_requests_per_day: int
    daily_cost: Optional[Decimal]
    weekly_cost: Optional[Decimal]
    monthly_cost: Optional[Decimal]
    annual_cost: Optional[Decimal]
    uncertainty: List[str] = field(default_factory=list)


def calculate_bulk_projection(
    *,
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    pricing: ModelPricing,
    avg_requests_per_day: int,
    custom_request_count: int = 1,
) -> BulkProjectionResult:
    """Project costs for preset request tiers and daily/weekly/30-day/365-day horizons."""
    valid_daily = _validate_non_negative_int(avg_requests_per_day, "avg_requests_per_day")
    valid_custom = _validate_positive_int(custom_request_count, "custom_request_count")

    base = calculate_cost(
        model_id=model_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        pricing=pricing,
        request_count=valid_custom,
    )

    if not base.pricing_available or base.total_cost is None:
        return BulkProjectionResult(
            model_id=model_id,
            currency=base.currency,
            pricing_available=False,
            pricing_type=base.pricing_type,
            cost_per_request=None,
            tier_costs={tier: None for tier in PRESET_BULK_VOLUMES},
            custom_request_count=valid_custom,
            custom_total_cost=None,
            avg_requests_per_day=valid_daily,
            daily_cost=None,
            weekly_cost=None,
            monthly_cost=None,
            annual_cost=None,
            uncertainty=base.uncertainty,
        )

    per_req = base.total_cost
    tier_costs = {tier: per_req * Decimal(tier) for tier in PRESET_BULK_VOLUMES}
    daily_cost = per_req * Decimal(valid_daily)
    weekly_cost = daily_cost * DAYS_PER_WEEK
    monthly_cost = daily_cost * DAYS_PER_MONTH
    annual_cost = daily_cost * DAYS_PER_YEAR

    return BulkProjectionResult(
        model_id=model_id,
        currency=base.currency,
        pricing_available=True,
        pricing_type=base.pricing_type,
        cost_per_request=per_req,
        tier_costs=tier_costs,
        custom_request_count=valid_custom,
        custom_total_cost=base.projected_cost,
        avg_requests_per_day=valid_daily,
        daily_cost=daily_cost,
        weekly_cost=weekly_cost,
        monthly_cost=monthly_cost,
        annual_cost=annual_cost,
        uncertainty=base.uncertainty,
    )


@dataclass(frozen=True)
class SavingsAnalysisResult:
    """Comparison of current vs alternative model costs and savings/additional expense."""

    comparable: bool
    current_model_id: str
    alternative_model_id: str
    currency: str
    request_volume: int
    avg_requests_per_day: int
    current_total_cost: Optional[Decimal]
    alternative_total_cost: Optional[Decimal]
    absolute_savings: Optional[Decimal]
    additional_expense: Optional[Decimal]
    percentage_change: Optional[Decimal]
    outcome: str  # "savings" | "additional_expense" | "equal" | "pricing_unavailable"
    monthly_difference: Optional[Decimal]
    annual_difference: Optional[Decimal]
    warnings: List[str] = field(default_factory=list)


def calculate_savings_analysis(
    *,
    current_model_id: str,
    current_pricing: ModelPricing,
    alternative_model_id: str,
    alternative_pricing: ModelPricing,
    input_tokens: int,
    output_tokens: int,
    request_volume: int,
    avg_requests_per_day: Optional[int] = None,
) -> SavingsAnalysisResult:
    """Calculate savings or additional expense when switching between two models."""
    valid_in = _validate_non_negative_int(input_tokens, "input_tokens")
    valid_out = _validate_non_negative_int(output_tokens, "output_tokens")
    valid_vol = _validate_positive_int(request_volume, "request_volume")
    valid_daily = (
        valid_vol
        if avg_requests_per_day is None
        else _validate_non_negative_int(avg_requests_per_day, "avg_requests_per_day")
    )

    warnings: List[str] = []
    if current_pricing.currency != alternative_pricing.currency:
        warnings.append(
            f"Currency mismatch ({current_pricing.currency} vs {alternative_pricing.currency}); cannot compare across different currencies."
        )
        return SavingsAnalysisResult(
            comparable=False,
            current_model_id=current_model_id,
            alternative_model_id=alternative_model_id,
            currency=current_pricing.currency,
            request_volume=valid_vol,
            avg_requests_per_day=valid_daily,
            current_total_cost=None,
            alternative_total_cost=None,
            absolute_savings=None,
            additional_expense=None,
            percentage_change=None,
            outcome="pricing_unavailable",
            monthly_difference=None,
            annual_difference=None,
            warnings=warnings,
        )

    cur_calc = calculate_cost(
        model_id=current_model_id,
        input_tokens=valid_in,
        output_tokens=valid_out,
        pricing=current_pricing,
        request_count=valid_vol,
    )
    alt_calc = calculate_cost(
        model_id=alternative_model_id,
        input_tokens=valid_in,
        output_tokens=valid_out,
        pricing=alternative_pricing,
        request_count=valid_vol,
    )

    if (
        not cur_calc.pricing_available
        or not alt_calc.pricing_available
        or cur_calc.projected_cost is None
        or alt_calc.projected_cost is None
        or cur_calc.total_cost is None
        or alt_calc.total_cost is None
    ):
        if not cur_calc.pricing_available:
            warnings.append(f"Pricing unavailable for current model '{current_model_id}'.")
        if not alt_calc.pricing_available:
            warnings.append(f"Pricing unavailable for alternative model '{alternative_model_id}'.")
        return SavingsAnalysisResult(
            comparable=False,
            current_model_id=current_model_id,
            alternative_model_id=alternative_model_id,
            currency=cur_calc.currency,
            request_volume=valid_vol,
            avg_requests_per_day=valid_daily,
            current_total_cost=None,
            alternative_total_cost=None,
            absolute_savings=None,
            additional_expense=None,
            percentage_change=None,
            outcome="pricing_unavailable",
            monthly_difference=None,
            annual_difference=None,
            warnings=warnings,
        )

    if not current_pricing.is_verified or not alternative_pricing.is_verified:
        warnings.append(
            "One or both models use unverified (user-configured or illustrative) pricing."
        )

    cur_total = cur_calc.projected_cost
    alt_total = alt_calc.projected_cost
    diff = cur_total - alt_total
    per_req_diff = abs(cur_calc.total_cost - alt_calc.total_cost)

    if diff > Decimal("0"):
        outcome = "savings"
        abs_savings = diff
        add_expense = Decimal("0")
    elif diff < Decimal("0"):
        outcome = "additional_expense"
        abs_savings = Decimal("0")
        add_expense = abs(diff)
    else:
        outcome = "equal"
        abs_savings = Decimal("0")
        add_expense = Decimal("0")

    if cur_total > Decimal("0"):
        pct_change = (abs(diff) / cur_total) * Decimal("100")
    else:
        pct_change = Decimal("0")

    monthly_diff = per_req_diff * Decimal(valid_daily) * DAYS_PER_MONTH
    annual_diff = per_req_diff * Decimal(valid_daily) * DAYS_PER_YEAR

    return SavingsAnalysisResult(
        comparable=True,
        current_model_id=current_model_id,
        alternative_model_id=alternative_model_id,
        currency=cur_calc.currency,
        request_volume=valid_vol,
        avg_requests_per_day=valid_daily,
        current_total_cost=cur_total,
        alternative_total_cost=alt_total,
        absolute_savings=abs_savings,
        additional_expense=add_expense,
        percentage_change=pct_change,
        outcome=outcome,
        monthly_difference=monthly_diff,
        annual_difference=annual_diff,
        warnings=warnings,
    )


@dataclass(frozen=True)
class ScenarioCostRow:
    """Single model cost evaluation for a specific token usage scenario."""

    scenario_name: str
    model_id: str
    input_tokens: int
    output_tokens: int
    input_cost: Optional[Decimal]
    output_cost: Optional[Decimal]
    total_cost: Optional[Decimal]
    currency: str
    pricing_available: bool
    pricing_type: str


def evaluate_token_scenarios(
    *,
    pricing_map: Dict[str, ModelPricing],
    scenarios: Optional[Sequence[Tuple[str, int, int]]] = None,
) -> List[ScenarioCostRow]:
    """Evaluate all provided models across preset and custom token scenarios."""
    target_scenarios = list(scenarios) if scenarios is not None else list(DEFAULT_TOKEN_SCENARIOS)
    rows: List[ScenarioCostRow] = []
    for scenario_name, in_toks, out_toks in target_scenarios:
        for model_id, pricing in pricing_map.items():
            breakdown = calculate_cost(
                model_id=model_id,
                input_tokens=in_toks,
                output_tokens=out_toks,
                pricing=pricing,
                request_count=1,
            )
            rows.append(
                ScenarioCostRow(
                    scenario_name=scenario_name,
                    model_id=model_id,
                    input_tokens=breakdown.input_tokens,
                    output_tokens=breakdown.output_tokens,
                    input_cost=breakdown.input_cost,
                    output_cost=breakdown.output_cost,
                    total_cost=breakdown.total_cost,
                    currency=breakdown.currency,
                    pricing_available=breakdown.pricing_available,
                    pricing_type=breakdown.pricing_type,
                )
            )
    return rows


def format_decimal_cost(value: Optional[Decimal], currency: str = "USD") -> str:
    """Format Decimal monetary values cleanly without scientific notation."""
    if value is None:
        return "Pricing unavailable"
    normalized = value.quantize(Decimal("0.000001"))
    return f"{currency} {normalized:,.6f}"


@dataclass(frozen=True)
class ConversationUsageSummary:
    """Cumulative actual token usage and verified cost across conversation turns."""

    request_count: int
    usage_available_count: int
    total_prompt_tokens: Optional[int]
    total_generated_tokens: Optional[int]
    total_tokens: Optional[int]
    all_costs_available: bool
    total_cost: Optional[Decimal]
    currency: Optional[str]


def summarize_conversation_usage(
    assistant_turns: Sequence[Dict[str, object]],
) -> ConversationUsageSummary:
    """Aggregate actual API usage and verified costs across assistant turns.

    Only sums total_cost when every turn in the conversation has valid usage and
    verified complete pricing in the same currency.
    """
    if not assistant_turns:
        return ConversationUsageSummary(
            request_count=0,
            usage_available_count=0,
            total_prompt_tokens=None,
            total_generated_tokens=None,
            total_tokens=None,
            all_costs_available=False,
            total_cost=None,
            currency=None,
        )

    prompt_sum = 0
    gen_sum = 0
    total_sum = 0
    usage_count = 0
    cost_sum = Decimal("0")
    all_costs_ok = True
    currencies = set()

    for turn in assistant_turns:
        usage = turn.get("usage")
        cost_bd = turn.get("cost_breakdown")
        is_verified = bool(turn.get("pricing_verified", False))

        if (
            usage is not None
            and getattr(usage, "usage_available", False)
            and getattr(usage, "input_tokens", None) is not None
            and getattr(usage, "output_tokens", None) is not None
            and getattr(usage, "total_tokens", None) is not None
        ):
            usage_count += 1
            prompt_sum += int(getattr(usage, "input_tokens"))
            gen_sum += int(getattr(usage, "output_tokens"))
            total_sum += int(getattr(usage, "total_tokens"))
        else:
            all_costs_ok = False

        if (
            is_verified
            and cost_bd is not None
            and getattr(cost_bd, "pricing_available", False)
            and getattr(cost_bd, "total_cost", None) is not None
        ):
            cost_sum += getattr(cost_bd, "total_cost")
            currencies.add(getattr(cost_bd, "currency", "USD"))
        else:
            all_costs_ok = False

    if len(currencies) > 1:
        all_costs_ok = False

    return ConversationUsageSummary(
        request_count=len(assistant_turns),
        usage_available_count=usage_count,
        total_prompt_tokens=prompt_sum if usage_count > 0 else None,
        total_generated_tokens=gen_sum if usage_count > 0 else None,
        total_tokens=total_sum if usage_count > 0 else None,
        all_costs_available=all_costs_ok,
        total_cost=cost_sum if all_costs_ok else None,
        currency=next(iter(currencies)) if len(currencies) == 1 else None,
    )
