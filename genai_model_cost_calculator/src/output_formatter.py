"""Output formatter assembling Pydantic-validated JSON and deterministic fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.calculator import CostBreakdown, format_decimal_cost
from src.token_counter import ActualTokenUsage, PreRequestTokenEstimate
from src.validator import (
    CostExplanationPayload,
    OutputStatus,
    StructuredCostOutput,
    validate_structured_output,
)


@dataclass(frozen=True)
class FormattedAssessmentResult:
    """Complete bundle returned to the Streamlit UI and test callers."""

    structured_output: StructuredCostOutput
    json_text: str
    explanation: CostExplanationPayload
    explanation_is_ai_generated: bool
    warnings: List[str]


def build_deterministic_explanation(
    *,
    model_id: str,
    usage: ActualTokenUsage,
    cost_breakdown: Optional[CostBreakdown],
    uncertainty: List[str],
) -> CostExplanationPayload:
    """Deterministic fallback explanation used when AI explanation fails or is skipped."""
    if usage.usage_available:
        token_summary = (
            f"Groq API reported {usage.input_tokens} input tokens, "
            f"{usage.output_tokens} output tokens, and {usage.total_tokens} total tokens."
        )
    else:
        token_summary = (
            "Actual provider-reported token usage was unavailable from the API response."
        )

    if cost_breakdown is not None and cost_breakdown.pricing_available:
        cost_summary = (
            f"Input cost: {format_decimal_cost(cost_breakdown.input_cost, cost_breakdown.currency)}; "
            f"Output cost: {format_decimal_cost(cost_breakdown.output_cost, cost_breakdown.currency)}; "
            f"Total request cost: {format_decimal_cost(cost_breakdown.total_cost, cost_breakdown.currency)}; "
            f"Projected cost ({cost_breakdown.request_count} request(s)): "
            f"{format_decimal_cost(cost_breakdown.projected_cost, cost_breakdown.currency)}."
        )
    else:
        cost_summary = (
            "Monetary cost is unavailable because required pricing rates or usage metadata are missing."
        )

    explanation = (
        f"Deterministic assessment for model '{model_id}'. {token_summary} {cost_summary}"
    )

    return CostExplanationPayload(
        explanation=explanation,
        token_summary=token_summary,
        cost_summary=cost_summary,
        uncertainties_noted=list(dict.fromkeys(uncertainty)),
    )


def format_structured_result(
    *,
    model_id: str,
    currency: str,
    prompt_version: str,
    usage: ActualTokenUsage,
    cost_breakdown: Optional[CostBreakdown],
    pre_estimate: Optional[PreRequestTokenEstimate] = None,
    ai_explanation: Optional[CostExplanationPayload] = None,
    extra_warnings: Optional[List[str]] = None,
    forced_error_message: Optional[str] = None,
) -> FormattedAssessmentResult:
    """Validate and assemble the final structured output and explanation bundle."""
    uncertainty: List[str] = []
    if pre_estimate is not None:
        uncertainty.extend(pre_estimate.uncertainty)
    uncertainty.extend(usage.uncertainty)
    if cost_breakdown is not None:
        uncertainty.extend(cost_breakdown.uncertainty)
    if extra_warnings:
        uncertainty.extend(extra_warnings)
    if forced_error_message:
        uncertainty.append(forced_error_message)

    deduped_uncertainty = list(dict.fromkeys(u for u in uncertainty if u))

    status: OutputStatus
    if forced_error_message:
        status = "error"
    elif not usage.usage_available:
        status = "usage_unavailable"
    elif cost_breakdown is None or not cost_breakdown.pricing_available:
        status = "pricing_unavailable"
    else:
        status = "success"

    payload: Dict[str, Any] = {
        "model": model_id,
        "input_tokens": usage.input_tokens if usage.usage_available else None,
        "output_tokens": usage.output_tokens if usage.usage_available else None,
        "total_tokens": usage.total_tokens if usage.usage_available else None,
        "input_cost": (
            cost_breakdown.input_cost
            if (status == "success" and cost_breakdown is not None)
            else None
        ),
        "output_cost": (
            cost_breakdown.output_cost
            if (status == "success" and cost_breakdown is not None)
            else None
        ),
        "estimated_cost": (
            cost_breakdown.total_cost
            if (status == "success" and cost_breakdown is not None)
            else None
        ),
        "currency": currency,
        "status": status,
        "uncertainty": deduped_uncertainty,
        "prompt_version": prompt_version,
    }

    validated_output = validate_structured_output(payload)
    json_text = validated_output.model_dump_json(indent=2)

    if ai_explanation is not None:
        explanation_obj = ai_explanation
        is_ai = True
    else:
        explanation_obj = build_deterministic_explanation(
            model_id=model_id,
            usage=usage,
            cost_breakdown=cost_breakdown,
            uncertainty=deduped_uncertainty,
        )
        is_ai = False

    return FormattedAssessmentResult(
        structured_output=validated_output,
        json_text=json_text,
        explanation=explanation_obj,
        explanation_is_ai_generated=is_ai,
        warnings=deduped_uncertainty,
    )
