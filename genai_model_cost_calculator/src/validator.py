"""Pydantic validation schemas for inputs, structured outputs, and AI explanations."""

from __future__ import annotations

from decimal import Decimal
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_serializer, model_validator

from src.error_handler import OutputValidationError, ValidationError as AppValidationError

OutputStatus = Literal[
    "success",
    "pricing_unavailable",
    "usage_unavailable",
    "error",
]


def validate_user_prompt(prompt: object, max_chars: int = 50000) -> str:
    """Validate user prompt text before sending to tokenizer or Groq API."""
    if not isinstance(prompt, str):
        raise AppValidationError("Prompt must be a string.")
    cleaned = prompt.strip()
    if not cleaned:
        raise AppValidationError("Prompt cannot be empty or whitespace-only.")
    if len(cleaned) > max_chars:
        raise AppValidationError(
            f"Prompt exceeds maximum allowed length of {max_chars} characters."
        )
    return cleaned


class CostExplanationPayload(BaseModel):
    """Schema for validating the LLM-generated cost explanation JSON."""

    model_config = ConfigDict(extra="forbid", strict=False)

    explanation: str = Field(..., min_length=1)
    token_summary: str = Field(..., min_length=1)
    cost_summary: str = Field(..., min_length=1)
    uncertainties_noted: List[str] = Field(default_factory=list)


class StructuredCostOutput(BaseModel):
    """Authoritative Pydantic-validated structured output contract."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    model: str = Field(..., min_length=1)
    input_tokens: Optional[int] = Field(default=None, ge=0)
    output_tokens: Optional[int] = Field(default=None, ge=0)
    total_tokens: Optional[int] = Field(default=None, ge=0)
    input_cost: Optional[Decimal] = Field(default=None, ge=Decimal("0"))
    output_cost: Optional[Decimal] = Field(default=None, ge=Decimal("0"))
    estimated_cost: Optional[Decimal] = Field(default=None, ge=Decimal("0"))
    currency: str = Field(default="USD", min_length=3, max_length=3)
    status: OutputStatus
    uncertainty: List[str] = Field(default_factory=list)
    prompt_version: str = Field(..., min_length=1)

    @field_serializer("input_cost", "output_cost", "estimated_cost")
    def _serialize_cost(self, value: Optional[Decimal]) -> Optional[float]:
        if value is None:
            return None
        return float(round(value, 8))

    @model_validator(mode="after")
    def _validate_consistency(self) -> "StructuredCostOutput":
        token_fields = (self.input_tokens, self.output_tokens, self.total_tokens)
        any_token = any(t is not None for t in token_fields)
        all_tokens = all(t is not None for t in token_fields)

        if any_token and not all_tokens:
            raise ValueError(
                "input_tokens, output_tokens, and total_tokens must all be present or all be None."
            )

        if all_tokens:
            assert (
                self.input_tokens is not None
                and self.output_tokens is not None
                and self.total_tokens is not None
            )
            if self.total_tokens != self.input_tokens + self.output_tokens:
                raise ValueError(
                    f"total_tokens ({self.total_tokens}) must equal input_tokens + output_tokens ({self.input_tokens + self.output_tokens})."
                )

        cost_fields = (self.input_cost, self.output_cost, self.estimated_cost)
        if self.status == "success":
            if not all_tokens:
                raise ValueError(
                    "status cannot be 'success' when token usage is unavailable."
                )
            if any(c is None for c in cost_fields):
                raise ValueError(
                    "status cannot be 'success' when monetary cost values are missing."
                )
        elif self.status == "pricing_unavailable":
            if not all_tokens:
                raise ValueError(
                    "status 'pricing_unavailable' requires valid token usage."
                )
            if self.estimated_cost is not None:
                raise ValueError(
                    "estimated_cost must be None when pricing is unavailable."
                )
            if not self.uncertainty:
                raise ValueError(
                    "uncertainty must explain missing pricing when status is 'pricing_unavailable'."
                )
        elif self.status == "usage_unavailable":
            if any_token:
                raise ValueError(
                    "Token fields must be None when status is 'usage_unavailable'."
                )
            if any(c is not None for c in cost_fields):
                raise ValueError(
                    "Cost fields must be None when usage is unavailable."
                )
        elif self.status == "error":
            if any(c is not None for c in cost_fields):
                raise ValueError(
                    "Cost fields must be None when status is 'error'."
                )

        return self


def validate_structured_output(payload: dict) -> StructuredCostOutput:
    """Validate a dictionary against StructuredCostOutput, raising OutputValidationError."""
    try:
        return StructuredCostOutput.model_validate(payload)
    except Exception as exc:
        raise OutputValidationError(f"Output validation failed: {exc}") from exc


def parse_and_validate_ai_explanation(raw_text: str) -> CostExplanationPayload:
    """Parse and validate JSON explanation returned by the LLM."""
    import json

    if not isinstance(raw_text, str) or not raw_text.strip():
        raise OutputValidationError("AI explanation response was empty.")

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise OutputValidationError(
            f"AI explanation is not valid JSON: {exc}"
        ) from exc

    if not isinstance(parsed, dict):
        raise OutputValidationError("AI explanation JSON must be an object.")

    try:
        return CostExplanationPayload.model_validate(parsed)
    except Exception as exc:
        raise OutputValidationError(
            f"AI explanation failed schema validation: {exc}"
        ) from exc
