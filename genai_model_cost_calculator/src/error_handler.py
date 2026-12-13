"""Centralized error definitions, secret redaction, and safe error handling."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

# Patterns that may represent API keys or authorization headers.
_SECRET_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9_\-]{10,}"),
    re.compile(r"(GROQ_API_KEY\s*[=:]\s*)([^\s,;\"']+)", re.IGNORECASE),
    re.compile(r"(Bearer\s+)([A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE),
    re.compile(r"(api[_-]?key\s*[=:]\s*)([^\s,;\"']+)", re.IGNORECASE),
]


def redact_secrets(text: Optional[str]) -> str:
    """Remove sensitive credentials or key-like tokens from diagnostic strings."""
    if not text:
        return ""
    sanitized = str(text)
    sanitized = _SECRET_PATTERNS[0].sub("[REDACTED_API_KEY]", sanitized)
    sanitized = _SECRET_PATTERNS[1].sub(r"\1[REDACTED]", sanitized)
    sanitized = _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", sanitized)
    sanitized = _SECRET_PATTERNS[3].sub(r"\1[REDACTED]", sanitized)
    return sanitized


class SecretRedactingFilter(logging.Filter):
    """Logging filter that guarantees secrets are never emitted to logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def get_logger(name: str = "genai_cost_calculator") -> logging.Logger:
    """Return a configured logger with secret redaction attached."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        handler.addFilter(SecretRedactingFilter())
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


class AppError(Exception):
    """Base application exception with safe user-facing messaging."""

    error_type: str = "application_error"
    retryable: bool = False
    user_action: str = "Verify your inputs and configuration, then try again."

    def __init__(
        self,
        message: str,
        *,
        user_action: Optional[str] = None,
        retryable: Optional[bool] = None,
    ) -> None:
        safe_message = redact_secrets(message)
        super().__init__(safe_message)
        self.safe_message = safe_message
        if user_action is not None:
            self.user_action = user_action
        if retryable is not None:
            self.retryable = retryable


class ValidationError(AppError):
    error_type = "validation_error"
    retryable = False
    user_action = "Correct the invalid input fields and submit again."


class ConfigurationError(AppError):
    error_type = "configuration_error"
    retryable = False
    user_action = "Inspect config/models.json and config/pricing.json."


class PricingError(AppError):
    error_type = "pricing_error"
    retryable = False
    user_action = "Provide valid non-negative pricing rates per million tokens."


class ModelNotFoundError(AppError):
    error_type = "unsupported_model"
    retryable = False
    user_action = "Select a configured model ID from config/models.json."


class GroqAPIError(AppError):
    error_type = "groq_api_error"
    retryable = True
    user_action = "Check your Groq service status and retry the request."


class AuthenticationError(GroqAPIError):
    error_type = "authentication_error"
    retryable = False
    user_action = "Verify GROQ_API_KEY in your .env file without exposing the key."


class RateLimitError(GroqAPIError):
    error_type = "rate_limit_error"
    retryable = True
    user_action = "Wait briefly and retry once your Groq rate limit resets."


class APITimeoutError(GroqAPIError):
    error_type = "timeout_error"
    retryable = True
    user_action = "The request timed out. Retry or shorten the prompt."


class APIConnectionError(GroqAPIError):
    error_type = "connection_error"
    retryable = True
    user_action = "Verify network connectivity to Groq and try again."


class EmptyResponseError(GroqAPIError):
    error_type = "empty_response_error"
    retryable = True
    user_action = "Groq returned an empty response. Retry or adjust your prompt."


class UsageUnavailableError(AppError):
    error_type = "usage_unavailable"
    retryable = False
    user_action = "Provider did not return token usage metadata; cost cannot be verified."


class OutputValidationError(AppError):
    error_type = "output_validation_error"
    retryable = False
    user_action = "Structured output validation failed; inspect diagnostic warnings."


@dataclass(frozen=True)
class SafeErrorReport:
    """Normalized error payload suitable for UI display and JSON serialization."""

    error_type: str
    message: str
    user_action: str
    retryable: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_type": self.error_type,
            "message": self.message,
            "user_action": self.user_action,
            "retryable": self.retryable,
        }


def build_safe_error_report(exc: Exception) -> SafeErrorReport:
    """Convert any exception into a sanitized, non-secret error report."""
    if isinstance(exc, AppError):
        return SafeErrorReport(
            error_type=exc.error_type,
            message=redact_secrets(exc.safe_message),
            user_action=redact_secrets(exc.user_action),
            retryable=exc.retryable,
        )
    return SafeErrorReport(
        error_type="unexpected_error",
        message=redact_secrets(str(exc)) or "An unexpected error occurred.",
        user_action="Check configuration and retry.",
        retryable=False,
    )
