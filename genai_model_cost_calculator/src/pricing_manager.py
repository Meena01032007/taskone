"""Configurable model and pricing configuration manager."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.error_handler import ConfigurationError, ModelNotFoundError, PricingError

VALID_PRICING_TYPES = frozenset(
    {"verified", "user-configured", "illustrative", "unconfigured", "unverified"}
)
VALID_CURRENCIES = frozenset({"USD", "EUR", "GBP", "INR", "CAD", "AUD", "JPY"})
DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent


VALID_AVAILABILITY_STATUSES = frozenset(
    {
        "unverified",
        "available",
        "unavailable",
        "deprecated",
        "needs_account_check",
        "needs_verification",
    }
)


@dataclass(frozen=True)
class ModelConfig:
    """Metadata describing a configured AI model."""

    id: str
    display_name: str
    family: str
    tokenizer_type: str
    provider: str = "groq"
    exact_local_tokenizer_available: bool = False
    availability_status: str = "unverified"
    enabled: bool = True
    notes: str = ""


@dataclass(frozen=True)
class ModelPricing:
    """Resolved pricing details and verification metadata for a single model."""

    model_id: str
    currency: str
    price_unit: str
    input_rate: Optional[Decimal]
    output_rate: Optional[Decimal]
    pricing_source: Optional[str]
    last_verified: Optional[str]
    pricing_type: str = "unconfigured"
    warnings: List[str] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return self.input_rate is not None and self.output_rate is not None

    @property
    def is_verified(self) -> bool:
        return self.pricing_type == "verified" and self.is_complete

    @property
    def missing_fields(self) -> List[str]:
        missing: List[str] = []
        if self.input_rate is None:
            missing.append("input_rate")
        if self.output_rate is None:
            missing.append("output_rate")
        return missing


def parse_optional_rate(value: Any, field_name: str) -> Optional[Decimal]:
    """Validate and convert a rate value to a non-negative Decimal, or None."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise PricingError(f"{field_name} cannot be a boolean value.")
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        raise PricingError(f"{field_name} must be a finite number.")
    try:
        dec_val = Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise PricingError(f"{field_name} must be a valid decimal number.") from exc
    if not dec_val.is_finite():
        raise PricingError(f"{field_name} must be a finite decimal number.")
    if dec_val < Decimal("0"):
        raise PricingError(f"{field_name} cannot be negative (received {dec_val}).")
    return dec_val


class PricingManager:
    """Loads, validates, and persists model and pricing JSON configurations."""

    def __init__(
        self,
        pricing_path: Optional[Path] = None,
        models_path: Optional[Path] = None,
    ) -> None:
        self.pricing_path = Path(
            pricing_path or DEFAULT_BASE_DIR / "config" / "pricing.json"
        )
        self.models_path = Path(
            models_path or DEFAULT_BASE_DIR / "config" / "models.json"
        )

    def load_models(self, include_disabled: bool = False) -> List[ModelConfig]:
        """Load and validate configured models from config/models.json."""
        if not self.models_path.exists():
            raise ConfigurationError(
                f"Models configuration file not found: {self.models_path.name}"
            )
        try:
            raw = json.loads(self.models_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigurationError(
                f"Malformed JSON in {self.models_path.name}: {exc}"
            ) from exc

        if not isinstance(raw, dict) or not isinstance(raw.get("models"), list):
            raise ConfigurationError(
                "models.json must contain a top-level 'models' list."
            )

        models: List[ModelConfig] = []
        seen_ids = set()
        for entry in raw["models"]:
            if not isinstance(entry, dict) or not entry.get("id"):
                raise ConfigurationError(
                    "Each entry in models.json must be an object with a non-empty 'id'."
                )
            model_id = str(entry["id"]).strip()
            if model_id in seen_ids:
                raise ConfigurationError(f"Duplicate model ID in models.json: {model_id}")
            seen_ids.add(model_id)

            enabled = bool(entry.get("enabled", True))
            if not include_disabled and not enabled:
                continue

            availability = str(entry.get("availability_status") or "unverified").strip()
            if availability not in VALID_AVAILABILITY_STATUSES:
                availability = "unverified"

            models.append(
                ModelConfig(
                    id=model_id,
                    display_name=str(entry.get("display_name") or model_id),
                    family=str(entry.get("family") or "unknown"),
                    tokenizer_type=str(entry.get("tokenizer_type") or "unknown"),
                    provider=str(entry.get("provider") or raw.get("provider") or "groq"),
                    exact_local_tokenizer_available=bool(
                        entry.get("exact_local_tokenizer_available", False)
                    ),
                    availability_status=availability,
                    enabled=enabled,
                    notes=str(entry.get("notes") or ""),
                )
            )
        return models

    def get_model_info(self, model_id: str) -> ModelConfig:
        """Return ModelConfig for a configured model ID, or raise ModelNotFoundError."""
        cleaned = (model_id or "").strip()
        if not cleaned:
            raise ModelNotFoundError("Model ID cannot be empty.")
        for model in self.load_models(include_disabled=True):
            if model.id == cleaned:
                if not model.enabled:
                    raise ModelNotFoundError(
                        f"Model '{cleaned}' is currently disabled in models.json."
                    )
                return model
        raise ModelNotFoundError(
            f"Unknown or unsupported model '{cleaned}'. Configure it in config/models.json."
        )

    def is_supported_model(self, model_id: str) -> bool:
        """Return True if model_id exists and is enabled in models.json."""
        try:
            self.get_model_info(model_id)
            return True
        except ModelNotFoundError:
            return False

    def load_pricing_raw(self) -> Dict[str, Any]:
        """Load and validate raw pricing JSON structure."""
        if not self.pricing_path.exists():
            raise ConfigurationError(
                f"Pricing configuration file not found: {self.pricing_path.name}"
            )
        try:
            raw = json.loads(self.pricing_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigurationError(
                f"Malformed JSON in {self.pricing_path.name}: {exc}"
            ) from exc

        if not isinstance(raw, dict):
            raise ConfigurationError("pricing.json must be a JSON object.")

        currency = str(raw.get("currency") or "").strip().upper()
        if currency not in VALID_CURRENCIES:
            raise PricingError(
                f"Unsupported or invalid currency '{currency}'. Allowed: {sorted(VALID_CURRENCIES)}"
            )

        price_unit = raw.get("price_unit")
        if price_unit != "per_million_tokens":
            raise PricingError(
                "pricing.json 'price_unit' must be 'per_million_tokens'."
            )

        models_map = raw.get("models")
        if not isinstance(models_map, dict):
            raise ConfigurationError("pricing.json 'models' must be a JSON object.")

        # Validate every configured pricing entry eagerly to catch corruption early.
        for model_id, entry in models_map.items():
            if not isinstance(entry, dict):
                raise PricingError(f"Pricing entry for '{model_id}' must be an object.")
            parse_optional_rate(entry.get("input_rate"), f"{model_id}.input_rate")
            parse_optional_rate(entry.get("output_rate"), f"{model_id}.output_rate")
            pricing_type = str(
                entry.get("status") or entry.get("pricing_type") or "unconfigured"
            )
            if pricing_type not in VALID_PRICING_TYPES:
                raise PricingError(
                    f"Invalid pricing status '{pricing_type}' for '{model_id}'."
                )

        return raw

    def get_model_pricing(self, model_id: str) -> ModelPricing:
        """Resolve pricing for a given model ID without ever fabricating missing rates."""
        raw = self.load_pricing_raw()
        currency = str(raw["currency"]).upper()
        price_unit = str(raw["price_unit"])
        models_map: Dict[str, Any] = raw["models"]
        cleaned = (model_id or "").strip()

        entry = models_map.get(cleaned)
        if entry is None:
            return ModelPricing(
                model_id=cleaned,
                currency=currency,
                price_unit=price_unit,
                input_rate=None,
                output_rate=None,
                pricing_source=None,
                last_verified=None,
                pricing_type="unconfigured",
                warnings=[
                    f"No pricing entry found for model '{cleaned}' in config/pricing.json."
                ],
            )

        input_rate = parse_optional_rate(entry.get("input_rate"), "input_rate")
        output_rate = parse_optional_rate(entry.get("output_rate"), "output_rate")
        pricing_source = entry.get("pricing_source")
        last_verified = entry.get("last_verified")
        pricing_type = str(
            entry.get("status") or entry.get("pricing_type") or "unconfigured"
        )

        if pricing_type in {"unconfigured", "unverified"} and (
            input_rate is not None or output_rate is not None
        ):
            pricing_type = "user-configured"
        elif input_rate is None and output_rate is None and pricing_type == "verified":
            pricing_type = "unverified"

        warnings: List[str] = []
        if input_rate is None:
            warnings.append(f"Missing input_rate for '{cleaned}'.")
        if output_rate is None:
            warnings.append(f"Missing output_rate for '{cleaned}'.")
        if input_rate is not None and output_rate is not None:
            if pricing_type == "illustrative":
                warnings.append(
                    f"Pricing for '{cleaned}' is marked illustrative, not verified provider pricing."
                )
            elif pricing_type == "user-configured":
                warnings.append(
                    f"Pricing for '{cleaned}' is user-configured; verify against official Groq billing rates."
                )

        return ModelPricing(
            model_id=cleaned,
            currency=currency,
            price_unit=price_unit,
            input_rate=input_rate,
            output_rate=output_rate,
            pricing_source=str(pricing_source) if pricing_source else None,
            last_verified=str(last_verified) if last_verified else None,
            pricing_type=pricing_type,
            warnings=warnings,
        )

    def list_all_pricing(self, enabled_only: bool = False) -> Dict[str, ModelPricing]:
        """Return ModelPricing objects for configured models in models.json and pricing.json."""
        if enabled_only:
            enabled_ids = [m.id for m in self.load_models(include_disabled=False)]
            return {mid: self.get_model_pricing(mid) for mid in enabled_ids}

        raw = self.load_pricing_raw()
        model_ids = list(raw["models"].keys())
        try:
            for m in self.load_models(include_disabled=True):
                if m.id not in model_ids:
                    model_ids.append(m.id)
        except ConfigurationError:
            pass
        return {mid: self.get_model_pricing(mid) for mid in model_ids}

    def update_model_pricing(
        self,
        model_id: str,
        input_rate: Any,
        output_rate: Any,
        *,
        pricing_type: str = "user-configured",
        pricing_source: Optional[str] = None,
        last_verified: Optional[str] = None,
        currency: Optional[str] = None,
    ) -> ModelPricing:
        """Validate and persist updated pricing for a model into config/pricing.json."""
        cleaned_id = (model_id or "").strip()
        if not cleaned_id:
            raise PricingError("Model ID cannot be empty when updating pricing.")

        if pricing_type not in VALID_PRICING_TYPES:
            raise PricingError(
                f"Invalid pricing_type '{pricing_type}'. Must be one of {sorted(VALID_PRICING_TYPES)}."
            )

        parsed_in = parse_optional_rate(input_rate, "input_rate")
        parsed_out = parse_optional_rate(output_rate, "output_rate")

        if pricing_type == "verified" and (parsed_in is None or parsed_out is None):
            raise PricingError(
                "Verified pricing requires both input_rate and output_rate."
            )

        if parsed_in is None and parsed_out is None:
            effective_type = "unverified"
        else:
            effective_type = (
                "user-configured"
                if pricing_type in {"unconfigured", "unverified"}
                else pricing_type
            )

        raw = self.load_pricing_raw()

        if currency is not None:
            upper_currency = currency.strip().upper()
            if upper_currency not in VALID_CURRENCIES:
                raise PricingError(
                    f"Unsupported currency '{upper_currency}'. Allowed: {sorted(VALID_CURRENCIES)}"
                )
            raw["currency"] = upper_currency

        existing_display = None
        if cleaned_id in raw["models"] and isinstance(raw["models"][cleaned_id], dict):
            existing_display = raw["models"][cleaned_id].get("display_name")

        raw["models"][cleaned_id] = {
            "display_name": existing_display or cleaned_id,
            "input_rate": float(parsed_in) if parsed_in is not None else None,
            "output_rate": float(parsed_out) if parsed_out is not None else None,
            "pricing_source": pricing_source.strip() if pricing_source else None,
            "last_verified": last_verified.strip() if last_verified else None,
            "status": effective_type,
        }

        self._save_pricing_raw(raw)
        return self.get_model_pricing(cleaned_id)

    def update_currency(self, currency: str) -> str:
        """Validate and save the active pricing currency."""
        upper_currency = (currency or "").strip().upper()
        if upper_currency not in VALID_CURRENCIES:
            raise PricingError(
                f"Unsupported currency '{upper_currency}'. Allowed: {sorted(VALID_CURRENCIES)}"
            )
        raw = self.load_pricing_raw()
        raw["currency"] = upper_currency
        self._save_pricing_raw(raw)
        return upper_currency

    def add_model(
        self,
        model_id: str,
        display_name: str,
        family: str = "custom",
        tokenizer_type: str = "unverified_local",
        notes: str = "",
        provider: str = "groq",
        availability_status: str = "unverified",
    ) -> ModelConfig:
        """Add or enable a configurable model ID in config/models.json."""
        cleaned_id = (model_id or "").strip()
        if not cleaned_id or any(ch.isspace() for ch in cleaned_id):
            raise ConfigurationError(
                "Model ID must be non-empty and contain no whitespace."
            )
        avail = (availability_status or "unverified").strip()
        if avail not in VALID_AVAILABILITY_STATUSES:
            raise ConfigurationError(
                f"Invalid availability_status '{avail}'. Allowed: {sorted(VALID_AVAILABILITY_STATUSES)}"
            )

        raw = json.loads(self.models_path.read_text(encoding="utf-8"))
        models_list = raw.setdefault("models", [])
        for existing in models_list:
            if existing.get("id") == cleaned_id:
                existing["display_name"] = display_name.strip() or cleaned_id
                existing["provider"] = (provider or "groq").strip()
                existing["family"] = family.strip() or "custom"
                existing["tokenizer_type"] = tokenizer_type.strip() or "unknown"
                existing["availability_status"] = avail
                existing["enabled"] = True
                existing["notes"] = notes.strip()
                break
        else:
            models_list.append(
                {
                    "id": cleaned_id,
                    "display_name": display_name.strip() or cleaned_id,
                    "provider": (provider or "groq").strip(),
                    "family": family.strip() or "custom",
                    "tokenizer_type": tokenizer_type.strip() or "unknown",
                    "exact_local_tokenizer_available": False,
                    "availability_status": avail,
                    "enabled": True,
                    "notes": notes.strip(),
                }
            )
        self.models_path.write_text(
            json.dumps(raw, indent=2) + "\n", encoding="utf-8"
        )

        # Ensure an unconfigured slot exists in pricing.json without inventing rates.
        pricing_raw = self.load_pricing_raw()
        if cleaned_id not in pricing_raw["models"]:
            pricing_raw["models"][cleaned_id] = {
                "input_rate": None,
                "output_rate": None,
                "pricing_source": None,
                "last_verified": None,
                "pricing_type": "unconfigured",
            }
            self._save_pricing_raw(pricing_raw)

        return self.get_model_info(cleaned_id)

    def set_model_enabled(self, model_id: str, enabled: bool) -> ModelConfig:
        """Enable or disable a model in config/models.json without editing code."""
        cleaned_id = (model_id or "").strip()
        if not cleaned_id:
            raise ConfigurationError("Model ID cannot be empty.")
        raw = json.loads(self.models_path.read_text(encoding="utf-8"))
        for entry in raw.get("models", []):
            if entry.get("id") == cleaned_id:
                entry["enabled"] = bool(enabled)
                self.models_path.write_text(
                    json.dumps(raw, indent=2) + "\n", encoding="utf-8"
                )
                return ModelConfig(
                    id=cleaned_id,
                    display_name=str(entry.get("display_name") or cleaned_id),
                    family=str(entry.get("family") or "unknown"),
                    tokenizer_type=str(entry.get("tokenizer_type") or "unknown"),
                    provider=str(entry.get("provider") or raw.get("provider") or "groq"),
                    exact_local_tokenizer_available=bool(
                        entry.get("exact_local_tokenizer_available", False)
                    ),
                    availability_status=str(entry.get("availability_status") or "unverified"),
                    enabled=bool(enabled),
                    notes=str(entry.get("notes") or ""),
                )
        raise ModelNotFoundError(
            f"Model '{cleaned_id}' not found in config/models.json."
        )

    def set_model_availability(
        self, model_id: str, availability_status: str
    ) -> ModelConfig:
        """Update availability_status for a model in config/models.json."""
        cleaned_id = (model_id or "").strip()
        avail = (availability_status or "").strip()
        if avail not in VALID_AVAILABILITY_STATUSES:
            raise ConfigurationError(
                f"Invalid availability_status '{avail}'. Allowed: {sorted(VALID_AVAILABILITY_STATUSES)}"
            )
        raw = json.loads(self.models_path.read_text(encoding="utf-8"))
        for entry in raw.get("models", []):
            if entry.get("id") == cleaned_id:
                entry["availability_status"] = avail
                self.models_path.write_text(
                    json.dumps(raw, indent=2) + "\n", encoding="utf-8"
                )
                return self.get_model_info(cleaned_id)
        raise ModelNotFoundError(
            f"Model '{cleaned_id}' not found in config/models.json."
        )

    def replace_model(
        self,
        old_model_id: str,
        new_model_id: str,
        *,
        display_name: Optional[str] = None,
        family: str = "custom",
        tokenizer_type: str = "unverified_local",
        notes: str = "",
    ) -> ModelConfig:
        """Replace a deprecated or unsupported model ID in config/models.json.

        Never invents pricing for the replacement model: initializes input_rate and
        output_rate as null until explicitly configured by the user.
        """
        old_id = (old_model_id or "").strip()
        new_id = (new_model_id or "").strip()
        if not old_id or not new_id:
            raise ConfigurationError("Both old and new model IDs must be non-empty.")

        raw = json.loads(self.models_path.read_text(encoding="utf-8"))
        models_list = raw.get("models", [])
        found = False
        for entry in models_list:
            if entry.get("id") == old_id:
                entry["id"] = new_id
                entry["display_name"] = (display_name or new_id).strip()
                entry["family"] = family.strip() or "custom"
                entry["tokenizer_type"] = tokenizer_type.strip() or "unverified_local"
                entry["exact_local_tokenizer_available"] = False
                entry["enabled"] = True
                entry["notes"] = notes.strip()
                found = True
                break
        if not found:
            raise ModelNotFoundError(
                f"Model '{old_id}' not found in config/models.json."
            )

        self.models_path.write_text(
            json.dumps(raw, indent=2) + "\n", encoding="utf-8"
        )

        pricing_raw = self.load_pricing_raw()
        pricing_raw["models"].pop(old_id, None)
        if new_id not in pricing_raw["models"]:
            pricing_raw["models"][new_id] = {
                "input_rate": None,
                "output_rate": None,
                "pricing_source": None,
                "last_verified": None,
                "pricing_type": "unconfigured",
            }
        self._save_pricing_raw(pricing_raw)
        return self.get_model_info(new_id)

    def _save_pricing_raw(self, raw: Dict[str, Any]) -> None:
        self.pricing_path.parent.mkdir(parents=True, exist_ok=True)
        self.pricing_path.write_text(
            json.dumps(raw, indent=2) + "\n", encoding="utf-8"
        )
