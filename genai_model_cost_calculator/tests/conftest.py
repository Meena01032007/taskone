"""Shared pytest configuration and isolated temporary two-model config fixtures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pricing_manager import PricingManager


@pytest.fixture()
def temp_pricing_manager(tmp_path: Path) -> PricingManager:
    """Create an isolated PricingManager backed by temporary two-model JSON files."""
    models_data = {
        "provider": "groq",
        "models": [
            {
                "id": "openai/gpt-oss-120b",
                "display_name": "GPT-OSS 120B",
                "provider": "groq",
                "family": "gpt-oss",
                "tokenizer_type": "gpt_oss_unverified_local",
                "exact_local_tokenizer_available": False,
                "availability_status": "needs_account_check",
                "enabled": True,
            },
            {
                "id": "qwen/qwen3.6-27b",
                "display_name": "Qwen 3.6 27B",
                "provider": "groq",
                "family": "qwen",
                "tokenizer_type": "qwen_unverified_local",
                "exact_local_tokenizer_available": False,
                "availability_status": "needs_verification",
                "enabled": True,
            },
        ],
    }
    pricing_data = {
        "currency": "USD",
        "price_unit": "per_million_tokens",
        "models": {
            "openai/gpt-oss-120b": {
                "display_name": "GPT-OSS 120B",
                "input_rate": 0.33,
                "output_rate": 0.71,
                "pricing_source": "Official Groq Documentation (console.groq.com/docs/models)",
                "last_verified": "2026-12-13",
                "status": "verified",
            },
            "qwen/qwen3.6-27b": {
                "display_name": "Qwen 3.6 27B",
                "input_rate": None,
                "output_rate": None,
                "pricing_source": None,
                "last_verified": None,
                "status": "unverified",
            },
        },
    }

    models_file = tmp_path / "models.json"
    pricing_file = tmp_path / "pricing.json"
    models_file.write_text(json.dumps(models_data, indent=2), encoding="utf-8")
    pricing_file.write_text(json.dumps(pricing_data, indent=2), encoding="utf-8")
    return PricingManager(pricing_path=pricing_file, models_path=models_file)
