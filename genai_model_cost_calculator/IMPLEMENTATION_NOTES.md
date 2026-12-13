# Implementation Notes — Two-Model GenAI Cost Calculator

## 1. Selected Models & Configuration Scope

The project enforces a strict two-model configuration in `config/models.json` and `config/pricing.json`:
1. **GPT-OSS 120B** (`openai/gpt-oss-120b`, provider `groq`): Verified against official Groq documentation (`console.groq.com/docs/models`) at **$0.33 per 1M input tokens** and **$0.71 per 1M output tokens** (`status: "verified"`, `last_verified: "2026-12-13"`).
2. **Qwen 3.6 27B** (`qwen/qwen3.6-27b`, provider `groq`): Current Groq documentation lists `qwen/qwen3.8-27b` instead of `qwen/qwen3.6-27b`. Following strict non-substitution and non-fabrication rules, `qwen/qwen3.6-27b` retains its configured slot with `input_rate: null`, `output_rate: null`, `status: "unverified"`, and `availability_status: "needs_verification"`.

## 2. Groq Integration & Availability Verification

- Implemented in `src/ai_engine.py` (`GroqAIEngine`).
- Reads `GROQ_API_KEY` via `python-dotenv` without exposing credentials in code, UI, logs, or errors.
- `verify_model_supported(model_id)` queries `client.models.list()` so users can confirm live model availability on their Groq account directly from **Settings**.
- Groq `400`/`404` `model_not_found`, `decommissioned`, or `deprecated` responses map to a non-retryable `ModelNotFoundError` rather than falling back to another model.

## 3. Token Accounting & Cost Engine

- **Method A (`estimate_tokens_pre_request`)**: Clearly labeled approximate pre-request sizing (`Approximate Text Usage`).
- **Method B (`extract_actual_usage`)**: Extracts authoritative `prompt_tokens`, `completion_tokens`, and `total_tokens` from `response.usage`, reporting `Usage unavailable` if omitted.
- **Deterministic Math (`src/calculator.py`)**: Uses `decimal.Decimal` for `calculate_cost()`, `calculate_bulk_projection()` (100 / 1,000 / 10,000 / custom + daily / 30-day monthly / 365-day annual), and `calculate_savings_analysis()` (supporting savings in either direction between GPT-OSS 120B and Qwen 3.6 27B).
- Missing pricing (`None`) always yields `Pricing unavailable` and prevents declaring a cheaper winner.

## 4. Luminous Sage UI & Non-Technical Language

- Styled in `.streamlit/config.toml` and `app.py` with creamy white, ivory, pale mint, deep sage, and luminous emerald glass surfaces, `IntersectionObserver` scroll reveals, scroll progress bar, subtle orb parallax, and `prefers-reduced-motion` support.
- All visible labels across the 7 navigation sections (**Overview**, **AI Playground**, **Calculate**, **Compare GPT & Qwen**, **Spending Forecast**, **Savings**, **Settings**) avoid developer terminology, while structured JSON report export and the Pytest runner sit inside the collapsed **Advanced Diagnostics & Export** expander.

## 5. Security & Validation

- `src/validator.py` (`StructuredCostOutput`) validates token consistency and blocks `status="success"` if usage or pricing is missing.
- `src/error_handler.py` redacts `gsk_*`, `GROQ_API_KEY=...`, and `Bearer` patterns.
- User prompts are isolated from system instructions (`prompts/cost_prompt_v1.txt`) so prompt injection cannot alter pricing configuration or calculations.

## 6. Automated Testing

Implemented in `tests/` with mocked Groq SDK responses:
- `tests/test_calculator.py`: GPT-OSS 120B input/output/total costs, Qwen 3.6 27B missing & configured costs, two-model comparison, cheapest model selection, bidirectional savings analysis, bulk projections, negative rate rejection, zero tokens, 1,000,000-request volume, and `Decimal` precision.
- `tests/test_ai_engine.py`: Mocked Groq completion, `usage` extraction, `model_not_found` error handling, `verify_model_supported()`, and deterministic explanation fallback.
- `tests/test_validator.py`, `tests/test_token_counter.py`, `tests/test_security.py`: Schema enforcement, pre-request vs actual token separation, secret redaction, and prompt-injection resistance.
