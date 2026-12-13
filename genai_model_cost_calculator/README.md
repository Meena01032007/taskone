# GenAI Model Cost Calculator — GPT-OSS 120B vs Qwen 3.6 27B

**Two-Model AI Cost Comparison & Usage Analytics Platform (Luminous Sage UI)**

A modular Python + Streamlit application built specifically to compare **GPT-OSS 120B** (`openai/gpt-oss-120b`) and **Qwen 3.6 27B** (`qwen/qwen3.6-27b`) on Groq using deterministic `Decimal` cost arithmetic, provider-reported token extraction, Pydantic output validation, and a Luminous Sage user interface designed for non-technical users.

---

## 1. Selected Models (Strict Two-Model Scope)

This application compares **only** these two models:

| Model Position | Display Name | Provider | Model ID | Official Docs / Pricing Verification |
|---|---|---|---|---|
| **Model 1** | GPT-OSS 120B | Groq | `openai/gpt-oss-120b` | Confirmed in official Groq docs (`console.groq.com/docs/models`): **$0.33 / 1M input**, **$0.71 / 1M output** (`verified`). Live account access still requires verification with your `GROQ_API_KEY`. |
| **Model 2** | Qwen 3.6 27B | Groq | `qwen/qwen3.6-27b` | **Needs Verification**: Current Groq documentation lists `qwen/qwen3.8-27b` rather than `qwen/qwen3.6-27b`. Per strict non-substitution and non-fabrication rules, `qwen/qwen3.6-27b` is preserved with `input_rate: null`, `output_rate: null`, and `status: "unverified"` (`Pricing unavailable`) until verified or manually configured. |

No Llama models or third comparison models are included.

---

## 2. Features

- **7-Section Luminous Sage Experience**: **Overview**, **AI Playground**, **Calculate**, **Compare GPT & Qwen**, **Spending Forecast**, **Savings**, and **Settings**.
- **Real Groq Integration**: Sends prompts to either selected model via the official `groq` Python SDK and extracts authoritative `prompt_tokens`, `completion_tokens`, and `total_tokens`.
- **Two-Model Comparison**: Evaluates `GPT-OSS 120B` and `Qwen 3.6 27B` using identical input/output assumptions with visual comparison bars, a structured comparison matrix, cost difference, percentage difference, and strict missing-pricing protection (no winner declared until both models have valid pricing).
- **Interactive Cost Calculator & Spending Forecast**: Calculates `Sending Cost`, `Response Cost`, `Cost Per Request`, and `Total Cost` across `100`, `1,000`, `10,000`, and custom request counts plus daily, 30-day monthly, and 365-day annual forecasts.
- **Savings Analysis**: Dynamically identifies whichever of `GPT-OSS 120B` or `Qwen 3.6 27B` is cheaper for the user's workload and reports absolute, percentage, monthly (30-day), and annual (365-day) differences.
- **User-Friendly Interface**: Visible UI uses plain wording (`Text Sent`, `Text Received`, `Sending Cost`, `Response Cost`, `Actual Usage`) while keeping JSON diagnostics and automated test execution inside a discreet **Advanced Diagnostics & Export** panel.

---

## 3. Architecture & Folder Structure

```text
genai_model_cost_calculator/
│
├── .streamlit/config.toml        # Luminous Sage theme settings
├── app.py                        # Streamlit UI (7 sections + scroll animations)
├── config/
│   ├── models.json               # Fixed two-model configuration
│   └── pricing.json              # Verified / unverified per-million pricing
├── prompts/
│   ├── cost_prompt_v1.txt        # Versioned explanation prompt
│   └── prompt_versions.json
├── src/
│   ├── ai_engine.py              # Groq SDK wrapper + model availability check
│   ├── calculator.py             # Decimal cost, comparison, forecast, savings
│   ├── error_handler.py          # Typed errors + secret redaction
│   ├── output_formatter.py       # Pydantic formatting + deterministic fallback
│   ├── pricing_manager.py        # JSON config loader, validator, and saver
│   ├── token_counter.py          # Method A (approx) & Method B (actual usage)
│   └── validator.py              # Pydantic v2 output & prompt schemas
├── tests/
│   ├── conftest.py
│   ├── test_ai_engine.py
│   ├── test_calculator.py
│   ├── test_security.py
│   ├── test_token_counter.py
│   └── test_validator.py
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── IMPLEMENTATION_NOTES.md
```

---

## 4. Groq API Integration & Environment Setup

1. Create and activate a virtual environment inside `genai_model_cost_calculator/`:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and enter your Groq key:
   ```env
   GROQ_API_KEY=your_key_here
   ```
3. `.env` is excluded from Git by `.gitignore` and never exposed in logs, UI, or error messages.
4. Use **Settings → Verify Both Models Now** inside the app to check live availability of `openai/gpt-oss-120b` and `qwen/qwen3.6-27b` against your Groq account (`client.models.list()`).

---

## 5. Token Accounting Methodology

- **Method A — Pre-Request Estimation (`Approximate Text Usage`)**: Runs before calling Groq when a user clicks **Approximate Text Usage**. Clearly labeled as an approximate estimate because exact offline tokenizers are not bundled.
- **Method B — Actual API Usage (`Actual Usage`)**: Extracts `response.usage.prompt_tokens`, `response.usage.completion_tokens`, and `response.usage.total_tokens` after a Groq reply. If omitted by the provider, the UI displays **Usage unavailable** and never invents counts or substitutes Method A estimates.

---

## 6. Cost Calculation Methodology

All financial math executes deterministically in Python (`src/calculator.py`) using `decimal.Decimal`:

- `Input Cost = (Input Tokens × Input Rate) / 1,000,000`
- `Output Cost = (Output Tokens × Output Rate) / 1,000,000`
- `Cost Per Request = Input Cost + Output Cost`
- `Total Cost = Cost Per Request × Number Of Requests`
- `Daily Cost = Cost Per Request × Average Requests Per Day`
- `Monthly Cost = Daily Cost × 30` (30-day month)
- `Annual Cost = Daily Cost × 365` (365-day year)

### Worked Example Using Verified `GPT-OSS 120B` Rates
With `openai/gpt-oss-120b` verified at `$0.33 / 1M` input and `$0.71 / 1M` output for `1,000` input tokens and `500` output tokens:
- `Input Cost = (1,000 × 0.33) / 1,000,000 = $0.000330`
- `Output Cost = (500 × 0.71) / 1,000,000 = $0.000355`
- `Cost Per Request = $0.000685`
- `1,000 Requests = $0.685000`

### Missing Pricing & Two-Model Comparison Rules
- If either `input_rate` or `output_rate` is `null` (as is currently the case for `qwen/qwen3.6-27b`), monetary totals are `None`, the UI displays **Pricing unavailable** (never `$0.00`), and **Compare GPT & Qwen** / **Savings** do not declare a cheaper winner until both models have valid configured prices.

---

## 7. Security & Validation

- **Pydantic Validation (`src/validator.py`)**: Enforces non-negative token counts, `total_tokens == input_tokens + output_tokens`, valid non-negative monetary values, and refuses `status="success"` if usage or pricing is missing.
- **Prompt Injection Resistance**: User text is isolated inside `<USER_PROMPT>` / `<UNTRUSTED_DATA>` delimiters; the LLM never computes or modifies pricing.
- **Secret Redaction (`src/error_handler.py`)**: Strips `gsk_*`, `GROQ_API_KEY=...`, and `Bearer` tokens from all logs and error messages.

---

## 8. Running & Testing

Launch the application:
```powershell
streamlit run app.py
```

Run the automated Pytest suite (Groq API calls are mocked; no paid live requests required):
```powershell
pytest -v
```

---

## 9. Limitations

- `qwen/qwen3.6-27b` could not be verified in current Groq model/pricing documentation (which lists `qwen/qwen3.8-27b`), so its prices remain `null` (`Pricing unavailable`) and its live availability status is `needs_verification` until checked on your Groq account.
- Pre-request token counts are approximate estimates rather than exact provider tokenization.
- Session request history lives in Streamlit memory (`st.session_state`) without a database in V1.
