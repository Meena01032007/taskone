"""Luminous Sage — Two-Model AI Cost Studio (GPT-OSS 120B vs Qwen 3.6 27B)."""

from __future__ import annotations

import html
import subprocess
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.ai_engine import GroqAIEngine, PromptManager, check_api_configuration
from src.calculator import (
    CostBreakdown,
    calculate_bulk_projection,
    calculate_cost,
    calculate_savings_analysis,
    format_decimal_cost,
    summarize_conversation_usage,
)
from src.error_handler import AppError, build_safe_error_report
from src.output_formatter import FormattedAssessmentResult, format_structured_result
from src.pricing_manager import ModelConfig, ModelPricing, PricingManager
from src.token_counter import ActualTokenUsage
from src.validator import validate_user_prompt

GPT_MODEL_ID = "openai/gpt-oss-120b"
QWEN_MODEL_ID = "qwen/qwen3.6-27b"

st.set_page_config(
    page_title="GenAI Model Cost Calculator",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

LUMINOUS_SAGE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    --ls-ivory: #FAFBF8;
    --ls-cream: #FFFFFF;
    --ls-mint: #EFF8F2;
    --ls-sage-pale: #E3F2E9;
    --ls-primary: #21A066;
    --ls-emerald: #10B981;
    --ls-sage-deep: #183929;
    --ls-sage-mid: #2C5943;
    --ls-sage-soft: #547664;
    --ls-border: rgba(33, 160, 102, 0.16);
    --ls-border-glow: rgba(33, 160, 102, 0.36);
    --ls-glass: rgba(255, 255, 255, 0.80);
    --ls-glass-mint: rgba(239, 248, 242, 0.78);
    --ls-shadow: 0 18px 46px rgba(24, 57, 41, 0.06), 0 2px 10px rgba(33, 160, 102, 0.05);
    --ls-glow: 0 0 42px rgba(52, 211, 153, 0.18);
}

html {
    scroll-behavior: smooth;
}

.stApp {
    background:
        radial-gradient(circle at 8% 4%, rgba(167, 243, 208, 0.36) 0%, transparent 40%),
        radial-gradient(circle at 90% 14%, rgba(209, 250, 229, 0.50) 0%, transparent 38%),
        radial-gradient(circle at 18% 55%, rgba(227, 242, 233, 0.52) 0%, transparent 44%),
        radial-gradient(circle at 84% 82%, rgba(187, 247, 208, 0.30) 0%, transparent 42%),
        linear-gradient(180deg, #FAFBF8 0%, #F4FAF6 50%, #FAFBF8 100%);
    color: var(--ls-sage-deep);
    font-family: 'Plus Jakarta Sans', 'Manrope', -apple-system, BlinkMacSystemFont, sans-serif;
    overflow-x: hidden;
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: rgba(250, 251, 248, 0.65);
    backdrop-filter: blur(12px);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 5rem;
    max-width: 1240px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #F3FAF5 0%, #FFFFFF 100%);
    border-right: 1px solid var(--ls-border);
}

h1, h2, h3, h4, .ls-display {
    font-family: 'Manrope', 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--ls-sage-deep);
    letter-spacing: -0.025em;
}
p, li, label, span, div {
    font-family: 'Plus Jakarta Sans', 'Manrope', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Scroll Progress Bar */
.ls-progress-track {
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 3.5px;
    background: rgba(33, 160, 102, 0.08);
    z-index: 99999;
    pointer-events: none;
}
.ls-progress-fill {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #2C5943 0%, #21A066 55%, #58D89C 100%);
    box-shadow: 0 0 12px rgba(33, 160, 102, 0.45);
    transition: width 0.12s ease-out;
}

/* Ambient Sage Orbs */
.ls-orb {
    position: fixed;
    border-radius: 9999px;
    pointer-events: none;
    z-index: 0;
    filter: blur(52px);
    opacity: 0.44;
    transition: transform 0.25s ease-out;
}
.ls-orb-1 {
    width: 360px;
    height: 360px;
    top: 4%;
    right: -70px;
    background: radial-gradient(circle, rgba(110, 231, 183, 0.55) 0%, rgba(209, 250, 229, 0) 72%);
}
.ls-orb-2 {
    width: 300px;
    height: 300px;
    bottom: 8%;
    left: -60px;
    background: radial-gradient(circle, rgba(167, 243, 208, 0.52) 0%, rgba(239, 248, 242, 0) 72%);
}

/* Top Glass Navigation Bar */
.ls-nav-shell {
    position: sticky;
    top: 0.65rem;
    z-index: 999;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 0.6rem 1rem 0.6rem 1.25rem;
    background: rgba(255, 255, 255, 0.82);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--ls-border);
    border-radius: 9999px;
    box-shadow: 0 12px 34px rgba(24, 57, 41, 0.07);
    margin-bottom: 2rem;
}
.ls-brand {
    display: inline-flex;
    align-items: center;
    gap: 0.6rem;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    font-size: 0.96rem;
    color: var(--ls-sage-deep);
    white-space: nowrap;
}
.ls-brand-gem {
    width: 26px;
    height: 26px;
    border-radius: 9px;
    background: linear-gradient(135deg, #2EC47F 0%, #1B6B46 100%);
    box-shadow: 0 4px 12px rgba(33, 160, 102, 0.34);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF;
    font-size: 0.82rem;
}
.ls-nav-links {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.25rem;
}
.ls-nav-links a {
    text-decoration: none;
    color: var(--ls-sage-mid);
    font-size: 0.84rem;
    font-weight: 600;
    padding: 0.45rem 0.85rem;
    border-radius: 9999px;
    transition: all 0.24s ease;
    min-height: 36px;
    display: inline-flex;
    align-items: center;
}
.ls-nav-links a:hover, .ls-nav-links a.is-active {
    background: linear-gradient(135deg, #24AA6D 0%, #2C5943 100%);
    color: #FFFFFF;
    box-shadow: 0 4px 14px rgba(33, 160, 102, 0.28);
}

/* Hero Section */
.ls-hero-wrap {
    position: relative;
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.92) 0%, rgba(239, 248, 242, 0.88) 100%);
    backdrop-filter: blur(22px);
    -webkit-backdrop-filter: blur(22px);
    border: 1px solid rgba(33, 160, 102, 0.20);
    border-radius: 30px;
    padding: 2.7rem 2.7rem;
    box-shadow: var(--ls-shadow), var(--ls-glow);
    overflow: hidden;
    margin-bottom: 1.5rem;
}
.ls-hero-grid {
    display: grid;
    grid-template-columns: 1.25fr 0.95fr;
    gap: 2.2rem;
    align-items: center;
}
.ls-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.36rem 0.95rem;
    border-radius: 9999px;
    background: rgba(33, 160, 102, 0.10);
    border: 1px solid rgba(33, 160, 102, 0.22);
    color: var(--ls-sage-mid);
    font-size: 0.82rem;
    font-weight: 700;
    margin-bottom: 1.15rem;
}
.ls-dot {
    width: 8px;
    height: 8px;
    border-radius: 9999px;
    background: #21A066;
    box-shadow: 0 0 10px rgba(33, 160, 102, 0.7);
}
.ls-hero-h1 {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(2.3rem, 4.3vw, 3.55rem);
    font-weight: 800;
    line-height: 1.06;
    letter-spacing: -0.03em;
    color: var(--ls-sage-deep);
    margin: 0 0 0.9rem 0;
}
.ls-hero-h1 .ls-accent-grad {
    background: linear-gradient(120deg, #1B6B46 0%, #24AA6D 55%, #3ECF8E 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.ls-hero-sub {
    font-size: 1.10rem;
    line-height: 1.65;
    color: var(--ls-sage-soft);
    max-width: 50ch;
    margin: 0 0 1.6rem 0;
}
.ls-cta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.85rem;
    align-items: center;
}
.ls-cta-primary, .ls-cta-secondary {
    text-decoration: none;
    font-weight: 700;
    font-size: 0.95rem;
    padding: 0.82rem 1.55rem;
    border-radius: 9999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-height: 46px;
    transition: all 0.26s cubic-bezier(0.22, 1, 0.36, 1);
}
.ls-cta-primary {
    background: linear-gradient(135deg, #24AA6D 0%, #1B6B46 100%);
    color: #FFFFFF !important;
    box-shadow: 0 12px 26px rgba(33, 160, 102, 0.28);
}
.ls-cta-primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 16px 34px rgba(33, 160, 102, 0.36);
}
.ls-cta-secondary {
    background: rgba(255, 255, 255, 0.88);
    color: var(--ls-sage-deep) !important;
    border: 1px solid var(--ls-border-glow);
    box-shadow: 0 6px 16px rgba(24, 57, 41, 0.05);
}
.ls-cta-secondary:hover {
    transform: translateY(-2px);
    background: #EFF8F2;
    border-color: var(--ls-primary);
}

/* Two-Model Hero Snapshot Panel */
.ls-art-panel {
    position: relative;
    background: linear-gradient(155deg, rgba(255, 255, 255, 0.90) 0%, rgba(227, 242, 233, 0.76) 100%);
    border: 1px solid rgba(33, 160, 102, 0.22);
    border-radius: 24px;
    padding: 1.5rem;
    box-shadow: 0 20px 44px rgba(24, 57, 41, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.9);
    display: flex;
    flex-direction: column;
    gap: 0.9rem;
}
.ls-duo-card {
    background: rgba(255, 255, 255, 0.86);
    border: 1px solid rgba(33, 160, 102, 0.16);
    border-radius: 16px;
    padding: 0.9rem 1.05rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
}
.ls-duo-title {
    font-weight: 800;
    color: var(--ls-sage-deep);
    font-size: 0.98rem;
}
.ls-duo-sub {
    font-size: 0.82rem;
    color: var(--ls-sage-soft);
    margin-top: 0.15rem;
}

/* Section Headers */
.ls-section-head {
    margin: 2.8rem 0 1.4rem 0;
}
.ls-section-kicker {
    display: inline-block;
    font-size: 0.80rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--ls-primary);
    margin-bottom: 0.3rem;
}
.ls-section-h2 {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(1.75rem, 2.9vw, 2.45rem);
    font-weight: 800;
    color: var(--ls-sage-deep);
    margin: 0;
    line-height: 1.15;
}
.ls-section-lead {
    font-size: 1rem;
    color: var(--ls-sage-soft);
    margin: 0.45rem 0 0 0;
    max-width: 64ch;
    line-height: 1.65;
}

/* Editorial Overview Cards */
.ls-stat-hero {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.90), rgba(239, 248, 242, 0.84));
    border: 1px solid var(--ls-border);
    border-radius: 24px;
    padding: 1.6rem 1.75rem;
    box-shadow: var(--ls-shadow);
    transition: transform 0.28s ease, box-shadow 0.28s ease;
    height: 100%;
}
.ls-stat-hero:hover {
    transform: translateY(-3px);
    box-shadow: 0 22px 48px rgba(24, 57, 41, 0.08), var(--ls-glow);
}
.ls-stat-label {
    font-size: 0.82rem;
    font-weight: 700;
    color: var(--ls-sage-soft);
    margin-bottom: 0.45rem;
}
.ls-stat-big {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(1.5rem, 2.4vw, 2.15rem);
    font-weight: 800;
    color: var(--ls-sage-deep);
    line-height: 1.14;
    animation: lsNumberPop 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.ls-stat-note {
    font-size: 0.86rem;
    color: var(--ls-sage-mid);
    margin-top: 0.45rem;
    line-height: 1.5;
}

.ls-glass-mint {
    background: var(--ls-glass-mint);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(33, 160, 102, 0.22);
    border-radius: 22px;
    padding: 1.4rem 1.6rem;
    box-shadow: var(--ls-shadow);
}

/* Reply Bubble & ChatGPT-Style Conversation Flow */
.ls-reply {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.94), rgba(239, 248, 242, 0.82));
    border: 1px solid rgba(33, 160, 102, 0.22);
    border-left: 5px solid var(--ls-primary);
    border-radius: 20px;
    padding: 1.4rem 1.6rem;
    color: var(--ls-sage-deep);
    line-height: 1.72;
    font-size: 1rem;
    box-shadow: var(--ls-shadow);
    white-space: pre-wrap;
}
.ls-chat-user-row {
    display: flex;
    justify-content: flex-end;
    margin: 0.75rem 0 0.5rem 0;
}
.ls-chat-user-bubble {
    max-width: 82%;
    background: linear-gradient(135deg, rgba(227, 242, 233, 0.94), rgba(239, 248, 242, 0.90));
    border: 1px solid rgba(33, 160, 102, 0.24);
    border-radius: 20px 20px 6px 20px;
    padding: 0.95rem 1.25rem;
    color: var(--ls-sage-deep);
    font-size: 0.98rem;
    line-height: 1.6;
    box-shadow: 0 8px 22px rgba(24, 57, 41, 0.05);
    white-space: pre-wrap;
    word-break: break-word;
}
.ls-chat-user-tag {
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--ls-sage-soft);
    margin-bottom: 0.25rem;
}
div[data-testid="stChatMessage"] {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.92), rgba(244, 250, 246, 0.85));
    border: 1px solid var(--ls-border);
    border-left: 4px solid var(--ls-primary);
    border-radius: 20px;
    padding: 1.15rem 1.35rem;
    box-shadow: var(--ls-shadow);
    margin-bottom: 0.35rem;
}
.ls-chat-meta {
    font-size: 0.82rem;
    color: var(--ls-sage-soft);
    margin: 0.15rem 0 1.1rem 0.4rem;
    line-height: 1.5;
}

/* Visual Model Comparison Bars */
.ls-cmp-row {
    background: rgba(255, 255, 255, 0.86);
    border: 1px solid var(--ls-border);
    border-radius: 18px;
    padding: 1.1rem 1.35rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 8px 24px rgba(24, 57, 41, 0.04);
    transition: transform 0.24s ease, border-color 0.24s ease;
}
.ls-cmp-row:hover {
    transform: translateY(-2px);
    border-color: var(--ls-border-glow);
}
.ls-cmp-row.is-best {
    background: linear-gradient(135deg, rgba(239, 248, 242, 0.96) 0%, rgba(255, 255, 255, 0.94) 100%);
    border-color: rgba(33, 160, 102, 0.42);
    box-shadow: 0 12px 28px rgba(33, 160, 102, 0.12);
}
.ls-cmp-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.65rem;
}
.ls-cmp-name {
    font-weight: 800;
    font-size: 1.02rem;
    color: var(--ls-sage-deep);
}
.ls-cmp-total {
    font-weight: 800;
    font-size: 1.15rem;
    color: var(--ls-sage-deep);
}
.ls-bar-track {
    height: 10px;
    width: 100%;
    border-radius: 9999px;
    background: rgba(33, 160, 102, 0.10);
    overflow: hidden;
    margin-bottom: 0.6rem;
}
.ls-bar-fill {
    height: 100%;
    border-radius: 9999px;
    background: linear-gradient(90deg, #2C5943 0%, #21A066 65%, #4AD696 100%);
    transition: width 0.6s cubic-bezier(0.22, 1, 0.36, 1);
}
.ls-cmp-meta {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.75rem;
    font-size: 0.86rem;
    color: var(--ls-sage-soft);
}

/* Badges */
.ls-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.28rem 0.78rem;
    border-radius: 9999px;
    font-size: 0.82rem;
    font-weight: 600;
}
.ls-pill-green {
    background: rgba(16, 185, 129, 0.14);
    color: #166534;
    border: 1px solid rgba(16, 185, 129, 0.30);
}
.ls-pill-sage {
    background: rgba(44, 89, 67, 0.10);
    color: #183929;
    border: 1px solid rgba(44, 89, 67, 0.22);
}
.ls-pill-soft {
    background: #EFF8F2;
    color: #2C5943;
    border: 1px solid rgba(33, 160, 102, 0.22);
}

/* Luminous Divider */
.ls-divider {
    height: 1px;
    width: 100%;
    margin: 2.8rem 0;
    background: linear-gradient(90deg, transparent 0%, rgba(33, 160, 102, 0.30) 50%, transparent 100%);
}

/* Tactile Streamlit Widget Overrides */
div.stButton > button,
div.stDownloadButton > button,
div[data-testid="stFormSubmitButton"] > button {
    border-radius: 9999px !important;
    font-weight: 700 !important;
    font-size: 0.92rem !important;
    min-height: 44px !important;
    padding: 0.55rem 1.3rem !important;
    border: 1px solid rgba(33, 160, 102, 0.28) !important;
    background: rgba(255, 255, 255, 0.88) !important;
    color: var(--ls-sage-deep) !important;
    box-shadow: 0 5px 16px rgba(24, 57, 41, 0.05) !important;
    transition: all 0.24s cubic-bezier(0.22, 1, 0.36, 1) !important;
}
div.stButton > button:hover,
div.stDownloadButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-2px);
    border-color: var(--ls-primary) !important;
    background: #EFF8F2 !important;
    box-shadow: 0 10px 24px rgba(33, 160, 102, 0.16) !important;
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #24AA6D 0%, #1B6B46 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    box-shadow: 0 10px 24px rgba(33, 160, 102, 0.28) !important;
}
div.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #29BA77 0%, #1F7A50 100%) !important;
    box-shadow: 0 14px 30px rgba(33, 160, 102, 0.36) !important;
    color: #FFFFFF !important;
}

div[data-baseweb="textarea"] textarea,
div[data-baseweb="input"] input,
div[data-baseweb="select"] > div {
    background-color: rgba(255, 255, 255, 0.90) !important;
    border: 1px solid rgba(33, 160, 102, 0.22) !important;
    border-radius: 14px !important;
    color: var(--ls-sage-deep) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}
div[data-baseweb="textarea"] textarea:focus,
div[data-baseweb="input"] input:focus {
    border-color: var(--ls-primary) !important;
    box-shadow: 0 0 0 3px rgba(33, 160, 102, 0.16) !important;
}

div[data-testid="stForm"], div[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.78) !important;
    backdrop-filter: blur(14px);
    border: 1px solid var(--ls-border) !important;
    border-radius: 20px !important;
    box-shadow: var(--ls-shadow);
}

div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.84);
    border: 1px solid var(--ls-border);
    border-radius: 18px;
    padding: 0.95rem 1.1rem;
    box-shadow: 0 8px 22px rgba(24, 57, 41, 0.04);
    transition: transform 0.24s ease, box-shadow 0.24s ease;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 28px rgba(33, 160, 102, 0.10);
}
div[data-testid="stMetricLabel"] {
    color: var(--ls-sage-soft) !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
}
div[data-testid="stMetricValue"] {
    color: var(--ls-sage-deep) !important;
    font-family: 'Manrope', sans-serif !important;
    font-weight: 800 !important;
    animation: lsNumberPop 0.4s cubic-bezier(0.22, 1, 0.36, 1) both;
}

@keyframes lsNumberPop {
    from { opacity: 0.35; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes lsFadeUp {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}
.ls-hero-animate {
    animation: lsFadeUp 0.75s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.ls-reveal-pending {
    opacity: 0;
    transform: translateY(24px);
    transition: opacity 0.68s cubic-bezier(0.22, 1, 0.36, 1),
                transform 0.68s cubic-bezier(0.22, 1, 0.36, 1);
}
.ls-reveal-visible {
    opacity: 1 !important;
    transform: translateY(0) !important;
}
.ls-stagger-1 { transition-delay: 0.05s; }
.ls-stagger-2 { transition-delay: 0.13s; }
.ls-stagger-3 { transition-delay: 0.21s; }

@media (max-width: 960px) {
    .ls-hero-grid { grid-template-columns: 1fr; }
    .ls-nav-shell {
        border-radius: 22px;
        flex-direction: column;
        align-items: flex-start;
        padding: 0.75rem 1rem;
    }
}
@media (max-width: 640px) {
    .block-container {
        padding-top: 1rem;
        padding-left: 0.9rem;
        padding-right: 0.9rem;
    }
    .ls-hero-wrap {
        padding: 1.65rem 1.35rem;
        border-radius: 22px;
    }
    .ls-nav-links a {
        font-size: 0.80rem;
        padding: 0.35rem 0.7rem;
    }
}

@media (prefers-reduced-motion: reduce) {
    html { scroll-behavior: auto; }
    .ls-hero-animate,
    .ls-reveal-pending,
    .ls-stat-hero,
    .ls-stat-big,
    .ls-cmp-row,
    .ls-bar-fill,
    .ls-orb,
    div[data-testid="stMetricValue"] {
        animation: none !important;
        transition: none !important;
        transform: none !important;
        opacity: 1 !important;
    }
}
</style>
"""


def _inject_scroll_experience() -> None:
    """Attach progressive scroll reveals, active nav highlight, scroll progress, and subtle orb parallax."""
    components.html(
        """
        <script>
        (function() {
            try {
                const doc = window.parent.document;
                const win = window.parent;

                if (!doc.getElementById('ls-scroll-progress-track')) {
                    const track = doc.createElement('div');
                    track.id = 'ls-scroll-progress-track';
                    track.className = 'ls-progress-track';
                    const fill = doc.createElement('div');
                    fill.id = 'ls-scroll-progress-fill';
                    fill.className = 'ls-progress-fill';
                    track.appendChild(fill);
                    doc.body.appendChild(track);
                }

                const reduced = win.matchMedia && win.matchMedia('(prefers-reduced-motion: reduce)').matches;
                const revealTargets = doc.querySelectorAll('.ls-reveal-block');

                if (!reduced && 'IntersectionObserver' in win) {
                    const observer = new win.IntersectionObserver((entries) => {
                        entries.forEach((entry) => {
                            if (entry.isIntersecting) {
                                entry.target.classList.add('ls-reveal-visible');
                                observer.unobserve(entry.target);
                            }
                        });
                    }, { threshold: 0.08, rootMargin: '0px 0px -36px 0px' });

                    revealTargets.forEach((el) => {
                        const rect = el.getBoundingClientRect();
                        if (rect.top > win.innerHeight * 0.92) {
                            el.classList.add('ls-reveal-pending');
                            observer.observe(el);
                        } else {
                            el.classList.add('ls-reveal-visible');
                        }
                    });
                } else {
                    revealTargets.forEach((el) => el.classList.add('ls-reveal-visible'));
                }

                const sectionIds = ['overview', 'playground', 'calculate', 'compare', 'forecast', 'savings'];
                const updateScroll = () => {
                    const fill = doc.getElementById('ls-scroll-progress-fill');
                    const scrollTop = win.scrollY || doc.documentElement.scrollTop || 0;
                    const docHeight = Math.max(doc.documentElement.scrollHeight - win.innerHeight, 1);
                    const pct = Math.min(100, Math.max(0, (scrollTop / docHeight) * 100));
                    if (fill) fill.style.width = pct.toFixed(1) + '%';

                    if (!reduced) {
                        const orb1 = doc.querySelector('.ls-orb-1');
                        const orb2 = doc.querySelector('.ls-orb-2');
                        if (orb1) orb1.style.transform = 'translateY(' + (scrollTop * 0.05).toFixed(1) + 'px)';
                        if (orb2) orb2.style.transform = 'translateY(' + (-scrollTop * 0.04).toFixed(1) + 'px)';
                    }

                    let currentId = 'overview';
                    for (let i = 0; i < sectionIds.length; i++) {
                        const sec = doc.getElementById(sectionIds[i]);
                        if (sec && sec.getBoundingClientRect().top <= 180) {
                            currentId = sectionIds[i];
                        }
                    }
                    doc.querySelectorAll('.ls-nav-links a').forEach((link) => {
                        const href = link.getAttribute('href') || '';
                        if (href === '#' + currentId) {
                            link.classList.add('is-active');
                        } else {
                            link.classList.remove('is-active');
                        }
                    });
                };

                if (!win.__lsScrollBound) {
                    win.addEventListener('scroll', updateScroll, { passive: true });
                    win.__lsScrollBound = true;
                }
                updateScroll();
            } catch (err) {
                // Progressive enhancement fallback
            }
        })();
        </script>
        """,
        height=0,
    )


def _scroll_to_latest_chat() -> None:
    """Scroll smoothly to the latest conversation message when a new reply is added."""
    components.html(
        """
        <script>
        (function() {
            try {
                const doc = window.parent.document;
                const anchor = doc.getElementById('ls-chat-latest');
                if (anchor) {
                    anchor.scrollIntoView({ behavior: 'smooth', block: 'end' });
                }
            } catch (err) {}
        })();
        </script>
        """,
        height=0,
    )


def _init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "prompt_input": "",
        "clear_input_next_run": False,
        "scroll_to_latest_chat": False,
        "is_generating": False,
        "chat_messages": [],
        "open_token_usage_turns": set(),
        "selected_model_id": GPT_MODEL_ID,
        "request_count": 1,
        "pre_estimate": None,
        "last_response_text": None,
        "last_usage": None,
        "last_cost_breakdown": None,
        "last_formatted_result": None,
        "last_error": None,
        "last_test_output": None,
        "last_test_passed": None,
        "live_checks_two_models": None,
        "request_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _clear_prompt_callback() -> None:
    st.session_state["prompt_input"] = ""
    st.session_state["clear_input_next_run"] = False
    st.session_state["scroll_to_latest_chat"] = False
    st.session_state["chat_messages"] = []
    st.session_state["open_token_usage_turns"] = set()
    st.session_state["pre_estimate"] = None
    st.session_state["last_response_text"] = None
    st.session_state["last_usage"] = None
    st.session_state["last_cost_breakdown"] = None
    st.session_state["last_formatted_result"] = None
    st.session_state["last_error"] = None


def _friendly_price_status(pricing_type: str) -> str:
    mapping = {
        "verified": "Verified Price",
        "user-configured": "Custom Price",
        "illustrative": "Sample Price",
        "unconfigured": "Pricing unavailable",
        "unverified": "Pricing unavailable",
    }
    return mapping.get(pricing_type, "Pricing unavailable")


def _friendly_badge_html(pricing_type: str) -> str:
    if pricing_type == "verified":
        return '<span class="ls-pill ls-pill-green">● Verified Price</span>'
    if pricing_type == "user-configured":
        return '<span class="ls-pill ls-pill-sage">● Custom Price</span>'
    if pricing_type == "illustrative":
        return '<span class="ls-pill ls-pill-soft">● Sample Price</span>'
    return '<span class="ls-pill ls-pill-soft">● Pricing unavailable</span>'


def _friendly_availability(status: str) -> str:
    mapping = {
        "available": "Verified on Your Account",
        "unavailable": "Unavailable on Your Account",
        "deprecated": "Unavailable / Replaced",
        "needs_account_check": "Needs Account Check",
        "needs_verification": "Needs Verification",
        "unverified": "Needs Verification",
    }
    return mapping.get(status, "Needs Verification")


def _friendly_error_message(raw_report: Dict[str, Any]) -> str:
    err_type = raw_report.get("error_type", "")
    if err_type == "validation_error":
        return "Something needs attention: please enter a message before sending."
    if err_type == "authentication_error":
        return "Connection problem: please check your service key in Settings."
    if err_type == "rate_limit_error":
        return "The AI service is busy right now. Please wait a moment and try again."
    if err_type == "timeout_error":
        return "Connection problem: the request timed out. Please try again."
    if err_type == "connection_error":
        return "Connection problem: we could not reach the AI service. Check your internet connection."
    if err_type == "unsupported_model":
        return (
            "Model unavailable: this model is not active on your account yet. "
            "Verify availability in Settings or choose the other model."
        )
    if err_type == "empty_response_error":
        return "No reply came back from the AI service. Please try sending your message again."
    return f"Something needs attention: {raw_report.get('message', 'Please check your entries and try again.')}"


def _format_pct(value: Optional[Decimal]) -> str:
    if value is None:
        return "Unavailable"
    return f"{value.quantize(Decimal('0.01'))}%"


def _format_verified_cost(value: Optional[Decimal], currency: str = "USD") -> str:
    if value is None:
        return "Cost unavailable — pricing not verified"
    normalized = value.quantize(Decimal("0.000001"))
    if currency.upper() == "USD":
        return f"${normalized:,.6f}"
    return f"{currency} {normalized:,.6f}"


def _render_section_header(
    anchor_id: str, kicker: str, title: str, lead: str
) -> None:
    st.markdown(
        f"""
        <div id="{html.escape(anchor_id)}" class="ls-section-head ls-reveal-block">
            <div class="ls-section-kicker">{html.escape(kicker)}</div>
            <h2 class="ls-section-h2">{html.escape(title)}</h2>
            <p class="ls-section-lead">{html.escape(lead)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.markdown(LUMINOUS_SAGE_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="ls-orb ls-orb-1"></div><div class="ls-orb ls-orb-2"></div>',
        unsafe_allow_html=True,
    )

    _init_session_state()

    pricing_manager = PricingManager()
    prompt_manager = PromptManager()
    ai_engine = GroqAIEngine(
        pricing_manager=pricing_manager,
        prompt_manager=prompt_manager,
    )

    try:
        configured_models: List[ModelConfig] = pricing_manager.load_models(
            include_disabled=True
        )
        config_error: Optional[str] = None
    except AppError as exc:
        configured_models = []
        config_error = build_safe_error_report(exc).message

    # Top Navigation (Exact 7 Sections)
    st.markdown(
        """
        <nav class="ls-nav-shell" aria-label="Primary Navigation">
            <div class="ls-brand">
                <span class="ls-brand-gem">✦</span>
            </div>
            <div class="ls-nav-links">
                <a href="#overview">Overview</a>
                <a href="#playground">AI Playground</a>
                <a href="#calculate">Calculate</a>
                <a href="#compare">Compare GPT &amp; Qwen</a>
                <a href="#forecast">Spending Forecast</a>
                <a href="#savings">Savings</a>
            </div>
        </nav>
        """,
        unsafe_allow_html=True,
    )

    if config_error:
        st.error(f"Something needs attention: {config_error}")
        return

    model_map: Dict[str, ModelConfig] = {m.id: m for m in configured_models}
    # Strictly maintain only the two configured comparison positions
    two_model_ids = [m.id for m in configured_models[:2]]
    if len(two_model_ids) != 2:
        st.error("Something needs attention: the application requires the two configured AI models.")
        return

    m1_id, m2_id = two_model_ids[0], two_model_ids[1]
    m1_cfg, m2_cfg = model_map[m1_id], model_map[m2_id]
    m1_pricing = pricing_manager.get_model_pricing(m1_id)
    m2_pricing = pricing_manager.get_model_pricing(m2_id)

    if st.session_state["selected_model_id"] not in two_model_ids:
        st.session_state["selected_model_id"] = m1_id

    selected_model_id = st.session_state["selected_model_id"]
    selected_model = model_map[selected_model_id]
    selected_pricing = pricing_manager.get_model_pricing(selected_model_id)
    api_ok, _ = check_api_configuration()

    # Recompute cost breakdown for latest live request if volume or rates changed
    if st.session_state["last_usage"] is not None:
        lu: ActualTokenUsage = st.session_state["last_usage"]
        lm_id = (
            st.session_state["last_formatted_result"].structured_output.model
            if st.session_state["last_formatted_result"]
            else selected_model_id
        )
        if lu.usage_available and lu.input_tokens is not None and lu.output_tokens is not None:
            st.session_state["last_cost_breakdown"] = calculate_cost(
                model_id=lm_id,
                input_tokens=lu.input_tokens,
                output_tokens=lu.output_tokens,
                pricing=pricing_manager.get_model_pricing(lm_id),
                request_count=int(st.session_state["request_count"]),
            )

    last_usage_state: Optional[ActualTokenUsage] = st.session_state["last_usage"]
    last_cost_state: Optional[CostBreakdown] = st.session_state["last_cost_breakdown"]

    # =========================================================================
    # HERO SECTION
    # =========================================================================
    hero_badge = "Connected & Ready" if api_ok else "Two-Model Cost Studio"
    m1_rate_summary = (
        f"${m1_pricing.input_rate} send / ${m1_pricing.output_rate} reply per 1M"
        if m1_pricing.is_complete
        else "Pricing unavailable"
    )
    m2_rate_summary = (
        f"${m2_pricing.input_rate} send / ${m2_pricing.output_rate} reply per 1M"
        if m2_pricing.is_complete
        else "Pricing unavailable"
    )

    st.markdown(
        f"""
        <section class="ls-hero-wrap ls-hero-animate">
            <div class="ls-hero-grid">
                <div>
                    <div class="ls-eyebrow">
                        <span class="ls-dot"></span>
                        {html.escape(hero_badge)}
                    </div>
                    <h1 class="ls-hero-h1">
                        Understand Your <span class="ls-accent-grad">AI Spending.</span>
                    </h1>
                    <p class="ls-hero-sub">
                        Compare <strong>{html.escape(m1_cfg.display_name)}</strong> and <strong>{html.escape(m2_cfg.display_name)}</strong>,
                        measure real request usage, and make smarter spending choices.
                    </p>
                    <div class="ls-cta-row">
                        <a href="#calculate" class="ls-cta-primary">Explore Your Costs</a>
                        <a href="#compare" class="ls-cta-secondary">Compare GPT &amp; Qwen</a>
                    </div>
                </div>
                <div class="ls-art-panel" aria-hidden="true">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-size:0.86rem; font-weight:700; color:#2C5943;">Two-Model Focus</span>
                        <span class="ls-pill ls-pill-green">2 Configured Models</span>
                    </div>
                    <div class="ls-duo-card">
                        <div>
                            <div class="ls-duo-title">{html.escape(m1_cfg.display_name)}</div>
                            <div class="ls-duo-sub">{html.escape(m1_rate_summary)}</div>
                        </div>
                        {_friendly_badge_html(m1_pricing.pricing_type)}
                    </div>
                    <div class="ls-duo-card">
                        <div>
                            <div class="ls-duo-title">{html.escape(m2_cfg.display_name)}</div>
                            <div class="ls-duo-sub">{html.escape(m2_rate_summary)}</div>
                        </div>
                        {_friendly_badge_html(m2_pricing.pricing_type)}
                    </div>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    # =========================================================================
    # 1. OVERVIEW
    # =========================================================================
    _render_section_header(
        "overview",
        "01 • Overview",
        "Your Spending at a Glance",
        "A calm summary of your active model, latest real request, and monthly outlook.",
    )

    if last_usage_state and last_usage_state.usage_available:
        actual_usage_str = f"{last_usage_state.total_tokens:,} units"
        actual_usage_sub = f"Text Sent: {last_usage_state.input_tokens:,} • Text Received: {last_usage_state.output_tokens:,}"
    elif last_usage_state is not None:
        actual_usage_str = "Usage unavailable"
        actual_usage_sub = "The AI service did not share usage numbers"
    else:
        actual_usage_str = "No request yet"
        actual_usage_sub = "Send a message in AI Playground below"

    if last_cost_state and last_cost_state.pricing_available and last_cost_state.total_cost is not None:
        latest_spending_str = format_decimal_cost(
            last_cost_state.total_cost, last_cost_state.currency
        )
        monthly_str = format_decimal_cost(
            last_cost_state.total_cost * Decimal("30"), last_cost_state.currency
        )
        monthly_sub = "If sent once daily for 30 days"
    elif last_usage_state is not None and last_usage_state.usage_available:
        latest_spending_str = "Pricing unavailable"
        monthly_str = "Pricing unavailable"
        monthly_sub = "Set prices in Settings below"
    elif not selected_pricing.is_complete:
        latest_spending_str = "Pricing unavailable"
        monthly_str = "Pricing unavailable"
        monthly_sub = "Add rates in Settings to unlock estimates"
    else:
        latest_spending_str = "Waiting"
        monthly_str = "Waiting"
        monthly_sub = "Send a message to calculate your 30-day estimate"

    ov1, ov2, ov3 = st.columns([1.2, 1.0, 1.0], gap="large")
    with ov1:
        st.markdown(
            f"""
            <div class="ls-stat-hero ls-reveal-block ls-stagger-1">
                <div class="ls-stat-label">Latest Spending</div>
                <div class="ls-stat-big">{html.escape(latest_spending_str)}</div>
                <div class="ls-stat-note">Active Model: <strong>{html.escape(selected_model.display_name)}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ov2:
        st.markdown(
            f"""
            <div class="ls-stat-hero ls-reveal-block ls-stagger-2">
                <div class="ls-stat-label">Estimated Monthly Spending</div>
                <div class="ls-stat-big">{html.escape(monthly_str)}</div>
                <div class="ls-stat-note">{html.escape(monthly_sub)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ov3:
        st.markdown(
            f"""
            <div class="ls-stat-hero ls-reveal-block ls-stagger-3">
                <div class="ls-stat-label">Actual Request Usage</div>
                <div class="ls-stat-big">{html.escape(actual_usage_str)}</div>
                <div class="ls-stat-note">{html.escape(actual_usage_sub)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    history_items: List[Dict[str, str]] = st.session_state["request_history"]
    if history_items:
        latest_h = history_items[-1]
        st.caption(
            f"Recent activity: {len(history_items)} request(s) in this session • "
            f"Latest at {latest_h['time']} with {latest_h['model']} ({latest_h['cost']})."
        )

    st.markdown('<div class="ls-divider"></div>', unsafe_allow_html=True)

    # =========================================================================
    # 2. AI PLAYGROUND (CHATGPT-STYLE CONVERSATION)
    # =========================================================================
    _render_section_header(
        "playground",
        "02 • AI Playground",
        "Try GPT-OSS 120B or Qwen 3.6 27B Live",
        "Choose either model, send your message, and continue a natural conversation with actual text usage below each reply.",
    )

    pg_model_id = st.selectbox(
        "Choose AI Model",
        options=two_model_ids,
        index=two_model_ids.index(selected_model_id),
        format_func=lambda mid: model_map[mid].display_name,
        key="pg_model_select",
    )
    st.session_state["selected_model_id"] = pg_model_id
    pg_model = model_map[pg_model_id]
    pg_pricing = pricing_manager.get_model_pricing(pg_model_id)

    st.markdown(
        f'<div style="margin-bottom:0.75rem;">'
        + _friendly_badge_html(pg_pricing.pricing_type)
        + f' &nbsp; <span class="ls-pill ls-pill-soft">{html.escape(_friendly_availability(pg_model.availability_status))}</span>'
        + "</div>",
        unsafe_allow_html=True,
    )

    if pg_model.availability_status in {"needs_verification", "unavailable"}:
        st.info(
            f"{pg_model.display_name} currently needs account verification. If it is unavailable on your account, the service will report that clearly without switching models."
        )
    if not pg_pricing.is_complete:
        st.info(
            f"Prices for {pg_model.display_name} are not set yet. Actual usage will still appear after a reply, and cost will show as Pricing unavailable."
        )

    # Render chronological ChatGPT-style conversation thread
    chat_messages: List[Dict[str, Any]] = st.session_state["chat_messages"]
    if chat_messages:
        assistant_counter = 0
        for turn_idx, turn in enumerate(chat_messages):
            if turn["role"] == "user":
                safe_user = html.escape(turn["content"])
                st.markdown(
                    f"""
                    <div class="ls-chat-user-row">
                        <div class="ls-chat-user-bubble">
                            <div class="ls-chat-user-tag">You</div>
                            <div>{safe_user}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                assistant_counter += 1
                with st.chat_message("assistant", avatar="🌿"):
                    st.markdown(turn["content"])

                t_usage: Optional[ActualTokenUsage] = turn.get("usage")
                t_cost: Optional[CostBreakdown] = turn.get("cost_breakdown")
                t_model_name = turn.get("model_name", "")
                t_model_id = turn.get("model_id", "")
                t_verified = bool(turn.get("pricing_verified", False))

                if t_usage and t_usage.usage_available:
                    has_verified_cost = (
                        t_verified
                        and t_cost is not None
                        and t_cost.pricing_available
                        and t_cost.total_cost is not None
                    )
                    total_cost_display = (
                        _format_verified_cost(t_cost.total_cost, t_cost.currency)
                        if has_verified_cost and t_cost is not None
                        else "Cost unavailable — pricing not verified"
                    )
                    st.markdown(
                        f"""
                        <div class="ls-chat-meta">
                            <strong>Usage &amp; Cost</strong> &nbsp;•&nbsp;
                            Prompt Tokens: <strong>{t_usage.input_tokens:,}</strong> &nbsp;|&nbsp;
                            Generated Tokens: <strong>{t_usage.output_tokens:,}</strong> &nbsp;|&nbsp;
                            Total Tokens: <strong>{t_usage.total_tokens:,}</strong> &nbsp;|&nbsp;
                            Total Cost: <strong>{html.escape(total_cost_display)}</strong>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    has_verified_cost = False
                    st.markdown(
                        f'<div class="ls-chat-meta"><strong>Usage &amp; Cost</strong> &nbsp;•&nbsp; Actual token usage unavailable. ({html.escape(t_model_name)})</div>',
                        unsafe_allow_html=True,
                    )

                act_col1, act_col2 = st.columns([0.9, 1.5], gap="medium")
                with act_col1:
                    if st.button(
                        "View Token Usage",
                        key=f"view_token_usage_btn_{turn_idx}",
                        use_container_width=True,
                    ):
                        opened_turns: set = st.session_state["open_token_usage_turns"]
                        if turn_idx in opened_turns:
                            opened_turns.remove(turn_idx)
                        else:
                            opened_turns.add(turn_idx)

                with act_col2:
                    with st.expander("Cost Breakdown"):
                        if t_usage and t_usage.usage_available and has_verified_cost and t_cost is not None:
                            st.write(
                                f"- **Prompt Cost:** {_format_verified_cost(t_cost.input_cost, t_cost.currency)}\n"
                                f"- **Generated Response Cost:** {_format_verified_cost(t_cost.output_cost, t_cost.currency)}\n"
                                f"- **Total Request Cost:** {_format_verified_cost(t_cost.total_cost, t_cost.currency)}\n"
                                f"- **Selected Model:** {t_model_name} (`{t_model_id}`)"
                            )
                        else:
                            st.write(
                                "- **Prompt Cost:** Cost unavailable — pricing not verified\n"
                                "- **Generated Response Cost:** Cost unavailable — pricing not verified\n"
                                "- **Total Request Cost:** Cost unavailable — pricing not verified\n"
                                f"- **Selected Model:** {t_model_name} (`{t_model_id}`)"
                            )

                if turn_idx in st.session_state["open_token_usage_turns"]:
                    if t_usage and t_usage.usage_available:
                        st.info(
                            f"**View Token Usage (Request #{assistant_counter})**\n\n"
                            f"- **Prompt Tokens:** {t_usage.input_tokens:,}\n"
                            f"- **Generated Tokens:** {t_usage.output_tokens:,}\n"
                            f"- **Total Tokens:** {t_usage.total_tokens:,}\n"
                            f"- **Model:** {t_model_name}"
                        )
                    else:
                        st.warning(
                            f"**View Token Usage (Request #{assistant_counter})**\n\n"
                            "Actual token usage unavailable."
                        )

        assistant_turns = [t for t in chat_messages if t.get("role") == "assistant"]
        if assistant_turns:
            conv_summary = summarize_conversation_usage(assistant_turns)
            if conv_summary.total_tokens is not None:
                conv_cost_str = (
                    _format_verified_cost(
                        conv_summary.total_cost, conv_summary.currency or "USD"
                    )
                    if conv_summary.all_costs_available
                    and conv_summary.total_cost is not None
                    else "Cost unavailable — pricing not verified"
                )
                st.markdown(
                    f"""
                    <div class="ls-chat-meta" style="margin-top:0.25rem; opacity:0.9;">
                        <strong>Conversation Total ({conv_summary.request_count} request{'s' if conv_summary.request_count != 1 else ''}):</strong>
                        Prompt Tokens: {conv_summary.total_prompt_tokens:,} &nbsp;|&nbsp;
                        Generated Tokens: {conv_summary.total_generated_tokens:,} &nbsp;|&nbsp;
                        Total Tokens: {conv_summary.total_tokens:,} &nbsp;|&nbsp;
                        Total Cost: {html.escape(conv_cost_str)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown('<div id="ls-chat-latest"></div>', unsafe_allow_html=True)
    else:
        st.markdown(
            """
            <div class="ls-glass-mint" style="padding: 1.8rem 1.5rem; margin-bottom: 1rem; text-align:center;">
                <div style="font-weight:700; font-size:1.05rem; color:#183929; margin-bottom:0.35rem;">Start a Conversation</div>
                <div style="color:#547664; font-size:0.94rem;">Send a message below to chat naturally and see actual usage and cost right beneath each reply.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.session_state["clear_input_next_run"]:
        st.session_state["prompt_input"] = ""
        st.session_state["clear_input_next_run"] = False

    if st.session_state["last_error"]:
        st.error(_friendly_error_message(st.session_state["last_error"]))

    prompt_text = st.text_area(
        "Your message",
        key="prompt_input",
        height=120,
        placeholder="Ask a question or follow up on the conversation...",
    )

    b1, b2 = st.columns([1.6, 0.8])
    with b1:
        generate_clicked = st.button(
            "Generate Response",
            type="primary",
            use_container_width=True,
            disabled=bool(st.session_state["is_generating"]),
        )
    with b2:
        st.button(
            "Clear",
            on_click=_clear_prompt_callback,
            use_container_width=True,
            disabled=bool(st.session_state["is_generating"]),
        )

    if generate_clicked and not st.session_state["is_generating"]:
        st.session_state["last_error"] = None
        st.session_state["is_generating"] = True
        try:
            valid_prompt = validate_user_prompt(prompt_text)

            prior_history = [
                {"role": turn["role"], "content": turn["content"]}
                for turn in st.session_state["chat_messages"]
                if turn.get("role") in {"user", "assistant"}
            ]

            with st.spinner(f"Writing your response with {pg_model.display_name}..."):
                gen_result = ai_engine.generate_response(
                    prompt=valid_prompt,
                    model_id=pg_model.id,
                    temperature=0.2,
                    max_tokens=1024,
                    conversation_history=prior_history,
                )

            st.session_state["last_response_text"] = gen_result.response_text
            st.session_state["last_usage"] = gen_result.usage

            cost_breakdown: Optional[CostBreakdown] = None
            if (
                gen_result.usage.usage_available
                and gen_result.usage.input_tokens is not None
                and gen_result.usage.output_tokens is not None
            ):
                cost_breakdown = calculate_cost(
                    model_id=pg_model.id,
                    input_tokens=gen_result.usage.input_tokens,
                    output_tokens=gen_result.usage.output_tokens,
                    pricing=pg_pricing,
                    request_count=int(st.session_state["request_count"]),
                )
            st.session_state["last_cost_breakdown"] = cost_breakdown

            st.session_state["last_formatted_result"] = format_structured_result(
                model_id=pg_model.id,
                currency=pg_pricing.currency,
                prompt_version=prompt_manager.get_active_version(),
                usage=gen_result.usage,
                cost_breakdown=cost_breakdown,
                pre_estimate=None,
            )

            st.session_state["chat_messages"].append(
                {
                    "role": "user",
                    "content": valid_prompt,
                    "model_id": pg_model.id,
                    "model_name": pg_model.display_name,
                }
            )
            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": gen_result.response_text,
                    "model_id": pg_model.id,
                    "model_name": pg_model.display_name,
                    "usage": gen_result.usage,
                    "cost_breakdown": cost_breakdown,
                    "pricing_type": pg_pricing.pricing_type,
                    "pricing_verified": pg_pricing.is_verified,
                }
            )

            cost_label = (
                format_decimal_cost(cost_breakdown.total_cost, cost_breakdown.currency)
                if cost_breakdown and cost_breakdown.pricing_available
                else "Pricing unavailable"
            )
            st.session_state["request_history"].append(
                {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "model": pg_model.display_name,
                    "sent": str(gen_result.usage.input_tokens)
                    if gen_result.usage.usage_available
                    else "Usage unavailable",
                    "received": str(gen_result.usage.output_tokens)
                    if gen_result.usage.usage_available
                    else "Usage unavailable",
                    "total": str(gen_result.usage.total_tokens)
                    if gen_result.usage.usage_available
                    else "Usage unavailable",
                    "cost": cost_label,
                }
            )
            st.session_state["clear_input_next_run"] = True
            st.session_state["scroll_to_latest_chat"] = True
            st.session_state["is_generating"] = False
            st.rerun()
        except AppError as exc:
            st.session_state["is_generating"] = False
            st.session_state["last_error"] = build_safe_error_report(exc).to_dict()
            st.rerun()
        except Exception as exc:
            st.session_state["is_generating"] = False
            st.session_state["last_error"] = build_safe_error_report(exc).to_dict()
            st.rerun()

    if st.session_state["scroll_to_latest_chat"]:
        st.session_state["scroll_to_latest_chat"] = False
        _scroll_to_latest_chat()

    st.markdown('<div class="ls-divider"></div>', unsafe_allow_html=True)

    # =========================================================================
    # 3. CALCULATE
    # =========================================================================
    _render_section_header(
        "calculate",
        "03 • Calculate",
        "Interactive Cost Calculator",
        "Pick GPT-OSS 120B or Qwen 3.6 27B and adjust your message size and request count to see exact costs.",
    )

    calc_l, calc_r = st.columns([1.0, 1.15], gap="large")
    with calc_l:
        calc_model_id = st.selectbox(
            "AI Model",
            options=two_model_ids,
            index=two_model_ids.index(selected_model_id),
            format_func=lambda mid: model_map[mid].display_name,
            key="calc_model_select",
        )
        calc_in = st.number_input(
            "Amount of text sent (units)",
            min_value=0,
            max_value=100_000_000,
            value=1000,
            step=100,
            help="Roughly 750 words equals about 1,000 text units.",
        )
        calc_out = st.number_input(
            "Amount of text received (units)",
            min_value=0,
            max_value=100_000_000,
            value=500,
            step=100,
        )
        calc_reqs = st.number_input(
            "Number of requests",
            min_value=1,
            max_value=100_000_000,
            value=100,
            step=10,
        )

    calc_pricing = pricing_manager.get_model_pricing(calc_model_id)
    calc_res = calculate_cost(
        model_id=calc_model_id,
        input_tokens=int(calc_in),
        output_tokens=int(calc_out),
        pricing=calc_pricing,
        request_count=int(calc_reqs),
    )

    with calc_r:
        st.markdown(_friendly_badge_html(calc_pricing.pricing_type), unsafe_allow_html=True)
        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        if calc_res.pricing_available:
            ca, cb = st.columns(2)
            ca.metric("Sending Cost", format_decimal_cost(calc_res.input_cost, calc_res.currency))
            cb.metric("Response Cost", format_decimal_cost(calc_res.output_cost, calc_res.currency))
            cc, cd = st.columns(2)
            cc.metric("Cost Per Request", format_decimal_cost(calc_res.total_cost, calc_res.currency))
            cd.metric(
                f"Total Estimated Cost ({int(calc_reqs):,} requests)",
                format_decimal_cost(calc_res.projected_cost, calc_res.currency),
            )
            st.caption(
                f"Calculated deterministically from configured prices ({calc_pricing.currency} {calc_pricing.input_rate} send / {calc_pricing.output_rate} reply per 1M)."
            )
        else:
            ca, cb = st.columns(2)
            ca.metric("Sending Cost", "Pricing unavailable")
            cb.metric("Response Cost", "Pricing unavailable")
            cc, cd = st.columns(2)
            cc.metric("Cost Per Request", "Pricing unavailable")
            cd.metric("Total Estimated Cost", "Pricing unavailable")
            st.info(
                f"Prices for {model_map[calc_model_id].display_name} are not confirmed yet. Enter verified rates in Settings below to calculate its costs."
            )

    st.markdown('<div class="ls-divider"></div>', unsafe_allow_html=True)

    # =========================================================================
    # 4. COMPARE GPT & QWEN
    # =========================================================================
    _render_section_header(
        "compare",
        "04 • Compare GPT & Qwen",
        "GPT-OSS 120B vs Qwen 3.6 27B",
        "Both models are evaluated using the exact same workload assumptions—never adding extra models or making unnecessary requests.",
    )

    c_in_col, c_out_col, c_req_col = st.columns(3)
    with c_in_col:
        cmp_in = st.number_input(
            "Shared text sent (units)", min_value=0, max_value=100_000_000, value=1000, step=100
        )
    with c_out_col:
        cmp_out = st.number_input(
            "Shared text received (units)", min_value=0, max_value=100_000_000, value=500, step=100
        )
    with c_req_col:
        cmp_reqs = st.number_input(
            "Shared number of requests", min_value=1, max_value=100_000_000, value=100, step=10
        )

    gpt_calc = calculate_cost(
        model_id=m1_id,
        input_tokens=int(cmp_in),
        output_tokens=int(cmp_out),
        pricing=m1_pricing,
        request_count=int(cmp_reqs),
    )
    qwen_calc = calculate_cost(
        model_id=m2_id,
        input_tokens=int(cmp_in),
        output_tokens=int(cmp_out),
        pricing=m2_pricing,
        request_count=int(cmp_reqs),
    )

    both_available = gpt_calc.pricing_available and qwen_calc.pricing_available
    both_verified = m1_pricing.is_verified and m2_pricing.is_verified

    cheaper_id: Optional[str] = None
    if both_available and gpt_calc.projected_cost is not None and qwen_calc.projected_cost is not None:
        if gpt_calc.projected_cost < qwen_calc.projected_cost:
            cheaper_id = m1_id
        elif qwen_calc.projected_cost < gpt_calc.projected_cost:
            cheaper_id = m2_id

    max_cmp_cost = max(
        [
            c
            for c in (gpt_calc.projected_cost, qwen_calc.projected_cost)
            if c is not None and c > Decimal("0")
        ],
        default=Decimal("1"),
    )

    # Glossy Visual Comparison Bars for the Two Fixed Models
    for mid, m_cfg, m_pr, m_calc in (
        (m1_id, m1_cfg, m1_pricing, gpt_calc),
        (m2_id, m2_cfg, m2_pricing, qwen_calc),
    ):
        is_best = both_available and cheaper_id == mid
        if m_calc.pricing_available and m_calc.projected_cost is not None:
            pct_w = max(8, min(100, int((m_calc.projected_cost / max_cmp_cost) * 100)))
            best_pill = (
                '<span class="ls-pill ls-pill-green">★ Lower Cost</span>'
                if is_best
                else _friendly_badge_html(m_pr.pricing_type)
            )
            st.markdown(
                f"""
                <div class="ls-cmp-row {'is-best' if is_best else ''}">
                    <div class="ls-cmp-top">
                        <div class="ls-cmp-name">{html.escape(m_cfg.display_name)} &nbsp; {best_pill}</div>
                        <div class="ls-cmp-total">{html.escape(format_decimal_cost(m_calc.projected_cost, m_calc.currency))}</div>
                    </div>
                    <div class="ls-bar-track"><div class="ls-bar-fill" style="width: {pct_w}%;"></div></div>
                    <div class="ls-cmp-meta">
                        <span>Sending Cost: <strong>{html.escape(format_decimal_cost(m_calc.input_cost, m_calc.currency))}</strong></span>
                        <span>Response Cost: <strong>{html.escape(format_decimal_cost(m_calc.output_cost, m_calc.currency))}</strong></span>
                        <span>Per Request: <strong>{html.escape(format_decimal_cost(m_calc.total_cost, m_calc.currency))}</strong></span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="ls-cmp-row">
                    <div class="ls-cmp-top">
                        <div class="ls-cmp-name">{html.escape(m_cfg.display_name)} &nbsp; {_friendly_badge_html(m_pr.pricing_type)}</div>
                        <div class="ls-cmp-total" style="color:#547664;">Pricing unavailable</div>
                    </div>
                    <div class="ls-cmp-meta">
                        <span>Sending Cost: Pricing unavailable</span>
                        <span>Response Cost: Pricing unavailable</span>
                        <span>Status: {html.escape(_friendly_availability(m_cfg.availability_status))}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Exact Side-by-Side Comparison Matrix
    matrix_rows = [
        {
            "Metric": "Sending Price (per 1M)",
            m1_cfg.display_name: f"{m1_pricing.currency} {m1_pricing.input_rate}" if m1_pricing.input_rate is not None else "Pricing unavailable",
            m2_cfg.display_name: f"{m2_pricing.currency} {m2_pricing.input_rate}" if m2_pricing.input_rate is not None else "Pricing unavailable",
        },
        {
            "Metric": "Response Price (per 1M)",
            m1_cfg.display_name: f"{m1_pricing.currency} {m1_pricing.output_rate}" if m1_pricing.output_rate is not None else "Pricing unavailable",
            m2_cfg.display_name: f"{m2_pricing.currency} {m2_pricing.output_rate}" if m2_pricing.output_rate is not None else "Pricing unavailable",
        },
        {
            "Metric": "Sending Cost (per request)",
            m1_cfg.display_name: format_decimal_cost(gpt_calc.input_cost, gpt_calc.currency),
            m2_cfg.display_name: format_decimal_cost(qwen_calc.input_cost, qwen_calc.currency),
        },
        {
            "Metric": "Response Cost (per request)",
            m1_cfg.display_name: format_decimal_cost(gpt_calc.output_cost, gpt_calc.currency),
            m2_cfg.display_name: format_decimal_cost(qwen_calc.output_cost, qwen_calc.currency),
        },
        {
            "Metric": "Cost Per Request",
            m1_cfg.display_name: format_decimal_cost(gpt_calc.total_cost, gpt_calc.currency),
            m2_cfg.display_name: format_decimal_cost(qwen_calc.total_cost, qwen_calc.currency),
        },
        {
            "Metric": f"Total Cost ({int(cmp_reqs):,} requests)",
            m1_cfg.display_name: format_decimal_cost(gpt_calc.projected_cost, gpt_calc.currency),
            m2_cfg.display_name: format_decimal_cost(qwen_calc.projected_cost, qwen_calc.currency),
        },
        {
            "Metric": "Price Verification",
            m1_cfg.display_name: _friendly_price_status(m1_pricing.pricing_type),
            m2_cfg.display_name: _friendly_price_status(m2_pricing.pricing_type),
        },
    ]
    st.dataframe(pd.DataFrame(matrix_rows), use_container_width=True, hide_index=True)

    if not both_available:
        missing_names = [
            cfg.display_name
            for cfg, pr in ((m1_cfg, m1_pricing), (m2_cfg, m2_pricing))
            if not pr.is_complete
        ]
        st.info(
            f"A complete comparison is unavailable because {', '.join(missing_names)} does not have confirmed prices yet. "
            "No cheaper winner is declared until both models have valid pricing."
        )
    else:
        sa_cmp = calculate_savings_analysis(
            current_model_id=m1_id,
            current_pricing=m1_pricing,
            alternative_model_id=m2_id,
            alternative_pricing=m2_pricing,
            input_tokens=int(cmp_in),
            output_tokens=int(cmp_out),
            request_volume=int(cmp_reqs),
        )
        if not both_verified:
            st.caption(
                "Note: At least one model uses custom/sample rates rather than official verified prices."
            )
        if cheaper_id is not None and sa_cmp.comparable:
            winner_name = model_map[cheaper_id].display_name
            diff_val = (
                sa_cmp.absolute_savings
                if cheaper_id == m2_id
                else sa_cmp.additional_expense
            )
            c_m1, c_m2, c_m3 = st.columns(3)
            c_m1.metric("Lower-Cost Model", winner_name)
            c_m2.metric("Cost Difference", format_decimal_cost(diff_val, sa_cmp.currency))
            c_m3.metric("Percentage Difference", _format_pct(sa_cmp.percentage_change))
        elif sa_cmp.outcome == "equal":
            st.info("Both models have identical costs for this workload.")

        cmp_chart_df = pd.DataFrame(
            {
                "Model": [m1_cfg.display_name, m2_cfg.display_name],
                f"Total Cost ({gpt_calc.currency})": [
                    float(round(gpt_calc.projected_cost, 6)),
                    float(round(qwen_calc.projected_cost, 6)),
                ],
            }
        ).set_index("Model")
        st.bar_chart(cmp_chart_df, color="#21A066")

    st.markdown('<div class="ls-divider"></div>', unsafe_allow_html=True)

    # =========================================================================
    # 5. SPENDING FORECAST
    # =========================================================================
    _render_section_header(
        "forecast",
        "05 • Spending Forecast",
        "Estimate Your Future Spending",
        "Explore 100, 1,000, 10,000, or custom request volumes and see daily, monthly (30 days), and annual (365 days) projections.",
    )

    fc_l, fc_r = st.columns([1.0, 1.3], gap="large")
    with fc_l:
        fc_model_id = st.selectbox(
            "Model to forecast",
            options=two_model_ids,
            index=two_model_ids.index(selected_model_id),
            format_func=lambda mid: model_map[mid].display_name,
            key="fc_model_select",
        )
        fc_in = st.number_input(
            "Typical text sent per request", min_value=0, max_value=100_000_000, value=1000, step=100
        )
        fc_out = st.number_input(
            "Typical text received per request", min_value=0, max_value=100_000_000, value=500, step=100
        )
        fc_daily = st.number_input(
            "Average requests per day", min_value=0, max_value=10_000_000, value=250, step=25
        )
        fc_custom = st.number_input(
            "Custom request count", min_value=1, max_value=100_000_000, value=25000, step=500
        )

    fc_pricing = pricing_manager.get_model_pricing(fc_model_id)
    proj = calculate_bulk_projection(
        model_id=fc_model_id,
        input_tokens=int(fc_in),
        output_tokens=int(fc_out),
        pricing=fc_pricing,
        avg_requests_per_day=int(fc_daily),
        custom_request_count=int(fc_custom),
    )

    with fc_r:
        if proj.pricing_available:
            f0, f1, f2, f3 = st.columns(4)
            f0.metric("Per Request", format_decimal_cost(proj.cost_per_request, proj.currency))
            f1.metric("Daily Cost", format_decimal_cost(proj.daily_cost, proj.currency))
            f2.metric("Monthly (30 days)", format_decimal_cost(proj.monthly_cost, proj.currency))
            f3.metric("Annual (365 days)", format_decimal_cost(proj.annual_cost, proj.currency))

            v_chart_df = pd.DataFrame(
                {
                    "Volume": [
                        "100 requests",
                        "1,000 requests",
                        "10,000 requests",
                        f"{proj.custom_request_count:,} requests",
                    ],
                    f"Estimated Cost ({proj.currency})": [
                        float(round(proj.tier_costs[100], 6)),
                        float(round(proj.tier_costs[1000], 6)),
                        float(round(proj.tier_costs[10000], 6)),
                        float(round(proj.custom_total_cost, 6)),
                    ],
                }
            ).set_index("Volume")
            st.bar_chart(v_chart_df, color="#21A066")
            st.caption(
                f"Assumptions: {int(fc_in):,} text sent + {int(fc_out):,} text received per request, "
                f"{int(fc_daily):,} requests/day, 30-day month, 365-day year, and constant configured pricing."
            )
        else:
            f0, f1, f2, f3 = st.columns(4)
            f0.metric("Per Request", "Pricing unavailable")
            f1.metric("Daily Cost", "Pricing unavailable")
            f2.metric("Monthly (30 days)", "Pricing unavailable")
            f3.metric("Annual (365 days)", "Pricing unavailable")
            st.info(
                f"Prices for {model_map[fc_model_id].display_name} are unavailable. Configure rates in Settings below to project future spending."
            )

    st.markdown('<div class="ls-divider"></div>', unsafe_allow_html=True)

    # =========================================================================
    # 6. SAVINGS
    # =========================================================================
    _render_section_header(
        "savings",
        "06 • Savings",
        "Potential Savings Between GPT & Qwen",
        "Calculate the exact cost difference, percentage difference, and monthly/annual impact between the two models.",
    )

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        sa_in = st.number_input("Text sent", min_value=0, max_value=100_000_000, value=1000, step=100, key="sa_in")
    with s2:
        sa_out = st.number_input("Text received", min_value=0, max_value=100_000_000, value=500, step=100, key="sa_out")
    with s3:
        sa_vol = st.number_input("Requests compared", min_value=1, max_value=100_000_000, value=1000, step=100, key="sa_vol")
    with s4:
        sa_daily = st.number_input("Daily requests", min_value=0, max_value=10_000_000, value=1000, step=100, key="sa_daily")

    sa_res = calculate_savings_analysis(
        current_model_id=m1_id,
        current_pricing=m1_pricing,
        alternative_model_id=m2_id,
        alternative_pricing=m2_pricing,
        input_tokens=int(sa_in),
        output_tokens=int(sa_out),
        request_volume=int(sa_vol),
        avg_requests_per_day=int(sa_daily),
    )

    if not sa_res.comparable:
        st.info(
            "Savings analysis requires valid configured prices for both GPT-OSS 120B and Qwen 3.6 27B. "
            "Configure missing prices in Settings below to calculate savings."
        )
    else:
        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.metric(
            f"{m1_cfg.display_name} Cost",
            format_decimal_cost(sa_res.current_total_cost, sa_res.currency),
        )
        sm2.metric(
            f"{m2_cfg.display_name} Cost",
            format_decimal_cost(sa_res.alternative_total_cost, sa_res.currency),
        )

        if sa_res.outcome == "savings":
            sm3.metric(
                f"Saved with {m2_cfg.display_name}",
                format_decimal_cost(sa_res.absolute_savings, sa_res.currency),
            )
            sm4.metric("Percentage Difference", _format_pct(sa_res.percentage_change))
            st.success(
                f"{m2_cfg.display_name} is cheaper for this workload—saving "
                f"**{format_decimal_cost(sa_res.monthly_difference, sa_res.currency)} per month (30 days)** "
                f"and **{format_decimal_cost(sa_res.annual_difference, sa_res.currency)} per year (365 days)**."
            )
        elif sa_res.outcome == "additional_expense":
            pct_vs_qwen = (
                ((sa_res.alternative_total_cost - sa_res.current_total_cost) / sa_res.alternative_total_cost) * Decimal("100")
                if sa_res.alternative_total_cost and sa_res.alternative_total_cost > Decimal("0")
                else Decimal("0")
            )
            sm3.metric(
                f"Saved with {m1_cfg.display_name}",
                format_decimal_cost(sa_res.additional_expense, sa_res.currency),
            )
            sm4.metric("Savings with GPT-OSS 120B", _format_pct(pct_vs_qwen))
            st.success(
                f"{m1_cfg.display_name} is cheaper for this workload—saving "
                f"**{format_decimal_cost(sa_res.monthly_difference, sa_res.currency)} per month (30 days)** "
                f"and **{format_decimal_cost(sa_res.annual_difference, sa_res.currency)} per year (365 days)** compared to {m2_cfg.display_name}."
            )
        else:
            sm3.metric("Absolute Difference", format_decimal_cost(Decimal("0"), sa_res.currency))
            sm4.metric("Percentage Difference", "0.00%")
            st.info("Both models have identical costs for this workload.")

    st.markdown('<div class="ls-divider"></div>', unsafe_allow_html=True)

    # =========================================================================
    # 7. SETTINGS (MANAGE PRICES & VERIFY AVAILABILITY)
    # =========================================================================
    _render_section_header(
        "settings",
        "07 • Settings",
        "Manage Prices & Check Availability",
        "Keep pricing up to date for GPT-OSS 120B and Qwen 3.6 27B, and verify live model availability on your account.",
    )

    price_rows = []
    for mid, mc, pr in ((m1_id, m1_cfg, m1_pricing), (m2_id, m2_cfg, m2_pricing)):
        price_rows.append(
            {
                "Model Name": mc.display_name,
                "Sending Price (per 1M)": str(pr.input_rate) if pr.input_rate is not None else "Pricing unavailable",
                "Response Price (per 1M)": str(pr.output_rate) if pr.output_rate is not None else "Pricing unavailable",
                "Currency": pr.currency,
                "Price Status": _friendly_price_status(pr.pricing_type),
                "Price Reference": pr.pricing_source or "—",
                "Last Checked": pr.last_verified or "—",
                "Availability": _friendly_availability(mc.availability_status),
            }
        )
    st.dataframe(pd.DataFrame(price_rows), use_container_width=True, hide_index=True)

    set_l, set_r = st.columns(2, gap="large")
    with set_l:
        st.markdown("#### Update Model Prices")
        with st.form("two_model_pricing_form"):
            edit_id = st.selectbox(
                "Select Model",
                options=two_model_ids,
                format_func=lambda mid: model_map[mid].display_name,
            )
            cur_p = pricing_manager.get_model_pricing(edit_id)
            currencies = ["USD", "EUR", "GBP", "INR", "CAD", "AUD", "JPY"]
            new_curr = st.selectbox(
                "Currency",
                options=currencies,
                index=currencies.index(cur_p.currency if cur_p.currency in currencies else "USD"),
            )
            in_txt = st.text_input(
                "Sending price per 1M units (leave blank if unknown)",
                value=str(cur_p.input_rate) if cur_p.input_rate is not None else "",
            )
            out_txt = st.text_input(
                "Response price per 1M units (leave blank if unknown)",
                value=str(cur_p.output_rate) if cur_p.output_rate is not None else "",
            )
            p_types = ["verified", "user-configured", "illustrative", "unverified"]
            p_type = st.selectbox(
                "Price verification",
                options=p_types,
                format_func=_friendly_price_status,
                index=p_types.index(cur_p.pricing_type if cur_p.pricing_type in p_types else "user-configured"),
            )
            p_ref = st.text_input("Price reference (optional)", value=cur_p.pricing_source or "")
            p_date = st.text_input("Date checked (YYYY-MM-DD, optional)", value=cur_p.last_verified or "")
            save_p_btn = st.form_submit_button("Save Prices")

        if save_p_btn:
            try:
                updated = pricing_manager.update_model_pricing(
                    edit_id,
                    in_txt.strip() if in_txt.strip() else None,
                    out_txt.strip() if out_txt.strip() else None,
                    pricing_type=p_type,
                    pricing_source=p_ref or None,
                    last_verified=p_date or None,
                    currency=new_curr,
                )
                st.success(f"Saved prices for {model_map[updated.model_id].display_name}.")
                st.rerun()
            except AppError as exc:
                st.error(_friendly_error_message(build_safe_error_report(exc).to_dict()))

    with set_r:
        st.markdown("#### Check Live Account Availability")
        st.write(
            "Verify whether GPT-OSS 120B and Qwen 3.6 27B are active for your account without guessing or substituting models."
        )
        if st.button("Verify Both Models Now"):
            results = {}
            for mid in two_model_ids:
                ok_m, msg_m = ai_engine.verify_model_supported(mid)
                results[mid] = (ok_m, msg_m)
                if ok_m:
                    pricing_manager.set_model_availability(mid, "available")
                elif "unsupported on current groq account" in msg_m.lower():
                    pricing_manager.set_model_availability(mid, "unavailable")
            st.session_state["live_checks_two_models"] = results

        if st.session_state["live_checks_two_models"] is not None:
            for mid, (ok_m, msg_m) in st.session_state["live_checks_two_models"].items():
                disp = model_map[mid].display_name
                if ok_m:
                    st.success(f"{disp}: Active on your account.")
                else:
                    st.warning(f"{disp}: {msg_m}")

        if history_items:
            st.markdown("#### Recent Session Requests")
            st.dataframe(
                pd.DataFrame(history_items).rename(
                    columns={
                        "time": "Time",
                        "model": "Model",
                        "sent": "Text Sent",
                        "received": "Text Received",
                        "total": "Total Usage",
                        "cost": "Cost",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    with st.expander("Advanced Diagnostics & Export"):
        adv1, adv2 = st.columns(2, gap="large")
        with adv1:
            st.markdown("#### Connection & Quality Checks")
            st.write("Connection Settings: " + ("Key configured" if api_ok else "Key not configured"))
            if st.button("Run Built-In Quality Checks"):
                project_root = Path(__file__).resolve().parent
                with st.spinner("Running quality checks..."):
                    proc = subprocess.run(
                        [sys.executable, "-m", "pytest", "-v"],
                        cwd=str(project_root),
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                st.session_state["last_test_passed"] = proc.returncode == 0
                st.session_state["last_test_output"] = (
                    proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
                ).strip()
            if st.session_state["last_test_output"] is not None:
                if st.session_state["last_test_passed"]:
                    st.success("All quality checks passed.")
                else:
                    st.error("Quality checks reported issues.")
                st.code(st.session_state["last_test_output"], language="text")

        with adv2:
            st.markdown("#### Structured Report Export")
            fmt_res: Optional[FormattedAssessmentResult] = st.session_state["last_formatted_result"]
            if fmt_res is not None:
                st.code(fmt_res.json_text, language="json")
                st.download_button(
                    label="Download Report",
                    data=fmt_res.json_text,
                    file_name="ai_cost_report.json",
                    mime="application/json",
                )
            else:
                st.caption("Send a message in AI Playground to create a downloadable report.")

    _inject_scroll_experience()


if __name__ == "__main__":
    main()
