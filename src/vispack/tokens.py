"""Vision token estimators for major multimodal LLM providers.

Implements published tiling and patch-based vision token formulas so users and
agents can measure exact token savings before and after compression.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Literal

ProviderName = Literal["openai", "claude", "gemini", "qwen"]


@dataclass(frozen=True)
class TokenEstimate:
    """Vision token count estimate for a given image dimension and provider."""

    provider: str
    width: int
    height: int
    tokens: int
    detail: str = "high"


def estimate_openai_tokens(width: int, height: int, detail: str = "high") -> int:
    """Estimate OpenAI GPT-4o / GPT-4.1 vision tokens.

    Follows the standard tile formula:
    - low detail: flat 85 tokens
    - high detail: scale into 2048x2048, scale shortest side to <= 768,
      count 512x512 tiles, tokens = 85 + 170 * tiles.
    """
    if width <= 0 or height <= 0:
        return 0
    if detail == "low":
        return 85

    w, h = float(width), float(height)
    # Fit inside 2048x2048
    if max(w, h) > 2048:
        scale = 2048.0 / max(w, h)
        w *= scale
        h *= scale
    # Scale shortest side to 768 if larger
    if min(w, h) > 768:
        scale = 768.0 / min(w, h)
        w *= scale
        h *= scale

    tiles_x = math.ceil(w / 512.0)
    tiles_y = math.ceil(h / 512.0)
    return 85 + 170 * (tiles_x * tiles_y)


def estimate_claude_tokens(width: int, height: int) -> int:
    """Estimate Anthropic Claude vision tokens.

    Anthropic scales images whose longest edge exceeds 1568px (preserving aspect
    ratio) and charges approximately (width * height) / 750 tokens.
    """
    if width <= 0 or height <= 0:
        return 0
    w, h = float(width), float(height)
    max_edge = max(w, h)
    if max_edge > 1568:
        scale = 1568.0 / max_edge
        w *= scale
        h *= scale
    return max(1, math.ceil((w * h) / 750.0))


def estimate_gemini_tokens(width: int, height: int) -> int:
    """Estimate Google Gemini vision tokens.

    Images <= 384px on both sides cost 258 tokens; larger images are tiled into
    768x768 crops at 258 tokens per tile.
    """
    if width <= 0 or height <= 0:
        return 0
    if width <= 384 and height <= 384:
        return 258
    tiles_x = math.ceil(width / 768.0)
    tiles_y = math.ceil(height / 768.0)
    return 258 * tiles_x * tiles_y


def estimate_qwen_tokens(width: int, height: int, patch_size: int = 28) -> int:
    """Estimate Qwen2-VL / Qwen2.5-VL dynamic resolution patch tokens.

    Uses 28x28 merged visual patches plus 2 special vision boundary tokens.
    """
    if width <= 0 or height <= 0:
        return 0
    grid_w = max(1, math.ceil(width / patch_size))
    grid_h = max(1, math.ceil(height / patch_size))
    return grid_w * grid_h + 2


def estimate_tokens(
    width: int,
    height: int,
    provider: ProviderName = "claude",
    detail: str = "high",
) -> TokenEstimate:
    """Estimate vision tokens for a single provider."""
    if provider == "openai":
        tokens = estimate_openai_tokens(width, height, detail=detail)
    elif provider == "claude":
        tokens = estimate_claude_tokens(width, height)
    elif provider == "gemini":
        tokens = estimate_gemini_tokens(width, height)
    elif provider == "qwen":
        tokens = estimate_qwen_tokens(width, height)
    else:
        raise ValueError(f"Unsupported provider: {provider!r}")

    return TokenEstimate(
        provider=provider,
        width=width,
        height=height,
        tokens=tokens,
        detail=detail,
    )


def estimate_all_providers(width: int, height: int) -> Dict[str, int]:
    """Return vision token estimates across all supported providers."""
    return {
        "claude": estimate_claude_tokens(width, height),
        "openai": estimate_openai_tokens(width, height, detail="high"),
        "gemini": estimate_gemini_tokens(width, height),
        "qwen": estimate_qwen_tokens(width, height),
    }


# Representative public input token pricing (USD per 1M input tokens)
# Used for illustrative cost-per-1,000-steps reporting.
PROVIDER_INPUT_USD_PER_1M: Dict[str, float] = {
    "claude": 3.00,   # Claude Sonnet tier
    "openai": 2.50,   # GPT-4o / 4.1 tier
    "gemini": 0.30,   # Gemini Flash tier
    "qwen": 0.40,     # Qwen-VL hosted tier
}


def compute_savings(
    orig_size: tuple[int, int],
    comp_size: tuple[int, int],
) -> Dict[str, Dict[str, float | int]]:
    """Compare original vs compressed vision token counts & USD cost per 1k steps."""
    orig = estimate_all_providers(*orig_size)
    comp = estimate_all_providers(*comp_size)
    report: Dict[str, Dict[str, float | int]] = {}
    for name in orig:
        o_tok = orig[name]
        c_tok = comp[name]
        saved = max(0, o_tok - c_tok)
        pct = round((saved / o_tok) * 100.0, 2) if o_tok > 0 else 0.0
        rate = PROVIDER_INPUT_USD_PER_1M.get(name, 1.0)
        saved_usd_per_1k = round((saved * 1000 / 1_000_000.0) * rate, 4)
        report[name] = {
            "original_tokens": o_tok,
            "compressed_tokens": c_tok,
            "saved_tokens": saved,
            "reduction_pct": pct,
            "saved_usd_per_1k_steps": saved_usd_per_1k,
        }
    return report
