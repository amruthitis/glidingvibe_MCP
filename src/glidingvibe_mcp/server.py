"""glidingvibe MCP server: distinctive UI styles + Sanzo Wada palettes."""

from __future__ import annotations

import argparse
import os
from typing import Annotated, Literal

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

from . import engine

TRAIT_GUIDE = """\
Traits are numbers from 0 to 1, calibrated on Wada's 348 palettes (0.5 = typical palette):
  lightness    0 dark ............ 1 light        (mean lightness)
  contrast     0 flat/tonal ...... 1 stark        (lightest minus darkest)
  saturation   0 muted/greyed .... 1 vivid        (mean chroma)
  temperature  0 cool (blue/teal)  1 warm (orange/red/yellow)
  hue_spread   0 one hue family .. 1 many hues
  accent       0 all colors equally strong .. 1 one color pops against muted others

Translating a vibe (you do this; the server never reads words). Set only the traits the
vibe implies, 2 to 4 is typical; unset traits are ignored rather than pulled to 0.5.
  calm, quiet, soft     saturation .25, contrast .35
  earthy, natural       temperature .7, saturation .35, hue_spread .25
  premium, luxurious    saturation .2, hue_spread .1, contrast .7
  playful, fun          saturation .75, hue_spread .7
  bold, loud, energetic saturation .8, contrast .8
  techy, clinical       temperature .2, saturation .35, accent .7
  moody, nocturnal      lightness .25, saturation .4
  airy, fresh           lightness .8, contrast .35
  retro, vintage        saturation .45, temperature .65
  minimal               hue_spread .05, accent .7
Give a trait a weight (default 1, max 10, 0 disables it) when it matters most to the vibe:
{"temperature": {"value": 0.8, "weight": 2}}. A plain number keeps the style's weight
for that trait, or 1.
"""

INSTRUCTIONS = f"""\
glidingvibe helps you build frontends that do not look generic. Workflow:
1. list_styles, then get_style for the one that fits (or skip styles and describe a vibe as traits).
2. suggest_palettes with the style_id and/or traits. Show the user the swatches.
3. Refine on feedback: resend the returned targets with nudged values and exclude the ids shown.
4. apply_palette on the chosen id to get WCAG-checked roles and CSS custom properties.
5. check_contrast any further color pairs you introduce (hover states, badges, charts).
get_palette fetches a palette by id; describe_traits repeats the trait guide below.
Follow the style's do/dont lists, typography and layout, not just its colors.

{TRAIT_GUIDE}
Palettes: Sanzo Wada, 'A Dictionary of Color Combinations' (1933). Data from
mattdesl/dictionary-of-colour-combinations (MIT License)."""

mcp = FastMCP("glidingvibe", instructions=INSTRUCTIONS)

READ_ONLY = {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except engine.InputError as e:
        raise ToolError(str(e)) from None


@mcp.tool(annotations=READ_ONLY)
def list_styles() -> list[dict]:
    """List the UI styles: id, name, one-line summary and mood keywords.

    Use the mood keywords to match the user's request to a style. If nothing fits,
    skip styles and pass traits to suggest_palettes instead.
    """
    return engine.list_styles()


@mcp.tool(annotations=READ_ONLY)
def get_style(style_id: Annotated[str, Field(description="A style id from list_styles.")]) -> dict:
    """Get one style in full: typography, layout, components, motion, do/dont lists,
    css_tokens and the color traits it targets (color.wada_filter.traits).

    Build the UI from these rules. The css_tokens' colors are placeholders until
    apply_palette replaces them.
    """
    return _call(engine.get_style, style_id)


SUGGEST_DOC = f"""Suggest Sanzo Wada palettes that fit a style and/or a vibe.

Pass a style_id, traits, or both. Returns `count` palettes picked from the 20 best
matches so they differ from each other, each with hex colors, its traits, a reason it
fits and an `ansi` string (print it in a terminal to see colored blocks). In chat,
render each palette as a row of swatches from the hex values.

{TRAIT_GUIDE}
Refining: the response echoes `targets`. When the user reacts ("warmer", "less loud",
"darker"), copy those targets, nudge the relevant values by about 0.15 (a bit) or 0.3
(much), and pass every palette id already shown in `exclude`. Read each palette's
reason: it names the trait that is furthest off, which is usually the one to nudge.
Same inputs always give the same output.
"""


@mcp.tool(annotations=READ_ONLY, description=SUGGEST_DOC)
def suggest_palettes(
    style_id: Annotated[
        str | None,
        Field(description="Optional style id. Supplies trait targets and the allowed palette sizes."),
    ] = None,
    traits: Annotated[
        dict[str, float | dict[str, float]] | None,
        Field(
            description=(
                'Optional trait targets, e.g. {"temperature": 0.75, "saturation": {"value": 0.3, "weight": 2}}. '
                "Overrides the style's target for the same trait."
            )
        ),
    ] = None,
    count: Annotated[int, Field(ge=1, le=10, description="How many palettes to return.")] = 4,
    exclude: Annotated[
        list[int] | None, Field(description="Palette ids already shown to the user, so new ones come back.")
    ] = None,
) -> dict:
    return _call(engine.suggest, style_id, traits, count, exclude)



@mcp.tool(annotations=READ_ONLY)
def apply_palette(
    palette_id: Annotated[int, Field(description="Palette id from suggest_palettes (1 to 348).")],
    style_id: Annotated[
        str | None, Field(description="Optional style id whose css_tokens are merged with the palette.")
    ] = None,
    mode: Annotated[
        Literal["light", "dark"] | None,
        Field(description="Force a light or dark UI. Default: from the style's lightness, else the palette's."),
    ] = None,
) -> dict:
    """Turn a palette into UI roles and CSS custom properties, checked against WCAG AA.

    Assigns background, surface, text, accent and on_accent by lightness. Text must
    reach 4.5:1 on background and surface; accent 3:1 on background. When a check would
    fail, the color's lightness is moved (hue kept) and marked 'adjusted'; when the
    palette lacks a near-white or near-black background, a tint of its own color is
    'derived'. Tell the user about adjusted or derived colors, and surface any warnings.

    `css` is a ready :root block: the style's css_tokens with its colors replaced
    (borders and shadows follow the new background and text), plus --on-accent and
    --accent-2.. for unused palette colors. Paste it in and build on the variables.
    """
    return _call(engine.apply, palette_id, style_id, mode)


@mcp.tool(annotations=READ_ONLY)
def get_palette(
    palette_id: Annotated[int, Field(description="A Wada palette id (1 to 348).")],
) -> dict:
    """Get one palette by id: its colors (id, name, hex), traits and an `ansi` swatch.

    Use it to show or recall a palette the user names by number, without searching.
    """
    return _call(engine.get_palette, palette_id)


@mcp.tool(annotations=READ_ONLY)
def check_contrast(
    foreground: Annotated[str, Field(description="Text or icon color as hex, e.g. '#222' or '#1a2b3c'.")],
    background: Annotated[str, Field(description="The color behind it, as hex.")],
) -> dict:
    """Check the WCAG contrast ratio of any two colors.

    Returns the ratio and pass/fail for AA body text (4.5:1), AA large text and UI
    parts (3:1) and AAA body text (7:1). Use it on colors you pick or tweak yourself
    beyond what apply_palette returned, such as hover states, badges or chart colors.
    """
    return _call(engine.check_contrast, foreground, background)


@mcp.tool(annotations=READ_ONLY)
def describe_traits() -> dict:
    """Explain the six palette traits and how to turn a vibe into trait targets.

    Call it before suggest_palettes if you are unsure what values to send.
    """
    return {"traits": list(engine.catalog().trait_names), "guide": TRAIT_GUIDE}


def main() -> None:
    parser = argparse.ArgumentParser(prog="glidingvibe-mcp")
    parser.add_argument("--stdio", action="store_true", help="Serve over stdio instead of HTTP.")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()
    if args.stdio:
        mcp.run(transport="stdio")
    else:
        mcp.run(transport="http", host=args.host, port=args.port)
