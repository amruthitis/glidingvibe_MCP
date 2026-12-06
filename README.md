# glidingvibe

A remote MCP server that helps coding agents build frontends that don't look generic.
It pairs ten opinionated UI styles with Sanzo Wada's 348 color combinations, ranks
palettes against a style or a described vibe, and returns WCAG-checked CSS.

## Tools

| Tool | What it does |
|---|---|
| `list_styles()` | ids, names, one-line summaries, mood keywords |
| `get_style(style_id)` | the full style: typography, layout, components, do/dont, css_tokens |
| `suggest_palettes(style_id?, traits?, count=4, exclude=[])` | diverse, ranked palettes with hex swatches, traits and a reason each fits |
| `apply_palette(palette_id, style_id?, mode?)` | background/surface/text/accent roles, AA contrast results, a `:root` CSS block |
| `get_palette(palette_id)` | one palette by id: colors, traits, swatch |
| `check_contrast(foreground, background)` | WCAG ratio with AA text, AA large/UI and AAA pass/fail for any two hex colors |
| `describe_traits()` | the six traits and the vibe-to-traits guide |

The agent turns a vibe ("calm, earthy, premium") into numeric trait targets; the server
only scores numbers and is deterministic.

## How it works

**Traits.** Each palette has six traits from 0 to 1, computed from the dataset's Lab values:
`lightness` (mean L), `contrast` (L range), `saturation` (mean chroma), `temperature`
(chroma-weighted closeness of hues to orange), `hue_spread` (circular variance of
chromatic hues) and `accent` (strongest chroma minus the mean of the others). Each raw
value is scaled by the dataset's 5th and 95th percentiles, so 0.5 is a typical palette.

**Scoring.** `score = 1 - weighted RMS distance` over the traits that have a target.
Style targets live in `ui_styles.json` under `color.wada_filter.traits`, and the agent's
traits override them key by key. The style's `combo_size` and `exclude` filter first.

**Diversity.** From the 20 best, results are picked by maximal marginal relevance
(0.7 score, 0.3 similarity by Chamfer ΔE), and no two may share more than one color.

**Roles.** The background is the lightest color (or darkest in dark mode), tinted toward
white or black when the palette lacks one. Text and accent are chosen as a pair: text is
near the opposite extreme and low in chroma, accent is the most chromatic. Text is held to
4.5:1 on background and surface, accent to 3:1, by moving lightness and keeping hue.
Every role reports whether it is the palette color as-is, `adjusted` or `derived`.

## Run

```sh
uv sync
uv run glidingvibe-mcp                 # streamable HTTP on 0.0.0.0:8000/mcp (HOST, PORT env)
uv run glidingvibe-mcp --stdio         # local stdio
claude mcp add glidingvibe -- uv --directory /path/to/repo run glidingvibe-mcp --stdio
```

## Develop

```sh
uv run python -m glidingvibe_mcp.build   # recompute data/palette_traits.json after data changes
uv run pytest
```

A test fails if `palette_traits.json` is out of date with the palettes.

## Credits

Palettes: Sanzo Wada, *A Dictionary of Color Combinations* (1933).
Color data: [mattdesl/dictionary-of-colour-combinations](https://github.com/mattdesl/dictionary-of-colour-combinations), MIT License.
