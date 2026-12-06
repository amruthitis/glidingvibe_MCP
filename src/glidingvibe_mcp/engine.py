"""Scoring, diverse selection, role assignment and CSS output.

No natural language is parsed here: inputs are style ids and numeric trait
targets. Every function is deterministic; ties break on palette id.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any

from .color import (
    Lab,
    RGB,
    contrast_ratio,
    delta_e,
    hex_to_rgb,
    lab_to_rgb,
    mix_lab,
    rgb_to_hex,
    rgb_to_lab,
    to_lch,
    with_lightness,
)

CREDIT = {
    "palettes": "Sanzo Wada, 'A Dictionary of Color Combinations' (1933)",
    "dataset": "mattdesl/dictionary-of-colour-combinations (MIT License)",
    "url": "https://github.com/mattdesl/dictionary-of-colour-combinations",
}

POOL_SIZE = 20
MMR_LAMBDA = 0.7
SIM_DELTA_E = 40.0  # Chamfer Delta E at which two palettes count as unrelated
MAX_SHARED_COLORS = 1  # two suggestions may share at most this many colors
MAX_COUNT = 10

AA_TEXT = 4.5
AA_UI = 3.0
LIGHT_BG_MIN_L, LIGHT_BG_L, LIGHT_BG_CHROMA = 88.0, 96.0, 6.0
DARK_BG_MAX_L, DARK_BG_L, DARK_BG_CHROMA = 25.0, 14.0, 12.0
SURFACE_MAX_DL = 20.0
SURFACE_MIX = {"light": 0.05, "dark": 0.08}
DARK_MODE_BELOW = 0.4  # target lightness under this means a dark UI

_TRAIT_WORDS = {
    "lightness": ("dark", "mid-tone", "light"),
    "contrast": ("low-contrast", "medium-contrast", "high-contrast"),
    "saturation": ("muted", "moderately saturated", "vivid"),
    "temperature": ("cool", "temperature-neutral", "warm"),
    "hue_spread": ("monochrome", "closely related hues", "varied hues"),
    "accent": ("no standout accent", "a mild accent", "one strong accent"),
}
_MORE_LESS = {
    "lightness": ("lighter", "darker"),
    "contrast": ("more contrast", "less contrast"),
    "saturation": ("more vivid", "more muted"),
    "temperature": ("warmer", "cooler"),
    "hue_spread": ("more varied in hue", "less varied in hue"),
    "accent": ("a stronger accent", "a weaker accent"),
}


class InputError(ValueError):
    """Bad tool input; the message is meant for the calling agent."""


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class Catalog:
    colors: dict[int, dict]
    palettes: dict[int, list[int]]
    traits: dict[int, dict[str, float]]
    trait_names: tuple[str, ...]
    styles: dict[str, dict]
    style_order: tuple[str, ...]


def _read(name: str) -> Any:
    return json.loads((files("glidingvibe_mcp") / "data" / name).read_text(encoding="utf-8"))


@cache
def catalog() -> Catalog:
    wada = _read("wada_palettes.json")
    traits = _read("palette_traits.json")
    styles = _read("ui_styles.json")["styles"]
    return Catalog(
        colors={int(k): v for k, v in wada["colors"].items()},
        palettes={c["id"]: c["colors"] for c in wada["combinations"]},
        traits={int(k): v["traits"] for k, v in traits["palettes"].items()},
        trait_names=tuple(traits["traits"]),
        styles={s["id"]: s for s in styles},
        style_order=tuple(s["id"] for s in styles),
    )


def get_style(style_id: str) -> dict:
    cat = catalog()
    if style_id not in cat.styles:
        raise InputError(f"Unknown style_id {style_id!r}. Valid ids: {', '.join(cat.style_order)}.")
    return cat.styles[style_id]


def list_styles() -> list[dict]:
    cat = catalog()
    return [
        {"id": s["id"], "name": s["name"], "summary": s["summary"], "mood_keywords": s["mood_keywords"]}
        for s in (cat.styles[i] for i in cat.style_order)
    ]


# ------------------------------------------------------------------------ targets


def resolve_targets(style: dict | None, traits: dict | None) -> dict[str, dict[str, float]]:
    """Style targets, overridden key by key by the agent's traits.

    An agent value without a weight keeps the style's weight for that trait,
    so nudging a value does not silently drop its importance.
    """
    names = catalog().trait_names
    out: dict[str, dict[str, float]] = {}
    if style:
        for k, spec in style["color"]["wada_filter"].get("traits", {}).items():
            out[k] = {"value": float(spec["value"]), "weight": float(spec["weight"])}
    for k, spec in (traits or {}).items():
        if k not in names:
            raise InputError(f"Unknown trait {k!r}. Valid traits: {', '.join(names)}.")
        if isinstance(spec, dict):
            if "value" not in spec:
                raise InputError(f"Trait {k!r}: object form needs a 'value' key.")
            value = spec["value"]
            weight = spec.get("weight", out.get(k, {}).get("weight", 1.0))
        else:
            value, weight = spec, out.get(k, {}).get("weight", 1.0)
        try:
            value, weight = float(value), float(weight)
        except (TypeError, ValueError):
            raise InputError(f"Trait {k!r}: value and weight must be numbers.") from None
        if not 0.0 <= value <= 1.0:
            raise InputError(f"Trait {k!r}: value must be between 0 and 1, got {value}.")
        if not 0.0 <= weight <= 10.0:
            raise InputError(f"Trait {k!r}: weight must be between 0 and 10, got {weight}.")
        out[k] = {"value": value, "weight": weight}
    out = {k: v for k, v in out.items() if v["weight"] > 0}
    if not out:
        raise InputError("No trait targets: pass a style_id, a traits object, or both.")
    return {k: out[k] for k in names if k in out}


def score(pal_traits: dict[str, float], targets: dict[str, dict[str, float]]) -> float:
    """1 - weighted RMS distance over the traits that have a target."""
    num = sum(t["weight"] * (t["value"] - pal_traits[k]) ** 2 for k, t in targets.items())
    den = sum(t["weight"] for t in targets.values())
    return 1.0 - (num / den) ** 0.5


# ---------------------------------------------------------------------- selection


def _palette_labs(pid: int) -> list[Lab]:
    cat = catalog()
    return [tuple(cat.colors[c]["lab"]) for c in cat.palettes[pid]]


def _chamfer(p: list[Lab], q: list[Lab]) -> float:
    def one_way(a: list[Lab], b: list[Lab]) -> float:
        return sum(min(delta_e(x, y) for y in b) for x in a) / len(a)

    return (one_way(p, q) + one_way(q, p)) / 2


def similarity(p: int, q: int) -> float:
    return 1.0 - min(1.0, _chamfer(_palette_labs(p), _palette_labs(q)) / SIM_DELTA_E)


def _shared(p: int, q: int) -> int:
    pal = catalog().palettes
    return len(set(pal[p]) & set(pal[q]))


def pick_diverse(ranked: list[tuple[int, float]], count: int) -> list[tuple[int, float]]:
    """Maximal marginal relevance over the ranked pool."""
    if not ranked:
        return []
    picked = [ranked[0]]
    rest = ranked[1:]
    while rest and len(picked) < count:
        allowed = [c for c in rest if all(_shared(c[0], p[0]) <= MAX_SHARED_COLORS for p in picked)] or rest

        def mmr(c: tuple[int, float]) -> tuple[float, int]:
            penalty = max(similarity(c[0], p[0]) for p in picked)
            return (MMR_LAMBDA * c[1] - (1 - MMR_LAMBDA) * penalty, -c[0])

        best = max(allowed, key=mmr)
        picked.append(best)
        rest.remove(best)
    return picked


def _word(trait: str, v: float) -> str:
    return _TRAIT_WORDS[trait][0 if v < 1 / 3 else 1 if v < 2 / 3 else 2]


def reason(pal_traits: dict[str, float], targets: dict[str, dict[str, float]]) -> str:
    diffs = sorted(
        ((pal_traits[k] - t["value"], k) for k, t in targets.items()),
        key=lambda d: (abs(d[0]), d[1]),
    )
    fits = [_word(k, pal_traits[k]) for d, k in diffs if abs(d) < 0.15][:3]
    worst_d, worst_k = max(diffs, key=lambda d: (targets[d[1]]["weight"] * abs(d[0]), d[1]))
    parts = []
    if fits:
        parts.append(", ".join(fits) + " as targeted")
    else:
        parts.append("closest available match")
    if abs(worst_d) >= 0.2:
        more, less = _MORE_LESS[worst_k]
        parts.append(
            f"{more if worst_d > 0 else less} than asked "
            f"({worst_k} {pal_traits[worst_k]:.2f} vs {targets[worst_k]['value']:.2f})"
        )
    return "; ".join(parts)


def ansi_swatch(hexes: list[str]) -> str:
    blocks = []
    for h in hexes:
        r, g, b = hex_to_rgb(h)
        blocks.append(f"\x1b[48;2;{r};{g};{b}m      \x1b[0m")
    return "".join(blocks)


def _color_out(cid: int) -> dict:
    c = catalog().colors[cid]
    return {"id": cid, "name": c["name"], "hex": c["hex"]}


def suggest(
    style_id: str | None = None,
    traits: dict | None = None,
    count: int = 4,
    exclude: list[int] | None = None,
) -> dict:
    cat = catalog()
    if not 1 <= count <= MAX_COUNT:
        raise InputError(f"count must be between 1 and {MAX_COUNT}, got {count}.")
    style = get_style(style_id) if style_id else None
    targets = resolve_targets(style, traits)
    excluded = sorted({int(x) for x in (exclude or [])})
    sizes = style["color"]["wada_filter"].get("combo_size") if style else None

    candidates = [
        pid
        for pid, colors in cat.palettes.items()
        if pid not in excluded and (sizes is None or len(colors) in sizes)
    ]
    ranked = sorted(((pid, score(cat.traits[pid], targets)) for pid in candidates), key=lambda x: (-x[1], x[0]))
    chosen = pick_diverse(ranked[:POOL_SIZE], count)

    palettes = []
    for pid, s in chosen:
        colors = [_color_out(c) for c in cat.palettes[pid]]
        palettes.append(
            {
                "id": pid,
                "size": len(colors),
                "score": round(s, 3),
                "colors": colors,
                "traits": {k: round(v, 2) for k, v in cat.traits[pid].items()},
                "reason": reason(cat.traits[pid], targets),
                "ansi": ansi_swatch([c["hex"] for c in colors]),
            }
        )
    return {
        "style_id": style_id,
        "targets": {k: {"value": round(v["value"], 3), "weight": v["weight"]} for k, v in targets.items()},
        "filters": {"combo_size": sizes, "excluded": excluded, "candidates": len(candidates)},
        "palettes": palettes,
        "next_step": (
            "Show the swatches. To refine, resend these targets with values nudged "
            "(about 0.15 for 'a bit', 0.3 for 'much') and add the shown ids to exclude. "
            "To use one, call apply_palette."
        ),
        "credit": CREDIT,
    }


def get_palette(palette_id: int) -> dict:
    cat = catalog()
    if palette_id not in cat.palettes:
        raise InputError(f"Unknown palette_id {palette_id}. Valid ids are 1 to {max(cat.palettes)}.")
    colors = [_color_out(c) for c in cat.palettes[palette_id]]
    return {
        "id": palette_id,
        "size": len(colors),
        "colors": colors,
        "traits": {k: round(v, 2) for k, v in cat.traits[palette_id].items()},
        "ansi": ansi_swatch([c["hex"] for c in colors]),
        "credit": CREDIT,
    }


_HEX_INPUT_RE = re.compile(r"#?(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})")
AAA_TEXT = 7.0


def _parse_hex(name: str, value: str) -> RGB:
    if not isinstance(value, str) or not _HEX_INPUT_RE.fullmatch(value.strip()):
        raise InputError(f"{name} must be a hex color like '#1a2b3c' or '#abc', got {value!r}.")
    return hex_to_rgb(value.strip())


def check_contrast(foreground: str, background: str) -> dict:
    fg, bg = _parse_hex("foreground", foreground), _parse_hex("background", background)
    ratio = contrast_ratio(fg, bg)
    return {
        "foreground": rgb_to_hex(fg),
        "background": rgb_to_hex(bg),
        "ratio": round(ratio, 2),
        "aa_text": ratio >= AA_TEXT,
        "aa_large_text": ratio >= AA_UI,
        "aa_ui": ratio >= AA_UI,
        "aaa_text": ratio >= AAA_TEXT,
        "notes": (
            f"WCAG 2.x: body text needs {AA_TEXT}:1 (AA) or {AAA_TEXT}:1 (AAA); large text "
            f"(24px, or 18.66px bold) and UI parts like borders and icons need {AA_UI}:1."
        ),
    }


# -------------------------------------------------------------------------- roles


@dataclass
class _Role:
    lab: Lab
    rgb: RGB
    source: int | None  # palette color id this came from; None for pure black/white
    treatment: str  # palette | adjusted | derived | neutral

    @property
    def hex(self) -> str:
        return rgb_to_hex(self.rgb)


def _from_color(cid: int) -> _Role:
    rgb = tuple(catalog().colors[cid]["rgb"])
    return _Role(rgb_to_lab(rgb), rgb, cid, "palette")  # type: ignore[arg-type]


def _from_lab(lab: Lab, source: int | None, treatment: str) -> _Role:
    rgb = lab_to_rgb(lab)
    return _Role(rgb_to_lab(rgb), rgb, source, treatment)


def _ensure_contrast(role: _Role, against: list[RGB], ratio: float, step: float) -> tuple[_Role, bool]:
    """Move lightness by `step` per iteration, keeping hue, until the ratio holds."""
    def worst(r: _Role) -> float:
        return min(contrast_ratio(r.rgb, a) for a in against)

    if worst(role) >= ratio:
        return role, True
    L = role.lab[0]
    while 0.0 <= L + step <= 100.0:
        L += step
        cand = _from_lab(with_lightness(role.lab, L), role.source, "adjusted")
        if worst(cand) >= ratio:
            return cand, True
    end = _from_lab(with_lightness(role.lab, 0.0 if step < 0 else 100.0), role.source, "adjusted")
    return end, False


def _mode_for(style: dict | None, labs: list[Lab]) -> str:
    if style:
        lt = style["color"]["wada_filter"].get("traits", {}).get("lightness")
        if lt is not None:
            return "dark" if lt["value"] < DARK_MODE_BELOW else "light"
    mean_l = sum(l[0] for l in labs) / len(labs)
    return "dark" if mean_l < 45 else "light"


TEXT_CHROMA_PENALTY = 0.5  # chroma 100 costs a text candidate as much as 50 units of lightness


def _pick_text_accent(pool: list[_Role], text_target_l: float) -> tuple[_Role, _Role]:
    if len(pool) == 1:
        return pool[0], pool[0]

    def cost(pair: tuple[_Role, _Role]) -> tuple[float, int, int]:
        t, a = pair
        c = abs(t.lab[0] - text_target_l) / 100 + TEXT_CHROMA_PENALTY * to_lch(t.lab)[1] / 100
        c -= to_lch(a.lab)[1] / 100
        return (c, t.source, a.source)

    return min(((t, a) for t in pool for a in pool if t.source != a.source), key=cost)


def assign_roles(pid: int, mode: str) -> tuple[dict[str, _Role], list[_Role], list[dict], list[str]]:
    cat = catalog()
    ids = list(cat.palettes[pid])
    roles_by_l = sorted((_from_color(c) for c in ids), key=lambda r: (r.lab[0], r.source))
    warnings: list[str] = []
    light = mode == "light"

    # background: the extreme on the mode's side, tinted toward white/black if not extreme enough
    bg = roles_by_l[-1] if light else roles_by_l[0]
    if light and bg.lab[0] < LIGHT_BG_MIN_L:
        bg = _from_lab(with_lightness(bg.lab, LIGHT_BG_L, LIGHT_BG_CHROMA), bg.source, "derived")
    elif not light and bg.lab[0] > DARK_BG_MAX_L:
        bg = _from_lab(with_lightness(bg.lab, DARK_BG_L, DARK_BG_CHROMA), bg.source, "derived")

    # text + accent chosen as a pair: text near the opposite extreme and low in chroma,
    # accent as chromatic as possible. A bg tint frees its source color for these roles.
    pool = [r for r in roles_by_l if not (bg.treatment == "palette" and r.source == bg.source)]
    text, accent = _pick_text_accent(pool, 0.0 if light else 100.0)
    remaining = [r for r in pool if r.source not in (text.source, accent.source)]

    # surface: a palette color near the background, else a slight mix toward the text
    near = [r for r in remaining if abs(r.lab[0] - bg.lab[0]) <= SURFACE_MAX_DL]
    if near:
        surface = min(near, key=lambda r: (abs(r.lab[0] - bg.lab[0]), r.source))
        remaining = [r for r in remaining if r.source != surface.source]
    else:
        surface = _from_lab(mix_lab(bg.lab, text.lab, SURFACE_MIX[mode]), bg.source, "derived")

    away = -1.0 if light else 1.0
    text, ok = _ensure_contrast(text, [bg.rgb, surface.rgb], AA_TEXT, away)
    if not ok:
        warnings.append("Text could not reach 4.5:1 on background and surface; use it for large text only.")
    accent, ok = _ensure_contrast(accent, [bg.rgb, surface.rgb], AA_UI, away)
    if not ok:
        warnings.append("Accent could not reach 3:1 on background and surface; pair it with a border or label.")

    # label color on accent fills: prefer the palette's own text/background, else pure black/white
    on_accent = max((text, bg), key=lambda r: contrast_ratio(r.rgb, accent.rgb))
    if contrast_ratio(on_accent.rgb, accent.rgb) < AA_TEXT:
        on_accent = max(
            (_Role(rgb_to_lab(n), n, None, "neutral") for n in ((0, 0, 0), (255, 255, 255))),
            key=lambda r: contrast_ratio(r.rgb, accent.rgb),
        )

    roles = {"background": bg, "surface": surface, "text": text, "accent": accent, "on_accent": on_accent}
    checks = [
        _check("text", "background", text, bg, AA_TEXT),
        _check("text", "surface", text, surface, AA_TEXT),
        _check("accent", "background", accent, bg, AA_UI),
        _check("accent", "surface", accent, surface, AA_UI),
        _check("on_accent", "accent", on_accent, accent, AA_TEXT),
    ]
    return roles, remaining, checks, warnings


def _check(fg_name: str, bg_name: str, fg: _Role, bg: _Role, required: float) -> dict:
    ratio = contrast_ratio(fg.rgb, bg.rgb)
    return {
        "pair": f"{fg_name} on {bg_name}",
        "ratio": round(ratio, 2),
        "required": required,
        "level": "AA body text" if required == AA_TEXT else "AA large text / UI",
        "pass": ratio >= required,
    }


# ---------------------------------------------------------------------------- css

_ROLE_TOKENS = {"--bg": "background", "--surface": "surface", "--text": "text", "--accent": "accent"}
_HEX_RE = re.compile(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
_RGBA_RE = re.compile(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(,\s*[\d.]+\s*)?\)")


def _remap_factory(style_tokens: dict[str, str], roles: dict[str, _Role]):
    """Map a color from the style's own tokens onto the new palette.

    Exact role colors map to the new role. Pure black and white stay. Anything
    else keeps its relative lightness between the old background and text.
    """
    old = {}
    for tok, role in _ROLE_TOKENS.items():
        v = style_tokens.get(tok, "")
        if _HEX_RE.fullmatch(v.strip()):
            old.setdefault(hex_to_rgb(v.strip()), roles[role].rgb)
    old_bg = style_tokens.get("--bg", "")
    old_text = style_tokens.get("--text", "")
    if not (_HEX_RE.fullmatch(old_bg) and _HEX_RE.fullmatch(old_text)):
        return lambda rgb: rgb
    l_bg, l_text = rgb_to_lab(hex_to_rgb(old_bg))[0], rgb_to_lab(hex_to_rgb(old_text))[0]

    def remap(rgb: RGB) -> RGB:
        if rgb in old:
            return old[rgb]
        if rgb in ((0, 0, 0), (255, 255, 255)) or l_bg == l_text:
            return rgb
        t = (rgb_to_lab(rgb)[0] - l_bg) / (l_text - l_bg)
        return lab_to_rgb(mix_lab(roles["background"].lab, roles["text"].lab, min(1.0, max(0.0, t))))

    return remap


def build_tokens(style: dict | None, roles: dict[str, _Role], extras: list[_Role]) -> dict[str, str]:
    style_tokens = dict(style["css_tokens"]) if style else {}
    remap = _remap_factory(style_tokens, roles)

    def sub(value: str) -> str:
        value = _HEX_RE.sub(lambda m: rgb_to_hex(remap(hex_to_rgb(m.group(0)))), value)

        def rgba(m: re.Match) -> str:
            r, g, b = remap((int(m.group(1)), int(m.group(2)), int(m.group(3))))
            alpha = m.group(4)
            return f"rgba({r}, {g}, {b}{alpha.rstrip()})" if alpha else f"rgb({r}, {g}, {b})"

        return _RGBA_RE.sub(rgba, value)

    tokens = {k: sub(v) for k, v in style_tokens.items()}
    for tok, role in _ROLE_TOKENS.items():
        tokens[tok] = roles[role].hex
    tokens["--on-accent"] = roles["on_accent"].hex
    for i, r in enumerate(extras, start=2):
        tokens[f"--accent-{i}"] = r.hex
    return tokens


def apply(palette_id: int, style_id: str | None = None, mode: str | None = None) -> dict:
    cat = catalog()
    if palette_id not in cat.palettes:
        raise InputError(f"Unknown palette_id {palette_id}. Valid ids are 1 to {max(cat.palettes)}.")
    if mode not in (None, "light", "dark"):
        raise InputError("mode must be 'light', 'dark' or omitted.")
    style = get_style(style_id) if style_id else None
    mode = mode or _mode_for(style, _palette_labs(palette_id))

    roles, extras, checks, warnings = assign_roles(palette_id, mode)
    tokens = build_tokens(style, roles, extras)
    css = ":root {\n" + "".join(f"  {k}: {v};\n" for k, v in tokens.items()) + "}"

    def role_out(r: _Role) -> dict:
        src = cat.colors[r.source] if r.source is not None else None
        return {
            "hex": r.hex,
            "treatment": r.treatment,
            "from": {"id": r.source, "name": src["name"], "hex": src["hex"]} if src else None,
        }

    order = ["background", "surface", "text", "accent", "on_accent"]
    return {
        "palette_id": palette_id,
        "style_id": style_id,
        "mode": mode,
        "palette": [_color_out(c) for c in cat.palettes[palette_id]],
        "roles": {k: role_out(roles[k]) for k in order},
        "extra_colors": [role_out(r) for r in extras],
        "contrast": checks,
        "all_pass": all(c["pass"] for c in checks),
        "warnings": warnings,
        "css_tokens": tokens,
        "css": css,
        "ansi": ansi_swatch([roles[k].hex for k in order]),
        "notes": (
            "treatment 'palette' is the Wada color as-is, 'adjusted' keeps its hue with lightness changed "
            "for contrast, 'derived' is a tint of it made because the palette lacked a usable extreme, "
            "'neutral' is pure black or white used where no palette color could reach the contrast."
        ),
        "credit": CREDIT,
    }
