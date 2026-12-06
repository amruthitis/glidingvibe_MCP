"""Precompute palette traits from the dataset's Lab values.

Run after changing data/wada_palettes.json:

    python -m glidingvibe_mcp.build

Writes data/palette_traits.json. The server only reads that file, so the
anchors (and therefore every score) are frozen until the next build.
"""

from __future__ import annotations

import json
import math
import statistics
from importlib.resources import files
from pathlib import Path

from .color import to_lch

TRAITS = ("lightness", "contrast", "saturation", "temperature", "hue_spread", "accent")

WARMEST_HUE = 60.0  # Lab hue angle of orange-yellow
CHROMA_FULL_WEIGHT = 40.0  # chroma at which a color counts fully toward temperature
CHROMATIC_MIN = 15.0  # below this chroma a color has no meaningful hue
ANCHOR_LOW, ANCHOR_HIGH = 0.05, 0.95


def raw_traits(labs: list[tuple[float, float, float]]) -> dict[str, float]:
    lch = [to_lch(lab) for lab in labs]
    Ls = [x[0] for x in lch]
    Cs = [x[1] for x in lch]
    n = len(lch)

    temperature = (
        sum(min(c / CHROMA_FULL_WEIGHT, 1.0) * math.cos(math.radians(h - WARMEST_HUE)) for _, c, h in lch) / n
    )

    hues = [h for _, c, h in lch if c > CHROMATIC_MIN]
    if len(hues) < 2:
        hue_spread = 0.0
    else:
        sx = sum(math.cos(math.radians(h)) for h in hues)
        sy = sum(math.sin(math.radians(h)) for h in hues)
        hue_spread = 1.0 - math.hypot(sx, sy) / len(hues)

    i_max = max(range(n), key=lambda i: Cs[i])
    others = [c for i, c in enumerate(Cs) if i != i_max]
    accent = Cs[i_max] - statistics.fmean(others)

    return {
        "lightness": statistics.fmean(Ls),
        "contrast": max(Ls) - min(Ls),
        "saturation": statistics.fmean(Cs),
        "temperature": temperature,
        "hue_spread": hue_spread,
        "accent": accent,
    }


def _quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile (numpy's default method)."""
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def build(data: dict) -> dict:
    colors = data["colors"]
    raws = {
        combo["id"]: raw_traits([tuple(colors[str(cid)]["lab"]) for cid in combo["colors"]])
        for combo in data["combinations"]
    }
    anchors = {}
    for t in TRAITS:
        vals = sorted(r[t] for r in raws.values())
        anchors[t] = [_quantile(vals, ANCHOR_LOW), _quantile(vals, ANCHOR_HIGH)]

    def norm(t: str, v: float) -> float:
        lo, hi = anchors[t]
        return round(min(1.0, max(0.0, (v - lo) / (hi - lo))), 4)

    return {
        "traits": list(TRAITS),
        "anchors": {t: [round(lo, 4), round(hi, 4)] for t, (lo, hi) in anchors.items()},
        "palettes": {
            str(pid): {
                "raw": {t: round(v, 4) for t, v in raw.items()},
                "traits": {t: norm(t, v) for t, v in raw.items()},
            }
            for pid, raw in sorted(raws.items())
        },
    }


def main() -> None:
    data_dir = Path(str(files("glidingvibe_mcp") / "data"))
    data = json.loads((data_dir / "wada_palettes.json").read_text(encoding="utf-8"))
    out = build(data)
    (data_dir / "palette_traits.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote traits for {len(out['palettes'])} palettes")
    for t, (lo, hi) in out["anchors"].items():
        print(f"  {t:12s} p5={lo:8.3f}  p95={hi:8.3f}")


if __name__ == "__main__":
    main()
