"""Color math: sRGB <-> CIE Lab (D65), WCAG contrast, Delta E, mixing.

Everything here is pure and deterministic.
"""

from __future__ import annotations

import math

Lab = tuple[float, float, float]
RGB = tuple[int, int, int]

_WHITE = (0.95047, 1.0, 1.08883)  # D65
_EPS = 216 / 24389
_KAPPA = 24389 / 27


def hex_to_rgb(hex_str: str) -> RGB:
    h = hex_str.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgb_to_hex(rgb: RGB) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _lin(c: float) -> float:
    c /= 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _delin(c: float) -> int:
    c = 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
    return max(0, min(255, round(c * 255)))


def relative_luminance(rgb: RGB) -> float:
    r, g, b = (_lin(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(a: RGB, b: RGB) -> float:
    la, lb = relative_luminance(a), relative_luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def rgb_to_lab(rgb: RGB) -> Lab:
    r, g, b = (_lin(c) for c in rgb)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / _WHITE[0]
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / _WHITE[1]
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / _WHITE[2]

    def f(t: float) -> float:
        return t ** (1 / 3) if t > _EPS else (_KAPPA * t + 16) / 116

    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def lab_to_rgb(lab: Lab) -> RGB:
    """Lab -> sRGB, clipped into gamut."""
    L, a, b = lab
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200

    def finv(t: float) -> float:
        t3 = t**3
        return t3 if t3 > _EPS else (116 * t - 16) / _KAPPA

    x = finv(fx) * _WHITE[0]
    y = (fy**3 if L > _KAPPA * _EPS else L / _KAPPA) * _WHITE[1]
    z = finv(fz) * _WHITE[2]
    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    return _delin(r), _delin(g), _delin(bl)


def to_lch(lab: Lab) -> tuple[float, float, float]:
    L, a, b = lab
    return L, math.hypot(a, b), math.degrees(math.atan2(b, a)) % 360


def delta_e(p: Lab, q: Lab) -> float:
    """CIE76 Delta E. Good enough for diversity, which is all it is used for."""
    return math.dist(p, q)


def mix_lab(p: Lab, q: Lab, t: float) -> Lab:
    """Linear mix in Lab: t=0 gives p, t=1 gives q."""
    return tuple(pi + (qi - pi) * t for pi, qi in zip(p, q))  # type: ignore[return-value]


def with_lightness(lab: Lab, L: float, max_chroma: float | None = None) -> Lab:
    """Same hue, new lightness, optionally capping chroma."""
    _, a, b = lab
    if max_chroma is not None:
        c = math.hypot(a, b)
        if c > max_chroma:
            a, b = a * max_chroma / c, b * max_chroma / c
    return L, a, b
