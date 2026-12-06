import asyncio
import json
from importlib.resources import files

import pytest

from glidingvibe_mcp import build, engine
from glidingvibe_mcp.color import contrast_ratio, hex_to_rgb, lab_to_rgb, rgb_to_lab

CAT = engine.catalog()
ALL_IDS = sorted(CAT.palettes)


def test_traits_file_is_up_to_date():
    data = json.loads((files("glidingvibe_mcp") / "data" / "wada_palettes.json").read_text())
    fresh = build.build(data)
    stored = json.loads((files("glidingvibe_mcp") / "data" / "palette_traits.json").read_text())
    assert fresh == stored, "run: python -m glidingvibe_mcp.build"


def test_traits_in_unit_range():
    for t in CAT.traits.values():
        assert set(t) == set(CAT.trait_names)
        assert all(0.0 <= v <= 1.0 for v in t.values())


def test_every_style_has_traits():
    for s in CAT.styles.values():
        traits = s["color"]["wada_filter"]["traits"]
        assert traits and set(traits) <= set(CAT.trait_names)


def test_lab_roundtrip():
    for rgb in [(0, 0, 0), (255, 255, 255), (12, 200, 99), (249, 193, 206)]:
        assert lab_to_rgb(rgb_to_lab(rgb)) == rgb


@pytest.mark.parametrize("style_id", CAT.style_order)
def test_suggest_per_style(style_id):
    r = engine.suggest(style_id)
    assert r == engine.suggest(style_id)  # deterministic
    pals = r["palettes"]
    assert len(pals) == 4
    sizes = CAT.styles[style_id]["color"]["wada_filter"]["combo_size"]
    assert all(p["size"] in sizes for p in pals)
    for i, p in enumerate(pals):
        for q in pals[i + 1 :]:
            assert len({c["id"] for c in p["colors"]} & {c["id"] for c in q["colors"]}) <= engine.MAX_SHARED_COLORS


def test_suggestions_come_from_top_pool():
    targets = {"temperature": 0.8, "saturation": 0.3}
    r = engine.suggest(traits=targets, count=4)
    resolved = engine.resolve_targets(None, targets)
    ranked = sorted(ALL_IDS, key=lambda p: (-engine.score(CAT.traits[p], resolved), p))
    assert r["palettes"][0]["id"] == ranked[0]
    assert {p["id"] for p in r["palettes"]} <= set(ranked[: engine.POOL_SIZE])


def test_exclude_and_refine():
    first = engine.suggest(traits={"temperature": 0.4, "saturation": 0.5})
    shown = [p["id"] for p in first["palettes"]]
    warmer = engine.suggest(traits={"temperature": 0.8, "saturation": 0.5}, exclude=shown)
    assert not set(shown) & {p["id"] for p in warmer["palettes"]}
    mean = lambda r: sum(p["traits"]["temperature"] for p in r["palettes"]) / len(r["palettes"])  # noqa: E731
    assert mean(warmer) > mean(first)


def test_user_value_keeps_style_weight():
    t = engine.resolve_targets(CAT.styles["warm_editorial"], {"temperature": 0.9})
    assert t["temperature"] == {"value": 0.9, "weight": 2.0}


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"style_id": "nope"},
        {"traits": {"vibes": 0.5}},
        {"traits": {"lightness": 1.5}},
        {"traits": {"lightness": {"weight": 2}}},
        {"traits": {"lightness": 0.5}, "count": 0},
    ],
)
def test_bad_input(kwargs):
    with pytest.raises(engine.InputError):
        engine.suggest(**kwargs)


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_apply_contrast_all_palettes(mode):
    for pid in ALL_IDS:
        a = engine.apply(pid, mode=mode)
        roles = {k: hex_to_rgb(v["hex"]) for k, v in a["roles"].items()}
        assert contrast_ratio(roles["text"], roles["background"]) >= engine.AA_TEXT, pid
        assert contrast_ratio(roles["text"], roles["surface"]) >= engine.AA_TEXT, pid
        assert contrast_ratio(roles["on_accent"], roles["accent"]) >= engine.AA_TEXT, pid
        accent_ok = contrast_ratio(roles["accent"], roles["background"]) >= engine.AA_UI
        assert accent_ok or a["warnings"], pid
        bg_l = rgb_to_lab(roles["background"])[0]
        assert bg_l >= 85 if mode == "light" else bg_l <= 26, pid


def test_apply_merges_style_tokens():
    a = engine.apply(118, "retro_terminal")
    assert a["mode"] == "dark"
    tok = a["css_tokens"]
    assert tok["--font-body"] == CAT.styles["retro_terminal"]["css_tokens"]["--font-body"]
    assert tok["--bg"] == a["roles"]["background"]["hex"]
    # the glow shadow used the old text color; it must follow the new one
    r, g, b = hex_to_rgb(tok["--text"])
    assert f"rgba({r}, {g}, {b}, 0.25)" in tok["--shadow"]
    assert "#33ff66" not in a["css"].lower()


def test_mcp_tools_registered():
    from fastmcp import Client

    from glidingvibe_mcp.server import mcp

    async def run():
        async with Client(mcp) as c:
            names = {t.name for t in await c.list_tools()}
            res = await c.call_tool("suggest_palettes", {"style_id": "kinetic_zine", "count": 2})
            return names, res.data

    names, data = asyncio.run(run())
    assert names == {
        "list_styles",
        "get_style",
        "suggest_palettes",
        "apply_palette",
        "get_palette",
        "check_contrast",
        "describe_traits",
    }
    assert len(data["palettes"]) == 2 and "credit" in data


def test_get_palette():
    p = engine.get_palette(118)
    assert p["id"] == 118
    assert [c["id"] for c in p["colors"]] == CAT.palettes[118]
    assert set(p["traits"]) == set(CAT.trait_names)
    for bad in (0, 9999):
        with pytest.raises(engine.InputError):
            engine.get_palette(bad)


def test_check_contrast():
    r = engine.check_contrast("#000", "ffffff")
    assert r["ratio"] == 21.0 and r["aa_text"] and r["aaa_text"]
    assert r["foreground"] == "#000000"
    grey = engine.check_contrast("#777777", "#ffffff")  # about 4.48:1
    assert not grey["aa_text"] and grey["aa_large_text"] and grey["aa_ui"]
    same = engine.check_contrast("#abc", "#aabbcc")
    assert same["ratio"] == 1.0 and not same["aa_ui"]


@pytest.mark.parametrize("bad", ["red", "#12345", "#ggg", "", "#1234567"])
def test_check_contrast_bad_hex(bad):
    with pytest.raises(engine.InputError):
        engine.check_contrast(bad, "#fff")
