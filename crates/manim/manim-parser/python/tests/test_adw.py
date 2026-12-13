"""Unit tests for shrimply_manim.adw (the Adwaita palette exported to Manim scenes)."""

import os
import re
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shrimply_manim import adw  # noqa: E402

FAMILIES = ("BLUE", "GREEN", "YELLOW", "ORANGE", "RED", "PURPLE", "BROWN", "LIGHT", "DARK")
HEX = re.compile(r"^#[0-9a-f]{6}$")


class TestPalette(unittest.TestCase):
    def test_every_family_has_five_shades(self):
        self.assertEqual(
            sorted(adw.PALETTE),
            sorted(f"{family}{i}" for family in FAMILIES for i in range(1, 6)),
        )

    def test_each_entry_matches_its_module_constant(self):
        # PALETTE is built from hand-written tuples, so a swapped or repeated
        # shade there would silently diverge from the BLUE_1 ... DARK_5 constants.
        for key, color in adw.PALETTE.items():
            family, index = key[:-1], key[-1]
            self.assertEqual(color, getattr(adw, f"{family}_{index}"), key)

    def test_colors_are_lowercase_rgb_hex(self):
        for name in dir(adw):
            if re.match(r"^[A-Z]+_\d$", name) or name.startswith("VIEW_"):
                self.assertRegex(getattr(adw, name), HEX, name)

    def test_shades_within_a_family_are_distinct(self):
        for family in FAMILIES:
            shades = [adw.PALETTE[f"{family}{i}"] for i in range(1, 6)]
            self.assertEqual(len(set(shades)), 5, family)

    def test_light_family_runs_from_white_and_dark_family_ends_at_black(self):
        self.assertEqual(adw.PALETTE["LIGHT1"], "#ffffff")
        self.assertEqual(adw.PALETTE["DARK5"], "#000000")

    def test_view_colors_pair_light_and_dark_backgrounds_with_contrasting_text(self):
        self.assertEqual(adw.VIEW_BG_LIGHT, adw.LIGHT_1)
        self.assertEqual(adw.VIEW_FG_DARK, adw.LIGHT_1)
        self.assertNotEqual(adw.VIEW_BG_DARK, adw.VIEW_FG_DARK)
        self.assertNotEqual(adw.VIEW_BG_LIGHT, adw.VIEW_FG_LIGHT)


if __name__ == "__main__":
    unittest.main()
