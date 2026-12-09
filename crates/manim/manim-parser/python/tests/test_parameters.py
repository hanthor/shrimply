"""Unit tests for shrimply_manim.parameters (editor-reflected scene parameters)."""

import os
import sys
import unittest
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shrimply_manim import adw, parameters  # noqa: E402


class ParametersTestCase(unittest.TestCase):
    def setUp(self):
        # Module state is global: start every test from an empty, inactive pass.
        parameters.begin({})
        parameters.cancel()

    def tearDown(self):
        parameters.cancel()


def int_override(value):
    return {"kind": "integer", "value": value}


class TestLifecycle(ParametersTestCase):
    def test_defaults_are_returned_untouched_outside_a_reflection_pass(self):
        parameters.cancel()
        self.assertEqual(parameters.use_int(3), 3)
        self.assertEqual(parameters.use_string("x"), "x")
        reflected, current = parameters.finish()
        self.assertEqual(reflected, [])
        self.assertTrue(current)

    def test_finish_returns_reflected_parameters_and_ends_the_pass(self):
        parameters.begin({})
        parameters.use_int(3, key="count")
        reflected, _ = parameters.finish()
        self.assertEqual([p["key"] for p in reflected], ["count"])
        self.assertEqual(parameters.use_int(4, key="count"), 4)
        again, _ = parameters.finish()
        self.assertEqual(len(again), 1, "no pass is active after finish(), nothing more is recorded")

    def test_begin_resets_state_from_a_previous_pass(self):
        parameters.begin({})
        parameters.use_int(3, key="count")
        parameters.begin({})
        parameters.use_int(3, key="count")
        reflected, current = parameters.finish()
        self.assertEqual(len(reflected), 1)
        self.assertFalse(current)

    def test_duplicate_key_in_one_pass_is_rejected(self):
        parameters.begin({})
        parameters.use_int(1, key="same")
        with self.assertRaisesRegex(ValueError, "duplicate Manim parameter key 'same'"):
            parameters.use_bool(True, key="same")

    def test_missing_key_and_label_are_derived_from_the_ordinal(self):
        parameters.begin({})
        parameters.use_int(1)
        parameters.use_bool(False)
        reflected, _ = parameters.finish()
        self.assertEqual([p["key"] for p in reflected], ["parameter-1", "parameter-2"])
        self.assertEqual([p["label"] for p in reflected], ["Integer 1", "Boolean 2"])

    def test_label_falls_back_to_the_key(self):
        parameters.begin({})
        parameters.use_int(1, key="count")
        reflected, _ = parameters.finish()
        self.assertEqual(reflected[0]["label"], "count")


class TestOverrideHandling(ParametersTestCase):
    def test_matching_override_wins_and_render_stays_current(self):
        parameters.begin({"count": int_override(7)})
        self.assertEqual(parameters.use_int(3, key="count"), 7)
        reflected, current = parameters.finish()
        self.assertTrue(current)
        self.assertEqual(reflected[0]["default"], int_override(3))
        self.assertEqual(reflected[0]["value"], int_override(7))

    def test_missing_override_uses_default_and_marks_render_stale(self):
        parameters.begin({})
        self.assertEqual(parameters.use_int(3, key="count"), 3)
        _, current = parameters.finish()
        self.assertFalse(current)

    def test_override_of_wrong_kind_is_ignored_and_marks_render_stale(self):
        parameters.begin({"count": {"kind": "float", "value": 9.0}})
        self.assertEqual(parameters.use_int(3, key="count"), 3)
        _, current = parameters.finish()
        self.assertFalse(current)

    def test_invalid_override_value_falls_back_to_default(self):
        parameters.begin({"count": int_override("seven")})
        self.assertEqual(parameters.use_int(3, key="count"), 3)
        _, current = parameters.finish()
        self.assertFalse(current)

    def test_non_dict_override_is_treated_as_missing(self):
        parameters.begin({"count": 7})
        self.assertEqual(parameters.use_int(3, key="count"), 3)
        _, current = parameters.finish()
        self.assertFalse(current)


class TestUseInt(ParametersTestCase):
    def test_control_describes_range_and_step(self):
        parameters.begin({"n": int_override(5)})
        parameters.use_int(5, min=0, max=10, step=5, key="n")
        reflected, _ = parameters.finish()
        self.assertEqual(
            reflected[0]["control"],
            {"kind": "integer", "minimum": 0, "maximum": 10, "step": 5},
        )

    def test_override_outside_range_is_rejected(self):
        parameters.begin({"n": int_override(11)})
        self.assertEqual(parameters.use_int(5, min=0, max=10, key="n"), 5)
        self.assertFalse(parameters.finish()[1])

    def test_bool_override_is_not_accepted_as_an_int(self):
        parameters.begin({"n": int_override(True)})
        self.assertEqual(parameters.use_int(5, key="n"), 5)
        self.assertFalse(parameters.finish()[1])

    def test_argument_validation(self):
        with self.assertRaises(TypeError):
            parameters.use_int(True)
        with self.assertRaises(TypeError):
            parameters.use_int(1.5)
        with self.assertRaises(TypeError):
            parameters.use_int(1, min=1.0)
        with self.assertRaises(TypeError):
            parameters.use_int(1, max=True)
        with self.assertRaisesRegex(ValueError, "step"):
            parameters.use_int(1, step=0)
        with self.assertRaisesRegex(ValueError, "min must not exceed max"):
            parameters.use_int(1, min=5, max=1)
        with self.assertRaisesRegex(ValueError, "outside its range"):
            parameters.use_int(11, min=0, max=10)
        with self.assertRaisesRegex(ValueError, "outside its range"):
            parameters.use_int(-1, min=0, max=10)


class TestUseFloat(ParametersTestCase):
    def test_int_default_is_returned_as_float(self):
        parameters.begin({})
        value = parameters.use_float(2, key="x")
        self.assertIsInstance(value, float)
        self.assertEqual(value, 2.0)

    def test_override_applies_and_control_carries_bounds(self):
        parameters.begin({"x": {"kind": "float", "value": 0.5}})
        value = parameters.use_float(0.25, min=0, max=1, step=0.05, key="x")
        reflected, current = parameters.finish()
        self.assertEqual(value, 0.5)
        self.assertTrue(current)
        self.assertEqual(
            reflected[0]["control"],
            {"kind": "float", "minimum": 0.0, "maximum": 1.0, "step": 0.05},
        )

    def test_non_finite_and_out_of_range_overrides_are_rejected(self):
        for bad in (float("nan"), float("inf"), 2.0, -0.1, 1):
            parameters.begin({"x": {"kind": "float", "value": bad}})
            self.assertEqual(parameters.use_float(0.5, min=0, max=1, key="x"), 0.5, bad)
            self.assertFalse(parameters.finish()[1], bad)

    def test_argument_validation(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            parameters.use_float(float("nan"))
        with self.assertRaisesRegex(ValueError, "finite"):
            parameters.use_float(0.0, max=float("inf"))
        with self.assertRaises(TypeError):
            parameters.use_float(True)
        with self.assertRaises(TypeError):
            parameters.use_float("1.0")
        with self.assertRaisesRegex(ValueError, "step must be positive"):
            parameters.use_float(0.0, step=0)
        with self.assertRaisesRegex(ValueError, "min must not exceed max"):
            parameters.use_float(0.0, min=2, max=1)
        with self.assertRaisesRegex(ValueError, "outside its range"):
            parameters.use_float(5.0, min=0, max=1)


class TestUseFraction(ParametersTestCase):
    def encoded(self, numerator, denominator):
        return {"kind": "fraction", "value": {"numerator": numerator, "denominator": denominator}}

    def test_default_returned_outside_a_pass(self):
        self.assertEqual(parameters.use_fraction(Fraction(1, 3)), Fraction(1, 3))

    def test_exact_override_keeps_render_current(self):
        parameters.begin({"f": self.encoded(1, 4)})
        self.assertEqual(parameters.use_fraction(Fraction(1, 3), key="f"), Fraction(1, 4))
        reflected, current = parameters.finish()
        self.assertTrue(current)
        self.assertEqual(reflected[0]["default"], self.encoded(1, 3))
        self.assertEqual(reflected[0]["value"], self.encoded(1, 4))

    def test_unreduced_override_is_normalised_and_marks_render_stale(self):
        parameters.begin({"f": self.encoded(2, 4)})
        self.assertEqual(parameters.use_fraction(Fraction(1, 3), key="f"), Fraction(1, 2))
        reflected, current = parameters.finish()
        self.assertFalse(current)
        self.assertEqual(reflected[0]["value"], self.encoded(1, 2))

    def test_legacy_float_and_integer_overrides_migrate_and_mark_stale(self):
        parameters.begin({"f": {"kind": "float", "value": 0.1}})
        self.assertEqual(parameters.use_fraction(Fraction(1, 3), key="f"), Fraction(1, 10))
        self.assertFalse(parameters.finish()[1])

        parameters.begin({"f": {"kind": "integer", "value": 3}})
        self.assertEqual(parameters.use_fraction(Fraction(1, 3), key="f"), Fraction(3))
        self.assertFalse(parameters.finish()[1])

    def test_invalid_overrides_fall_back_to_default(self):
        bad_overrides = [
            self.encoded(1, 0),
            {"kind": "fraction", "value": {"numerator": 1}},
            {"kind": "fraction", "value": {"numerator": True, "denominator": 2}},
            {"kind": "float", "value": float("nan")},
            {"kind": "float", "value": True},
            {"kind": "integer", "value": True},
            {"kind": "string", "value": "1/2"},
        ]
        for override in bad_overrides:
            parameters.begin({"f": override})
            self.assertEqual(parameters.use_fraction(Fraction(1, 3), key="f"), Fraction(1, 3), override)
            self.assertFalse(parameters.finish()[1], override)

    def test_missing_override_marks_render_stale(self):
        parameters.begin({})
        self.assertEqual(parameters.use_fraction(Fraction(1, 3), key="f"), Fraction(1, 3))
        self.assertFalse(parameters.finish()[1])

    def test_default_must_be_a_fraction(self):
        with self.assertRaises(TypeError):
            parameters.use_fraction(0.5)


class TestUseColor(ParametersTestCase):
    def test_palette_names_resolve_case_and_separator_insensitively(self):
        for name in ("blue3", "BLUE_3", "blue-3", "Blue3"):
            self.assertEqual(parameters.use_color(name), adw.BLUE_3, name)

    def test_hex_default_is_lowercased(self):
        self.assertEqual(parameters.use_color("#ABCDEF"), "#abcdef")

    def test_override_is_formatted_as_hex(self):
        parameters.begin({"c": {"kind": "color", "value": {"r": 1, "g": 2, "b": 255, "a": 255}}})
        self.assertEqual(parameters.use_color("#000000", key="c"), "#0102ff")
        reflected, current = parameters.finish()
        self.assertTrue(current)
        self.assertEqual(
            reflected[0]["default"],
            {"kind": "color", "value": {"r": 0, "g": 0, "b": 0, "a": 255}},
        )

    def test_invalid_override_channels_fall_back_to_default(self):
        bad_values = [
            {"r": 256, "g": 0, "b": 0, "a": 255},
            {"r": -1, "g": 0, "b": 0, "a": 255},
            {"r": 0, "g": 0, "b": 0},
            {"r": "0", "g": 0, "b": 0, "a": 255},
        ]
        for bad in bad_values:
            parameters.begin({"c": {"kind": "color", "value": bad}})
            self.assertEqual(parameters.use_color("#102030", key="c"), "#102030", bad)
            self.assertFalse(parameters.finish()[1], bad)

    def test_bad_defaults_are_rejected(self):
        with self.assertRaises(TypeError):
            parameters.use_color(123)
        with self.assertRaisesRegex(ValueError, "unknown color"):
            parameters.use_color("chartreuse")
        with self.assertRaisesRegex(ValueError, "invalid color"):
            parameters.use_color("#zzzzzz")


class TestUseOption(ParametersTestCase):
    def test_default_is_first_option_when_omitted(self):
        self.assertEqual(parameters.use_option(["a", "b"]), "a")

    def test_override_must_be_one_of_the_options(self):
        parameters.begin({"o": {"kind": "option", "value": "b"}})
        self.assertEqual(parameters.use_option(["a", "b"], key="o"), "b")
        self.assertTrue(parameters.finish()[1])

        parameters.begin({"o": {"kind": "option", "value": "z"}})
        self.assertEqual(parameters.use_option(["a", "b"], key="o"), "a")
        self.assertFalse(parameters.finish()[1])

    def test_control_lists_the_options(self):
        parameters.begin({})
        parameters.use_option(("a", "b"), "b", key="o")
        reflected, _ = parameters.finish()
        self.assertEqual(reflected[0]["control"], {"kind": "option", "options": ["a", "b"]})
        self.assertEqual(reflected[0]["default"]["value"], "b")

    def test_argument_validation(self):
        with self.assertRaises(ValueError):
            parameters.use_option([])
        with self.assertRaises(ValueError):
            parameters.use_option(["a", 1])
        with self.assertRaisesRegex(ValueError, "unique"):
            parameters.use_option(["a", "a"])
        with self.assertRaisesRegex(ValueError, "one of its options"):
            parameters.use_option(["a", "b"], "c")


class TestUseBoolAndString(ParametersTestCase):
    def test_bool_override(self):
        parameters.begin({"b": {"kind": "boolean", "value": True}})
        self.assertIs(parameters.use_bool(False, key="b"), True)
        self.assertTrue(parameters.finish()[1])

    def test_bool_rejects_non_bool_override_and_default(self):
        parameters.begin({"b": {"kind": "boolean", "value": 1}})
        self.assertIs(parameters.use_bool(False, key="b"), False)
        self.assertFalse(parameters.finish()[1])
        with self.assertRaises(TypeError):
            parameters.use_bool(1)

    def test_string_override(self):
        parameters.begin({"s": {"kind": "string", "value": "hello"}})
        self.assertEqual(parameters.use_string("x", key="s"), "hello")
        self.assertTrue(parameters.finish()[1])

    def test_string_rejects_non_string_override_and_default(self):
        parameters.begin({"s": {"kind": "string", "value": 5}})
        self.assertEqual(parameters.use_string("x", key="s"), "x")
        self.assertFalse(parameters.finish()[1])
        with self.assertRaises(TypeError):
            parameters.use_string(5)


class TestReflectAntiAliasing(ParametersTestCase):
    def test_one_sample_is_normalised_to_zero(self):
        self.assertEqual(parameters.reflect_anti_aliasing(1), 0)
        self.assertEqual(parameters.reflect_anti_aliasing(0), 0)

    def test_invalid_sample_counts_are_rejected(self):
        with self.assertRaises(TypeError):
            parameters.reflect_anti_aliasing(True)
        with self.assertRaises(TypeError):
            parameters.reflect_anti_aliasing(4.0)
        with self.assertRaisesRegex(ValueError, "0, 1, 2, 4, 8, or 16"):
            parameters.reflect_anti_aliasing(3)

    def test_valid_override_is_applied_under_a_fixed_key(self):
        parameters.begin({"shrimply-anti-aliasing": int_override(8)})
        self.assertEqual(parameters.reflect_anti_aliasing(4), 8)
        reflected, current = parameters.finish()
        self.assertTrue(current)
        self.assertEqual(reflected[0]["key"], "shrimply-anti-aliasing")
        self.assertEqual(reflected[0]["control"], {"kind": "anti_aliasing"})

    def test_invalid_override_falls_back_and_marks_render_stale(self):
        parameters.begin({"shrimply-anti-aliasing": int_override(3)})
        self.assertEqual(parameters.reflect_anti_aliasing(4), 4)
        self.assertFalse(parameters.finish()[1])

    def test_absent_override_keeps_render_current(self):
        parameters.begin({})
        self.assertEqual(parameters.reflect_anti_aliasing(4), 4)
        self.assertTrue(parameters.finish()[1])


class TestAdwPalette(unittest.TestCase):
    def test_palette_has_five_shades_per_family_and_valid_hex(self):
        families = {"BLUE", "GREEN", "YELLOW", "ORANGE", "RED", "PURPLE", "BROWN", "LIGHT", "DARK"}
        self.assertEqual(len(adw.PALETTE), len(families) * 5)
        for name, color in adw.PALETTE.items():
            self.assertEqual(len(color), 7, name)
            self.assertTrue(color.startswith("#"), name)
            int(color[1:], 16)
            self.assertEqual(getattr(adw, name.replace(name[-1], "_" + name[-1])), color)


if __name__ == "__main__":
    unittest.main()
