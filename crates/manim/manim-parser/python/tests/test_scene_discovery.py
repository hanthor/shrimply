"""Unit tests for shrimply_manim.scene_discovery.discover (static Scene class lookup)."""

import os
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# scene_discovery imports msgpack only for its command-line entry point, which
# these tests do not use, so a missing wheel must not block them.
try:
    import msgpack  # noqa: F401
except ImportError:
    sys.modules["msgpack"] = types.ModuleType("msgpack")

from shrimply_manim.scene_discovery import base_name, discover  # noqa: E402

import ast  # noqa: E402


class TestBaseName(unittest.TestCase):
    def expr(self, text):
        return ast.parse(text, mode="eval").body

    def test_name_and_attribute_resolve(self):
        self.assertEqual(base_name(self.expr("Scene")), "Scene")
        self.assertEqual(base_name(self.expr("manim.ThreeDScene")), "ThreeDScene")

    def test_other_expressions_do_not_resolve(self):
        self.assertIsNone(base_name(self.expr("make_base()")))
        self.assertIsNone(base_name(self.expr("bases[0]")))


class TestDiscover(unittest.TestCase):
    def discover_source(self, source):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scenes.py"
            path.write_text(textwrap.dedent(source))
            return discover(path)

    def test_direct_scene_subclasses_are_found_in_source_order(self):
        self.assertEqual(
            self.discover_source(
                """
                from manimlib import *
                class Second(Scene): pass
                class First(InteractiveScene): pass
                """
            ),
            ["Second", "First"],
        )

    def test_attribute_bases_are_found(self):
        self.assertEqual(
            self.discover_source("class A(manimlib.ThreeDScene): pass"),
            ["A"],
        )

    def test_indirect_subclasses_are_found_even_when_defined_before_their_base(self):
        self.assertEqual(
            self.discover_source(
                """
                class Leaf(Middle): pass
                class Middle(Root): pass
                class Root(Scene): pass
                """
            ),
            ["Leaf", "Middle", "Root"],
        )

    def test_non_scene_classes_and_nested_classes_are_ignored(self):
        self.assertEqual(
            self.discover_source(
                """
                class Helper: pass
                class Config(Base): pass
                class Holder:
                    class Nested(Scene): pass
                class Real(Scene): pass
                """
            ),
            ["Real"],
        )

    def test_class_with_any_scene_base_among_several_is_found(self):
        self.assertEqual(
            self.discover_source("class Mixed(Mixin, Scene): pass"),
            ["Mixed"],
        )

    def test_call_expression_base_is_ignored_without_error(self):
        self.assertEqual(self.discover_source("class A(make_base()): pass"), [])

    def test_empty_source_has_no_scenes(self):
        self.assertEqual(self.discover_source(""), [])

    def test_source_is_parsed_not_imported(self):
        self.assertEqual(
            self.discover_source(
                """
                raise RuntimeError("must not run")
                class A(Scene): pass
                """
            ),
            ["A"],
        )

    def test_syntax_error_is_reported(self):
        with self.assertRaises(SyntaxError):
            self.discover_source("class A(Scene:")


if __name__ == "__main__":
    unittest.main()
