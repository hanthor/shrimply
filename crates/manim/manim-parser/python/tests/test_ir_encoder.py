"""Unit tests for shrimply_manim.ir_encoder (frame packets and resource deduplication)."""

import importlib
import os
import sys
import types
import unittest
from fractions import Fraction
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _stub_missing(*names):
    """Register a MagicMock for each importable-name that is not installed.

    ir_encoder pulls in render_pool, which imports numpy and manimlib at module
    level. None of that is used by the encoder, so a missing wheel must not
    block these tests.
    """
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError:
            sys.modules[name] = mock.MagicMock(name=name)


_stub_missing(
    "numpy",
    "PIL",
    "PIL.Image",
    "manimlib",
    "manimlib.mobject",
    "manimlib.mobject.mobject",
    "manimlib.mobject.types",
    "manimlib.mobject.types.surface",
    "manimlib.camera",
    "manimlib.camera.camera",
    "manimlib.renderer",
    "manimlib.renderer.drawing",
    "manimlib.renderer.pipeline",
    "manimlib.renderer.gpu",
    "manimlib.renderer.shader_source",
    "manimlib.renderer.uniform_block",
    "manimlib.scene",
    "manimlib.scene.scene",
)

from shrimply_manim import ir_encoder  # noqa: E402
from shrimply_manim.render_pool import (  # noqa: E402
    PreparedDraw,
    PreparedFrame,
    PreparedPipelineState,
    PreparedTexture,
)

STATE = PreparedPipelineState(
    depth_test=True,
    depth_write=False,
    color_write=True,
    stencil_compare="always",
    stencil_front=("keep", "keep", "replace"),
    stencil_back=("keep", "keep", "invert"),
)

CAMERA = {
    "view": [1, 0, 0, 1],
    "frame_scale": 4,
    "frame_rescale_factors": [0.5, 0.25],
    "pixel_size": 0.01,
    "camera_position": [0, 0, 3],
    "light_position": [1, 2, 3],
}


def draw(source="shader-a", textures=(), data=b"geo", uniforms=b"uni", state=STATE):
    return PreparedDraw(
        source=source,
        state=state,
        textures=tuple(textures),
        vertices=3,
        indices=(0, 1, 2),
        data=data,
        uniforms=uniforms,
    )


def frame(*draws, camera=None):
    return PreparedFrame(
        draws=tuple(draws),
        camera_uniforms=CAMERA if camera is None else camera,
        camera_bytes=b"cam",
        background_rgba=(0.0, 0.0, 0.0, 1.0),
    )


class FakeImage:
    """Stands in for a PIL image so no image decoder is needed."""

    def __init__(self, width, height, pixels):
        self.width = width
        self.height = height
        self._pixels = pixels

    def convert(self, mode):
        self.mode = mode
        return self

    def tobytes(self):
        return self._pixels

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestPacketAndRational(unittest.TestCase):
    def test_packet_wraps_kind_and_payload_with_schema_version(self):
        self.assertEqual(
            ir_encoder.packet("frame", {"a": 1}),
            {
                "schema_version": ir_encoder.SCHEMA_VERSION,
                "body": {"kind": "frame", "payload": {"a": 1}},
            },
        )

    def test_packet_omits_payload_when_none(self):
        self.assertEqual(ir_encoder.packet("done")["body"], {"kind": "done"})

    def test_packet_keeps_falsy_payload_that_is_not_none(self):
        self.assertEqual(ir_encoder.packet("count", 0)["body"], {"kind": "count", "payload": 0})

    def test_rational_is_reduced_numerator_and_denominator(self):
        self.assertEqual(
            ir_encoder.rational(Fraction(6, 4)), {"numerator": 3, "denominator": 2}
        )


class TestCameraScalarsAndVectors(unittest.TestCase):
    def test_numbers_coerces_ints_to_floats(self):
        result = ir_encoder._numbers([1, 2.5])
        self.assertEqual(result, [1.0, 2.5])
        self.assertTrue(all(isinstance(v, float) for v in result))

    def test_numbers_rejects_non_list_and_non_numeric_items(self):
        with self.assertRaises(TypeError):
            ir_encoder._numbers("abc")
        with self.assertRaises(TypeError):
            ir_encoder._numbers([1, "2"])

    def test_number_rejects_non_numbers(self):
        self.assertEqual(ir_encoder._number(3), 3.0)
        with self.assertRaises(TypeError):
            ir_encoder._number("3")
        with self.assertRaises(TypeError):
            ir_encoder._number([3])


class TestEncodeFrame(unittest.TestCase):
    def test_empty_frame_has_camera_and_no_draws_or_resources(self):
        encoder = ir_encoder.Encoder()
        encoded = encoder.encode_frame(2, Fraction(1, 30), frame())
        self.assertEqual(encoded["index"], 2)
        self.assertEqual(encoded["time"], {"numerator": 1, "denominator": 30})
        self.assertEqual(encoded["draws"], [])
        camera = encoded["camera"]
        self.assertEqual(camera["frame_scale"], 4.0)
        self.assertEqual(camera["view"], [1.0, 0.0, 0.0, 1.0])
        self.assertEqual(camera["background_rgba"], [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(camera["uniforms"], b"cam")
        self.assertIsNone(encoder.resources())

    def test_bad_camera_vector_raises(self):
        bad = dict(CAMERA, view="not a list")
        with self.assertRaises(TypeError):
            ir_encoder.Encoder().encode_frame(0, Fraction(0), frame(camera=bad))

    def test_draw_references_freshly_allocated_resource_ids(self):
        encoder = ir_encoder.Encoder()
        encoded = encoder.encode_frame(0, Fraction(0), frame(draw()))
        (entry,) = encoded["draws"]
        # ids come from one counter: pipeline, then geometry, then uniforms
        self.assertEqual(
            (entry["pipeline"], entry["geometry"], entry["uniforms"]), (0, 1, 2)
        )
        self.assertEqual(entry["vertex_count"], 3)
        self.assertEqual(entry["indices"], [0, 1, 2])
        self.assertEqual(entry["textures"], [])

        resources = encoder.resources()
        self.assertEqual(resources["geometry"], [{"id": 1, "bytes": b"geo"}])
        self.assertEqual(resources["uniforms"], [{"id": 2, "bytes": b"uni"}])
        self.assertEqual(resources["textures"], [])
        (pipeline,) = resources["pipelines"]
        self.assertEqual(pipeline["id"], 0)
        self.assertEqual(pipeline["source"], "shader-a")
        self.assertEqual(pipeline["texture_names"], [])
        self.assertEqual(
            pipeline["state"],
            {
                "depth_test": True,
                "depth_write": False,
                "color_write": True,
                "stencil_compare": "always",
                "stencil_front": ["keep", "keep", "replace"],
                "stencil_back": ["keep", "keep", "invert"],
            },
        )

    def test_identical_pipelines_are_sent_once_but_geometry_every_draw(self):
        encoder = ir_encoder.Encoder()
        encoded = encoder.encode_frame(0, Fraction(0), frame(draw(), draw(data=b"geo2")))
        first, second = encoded["draws"]
        self.assertEqual(first["pipeline"], second["pipeline"])
        self.assertNotEqual(first["geometry"], second["geometry"])
        resources = encoder.resources()
        self.assertEqual(len(resources["pipelines"]), 1)
        self.assertEqual(len(resources["geometry"]), 2)

    def test_pipeline_key_distinguishes_source_state_and_texture_names(self):
        other_state = PreparedPipelineState(
            False, False, True, "always", ("keep",) * 3, ("keep",) * 3
        )
        textured = PreparedTexture(binding=1, name="tex", path="a.png")
        encoder = ir_encoder.Encoder()
        with mock.patch.object(ir_encoder.Image, "open", return_value=FakeImage(1, 1, b"px")):
            encoded = encoder.encode_frame(
                0,
                Fraction(0),
                frame(
                    draw("shader-a"),
                    draw("shader-b"),
                    draw("shader-a", state=other_state),
                    draw("shader-a", textures=[textured]),
                ),
            )
        ids = {entry["pipeline"] for entry in encoded["draws"]}
        self.assertEqual(len(ids), 4)

    def test_pipeline_ids_persist_across_frames(self):
        encoder = ir_encoder.Encoder()
        first = encoder.encode_frame(0, Fraction(0), frame(draw()))
        self.assertIsNotNone(encoder.resources())
        second = encoder.encode_frame(1, Fraction(1, 30), frame(draw()))
        self.assertEqual(first["draws"][0]["pipeline"], second["draws"][0]["pipeline"])
        resources = encoder.resources()
        self.assertEqual(resources["pipelines"], [])
        self.assertEqual(len(resources["geometry"]), 1)


class TestTextures(unittest.TestCase):
    def test_texture_is_decoded_to_rgba_once_per_path(self):
        image = FakeImage(2, 3, b"pixels")
        textured = PreparedTexture(binding=4, name="albedo", path="a.png")
        encoder = ir_encoder.Encoder()
        with mock.patch.object(ir_encoder.Image, "open", return_value=image) as opened:
            encoded = encoder.encode_frame(
                0, Fraction(0), frame(draw(textures=[textured]), draw(textures=[textured]))
            )
        opened.assert_called_once_with("a.png")
        self.assertEqual(image.mode, "RGBA")
        first, second = encoded["draws"]
        self.assertEqual(first["textures"], second["textures"])
        (binding,) = first["textures"]
        self.assertEqual(binding["binding"], 4)
        self.assertEqual(binding["name"], "albedo")
        resources = encoder.resources()
        (texture,) = resources["textures"]
        self.assertEqual(texture["id"], binding["texture"])
        self.assertEqual(
            {k: v for k, v in texture.items() if k != "id"},
            {
                "width": 2,
                "height": 3,
                "format": "rgba8",
                "filter": "linear",
                "address": "clamp",
                "bytes": b"pixels",
            },
        )
        self.assertEqual(resources["pipelines"][0]["texture_names"], ["albedo"])

    def test_distinct_paths_get_distinct_textures(self):
        a = PreparedTexture(binding=0, name="t", path="a.png")
        b = PreparedTexture(binding=0, name="t", path="b.png")
        encoder = ir_encoder.Encoder()
        with mock.patch.object(ir_encoder.Image, "open", return_value=FakeImage(1, 1, b"p")) as opened:
            encoder.encode_frame(0, Fraction(0), frame(draw(textures=[a]), draw(textures=[b])))
        self.assertEqual(opened.call_count, 2)
        self.assertEqual(len(encoder.resources()["textures"]), 2)

    def test_unreadable_texture_is_not_cached(self):
        textured = PreparedTexture(binding=0, name="t", path="missing.png")
        encoder = ir_encoder.Encoder()
        with mock.patch.object(ir_encoder.Image, "open", side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                encoder.encode_frame(0, Fraction(0), frame(draw(textures=[textured])))
        self.assertNotIn("missing.png", encoder.texture_ids)
        self.assertEqual(encoder.pending_textures, [])


class TestResources(unittest.TestCase):
    def test_resources_drains_pending_lists(self):
        encoder = ir_encoder.Encoder()
        encoder.encode_frame(0, Fraction(0), frame(draw()))
        self.assertIsNotNone(encoder.resources())
        self.assertIsNone(encoder.resources())
        self.assertEqual(encoder.pending_geometry, [])
        self.assertEqual(encoder.pending_uniforms, [])
        self.assertEqual(encoder.pending_pipelines, [])


if __name__ == "__main__":
    unittest.main()
