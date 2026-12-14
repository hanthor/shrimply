"""Unit tests for shrimply_manim.ir_worker (socket framing and the render protocol)."""

import dataclasses
import importlib
import os
import struct
import sys
import types
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _stub_missing(*names):
    """Register a MagicMock for each importable-name that is not installed.

    ir_worker pulls in render_pool, which imports numpy and manimlib at module
    level, and cyclopts for its command line. None of that is used by the
    protocol code under test, so a missing wheel must not block these tests.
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

# cyclopts is only the command-line shell; its decorator must hand the function
# back unchanged so that main stays callable.
try:
    importlib.import_module("cyclopts")
except ImportError:

    class _App:
        def __init__(self, *args, **kwargs):
            pass

        def default(self, function):
            return function

    sys.modules["cyclopts"] = types.SimpleNamespace(App=_App)

# shrimply_manim.worker imports Manim and prints at import time; the worker's
# only role here is load_scene, which each test replaces.
_worker_stub = types.ModuleType("shrimply_manim.worker")
_worker_stub.load_scene = mock.Mock(name="load_scene")
sys.modules["shrimply_manim.worker"] = _worker_stub

# ir_worker clears sys.argv at import to hide the worker arguments from Manim.
_saved_argv = list(sys.argv)
try:
    import msgpack
except ImportError:  # pragma: no cover - the CI job installs msgpack
    raise unittest.SkipTest("msgpack is not installed")

from shrimply_manim import ir_worker  # noqa: E402
from shrimply_manim.worker_types import WorkerArguments  # noqa: E402

sys.argv = _saved_argv


def frame_bytes(value):
    body = msgpack.packb(value, use_bin_type=True)
    return struct.pack(">I", len(body)) + body


class FakeSocket:
    """Serves queued bytes in fixed-size chunks and records what is sent."""

    def __init__(self, incoming=b"", chunk=None, fail_send_after=None):
        self.incoming = bytearray(incoming)
        self.chunk = chunk
        self.sent = bytearray()
        self.send_calls = 0
        self.fail_send_after = fail_send_after
        self.connected_to = None
        self.closed = False

    def connect(self, address):
        self.connected_to = address

    def recv(self, size):
        size = min(size, self.chunk) if self.chunk else size
        data = bytes(self.incoming[:size])
        del self.incoming[:size]
        return data

    def sendall(self, data):
        if self.fail_send_after is not None and self.send_calls >= self.fail_send_after:
            raise OSError("broken pipe")
        self.send_calls += 1
        self.sent.extend(data)

    def close(self):
        self.closed = True

    def sent_messages(self):
        messages = []
        data = bytes(self.sent)
        while data:
            (length,) = struct.unpack(">I", data[:4])
            messages.append(msgpack.unpackb(data[4 : 4 + length], raw=False))
            data = data[4 + length :]
        return messages


class FakeEncoder:
    """Stands in for Encoder: one resources packet is pending after frame 0."""

    def __init__(self):
        self.pending = None

    def encode_frame(self, index, position, prepared):
        if index == 0:
            self.pending = {"textures": ["a"]}
        return {"index": index, "position": [position.numerator, position.denominator]}

    def resources(self):
        pending, self.pending = self.pending, None
        return pending


ARGS = WorkerArguments(
    socket="/run/shrimply.sock",
    source=Path("/tmp/scene.py"),
    scene="Intro",
    width=640,
    height=360,
    fps="30",
)


class TestReceiveExact(unittest.TestCase):
    def test_reassembles_a_value_split_across_reads(self):
        sock = FakeSocket(b"abcdefgh", chunk=3)
        self.assertEqual(ir_worker.receive_exact(sock, 8), b"abcdefgh")

    def test_leaves_bytes_beyond_the_requested_size_unread(self):
        sock = FakeSocket(b"abcdef")
        self.assertEqual(ir_worker.receive_exact(sock, 4), b"abcd")
        self.assertEqual(bytes(sock.incoming), b"ef")

    def test_closed_socket_mid_value_raises_eof(self):
        sock = FakeSocket(b"abc")
        with self.assertRaisesRegex(EOFError, "socket closed"):
            ir_worker.receive_exact(sock, 8)

    def test_zero_size_reads_nothing(self):
        sock = FakeSocket(b"abc")
        self.assertEqual(ir_worker.receive_exact(sock, 0), b"")
        self.assertEqual(bytes(sock.incoming), b"abc")


class TestReceiveParameters(unittest.TestCase):
    def test_decodes_the_length_prefixed_map(self):
        overrides = {"Intro": {"speed": 2, "label": "x"}}
        sock = FakeSocket(frame_bytes(overrides), chunk=2)
        self.assertEqual(ir_worker.receive_parameters(sock), overrides)

    def test_rejects_a_value_that_is_not_a_map(self):
        sock = FakeSocket(frame_bytes([1, 2, 3]))
        with self.assertRaisesRegex(TypeError, "must be a map"):
            ir_worker.receive_parameters(sock)


class TestSend(unittest.TestCase):
    def test_prefixes_the_msgpack_body_with_a_big_endian_length(self):
        sock = FakeSocket()
        ir_worker.send(sock, {"kind": "x", "data": b"\x00\x01"})
        raw = bytes(sock.sent)
        (length,) = struct.unpack(">I", raw[:4])
        self.assertEqual(length, len(raw) - 4)
        self.assertEqual(
            msgpack.unpackb(raw[4:], raw=False), {"kind": "x", "data": b"\x00\x01"}
        )

    def test_uses_a_single_sendall_so_frames_cannot_interleave(self):
        sock = FakeSocket()
        ir_worker.send(sock, {"a": 1})
        self.assertEqual(sock.send_calls, 1)


class RunCase(unittest.TestCase):
    def run_worker(self, load_scene, sock=None, args=ARGS, overrides=None):
        sock = sock or FakeSocket(frame_bytes({} if overrides is None else overrides))
        _worker_stub.load_scene = mock.Mock(side_effect=load_scene)
        with mock.patch.object(
            ir_worker.socket, "socket", return_value=sock
        ), mock.patch.object(ir_worker, "Encoder", FakeEncoder):
            try:
                ir_worker.run(args)
            finally:
                self.load_scene = _worker_stub.load_scene
        return sock

    @staticmethod
    def kinds(sock):
        return [message["body"]["kind"] for message in sock.sent_messages()]


class TestRunSuccess(RunCase):
    def finish(self, frames, parameters=None):
        def load_scene(source, scene, width, height, fps, emit, parameter_overrides):
            for index in range(frames):
                emit(index, Fraction(index, 30), object())
            return ["Intro", "Outro"], "Intro", parameters or [{"name": "p"}], True, 4

        return load_scene

    def test_streams_frames_then_scene_then_finished(self):
        sock = self.run_worker(self.finish(2))
        self.assertEqual(sock.connected_to, "/run/shrimply.sock")
        self.assertEqual(
            self.kinds(sock),
            [
                "progress",  # loading_scene
                "resources",  # pending after frame 0 only
                "frames",
                "progress",
                "frames",
                "progress",
                "scene",
                "finished",
            ],
        )
        self.assertTrue(sock.closed)

    def test_progress_counts_emitted_frames(self):
        sock = self.run_worker(self.finish(2))
        progress = [
            m["body"]["payload"]
            for m in sock.sent_messages()
            if m["body"]["kind"] == "progress"
        ]
        self.assertEqual(
            progress,
            [
                {"stage": "loading_scene", "completed": 0, "total": 0},
                {"stage": "streaming_frames", "completed": 1, "total": 0},
                {"stage": "streaming_frames", "completed": 2, "total": 0},
            ],
        )

    def test_scene_packet_describes_the_render(self):
        parameters = [{"name": "p", "value": 3}]
        sock = self.run_worker(self.finish(3, parameters))
        scene = next(
            m["body"]["payload"]
            for m in sock.sent_messages()
            if m["body"]["kind"] == "scene"
        )
        self.assertEqual(scene["scene"], "Intro")
        self.assertEqual(scene["scenes"], ["Intro", "Outro"])
        self.assertEqual((scene["width"], scene["height"]), (640, 360))
        self.assertEqual(scene["samples"], 4)
        self.assertEqual(scene["fps"], {"numerator": 30, "denominator": 1})
        self.assertEqual(scene["duration"], {"numerator": 1, "denominator": 10})
        self.assertEqual(scene["frame_count"], 3)
        self.assertTrue(scene["complete"])
        self.assertTrue(scene["render_is_current"])
        self.assertEqual(msgpack.unpackb(scene["parameters"], raw=False), parameters)

    def test_zero_frames_gives_zero_duration(self):
        sock = self.run_worker(self.finish(0))
        scene = next(
            m["body"]["payload"]
            for m in sock.sent_messages()
            if m["body"]["kind"] == "scene"
        )
        self.assertEqual(scene["frame_count"], 0)
        self.assertEqual(scene["duration"], {"numerator": 0, "denominator": 1})

    def test_hands_received_overrides_and_arguments_to_load_scene(self):
        overrides = {"Intro": {"speed": 2}}
        self.run_worker(self.finish(1), overrides=overrides)
        args, kwargs = self.load_scene.call_args
        self.assertEqual(args[:4], (ARGS.source, "Intro", 640, 360))
        self.assertEqual(args[4], Fraction(30))
        self.assertEqual(kwargs, {"parameter_overrides": overrides})

    def test_fractional_fps_is_kept_exact(self):
        args = dataclasses.replace(ARGS, fps="30000/1001")
        sock = self.run_worker(self.finish(1001), args=args)
        scene = next(
            m["body"]["payload"]
            for m in sock.sent_messages()
            if m["body"]["kind"] == "scene"
        )
        self.assertEqual(scene["fps"], {"numerator": 30000, "denominator": 1001})
        self.assertEqual(scene["duration"], {"numerator": 1001 * 1001, "denominator": 30000})


class TestRunFailure(RunCase):
    def error_text(self, sock):
        last = sock.sent_messages()[-1]["body"]
        self.assertEqual(last["kind"], "error")
        return last["payload"]

    def test_non_contiguous_frame_index_is_reported_and_raised(self):
        def load_scene(source, scene, width, height, fps, emit, parameter_overrides):
            emit(1, Fraction(0), object())

        sock = FakeSocket(frame_bytes({}))
        with self.assertRaisesRegex(RuntimeError, "not contiguous; expected 0"):
            self.run_worker(load_scene, sock=sock)
        self.assertIn("not contiguous; expected 0", self.error_text(sock))
        self.assertNotIn("scene", self.kinds(sock))
        self.assertTrue(sock.closed)

    def test_manim_community_import_gets_a_managl_hint(self):
        def load_scene(*args, **kwargs):
            raise ModuleNotFoundError("No module named 'manim'", name="manim")

        sock = FakeSocket(frame_bytes({}))
        with self.assertRaises(ModuleNotFoundError):
            self.run_worker(load_scene, sock=sock)
        text = self.error_text(sock)
        self.assertIn("ManimGL", text)
        self.assertIn("from manimlib import *", text)

    def test_other_missing_modules_get_no_hint(self):
        def load_scene(*args, **kwargs):
            raise ModuleNotFoundError("No module named 'scipy'", name="scipy")

        sock = FakeSocket(frame_bytes({}))
        with self.assertRaises(ModuleNotFoundError):
            self.run_worker(load_scene, sock=sock)
        text = self.error_text(sock)
        self.assertIn("scipy", text)
        self.assertNotIn("ManimGL", text)

    def test_unreachable_peer_does_not_mask_the_original_error(self):
        def load_scene(*args, **kwargs):
            raise ValueError("bad scene")

        # The first send (loading_scene progress) works; the error packet fails.
        sock = FakeSocket(frame_bytes({}), fail_send_after=1)
        with self.assertRaisesRegex(ValueError, "bad scene"):
            self.run_worker(load_scene, sock=sock)
        self.assertEqual(self.kinds(sock), ["progress"])
        self.assertTrue(sock.closed)

    def test_bad_overrides_are_reported_before_loading_anything(self):
        sock = FakeSocket(frame_bytes(["not", "a", "map"]))
        with self.assertRaises(TypeError):
            self.run_worker(lambda *a, **k: None, sock=sock)
        self.assertEqual(self.kinds(sock), ["error"])
        self.load_scene.assert_not_called()


class TestMain(unittest.TestCase):
    def test_builds_worker_arguments_and_exits_immediately(self):
        with mock.patch.object(ir_worker, "run") as run, mock.patch.object(
            ir_worker.os, "_exit"
        ) as hard_exit:
            ir_worker.main(
                socket="/s", source=Path("/x.py"), width=2, height=3, fps="24"
            )
        run.assert_called_once_with(
            WorkerArguments(
                socket="/s", source=Path("/x.py"), scene="", width=2, height=3, fps="24"
            )
        )
        hard_exit.assert_called_once_with(0)


if __name__ == "__main__":
    unittest.main()
