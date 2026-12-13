"""Unit tests for server/src/api/pneuma/protocol.py request and event validation."""

import importlib.machinery
import importlib.util
import sys
import types

if importlib.util.find_spec("torch") is None:
    torch_stub = types.ModuleType("torch")
    torch_stub.__spec__ = importlib.machinery.ModuleSpec("torch", None)
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
    sys.modules["torch"] = torch_stub

import unittest

from pydantic import ValidationError

from api.pneuma.protocol import (
    CONVERSION_REQUEST_VALIDATOR,
    WORKER_EVENT_VALIDATOR,
    ConversionRequest,
    ErrorEvent,
    ModelInfo,
    ModelMetadata,
    ProgressEvent,
    ResultEvent,
)

WAV = b"\x00" * 44


def request_fields(**overrides: object) -> dict[str, object]:
    fields: dict[str, object] = {"model": "voice", "audio": b"pcm"}
    fields.update(overrides)
    return fields


class TestConversionRequest(unittest.TestCase):
    def test_defaults(self) -> None:
        request = CONVERSION_REQUEST_VALIDATOR.validate_python(request_fields())

        self.assertEqual(request.file_name, "audio")
        self.assertEqual(request.pitch_offset, 0)
        self.assertEqual(request.f0_method, "rmvpe")
        self.assertEqual(request.speed, 1.0)
        self.assertTrue(request.maintain_pitch)

    def test_accepts_bounds(self) -> None:
        for overrides in (
            {"pitch_offset": -32, "speed": 0.5},
            {"pitch_offset": 32, "speed": 2.0},
            {"model": "m" * 255, "file_name": "f" * 255},
        ):
            with self.subTest(overrides=overrides):
                CONVERSION_REQUEST_VALIDATOR.validate_python(request_fields(**overrides))

    def test_accepts_every_pitch_method(self) -> None:
        for method in ("crepe", "rmvpe", "fcpe", "swift-f0"):
            with self.subTest(method=method):
                request = CONVERSION_REQUEST_VALIDATOR.validate_python(
                    request_fields(f0_method=method)
                )
                self.assertEqual(request.f0_method, method)

    def test_rejects_out_of_range_values(self) -> None:
        for overrides in (
            {"pitch_offset": -33},
            {"pitch_offset": 33},
            {"speed": 0.49},
            {"speed": 2.01},
            {"model": ""},
            {"model": "m" * 256},
            {"file_name": ""},
            {"file_name": "f" * 256},
            {"audio": b""},
            {"audio": b"\x00" * (64 * 1024 * 1024 + 1)},
            {"f0_method": "pyin"},
        ):
            name = next(iter(overrides))
            with self.subTest(field=name, value=str(overrides[name])[:20]):
                with self.assertRaises(ValidationError):
                    CONVERSION_REQUEST_VALIDATOR.validate_python(request_fields(**overrides))

    def test_accepts_audio_at_the_size_limit(self) -> None:
        request = ConversionRequest(model="voice", audio=b"\x00" * (64 * 1024 * 1024))

        self.assertEqual(len(request.audio), 64 * 1024 * 1024)

    def test_strict_mode_does_not_coerce_types(self) -> None:
        for overrides in ({"pitch_offset": "3"}, {"speed": "1.0"}, {"maintain_pitch": "yes"}):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValidationError):
                    CONVERSION_REQUEST_VALIDATOR.validate_python(request_fields(**overrides))

    def test_rejects_unknown_fields(self) -> None:
        with self.assertRaises(ValidationError):
            CONVERSION_REQUEST_VALIDATOR.validate_python(request_fields(extra=1))

    def test_requires_model_and_audio(self) -> None:
        for missing in ("model", "audio"):
            fields = request_fields()
            del fields[missing]
            with self.subTest(missing=missing):
                with self.assertRaises(ValidationError):
                    CONVERSION_REQUEST_VALIDATOR.validate_python(fields)


class TestWorkerEvent(unittest.TestCase):
    def test_discriminator_selects_each_event_type(self) -> None:
        progress = WORKER_EVENT_VALIDATOR.validate_python(
            {"kind": "progress", "message": "loading", "model": "voice", "state": "loading"}
        )
        result = WORKER_EVENT_VALIDATOR.validate_python(
            {"kind": "result", "result": {"wav": WAV}}
        )
        error = WORKER_EVENT_VALIDATOR.validate_python(
            {"kind": "error", "code": "bad", "message": "boom"}
        )

        self.assertIsInstance(progress, ProgressEvent)
        self.assertIsInstance(result, ResultEvent)
        self.assertIsInstance(error, ErrorEvent)

    def test_kind_defaults_to_its_own_literal(self) -> None:
        self.assertEqual(ErrorEvent(code="c", message="m").kind, "error")
        self.assertEqual(ResultEvent(result={"wav": WAV}).kind, "result")

    def test_rejects_unknown_kind(self) -> None:
        with self.assertRaises(ValidationError):
            WORKER_EVENT_VALIDATOR.validate_python({"kind": "done"})

    def test_rejects_unknown_worker_state(self) -> None:
        with self.assertRaises(ValidationError):
            WORKER_EVENT_VALIDATOR.validate_python(
                {"kind": "progress", "message": "m", "model": "voice", "state": "busy"}
            )

    def test_accepts_every_worker_state(self) -> None:
        for state in ("stopped", "loading", "converting", "ready"):
            with self.subTest(state=state):
                event = WORKER_EVENT_VALIDATOR.validate_python(
                    {"kind": "progress", "message": "m", "model": "voice", "state": state}
                )
                self.assertEqual(event.state, state)

    def test_result_wav_must_hold_a_wav_header(self) -> None:
        with self.assertRaises(ValidationError):
            WORKER_EVENT_VALIDATOR.validate_python(
                {"kind": "result", "result": {"wav": b"\x00" * 43}}
            )


class TestModelInfo(unittest.TestCase):
    def test_metadata_defaults_to_empty(self) -> None:
        info = ModelInfo(name="voice")

        self.assertEqual(info.metadata, ModelMetadata())
        self.assertIsNone(info.metadata.version)

    def test_rejects_empty_name(self) -> None:
        with self.assertRaises(ValidationError):
            ModelInfo(name="")

    def test_rejects_unknown_metadata_field(self) -> None:
        with self.assertRaises(ValidationError):
            ModelMetadata.model_validate({"author": "x"})


if __name__ == "__main__":
    unittest.main()
