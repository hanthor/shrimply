import importlib.machinery
import importlib.util
import sys
import types

if importlib.util.find_spec("torch") is None:
    torch_stub = types.ModuleType("torch")
    torch_stub.__spec__ = importlib.machinery.ModuleSpec("torch", None)
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
    sys.modules["torch"] = torch_stub

from unittest import TestCase

import msgspec
from pydantic import ValidationError

from api.stt.protocol import (
    MODEL_ID_VALIDATOR,
    MODEL_IDS,
    WORKER_EVENT_VALIDATOR,
    ErrorEvent,
    ProgressEvent,
    ResultEvent,
    Segment,
    Transcription,
    decode_event,
    encode_event,
)

MODEL = "openai/whisper-small"


class SegmentTests(TestCase):
    def test_accepts_end_after_start(self) -> None:
        segment = Segment(start_frame=10, end_frame=20, text="hello")

        self.assertEqual((segment.start_frame, segment.end_frame), (10, 20))

    def test_accepts_equal_bounds(self) -> None:
        segment = Segment(start_frame=5, end_frame=5, text="hi")

        self.assertEqual(segment.start_frame, segment.end_frame)

    def test_rejects_end_before_start(self) -> None:
        with self.assertRaisesRegex(ValidationError, "Segment ends before it starts"):
            Segment(start_frame=20, end_frame=10, text="hello")

    def test_rejects_negative_frames(self) -> None:
        with self.assertRaises(ValidationError):
            Segment(start_frame=-1, end_frame=5, text="hello")
        with self.assertRaises(ValidationError):
            Segment(start_frame=0, end_frame=-1, text="hello")

    def test_rejects_empty_text(self) -> None:
        with self.assertRaises(ValidationError):
            Segment(start_frame=0, end_frame=1, text="")


class ModelIdTests(TestCase):
    def test_every_listed_model_validates(self) -> None:
        self.assertTrue(MODEL_IDS)
        for model in MODEL_IDS:
            self.assertEqual(MODEL_ID_VALIDATOR.validate_python(model), model)

    def test_unknown_model_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            MODEL_ID_VALIDATOR.validate_python("openai/whisper-tiny")


class WorkerEventTests(TestCase):
    def test_kind_selects_event_type(self) -> None:
        cases = {
            "progress": (
                {"kind": "progress", "message": "m", "model": MODEL, "state": "ready"},
                ProgressEvent,
            ),
            "result": (
                {
                    "kind": "result",
                    "result": {
                        "segments": [{"start_frame": 0, "end_frame": 1, "text": "x"}]
                    },
                },
                ResultEvent,
            ),
            "error": ({"kind": "error", "code": "c", "message": "m"}, ErrorEvent),
        }

        for kind, (payload, expected) in cases.items():
            with self.subTest(kind=kind):
                self.assertIsInstance(
                    WORKER_EVENT_VALIDATOR.validate_python(payload), expected
                )

    def test_unknown_kind_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            WORKER_EVENT_VALIDATOR.validate_python({"kind": "bogus", "message": "m"})

    def test_missing_kind_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            WORKER_EVENT_VALIDATOR.validate_python({"code": "c", "message": "m"})

    def test_progress_rejects_unknown_state(self) -> None:
        with self.assertRaises(ValidationError):
            ProgressEvent(message="m", model=MODEL, state="sleeping")

    def test_progress_rejects_unknown_model(self) -> None:
        with self.assertRaises(ValidationError):
            ProgressEvent(message="m", model="nope", state="ready")


class CodecTests(TestCase):
    def test_round_trip_for_each_event_kind(self) -> None:
        events = [
            ProgressEvent(message="loading", model=MODEL, state="loading"),
            ResultEvent(
                result=Transcription(
                    segments=[Segment(start_frame=0, end_frame=48000, text="hello")]
                )
            ),
            ResultEvent(result=Transcription(segments=[])),
            ErrorEvent(code="oom", message="out of memory"),
        ]

        for event in events:
            with self.subTest(kind=event.kind):
                self.assertEqual(decode_event(encode_event(event)), event)

    def test_encoded_payload_is_msgpack_with_kind(self) -> None:
        payload = encode_event(ErrorEvent(code="c", message="m"))

        self.assertEqual(
            msgspec.msgpack.decode(payload),
            {"kind": "error", "code": "c", "message": "m"},
        )

    def test_decode_rejects_unknown_kind(self) -> None:
        payload = msgspec.msgpack.encode({"kind": "bogus"})

        with self.assertRaises(ValidationError):
            decode_event(payload)

    def test_decode_rejects_invalid_segment_range(self) -> None:
        payload = msgspec.msgpack.encode(
            {
                "kind": "result",
                "result": {
                    "segments": [{"start_frame": 9, "end_frame": 1, "text": "x"}]
                },
            }
        )

        with self.assertRaises(ValidationError):
            decode_event(payload)

    def test_decode_rejects_garbage(self) -> None:
        with self.assertRaises(msgspec.DecodeError):
            decode_event(b"\xc1")
