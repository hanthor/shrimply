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

from api.sam2.protocol import (
    ANALYSIS_REQUEST_VALIDATOR,
    MASK_BYTES,
    MODEL_IDS,
    WORKER_EVENT_VALIDATOR,
    AnalysisRequest,
    Box,
    ErrorEvent,
    MaskEvent,
    Point,
    ProgressEvent,
    ResultEvent,
    decode_event,
    encode_event,
)

MODEL = "facebook/sam2.1-hiera-small"
MASK = bytes(MASK_BYTES)


def make_request(**overrides):
    fields = {
        "version": 1,
        "model": MODEL,
        "frame_count": 10,
        "seed_frame": 0,
        "points": [Point(x=0.5, y=0.5, label=1)],
    }
    fields.update(overrides)
    return AnalysisRequest(**fields)


class ModelIdTests(TestCase):
    def test_every_listed_model_validates(self) -> None:
        self.assertTrue(MODEL_IDS)
        for model in MODEL_IDS:
            with self.subTest(model=model):
                self.assertEqual(make_request(model=model).model, model)

    def test_unknown_model_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            make_request(model="facebook/sam2.1-hiera-giant")


class PointTests(TestCase):
    def test_accepts_interior_and_boundary(self) -> None:
        for x, y in [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0)]:
            with self.subTest(x=x, y=y):
                point = Point(x=x, y=y, label=1)
                self.assertEqual((point.x, point.y), (x, y))

    def test_rejects_out_of_range_coordinates(self) -> None:
        with self.assertRaises(ValidationError):
            Point(x=-0.1, y=0.5, label=1)
        with self.assertRaises(ValidationError):
            Point(x=0.5, y=1.1, label=0)

    def test_rejects_unknown_label(self) -> None:
        with self.assertRaises(ValidationError):
            Point(x=0.5, y=0.5, label=2)


class BoxTests(TestCase):
    def test_accepts_valid_box(self) -> None:
        box = Box(minimum=[0.1, 0.2], maximum=[0.8, 0.9])

        self.assertEqual(box.minimum, [0.1, 0.2])
        self.assertEqual(box.maximum, [0.8, 0.9])

    def test_rejects_out_of_range_coordinates(self) -> None:
        with self.assertRaises(ValidationError):
            Box(minimum=[-0.1, 0.2], maximum=[0.8, 0.9])
        with self.assertRaises(ValidationError):
            Box(minimum=[0.1, 0.2], maximum=[0.8, 1.5])

    def test_rejects_minimum_exceeding_maximum(self) -> None:
        with self.assertRaisesRegex(ValidationError, "minimum must not exceed maximum"):
            Box(minimum=[0.8, 0.2], maximum=[0.1, 0.9])
        with self.assertRaisesRegex(ValidationError, "minimum must not exceed maximum"):
            Box(minimum=[0.1, 0.9], maximum=[0.8, 0.2])

    def test_rejects_wrong_length_coordinate_lists(self) -> None:
        with self.assertRaises(ValidationError):
            Box(minimum=[0.1], maximum=[0.8, 0.9])
        with self.assertRaises(ValidationError):
            Box(minimum=[0.1, 0.2], maximum=[0.8, 0.9, 1.0])


class AnalysisRequestTests(TestCase):
    def test_accepts_points_only_request(self) -> None:
        request = make_request()

        self.assertEqual(len(request.points), 1)
        self.assertIsNone(request.box)

    def test_accepts_box_only_request(self) -> None:
        request = make_request(
            points=[],
            box=Box(minimum=[0.1, 0.2], maximum=[0.8, 0.9]),
        )

        self.assertEqual(request.points, [])
        self.assertIsNotNone(request.box)

    def test_rejects_seed_frame_at_or_past_end(self) -> None:
        with self.assertRaisesRegex(ValidationError, "outside the proxy clip"):
            make_request(seed_frame=10)
        with self.assertRaisesRegex(ValidationError, "outside the proxy clip"):
            make_request(seed_frame=11)

    def test_rejects_request_without_points_or_box(self) -> None:
        with self.assertRaisesRegex(ValidationError, "point or box is required"):
            make_request(points=[])

    def test_rejects_wrong_version(self) -> None:
        with self.assertRaises(ValidationError):
            make_request(version=2)

    def test_rejects_non_positive_frame_count(self) -> None:
        with self.assertRaises(ValidationError):
            make_request(frame_count=0)

    def test_validator_accepts_plain_dict(self) -> None:
        request = ANALYSIS_REQUEST_VALIDATOR.validate_python(
            {
                "version": 1,
                "model": MODEL,
                "frame_count": 10,
                "seed_frame": 0,
                "points": [{"x": 0.5, "y": 0.5, "label": 1}],
            }
        )

        self.assertEqual(request.model, MODEL)


class WorkerEventTests(TestCase):
    def test_kind_selects_event_type(self) -> None:
        cases = {
            "progress": (
                {
                    "kind": "progress",
                    "message": "m",
                    "completed_frames": 3,
                    "total_frames": 10,
                },
                ProgressEvent,
            ),
            "mask": (
                {"kind": "mask", "frame_index": 2, "mask": MASK},
                MaskEvent,
            ),
            "result": (
                {"kind": "result", "completed_frames": 10},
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
            WORKER_EVENT_VALIDATOR.validate_python({"kind": "bogus"})

    def test_missing_kind_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            WORKER_EVENT_VALIDATOR.validate_python({"code": "c", "message": "m"})

    def test_mask_rejects_wrong_length(self) -> None:
        with self.assertRaises(ValidationError):
            MaskEvent(frame_index=0, mask=b"short")
        with self.assertRaises(ValidationError):
            MaskEvent(frame_index=0, mask=bytes(MASK_BYTES + 1))

    def test_result_rejects_zero_completed_frames(self) -> None:
        with self.assertRaises(ValidationError):
            ResultEvent(completed_frames=0)


class CodecTests(TestCase):
    def test_round_trip_for_each_event_kind(self) -> None:
        events = [
            ProgressEvent(message="loading", completed_frames=0, total_frames=10),
            MaskEvent(frame_index=4, mask=MASK),
            ResultEvent(completed_frames=10),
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

    def test_decode_rejects_short_mask(self) -> None:
        payload = msgspec.msgpack.encode(
            {"kind": "mask", "frame_index": 0, "mask": b"short"}
        )

        with self.assertRaises(ValidationError):
            decode_event(payload)

    def test_decode_rejects_garbage(self) -> None:
        with self.assertRaises(msgspec.DecodeError):
            decode_event(b"\xc1")
