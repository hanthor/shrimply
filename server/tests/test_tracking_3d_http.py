"""Unit tests for api.tracking_3d.http: the archive header parser and the
validation order of the request handler (job registration, content type,
length limits, body streaming, device check).

api.gpu imports torch at module scope, so a stub is installed first when torch
is not available (same approach as test_tracking_3d_protocol).
"""
import asyncio
import importlib.util
import os
import sys
import tempfile
import types
from http import HTTPStatus
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch
from uuid import uuid4

if importlib.util.find_spec("torch") is None:
    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
    sys.modules["torch"] = torch_stub

import msgspec
from starlette.requests import Request

from api import resource
from api.tracking_3d import http
from api.tracking_3d.protocol import (
    ARCHIVE_MAGIC,
    MAXIMUM_ARCHIVE_BYTES,
    MAXIMUM_HEADER_BYTES,
)


def header(**overrides: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "version": 1,
        "model": "colmap/colmap",
        "frame_count": 2,
        "quality": "high",
        "camera_model": "pinhole",
    }
    fields.update(overrides)
    return fields


def frame(index: int, length: int) -> bytes:
    return index.to_bytes(8, "little") + length.to_bytes(8, "little") + b"x" * length


def archive(
    request: dict[str, object] | None = None,
    frames: list[bytes] | None = None,
    trailing: bytes = b"",
) -> bytes:
    payload = msgspec.msgpack.encode(request if request is not None else header())
    body = b"".join(frames if frames is not None else [frame(0, 3), frame(1, 5)])
    return ARCHIVE_MAGIC + len(payload).to_bytes(8, "little") + payload + body + trailing


def new_job() -> resource.ManagedJob:
    return resource.ManagedJob(id=str(uuid4()))


class ReadHeaderTests(TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def parse(self, data: bytes, job: resource.ManagedJob | None = None):
        path = Path(self.directory.name) / "archive.bin"
        path.write_bytes(data)
        return http.read_header(str(path), job or new_job())

    def test_valid_archive_returns_the_decoded_request(self) -> None:
        request = self.parse(archive())

        self.assertEqual(request.model, "colmap/colmap")
        self.assertEqual(request.frame_count, 2)
        self.assertEqual(request.quality, "high")

    def test_frames_may_arrive_in_any_order(self) -> None:
        request = self.parse(archive(frames=[frame(1, 4), frame(0, 0)]))

        self.assertEqual(request.frame_count, 2)

    def test_rejects_bad_magic(self) -> None:
        data = b"NOTMAGIC" + archive()[len(ARCHIVE_MAGIC):]

        with self.assertRaisesRegex(ValueError, "archive magic"):
            self.parse(data)

    def test_rejects_an_empty_file(self) -> None:
        with self.assertRaisesRegex(ValueError, "archive magic"):
            self.parse(b"")

    def test_rejects_zero_header_length(self) -> None:
        data = ARCHIVE_MAGIC + (0).to_bytes(8, "little")

        with self.assertRaisesRegex(ValueError, "header length"):
            self.parse(data)

    def test_rejects_header_length_over_the_limit(self) -> None:
        data = ARCHIVE_MAGIC + (MAXIMUM_HEADER_BYTES + 1).to_bytes(8, "little")

        with self.assertRaisesRegex(ValueError, "header length"):
            self.parse(data)

    def test_accepts_header_length_at_the_limit_before_truncation_check(self) -> None:
        data = ARCHIVE_MAGIC + MAXIMUM_HEADER_BYTES.to_bytes(8, "little") + b"short"

        with self.assertRaisesRegex(ValueError, "Truncated 3D tracking archive header"):
            self.parse(data)

    def test_rejects_a_header_that_is_not_valid_msgpack(self) -> None:
        payload = b"\xc1"  # reserved msgpack byte
        data = ARCHIVE_MAGIC + len(payload).to_bytes(8, "little") + payload

        with self.assertRaises(msgspec.DecodeError):
            self.parse(data)

    def test_rejects_a_header_that_fails_request_validation(self) -> None:
        with self.assertRaises(ValueError):
            self.parse(archive(request=header(model="unknown/model")))

    def test_rejects_a_missing_frame_record(self) -> None:
        with self.assertRaisesRegex(ValueError, "Truncated 3D tracking archive$"):
            self.parse(archive(frames=[frame(0, 3)]))

    def test_rejects_a_partial_frame_record(self) -> None:
        with self.assertRaisesRegex(ValueError, "Truncated 3D tracking archive$"):
            self.parse(archive(frames=[frame(0, 3), b"\x01\x00\x00"]))

    def test_rejects_a_duplicate_frame_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.parse(archive(frames=[frame(0, 3), frame(0, 3)]))

    def test_rejects_a_frame_index_at_or_past_the_frame_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.parse(archive(frames=[frame(0, 3), frame(2, 3)]))

    def test_rejects_a_jpeg_longer_than_the_remaining_file(self) -> None:
        short = (1).to_bytes(8, "little") + (50).to_bytes(8, "little") + b"x" * 4

        with self.assertRaisesRegex(ValueError, "JPEG length"):
            self.parse(archive(frames=[frame(0, 3), short]))

    def test_rejects_a_jpeg_over_the_size_limit_even_when_the_bytes_are_present(
        self,
    ) -> None:
        # The limit is lowered so the file can hold the whole oversize JPEG:
        # only the size cap, not the remaining-bytes check, can reject it.
        with patch.object(http, "MAXIMUM_JPEG_BYTES", 4):
            with self.assertRaisesRegex(ValueError, "JPEG length"):
                self.parse(archive(frames=[frame(0, 3), frame(1, 5)]))

    def test_rejects_trailing_data_after_the_last_frame(self) -> None:
        with self.assertRaisesRegex(ValueError, "trailing"):
            self.parse(archive(trailing=b"junk"))

    def test_stops_when_the_job_is_cancelled(self) -> None:
        job = new_job()
        job.cancellation.set()

        with self.assertRaises(resource.JobCancelled):
            self.parse(archive(), job)


class HandleRequestTests(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.job_id = str(uuid4())
        self.created: list[str] = []
        real_named_temporary_file = tempfile.NamedTemporaryFile

        def tracking_temporary_file(*args, **kwargs):
            file = real_named_temporary_file(*args, **kwargs)
            self.created.append(file.name)
            return file

        patcher = patch.object(
            http.tempfile, "NamedTemporaryFile", tracking_temporary_file
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.remove_temporary_files)
        self.reserve = patch.object(
            resource.scheduler, "reserve_temporary", return_value=None
        )
        self.reserve.start()
        self.addCleanup(self.reserve.stop)

    def remove_temporary_files(self) -> None:
        for path in self.created:
            if os.path.exists(path):
                os.unlink(path)

    def make_request(
        self,
        body: bytes = b"",
        *,
        job_id: str | None = "default",
        content_type: str | None = http.CONTENT_TYPE,
        content_length: int | str | None = None,
        chunks: list[bytes] | None = None,
    ) -> Request:
        headers: list[tuple[bytes, bytes]] = []
        if job_id == "default":
            job_id = self.job_id
        if job_id is not None:
            headers.append((resource.JOB_HEADER.lower().encode(), job_id.encode()))
        if content_type is not None:
            headers.append((b"content-type", content_type.encode()))
        if content_length is None:
            content_length = len(body)
        headers.append((b"content-length", str(content_length).encode()))
        parts = chunks if chunks is not None else [body]
        messages = [
            {"type": "http.request", "body": part, "more_body": True}
            for part in parts
        ] + [{"type": "http.request", "body": b"", "more_body": False}]

        async def receive():
            return messages.pop(0)

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/3dtracking",
            "headers": headers,
            "client": ("203.0.113.9", 4000),
        }
        return Request(scope, receive)

    def error_of(self, response) -> dict[str, str]:
        return msgspec.msgpack.decode(response.body)["error"]

    def assert_job_released(self) -> None:
        job = resource.register_job(self.job_id)
        resource.finish_job(job)

    async def test_missing_job_header_is_a_bad_request(self) -> None:
        response = await http.handle_request(self.make_request(b"x", job_id=None))

        self.assertEqual(response.status_code, HTTPStatus.BAD_REQUEST)
        self.assertEqual(self.error_of(response)["code"], "invalid_job_id")

    async def test_malformed_job_header_is_a_bad_request(self) -> None:
        response = await http.handle_request(self.make_request(b"x", job_id="nope"))

        self.assertEqual(response.status_code, HTTPStatus.BAD_REQUEST)
        self.assertEqual(self.error_of(response)["code"], "invalid_job_id")

    async def test_duplicate_job_id_is_a_conflict(self) -> None:
        existing = resource.register_job(self.job_id)
        self.addCleanup(resource.finish_job, existing)

        response = await http.handle_request(self.make_request(b"x"))

        self.assertEqual(response.status_code, HTTPStatus.CONFLICT)
        self.assertEqual(self.error_of(response)["code"], "duplicate_job_id")

    async def test_wrong_content_type_is_rejected_and_releases_the_job(self) -> None:
        response = await http.handle_request(
            self.make_request(b"x", content_type="application/json")
        )

        self.assertEqual(response.status_code, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        self.assertEqual(self.error_of(response)["code"], "unsupported_media_type")
        self.assert_job_released()

    async def test_content_type_parameters_are_ignored(self) -> None:
        request = self.make_request(
            b"x", content_type=f"{http.CONTENT_TYPE.upper()}; charset=binary"
        )

        response = await http.handle_request(request)

        # Past the content-type gate: the body is not an archive, so it is
        # rejected by the header parser instead.
        self.assertEqual(self.error_of(response)["code"], "invalid_request")
        self.assert_job_released()

    async def test_non_numeric_content_length_is_rejected(self) -> None:
        response = await http.handle_request(
            self.make_request(b"x", content_length="abc")
        )

        self.assertEqual(response.status_code, HTTPStatus.BAD_REQUEST)
        self.assertEqual(self.error_of(response)["code"], "invalid_content_length")
        self.assert_job_released()

    async def test_zero_content_length_is_rejected(self) -> None:
        response = await http.handle_request(self.make_request(b"", content_length=0))

        self.assertEqual(self.error_of(response)["code"], "invalid_content_length")
        self.assert_job_released()

    async def test_content_length_over_the_limit_is_rejected(self) -> None:
        response = await http.handle_request(
            self.make_request(b"x", content_length=MAXIMUM_ARCHIVE_BYTES + 1)
        )

        self.assertEqual(self.error_of(response)["code"], "invalid_content_length")
        self.assertEqual(self.created, [])
        self.assert_job_released()

    async def test_insufficient_temporary_storage_is_reported(self) -> None:
        with patch.object(
            resource.scheduler,
            "reserve_temporary",
            side_effect=resource.TemporaryStorageUnavailable("disk full"),
        ) as reserve:
            response = await http.handle_request(self.make_request(b"abcd"))

        self.assertEqual(response.status_code, HTTPStatus.INSUFFICIENT_STORAGE)
        self.assertEqual(self.error_of(response)["code"], "temporary_storage_unavailable")
        # The upload is spooled once and read once: twice the length is reserved.
        self.assertEqual(reserve.call_args.args[1], 8)
        self.assertEqual(self.created, [])
        self.assert_job_released()

    async def test_body_longer_than_content_length_is_rejected_and_cleaned_up(
        self,
    ) -> None:
        response = await http.handle_request(
            self.make_request(b"abcdef", content_length=3)
        )

        self.assertEqual(response.status_code, HTTPStatus.BAD_REQUEST)
        self.assertEqual(self.error_of(response)["code"], "invalid_request")
        self.assertIn("exceeds Content-Length", self.error_of(response)["message"])
        self.assertEqual(len(self.created), 1)
        self.assertFalse(os.path.exists(self.created[0]))
        self.assert_job_released()

    async def test_body_shorter_than_content_length_is_rejected_and_cleaned_up(
        self,
    ) -> None:
        response = await http.handle_request(
            self.make_request(b"abc", content_length=10)
        )

        self.assertEqual(self.error_of(response)["code"], "invalid_request")
        self.assertIn("Truncated", self.error_of(response)["message"])
        self.assertFalse(os.path.exists(self.created[0]))
        self.assert_job_released()

    async def test_invalid_archive_is_a_bad_request_and_cleaned_up(self) -> None:
        body = b"NOTMAGIC" + b"\x00" * 16

        response = await http.handle_request(self.make_request(body))

        self.assertEqual(response.status_code, HTTPStatus.BAD_REQUEST)
        self.assertEqual(self.error_of(response)["code"], "invalid_request")
        self.assertFalse(os.path.exists(self.created[0]))
        self.assert_job_released()

    async def test_cancelled_job_during_upload_is_a_conflict(self) -> None:
        original = resource.register_job

        def cancelled_job(raw_id):
            job = original(raw_id)
            job.cancellation.set()
            return job

        with patch.object(resource, "register_job", cancelled_job):
            response = await http.handle_request(self.make_request(archive()))

        self.assertEqual(response.status_code, HTTPStatus.CONFLICT)
        self.assertEqual(self.error_of(response)["code"], "cancelled")
        self.assertFalse(os.path.exists(self.created[0]))
        self.assert_job_released()

    async def test_unexpected_failure_releases_the_job_and_reraises(self) -> None:
        with patch.object(http, "read_header", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                await http.handle_request(self.make_request(archive()))

        self.assertFalse(os.path.exists(self.created[0]))
        self.assert_job_released()

    async def test_vggt_slam_requires_a_cuda_device(self) -> None:
        body = archive(request=header(model="MIT-SPARK/VGGT-SLAM", quality=None, camera_model=None))

        with patch.object(http.tracking_3d, "cuda_selected", return_value=False):
            response = await http.handle_request(self.make_request(body))

        self.assertEqual(response.status_code, HTTPStatus.BAD_REQUEST)
        self.assertEqual(self.error_of(response)["code"], "unsupported_device")
        self.assertFalse(os.path.exists(self.created[0]))
        self.assert_job_released()

    async def test_accepted_request_streams_events_and_removes_the_file_afterwards(
        self,
    ) -> None:
        body = archive()
        sentinel = object()
        with patch.object(
            http, "stream_events", return_value=sentinel
        ) as stream_events:
            response = await http.handle_request(
                self.make_request(body, chunks=[body[:10], body[10:]])
            )

        self.assertIs(response, sentinel)
        run, failure, name, job, cleanup = stream_events.call_args.args
        self.assertEqual(name, "3dtracking-request")
        self.assertEqual(job.id, self.job_id)
        self.assertEqual(Path(self.created[0]).read_bytes(), body)

        with patch.object(http.tracking_3d, "analyze") as analyze:
            send_event = object()
            run(send_event)
        analyze.assert_called_once_with(
            job, "colmap/colmap", self.created[0], send_event
        )

        cleanup()
        self.assertFalse(os.path.exists(self.created[0]))
        resource.finish_job(job)

    async def test_failure_callback_maps_exceptions_to_error_events(self) -> None:
        body = archive()
        with patch.object(http, "stream_events", return_value=None) as stream_events:
            await http.handle_request(self.make_request(body))
        _, failure, _, job, cleanup = stream_events.call_args.args
        self.addCleanup(resource.finish_job, job)
        self.addCleanup(cleanup)

        worker_error = failure(ValueError("bad frame"))
        self.assertEqual(worker_error.code, "worker_failed")
        self.assertEqual(worker_error.message, "bad frame")

        job.cancellation.set()
        job.cancel_code = "heartbeat_expired"
        cancelled = failure(ValueError("ignored"))
        self.assertEqual(cancelled.code, "heartbeat_expired")
        self.assertEqual(cancelled.message, "Compute job heartbeat expired")

        explicit = failure(resource.JobCancelled("cancelled"))
        self.assertEqual(explicit.code, "heartbeat_expired")
