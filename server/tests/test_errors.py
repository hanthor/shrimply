import logging
from unittest import TestCase

import torch

from api.errors import log_failure, public_error_message


class TestPublicErrorMessage(TestCase):
    """public_error_message decides what text reaches API clients."""

    def test_plain_message_passes_through_stripped(self) -> None:
        assert public_error_message(ValueError("  bad input \n")) == "bad input"

    def test_torch_out_of_memory_error_gets_friendly_message(self) -> None:
        message = public_error_message(torch.OutOfMemoryError("raw allocator dump"))
        assert message.startswith("Not enough GPU memory")
        assert "allocator" not in message

    def test_cuda_out_of_memory_text_gets_friendly_message(self) -> None:
        exception = RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
        assert public_error_message(exception).startswith("Not enough GPU memory")

    def test_empty_message_names_only_the_exception_type(self) -> None:
        assert (
            public_error_message(KeyError()) == "KeyError details were omitted"
        )
        assert (
            public_error_message(RuntimeError("   "))
            == "RuntimeError details were omitted"
        )

    def test_message_at_length_limit_is_kept(self) -> None:
        message = "x" * 512
        assert public_error_message(ValueError(message)) == message

    def test_message_over_length_limit_is_omitted(self) -> None:
        exception = ValueError("x" * 513)
        assert public_error_message(exception) == "ValueError details were omitted"

    def test_unprintable_message_is_omitted(self) -> None:
        exception = OSError("bad\x00byte")
        assert public_error_message(exception) == "OSError details were omitted"


class TestLogFailure(TestCase):
    """log_failure records where an error came from but never its message."""

    def test_logs_type_and_innermost_frame_without_message(self) -> None:
        def explode() -> None:
            raise ValueError("secret detail")

        try:
            explode()
        except ValueError as exception:
            caught = exception

        logger = logging.getLogger("test_errors.with_frames")
        with self.assertLogs(logger, level="ERROR") as captured:
            log_failure(logger, "request failed", caught)

        assert len(captured.records) == 1
        line = captured.records[0].getMessage()
        assert line.startswith("request failed error_type=ValueError source=")
        assert "function=explode" in line
        assert "test_errors.py:" in line
        assert "secret detail" not in line

    def test_exception_without_traceback_logs_type_only(self) -> None:
        logger = logging.getLogger("test_errors.no_frames")
        with self.assertLogs(logger, level="ERROR") as captured:
            log_failure(logger, "request failed", ValueError("secret detail"))

        assert captured.records[0].getMessage() == (
            "request failed error_type=ValueError"
        )
