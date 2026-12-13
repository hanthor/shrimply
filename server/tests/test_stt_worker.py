import importlib.machinery
import sys
import types
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np


class _FakeDevice:
    def __init__(self, name: str) -> None:
        self.type = name.split(":")[0]


try:
    import torch
except ImportError:
    torch = types.ModuleType("torch")
    torch.__spec__ = importlib.machinery.ModuleSpec("torch", None)
    sys.modules["torch"] = torch
# test_stt_protocol may already have installed a partial stub.
for _name, _value in (
    ("Tensor", type("Tensor", (), {})),
    ("device", _FakeDevice),
    ("cuda", types.SimpleNamespace(is_available=lambda: False)),
):
    if not hasattr(torch, _name):
        setattr(torch, _name, _value)

from api.stt.protocol import (
    ErrorEvent,
    ProgressEvent,
    ResultEvent,
    Segment,
    Transcription,
    decode_event,
)

MODEL = "openai/whisper-small"


def _module(name: str, **attributes: object) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def _import_worker() -> types.ModuleType:
    """Import api.stt.worker without the heavy model stack.

    CI installs a CPU torch but neither transformers nor huggingface_hub, so
    those are stubbed for the duration of the import only.
    """
    stubs: dict[str, types.ModuleType] = {}
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        stubs["huggingface_hub"] = _module(
            "huggingface_hub", snapshot_download=lambda *args, **kwargs: ""
        )
    try:
        from transformers import ParakeetForTDT  # noqa: F401
        from transformers.models.qwen3_asr.modeling_qwen3_asr import (  # noqa: F401
            Qwen3ASRForConditionalGeneration,
        )
        from transformers.models.whisper.processing_whisper import (  # noqa: F401
            WhisperProcessor,
        )
    except ImportError:
        placeholder = type
        stubs["transformers"] = _module(
            "transformers",
            ParakeetForTDT=placeholder("ParakeetForTDT", (), {}),
            ParakeetProcessor=placeholder("ParakeetProcessor", (), {}),
        )
        for package in (
            "transformers.models",
            "transformers.models.qwen3_asr",
            "transformers.models.whisper",
        ):
            stubs[package] = _module(package)
        stubs["transformers.models.qwen3_asr.modeling_qwen3_asr"] = _module(
            "transformers.models.qwen3_asr.modeling_qwen3_asr",
            Qwen3ASRForConditionalGeneration=placeholder(
                "Qwen3ASRForConditionalGeneration", (), {}
            ),
            Qwen3ASRForTokenClassification=placeholder(
                "Qwen3ASRForTokenClassification", (), {}
            ),
        )
        stubs["transformers.models.qwen3_asr.processing_qwen3_asr"] = _module(
            "transformers.models.qwen3_asr.processing_qwen3_asr",
            Qwen3ASRProcessor=placeholder("Qwen3ASRProcessor", (), {}),
        )
        stubs["transformers.models.whisper.modeling_whisper"] = _module(
            "transformers.models.whisper.modeling_whisper",
            WhisperForConditionalGeneration=placeholder(
                "WhisperForConditionalGeneration", (), {}
            ),
        )
        stubs["transformers.models.whisper.processing_whisper"] = _module(
            "transformers.models.whisper.processing_whisper",
            WhisperProcessor=placeholder("WhisperProcessor", (), {}),
        )
    with patch.dict(sys.modules, stubs):
        sys.modules.pop("api.stt.worker", None)
        from api.stt import worker

    return worker


worker = _import_worker()


def words(*spans: tuple[str, float, float]) -> list:
    return [
        worker.AlignedWord(text=text, start_time=start, end_time=end)
        for text, start, end in spans
    ]


def stamps(*spans: tuple[str, float, float]) -> list:
    return [
        worker.Timestamp(token=token, start=start, end=end)
        for token, start, end in spans
    ]


def rows(segments: list[Segment]) -> list[tuple[int, int, str]]:
    return [(item.start_frame, item.end_frame, item.text) for item in segments]


class FakeConnection:
    def __init__(self, payloads: list[bytes]) -> None:
        self.payloads = list(payloads)
        self.sent: list[bytes] = []
        self.closed = False

    def recv_bytes(self) -> bytes:
        if not self.payloads:
            raise EOFError
        return self.payloads.pop(0)

    def send_bytes(self, data: bytes) -> None:
        self.sent.append(data)

    def close(self) -> None:
        self.closed = True

    def events(self) -> list:
        return [decode_event(data) for data in self.sent]


class WorkerStateTestCase(TestCase):
    def setUp(self) -> None:
        self.addCleanup(
            setattr, worker, "response_connection", worker.response_connection
        )
        self.addCleanup(setattr, worker, "active_model_id", worker.active_model_id)


class TestAudioSamples(TestCase):
    def test_decodes_little_endian_float32(self) -> None:
        payload = np.array([0.5, -1.0, 0.0], dtype="<f4").tobytes()

        samples = worker.audio_samples(payload)

        self.assertEqual(samples.tolist(), [0.5, -1.0, 0.0])

    def test_empty_payload_has_no_samples(self) -> None:
        self.assertEqual(worker.audio_samples(b"").size, 0)

    def test_rejects_non_finite_samples(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            payload = np.array([0.1, bad], dtype="<f4").tobytes()
            with self.subTest(bad=bad), self.assertRaisesRegex(
                ValueError, "non-finite"
            ):
                worker.audio_samples(payload)

    def test_rejects_payload_that_is_not_whole_samples(self) -> None:
        with self.assertRaises(ValueError):
            worker.audio_samples(b"\x00\x00\x00")


class TestAppendSegment(TestCase):
    def test_strips_text_and_keeps_in_range_span(self) -> None:
        segments: list[Segment] = []

        worker.append_segment(segments, 10, 20, "  hello  ", 100)

        self.assertEqual(rows(segments), [(10, 20, "hello")])

    def test_clamps_span_to_total_frames(self) -> None:
        segments: list[Segment] = []

        worker.append_segment(segments, -5, 500, "hi", 100)

        self.assertEqual(rows(segments), [(0, 100, "hi")])

    def test_drops_blank_text(self) -> None:
        segments: list[Segment] = []

        worker.append_segment(segments, 0, 50, "   ", 100)

        self.assertEqual(segments, [])

    def test_drops_empty_and_inverted_spans(self) -> None:
        segments: list[Segment] = []

        worker.append_segment(segments, 40, 40, "same", 100)
        worker.append_segment(segments, 60, 30, "inverted", 100)
        worker.append_segment(segments, 100, 120, "past the end", 100)

        self.assertEqual(segments, [])


class TestTimestampedSegments(TestCase):
    def test_splits_after_sentence_punctuation(self) -> None:
        segments = worker.timestamped_segments(
            stamps(
                ("Hi", 0.1, 0.2),
                (" there.", 0.2, 0.5),
                (" How", 0.6, 0.7),
                (" are", 0.7, 0.8),
                (" you?", 0.8, 1.0),
            ),
            "Hi there. How are you?",
            32_000,
        )

        self.assertEqual(
            rows(segments),
            [(0, 8_000, "Hi there."), (9_600, 32_000, "How are you?")],
        )

    def test_flushes_trailing_text_without_punctuation(self) -> None:
        segments = worker.timestamped_segments(
            stamps(("Done.", 0.0, 0.5), (" and", 0.6, 0.8), (" more", 0.8, 1.0)),
            "Done. and more",
            20_000,
        )

        self.assertEqual(
            rows(segments), [(0, 8_000, "Done."), (9_600, 20_000, "and more")]
        )

    def test_skips_empty_tokens(self) -> None:
        segments = worker.timestamped_segments(
            stamps(("", 0.0, 0.3), ("ok", 0.4, 0.6)), "ok", 16_000
        )

        self.assertEqual(rows(segments), [(0, 16_000, "ok")])

    def test_first_segment_starts_at_zero_and_last_ends_at_total(self) -> None:
        segments = worker.timestamped_segments(
            stamps(("late", 1.0, 1.5)), "late", 48_000
        )

        self.assertEqual(rows(segments), [(0, 48_000, "late")])

    def test_falls_back_to_whole_text_without_timestamps(self) -> None:
        segments = worker.timestamped_segments([], "  spoken words \n", 5_000)

        self.assertEqual(rows(segments), [(0, 5_000, "spoken words")])

    def test_blank_text_without_timestamps_yields_nothing(self) -> None:
        self.assertEqual(worker.timestamped_segments([], "  ", 5_000), [])

    def test_falls_back_to_text_when_every_span_is_empty(self) -> None:
        segments = worker.timestamped_segments(
            stamps(("lost", 0.5, 0.5)), "lost", 8_000
        )

        self.assertEqual(rows(segments), [(0, 8_000, "lost")])


class TestAlignedSegments(TestCase):
    def test_no_words_covers_whole_clip_with_text(self) -> None:
        segments = worker.aligned_segments([], "all of it", "English", 12_345)

        self.assertEqual(rows(segments), [(0, 12_345, "all of it")])

    def test_joins_words_with_spaces(self) -> None:
        segments = worker.aligned_segments(
            words(("hello", 0.5, 0.9), ("world", 1.0, 1.4)),
            "hello world",
            "English",
            32_000,
        )

        self.assertEqual(rows(segments), [(0, 32_000, "hello world")])

    def test_joins_chinese_and_cantonese_without_spaces(self) -> None:
        for language in ("Chinese", "Cantonese"):
            with self.subTest(language=language):
                segments = worker.aligned_segments(
                    words(("你", 0.0, 0.3), ("好", 0.3, 0.6)),
                    "你好",
                    language,
                    16_000,
                )

                self.assertEqual(rows(segments), [(0, 16_000, "你好")])

    def test_unknown_language_uses_space_separator(self) -> None:
        segments = worker.aligned_segments(
            words(("a", 0.0, 0.1), ("b", 0.1, 0.2)), "a b", None, 4_000
        )

        self.assertEqual(rows(segments), [(0, 4_000, "a b")])

    def test_splits_when_caption_exceeds_five_seconds(self) -> None:
        segments = worker.aligned_segments(
            words(("one", 0.0, 1.0), ("two", 4.0, 5.0), ("three", 5.5, 6.0)),
            "one two three",
            "English",
            200_000,
        )

        self.assertEqual(
            rows(segments),
            [(0, 80_000, "one two"), (88_000, 200_000, "three")],
        )

    def test_exactly_five_seconds_stays_in_one_caption(self) -> None:
        segments = worker.aligned_segments(
            words(("one", 0.0, 1.0), ("two", 4.0, 5.0)),
            "one two",
            "English",
            96_000,
        )

        self.assertEqual(len(segments), 1)

    def test_single_long_word_is_not_split_from_itself(self) -> None:
        segments = worker.aligned_segments(
            words(("sustained", 0.0, 9.0)), "sustained", "English", 160_000
        )

        self.assertEqual(rows(segments), [(0, 160_000, "sustained")])


class TestDownloadProgress(WorkerStateTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.connection = FakeConnection([])
        worker.response_connection = self.connection
        worker.active_model_id = MODEL

    def display(self, **fields: object) -> None:
        worker.DownloadProgress.display(SimpleNamespace(**fields))

    def test_reports_rounded_download_percent(self) -> None:
        self.display(total=3, n=1, unit="B")

        [event] = self.connection.events()
        self.assertEqual(
            event,
            ProgressEvent(message="Downloading · 33%", model=MODEL, state="loading"),
        )

    def test_ignores_bars_that_do_not_count_bytes(self) -> None:
        self.display(total=10, n=5, unit="it")

        self.assertEqual(self.connection.sent, [])

    def test_ignores_bars_without_total(self) -> None:
        self.display(total=0, n=0, unit="B")
        self.display(total=None, n=0, unit="B")

        self.assertEqual(self.connection.sent, [])

    def test_requires_an_active_model(self) -> None:
        worker.active_model_id = None

        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            self.display(total=10, n=5, unit="B")


class TestSendWorkerEvent(WorkerStateTestCase):
    def test_requires_a_connection(self) -> None:
        worker.response_connection = None

        with self.assertRaisesRegex(RuntimeError, "connection is unavailable"):
            worker.send_worker_event(ErrorEvent(code="x", message="y"))

    def test_sends_the_encoded_event(self) -> None:
        connection = FakeConnection([])
        worker.response_connection = connection
        event = ErrorEvent(code="boom", message="it broke")

        worker.send_worker_event(event)

        self.assertEqual(connection.events(), [event])


class TestLoadTranscriber(WorkerStateTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.connection = FakeConnection([])
        worker.response_connection = self.connection

    def test_whisper_model_is_downloaded_loaded_and_bound(self) -> None:
        device = MagicMock()
        snapshot = MagicMock(return_value="/models/whisper")
        processor_class = MagicMock()
        model_class = MagicMock()
        transcribe = MagicMock(return_value="transcription")

        with (
            patch.object(worker, "snapshot_download", snapshot),
            patch.object(worker, "WhisperProcessor", processor_class),
            patch.object(worker, "WhisperForConditionalGeneration", model_class),
            patch.object(worker, "transcribe_whisper", transcribe),
        ):
            transcriber = worker.load_transcriber(MODEL, device)
            result = transcriber(b"audio")

        snapshot.assert_called_once()
        self.assertEqual(snapshot.call_args.args, (MODEL,))
        self.assertEqual(snapshot.call_args.kwargs["max_workers"], 1)
        self.assertEqual(
            snapshot.call_args.kwargs["ignore_patterns"], ["*.fp32.safetensors"]
        )
        self.assertEqual(
            snapshot.call_args.kwargs["allow_patterns"],
            list(worker.MODEL_FILE_PATTERNS),
        )
        processor_class.from_pretrained.assert_called_once_with("/models/whisper")
        model = model_class.from_pretrained.return_value
        model.to.assert_called_once_with(device)
        model.eval.assert_called_once_with()
        transcribe.assert_called_once_with(
            processor_class.from_pretrained.return_value, model, b"audio"
        )
        self.assertEqual(result, "transcription")
        messages = [event.message for event in self.connection.events()]
        self.assertEqual(
            messages,
            [
                "Checking model...",
                "Loading processor...",
                "Loading weights...",
                "Moving to device...",
            ],
        )

    def test_parakeet_model_uses_the_parakeet_pipeline(self) -> None:
        parakeet = worker.PARAKEET_MODEL_ID
        processor_class = MagicMock()
        model_class = MagicMock()
        transcribe = MagicMock()

        with (
            patch.object(worker, "snapshot_download", return_value="/models/p"),
            patch.object(worker, "ParakeetProcessor", processor_class),
            patch.object(worker, "ParakeetForTDT", model_class),
            patch.object(worker, "transcribe_parakeet", transcribe),
        ):
            worker.load_transcriber(parakeet, MagicMock())(b"audio")

        processor_class.from_pretrained.assert_called_once_with("/models/p")
        model_class.from_pretrained.return_value.eval.assert_called_once_with()
        transcribe.assert_called_once_with(
            processor_class.from_pretrained.return_value,
            model_class.from_pretrained.return_value,
            b"audio",
        )

    def test_qwen_model_downloads_the_aligner_too(self) -> None:
        snapshot = MagicMock(side_effect=["/models/qwen", "/models/aligner"])
        processor_class = MagicMock()
        model_class = MagicMock()
        aligner_class = MagicMock()
        transcribe = MagicMock()

        with (
            patch.object(worker, "snapshot_download", snapshot),
            patch.object(worker, "Qwen3ASRProcessor", processor_class),
            patch.object(worker, "Qwen3ASRForConditionalGeneration", model_class),
            patch.object(worker, "Qwen3ASRForTokenClassification", aligner_class),
            patch.object(worker, "transcribe_qwen", transcribe),
        ):
            worker.load_transcriber(worker.QWEN_MODEL_ID, MagicMock())(b"audio")

        self.assertEqual(
            [call.args[0] for call in snapshot.call_args_list],
            [worker.QWEN_MODEL_ID, worker.QWEN_ALIGNER_ID],
        )
        aligner_class.from_pretrained.assert_called_once_with(
            "/models/aligner", dtype="auto"
        )
        aligner_class.from_pretrained.return_value.eval.assert_called_once_with()
        transcribe.assert_called_once_with(
            processor_class.from_pretrained.return_value,
            model_class.from_pretrained.return_value,
            processor_class.from_pretrained.return_value,
            aligner_class.from_pretrained.return_value,
            b"audio",
        )


class TestRun(WorkerStateTestCase):
    RESULT = Transcription(segments=[Segment(start_frame=0, end_frame=4, text="hi")])

    def run_worker(
        self, connection: FakeConnection, transcribe: object, device: str = "cpu"
    ) -> None:
        with patch.object(worker, "load_transcriber", return_value=transcribe):
            worker.run(connection, MODEL, device)

    def test_transcribes_each_payload_until_input_closes(self) -> None:
        connection = FakeConnection([b"one", b"two"])
        transcribe = MagicMock(return_value=self.RESULT)

        self.run_worker(connection, transcribe)

        self.assertEqual([call.args[0] for call in transcribe.call_args_list],
                         [b"one", b"two"])
        events = connection.events()
        self.assertEqual(
            [(e.kind, getattr(e, "state", None)) for e in events],
            [
                ("progress", "loading"),
                ("progress", "ready"),
                ("progress", "transcribing"),
                ("progress", "transcribing"),
                ("result", None),
                ("progress", "transcribing"),
                ("progress", "transcribing"),
                ("result", None),
            ],
        )
        self.assertEqual(events[-1], ResultEvent(result=self.RESULT))
        self.assertTrue(connection.closed)

    def test_initialization_failure_reports_error_and_closes(self) -> None:
        connection = FakeConnection([b"never read"])

        with patch.object(
            worker, "load_transcriber", side_effect=RuntimeError("no weights")
        ):
            worker.run(connection, MODEL, "cpu")

        events = connection.events()
        self.assertEqual(
            events[-1],
            ErrorEvent(code="worker_initialization_failed", message="no weights"),
        )
        self.assertNotIn("ready", [getattr(e, "state", None) for e in events])
        self.assertEqual(connection.payloads, [b"never read"])
        self.assertTrue(connection.closed)

    def test_transcription_failure_reports_error_and_stops(self) -> None:
        connection = FakeConnection([b"bad", b"after"])
        transcribe = MagicMock(side_effect=ValueError("garbled audio"))

        self.run_worker(connection, transcribe)

        self.assertEqual(
            connection.events()[-1],
            ErrorEvent(code="transcription_failed", message="garbled audio"),
        )
        transcribe.assert_called_once_with(b"bad")
        self.assertEqual(connection.payloads, [b"after"])
        self.assertTrue(connection.closed)

    def test_records_the_active_model_and_connection(self) -> None:
        connection = FakeConnection([])

        self.run_worker(connection, MagicMock())

        self.assertIs(worker.response_connection, connection)
        self.assertEqual(worker.active_model_id, MODEL)

    def test_clears_the_cuda_cache_after_each_cuda_transcription(self) -> None:
        connection = FakeConnection([b"one", b"two"])
        cache = MagicMock()
        fake_torch = SimpleNamespace(
            device=lambda name: SimpleNamespace(type="cuda"),
            cuda=SimpleNamespace(
                device=lambda device: MagicMock(),
                empty_cache=cache,
            ),
        )

        with patch.object(worker, "torch", fake_torch):
            self.run_worker(connection, MagicMock(return_value=self.RESULT), "cuda:0")

        self.assertEqual(cache.call_count, 2)

    def test_does_not_touch_the_cuda_cache_on_cpu(self) -> None:
        connection = FakeConnection([b"one"])
        cache = MagicMock()
        fake_torch = SimpleNamespace(
            device=lambda name: SimpleNamespace(type="cpu"),
            cuda=SimpleNamespace(empty_cache=cache),
        )

        with patch.object(worker, "torch", fake_torch):
            self.run_worker(connection, MagicMock(return_value=self.RESULT))

        cache.assert_not_called()
