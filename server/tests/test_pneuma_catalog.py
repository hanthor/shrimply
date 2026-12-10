"""Unit tests for server/src/api/pneuma/catalog.py model discovery."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import save_file

from api.pneuma import catalog
from api.pneuma.protocol import ModelInfo, ModelMetadata


def write_safetensors(path: Path, metadata: dict[str, str] | None = None) -> None:
    save_file({"w": torch.zeros(1)}, str(path), metadata=metadata)


class TestModelMetadata(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_pth_checkpoint_has_empty_metadata(self) -> None:
        path = self.directory / "voice.pth"
        path.write_bytes(b"not read")

        self.assertEqual(catalog.model_metadata(path), ModelMetadata())

    def test_reads_known_fields_from_safetensors_header(self) -> None:
        path = self.directory / "voice.safetensors"
        write_safetensors(
            path,
            {
                "experiment_name": "run-7",
                "version": "v3",
                "saved_at": "2026-01-02",
                "ignored": "x",
            },
        )

        self.assertEqual(
            catalog.model_metadata(path),
            ModelMetadata(experiment_name="run-7", version="v3", saved_at="2026-01-02"),
        )

    def test_safetensors_without_metadata_leaves_fields_unset(self) -> None:
        path = self.directory / "voice.safetensors"
        write_safetensors(path)

        self.assertEqual(catalog.model_metadata(path), ModelMetadata())

    def test_unreadable_safetensors_warns_and_returns_empty_metadata(self) -> None:
        path = self.directory / "broken.safetensors"
        path.write_bytes(b"garbage")

        with self.assertLogs("shrimply.pneuma", level="WARNING") as logs:
            result = catalog.model_metadata(path)

        self.assertEqual(result, ModelMetadata())
        self.assertIn("Could not read Pneuma model metadata", logs.output[0])

    def test_missing_safetensors_warns_and_returns_empty_metadata(self) -> None:
        with self.assertLogs("shrimply.pneuma", level="WARNING"):
            result = catalog.model_metadata(self.directory / "gone.safetensors")

        self.assertEqual(result, ModelMetadata())


class TestModels(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        patcher = mock.patch.object(catalog, "MODEL_DIRECTORY", self.directory)
        patcher.start()
        self.addCleanup(patcher.stop)

    def names(self) -> list[str]:
        return [model.name for model in catalog.models()]

    def test_missing_directory_lists_only_none(self) -> None:
        with mock.patch.object(catalog, "MODEL_DIRECTORY", self.directory / "absent"):
            self.assertEqual(catalog.models(), [ModelInfo(name="none")])

    def test_empty_directory_lists_only_none(self) -> None:
        self.assertEqual(catalog.models(), [ModelInfo(name="none")])

    def test_lists_weights_sorted_by_name_with_none_last(self) -> None:
        for name in ("zeta.pth", "alpha.pth", "mid.pth"):
            (self.directory / name).write_bytes(b"")

        self.assertEqual(self.names(), ["alpha", "mid", "zeta", "none"])

    def test_ignores_other_extensions_and_directories(self) -> None:
        (self.directory / "voice.pth").write_bytes(b"")
        (self.directory / "notes.txt").write_text("x")
        (self.directory / "voice.onnx").write_bytes(b"")
        (self.directory / "folder.pth").mkdir()

        self.assertEqual(self.names(), ["voice", "none"])

    def test_weight_file_named_none_is_not_listed_twice(self) -> None:
        (self.directory / "none.pth").write_bytes(b"")
        (self.directory / "none.safetensors").write_bytes(b"")

        self.assertEqual(catalog.models(), [ModelInfo(name="none")])

    def test_safetensors_wins_over_pth_with_the_same_stem(self) -> None:
        (self.directory / "voice.pth").write_bytes(b"")
        write_safetensors(self.directory / "voice.safetensors", {"version": "v2"})

        self.assertEqual(
            catalog.models(),
            [
                ModelInfo(name="voice", metadata=ModelMetadata(version="v2")),
                ModelInfo(name="none"),
            ],
        )

    def test_unreadable_safetensors_is_still_listed(self) -> None:
        (self.directory / "broken.safetensors").write_bytes(b"garbage")

        with self.assertLogs("shrimply.pneuma", level="WARNING"):
            result = catalog.models()

        self.assertEqual(result, [ModelInfo(name="broken"), ModelInfo(name="none")])

    def test_unreadable_directory_warns_and_lists_only_none(self) -> None:
        with (
            mock.patch.object(Path, "iterdir", side_effect=PermissionError("denied")),
            self.assertLogs("shrimply.pneuma", level="WARNING") as logs,
        ):
            result = catalog.models()

        self.assertEqual(result, [ModelInfo(name="none")])
        self.assertIn("Could not read Pneuma model directory", logs.output[0])


if __name__ == "__main__":
    unittest.main()
