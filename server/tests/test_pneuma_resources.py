"""Unit tests for server/src/api/pneuma/resources.py profile() and checkpoint sizing."""

import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from api.pneuma import resources
from api.resource import ResourceProfile


def write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    save_file(tensors, str(path))


class TestProfile(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_none_model_reserves_only_ram(self) -> None:
        self.assertEqual(
            resources.profile("none", self.directory),
            ResourceProfile(active_ram=resources.RAM_WORKSPACE),
        )

    def test_missing_checkpoint_gets_the_default_vram_reservation(self) -> None:
        expected = ResourceProfile(
            resident_vram=resources.RUNTIME_WEIGHTS,
            active_ram=resources.RAM_WORKSPACE,
            active_vram=resources.INFERENCE_WORKSPACE,
        )

        self.assertEqual(resources.profile("absent", self.directory), expected)
        self.assertEqual(resources.profile("absent.pth", self.directory), expected)

    def test_explicit_pth_id_is_sized_by_file_length(self) -> None:
        (self.directory / "voice.pth").write_bytes(b"x" * 1234)

        profile = resources.profile("voice.pth", self.directory)

        self.assertEqual(profile.resident_vram, 1234 + resources.RUNTIME_WEIGHTS)
        self.assertEqual(profile.active_ram, resources.RAM_WORKSPACE)
        self.assertEqual(profile.active_vram, resources.INFERENCE_WORKSPACE)

    def test_bare_id_falls_back_to_pth_when_no_safetensors_exists(self) -> None:
        (self.directory / "voice.pth").write_bytes(b"x" * 99)

        profile = resources.profile("voice", self.directory)

        self.assertEqual(profile.resident_vram, 99 + resources.RUNTIME_WEIGHTS)

    def test_bare_id_prefers_safetensors_over_pth(self) -> None:
        (self.directory / "voice.pth").write_bytes(b"x" * 5000)
        write_safetensors(
            self.directory / "voice.safetensors", {"w": torch.zeros(10)}
        )

        profile = resources.profile("voice", self.directory)

        # 10 float32 elements are budgeted at 2 bytes each (loaded as half precision).
        self.assertEqual(profile.resident_vram, 20 + resources.RUNTIME_WEIGHTS)

    def test_safetensors_weights_are_budgeted_per_dtype(self) -> None:
        write_safetensors(
            self.directory / "voice.safetensors",
            {
                "float": torch.zeros(4, 3, dtype=torch.float32),
                "half": torch.zeros(5, dtype=torch.float16),
                "long": torch.zeros(2, dtype=torch.int64),
                "byte": torch.zeros(7, dtype=torch.uint8),
                "flag": torch.zeros(3, dtype=torch.bool),
            },
        )

        profile = resources.profile("voice.safetensors", self.directory)

        # float and half cost 2 bytes each, int64 costs 8, uint8 and bool cost 1.
        weights = 12 * 2 + 5 * 2 + 2 * 8 + 7 * 1 + 3 * 1
        self.assertEqual(profile.resident_vram, weights + resources.RUNTIME_WEIGHTS)

    def test_empty_safetensors_costs_only_the_runtime_weights(self) -> None:
        write_safetensors(self.directory / "voice.safetensors", {})

        profile = resources.profile("voice", self.directory)

        self.assertEqual(profile.resident_vram, resources.RUNTIME_WEIGHTS)

    def test_unreadable_safetensors_raises_value_error_naming_the_file(self) -> None:
        path = self.directory / "voice.safetensors"
        path.write_bytes(b"not a safetensors file")

        with self.assertRaises(ValueError) as caught:
            resources.profile("voice", self.directory)

        self.assertIn("Could not inspect Pneuma model", str(caught.exception))
        self.assertIn(str(path), str(caught.exception))


if __name__ == "__main__":
    unittest.main()
