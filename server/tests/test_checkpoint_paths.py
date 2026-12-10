from pathlib import Path
from unittest import TestCase

from api.pneuma.inference.utils.checkpoint_paths import (
    DEFAULT_WEIGHT_ROOT,
    safetensors_json_pair,
)


class TestSafetensorsJsonPair(TestCase):
    """safetensors_json_pair maps any checkpoint spelling to one stem."""

    def test_default_weight_root(self) -> None:
        assert DEFAULT_WEIGHT_ROOT == Path("models")

    def test_extensionless_path_gains_both_suffixes(self) -> None:
        pair = safetensors_json_pair(Path("models/voice"))
        assert pair.safetensors == Path("models/voice.safetensors")
        assert pair.json == Path("models/voice.json")

    def test_pth_path_is_rewritten_to_the_same_stem(self) -> None:
        pair = safetensors_json_pair(Path("models/voice.pth"))
        assert pair.safetensors == Path("models/voice.safetensors")
        assert pair.json == Path("models/voice.json")

    def test_safetensors_path_is_idempotent(self) -> None:
        pair = safetensors_json_pair(Path("models/voice.safetensors"))
        assert pair == safetensors_json_pair(Path("models/voice"))

    def test_stem_path_and_legacy_pth(self) -> None:
        pair = safetensors_json_pair(Path("models/voice.pth"))
        assert pair.stem_path == Path("models/voice")
        assert pair.legacy_pth == Path("models/voice.pth")

    def test_dotted_pth_name_keeps_its_version_part(self) -> None:
        pair = safetensors_json_pair(Path("models/voice.v2.pth"))
        assert pair.safetensors == Path("models/voice.v2.safetensors")
        assert pair.json == Path("models/voice.v2.json")
        assert pair.stem_path == Path("models/voice.v2")
        assert pair.legacy_pth == Path("models/voice.v2.pth")

    def test_dotted_extensionless_name_keeps_its_version_part(self) -> None:
        pair = safetensors_json_pair(Path("models/voice.v2"))
        assert pair.safetensors == Path("models/voice.v2.safetensors")
        assert pair.json == Path("models/voice.v2.json")
        assert pair.legacy_pth == Path("models/voice.v2.pth")

    def test_dotted_names_do_not_collide(self) -> None:
        assert (
            safetensors_json_pair(Path("models/voice.v2")).safetensors
            != safetensors_json_pair(Path("models/voice.v3")).safetensors
        )

    def test_dotted_safetensors_path_is_idempotent(self) -> None:
        pair = safetensors_json_pair(Path("models/voice.v2.safetensors"))
        assert pair == safetensors_json_pair(Path("models/voice.v2"))

    def test_exists_follows_the_safetensors_file_only(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pair = safetensors_json_pair(root / "voice")
            assert pair.exists() is False
            (root / "voice.json").write_text("{}")
            (root / "voice.pth").write_bytes(b"")
            assert pair.exists() is False
            (root / "voice.safetensors").write_bytes(b"")
            assert pair.exists() is True
