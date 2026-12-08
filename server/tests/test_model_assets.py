import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

from api.pneuma.inference.model_assets import resolve_safetensors_asset


class TestResolveSafetensorsAsset(TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.target = self.root / "weights" / "model.safetensors"

    def test_existing_file_is_returned_without_conversion(self) -> None:
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"ready")
        convert = Mock()
        download = Mock()

        result = resolve_safetensors_asset(
            safetensors_path=self.target,
            convert_legacy=convert,
            asset_name="model",
            download_legacy=download,
        )

        self.assertEqual(result, self.target)
        convert.assert_not_called()
        download.assert_not_called()

    def test_missing_file_without_downloader_raises(self) -> None:
        with self.assertRaises(FileNotFoundError) as caught:
            resolve_safetensors_asset(
                safetensors_path=self.target,
                convert_legacy=Mock(),
                asset_name="hubert",
            )

        self.assertIn("hubert", str(caught.exception))
        self.assertIn(str(self.target), str(caught.exception))

    def test_downloads_converts_and_creates_parent_directory(self) -> None:
        downloaded_in: list[Path] = []

        def download(temp_dir: Path) -> Path:
            downloaded_in.append(temp_dir)
            source = temp_dir / "legacy.pth"
            source.write_bytes(b"legacy")
            return source

        def convert(source: Path, destination: Path) -> Path | None:
            self.assertTrue(destination.parent.is_dir())
            destination.write_bytes(source.read_bytes())
            return None

        result = resolve_safetensors_asset(
            safetensors_path=self.target,
            convert_legacy=convert,
            asset_name="rmvpe",
            download_legacy=download,
        )

        self.assertEqual(result, self.target)
        self.assertEqual(self.target.read_bytes(), b"legacy")
        self.assertFalse(downloaded_in[0].exists(), "temp dir must be cleaned up")

    def test_converter_may_return_a_different_output_path(self) -> None:
        other = self.root / "elsewhere.safetensors"

        def download(temp_dir: Path) -> Path:
            source = temp_dir / "legacy.pth"
            source.write_bytes(b"x")
            return source

        def convert(source: Path, destination: Path) -> Path | None:
            other.write_bytes(b"converted")
            return other

        result = resolve_safetensors_asset(
            safetensors_path=self.target,
            convert_legacy=convert,
            asset_name="swift",
            download_legacy=download,
        )

        self.assertEqual(result, other)
        self.assertFalse(self.target.exists())

    def test_downloader_returning_missing_path_raises(self) -> None:
        convert = Mock()

        with self.assertRaises(RuntimeError) as caught:
            resolve_safetensors_asset(
                safetensors_path=self.target,
                convert_legacy=convert,
                asset_name="hubert",
                download_legacy=lambda temp_dir: temp_dir / "never-written.pth",
            )

        self.assertIn("non-existent path", str(caught.exception))
        convert.assert_not_called()

    def test_converter_that_writes_nothing_raises(self) -> None:
        def download(temp_dir: Path) -> Path:
            source = temp_dir / "legacy.pth"
            source.write_bytes(b"x")
            return source

        with self.assertRaises(RuntimeError) as caught:
            resolve_safetensors_asset(
                safetensors_path=self.target,
                convert_legacy=lambda source, destination: None,
                asset_name="hubert",
                download_legacy=download,
            )

        self.assertIn("did not create safetensors file", str(caught.exception))
