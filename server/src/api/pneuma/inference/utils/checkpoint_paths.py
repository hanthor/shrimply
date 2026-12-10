from dataclasses import dataclass
from pathlib import Path

DEFAULT_WEIGHT_ROOT = Path("models")

_CHECKPOINT_SUFFIXES = frozenset({".pth", ".safetensors", ".json"})


def _strip_checkpoint_suffix(path: Path) -> Path:
    """Drop a known checkpoint suffix only, so dotted ids like ``voice.v2`` survive."""
    if path.suffix in _CHECKPOINT_SUFFIXES:
        return path.with_name(path.name.removesuffix(path.suffix))
    return path


@dataclass(frozen=True, slots=True)
class SafetensorsJsonPair:
    safetensors: Path
    json: Path

    @property
    def stem_path(self) -> Path:
        return _strip_checkpoint_suffix(self.safetensors)

    @property
    def legacy_pth(self) -> Path:
        return self.stem_path.with_name(self.stem_path.name + ".pth")

    def exists(self) -> bool:
        return self.safetensors.exists()


def safetensors_json_pair(path: Path) -> SafetensorsJsonPair:
    stem_path = _strip_checkpoint_suffix(path)
    return SafetensorsJsonPair(
        safetensors=stem_path.with_name(stem_path.name + ".safetensors"),
        json=stem_path.with_name(stem_path.name + ".json"),
    )
