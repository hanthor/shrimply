import importlib.util
import sys
import types
from fractions import Fraction
from unittest import TestCase

if importlib.util.find_spec("torch") is None:
    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
    sys.modules["torch"] = torch_stub

from api.tts.catalog import (
    INDEX_MAX_MEL_TOKENS,
    MODELS,
    custom_voice_inputs,
    ratio,
)
from api.tts.protocol import MODEL_IDS, NumberInput, SelectInput, TextInput


def model_by_id(model_id: str):
    return next(model for model in MODELS if model.id == model_id)


def keys(model_id: str) -> list[str]:
    return [model_input.key for model_input in model_by_id(model_id).inputs]


def fraction(value) -> Fraction:
    return Fraction(value.numerator, value.denominator)


class CatalogTest(TestCase):
    def test_ratio_defaults_to_whole_number(self) -> None:
        self.assertEqual(ratio(3).denominator, 1)
        self.assertEqual(fraction(ratio(1, 5)), Fraction(1, 5))

    def test_catalog_lists_every_protocol_model_once_in_order(self) -> None:
        self.assertEqual([model.id for model in MODELS], list(MODEL_IDS))

    def test_model_labels_are_unique(self) -> None:
        labels = [model.label for model in MODELS]
        self.assertEqual(len(labels), len(set(labels)))

    def test_every_model_has_precision_and_one_required_text_input(self) -> None:
        for model in MODELS:
            with self.subTest(model=model.id):
                self.assertIn("precision", keys(model.id))
                text_inputs = [
                    model_input
                    for model_input in model.inputs
                    if isinstance(model_input, TextInput)
                    and model_input.purpose == "text"
                ]
                self.assertEqual([item.key for item in text_inputs], ["text"])
                self.assertTrue(text_inputs[0].required)

    def test_custom_voice_instruction_input_is_opt_in(self) -> None:
        plain = [item.key for item in custom_voice_inputs(False)]
        with_instruction = [item.key for item in custom_voice_inputs(True)]
        self.assertNotIn("instruction", plain)
        self.assertEqual(with_instruction, [*plain, "instruction"])
        instruction = custom_voice_inputs(True)[-1]
        self.assertIsInstance(instruction, TextInput)
        self.assertEqual(instruction.max_length, 1024)

    def test_only_the_large_custom_voice_model_takes_an_instruction(self) -> None:
        self.assertNotIn("instruction", keys("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"))
        self.assertIn("instruction", keys("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"))

    def test_voice_clone_models_share_one_input_list(self) -> None:
        small = model_by_id("Qwen/Qwen3-TTS-12Hz-0.6B-Base")
        large = model_by_id("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        self.assertEqual(small.inputs, large.inputs)
        self.assertIn("reference_audio", keys(small.id))

    def test_index_models_differ_only_by_language_selector(self) -> None:
        index_2 = keys("IndexTeam/IndexTTS-2")
        index_25 = keys("IndexTeam/IndexTTS-2.5")
        self.assertNotIn("language", index_2)
        self.assertEqual([key for key in index_25 if key != "language"], index_2)

    def test_index_mel_token_bound_matches_the_exported_limit(self) -> None:
        for model_id in ("IndexTeam/IndexTTS-2", "IndexTeam/IndexTTS-2.5"):
            with self.subTest(model=model_id):
                mel = next(
                    item
                    for item in model_by_id(model_id).inputs
                    if item.key == "max_mel_tokens"
                )
                self.assertIsInstance(mel, NumberInput)
                self.assertEqual(fraction(mel.maximum), INDEX_MAX_MEL_TOKENS)
                self.assertLessEqual(fraction(mel.default), INDEX_MAX_MEL_TOKENS)

    def test_index_timing_inputs_are_gated_on_the_timing_mode_select(self) -> None:
        inputs = {item.key: item for item in model_by_id("IndexTeam/IndexTTS-2").inputs}
        timing_mode = inputs["timing_mode"]
        self.assertIsInstance(timing_mode, SelectInput)
        for key in ("speed_factor", "duration"):
            with self.subTest(input=key):
                condition = inputs[key].visible_when
                self.assertEqual(condition.input, "timing_mode")
                self.assertEqual(condition.values, [key])
                self.assertIn(
                    key, {option.value for option in timing_mode.options}
                )
