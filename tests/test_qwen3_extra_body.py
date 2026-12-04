"""Qwen3-TTS request fields sent to mlx-audio (streaming + language)."""
from types import SimpleNamespace

from voice_mode import config
from voice_mode.core import _qwen3_extra_body

QWEN = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"


def test_non_qwen_model_gets_nothing():
    assert _qwen3_extra_body("mlx-community/Kokoro-82M-bf16") is None
    assert _qwen3_extra_body("tts-1") is None
    assert _qwen3_extra_body(None) is None


def test_qwen_preset_voice_streams_with_configured_language(monkeypatch):
    monkeypatch.setattr(config, "TTS_LANG_CODE", "french")
    body = _qwen3_extra_body(QWEN)
    assert body == {"stream": True, "streaming_interval": 0.3, "lang_code": "french"}


def test_qwen_default_language_is_auto(monkeypatch):
    monkeypatch.setattr(config, "TTS_LANG_CODE", "auto")
    assert _qwen3_extra_body(QWEN)["lang_code"] == "auto"


def test_instructions_forwarded_as_instruct(monkeypatch):
    monkeypatch.setattr(config, "TTS_LANG_CODE", "french")
    body = _qwen3_extra_body(QWEN, instructions="Voix calme et grave")
    assert body["instruct"] == "Voix calme et grave"


def test_clone_profile_keeps_reference_and_uses_language(monkeypatch):
    monkeypatch.setattr(config, "TTS_LANG_CODE", "french")
    profile = SimpleNamespace(ref_audio="/tmp/ref.wav", ref_text="Bonjour")
    body = _qwen3_extra_body("mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16", profile, "ignored")
    assert body["ref_audio"] == "/tmp/ref.wav"
    assert body["ref_text"] == "Bonjour"
    assert body["lang_code"] == "french"
    assert body["stream"] is True
    assert "instruct" not in body
