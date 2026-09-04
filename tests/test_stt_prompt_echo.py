"""Whisper reciting its own initial prompt on silence must count as no speech."""

from voice import stt


def test_echoes_prompt_matches_prompt_readbacks_only():
    prompt = "The desktop pet's name is Pip."
    assert stt.echoes_prompt("The desktop pet's name is Pip.", prompt)
    assert stt.echoes_prompt("the desktop pets name is pip the desktop pets name is pip", prompt)
    assert stt.echoes_prompt("Desktop pet's name is Pip", prompt)      # near-identical
    assert not stt.echoes_prompt("Pip.", prompt)                       # the name alone is real
    assert not stt.echoes_prompt("Pip, turn left.", prompt)
    assert not stt.echoes_prompt("", prompt)
    assert not stt.echoes_prompt("hello", "")

    zh_prompt = "桌面宠物的名字是皮普，也叫 Pip。"
    assert stt.echoes_prompt("桌面宠物的名字是皮普，也叫Pip", zh_prompt)
    assert not stt.echoes_prompt("皮普，向前走。", zh_prompt)
    assert not stt.echoes_prompt("皮普", zh_prompt)


class _Model:
    def __init__(self, text):
        self.text = text

    def transcribe(self, path, **options):
        self.options = options
        return {
            "text": self.text,
            "language": "en",
            "segments": [{"start": 0.0, "end": 2.0, "no_speech_prob": 0.4,
                          "avg_logprob": -0.9, "compression_ratio": 1.2}],
        }


def test_transcribe_file_rejects_a_prompt_echo_but_keeps_real_speech(monkeypatch):
    monkeypatch.setattr(stt, "STT_LANGUAGE", "en")
    monkeypatch.setattr(stt, "STT_INITIAL_PROMPT", "")
    prompt = stt.initial_prompt_for("en")

    echoed = stt.transcribe_file(_Model(prompt), "silence.wav")
    assert echoed["rejected"] == "no_speech"
    assert echoed["text"] == "" and echoed["raw_text"] == prompt
    assert echoed["confidence"]["no_speech_prob"] == 0.4      # thresholds alone let it through

    real = stt.transcribe_file(_Model("Pip, turn left."), "clip.wav")
    assert real["rejected"] is None and real["text"] == "Pip, turn left."
