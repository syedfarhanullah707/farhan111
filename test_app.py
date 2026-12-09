import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))
from streamlit.testing.v1 import AppTest
import llm, media
from fakes import FakeClient, fake_synth

APP = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")


def make_app(monkeypatch):
    monkeypatch.setattr(llm, "get_client", lambda k: FakeClient())
    monkeypatch.setattr(media, "make_synth", lambda p, c=None: fake_synth)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception
    return at


def click(at, label):
    [b for b in at.button if b.label == label][0].click().run()
    assert not at.exception, at.exception


def test_full_flow(monkeypatch):
    at = make_app(monkeypatch)
    assert any("Add at least one source" in i.value for i in at.info)   # empty state
    at.session_state["sources"] = [{"name": "bio.txt", "text": "Plants make sugar from light. " * 20}]
    at.run()

    at.chat_input[0].set_value("What do plants make?").run()
    assert not at.exception and any("sugar" in m.markdown[0].value for m in at.chat_message if m.name == "assistant")

    click(at, "Generate study guide")
    assert "study_guide" in at.session_state["out"]
    click(at, "Generate FAQ") if any(b.label == "Generate FAQ" for b in at.button) else None

    click(at, "Generate quiz")
    assert len(at.session_state["out"]["quiz"]) == 5
    for i, q in enumerate(at.session_state["out"]["quiz"]):
        [r for r in at.radio if r.key == f"qz_{i}"][0].set_value(q["options"][q["answer_index"]]).run()
    click(at, "Check answers")
    assert any("Score: 5/5" in s.value for s in at.subheader)

    click(at, "Generate flashcards")
    assert len(at.session_state["out"]["cards"]) == 6
    click(at, "Flip"); assert at.session_state["card_flip"] is True
    click(at, "Next ▶"); assert at.session_state["card_i"] == 1 and at.session_state["card_flip"] is False

    click(at, "Generate mind map")
    assert at.session_state["out"]["mindmap"]["title"] == "Photosynthesis"

    click(at, "Generate audio overview")
    assert at.session_state["out"]["audio"]["mp3"]

    click(at, "Generate video overview")
    assert at.session_state["out"]["video"]["mp4"][4:8] == b"ftyp"


def test_missing_key_message(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["sources"] = [{"name": "x", "text": "hello"}]
    at.run()
    assert not at.exception
    assert any("Groq API key" in w.value for w in at.warning)
