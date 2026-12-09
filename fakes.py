import json
import subprocess
import tempfile
import os
from types import SimpleNamespace

import media

QUIZ = {"questions": [
    {"question": f"Q{i}?", "options": ["a", "b", "c", "d"], "answer_index": i % 4,
     "explanation": "because"} for i in range(5)]}
CARDS = {"cards": [{"front": f"term{i}", "back": f"def{i}"} for i in range(6)]}
MAP = {"title": "Photosynthesis", "children": [
    {"title": "Light reactions", "children": [{"title": 'Uses "water"', "children": []}]},
    {"title": "Calvin cycle", "children": []}]}
TURNS = {"turns": [{"speaker": "A" if i % 2 == 0 else "B", "text": f"Sentence number {i}. More words here."}
                    for i in range(6)]}
SLIDES = {"slides": [{"title": f"Slide {i}", "bullets": ["one", "two", "three"],
                      "narration": f"This is narration for slide {i}. It has two sentences."}
                     for i in range(4)]}


def respond(user: str) -> str:
    if '"questions"' in user: return json.dumps(QUIZ)
    if '"cards"' in user: return json.dumps(CARDS)
    if '"children"' in user: return json.dumps(MAP)
    if '"turns"' in user: return "```json\n" + json.dumps(TURNS) + "\n```"
    if '"slides"' in user: return json.dumps(SLIDES)
    if "STUDY GUIDE" in user: return "# Study guide\n\n## Overview\nText."
    return "Plants make sugar from light [Source 1]."


class FakeClient:
    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        text = respond(kw["messages"][-1]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def fake_synth(text, speaker):
    """Real audio (a tone) so the ffmpeg pipeline is exercised for real."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.mp3")
        freq = 440 if speaker == "A" else 330
        media._run(["-f", "lavfi", "-i", f"sine=frequency={freq}:duration={0.4 + len(text)/80:.2f}",
                    "-c:a", "libmp3lame", p])
        return open(p, "rb").read(), "mp3"
