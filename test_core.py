import io, os, sys, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
import llm, media, sources
from fakes import FakeClient, fake_synth, TURNS, SLIDES


def test_parse_json_variants():
    assert llm.parse_json('{"a":1}') == {"a": 1}
    assert llm.parse_json('```json\n{"a":1}\n```') == {"a": 1}
    assert llm.parse_json('Sure! Here: {"a": [1,2]} hope it helps') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        llm.parse_json("no json here")


def test_generate_and_clean():
    c = FakeClient()
    q = llm.clean_quiz(llm.generate_json(c, "m", "quiz", "ctx", n=5))
    assert len(q) == 5 and all(len(x["options"]) == 4 for x in q)
    assert c.calls[-1]["response_format"] == {"type": "json_object"}
    assert len(llm.clean_cards(llm.generate_json(c, "m", "flashcards", "ctx", n=6))) == 6
    assert len(llm.clean_turns(llm.generate_json(c, "m", "audio", "ctx", style="Deep dive", n=6))) == 6
    assert len(llm.clean_slides(llm.generate_json(c, "m", "video", "ctx", n=4))) == 4
    assert llm.generate_text(c, "m", "study_guide", "ctx").startswith("# Study guide")


def test_clean_quiz_drops_bad_items():
    data = {"questions": [{"question": "ok", "options": ["a", "b"], "answer_index": 1},
                          {"question": "bad", "options": ["a", "b"], "answer_index": 9},
                          {"question": "bad2", "options": ["a", "b"], "answer_index": "x"}]}
    assert len(llm.clean_quiz(data)) == 1
    with pytest.raises(ValueError):
        llm.clean_quiz({"questions": []})


def test_mindmap_dot_and_markdown():
    from fakes import MAP
    dot = llm.mindmap_to_dot(MAP)
    assert dot.startswith("digraph") and 'Uses \\"water\\"' in dot and dot.count("->") == 3
    md = llm.mindmap_to_markdown(MAP)
    assert md.splitlines()[0] == "# Photosynthesis" and "- " in md


def test_prepare_context_condenses_long_text():
    c = FakeClient()
    short, cond = llm.prepare_context(c, "m", "x" * 100, 1000)
    assert not cond and short == "x" * 100
    long, cond = llm.prepare_context(c, "m", "y" * 5000, 1000)
    assert cond and len(long) <= 1000 and len(c.calls) == 5


def test_split_text_respects_limit():
    text = "This is a sentence. " * 40 + "word" * 100
    chunks = media.split_text(text, 190)
    assert all(len(c) <= 190 for c in chunks) and "".join(chunks).replace(" ", "")


def test_sources_txt_docx_pdf():
    assert sources.from_upload("a.txt", b"hello") == "hello"
    import docx
    d = docx.Document(); d.add_paragraph("Docx body text"); b = io.BytesIO(); d.save(b)
    assert "Docx body text" in sources.from_upload("a.docx", b.getvalue())
    # PDF: build with Pillow, then extract text is not possible from image PDFs -> expect clear error
    from PIL import Image
    b = io.BytesIO(); Image.new("RGB", (50, 50), "white").save(b, "PDF")
    with pytest.raises(ValueError, match="No readable text"):
        sources.from_upload("scan.pdf", b.getvalue())
    with pytest.raises(ValueError):
        sources.from_upload("a.exe", b"x")


def test_youtube_id():
    assert sources.youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert sources.youtube_id("https://youtu.be/dQw4w9WgXcQ?t=5") == "dQw4w9WgXcQ"
    assert sources.youtube_id("https://example.com") is None


def test_audio_overview_end_to_end():
    prog = []
    mp3 = media.build_audio_overview(TURNS["turns"], fake_synth, prog.append)
    assert prog[-1] == 1.0 and mp3[:3] in (b"ID3",) or mp3[:2] == b"\xff\xfb" or len(mp3) > 5000
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".mp3") as f:
        f.write(mp3); f.flush()
        assert media.audio_duration(f.name) > 3


def test_video_overview_end_to_end(tmp_path):
    mp4 = media.build_video_overview(SLIDES["slides"], fake_synth)
    p = tmp_path / "v.mp4"; p.write_bytes(mp4)
    assert mp4[4:8] == b"ftyp"
    r = subprocess.run([media.FFMPEG, "-i", str(p)], capture_output=True, text=True).stderr
    assert "Video: h264" in r and "Audio: aac" in r and "1280x720" in r
    assert media.audio_duration(str(p)) > 4


def test_slide_render_saves_preview():
    img = media.render_slide("A very long slide title that should wrap onto lines nicely", ["bullet " * 10] * 4, 2, 5)
    img.save("/tmp/slide_preview.png")
    media.render_slide("Title Slide", ["subtitle"], 1, 5, True).save("/tmp/title_preview.png")


def test_rate_limit_retry(monkeypatch):
    import groq, httpx
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    req = httpx.Request("POST", "https://api.groq.com")
    err = groq.RateLimitError("slow down", response=httpx.Response(429, request=req, headers={"retry-after": "1"}), body=None)
    c = FakeClient(); real = c._create; n = {"i": 0}
    def flaky(**kw):
        n["i"] += 1
        if n["i"] < 3: raise err
        return real(**kw)
    c.chat.completions.create = flaky
    assert "sugar" in llm.chat(c, "m", [{"role": "user", "content": "hi"}])
    assert n["i"] == 3
