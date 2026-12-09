"""Turn uploads, URLs and YouTube links into plain text."""
import io
import re


def from_upload(name: str, data: bytes) -> str:
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if ext == "pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        text = "\n\n".join((p.extract_text() or "") for p in reader.pages)
    elif ext == "docx":
        import docx
        d = docx.Document(io.BytesIO(data))
        text = "\n".join(p.text for p in d.paragraphs)
        for t in d.tables:
            for row in t.rows:
                text += "\n" + " | ".join(c.text for c in row.cells)
    elif ext in ("txt", "md", "csv"):
        text = data.decode("utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type: .{ext}")
    text = text.strip()
    if not text:
        raise ValueError(f"No readable text found in {name} (scanned PDFs need OCR).")
    return text


def from_url(url: str) -> str:
    import trafilatura
    html = trafilatura.fetch_url(url)
    if not html:
        raise ValueError("Could not download that page.")
    text = trafilatura.extract(html, include_comments=False, include_tables=True)
    if not text:
        raise ValueError("Could not extract readable text from that page.")
    return text


def youtube_id(url: str) -> str | None:
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def from_youtube(url: str) -> str:
    vid = youtube_id(url)
    if not vid:
        raise ValueError("That does not look like a YouTube link.")
    from youtube_transcript_api import YouTubeTranscriptApi
    try:
        snippets = YouTubeTranscriptApi().fetch(vid)
        text = " ".join(s.text for s in snippets)
    except Exception as e:
        raise ValueError(
            "Could not fetch the transcript (no captions, or YouTube is blocking "
            f"this server). Paste the transcript as text instead. ({type(e).__name__})")
    return text
