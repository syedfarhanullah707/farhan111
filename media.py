"""Audio overview + video overview rendering (TTS, Pillow slides, ffmpeg)."""
import asyncio
import os
import re
import subprocess
import tempfile
import textwrap

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

EDGE_VOICES = {"A": "en-US-AriaNeural", "B": "en-US-GuyNeural"}
GROQ_VOICES = {"A": "hannah", "B": "troy"}
GROQ_TTS_MODEL = "canopylabs/orpheus-v1-english"


# ---------- TTS ----------

def split_text(text: str, limit: int = 190) -> list[str]:
    """Split on sentence boundaries into chunks of at most `limit` characters."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, cur = [], ""
    for s in sentences:
        while len(s) > limit:
            cut = s.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(s[:cut])
            s = s[cut:].strip()
        if len(cur) + len(s) + 1 <= limit:
            cur = f"{cur} {s}".strip()
        else:
            if cur:
                chunks.append(cur)
            cur = s
    if cur:
        chunks.append(cur)
    return chunks


def _edge_tts(text: str, voice: str) -> bytes:
    import edge_tts

    async def run():
        data = b""
        async for ch in edge_tts.Communicate(text, voice).stream():
            if ch["type"] == "audio":
                data += ch["data"]
        return data

    data = asyncio.run(run())
    if not data:
        raise RuntimeError("Edge TTS returned no audio")
    return data


def make_synth(provider: str, client=None):
    """Return synth(text, speaker) -> (bytes, extension). provider: edge | groq | auto."""
    def synth(text, speaker):
        if provider in ("edge", "auto"):
            try:
                return _edge_tts(text, EDGE_VOICES[speaker]), "mp3"
            except Exception as e:
                if provider == "edge" or client is None:
                    raise RuntimeError(f"Edge TTS failed: {e}")
        # groq (explicit, or auto fallback). Each chunk is wav; join via ffmpeg.
        parts = []
        with tempfile.TemporaryDirectory() as d:
            for i, chunk in enumerate(split_text(text, 190)):
                resp = client.audio.speech.create(
                    model=GROQ_TTS_MODEL, voice=GROQ_VOICES[speaker],
                    input=chunk, response_format="wav")
                p = os.path.join(d, f"{i}.wav")
                with open(p, "wb") as f:
                    f.write(resp.read())
                parts.append(p)
            out = os.path.join(d, "joined.wav")
            _concat_audio(parts, out, d)
            with open(out, "rb") as f:
                return f.read(), "wav"
    return synth


# ---------- ffmpeg helpers ----------

def _run(args):
    r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", *args],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr[-400:]}")


def _normalize(src: str, dst: str):
    _run(["-i", src, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", dst])


def _concat_audio(paths, out, workdir):
    norm = []
    for i, p in enumerate(paths):
        n = os.path.join(workdir, f"norm_{i}.wav")
        _normalize(p, n)
        norm.append(n)
    lst = os.path.join(workdir, "list.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{n}'\n" for n in norm)
    _run(["-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out])


def audio_duration(path: str) -> float:
    r = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", r.stderr)
    if not m:
        return 3.0
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


# ---------- audio overview ----------

def build_audio_overview(turns, synth, progress=None) -> bytes:
    """Synthesize each turn, add a short pause between speakers, return MP3 bytes."""
    with tempfile.TemporaryDirectory() as d:
        pause = os.path.join(d, "pause.wav")
        _run(["-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", "0.25",
              "-c:a", "pcm_s16le", pause])
        paths = []
        for i, t in enumerate(turns):
            data, ext = synth(t["text"], t["speaker"])
            p = os.path.join(d, f"t{i}.{ext}")
            with open(p, "wb") as f:
                f.write(data)
            paths += [p, pause]
            if progress:
                progress((i + 1) / len(turns))
        merged = os.path.join(d, "merged.wav")
        _concat_audio(paths, merged, d)
        mp3 = os.path.join(d, "out.mp3")
        _run(["-i", merged, "-c:a", "libmp3lame", "-q:a", "4", mp3])
        with open(mp3, "rb") as f:
            return f.read()


# ---------- video overview ----------

W, H = 1280, 720


def _font(size, bold=False):
    names = (["DejaVuSans-Bold.ttf"] if bold else ["DejaVuSans.ttf"])
    for base in ("/usr/share/fonts/truetype/dejavu/", ""):
        for n in names:
            try:
                return ImageFont.truetype(base + n, size)
            except OSError:
                pass
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def render_slide(title, bullets, idx, total, is_title=False) -> Image.Image:
    img = Image.new("RGB", (W, H), "#0f172a")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 18, H], fill="#4f46e5")
    if is_title:
        y = 220
        for line in textwrap.wrap(title, 26)[:3]:
            d.text((90, y), line, font=_font(64, True), fill="#ffffff")
            y += 84
        for line in textwrap.wrap(" ".join(bullets), 60)[:3]:
            d.text((90, y + 20), line, font=_font(30), fill="#94a3b8")
            y += 42
    else:
        ty = 70
        for line in textwrap.wrap(title, 40)[:2]:
            d.text((90, ty), line, font=_font(48, True), fill="#ffffff")
            ty += 62
        d.rectangle([90, ty + 8, 290, ty + 12], fill="#4f46e5")
        y = ty + 50
        for b in bullets[:5]:
            lines = textwrap.wrap(b, 62)[:2]
            d.ellipse([92, y + 14, 106, y + 28], fill="#818cf8")
            for ln in lines:
                d.text((125, y), ln, font=_font(34), fill="#e2e8f0")
                y += 46
            y += 18
    d.text((W - 150, H - 50), f"{idx}/{total}", font=_font(24), fill="#64748b")
    return img


def build_video_overview(slides, synth, progress=None) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        segs = []
        for i, s in enumerate(slides):
            img = os.path.join(d, f"s{i}.png")
            render_slide(s["title"], s["bullets"], i + 1, len(slides), i == 0).save(img)
            data, ext = synth(s["narration"], "B")
            aud = os.path.join(d, f"a{i}.{ext}")
            with open(aud, "wb") as f:
                f.write(data)
            dur = audio_duration(aud) + 0.6
            seg = os.path.join(d, f"seg{i}.mp4")
            _run(["-loop", "1", "-framerate", "24", "-i", img, "-i", aud,
                  "-t", f"{dur:.2f}", "-af", "apad,aresample=24000",
                  "-c:v", "libx264", "-preset", "veryfast", "-tune", "stillimage",
                  "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "1", seg])
            segs.append(seg)
            if progress:
                progress((i + 1) / len(slides))
        lst = os.path.join(d, "list.txt")
        with open(lst, "w") as f:
            f.writelines(f"file '{s}'\n" for s in segs)
        out = os.path.join(d, "out.mp4")
        _run(["-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
              "-movflags", "+faststart", out])
        with open(out, "rb") as f:
            return f.read()
