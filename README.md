# StudyLM — NotebookLM-style study app (Streamlit + Groq)

Upload PDFs / DOCX / TXT, paste a web link, YouTube link or text, then generate:

| Feature | How it works |
|---|---|
| Chat with sources | Groq LLM, answers only from your sources with `[Source N]` citations |
| Study guide, Briefing doc, FAQ | Prompted Markdown, downloadable |
| Quiz | JSON from the LLM, interactive scoring with explanations |
| Flashcards | Flip / next / previous |
| Mind map | JSON tree rendered as a Graphviz chart + Markdown outline |
| Audio overview | LLM writes a two-host script, TTS voices them, ffmpeg joins to MP3 |
| Video overview | LLM writes slides + narration, Pillow draws slides, TTS narrates, ffmpeg makes MP4 |

## Run locally
```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # add your Groq key
streamlit run app.py
```
(Or skip the secrets file and paste the key in the sidebar.)

## Deploy
1. Push this folder to a GitHub repo.
2. On https://share.streamlit.io choose **New app**, pick the repo, main file `app.py`.
3. **Advanced settings → Secrets**: `GROQ_API_KEY = "gsk_..."`
4. Deploy. `packages.txt` installs a font; ffmpeg comes bundled via `imageio-ffmpeg`.

## Notes and limits
- Free Groq plans have small tokens-per-minute limits. Long sources are condensed automatically; if you see rate-limit waits, use a smaller "Max source size" or the `llama-3.1-8b-instant` model.
- Voices: `edge` (free Microsoft voices) is the default. `groq` uses Orpheus TTS and needs its terms accepted in the Groq console. `auto` tries edge, then groq.
- YouTube transcripts often fail from cloud servers (YouTube blocks them). Paste the transcript as text if so.
- Scanned (image-only) PDFs have no text and are not supported (no OCR).
- Run tests: `pip install pytest && pytest tests -q`
