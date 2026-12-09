"""StudyLM - a NotebookLM-style study workspace on Streamlit + Groq."""
import hashlib
import os

import streamlit as st

import llm
import media
import sources as src

st.set_page_config(page_title="StudyLM", page_icon="📚", layout="wide")

ss = st.session_state
ss.setdefault("sources", [])
ss.setdefault("out", {})
ss.setdefault("chat", [])
ss.setdefault("ctx_cache", {})
ss.setdefault("seen_files", set())
ss.setdefault("card_i", 0)
ss.setdefault("card_flip", False)


# ---------------- helpers ----------------

def get_api_key() -> str | None:
    try:
        k = st.secrets.get("GROQ_API_KEY")
    except Exception:
        k = None
    return k or ss.get("key_input") or os.getenv("GROQ_API_KEY")


def add_source(name: str, text: str):
    ss.sources.append({"name": name, "text": text})
    ss.out = {}          # outputs belong to the old source set
    ss.chat = []


def ready(client_needed=True) -> bool:
    if not ss.sources:
        st.info("Add at least one source in the sidebar to get started.")
        return False
    if client_needed and not get_api_key():
        st.warning("Enter your Groq API key in the sidebar.")
        return False
    return True


def get_context(client, model, budget) -> str:
    full = llm.combine_sources(ss.sources)
    key = hashlib.md5(f"{full}|{model}|{budget}".encode()).hexdigest()
    if key not in ss.ctx_cache:
        ctx, condensed = llm.prepare_context(client, model, full, budget)
        ss.ctx_cache[key] = (ctx, condensed)
    ctx, condensed = ss.ctx_cache[key]
    if condensed:
        st.caption("Your sources are long, so they were condensed to fit Groq's limits.")
    return ctx


def run(label, fn):
    """Run a generation step with spinner + friendly errors. Returns result or None."""
    try:
        with st.spinner(label):
            return fn()
    except Exception as e:  # surface API / parsing problems without a stack trace
        st.error(f"Something went wrong: {e}")
        return None


# ---------------- sidebar ----------------

with st.sidebar:
    st.title("📚 StudyLM")
    st.caption("Notebook-style study tools powered by Groq")

    has_secret = False
    try:
        has_secret = bool(st.secrets.get("GROQ_API_KEY"))
    except Exception:
        pass
    if not has_secret and not os.getenv("GROQ_API_KEY"):
        st.text_input("Groq API key", type="password", key="key_input",
                      help="Free key at console.groq.com")

    model_choice = st.selectbox("Model", llm.DEFAULT_MODELS + ["Custom..."])
    model = (st.text_input("Custom model id") if model_choice == "Custom..."
             else model_choice)
    budget = st.slider("Max source size (characters)", 4000, 60000, 14000, 1000,
                       help="Free Groq plans have small per-minute token limits. "
                            "Longer sources are condensed automatically.")
    tts_provider = st.selectbox(
        "Voice engine (audio/video)",
        ["auto", "edge", "groq"],
        help="edge = free Microsoft voices. groq = Orpheus TTS (needs its terms "
             "accepted in the Groq console). auto = edge, then groq as fallback.")

    st.divider()
    st.subheader("Sources")
    files = st.file_uploader("Upload files", type=["pdf", "docx", "txt", "md"],
                             accept_multiple_files=True)
    for f in files or []:
        fid = (f.name, f.size)
        if fid in ss.seen_files:
            continue
        ss.seen_files.add(fid)
        try:
            add_source(f.name, src.from_upload(f.name, f.getvalue()))
        except Exception as e:
            st.error(str(e))

    with st.expander("Add a web page or YouTube video"):
        url = st.text_input("URL", key="url_in")
        if st.button("Add link") and url:
            try:
                with st.spinner("Fetching..."):
                    is_yt = bool(src.youtube_id(url)) and ("youtu" in url)
                    text = src.from_youtube(url) if is_yt else src.from_url(url)
                add_source(url, text)
                st.rerun()
            except Exception as e:
                st.error(str(e))

    with st.expander("Paste text"):
        pasted = st.text_area("Text", height=120, key="paste_in")
        if st.button("Add text") and pasted.strip():
            add_source("Pasted text", pasted.strip())
            st.rerun()

    for i, s in enumerate(list(ss.sources)):
        c1, c2 = st.columns([5, 1])
        c1.write(f"**{i + 1}.** {s['name'][:38]}  \n"
                 f"<small>{len(s['text']):,} chars</small>", unsafe_allow_html=True)
        if c2.button("✕", key=f"rm{i}"):
            ss.sources.pop(i)
            ss.out, ss.chat = {}, []
            st.rerun()

    if ss.sources and st.button("Clear everything"):
        ss.sources, ss.out, ss.chat, ss.seen_files = [], {}, [], set()
        st.rerun()


# ---------------- main ----------------

st.header("Your notebook")
tabs = st.tabs(["💬 Chat", "📖 Study guide", "📄 Briefing", "❓ FAQ", "📝 Quiz",
                "🗂 Flashcards", "🧠 Mind map", "🎧 Audio overview", "🎬 Video overview"])


def client_and_ctx():
    client = llm.get_client(get_api_key())
    return client, get_context(client, model, budget)


# ----- Chat -----
with tabs[0]:
    if ready():
        for m in ss.chat:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
        q = st.chat_input("Ask something about your sources")
        if q:
            with st.chat_message("user"):
                st.markdown(q)
            try:
                client, ctx = client_and_ctx()
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        ans = llm.answer_question(client, model, ctx, ss.chat, q)
                    st.markdown(ans)
                ss.chat += [{"role": "user", "content": q},
                            {"role": "assistant", "content": ans}]
            except Exception as e:
                st.error(f"Something went wrong: {e}")


# ----- Markdown docs (study guide / briefing / FAQ) -----
def doc_tab(tab, kind, label, filename):
    with tab:
        if not ready():
            return
        if st.button(f"Generate {label}", key=f"gen_{kind}"):
            def job():
                client, ctx = client_and_ctx()
                return llm.generate_text(client, model, kind, ctx)
            res = run(f"Writing your {label.lower()}...", job)
            if res:
                ss.out[kind] = res
        if kind in ss.out:
            st.markdown(ss.out[kind])
            st.download_button("Download (.md)", ss.out[kind], filename,
                               key=f"dl_{kind}")


doc_tab(tabs[1], "study_guide", "study guide", "study_guide.md")
doc_tab(tabs[2], "briefing", "briefing doc", "briefing.md")
doc_tab(tabs[3], "faq", "FAQ", "faq.md")


# ----- Quiz -----
with tabs[4]:
    if ready():
        n = st.slider("Questions", 3, 15, 8, key="quiz_n")
        if st.button("Generate quiz"):
            def job():
                client, ctx = client_and_ctx()
                return llm.clean_quiz(llm.generate_json(client, model, "quiz", ctx, n=n))
            res = run("Writing questions...", job)
            if res:
                ss.out["quiz"] = res
                ss.out["quiz_checked"] = False
                for k in [k for k in ss if str(k).startswith("qz_")]:
                    del ss[k]
        quiz = ss.out.get("quiz")
        if quiz:
            for i, q in enumerate(quiz):
                st.markdown(f"**{i + 1}. {q['question']}**")
                st.radio("Answer", q["options"], index=None, key=f"qz_{i}",
                         label_visibility="collapsed",
                         disabled=ss.out.get("quiz_checked", False))
            if st.button("Check answers"):
                ss.out["quiz_checked"] = True
                st.rerun()
            if ss.out.get("quiz_checked"):
                score = 0
                for i, q in enumerate(quiz):
                    right = q["options"][q["answer_index"]]
                    ok = ss.get(f"qz_{i}") == right
                    score += ok
                    (st.success if ok else st.error)(
                        f"Q{i + 1}: {'Correct' if ok else 'Incorrect'}. "
                        f"Answer: {right}. {q['explanation']}")
                st.subheader(f"Score: {score}/{len(quiz)}")


# ----- Flashcards -----
with tabs[5]:
    if ready():
        n = st.slider("Cards", 5, 30, 12, key="card_n")
        if st.button("Generate flashcards"):
            def job():
                client, ctx = client_and_ctx()
                return llm.clean_cards(llm.generate_json(client, model, "flashcards", ctx, n=n))
            res = run("Making cards...", job)
            if res:
                ss.out["cards"] = res
                ss.card_i, ss.card_flip = 0, False
        cards = ss.out.get("cards")
        if cards:
            i = ss.card_i % len(cards)
            card = cards[i]
            st.caption(f"Card {i + 1} of {len(cards)}")
            with st.container(border=True):
                st.markdown(f"### {card['back'] if ss.card_flip else card['front']}")
                st.caption("Answer" if ss.card_flip else "Question")
            c1, c2, c3 = st.columns(3)
            if c1.button("◀ Previous"):
                ss.card_i, ss.card_flip = i - 1, False
                st.rerun()
            if c2.button("Flip"):
                ss.card_flip = not ss.card_flip
                st.rerun()
            if c3.button("Next ▶"):
                ss.card_i, ss.card_flip = i + 1, False
                st.rerun()


# ----- Mind map -----
with tabs[6]:
    if ready():
        if st.button("Generate mind map"):
            def job():
                client, ctx = client_and_ctx()
                return llm.generate_json(client, model, "mindmap", ctx)
            res = run("Mapping ideas...", job)
            if res:
                ss.out["mindmap"] = res
        tree = ss.out.get("mindmap")
        if tree:
            st.graphviz_chart(llm.mindmap_to_dot(tree), use_container_width=True)
            md = llm.mindmap_to_markdown(tree)
            with st.expander("Outline version"):
                st.markdown(md)
            st.download_button("Download outline (.md)", md, "mindmap.md")


# ----- Audio overview -----
with tabs[7]:
    if ready():
        c1, c2 = st.columns(2)
        style = c1.selectbox("Style", ["Deep dive", "Quick brief", "Debate", "Beginner-friendly"])
        turns_n = c2.slider("Length (turns)", 6, 24, 12)
        if st.button("Generate audio overview"):
            def job():
                client, ctx = client_and_ctx()
                turns = llm.clean_turns(llm.generate_json(
                    client, model, "audio", ctx, style=style, n=turns_n))
                bar = st.progress(0.0, text="Recording voices...")
                synth = media.make_synth(tts_provider, client)
                mp3 = media.build_audio_overview(turns, synth, lambda p: bar.progress(p))
                bar.empty()
                return {"turns": turns, "mp3": mp3}
            res = run("Writing the script...", job)
            if res:
                ss.out["audio"] = res
        a = ss.out.get("audio")
        if a:
            st.audio(a["mp3"], format="audio/mp3")
            st.download_button("Download MP3", a["mp3"], "audio_overview.mp3", "audio/mpeg")
            with st.expander("Transcript"):
                for t in a["turns"]:
                    st.markdown(f"**{'Host A' if t['speaker'] == 'A' else 'Host B'}:** {t['text']}")


# ----- Video overview -----
with tabs[8]:
    if ready():
        n = st.slider("Slides", 4, 10, 6, key="vid_n")
        st.caption("Takes a minute or two: slides are rendered and narrated one by one.")
        if st.button("Generate video overview"):
            def job():
                client, ctx = client_and_ctx()
                slides = llm.clean_slides(llm.generate_json(client, model, "video", ctx, n=n))
                bar = st.progress(0.0, text="Rendering video...")
                synth = media.make_synth(tts_provider, client)
                mp4 = media.build_video_overview(slides, synth, lambda p: bar.progress(p))
                bar.empty()
                return {"slides": slides, "mp4": mp4}
            res = run("Designing slides...", job)
            if res:
                ss.out["video"] = res
        v = ss.out.get("video")
        if v:
            st.video(v["mp4"])
            st.download_button("Download MP4", v["mp4"], "video_overview.mp4", "video/mp4")
            with st.expander("Slide narration"):
                for i, s in enumerate(v["slides"], 1):
                    st.markdown(f"**{i}. {s['title']}**  \n{s['narration']}")
