"""Groq LLM helpers: prompts, JSON parsing, context preparation."""
import json
import re
import time

import groq
from groq import Groq

DEFAULT_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
]

GROUNDING = (
    "You are a careful study assistant. Use ONLY the provided sources. "
    "If something is not in the sources, say so instead of guessing."
)


def get_client(api_key: str) -> Groq:
    return Groq(api_key=api_key)


def _retry_after(err) -> float | None:
    try:
        v = err.response.headers.get("retry-after")
        return float(v) if v else None
    except Exception:
        return None


def chat(client, model, messages, json_mode=False, max_tokens=2048,
         temperature=0.4, retries=4) -> str:
    kwargs = dict(model=model, messages=messages, temperature=temperature,
                  max_tokens=max_tokens)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(**kwargs)
            return r.choices[0].message.content or ""
        except groq.RateLimitError as e:
            if attempt == retries - 1:
                raise
            time.sleep(min(_retry_after(e) or 4 * (attempt + 1), 30))
        except groq.BadRequestError:
            # JSON mode can fail validation; retry once in plain mode.
            if json_mode and "response_format" in kwargs:
                kwargs.pop("response_format")
                continue
            raise
    return ""


def parse_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if s == -1 or e == -1:
            raise ValueError("The model did not return JSON. Try again.")
        return json.loads(text[s:e + 1])


# ---------- context preparation ----------

def combine_sources(sources: list[dict]) -> str:
    return "\n\n".join(
        f"[Source {i}: {s['name']}]\n{s['text']}" for i, s in enumerate(sources, 1)
    )


def prepare_context(client, model, text: str, budget: int) -> tuple[str, bool]:
    """Return (context, was_condensed). Long text is summarised chunk by chunk."""
    if len(text) <= budget:
        return text, False
    n_chunks = min(8, -(-len(text) // budget))
    size = -(-len(text) // n_chunks)
    per = max(budget // n_chunks, 800)
    parts = []
    for i in range(n_chunks):
        chunk = text[i * size:(i + 1) * size][:budget]
        out = chat(client, model, [
            {"role": "system", "content": GROUNDING},
            {"role": "user", "content": (
                f"Condense this part of a longer document into dense notes of at most "
                f"{per // 5} words. Keep key facts, names, numbers, definitions and "
                f"structure. Keep any [Source N: ...] labels.\n\n{chunk}")},
        ], max_tokens=1200, temperature=0.2)
        parts.append(out.strip())
    return "\n\n".join(parts)[:budget], True


# ---------- prompts ----------

TEXT_PROMPTS = {
    "study_guide": (
        "Create a STUDY GUIDE in Markdown with these sections: Overview, Key Concepts "
        "(term: clear definition), Important Details, Common Mistakes, Short-Answer "
        "Practice Questions (5) with an answer key, and a Glossary."),
    "briefing": (
        "Create a BRIEFING DOCUMENT in Markdown: Executive Summary (3-4 sentences), "
        "Key Findings (bullets), Supporting Details by theme, Implications / "
        "Recommendations, and Open Questions."),
    "faq": (
        "Create an FAQ in Markdown with 10-12 questions a newcomer would ask, ordered "
        "from basic to advanced. Format each as '### Q: ...' followed by a concise answer."),
}

JSON_PROMPTS = {
    "quiz": (
        'Create {n} multiple-choice questions testing understanding of the sources. '
        'Return ONLY JSON: {{"questions":[{{"question":"...","options":["A","B","C","D"],'
        '"answer_index":0,"explanation":"why it is correct"}}]}}. '
        'Exactly 4 options each; vary the correct position; no "all of the above".'),
    "flashcards": (
        'Create {n} flashcards. Return ONLY JSON: '
        '{{"cards":[{{"front":"term or question","back":"concise answer"}}]}}.'),
    "mindmap": (
        'Create a hierarchical mind map. Return ONLY JSON: '
        '{{"title":"central topic","children":[{{"title":"branch","children":'
        '[{{"title":"leaf","children":[]}}]}}]}}. 4-7 main branches, max depth 3, '
        'titles under 8 words.'),
    "audio": (
        'Write a podcast-style conversation between two hosts, "A" (curious, asks '
        'questions) and "B" (expert, explains with examples and analogies). Style: '
        '{style}. About {n} turns. Natural spoken language, no stage directions, '
        'no markdown, each turn under 60 words. Open with a hook and end with a '
        'takeaway. Return ONLY JSON: {{"turns":[{{"speaker":"A","text":"..."}}]}}.'),
    "video": (
        'Create a narrated slide presentation with {n} slides (first = title slide, '
        'last = summary). Return ONLY JSON: {{"slides":[{{"title":"short title",'
        '"bullets":["max 4 bullets, each under 12 words"],"narration":'
        '"2-3 spoken sentences explaining the slide"}}]}}.'),
}


def generate_text(client, model, kind, context, max_tokens=2500) -> str:
    return chat(client, model, [
        {"role": "system", "content": GROUNDING},
        {"role": "user", "content": f"{TEXT_PROMPTS[kind]}\n\nSOURCES:\n{context}"},
    ], max_tokens=max_tokens)


def generate_json(client, model, kind, context, max_tokens=3000, **fmt) -> dict:
    prompt = JSON_PROMPTS[kind].format(**fmt) if fmt else JSON_PROMPTS[kind]
    raw = chat(client, model, [
        {"role": "system", "content": GROUNDING + " Output valid JSON only."},
        {"role": "user", "content": f"{prompt}\n\nSOURCES:\n{context}"},
    ], json_mode=True, max_tokens=max_tokens)
    return parse_json(raw)


def answer_question(client, model, context, history, question) -> str:
    msgs = [{"role": "system", "content": (
        GROUNDING + " Cite sources like [Source 1] after the claims they support. "
        "Be concise.\n\nSOURCES:\n" + context)}]
    msgs += history[-6:]
    msgs.append({"role": "user", "content": question})
    return chat(client, model, msgs, max_tokens=1200)


# ---------- validation / conversion ----------

def clean_quiz(data: dict) -> list[dict]:
    out = []
    for q in data.get("questions", []):
        opts = [str(o) for o in q.get("options", [])][:4]
        try:
            ai = int(q.get("answer_index", 0))
        except (TypeError, ValueError):
            continue
        if q.get("question") and len(opts) >= 2 and 0 <= ai < len(opts):
            out.append({"question": str(q["question"]), "options": opts,
                        "answer_index": ai,
                        "explanation": str(q.get("explanation", ""))})
    if not out:
        raise ValueError("Could not build a quiz from the model output. Try again.")
    return out


def clean_cards(data: dict) -> list[dict]:
    cards = [{"front": str(c["front"]), "back": str(c["back"])}
             for c in data.get("cards", []) if c.get("front") and c.get("back")]
    if not cards:
        raise ValueError("No flashcards returned. Try again.")
    return cards


def clean_turns(data: dict) -> list[dict]:
    turns = [{"speaker": "B" if str(t.get("speaker", "A")).upper().startswith("B") else "A",
              "text": str(t["text"]).strip()}
             for t in data.get("turns", []) if t.get("text")]
    if not turns:
        raise ValueError("No script returned. Try again.")
    return turns


def clean_slides(data: dict) -> list[dict]:
    slides = []
    for s in data.get("slides", []):
        if not s.get("title"):
            continue
        bullets = [str(b) for b in s.get("bullets", [])][:5]
        narr = str(s.get("narration") or " ".join(bullets) or s["title"])
        slides.append({"title": str(s["title"]), "bullets": bullets, "narration": narr})
    if not slides:
        raise ValueError("No slides returned. Try again.")
    return slides


def mindmap_to_dot(tree: dict) -> str:
    colors = ["#4f46e5", "#0891b2", "#16a34a", "#d97706", "#db2777"]
    lines = ['digraph G {', 'rankdir=LR;', 'bgcolor="transparent";',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", '
             'fontcolor="white", color="transparent"];', 'edge [color="#94a3b8"];']
    counter = [0]

    def esc(s):
        return str(s).replace("\\", "\\\\").replace('"', '\\"')[:80]

    def walk(node, parent, depth, branch):
        counter[0] += 1
        nid = f"n{counter[0]}"
        color = "#1e293b" if depth == 0 else colors[branch % len(colors)]
        lines.append(f'{nid} [label="{esc(node.get("title", "?"))}", fillcolor="{color}"];')
        if parent:
            lines.append(f"{parent} -> {nid};")
        for i, ch in enumerate(node.get("children") or []):
            if isinstance(ch, dict):
                walk(ch, nid, depth + 1, i if depth == 0 else branch)

    walk(tree, None, 0, 0)
    lines.append("}")
    return "\n".join(lines)


def mindmap_to_markdown(node: dict, depth=0) -> str:
    line = ("#" * (depth + 1) + " " if depth < 2 else "  " * (depth - 2) + "- ") + str(node.get("title", ""))
    kids = [mindmap_to_markdown(c, depth + 1) for c in node.get("children") or [] if isinstance(c, dict)]
    return "\n".join([line] + kids)
