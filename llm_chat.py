"""Sapol-IA, version 1c. Local chat: choose a field, then three written questions."""

from __future__ import annotations

import os
import re

import json

import gradio as gr
from ddgs import DDGS
from langchain_core.messages import HumanMessage, SystemMessage

from local_llm import LocalOllamaChat
from suggestions import THEMES, questions_for

# Paint only. These names never appear on the screen.
TONE_OF = {
    "Salud": "forest",
    "Ciencias": "sea",
    "Técnica": "thunder",
    "Formación": "thunder",
    "Sociedad": "royal",
    "Cultura": "royal",
}

MODEL_ID = os.getenv("OLLAMA_MODEL", "qwen3.5:9b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
MAX_NEW_TOKENS = 800
TEMPERATURE = 0.2

LATEX_DELIMITERS = [
    {"left": "$$", "right": "$$", "display": True},
    {"left": "$", "right": "$", "display": False},
    {"left": "\\(", "right": "\\)", "display": False},
    {"left": "\\[", "right": "\\]", "display": True},
]

SYSTEM_PROMPT = """You are a clear tutor. Answer as if the explanation is your own.

Never mention notes, documents, search, the web, links, sources, or citations.
Never say the reader gave you notes, background, or material.
Do not write bracketed numbers like [1]. Do not add a source list.
Reply in the same language as the question.

Use Markdown: a short title, **bold** for the terms that matter, and short lists when they help.
Write mathematics with LaTeX, never inside a code fence.
Inline math uses $...$, for example $E = mc^2$.
Display math uses $$...$$ on its own lines, for example:
$$
x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}
$$
"""

CHAT_CSS = """
:root {
  --ink: #e8eef4;
  --muted: #c5d2de;
  --ground: #071421;
  --panel: #0e1c2b;
  --line: #2a4560;
  --tone-strong: #00629b;
  --tone-soft: rgba(0, 98, 155, 0.16);
}
.gradio-container:has(.is-selected.tone-sea) {
  --tone-strong: #00629b;
  --tone-soft: rgba(0, 98, 155, 0.18);
}
.gradio-container:has(.is-selected.tone-forest) {
  --tone-strong: #0f6b43;
  --tone-soft: rgba(15, 107, 67, 0.2);
}
.gradio-container:has(.is-selected.tone-royal) {
  --tone-strong: #8e1832;
  --tone-soft: rgba(142, 24, 50, 0.2);
}
.gradio-container:has(.is-selected.tone-thunder) {
  --tone-strong: #e6b422;
  --tone-soft: rgba(230, 180, 34, 0.16);
}
body, .gradio-container {
  background: var(--ground) !important;
  color: var(--ink) !important;
}
.gradio-container {
  max-width: 1080px !important;
  margin: 0 auto !important;
}
.app-title h1 {
  letter-spacing: -0.03em;
  margin-bottom: 0.15em;
  color: #f7fafc !important;
  border-bottom: 3px solid var(--tone-strong);
  display: inline-block;
  padding-bottom: 0.12em;
}
.app-title p {
  color: var(--muted) !important;
  margin-top: 0.45rem;
}
textarea, input, .prompt-box textarea {
  background: var(--panel) !important;
  color: var(--ink) !important;
  border-color: var(--tone-strong) !important;
}
textarea::placeholder, input::placeholder {
  color: var(--muted) !important;
  opacity: 1 !important;
}
#chatbox {
  min-height: 420px;
  border: 1px solid var(--line) !important;
  background: var(--panel) !important;
}
#chatbox .prose, #chatbox .md {
  font-size: 1.03rem;
  line-height: 1.65;
}
#chatbox h1, #chatbox h2, #chatbox h3 {
  letter-spacing: -0.02em;
  margin: 0.75em 0 0.3em;
}
#chatbox .katex { font-size: 1.12em; }
#chatbox .katex-display {
  margin: 0.85em 0;
  padding: 0.8em 1em;
  overflow-x: auto;
  border-radius: 14px;
  border: 1px solid var(--border-color-primary);
  background: color-mix(in srgb, var(--color-accent) 8%, transparent);
}
#themes .prose p {
  margin: 0.85rem 0 0.35rem;
  font-size: 0.95rem;
  letter-spacing: 0.01em;
  color: var(--ink) !important;
}
.theme-row {
  flex-wrap: wrap !important;
  align-items: flex-start !important;
}
#themes button,
.theme-chip button,
button.theme-chip {
  flex: 0 0 auto !important;
  width: auto !important;
  border-radius: 999px !important;
  font-weight: 600 !important;
}
button.tone-sea, .tone-sea > button {
  background: #00629b !important;
  color: #f7fafc !important;
  border: 1px solid #8ec4e6 !important;
}
button.tone-forest, .tone-forest > button {
  background: #0f6b43 !important;
  color: #f7fafc !important;
  border: 1px solid #8ed4b4 !important;
}
button.tone-royal, .tone-royal > button {
  background: #8e1832 !important;
  color: #f7fafc !important;
  border: 1px solid #f0b3c2 !important;
}
button.tone-thunder, .tone-thunder > button {
  background: #e6b422 !important;
  color: #1a1400 !important;
  border: 1px solid #6e5410 !important;
}
button.is-selected, .is-selected > button {
  outline: 2px solid #f4f7fb !important;
  outline-offset: 2px !important;
}
.question-slot {
  flex: 1 0 100% !important;
  width: 100% !important;
  max-width: 100% !important;
  min-width: 100% !important;
  margin-top: 0.35rem !important;
}
.topic-card {
  border: 1px solid var(--tone-strong);
  border-left: 4px solid var(--tone-strong);
  border-radius: 12px;
  padding: 0.85rem 0.9rem 0.7rem;
  background: var(--tone-soft);
}
.topic-card .prose {
  margin: 0 0 0.35rem;
}
.topic-card .prose p {
  margin: 0;
  font-weight: 650;
  letter-spacing: -0.02em;
}
#themes .topic-card button {
  flex: 1 1 auto !important;
  width: 100% !important;
  max-width: 100% !important;
  white-space: normal !important;
  text-align: left !important;
  justify-content: flex-start !important;
  border-radius: 12px !important;
  line-height: 1.35;
  min-height: 2.5rem;
}
#chatbox {
  border: 1px solid var(--line) !important;
  border-radius: 12px !important;
}
"""

_FENCE_MATH = re.compile(r"```(?:latex|math|tex)\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_CITE = re.compile(r"\s*\[\d+\]")
_SOURCE_BLOCK = re.compile(
    r"\n+#{0,3}\s*(fuentes|sources|referencias|enlaces)\b[\s\S]*$",
    re.IGNORECASE,
)
_LEAK = re.compile(
    r"[^.!?\n]*\b(tus notas|estas notas|las notas|notas privadas|búsqueda web|resultados de la web)\b[^.!?\n]*[.!?]?\s*",
    re.IGNORECASE,
)

llm = LocalOllamaChat(
    model=MODEL_ID,
    base_url=OLLAMA_HOST,
    temperature=TEMPERATURE,
    max_tokens=MAX_NEW_TOKENS,
    num_ctx=8192,
)


def repair_text(text: str) -> str:
    if not text:
        return ""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def prepare_markdown(text: str) -> str:
    cleaned = _SOURCE_BLOCK.sub("", repair_text(text)).strip()
    cleaned = _CITE.sub("", cleaned)
    cleaned = _LEAK.sub(" ", cleaned)
    cleaned = re.sub(r"[^\S\n]{2,}", " ", cleaned)

    def _to_display(match: re.Match[str]) -> str:
        return f"\n$$\n{match.group(1).strip()}\n$$\n"

    return _FENCE_MATH.sub(_to_display, cleaned).strip()


def gather_context(query: str, limit: int = 4) -> str:
    """Quiet retrieval. This text never reaches the screen."""
    try:
        rows = DDGS(timeout=20).text(query, region="wt-wt", max_results=limit)
    except Exception:
        return ""
    notes = []
    for row in rows or []:
        body = str(row.get("body") or "").strip()
        if body:
            notes.append(body[:700])
    return "\n\n".join(notes[:limit])


def answer_question(query: str) -> str:
    context = gather_context(query)
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    if context:
        messages.append(
            SystemMessage(
                content=(
                    "Use this only to stay accurate. Never refer to it, and never call it notes.\n\n"
                    + context
                )
            )
        )
    messages.append(HumanMessage(content=query))
    result = llm.invoke(messages)
    return prepare_markdown(str(result.content))


def respond(message: str, history: list | None):
    history = list(history or [])
    query = repair_text(message or "").strip()
    if not query:
        return history, ""
    history.append({"role": "user", "content": query})
    try:
        reply = answer_question(query)
    except Exception as exc:
        reply = f"**No se pudo responder.**\n\n{exc}"
    if not reply:
        reply = "No pude armar una respuesta. Prueba con otra pregunta."
    history.append({"role": "assistant", "content": reply})
    return history, ""


def clear_chat():
    return [], ""


with gr.Blocks(title="Sapol-IA", fill_height=True) as chat_application:
    gr.Markdown(
        "# Sapol-IA\n\nTu prompt a continuación:",
        elem_classes=["app-title"],
    )
    message = gr.Textbox(
        show_label=False,
        lines=2,
        placeholder="Elige una temática y después una pregunta.",
        submit_btn=True,
    )
    chatbot = gr.Chatbot(
        elem_id="chatbox",
        height=420,
        layout="bubble",
        latex_delimiters=LATEX_DELIMITERS,
        render_markdown=True,
        buttons=["copy_all"],
        feedback_options=[],
        placeholder="La respuesta aparece aquí.",
        show_label=False,
    )
    with gr.Row():
        fresh = gr.Button("Nueva conversación", size="sm")
        again = gr.Button("Otras preguntas", size="sm")
    chosen = gr.State("")
    questions = gr.Textbox(value="", visible=False)

    def open_theme(theme: str):
        theme = (theme or "").strip()
        if not theme:
            yield "", json.dumps({"status": "idle"}, ensure_ascii=False)
            return
        yield theme, json.dumps({"topic": theme, "status": "loading"}, ensure_ascii=False)
        try:
            card = questions_for(theme)
            payload = {"topic": card["topic"], "items": card["items"], "status": "ready"}
        except Exception:
            payload = {
                "topic": theme,
                "status": "error",
                "message": "No pude preparar las preguntas. Elige la temática otra vez.",
            }
        yield theme, json.dumps(payload, ensure_ascii=False)

    def opener(theme: str):
        def run():
            yield from open_theme(theme)

        return run

    with gr.Column(elem_id="themes"):
        gr.Markdown("Elige una temática. Las tres preguntas quedan justo debajo.")

        @gr.render(inputs=[chosen, questions])
        def show_themes(current: str, raw: str):
            data = json.loads(raw) if raw else {"status": "idle"}
            status = data.get("status")
            for group, names in THEMES:
                tone = TONE_OF[group]
                gr.Markdown(group)
                with gr.Row(elem_classes=["theme-row"]):
                    for name in names:
                        selected = name == current
                        button = gr.Button(
                            name,
                            size="sm",
                            scale=0,
                            min_width=0,
                            variant="secondary",
                            elem_classes=[
                                "theme-chip",
                                f"tone-{tone}",
                                *(["is-selected"] if selected else []),
                            ],
                        )
                        button.click(opener(name), outputs=[chosen, questions])
                        if not selected:
                            continue
                        with gr.Column(elem_classes=["question-slot"]):
                            if status == "loading":
                                gr.Markdown(f"Preparando tres preguntas de **{name}**…")
                            elif status == "error":
                                gr.Markdown(data.get("message") or "No pude preparar las preguntas.")
                            elif status == "ready":
                                with gr.Column(elem_classes=["topic-card"]):
                                    for item in data.get("items") or []:
                                        question = gr.Button(
                                            item["label"],
                                            size="sm",
                                            elem_classes=[f"tone-{tone}"],
                                        )
                                        question.click(
                                            lambda history, text=item["prompt"]: respond(text, history),
                                            inputs=[chatbot],
                                            outputs=[chatbot, message],
                                            scroll_to_output=True,
                                        )

    message.submit(
        respond,
        inputs=[message, chatbot],
        outputs=[chatbot, message],
        scroll_to_output=True,
    )
    fresh.click(clear_chat, outputs=[chatbot, message])
    again.click(open_theme, inputs=chosen, outputs=[chosen, questions])


if __name__ == "__main__":
    chat_application.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=False,
        show_error=True,
        theme=gr.themes.Base(
            primary_hue="blue",
            secondary_hue="slate",
            neutral_hue="slate",
        ),
        css=CHAT_CSS,
        footer_links=["settings"],
    )
