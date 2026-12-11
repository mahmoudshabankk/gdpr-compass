"""GDPR Compass - Gradio interface.

Run:  python app.py      then open http://127.0.0.1:7860
"""
import html
import re

import gradio as gr

from src import config, index, ingest
from src.generator import CITE_GROUP
from src.pipeline import RAGPipeline

# First run: build chunks and the vector index automatically.
if not config.CHUNKS_PATH.exists():
    ingest.main()
if not (config.CHROMA_DIR / "chroma.sqlite3").exists():
    index.build()

MODE_LABELS = {
    "Hybrid + rerank (RAG, default)": "hybrid_rerank",
    "Hybrid BM25 + dense (RAG)": "hybrid",
    "Dense only (RAG)": "dense",
    "BM25 only (RAG)": "bm25",
    "No retrieval (Gemini alone)": "no_rag",
}

EXAMPLES = [
    "How quickly must a company notify the supervisory authority after a personal data breach?",
    "We are a startup with 40 employees. Do we have to keep records of our processing activities?",
    "Can a website use a pre-ticked checkbox to obtain consent?",
    "Kişisel veri ihlali denetim makamına kaç saat içinde bildirilmelidir?",
    "ما هو الحد الأقصى للغرامات الإدارية بموجب اللائحة؟",
    "What is the corporate income tax rate in Ireland?",
]

pipe = RAGPipeline()


def render_answer(r: dict) -> str:
    if r["abstained"]:
        return "**The retrieved GDPR passages do not answer this question.** The assistant declined to guess."
    refs = {i: h.chunk["ref"] for i, h in enumerate(r["hits"], 1)}

    def label(m):
        nums = [int(n) for n in re.findall(r"\d+", m.group(1))]
        return "**[" + "; ".join(f"S{n} · {refs.get(n, '?')}" for n in nums) + "]**"

    md = CITE_GROUP.sub(label, r["answer"])
    f = r.get("faithfulness")
    if f:
        ok = f.get("faithful")
        badge = "✅ Supported by the sources" if ok == 1 else "⚠️ Possible hallucination"
        md += f"\n\n---\n**Faithfulness check (LLM judge):** {badge}. {f.get('reason', '')}"
        if f.get("unsupported_claims"):
            md += "\n\nUnsupported: " + "; ".join(map(str, f["unsupported_claims"]))
    if r.get("invalid_citations"):
        md += f"\n\n⚠️ Cites sources that were not retrieved: {r['invalid_citations']}"
    return md


def render_sources(r: dict) -> str:
    if not r["hits"]:
        return "_No retrieval in this mode: the answer comes from the model's own memory and cannot be checked against the text._"
    cards = []
    for i, h in enumerate(r["hits"], 1):
        c = h.chunk
        cited = " cited" if i in r["citations"] else ""
        ranks = ", ".join(f"{k}#{v}" for k, v in h.ranks.items())
        cards.append(
            f"<div class='src{cited}'><b>[S{i}] {html.escape(c['ref'])}</b>"
            f"{' — ' + html.escape(c['title'].split(' - ', 1)[-1]) if c['type'] == 'article' else ''}"
            f"<br><small>{html.escape(c['chapter'])} · score {h.score:.3f} · {ranks}"
            f"{' · <b>used in answer</b>' if cited else ''}</small>"
            f"<p>{html.escape(c['text'])}</p></div>")
    return "\n".join(cards)


def render_metrics(r: dict) -> str:
    t, u = r["timing"], r["usage"]
    rows = [("Retrieval", t.get("retrieval_total_s")), ("  BM25", t.get("bm25_s")), ("  Dense (E5 + Chroma)", t.get("dense_s")),
            ("  Rerank", t.get("rerank_s")), ("Gemini generation", t.get("llm_s")), ("Faithfulness check", t.get("verify_s")),
            ("Total", t.get("total_s"))]
    md = "| Step | Seconds |\n|---|---|\n" + "\n".join(f"| {k} | {v:.2f} |" for k, v in rows if v is not None)
    if u:
        md += (f"\n\n**Tokens:** {u['tokens_in']} in / {u['tokens_out']} out · "
               f"**Cost:** ${u['cost_usd']:.5f} (at paid-tier list price; $0 on the free tier)")
    md += f"\n\n<small>Question: {html.escape(r['question'][:70])} · method: {r['mode']}</small>"
    return md


def ask(question, mode_label, verify):
    if not question or not question.strip():
        return "Please type a question.", "", ""
    r = pipe.ask(question.strip(), MODE_LABELS[mode_label], verify)
    return render_answer(r), render_sources(r), render_metrics(r)


CSS = """
.src {border:1px solid #d0d7de; border-radius:8px; padding:10px 12px; margin-bottom:8px;}
.src.cited {border-left:5px solid #1f883d;}
.src p {margin:6px 0 0 0; font-size:0.92em;}
"""

with gr.Blocks(title="GDPR Compass") as demo:
    gr.Markdown("# GDPR Compass\nAsk a question about the EU General Data Protection Regulation (EU) 2016/679. "
                "Answers are generated only from retrieved passages of the official text, with the source passages shown. "
                "Not legal advice.")
    if pipe.llm is None:
        gr.Markdown(f"⚠️ **{pipe.llm_error}** Retrieval still works; answers need the key.")
    with gr.Row():
        with gr.Column(scale=3):
            q = gr.Textbox(label="Your question (English, Türkçe, العربية...)", lines=2, elem_id="question")
            with gr.Row():
                mode = gr.Dropdown(list(MODE_LABELS), value=list(MODE_LABELS)[0], label="Method", elem_id="mode")
                verify = gr.Checkbox(value=True, label="Check faithfulness (hallucination check)")
            btn = gr.Button("Ask", variant="primary", elem_id="ask")
            answer = gr.Markdown(elem_id="answer")
            metrics = gr.Markdown(elem_id="metrics")
            gr.Examples(EXAMPLES, inputs=q)
        with gr.Column(scale=2):
            gr.Markdown("### Source passages")
            sources = gr.HTML(elem_id="sources")
    btn.click(ask, [q, mode, verify], [answer, sources, metrics])
    q.submit(ask, [q, mode, verify], [answer, sources, metrics])

if __name__ == "__main__":
    demo.launch(css=CSS)
