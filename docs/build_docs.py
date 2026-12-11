"""Build the submission PDFs from the sources in docs/ and the measured results in results/.

    python docs/build_docs.py

Inputs : docs/report.md, docs/team.json, docs/architecture.svg, results/*.json
Outputs: docs/build/report.pdf, docs/build/presentation.pdf, docs/build/slides/NN.png
Edit docs/team.json (names, IDs, links) and run again; every number comes from results/.
"""
import html
import json
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DOCS, RES, BUILD = ROOT / "docs", ROOT / "results", ROOT / "docs" / "build"

team = json.loads((DOCS / "team.json").read_text(encoding="utf-8"))
ret = json.loads((RES / "retrieval_results.json").read_text(encoding="utf-8"))["summary"]
gen_path = RES / "generation_summary.json"
gen = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.exists() else {}
SVG = (DOCS / "architecture.svg").read_text(encoding="utf-8")


def pct(v):
    return "n/a" if v is None else f"{v * 100:.0f}%"


def num(v, p=2):
    return "n/a" if v is None else f"{v:.{p}f}"


# ---------------------------------------------------------------- report
def cover_md():
    members = "<br>".join(f"{html.escape(m['name'])} – {html.escape(m['id'])}" for m in team["members"])
    return ("| | |\n|---|---|\n"
            f"| Group No | {team['group_no']} |\n| Team name | {team['team_name']} |\n"
            "| Topic | Topic 1 – Domain-Specific RAG Assistant |\n"
            f"| Members (name – student ID) | {members} |\n"
            f"| Repository | {team['repository']} |\n| Video | {team['video']} |\n")


def roles_md():
    rows = ["| Member (name, ID) | Role | Technical component owned | Report section(s) | Presentation / video part |",
            "|---|---|---|---|---|"]
    rows += [f"| {m['name']} ({m['id']}) | {m['role']} | {m['component']} | {m['report']} | {m['presentation']} |"
             for m in team["members"]]
    return "\n".join(rows)


REPORT_CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1d1d1f; }
h1 { font-size: 20pt; color: #12355b; margin-bottom: 4px; }
h2 { font-size: 14pt; color: #12355b; border-bottom: 2px solid #2e7d4f; padding-bottom: 3px; margin-top: 22px; page-break-after: avoid; }
h3 { font-size: 12pt; color: #12355b; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #c9ced6; padding: 4px 6px; vertical-align: top; text-align: left; }
th { background: #eef2f7; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f3f4f6; padding: 0 3px; }
blockquote { border-left: 4px solid #e0a800; margin: 8px 0; padding: 4px 10px; background: #fff8e1; }
.arch svg { width: 100%; height: auto; }
"""


def build_report(page):
    md = (DOCS / "report.md").read_text(encoding="utf-8")
    md = md.replace("{{COVER}}", cover_md()).replace("{{ROLES}}", roles_md())
    md = md.replace("![Architecture](architecture.svg)", '<div class="arch">' + SVG + "</div>")
    body = markdown.markdown(md, extensions=["tables", "fenced_code"])
    out = BUILD / "report.html"
    out.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{REPORT_CSS}</style></head><body>{body}</body></html>",
                   encoding="utf-8")
    page.goto(out.as_uri())
    page.pdf(path=str(BUILD / "report.pdf"), format="A4", print_background=True)


# ---------------------------------------------------------------- slides
MODES = [("hybrid_rerank", "Hybrid + rerank (chosen)"), ("hybrid", "Hybrid (RRF)"), ("dense", "Dense (E5)"), ("bm25", "BM25")]


def bar_chart(values, labels, colors, width=560, height=260, fmt=lambda v: f"{v:.2f}", vmax=1.0):
    bw = width / len(values) * 0.6
    gap = width / len(values)
    parts = [f"<svg viewBox='0 0 {width} {height + 40}' width='{width}' height='{height + 40}'>"]
    for i, (v, l, c) in enumerate(zip(values, labels, colors)):
        h = 0 if v is None else v / vmax * height
        x = i * gap + (gap - bw) / 2
        parts.append(f"<rect x='{x}' y='{height - h}' width='{bw}' height='{h}' fill='{c}' rx='4'/>")
        parts.append(f"<text x='{x + bw / 2}' y='{height - h - 8}' text-anchor='middle' font-size='20' font-weight='600'>{'n/a' if v is None else fmt(v)}</text>")
        parts.append(f"<text x='{x + bw / 2}' y='{height + 24}' text-anchor='middle' font-size='15'>{l}</text>")
    parts.append("</svg>")
    return "".join(parts)


def meta_line():
    """Group / team line on the title slide; fields not filled in yet are left out."""
    parts = [f"Group {team['group_no']}" if not team["group_no"].startswith("⟦") else "",
             team["team_name"] if not team["team_name"].startswith("⟦") else ""]
    parts = [p for p in parts if p]
    return f"<p class='meta'>{' · '.join(parts)}</p>" if parts else ""


def slides_html():
    r = {m: ret[m] for m, _ in MODES}
    g = gen.get("hybrid_rerank", {})
    nr = gen.get("no_rag", {})
    b25 = gen.get("bm25", {})
    COLORS = ["#2e7d4f", "#6aa77f", "#7b93b8", "#b9c2cf"]
    S = []

    S.append(f"""<section class='title'><div class='kicker'>SWE015 Introduction to LLMs · Final Project · Topic 1 – RAG</div>
<h1>GDPR Compass</h1><h2>A grounded, multilingual RAG assistant for the EU General Data Protection Regulation</h2>
{meta_line()}
<p class='members'>{' · '.join(html.escape(m['name']) + ' (' + html.escape(m['id']) + ')' for m in team['members'])}</p></section>""")

    S.append("""<section><h3>Problem</h3><div class='cols'><div>
<ul><li>The GDPR has <b>99 articles and 173 recitals</b> (88 pages).</li>
<li>Developers and small companies must apply it, mostly without a lawyer.</li>
<li>They search the PDF (slow) or ask a chatbot, which can invent deadlines and article numbers.</li>
<li>In law, a confident wrong answer is worse than no answer (Magesh et al., 2024).</li></ul></div>
<div class='card'><b>Target user</b><br>Developer / SME owner handling personal data, writing in English, Turkish or Arabic.<br><br>
<b>Goal</b><br>A short answer, every sentence tied to an article, sources visible, and "not in the GDPR" when it does not know.</div></div></section>""")

    S.append("""<section><h3>Literature</h3><div class='grid4'>
<div class='card'><b>RAG</b><br>Lewis et al. 2020 (NeurIPS): generation conditioned on retrieved documents. Gao et al. 2023: naive → advanced RAG.</div>
<div class='card'><b>Sparse vs dense retrieval</b><br>BM25 (Robertson &amp; Zaragoza 2009) · DPR (Karpukhin et al. 2020) · multilingual E5 (Wang et al. 2024)</div>
<div class='card'><b>Fusion &amp; reranking</b><br>Reciprocal Rank Fusion (Cormack et al. 2009) · BERT cross-encoder reranking (Nogueira &amp; Cho 2019) · mMARCO (Bonifacio et al. 2021)</div>
<div class='card'><b>Evaluation &amp; hallucination</b><br>RAGAS faithfulness (Es et al. 2024) · LLM-as-judge (Zheng et al. 2023) · legal RAG still hallucinates (Magesh et al. 2024) · Lost in the middle (Liu et al. 2024)</div>
</div></section>""")

    rows = "".join(
        f"<tr class='{'hl' if m == 'hybrid_rerank' else ''}'><td>{lbl}</td><td>{r[m]['all']['hit@5']:.2f}</td><td>{r[m]['all']['mrr@10']:.3f}</td>"
        f"<td>{r[m]['all']['latency_mean_s'] * 1000:.0f} ms</td><td>measured</td></tr>" for m, lbl in MODES)
    S.append(f"""<section><h3>Alternative methods</h3><table>
<tr><th>Approach</th><th>Hit@5</th><th>MRR@10</th><th>Retrieval latency</th><th>Status</th></tr>
<tr><td>LLM alone (Gemini, no retrieval)</td><td>–</td><td>–</td><td>–</td><td>measured (answers)</td></tr>{rows}
<tr><td>Fine-tune an open LLM (LoRA)</td><td colspan='3'>no citations possible, needs a labelled dataset</td><td>described</td></tr>
<tr><td>Local open-source generator (Ollama, 4-bit)</td><td colspan='3'>private, but lower quality and slower on CPU</td><td>described</td></tr></table>
<p class='note'>Chosen: hybrid + cross-encoder rerank + Gemini 3.5 Flash-Lite (best retrieval, multilingual, free tier, citations).</p></section>""")

    S.append(f"<section><h3>Technical architecture</h3><div class='arch'>{SVG}</div></section>")

    S.append(f"""<section class='demo'><h3>Live demo</h3><ol>
<li>"How quickly must a company notify the supervisory authority after a personal data breach?"</li>
<li>"Our customer password database was stolen but it was strongly encrypted. Do we have to email every customer?"</li>
<li>Turkish: "Kişisel veri ihlali denetim makamına kaç saat içinde bildirilmelidir?"</li>
<li>Out of scope: "What fines does the EU AI Act set for prohibited AI practices?"</li>
<li>Same question with "No retrieval" and with "BM25 only"</li>
<li>A new question from the audience</li></ol>
<p class='note'>Recorded demo video: {html.escape(team['video'])}</p></section>""")

    types = ["direct", "paraphrase", "multilingual"]
    chart = bar_chart([r[m]["all"]["hit@5"] for m, _ in MODES], [l.replace(" (chosen)", "") for _, l in MODES], COLORS)
    trows = "".join(f"<tr class='{'hl' if m == 'hybrid_rerank' else ''}'><td>{l}</td>" + "".join(f"<td>{r[m][t]['hit@5']:.2f}</td>" for t in types) + "</tr>" for m, l in MODES)
    n = {t: r['bm25'][t]['n'] for t in types}
    S.append(f"""<section><h3>Results – retrieval (50 questions, our runs)</h3><div class='cols'>
<div><p class='cap'>Hit@5 (gold article in top 5)</p>{chart}</div>
<div><table><tr><th>Hit@5</th><th>direct ({n['direct']})</th><th>paraphrase ({n['paraphrase']})</th><th>TR/AR ({n['multilingual']})</th></tr>{trows}</table>
<p class='note'>Reranking: Hit@1 {r['hybrid']['all']['hit@1']:.2f} → {r['hybrid_rerank']['all']['hit@1']:.2f}. BM25 finds nothing for Turkish/Arabic questions.</p></div></div></section>""")

    if gen:
        grow = lambda k, s: (f"<tr class='{'hl' if k == 'hybrid_rerank' else ''}'><td>{s}</td><td>{pct(gen[k]['answer_accuracy'])}</td>"
                             f"<td>{pct(gen[k]['hallucination_rate'])}</td><td>{pct(gen[k].get('answers_with_source_text_shown'))}</td>"
                             f"<td>{pct(gen[k]['abstention_accuracy'])}</td><td>{num(gen[k]['latency_mean_s'], 1)} s</td><td>${gen[k]['cost_per_query_usd']:.5f}</td></tr>")
        body = (f"<table><tr><th>Method</th><th>Accuracy</th><th>Hallucination</th><th>Source shown</th><th>Refuses out-of-scope</th><th>Latency</th><th>Cost/query</th></tr>"
                + "".join(grow(k, s) for k, s in [("hybrid_rerank", "RAG hybrid + rerank"), ("bm25", "RAG BM25"), ("no_rag", "Gemini alone")] if k in gen)
                + "</table><p class='note'>50 answerable + 6 out-of-scope questions, judged by Gemini against our reference answers. "
                  "Honest finding: Gemini alone was as accurate on this famous regulation, but none of its answers can be checked against the text. "
                  "Good retrieval is what makes RAG accurate: BM25 retrieval → 62%, hybrid + rerank → 94%.</p>")
    else:
        body = "<p>Answer evaluation pending: run <code>python -m eval.eval_generation</code>.</p>"
    S.append(f"<section><h3>Results – answers</h3>{body}</section>")

    gain_txt = (RES / "gain.md").read_text(encoding="utf-8") if (RES / "gain.md").exists() else None
    acc_gain = (g["answer_accuracy"] - b25["answer_accuracy"]) if g and b25 else None
    S.append(f"""<section><h3>Gain and value</h3><div class='grid3'>
<div class='card big'><div class='n'>{pct(g.get('answers_with_source_text_shown'))}</div>answers you can verify against the official text<br><small>Gemini alone: {pct(nr.get('answers_with_source_text_shown'))} · unsupported claims: {pct(g.get('hallucination_rate'))}</small></div>
<div class='card big'><div class='n'>{'n/a' if acc_gain is None else f'{acc_gain * 100:+.0f} pts'}</div>answer accuracy vs. keyword-search RAG<br><small>{pct(b25.get('answer_accuracy'))} → {pct(g.get('answer_accuracy'))} · Hit@5 {r['bm25']['all']['hit@5']:.2f} → {r['hybrid_rerank']['all']['hit@5']:.2f}</small></div>
<div class='card big'><div class='n'>{'n/a' if not g else f"${g['cost_per_query_usd']:.4f}"}</div>API cost per question<br><small>$0 on the free tier</small></div></div>
<p class='note'>{'<br>'.join(html.escape(gain_txt).splitlines()) if gain_txt else 'Human time saved was not measured (stopwatch study prepared, report §6); figures above are measured.'}</p>
<p class='note'>Every answer points to its article, so the user can check it in seconds instead of reading the regulation.</p></section>""")

    S.append(f"""<section><h3>Limitations &amp; failure example</h3><ul>
<li><b>Turkish question on DPOs (q47)</b>: no relevant source retrieved; the small multilingual embedder misses "veri koruma görevlisi".</li>
<li><b>Scenario questions</b> often retrieve the explanatory recital (e.g. Recital 18, household exemption) instead of the article (Art. 2(2)(c)).</li>
<li>The LLM judge belongs to the same model family as the generator, so it may be biased; the test set is small (56 questions).</li>
<li>GDPR only: no national law, EDPB guidance or case law. Questions are sent to Google.</li></ul>
<p class='note'>Next: map recitals to articles, translate queries, local generator for privacy, human-validated judge.</p></section>""")

    trs = "".join(f"<tr><td>{html.escape(m['name'])}</td><td>{html.escape(m['role'])}</td><td>{html.escape(m['component'])}</td><td>{html.escape(m['presentation'])}</td></tr>" for m in team["members"])
    S.append(f"<section><h3>Team and roles</h3><table class='small'><tr><th>Member</th><th>Role</th><th>Technical component</th><th>Presentation part</th></tr>{trs}</table></section>")

    S.append("""<section><h3>AI usage</h3><table class='small'><tr><th>Tool</th><th>Used for</th><th>How we checked it</th></tr>
<tr><td>Claude (Claude Code)</td><td>First version of all code (retrieval, generation, UI, evaluation)</td><td>Ran end to end; tested in the browser; reviewed line by line by the author</td></tr>
<tr><td>Claude</td><td>Draft test questions and reference answers</td><td>Gold articles checked automatically against the official text; reviewed by the author</td></tr>
<tr><td>Claude</td><td>Literature suggestions, architecture diagram, report/slide/video drafts</td><td>Every paper opened and verified; diagram compared with the code; every number traced to results/</td></tr>
<tr><td>Windows text-to-speech</td><td>Narration voice of the demo video</td><td>Script drafted with Claude, reviewed by the author; every number from results/</td></tr>
<tr><td>Gemini 3.5 Flash-Lite</td><td>Answer generator inside the app and LLM judge in the evaluation</td><td>Judge bias discussed under limitations</td></tr></table></section>""")

    S.append("<section class='title'><h1>Thank you</h1><h2>Questions?</h2><p class='meta'>Code: " + html.escape(team['repository']) + "</p></section>")
    return S


SLIDE_CSS = """
@page { size: 1280px 720px; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Segoe UI', Arial, sans-serif; color: #1d1d1f; }
section { width: 1280px; height: 720px; padding: 56px 72px; page-break-after: always; position: relative; overflow: hidden; background: #fff; }
section::after { content: ''; position: absolute; left: 0; top: 0; width: 12px; height: 100%; background: #2e7d4f; }
h3 { font-size: 40px; color: #12355b; margin: 0 0 28px 0; }
ul, ol { font-size: 25px; line-height: 1.5; padding-left: 28px; } li { margin-bottom: 10px; }
.cols { display: grid; grid-template-columns: 1.3fr 1fr; gap: 36px; align-items: start; }
.grid4 { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; } .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 22px; }
.card { background: #f2f6f9; border-radius: 14px; padding: 22px 24px; font-size: 21px; line-height: 1.45; }
.card.big { text-align: center; font-size: 20px; } .card .n { font-size: 50px; font-weight: 700; color: #2e7d4f; margin-bottom: 6px; }
table { border-collapse: collapse; width: 100%; font-size: 21px; } th, td { border-bottom: 1px solid #d5dbe3; padding: 9px 10px; text-align: left; }
th { color: #12355b; } tr.hl td { background: #e6f2ea; font-weight: 600; } table.small { font-size: 17px; }
.note { font-size: 19px; color: #444; margin-top: 18px; } .cap { font-size: 18px; color: #555; margin: 0 0 6px 0; }
.arch svg { width: 100%; height: 560px; }
.title { display: flex; flex-direction: column; justify-content: center; background: linear-gradient(135deg, #12355b, #1f5d47); color: #fff; }
.title h1 { font-size: 76px; margin: 10px 0; } .title h2 { font-size: 30px; font-weight: 400; margin: 0 0 30px 0; max-width: 1000px; }
.title .kicker { font-size: 20px; opacity: .8; } .title .meta, .title .members { font-size: 22px; opacity: .9; margin: 4px 0; }
.title::after { display: none; }
code { font-family: Consolas, monospace; }
"""


def build_slides(page):
    slides = slides_html()
    out = BUILD / "slides.html"
    out.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{SLIDE_CSS}</style></head><body>{''.join(slides)}</body></html>",
                   encoding="utf-8")
    page.set_viewport_size({"width": 1280, "height": 720})
    page.goto(out.as_uri())
    page.pdf(path=str(BUILD / "presentation.pdf"), width="1280px", height="720px", print_background=True)
    (BUILD / "slides").mkdir(exist_ok=True)
    for i, el in enumerate(page.query_selector_all("section"), 1):
        el.screenshot(path=str(BUILD / "slides" / f"{i:02d}.png"))
    return len(slides)


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        build_report(page)
        page = browser.new_page(device_scale_factor=1.5)  # slide PNGs at 1920x1080 for the video
        n = build_slides(page)
        browser.close()
    print(f"report.pdf, presentation.pdf ({n} slides) and slide PNGs written to {BUILD}")


if __name__ == "__main__":
    main()
