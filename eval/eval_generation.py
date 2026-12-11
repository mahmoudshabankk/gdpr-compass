"""End-to-end answer evaluation with Gemini (needs GEMINI_API_KEY in .env).

For each test question and each method it records the answer, then an LLM judge
(Gemini, temperature 0) compares it with the team's reference answer.

Metrics
-------
answer accuracy      judge "correct" on answerable questions (abstaining counts as wrong)
hallucination rate   RAG answers with at least one claim not supported by the retrieved passages
citation precision   cited sources [S#] that are gold sources for the question
abstention accuracy  unanswerable questions answered with NOT_IN_GDPR
false abstention     answerable questions wrongly answered with NOT_IN_GDPR
latency, tokens, cost per query

Run:  python -m eval.eval_generation                 (all methods)
      python -m eval.eval_generation --modes hybrid_rerank no_rag --sleep 6
Results are cached in results/generation_raw.jsonl, so an interrupted run resumes.
"""
import argparse
import json
import statistics
import time

from src.config import GEMINI_MODEL, ROOT
from src.generator import cited_sources
from src.pipeline import RAGPipeline
from eval.eval_retrieval import load_testset

OUT = ROOT / "results"
RAW = OUT / "generation_raw.jsonl"


def src_key(chunk):
    return f"A{chunk['article']}" if chunk["type"] == "article" else f"R{chunk['recital']}"


def run(modes, sleep):
    OUT.mkdir(exist_ok=True)
    done = set()
    if RAW.exists():
        for line in RAW.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["id"], r["mode"]))
    pipe = RAGPipeline()
    if pipe.llm is None:
        raise SystemExit(pipe.llm_error)
    qs = load_testset()
    with open(RAW, "a", encoding="utf-8") as f:
        for mode in modes:
            for q in qs:
                if (q["id"], mode) in done:
                    continue
                r = pipe.ask(q["question"], mode=mode, verify=False)
                rec = {"id": q["id"], "type": q["type"], "lang": q["lang"], "mode": mode, "model": GEMINI_MODEL,
                       "question": q["question"], "answer": r["answer"], "abstained": r["abstained"],
                       "citations": r["citations"], "sources": [src_key(h.chunk) for h in r["hits"]],
                       "gold": q["gold"], "usage": r["usage"], "timing": r["timing"]}
                if q["gold"] and not r["abstained"]:
                    j = pipe.llm.judge(q["question"], q["reference"], r["answer"], r["hits"] or None)
                    rec["correct"], rec["judge_reason"] = j.get("correct"), j.get("reason")
                    rec["faithful"] = j.get("faithful") if r["hits"] else None  # no passages -> not measurable
                    time.sleep(sleep)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{mode:14s} {q['id']} abst={r['abstained']} correct={rec.get('correct')} faithful={rec.get('faithful')}")
                time.sleep(sleep)


def summarise():
    rows = [json.loads(l) for l in RAW.read_text(encoding="utf-8").splitlines()]
    for r in rows:  # recompute citations from the stored answer text (parser handles [S1, S2])
        r["citations"] = cited_sources(r["answer"]) if r["sources"] else []
    modes = list(dict.fromkeys(r["mode"] for r in rows))
    table, summary = [], {}
    for m in modes:
        rs = [r for r in rows if r["mode"] == m]
        ans = [r for r in rs if r["gold"]]
        una = [r for r in rs if not r["gold"]]
        answered = [r for r in ans if not r["abstained"]]
        faith = [r["faithful"] for r in answered if r.get("faithful") is not None]
        cited = [(r["sources"][c - 1] in r["gold"]) for r in answered for c in r["citations"] if 0 < c <= len(r["sources"])]
        s = {
            "n_answerable": len(ans), "n_unanswerable": len(una),
            "answer_accuracy": sum(1 for r in ans if r.get("correct") == 1) / len(ans) if ans else None,
            "hallucination_rate": (1 - sum(faith) / len(faith)) if faith else None,
            "citation_precision": (sum(cited) / len(cited)) if cited else None,
            "abstention_accuracy": sum(1 for r in una if r["abstained"]) / len(una) if una else None,
            "false_abstention": sum(1 for r in ans if r["abstained"]) / len(ans) if ans else None,
            "latency_mean_s": statistics.mean(r["timing"]["total_s"] for r in rs),
            "tokens_in_mean": statistics.mean(r["usage"].get("tokens_in", 0) for r in rs),
            "tokens_out_mean": statistics.mean(r["usage"].get("tokens_out", 0) for r in rs),
            "cost_per_query_usd": statistics.mean(r["usage"].get("cost_usd", 0) for r in rs),
        }
        for t in ("direct", "paraphrase", "multilingual"):
            sub = [r for r in ans if r["type"] == t]
            s[f"accuracy_{t}"] = sum(1 for r in sub if r.get("correct") == 1) / len(sub) if sub else None
        summary[m] = s
    fmt = lambda v, p=2: "n/a" if v is None else f"{v:.{p}f}"
    table.append("| Method | Answer accuracy | Hallucination rate | Citation precision | Abstention acc. (unanswerable) | False abstention | Mean latency (s) | Tokens in/out | Cost/query (USD) |")
    table.append("|---|---|---|---|---|---|---|---|---|")
    for m, s in summary.items():
        table.append(f"| {m} | {fmt(s['answer_accuracy'])} | {fmt(s['hallucination_rate'])} | {fmt(s['citation_precision'])} | "
                     f"{fmt(s['abstention_accuracy'])} | {fmt(s['false_abstention'])} | {fmt(s['latency_mean_s'])} | "
                     f"{s['tokens_in_mean']:.0f}/{s['tokens_out_mean']:.0f} | {s['cost_per_query_usd']:.6f} |")
    table += ["", "| Method | direct | paraphrase | multilingual |", "|---|---|---|---|"]
    for m, s in summary.items():
        table.append(f"| {m} | {fmt(s['accuracy_direct'])} | {fmt(s['accuracy_paraphrase'])} | {fmt(s['accuracy_multilingual'])} |")
    (OUT / "generation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "generation_table.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(table))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["hybrid_rerank", "bm25", "no_rag"])
    ap.add_argument("--sleep", type=float, default=4.0, help="seconds between API calls (free-tier rate limit)")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if not a.summary_only:
        run(a.modes, a.sleep)
    summarise()
