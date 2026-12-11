"""Retrieval evaluation (no API key needed).

For every answerable test question, ranks GDPR sources (articles / recitals) with each
retrieval mode and reports Hit@1, Hit@3, Hit@5 (= at least one gold source in the top k),
MRR@10 and latency, overall and per question type.

Run:  python -m eval.eval_retrieval
Writes results/retrieval_results.json and results/retrieval_table.md
"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

from src.config import ROOT
from src.retriever import MODES, Retriever, article_ranking

OUT = ROOT / "results"


def load_testset():
    with open(ROOT / "eval" / "testset.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def first_gold_rank(ranking, gold):
    for r, src in enumerate(ranking, 1):
        if src in gold:
            return r
    return None


def p95(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]


def main():
    OUT.mkdir(exist_ok=True)
    qs = [q for q in load_testset() if q["gold"]]
    ret = Retriever()
    ret.search("warm up", "hybrid_rerank")  # load models before timing
    per_q, summary = [], {}
    for mode in MODES:
        rows = []
        for q in qs:
            hits = ret.search(q["question"], mode=mode, k=10)
            ranking = article_ranking(hits)
            r = first_gold_rank(ranking, set(q["gold"]))
            rows.append({"id": q["id"], "type": q["type"], "mode": mode, "rank": r, "top5": ranking[:5],
                         "latency_s": ret.last_timing["retrieval_total_s"]})
        per_q += rows

        def agg(rs):
            return {
                "n": len(rs),
                "hit@1": sum(1 for x in rs if x["rank"] and x["rank"] <= 1) / len(rs),
                "hit@3": sum(1 for x in rs if x["rank"] and x["rank"] <= 3) / len(rs),
                "hit@5": sum(1 for x in rs if x["rank"] and x["rank"] <= 5) / len(rs),
                "mrr@10": sum(1 / x["rank"] for x in rs if x["rank"]) / len(rs),
                "latency_mean_s": statistics.mean(x["latency_s"] for x in rs),
                "latency_p95_s": p95([x["latency_s"] for x in rs]),
            }
        by_type = defaultdict(list)
        for x in rows:
            by_type[x["type"]].append(x)
        summary[mode] = {"all": agg(rows), **{t: agg(v) for t, v in by_type.items()}}
        a = summary[mode]["all"]
        print(f"{mode:14s} Hit@1={a['hit@1']:.2f} Hit@3={a['hit@3']:.2f} Hit@5={a['hit@5']:.2f} "
              f"MRR@10={a['mrr@10']:.3f} latency={a['latency_mean_s']*1000:.0f} ms")

    (OUT / "retrieval_results.json").write_text(json.dumps({"summary": summary, "per_question": per_q}, indent=2, ensure_ascii=False), encoding="utf-8")

    types = ["all", "direct", "paraphrase", "multilingual"]
    md = ["| Method | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Mean latency (ms) | p95 latency (ms) |", "|---|---|---|---|---|---|---|"]
    for m in MODES:
        a = summary[m]["all"]
        md.append(f"| {m} | {a['hit@1']:.2f} | {a['hit@3']:.2f} | {a['hit@5']:.2f} | {a['mrr@10']:.3f} | "
                  f"{a['latency_mean_s']*1000:.0f} | {a['latency_p95_s']*1000:.0f} |")
    md += ["", "Hit@5 by question type:", "", "| Method | " + " | ".join(f"{t} (n={summary[MODES[0]][t]['n']})" for t in types) + " |",
           "|---|" + "---|" * len(types)]
    for m in MODES:
        md.append(f"| {m} | " + " | ".join(f"{summary[m][t]['hit@5']:.2f}" for t in types) + " |")
    md += ["", "Misses of the chosen system (hybrid_rerank, gold not in top 5):", ""]
    for x in per_q:
        if x["mode"] == "hybrid_rerank" and not (x["rank"] and x["rank"] <= 5):
            md.append(f"- {x['id']}: top-5 = {x['top5']}")
    (OUT / "retrieval_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
