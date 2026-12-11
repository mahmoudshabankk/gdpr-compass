"""Gain and value (R7).

Inputs (all measured by the team, nothing taken from elsewhere):
  eval/manual_timing.csv        stopwatch study, see PROTOCOL below
  results/generation_summary.json  from eval_generation.py (cost per query, accuracy)

PROTOCOL for manual_timing.csv
  * Pick 10 answerable questions from eval/testset.jsonl (e.g. q01, q05, q11, q18, q21, q28, q33, q39, q44, q45).
  * Each participating member answers each question twice, in this order, with a stopwatch:
      manual: open the official GDPR text (EUR-Lex), find the answer with Ctrl+F / table of contents;
              stop when you have written the answer and the article number.          -> manual_seconds
      app:    type the question into GDPR Compass, read the answer and check the shown source;
              stop when you have written the answer and the article number.          -> app_seconds
    To reduce the learning effect, half of the members do the app first.
  * manual_correct / app_correct: 1 if the written answer matches the reference in testset.jsonl, else 0.

Assumption you must state in the report: HOURLY_COST (the value of one hour of the user's time).

Run:  python -m eval.gain --hourly-cost 25 --queries-per-month 200
"""
import argparse
import csv
import json
import statistics

from src.config import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hourly-cost", type=float, default=25.0, help="USD value of one hour of user time (assumption)")
    ap.add_argument("--queries-per-month", type=int, default=200, help="expected GDPR questions per user per month (assumption)")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(ROOT / "eval" / "manual_timing.csv", encoding="utf-8")))
    if not rows:
        raise SystemExit("eval/manual_timing.csv is empty: run the stopwatch study first (see PROTOCOL in this file).")
    man = [float(r["manual_seconds"]) for r in rows]
    app = [float(r["app_seconds"]) for r in rows]
    man_acc = statistics.mean(int(r["manual_correct"]) for r in rows)
    app_acc = statistics.mean(int(r["app_correct"]) for r in rows)
    saved = statistics.mean(man) - statistics.mean(app)

    gen = json.loads((ROOT / "results" / "generation_summary.json").read_text())
    cost_q = gen["hybrid_rerank"]["cost_per_query_usd"]

    monthly_hours = saved * a.queries_per_month / 3600
    lines = [
        f"Stopwatch study: {len(rows)} measurements, {len({r['member'] for r in rows})} members, {len({r['question_id'] for r in rows})} questions",
        f"Mean time manual search : {statistics.mean(man):.0f} s  (median {statistics.median(man):.0f} s)",
        f"Mean time with the app  : {statistics.mean(app):.0f} s  (median {statistics.median(app):.0f} s)",
        f"Time saved per question : {saved:.0f} s  ({saved / statistics.mean(man) * 100:.0f} % less)",
        f"Accuracy manual / app   : {man_acc:.2f} / {app_acc:.2f}",
        f"API cost per query      : ${cost_q:.5f} (paid-tier list price; $0 on the free tier)",
        f"Per user per month ({a.queries_per_month} questions): {monthly_hours:.1f} h saved "
        f"= ${monthly_hours * a.hourly_cost:.0f} of time at ${a.hourly_cost:.0f}/h (assumption), "
        f"for ${cost_q * a.queries_per_month:.2f} of API cost",
    ]
    out = "\n".join(lines)
    (ROOT / "results" / "gain.md").write_text(out + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
