| Method | Answer accuracy | Hallucination rate | Citation precision | Abstention acc. (unanswerable) | False abstention | Mean latency (s) | Tokens in/out | Cost/query (USD) |
|---|---|---|---|---|---|---|---|---|
| hybrid_rerank | 0.94 | 0.00 | 0.71 | 1.00 | 0.04 | 4.42 | 881/110 | 0.000540 |
| bm25 | 0.62 | 0.00 | 0.70 | 1.00 | 0.32 | 2.39 | 790/70 | 0.000413 |
| no_rag | 1.00 | n/a | n/a | 1.00 | 0.00 | 2.71 | 103/161 | 0.000434 |

| Method | direct | paraphrase | multilingual |
|---|---|---|---|
| hybrid_rerank | 1.00 | 0.71 | 0.80 |
| bm25 | 0.76 | 0.29 | 0.00 |
| no_rag | 1.00 | 1.00 | 1.00 |
