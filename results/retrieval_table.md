| Method | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Mean latency (ms) | p95 latency (ms) |
|---|---|---|---|---|---|---|
| hybrid_rerank | 0.72 | 0.88 | 0.90 | 0.791 | 1228 | 1574 |
| hybrid | 0.52 | 0.78 | 0.80 | 0.653 | 18 | 26 |
| dense | 0.48 | 0.76 | 0.82 | 0.628 | 15 | 17 |
| bm25 | 0.50 | 0.66 | 0.70 | 0.587 | 1 | 1 |

Hit@5 by question type:

| Method | all (n=50) | direct (n=38) | paraphrase (n=7) | multilingual (n=5) |
|---|---|---|---|---|
| hybrid_rerank | 0.90 | 0.97 | 0.57 | 0.80 |
| hybrid | 0.80 | 0.89 | 0.43 | 0.60 |
| dense | 0.82 | 0.89 | 0.43 | 0.80 |
| bm25 | 0.70 | 0.87 | 0.29 | 0.00 |

Misses of the chosen system (hybrid_rerank, gold not in top 5):

- q24: top-5 = ['R78', 'R83', 'A35', 'A25', 'R156']
- q28: top-5 = ['R23', 'R9', 'R153', 'R10', 'R78']
- q36: top-5 = ['A62', 'A68', 'A57', 'A35', 'R116']
- q39: top-5 = ['R18', 'R14', 'R112', 'R154', 'R65']
- q47: top-5 = ['R166', 'R137', 'R13', 'A66', 'R15']
