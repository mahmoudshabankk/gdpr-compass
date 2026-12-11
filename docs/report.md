# GDPR Compass: A Grounded, Multilingual RAG Assistant for the EU General Data Protection Regulation

**SWE015 – Introduction to Large Language Models · Final Project**

{{COVER}}

---

## 1. Problem and Scope

**Problem.** The GDPR is 88 pages long: 99 articles and 173 recitals. Developers, start-up founders and small-business
owners must apply it, but have no lawyer at hand. Their questions are concrete, for example "How fast must we report a breach?",
"Do we need a DPO?" or "Can we use a pre-ticked consent box?". They answer them by searching the PDF or by asking a general chatbot.
Searching takes time. A general chatbot can invent deadlines, amounts or article numbers, and in a legal context a confident
wrong answer is worse than no answer (Magesh et al., 2024).

**Target user.** A software developer or small-company owner in the EU or Turkey who handles personal data and needs a fast,
verifiable answer that points to the exact article. The user may write in English, Turkish or Arabic.

**What the application does.** The user types a question and gets a short answer. Every statement cites the GDPR article
or recital it comes from, and the source passages are shown next to the answer. When the GDPR does not cover the question,
the assistant says so and does not guess. An optional LLM-judge check flags answers that are not supported by the passages.

**Success criteria (defined before evaluation).**

| Criterion | Target |
|---|---|
| Retrieval: a gold article in the top 5 (Hit@5) | ≥ 0.85 |
| Answer accuracy vs. reference answers | higher than the LLM-only baseline |
| Hallucination rate (unsupported claims) | ≤ 10 % |
| Correct refusal on out-of-scope questions | ≥ 5 of 6 |
| Latency per question (CPU laptop) | ≤ 5 s |
| Time saved vs. manual search | not measured in this project (stopwatch study prepared, Section 6) |

**Out of scope.** National implementing laws, court decisions and EDPB guidelines. Legal advice: the app is a research
aid and says so.

## 2. Literature Review

| # | Source | What it proposes | Relation to our work |
|---|---|---|---|
| 1 | Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS | Combine a retriever with a generator so answers are conditioned on retrieved documents; improves factuality and provenance | The basic architecture of our system; we use a commercial LLM as the generator instead of a fine-tuned BART |
| 2 | Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*, Foundations and Trends in IR | Theory and practice of BM25 lexical ranking | Our sparse retriever and our baseline; strong on exact legal terms ("72 hours", "data protection officer") |
| 3 | Karpukhin et al. (2020), *Dense Passage Retrieval for Open-Domain Question Answering*, EMNLP | Dual-encoder dense retrieval beats BM25 on open-domain QA | Motivates our dense retriever; we measure where it helps (paraphrases, other languages) |
| 4 | Wang et al. (2024), *Multilingual E5 Text Embeddings: A Technical Report*, arXiv:2402.05672 | Multilingual contrastively trained embedding models (small/base/large) | Our embedding model; it lets Turkish/Arabic questions retrieve English GDPR text |
| 5 | Cormack, Clarke & Büttcher (2009), *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, SIGIR | Simple rank-based fusion of several rankers, robust without tuning | Our hybrid fusion of BM25 and dense results (k = 60 as in the paper) |
| 6 | Nogueira & Cho (2019), *Passage Re-ranking with BERT*, arXiv:1901.04085 | Cross-encoder re-ranking of first-stage candidates | Our second stage; the biggest single gain in our measurements (Section 5) |
| 7 | Bonifacio et al. (2021), *mMARCO: A Multilingual Version of the MS MARCO Passage Ranking Dataset*, arXiv:2108.13897 | Translated MS MARCO and multilingual rerankers trained on it | Our reranker (`mmarco-mMiniLMv2-L12-H384-v1`) is trained on mMARCO |
| 8 | Es et al. (2024), *RAGAS: Automated Evaluation of Retrieval Augmented Generation*, EACL (demo), arXiv:2309.15217 | Reference-free RAG metrics: faithfulness, answer relevance, context relevance | Our faithfulness/hallucination metric follows the same idea (claims supported by context) |
| 9 | Zheng et al. (2023), *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, NeurIPS Datasets & Benchmarks | Strong LLMs agree with human judges at a high rate; they also show position/self-preference biases | Justifies and limits our use of Gemini as judge (Section 7) |
| 10 | Magesh et al. (2024), *Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools*, arXiv:2405.20362 | Commercial legal RAG tools still hallucinate in a large share of queries | Shows the risk in the legal domain; motivates citations, abstention and the faithfulness check |
| 11 | Liu et al. (2024), *Lost in the Middle: How Language Models Use Long Contexts*, TACL | LLMs use information at the start/end of the context best | Motivates sending only the top 5 reranked passages, best first |
| 12 | Gao et al. (2023), *Retrieval-Augmented Generation for Large Language Models: A Survey*, arXiv:2312.10997 | Taxonomy of naive / advanced / modular RAG | Places our system as "advanced RAG" (hybrid retrieval + reranking + post-checks) |

**Synthesis.** Lexical retrieval (2) is strong on legal vocabulary and weak on paraphrases and on other languages. Dense
multilingual retrieval (3, 4) has the opposite profile, so fusing both (5) and reranking (6, 7) is the standard
"advanced RAG" recipe (12). Generation must stay grounded: legal RAG tools still hallucinate (10), so we evaluate
faithfulness (8) with an LLM judge, while keeping in mind the judge's known biases (9).

> All 13 references were checked on 11 December 2026 against arXiv, the ACL Anthology, the authors' PDF (Cormack et al.) and the Crossref DOI registry (Robertson & Zaragoza; Cormack et al.): titles, authors and venues match.

## 3. Alternative Methods

| Approach | Answer quality | Grounding / citations | Latency | Cost / query | Privacy | Effort | Status |
|---|---|---|---|---|---|---|---|
| A. LLM alone (Gemini 3.5 Flash-Lite, no retrieval) | accuracy 1.00 (judge), cites the gold article 0.98 | article numbers from memory only; **no source text to check (0 %)**; faithfulness not measurable | 2.71 s | 0.00043 USD | question sent to Google | very low | **implemented & measured** (`no_rag`) |
| B. RAG with BM25 only | Hit@5 = 0.70; accuracy 0.62, false abstention 0.32 | source text shown for 68 % of answers | 2.39 s | 0.00041 USD | question sent to Google | low | **implemented & measured** (`bm25`) |
| C. RAG with dense only (E5 + Chroma) | Hit@5 = 0.82 | yes | 15 ms retrieval | ≈ B | same | low | **implemented & measured** (`dense`, retrieval only) |
| D. RAG hybrid (BM25 + dense, RRF) | Hit@5 = 0.80 | yes | 18 ms retrieval | ≈ B | same | medium | **implemented & measured** (`hybrid`, retrieval only) |
| **E. RAG hybrid + cross-encoder rerank (chosen)** | **Hit@5 = 0.90, MRR = 0.791; accuracy 0.94, hallucination 0.00** | **source text shown for 96 % of answers + faithfulness check** | 4.42 s (1.23 s retrieval) | 0.00054 USD | same | medium | **implemented & measured** (`hybrid_rerank`) |
| F. Fine-tune an open LLM (LoRA) on GDPR Q&A | good style, but facts can still be wrong and nothing to cite | no source passages | fast at inference | GPU training cost | can be fully local | high (needs a labelled training set) | described only |
| G. Same RAG pipeline with a local open-source generator (e.g. 7B model via Ollama, 4-bit) | lower than a frontier API model on reasoning-heavy questions | yes | several seconds on CPU, faster on GPU | electricity only | fully local | medium | described only |

Retrieval numbers: `results/retrieval_table.md` (50 answerable questions, our runs).

**Why E.** It retrieves a gold article in the top 5 for 90 % of the questions, against 70–82 % for the single
retrievers. It is the only variant that handles paraphrased scenario questions reasonably (Hit@5 0.57 vs 0.29 for BM25).
The 1.2 s reranking cost is acceptable for a user who would otherwise search the PDF for minutes. Against option A we
are honest: on our test set Gemini alone was *as accurate* (1.00 vs 0.94), because the GDPR is extremely well represented
in its training data. We still choose E because only E lets the user *verify* the answer. It shows the passage behind 96 %
of the answers (A: 0 %), and every claim was checked against that text (0 % unsupported). This matters most where the
model's memory is weaker or out of date: less-known documents, amended texts, national laws (Section 7). Option F was rejected:
a fine-tuned model still cannot show *where* an answer comes from, and the law needs provenance. Fine-tuning also needs a
large labelled dataset that does not exist.

**Model choice (commercial vs. open-source).**
* *Embedding and reranker:* open-source, small (≈118 M parameters each) and run on CPU. They are free, the corpus never
  leaves the machine, and they are multilingual.
* *Generator:* **Gemini 3.5 Flash-Lite** (commercial API). Quality: strong instruction following, which matters for "cite every
  sentence / say NOT_IN_GDPR". Latency: 4.42 s per question end to end (retrieval + generation), measured. Cost: the free tier
  covered our whole evaluation; at the paid list price (0.30 / 2.50 USD per 1 M input / output tokens) a query costs
  0.00054 USD (881 input + 110 output tokens on average). We first configured Gemini 2.5 Flash, but the API refused it
  for new projects, so we switched to Gemini 3.5 Flash-Lite, the model Google recommends. Privacy: user questions go to Google. This is
  acceptable because they are general legal questions, but users are told not to paste personal data. The local
  alternative G removes this risk at the price of quality and hardware, and is the planned privacy option (Section 7).

## 4. Technical Architecture

![Architecture](architecture.svg)

| Component | Code | Model / tool (provider, precision) | Where it runs |
|---|---|---|---|
| Corpus loader & chunker | `src/ingest.py` | BeautifulSoup + lxml | local |
| Embedding | `src/index.py`, `src/retriever.py` | `intfloat/multilingual-e5-small` (open-source, Hugging Face, FP32, 384-d) | local CPU |
| Vector database | `src/index.py` | ChromaDB 1.5 persistent, HNSW cosine | local disk `data/chroma/` |
| Sparse retriever | `src/retriever.py` | BM25 Okapi (`rank-bm25`) | local CPU, in memory |
| Hybrid fusion | `src/retriever.py` | Reciprocal Rank Fusion, k = 60, 20 + 20 candidates | local CPU |
| Reranker | `src/retriever.py` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (open-source, FP32) | local CPU |
| Generator | `src/generator.py` | Gemini 3.5 Flash-Lite (Google, commercial API), temperature 0 | Google cloud |
| Grounding checks | `src/pipeline.py` | citation parser, abstention detector, Gemini faithfulness judge | local + Google cloud |
| UI | `app.py` | Gradio 6 | local web server, user's browser |
| Evaluation | `eval/` | scripts + test set | local (+ Gemini for generation eval) |

**Data flow.** (1) *Offline:* the official GDPR XHTML is parsed into 626 chunks: one per article paragraph or recital,
at most 220 words, each with its article title. They are embedded with E5 ("passage:" prefix) and stored in Chroma.
(2) *Online:* the question is searched with BM25 and with E5 ("query:" prefix) → Chroma. The two top-20 lists are fused
with RRF, the candidates are reranked by the cross-encoder, and the top 5 passages become [S1]–[S5]. (3) Gemini receives
only these passages and must cite [S#] for every statement or answer `NOT_IN_GDPR`. (4) The pipeline maps citations to
article references, flags invalid citations, optionally asks the judge whether every claim is supported, and returns the
answer, the source passages, the latency of each step, the tokens and the cost to the UI.

## 5. Implementation and Results

**Data.** Regulation (EU) 2016/679, English consolidated XHTML from the EU Publications Office (CELEX 32016R0679).
It has 99 articles and 173 recitals and yields 626 chunks (mean 86 words, max 221 words). Reuse is authorised by
Commission Decision 2011/833/EU. No personal data is used.

**Test set** (`eval/testset.jsonl`, drafted with Claude and reviewed by the author; see the AI Usage Statement). It has 56 questions:
* 38 direct questions, e.g. "What is the deadline for notifying a breach?";
* 7 paraphrased / scenario questions in the user's own words, e.g. "We are a startup with 40 employees…";
* 5 questions in Turkish (3) and Arabic (2);
* 6 questions the GDPR does not answer, e.g. the Irish tax rate or the EU AI Act fines.

Each answerable question has gold source(s) and a reference answer. All gold sources were checked automatically against
the parsed text: the key fact, such as "72 hours" or "250 persons", appears in the gold article.

**Metrics.** Retrieval: Hit@k (at least one gold article/recital in the top k sources) and MRR@10. Answers: accuracy
(LLM judge vs. reference), hallucination rate (answers with a claim not supported by the retrieved passages), citation
precision, abstention accuracy, false-abstention rate, latency, tokens, cost.

### 5.1 Retrieval results (measured, `python -m eval.eval_retrieval`, AMD Ryzen 7 3700X CPU, 16 GB RAM, no GPU used)

| Method | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Mean latency (ms) | p95 latency (ms) |
|---|---|---|---|---|---|---|
| **hybrid_rerank (chosen)** | **0.72** | **0.88** | **0.90** | **0.791** | 1228 | 1574 |
| hybrid (RRF) | 0.52 | 0.78 | 0.80 | 0.653 | 18 | 26 |
| dense (E5 + Chroma) | 0.48 | 0.76 | 0.82 | 0.628 | 15 | 17 |
| bm25 | 0.50 | 0.66 | 0.70 | 0.587 | 1 | 1 |

Hit@5 by question type:

| Method | all (n=50) | direct (n=38) | paraphrase (n=7) | multilingual (n=5) |
|---|---|---|---|---|
| **hybrid_rerank** | **0.90** | **0.97** | **0.57** | **0.80** |
| hybrid | 0.80 | 0.89 | 0.43 | 0.60 |
| dense | 0.82 | 0.89 | 0.43 | 0.80 |
| bm25 | 0.70 | 0.87 | 0.29 | 0.00 |

**Observations.**
* Reranking is the largest gain: Hit@1 goes from 0.52 to 0.72 and MRR from 0.653 to 0.791 over plain hybrid.
* BM25 fails on every Turkish/Arabic question (Hit@5 = 0.00), because the words do not overlap with the English text.
  The multilingual dense model solves 4 of 5.
* Plain RRF hybrid (0.80) is slightly *below* dense alone (0.82) at Hit@5: when BM25 returns noise (multilingual
  questions), fusion pulls that noise in. The reranker removes it.
* The reranker costs ~1.2 s on CPU, which is almost all of the retrieval time.

### 5.2 Answer quality (measured, `python -m eval.eval_generation`)

Generator and judge: Gemini 3.5 Flash-Lite, temperature 0; 56 questions × 3 methods; run on 11 December 2026.

| Method | Answer accuracy | Hallucination rate | Cites a gold article | Source text shown | Citation precision | Refuses out-of-scope (6) | False abstention | Mean latency (s) | Tokens in/out | Cost/query (USD) |
|---|---|---|---|---|---|---|---|---|---|---|
| **hybrid_rerank (chosen)** | **0.94** | **0.00** | 0.86 | **0.96** | 0.71 | 1.00 | 0.04 | 4.42 | 881 / 110 | 0.00054 |
| bm25 | 0.62 | 0.00 | 0.60 | 0.68 | 0.70 | 1.00 | 0.32 | 2.39 | 790 / 70 | 0.00041 |
| no_rag (Gemini alone) | 1.00 | n/a | 0.98 | 0.00 | n/a | 1.00 | 0.00 | 2.71 | 103 / 161 | 0.00043 |

Accuracy by question type:

| Method | direct (38) | paraphrase (7) | multilingual (5) |
|---|---|---|---|
| hybrid_rerank | 1.00 | 0.71 | 0.80 |
| bm25 | 0.76 | 0.29 | 0.00 |
| no_rag | 1.00 | 1.00 | 1.00 |

*Answer accuracy* counts an abstention on an answerable question as wrong. *Hallucination rate* is the share of answered
RAG questions where the judge found a claim not supported by the retrieved passages; it is not measurable without
passages. *Cites a gold article*: for RAG, a cited [S#] passage belongs to a gold article/recital; for no_rag, the
answer text names a gold article number. *Citation precision*: share of all cited passages that are gold sources (the
others are mostly related recitals).

**Observations.**
* **Retrieval quality drives answer quality.** With BM25 retrieval, accuracy drops to 0.62, mainly because the model
  correctly refuses to answer when the passages miss the right article (false abstention 0.32: 16 questions, including all
  5 Turkish/Arabic ones). Hybrid + rerank raises accuracy to 0.94 (+32 points) with the same generator.
* **No hallucinations were detected in RAG answers** (0 of 48 answered by hybrid_rerank, 0 of 34 by bm25): when the
  passages do not contain the answer, the model says NOT_IN_GDPR instead of guessing.
* **The success criterion "higher accuracy than the LLM-only baseline" was not met.** Gemini alone answered all 50
  questions correctly and named the right article in 49. The GDPR is one of the best-known regulations in the
  model's training data, and our questions ask about its central rules. The LLM-only answers cannot be checked by the
  user, though (no source text). The judge is the same model family, so it may be lenient toward the model's own
  memory (Section 7).
* All three methods refused all 6 out-of-scope questions.
* Retrieval adds about 1.7 s per question (4.42 vs 2.71 s), and the five passages raise input tokens from 103 to 881.
  Cost per query is still below 0.001 USD.

## 6. Gain and Value

All figures come from our own runs (`results/`). A stopwatch study of human search time (manual search in the GDPR text vs. the app) is prepared in `eval/gain.py` but was **not carried out** in this single-author project, so no time-saved figure is claimed; it is listed as future work in Section 7.

| Figure | Value | How it was calculated |
|---|---|---|
| Verifiable answers | 96 % of answers show the source passage (Gemini alone: 0 %) | share of answerable questions answered with at least one cited, displayed passage (Section 5.2) |
| Hallucinations caught / avoided | 0 unsupported answers out of 48; 6 / 6 out-of-scope questions refused | faithfulness judge over retrieved passages; abstention on out-of-scope set |
| Accuracy gain over keyword-search RAG | +32 points (0.62 → 0.94) | hybrid_rerank − bm25 accuracy with the same generator (Section 5.2) |
| Accuracy vs. a general chatbot | −6 points (1.00 → 0.94) | hybrid_rerank − no_rag accuracy: **no gain on this well-known regulation**; the gain is verifiability (row above) |
| Retrieval gain over keyword search | +0.20 Hit@5 (0.90 vs 0.70), +0.204 MRR | hybrid_rerank − bm25, Section 5.1 |
| API cost per query | 0.00054 USD (0.54 USD per 1 000 questions) | mean measured tokens (881 in / 110 out) × Gemini list price (0.30 / 2.50 USD per 1 M tokens); 0 USD on the free tier |
| System time to a sourced answer | 4.42 s per question | measured mean end-to-end latency of hybrid_rerank (retrieval + generation), Section 5.2 |
| Monthly API cost per user | 0.11 USD for 200 questions | 200 × 0.00054 USD; **200 questions per month is an assumption**, stated as such |
| Manual steps removed | open the PDF → search keywords → read several articles → find the exception paragraph → note the article. With the app: type the question → check the highlighted source | process comparison |

## 7. Limitations and Future Work

**Failure examples (from our runs: the gold source was not in the top 5 for hybrid_rerank).**
1. *q39 "If I keep my friends' phone numbers in my personal contacts, does the GDPR apply?"* retrieved Recital 18
   (the household exemption, the right concept) but not Article 2(2)(c). The answer may be correct, but the citation is a
   recital. Our strict gold set counts this as a miss.
2. *q28 "Our company is based in the US and sells to customers in France…"* retrieved Recital 23 (offering goods to EU
   residents) instead of Article 3(2). This is the same pattern: scenario questions match the explanatory recitals better
   than the formal articles.
3. *q47 (Turkish) "Veri koruma görevlisi atamak ne zaman zorunludur?"* (when is a DPO mandatory) retrieved no relevant
   source. A real multilingual failure: the small multilingual embedder misses the term "veri koruma görevlisi".
4. *q36 lead supervisory authority* retrieved Articles 62, 57 and 68: related cooperation articles, but not Article 56.

**Answer-level failures (hybrid_rerank, from `results/generation_raw.jsonl`).**
5. *q36 "Which supervisory authority is in charge when a company processes data across several EU countries?"* Because
   Article 56 was not retrieved (failure 4), the model answered from Article 62 (joint operations): *"The supervisory
   authority which is competent pursuant to Article 56(1) or (4) shall invite…"*. The answer is faithful to the passage but
   does not answer the question, and the judge marked it wrong. Faithful is not the same as correct.
6. *q29 "Does a non-EU company need someone inside the EU to represent it?"* Article 27 *was* retrieved as [S1], yet the
   model answered NOT_IN_GDPR. The prompt's strict refusal rule makes it over-cautious with paraphrased questions.
7. *q47 (Turkish DPO question)*: no relevant passage → the model correctly refused, but the user gets no answer.

**Other limitations.**
* The LLM judge is the same model as the generator, which can bias it upward (Zheng et al., 2023). This is especially
  true for the no-retrieval answers, which come from the same model's memory. Future work: validate the judge against a
  manual check of 30 answers.
* On a famous regulation, the generator already knows the answers (no_rag accuracy 1.00). The benefit of retrieval in
  accuracy should be measured on documents the model knows less well (amendments, national laws, internal policies).
* The test set is small (56 questions) and was written by a single author, so the confidence intervals are wide.
* The corpus has the GDPR only: no national laws, EDPB guidelines or case law.
* Questions are sent to Google, so the app is not suitable for confidential questions.
* The reranker adds ~1.2 s on CPU.

**Future work.** Run the stopwatch study prepared in `eval/gain.py` to quantify the human time saved. Map recitals to the articles they explain, which would fix failures 1–2. Add query translation to English
or a larger multilingual embedder (3). Add a local open-source generator for privacy (alternative G). Add EDPB guidelines
to the corpus. Validate the judge with a human-labelled sample.

## 8. Team and Roles

Must be identical to the shared Excel. This project was carried out by one student, who owns every technical component.

{{ROLES}}

## 9. References and AI Usage Statement

### References

1. Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS 2020*. https://arxiv.org/abs/2005.11401
2. Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*. https://doi.org/10.1561/1500000019
3. Karpukhin, V., Oğuz, B., Min, S., et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. *EMNLP 2020*. https://arxiv.org/abs/2004.04906
4. Wang, L., Yang, N., Huang, X., et al. (2024). Multilingual E5 Text Embeddings: A Technical Report. https://arxiv.org/abs/2402.05672
5. Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. *Proceedings of the 32nd International ACM SIGIR Conference*, 758–759. https://doi.org/10.1145/1571941.1572114
6. Nogueira, R., & Cho, K. (2019). Passage Re-ranking with BERT. https://arxiv.org/abs/1901.04085
7. Bonifacio, L., Jeronymo, V., Abonizio, H. Q., et al. (2021). mMARCO: A Multilingual Version of the MS MARCO Passage Ranking Dataset. https://arxiv.org/abs/2108.13897
8. Es, S., James, J., Espinosa Anke, L., & Schockaert, S. (2024). RAGAs: Automated Evaluation of Retrieval Augmented Generation. *Proceedings of EACL 2024: System Demonstrations*, 150–158. https://aclanthology.org/2024.eacl-demo.16/
9. Zheng, L., Chiang, W.-L., Sheng, Y., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *NeurIPS 2023 Datasets and Benchmarks*. https://arxiv.org/abs/2306.05685
10. Magesh, V., Surani, F., Dahl, M., Suzgun, M., Manning, C. D., & Ho, D. E. (2024). Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools. https://arxiv.org/abs/2405.20362
11. Liu, N. F., Lin, K., Hewitt, J., et al. (2024). Lost in the Middle: How Language Models Use Long Contexts. *Transactions of the ACL*, 12, 157–173. https://aclanthology.org/2024.tacl-1.9/
12. Gao, Y., Xiong, Y., Gao, X., et al. (2023). Retrieval-Augmented Generation for Large Language Models: A Survey. https://arxiv.org/abs/2312.10997
13. Regulation (EU) 2016/679 (General Data Protection Regulation). *Official Journal of the European Union*, L 119, 4.5.2016, p. 1–88. https://eur-lex.europa.eu/eli/reg/2016/679/oj

### AI Usage Statement

| Tool | What it was used for | Part of the project | Member | How the output was checked |
|---|---|---|---|---|
| Claude (Claude Code, Anthropic) | Generated the first version of the whole code base: chunker, indexing, hybrid retriever, reranking, Gemini generation, pipeline, Gradio UI, evaluation scripts | `src/`, `app.py`, `eval/*.py` | Mahmoud Shaban | Code executed end to end; app tested in the browser; generation path tested with a mocked LLM; reviewed by the author |
| Claude | Drafted the 56 test questions and reference answers | `eval/testset.jsonl` | Mahmoud Shaban | Gold articles checked automatically against the parsed GDPR text (key fact present in the gold article) |
| Claude | Suggested the literature list and summaries | Report §2, References | Mahmoud Shaban | Every reference checked on arXiv, ACL Anthology, the authors' PDF or the Crossref DOI registry; two details corrected (RAGAs title and pages; BM25 monograph cited by DOI) |
| Claude | Drew the architecture diagram | `docs/architecture.svg`, Report §4 | Mahmoud Shaban | Compared component by component with the code (model names, k values, where each part runs) |
| Claude | Drafted this report, the slide outline and the video script | Report, slides, video | Mahmoud Shaban | Every number traced to a file in `results/` produced by our own runs |
| Claude + Windows text-to-speech (Microsoft Zira voice) | Produced the 2-minute video: scripted a real browser session of the running app (Playwright screen recording, new questions typed live), wrote the narration and generated the voice, assembled slides + recording with ffmpeg | Video, `docs/video/` | Mahmoud Shaban | Spoken numbers generated from `results/` by the script; the demo part is a real recording of the running app answering new questions |
| Gemini 3.5 Flash-Lite | Part of the application (answer generator) and used as LLM judge in the evaluation | `src/generator.py`, `eval/eval_generation.py` | Mahmoud Shaban | Judge bias discussed in §7; judge reasons stored per answer in `results/generation_raw.jsonl` |

All retrieval numbers in this report were produced by our own runs of `eval/eval_retrieval.py` (see `results/`); no number was taken from an AI answer, a paper or a model card.
