# GDPR Compass – a domain-specific RAG assistant for the GDPR

SWE015 Introduction to Large Language Models – Final Project, **Topic 1: Domain-Specific RAG Assistant**.

GDPR Compass answers questions about the EU General Data Protection Regulation (Regulation (EU) 2016/679)
in English, Turkish or Arabic. It answers **only from retrieved passages of the official text**, cites the article
for every statement, shows the source passages, and declines questions the GDPR does not answer.

## Demo video (2 min)

[![GDPR Compass demo video](https://img.youtube.com/vi/J8PkZtW9hgM/hqdefault.jpg)](https://youtu.be/J8PkZtW9hgM)

▶ https://youtu.be/J8PkZtW9hgM · Report: [docs/build/report.pdf](docs/build/report.pdf) · Slides: [docs/build/presentation.pdf](docs/build/presentation.pdf)

## Architecture

![architecture](docs/architecture.svg)

| Component | Choice | Runs |
|---|---|---|
| Corpus | Official GDPR XHTML, EU Publications Office (CELEX 32016R0679): 99 articles + 173 recitals | `data/raw/` |
| Chunking | Structure-aware: one chunk per article paragraph / recital, ≤220 words, title header → 626 chunks | local |
| Embeddings | `intfloat/multilingual-e5-small` (open-source, FP32) | local CPU |
| Vector DB | ChromaDB, persistent, cosine HNSW | local |
| Sparse search | BM25 (`rank-bm25`) | local CPU |
| Hybrid | Reciprocal Rank Fusion (k = 60) of BM25 top-20 + dense top-20 | local CPU |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (open-source, multilingual, FP32) | local CPU |
| Generator | Gemini 3.5 Flash-Lite (Google Gemini API, commercial), temperature 0 | Google cloud |
| Hallucination check | Gemini as faithfulness judge over the retrieved passages | Google cloud |
| UI | Gradio | local, browser |

## Setup

Requires Python 3.10–3.12 and a free Gemini API key from <https://aistudio.google.com/apikey>.

```bash
git clone <this-repo> && cd rag-assistant
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env   — then put your key in .env
```

> Windows: if you get `DLL load failed … The filename or extension is too long`, create the virtual
> environment in a short path (e.g. `python -m venv C:\venvs\gdpr`) or enable long paths.

## Run (single command)

```bash
python app.py
```

Open <http://127.0.0.1:7860>. On the first start the app builds the chunks and the Chroma index
(~30 s; the two open-source models, ~0.9 GB in total, are downloaded once from the Hugging Face Hub).
Without a key the app still shows the retrieved passages, but gives no answers.

## Evaluation

```bash
python -m eval.eval_retrieval                 # retrieval quality of 4 methods, no key needed
python -m eval.eval_generation                # answers + LLM judge for hybrid_rerank, bm25, no_rag (needs key)
python -m eval.gain --hourly-cost 25          # optional: time saved from a stopwatch study (fill eval/manual_timing.csv first)
```

* Test set: `eval/testset.jsonl` – 50 answerable questions (38 direct, 7 paraphrased/scenario, 5 Turkish/Arabic),
  each with gold article(s) and a reference answer, plus 6 questions the GDPR does not answer.
* Results are written to `results/`.

## Repository layout

```
app.py                 Gradio interface (entry point)
src/config.py          settings (models, k, prices) – overridable in .env
src/ingest.py          XHTML -> structure-aware chunks
src/index.py           embeddings -> ChromaDB
src/retriever.py       BM25, dense, RRF hybrid, cross-encoder rerank
src/generator.py       Gemini answer generation + LLM judge
src/pipeline.py        end-to-end RAG pipeline with grounding checks
eval/                  test set, retrieval/generation evaluation, gain calculation
results/               measured results
docs/                  architecture diagram, report, slides, video script
```

## Data source and licence

GDPR text © European Union, https://eur-lex.europa.eu/eli/reg/2016/679/oj — reuse is authorised under
Commission Decision 2011/833/EU. Only official EU documents are used; no personal data.

Not legal advice.
