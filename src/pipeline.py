"""End-to-end RAG pipeline: question -> retrieval -> Gemini answer -> grounding checks."""
import json
import time

from src import config
from src.generator import NOT_FOUND, Gemini, cited_sources
from src.retriever import Retriever

FAITH_PROMPT = """Question: {question}

Retrieved passages:
{passages}

Answer to check:
{answer}

Is every factual claim in the answer supported by the retrieved passages?
Return JSON: {{"faithful": 1 or 0, "unsupported_claims": [list of claims not supported], "reason": "one sentence"}}"""


class RAGPipeline:
    def __init__(self):
        self.retriever = Retriever()
        try:
            self.llm = Gemini()
            self.llm_error = None
        except RuntimeError as e:
            self.llm, self.llm_error = None, str(e)

    def ask(self, question: str, mode: str = "hybrid_rerank", verify: bool = False) -> dict:
        t0 = time.perf_counter()
        out = {"question": question, "mode": mode, "hits": [], "answer": "", "usage": {},
               "timing": {}, "citations": [], "abstained": False, "faithfulness": None}
        if mode != "no_rag":
            out["hits"] = self.retriever.search(question, mode=mode)
            out["timing"].update(self.retriever.last_timing)
        if self.llm is None:
            out["answer"] = f"LLM not available: {self.llm_error}"
            out["timing"]["total_s"] = time.perf_counter() - t0
            return out

        if mode == "no_rag":
            answer, usage = self.llm.answer_without_context(question)
        else:
            answer, usage = self.llm.answer_with_context(question, out["hits"])
        out["answer"], out["usage"] = answer, usage
        out["timing"]["llm_s"] = usage["latency_s"]
        out["abstained"] = NOT_FOUND in answer
        out["citations"] = cited_sources(answer)
        out["invalid_citations"] = [c for c in out["citations"] if c < 1 or c > len(out["hits"])]

        if verify and out["hits"] and not out["abstained"]:
            passages = "\n".join(f"[S{i}] {h.chunk['ref']}: {h.chunk['text']}" for i, h in enumerate(out["hits"], 1))
            text, u = self.llm._call("You are a strict fact-checker. Output JSON only.",
                                     FAITH_PROMPT.format(question=question, passages=passages, answer=answer),
                                     json_mode=True, model=config.GEMINI_JUDGE_MODEL)
            try:
                out["faithfulness"] = json.loads(text)
            except json.JSONDecodeError:
                out["faithfulness"] = {"faithful": None, "reason": text[:200]}
            out["timing"]["verify_s"] = u["latency_s"]
            out["usage"]["cost_usd"] += u["cost_usd"]
        out["timing"]["total_s"] = time.perf_counter() - t0
        return out
