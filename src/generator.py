"""Answer generation and LLM-as-judge with Google Gemini (google-genai SDK)."""
import json
import re
import time

from google import genai
from google.genai import types

from src import config

NOT_FOUND = "NOT_IN_GDPR"

RAG_SYSTEM = f"""You are a GDPR assistant for developers and small businesses.
Answer ONLY from the numbered GDPR passages provided. Rules:
- Every sentence that states a rule must end with its source tag, e.g. [S2].
- Quote numbers, deadlines and amounts exactly as written in the passages.
- If the passages do not contain the answer, reply exactly: {NOT_FOUND}
- Do not use outside knowledge. Do not give legal advice beyond what the text says.
- Answer in the same language as the question. Be concise (max ~150 words)."""

NO_RAG_SYSTEM = f"""You are a GDPR assistant for developers and small businesses.
Answer the question from your own knowledge of the EU General Data Protection Regulation (EU) 2016/679,
citing article numbers where you can. If the question is not about the GDPR, reply exactly: {NOT_FOUND}
Answer in the same language as the question. Be concise (max ~150 words)."""

JUDGE_PROMPT = """You are grading a GDPR question-answering system.

Question: {question}
Reference answer (ground truth written by the team): {reference}
System answer: {answer}
{context_block}
Return a JSON object with:
"correct": 1 if the system answer agrees with the reference on the key facts (numbers, conditions, article), else 0.
"faithful": 1 if every factual claim in the system answer is supported by the retrieved passages, else 0. Use null if no passages are given.
"reason": one short sentence."""


class Gemini:
    def __init__(self, model: str | None = None):
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self.model = model or config.GEMINI_MODEL

    def _call(self, system: str, prompt: str, json_mode: bool = False, model: str | None = None):
        cfg = types.GenerateContentConfig(
            system_instruction=system, temperature=0.0,
            response_mime_type="application/json" if json_mode else None,
        )
        if "2.5-flash" in (model or self.model):  # disable "thinking" for lower latency/cost
            cfg.thinking_config = types.ThinkingConfig(thinking_budget=0)
        cfg.http_options = types.HttpOptions(timeout=90_000)  # ms; avoid hanging requests
        for attempt in range(6):
            try:
                t0 = time.perf_counter()
                resp = self.client.models.generate_content(model=model or self.model, contents=prompt, config=cfg)
                latency = time.perf_counter() - t0
                break
            except Exception as e:  # rate limits on the free tier -> back off and retry
                if attempt == 5 or not re.search(r"429|503|RESOURCE_EXHAUSTED|UNAVAILABLE", str(e)):
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))
        u = resp.usage_metadata
        tin = (u.prompt_token_count or 0) if u else 0
        tout = ((u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)) if u else 0
        cost = tin / 1e6 * config.PRICE_IN_PER_M + tout / 1e6 * config.PRICE_OUT_PER_M
        return (resp.text or "").strip(), {"latency_s": latency, "tokens_in": tin, "tokens_out": tout, "cost_usd": cost}

    def answer_with_context(self, question: str, hits) -> tuple[str, dict]:
        blocks = [f"[S{i}] {h.chunk['ref']} - {h.chunk['title']}\n{h.chunk['text']}" for i, h in enumerate(hits, 1)]
        prompt = "GDPR passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
        return self._call(RAG_SYSTEM, prompt)

    def answer_without_context(self, question: str) -> tuple[str, dict]:
        return self._call(NO_RAG_SYSTEM, f"Question: {question}")

    def judge(self, question: str, reference: str, answer: str, hits=None) -> dict:
        ctx = ""
        if hits:
            ctx = "Retrieved passages:\n" + "\n".join(f"[S{i}] {h.chunk['ref']}: {h.chunk['text']}" for i, h in enumerate(hits, 1))
        text, usage = self._call("You are a strict, careful grader. Output JSON only.",
                                 JUDGE_PROMPT.format(question=question, reference=reference, answer=answer, context_block=ctx),
                                 json_mode=True, model=config.GEMINI_JUDGE_MODEL)
        try:
            out = json.loads(text)
        except json.JSONDecodeError:
            out = {"correct": None, "faithful": None, "reason": f"unparseable judge output: {text[:100]}"}
        out["judge_usage"] = usage
        return out


CITE_GROUP = re.compile(r"\[(\s*S\d+(?:\s*[,;]\s*S?\d+)*\s*)\]")


def cited_sources(answer: str) -> list[int]:
    """Source numbers cited as [S1], [S1, S2] or [S1; S3]."""
    nums = set()
    for group in CITE_GROUP.findall(answer):
        nums.update(int(n) for n in re.findall(r"\d+", group))
    return sorted(nums)
