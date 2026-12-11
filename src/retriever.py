"""Retrieval: BM25 (sparse), multilingual-E5 + ChromaDB (dense), Reciprocal Rank Fusion
(hybrid) and a cross-encoder reranker.

Modes
-----
bm25           sparse only
dense          dense only
hybrid         BM25 + dense fused with RRF
hybrid_rerank  hybrid candidates reranked by a cross-encoder   (default / chosen system)
"""
import re
import time
from dataclasses import dataclass, field

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src import config
from src.index import load_chunks, passage_text

MODES = ["hybrid_rerank", "hybrid", "dense", "bm25"]

STOP = set("""a an and are as at be by can do does for from has have how i if in into is it its
may must of on or shall should that the their them there these this to under was what when where
which who whom why will with within without would my our we you your""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOP]


@dataclass
class Hit:
    chunk: dict
    score: float
    ranks: dict = field(default_factory=dict)  # rank of this chunk in each retriever


class Retriever:
    def __init__(self, load_reranker: bool = True):
        self.chunks = load_chunks()
        self.by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(passage_text(c)) for c in self.chunks])
        self.embedder = SentenceTransformer(config.EMBED_MODEL, device="cpu")
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.col = client.get_collection(config.CHROMA_COLLECTION, embedding_function=None)
        self.reranker = CrossEncoder(config.RERANK_MODEL, device="cpu") if load_reranker else None
        self.last_timing = {}

    # ---- individual retrievers -------------------------------------------
    def search_bm25(self, query: str, n: int) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:n]
        return [(self.chunks[i]["id"], float(scores[i])) for i in top]

    def search_dense(self, query: str, n: int) -> list[tuple[str, float]]:
        q = self.embedder.encode([f"query: {query}"], normalize_embeddings=True)[0].tolist()
        res = self.col.query(query_embeddings=[q], n_results=n)
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

    # ---- main entry point ------------------------------------------------
    def search(self, query: str, mode: str = "hybrid_rerank", k: int = config.TOP_K) -> list[Hit]:
        n = config.CANDIDATES_PER_RETRIEVER
        t = {}
        t0 = time.perf_counter()
        if mode == "bm25":
            hits = [Hit(self.by_id[i], s, {"bm25": r + 1}) for r, (i, s) in enumerate(self.search_bm25(query, k))]
            t["bm25_s"] = time.perf_counter() - t0
        elif mode == "dense":
            hits = [Hit(self.by_id[i], s, {"dense": r + 1}) for r, (i, s) in enumerate(self.search_dense(query, k))]
            t["dense_s"] = time.perf_counter() - t0
        else:
            sparse = self.search_bm25(query, n)
            t1 = time.perf_counter()
            dense = self.search_dense(query, n)
            t2 = time.perf_counter()
            t["bm25_s"], t["dense_s"] = t1 - t0, t2 - t1
            fused: dict[str, Hit] = {}
            for name, lst in (("bm25", sparse), ("dense", dense)):
                for r, (cid, _) in enumerate(lst):
                    h = fused.setdefault(cid, Hit(self.by_id[cid], 0.0))
                    h.score += 1.0 / (config.RRF_K + r + 1)
                    h.ranks[name] = r + 1
            hits = sorted(fused.values(), key=lambda h: -h.score)
            if mode == "hybrid_rerank":
                t3 = time.perf_counter()
                cands = hits[: 2 * n]
                scores = self.reranker.predict([(query, passage_text(h.chunk)) for h in cands], batch_size=16)
                for h, s in zip(cands, scores):
                    h.ranks["rrf"] = hits.index(h) + 1
                    h.score = float(s)
                hits = sorted(cands, key=lambda h: -h.score)
                t["rerank_s"] = time.perf_counter() - t3
            hits = hits[:k]
        t["retrieval_total_s"] = time.perf_counter() - t0
        self.last_timing = t
        return hits


def article_ranking(hits: list[Hit]) -> list[str]:
    """Collapse chunk hits to an ordered list of unique source ids ('A17', 'R32')."""
    seen = []
    for h in hits:
        c = h.chunk
        key = f"A{c['article']}" if c["type"] == "article" else f"R{c['recital']}"
        if key not in seen:
            seen.append(key)
    return seen
