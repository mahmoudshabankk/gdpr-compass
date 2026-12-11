"""Embed the chunks with multilingual-E5 and store them in a persistent ChromaDB collection.

Run:  python -m src.index
"""
import json
import time

import chromadb
from sentence_transformers import SentenceTransformer

from src import config


def load_chunks() -> list[dict]:
    with open(config.CHUNKS_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def passage_text(c: dict) -> str:
    """Text that is embedded/indexed: title header + body."""
    return f"{c['title']}. {c['text']}"


def build():
    chunks = load_chunks()
    model = SentenceTransformer(config.EMBED_MODEL, device="cpu")
    t0 = time.perf_counter()
    # E5 models expect the "passage: " / "query: " prefixes.
    emb = model.encode([f"passage: {passage_text(c)}" for c in chunks], batch_size=32,
                       normalize_embeddings=True, show_progress_bar=True)
    t_embed = time.perf_counter() - t0

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        client.delete_collection(config.CHROMA_COLLECTION)
    except Exception:
        pass
    col = client.create_collection(config.CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"},
                                   embedding_function=None)
    meta = [{k: (v if v is not None else -1) for k, v in c.items() if k in ("type", "article", "recital", "paragraph", "ref", "title")}
            for c in chunks]
    for i in range(0, len(chunks), 256):
        col.add(ids=[c["id"] for c in chunks[i:i + 256]], embeddings=emb[i:i + 256].tolist(),
                documents=[c["text"] for c in chunks[i:i + 256]], metadatas=meta[i:i + 256])
    print(f"Indexed {col.count()} chunks into Chroma at {config.CHROMA_DIR} "
          f"(dim={emb.shape[1]}, embedding time {t_embed:.1f}s on CPU)")


if __name__ == "__main__":
    build()
