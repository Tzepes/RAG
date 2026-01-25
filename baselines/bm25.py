import json
from rank_bm25 import BM25Okapi
import re

CHUNKS_PATH = "data/index/metadata.json"

def tokenize(text):
    return re.findall(r"\w+", text.lower())

with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

corpus = [tokenize(c["text"]) for c in chunks]
bm25 = BM25Okapi(corpus)

def bm25_retrieve(query, top_k=5):
    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    ranked = sorted(
        enumerate(scores),
        key=lambda x: x[1],
        reverse=True
    )[:top_k]

    results = []
    for idx, score in ranked:
        if score <= 0:
            continue
        results.append({
            "score": float(score),
            "text": chunks[idx]["text"],
            "source": chunks[idx]["paper_id"],
            "page": chunks[idx]["page"]
        })

    return results