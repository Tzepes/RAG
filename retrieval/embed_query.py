from ingest.embeder import embed_texts

def embed_query(query):
    return embed_texts([f"query: {query}"])

def retrieve(query, index, metadata, k=5):
    q_emb = embed_query(query)
    scores, indices = index.search(q_emb.numpy(), k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        results.append({
            "score": float(score),
            **metadata[idx]
        })
    return results

# SIM_THRESHOLD = 0.25

# query = "How does the Channel Attention mechanism work in RCAN?"

# results = retrieve(query)

# print("Retrieval results:")
# for res in results:
#     print(f"Score: {res['score']}, Paper ID: {res['paper_id']}")
    

# if results[0]["score"] < SIM_THRESHOLD:
#     return "No relevant information found in the dataset."