# get FAISS from data/index/faiss.index and verify it
import faiss
import json
import numpy as np

### Indexing tests

index = faiss.read_index("data/index/faiss.index")

print("Index size:", index.ntotal)
# print("Number of chunks:", len(chunked_documents))

#throw error if missmatch between index.ntotal and len(chunked_documents)
# assert index.ntotal == len(chunked_documents), "Index size does not match number of chunked documents"


print("Index dim:", index.d)
# print("Embedding dim:", embeddings.shape[1])

# throw error if missmatch between index.d and embeddings.shape[1]
# assert index.d == embeddings.shape[1], "Index dimension does not match embedding dimension"

faiss.write_index(index, "faiss.index")
loaded = faiss.read_index("faiss.index")

assert loaded.ntotal == index.ntotal
assert loaded.d == index.d


### Retrival tests
# i = 10
# query_embedding = embeddings[i:i+1].numpy()

# scores, indices = index.search(query_embedding, 5)

# print("Top index:", indices[0][0])
# print("Top score:", scores[0][0])


### Semantic retrieval test
# for idx, score in zip(indices[0], scores[0]):
#     print(score, chunked_documents[idx]["paper_id"])


