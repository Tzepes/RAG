import semchunk
from os import listdir
from ingest.pdf_parser import read_pdfs_in_directory
from ingest.chunker import chunk_documents
from ingest.embeder import embed_texts

import faiss
import numpy as np

pdfs_dir = "data/pdfs/"

# Sort PDFs alphabetically by filename
pdf_files = sorted(listdir(pdfs_dir))

print("Reading PDFs from directory...")
documents = read_pdfs_in_directory()
print("Chunking documents...")
chunked_documents = chunk_documents(documents)

texts = [f"passage: {c['text']}" for c in chunked_documents]

lengths = [len(c["text"].split()) for c in chunked_documents]

print("Chunks:", len(lengths))
print("Min:", min(lengths))
print("Max:", max(lengths))
print("Mean:", sum(lengths) / len(lengths))

print("Embedding chunks...")

embeddings = embed_texts(texts)

assert embeddings.shape[1] == 768, "Embedding size should be 768"
print("Embeddings shape:", embeddings.shape)


# Create a FAISS index and add embeddings
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)

index.add(embeddings.numpy())

# create file if not exists
import os
os.makedirs("data/index", exist_ok=True)
faiss.write_index(index, "data/index/faiss.index")

import json
with open("data/index/metadata.json", "w") as f:
    json.dump(chunked_documents, f, indent=2)