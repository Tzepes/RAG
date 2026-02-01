import json
import faiss
import torch
from sentence_transformers import SentenceTransformer
import numpy as np
import os

# ---------------------------
# Configuration
# ---------------------------
os.environ["TRANSFORMERS_VERBOSITY"] = "error" # suppress warnings
INDEX_PATH = "data/index/faiss.index"
CHUNKS_PATH = "data/index/metadata.json"
EMBEDDING_MODEL = "intfloat/e5-base-v2"
PROMPT_TEMPLATE_PATH = "prompt.txt"
TOP_K = 5
MAX_CHUNKS = 4
SIM_THRESHOLD = 0.75  # cosine similarity
MAX_CHARS_PER_CHUNK = 1200

# ---------------------------
# Load FAISS index
# ---------------------------
index = faiss.read_index(INDEX_PATH)


# ---------------------------
# Load chunk metadata
# ---------------------------
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)
    
# ---------------------------
# Load embedding model
# ---------------------------
embedding_model = SentenceTransformer(EMBEDDING_MODEL)

# ---------------------------
# Query function
# ---------------------------
def retrieve(query: str):
    
    print(f"Retrieving for query: {query}")
    
    query = f"query: {query}"

    # Embed
    query_emb = embedding_model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # FAISS expects shape (1, dim)
    query_emb = np.expand_dims(query_emb, axis=0)

    # Search
    scores, indices = index.search(query_emb, TOP_K)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        if score >= SIM_THRESHOLD:
            results.append({
                "score": float(score),
                "text": chunks[idx]["text"],
                "source": chunks[idx]["paper_id"],
                "page": chunks[idx]["page"]
            })

    return results

def select_chunks(results):
    selected = results[:MAX_CHUNKS]
    
    print(f"Selected {len(selected)} chunks for context block.")

    cleaned = []
    for r in selected:
        cleaned.append({
            "text": r["text"][:MAX_CHARS_PER_CHUNK],
            "source": r["source"],
            "page": r["page"],
            "score": r["score"]
        })

    return cleaned

def build_context_block(chunks):
    context_blocks = []
    
    print("Building context block from chunks")

    for c in chunks:
        block = (
            f"[Source: {c['source']}, page {c['page']}]\n"
            f"{c['text'].strip()}"
        )
        context_blocks.append(block)

    return "\n\n".join(context_blocks)

def get_prompt_from_path(path):
    print(f"Loading prompt template")
    with open(path, "r", encoding="utf-8") as f:
        prompt = f.read().strip()
    return prompt

def build_prompt(system_prompt: str, question: str, context: str) -> str:
    return f"""{system_prompt}

Question:
{question}

Context:
{context}
"""

# test_query = "What's the Channel Attention mechanism in RCAN?"

# results = retrieve(test_query)
# If no results found, return a default message
# if len(results) == 0:
#     return "The answer is not present in the dataset."

# print("\nRetrieved Chunks:\n")
# for i, r in enumerate(results):
#     print(f"[{i+1}] Score: {r['score']:.3f}")
#     print(f"Source: {r['source']} (page {r['page']})")
#     print(r["text"][:500])
#     print("-" * 80)

# selected = select_chunks(results)
# context = build_context_block(selected)
# prompt = get_prompt_from_path(PROMPT_TEMPLATE_PATH)
# final_prompt = prompt.replace("{context}", context).replace("{question}", test_query)
# final_prompt = build_prompt(prompt, test_query, context)

# print("\nContext Block:\n")
# print(context)

# print("\nFinal Prompt:\n")
# print(final_prompt)

# # ---------------------------
# # Interactive query
# # ---------------------------
# if __name__ == "__main__":
#     while True:
#         query = input("\nEnter SR question (or 'exit'): ")
#         if query.lower() == "exit":
#             break

#         results = retrieve(query)

#         print("\nRetrieved Chunks:\n")
#         for i, r in enumerate(results):
#             print(f"[{i+1}] Score: {r['score']:.3f}")
#             print(f"Source: {r['source']} (page {r['page']})")
#             print(r["text"][:500])
#             print("-" * 80)


# feed the final prompt into the mistral-7b-instruct model for answer generation

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Windows local model
MODEL_PATH = r"G:\models\mistral-7B-v0.3" 

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
generation_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="cuda" if torch.cuda.is_available() else "auto"
)

def generate_answer(prompt: str, max_new_tokens=256):
    print("Generating answer...")
    inputs = tokenizer(prompt, return_tensors="pt").to(generation_model.device)

    with torch.no_grad():
        outputs = generation_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id, 
            pad_token_id=tokenizer.eos_token_id
        )

    # Only decode newly generated tokens
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

# answer = generate_answer(final_prompt)

# print("ANSWER:\n")
# print(answer)