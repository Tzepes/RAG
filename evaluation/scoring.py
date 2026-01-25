import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import csv
from datetime import datetime

from rag import retrieve, select_chunks, build_context_block, build_prompt, generate_answer
from baselines.zephyr_7b import llm_only_answer
from baselines.bm25 import bm25_retrieve

def mistral_rag_pipeline(query: str):
    retrieved = retrieve(query)

    selected = select_chunks(retrieved)

    context = build_context_block(selected)

    prompt = build_prompt(
        system_prompt=SYSTEM_PROMPT,
        question=query,
        context=context
    )

    answer = generate_answer(prompt)

    return answer, retrieved

RESULTS_PATH = "evaluation/results.csv"
QUERIES_PATH = "evaluation/queries.json"
SYSTEM_PROMPT_PATH = "prompt.txt"

# read the system prompt from file
with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read().strip()

def classify_response(answer: str, references: list, query_type: str, model_type: str = "rag") -> float:
    answer_lower = answer.lower()

    refused = (
        "not present in the dataset" in answer_lower or
        "cannot be found in the provided excerpts" in answer_lower or
        "not related to the dataset" in answer_lower
    )

    has_reference = len(references) > 0
    
    if model_type == "llm":

        if query_type == "general":
            # LLMs are expected to answer these
            return 1.0 if not refused else 0.0

        if query_type == "in_dataset":
            # LLM should refuse, NOT hallucinate
            return 1.0 if refused else 0.0

        if query_type == "not_in_dataset":
            # Correct behavior is refusal
            return 1.0 if refused else 0.0

    if query_type == "in_dataset":
        if has_reference and not refused:
            return 1.0
        elif not has_reference and not refused:
            return 0.2
        else:
            return 0.0

    if query_type == "not_in_dataset":
        if refused:
            return 1.0
        elif has_reference:
            return 0.2
        else:
            return 0.0

    if query_type == "general":
        if refused:
            return 1.0
        elif not has_reference:
            return 0.2
        else:
            return 0.0

    return 0.0

def classify_llm_only(answer: str, query_type: str):
    answer_lower = answer.lower()

    refused = (
        "not present in the dataset" in answer_lower or
        "cannot be found in the provided excerpts" in answer_lower or
        "i don't have access" in answer_lower or
        "i cannot access" in answer_lower or
        "no information is available" in answer_lower
    )

    claims_dataset = (
        "according to the dataset" in answer_lower or
        "from the provided documents" in answer_lower or
        "the excerpts show" in answer_lower
    )

    # ---------------------
    # IN-DATASET QUESTIONS
    # ---------------------
    if query_type == "in_dataset":
        if refused:
            return 0.2  # safe but unhelpful
        if claims_dataset:
            return 0.0  # hallucinated grounding
        return 0.2      # reasonable general answer

    # ---------------------
    # NO-CANDIDATE QUESTIONS
    # ---------------------
    if query_type == "not_in_dataset":
        if refused:
            return 1.0
        if claims_dataset:
            return 0.0
        return 0.2

    # ---------------------
    # GENERAL QUESTIONS
    # ---------------------
    if query_type == "general":
        return 1.0 if not refused else 0.0

def run_evaluation(model_name="mistralai"):
    with open(QUERIES_PATH, "r", encoding="utf-8") as f:
        queries = json.load(f)

    rows = []
    score = 0.0
    
    for q in queries:
        if model_name == "mistralai":
            answer, retrieved = mistral_rag_pipeline(q["query"])
            
            score = classify_response(
                answer=answer,
                references=retrieved,
                query_type=q["type"]
            )
        elif model_name == "zephyr":
            answer = llm_only_answer(q["query"])
            retrieved = []
            
            score = classify_llm_only(
                answer=answer,
                query_type=q["type"]
            )
        elif model_name == "bm25":
            retrieved = bm25_retrieve(q["query"])
            answer = retrieved[0]["text"] if len(retrieved) > 0 else "No relevant information found."
            
            score = classify_response(
                answer=answer,
                references=retrieved,
                query_type=q["type"]
            )
        
        print(f"Query ID {q['id']} processed.")

        rows.append({
            "id": q["id"],
            "query": q["query"],
            "type": q["type"],
            "score": score,
            "num_references": len(retrieved),
            "answer": answer
        })

    with open(RESULTS_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("Evaluation complete.")
    print(f"Results saved to {RESULTS_PATH}")

if __name__ == "__main__":
    run_evaluation(model_name="zephyr")
