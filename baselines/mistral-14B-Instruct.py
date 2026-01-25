from huggingface_hub import InferenceClient
from dotenv import load_dotenv
import os

load_dotenv()

client = InferenceClient(api_key=os.environ["HF_API_KEY"])

def llm_only_answer(query: str):
    completion = client.chat.completions.create(
        model="mistralai/Ministral-3-8B-Instruct-2512",
        messages=[
            {"role": "system", "content": "You are an expert in image super-resolution."},
            {"role": "user", "content": query}
        ],
        max_tokens=300
    )
    return completion.choices[0].message["content"]

print(llm_only_answer("Explain the Channel Attention mechanism in RCAN.")) 