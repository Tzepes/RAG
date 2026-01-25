from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

def gpt_answer(question):
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "You are an expert in image super-resolution."},
            {"role": "user", "content": question}
        ],
        temperature=0.0
    )
    return response.choices[0].message.content.strip()


# print(gpt_answer("Explain the Channel Attention mechanism in RCAN."))