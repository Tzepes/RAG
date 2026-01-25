from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client()

response = client.models.generate_content(
    model="gemini-3-flash-preview",
    contents="Explain the Channel Attention mechanism in RCAN.",
)

# print(response.text)