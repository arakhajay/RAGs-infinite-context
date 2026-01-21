
import os
import time
import sys
from dotenv import load_dotenv

print("Loading .env...", flush=True)
load_dotenv()

print("Importing Groq...", flush=True)
from llama_index.llms.groq import Groq
print("Importing OpenAI (for HF)...", flush=True)
from llama_index.llms.openai import OpenAI

def test_groq():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("SKIP: Groq API key not found", flush=True)
        return

    print("\n--- Testing Groq Latency ---", flush=True)
    try:
        llm = Groq(model="llama-3.3-70b-versatile", api_key=api_key)
        start = time.time()
        print("Sending request to Groq...", flush=True)
        response = llm.complete("Hi")
        elapsed = time.time() - start
        print(f"Groq Response: {str(response)[:50]}...", flush=True)
        print(f"Groq Time: {elapsed:.2f}s", flush=True)
    except Exception as e:
        print(f"Groq Failed: {e}", flush=True)

def test_hf():
    api_key = os.getenv("HUGGINGFACE_API_KEY")
    if not api_key:
        print("SKIP: HF API key not found", flush=True)
        return

    print("\n--- Testing HuggingFace Latency ---", flush=True)
    try:
        # Configuration as per llm_manager.py
        llm = OpenAI(
            model="gpt-3.5-turbo",
            api_key=api_key,
            api_base="https://api-inference.huggingface.co/models/mistralai/Mistral-Nemo-Instruct-2407/v1"
        )
        start = time.time()
        print("Sending request to HuggingFace...", flush=True)
        response = llm.complete("Hi")
        elapsed = time.time() - start
        print(f"HF Response: {str(response)[:50]}...", flush=True)
        print(f"HF Time: {elapsed:.2f}s", flush=True)
    except Exception as e:
        print(f"HF Failed: {e}", flush=True)

if __name__ == "__main__":
    print("Starting tests...", flush=True)
    test_groq()
    test_hf()
