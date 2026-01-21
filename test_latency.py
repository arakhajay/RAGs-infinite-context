
import os
import time
import asyncio
from dotenv import load_dotenv
from llama_index.llms.groq import Groq
from llama_index.llms.openai import OpenAI

load_dotenv()

async def test_groq():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("SKIP: Groq API key not found")
        return

    print("\n--- Testing Groq Latency ---")
    try:
        llm = Groq(model="llama-3.3-70b-versatile", api_key=api_key)
        start = time.time()
        print("Sending request to Groq...")
        # Simple short prompt
        response = await llm.acomplete("Hi")
        elapsed = time.time() - start
        print(f"Groq Response: {str(response)[:50]}...")
        print(f"Groq Time: {elapsed:.2f}s")
    except Exception as e:
        print(f"Groq Failed: {e}")

async def test_hf():
    api_key = os.getenv("HUGGINGFACE_API_KEY")
    if not api_key:
        print("SKIP: HF API key not found")
        return

    print("\n--- Testing HuggingFace Latency ---")
    try:
        # Configuration as per llm_manager.py
        llm = OpenAI(
            model="gpt-3.5-turbo",
            api_key=api_key,
            api_base="https://api-inference.huggingface.co/models/mistralai/Mistral-Nemo-Instruct-2407/v1"
        )
        start = time.time()
        print("Sending request to HuggingFace...")
        response = await llm.acomplete("Hi")
        elapsed = time.time() - start
        print(f"HF Response: {str(response)[:50]}...")
        print(f"HF Time: {elapsed:.2f}s")
    except Exception as e:
        print(f"HF Failed: {e}")

async def main():
    await test_groq()
    await test_hf()

if __name__ == "__main__":
    asyncio.run(main())
