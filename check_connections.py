
import os
import sys
import time
from dotenv import load_dotenv

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)

print("Starting connectivity check...")
load_dotenv()

def check_groq():
    api_key = os.getenv("GROQ_API_KEY")
    print(f"\n[Groq Config] Key found: {bool(api_key)}")
    if not api_key:
        return

    try:
        from llama_index.llms.groq import Groq
        print("[Groq Connect] Initializing...")
        llm = Groq(
            model="llama-3.3-70b-versatile",
            api_key=api_key,
            timeout=10.0 # Short timeout for probe
        )
        
        start = time.time()
        print("[Groq Request] Sending 'Hello'...")
        response = llm.complete("Hello")
        elapsed = time.time() - start
        
        print(f"[Groq Result] SUCCESS in {elapsed:.2f}s")
        print(f"[Groq Output] {str(response)[:50]}...")
        
    except Exception as e:
        print(f"[Groq Result] FAILED: {str(e)}")

def check_hf():
    api_key = os.getenv("HUGGINGFACE_API_KEY")
    print(f"\n[HuggingFace Config] Key found: {bool(api_key)}")
    if not api_key:
        return

    try:
        from llama_index.llms.openai import OpenAI
        print("[HuggingFace Connect] Initializing (via OpenAI client)...")
        llm = OpenAI(
            model="gpt-3.5-turbo",
            api_key=api_key,
            api_base="https://api-inference.huggingface.co/models/mistralai/Mistral-Nemo-Instruct-2407/v1",
            timeout=10.0 # Short timeout for probe
        )
        
        start = time.time()
        print("[HuggingFace Request] Sending 'Hello'...")
        response = llm.complete("Hello")
        elapsed = time.time() - start
        
        print(f"[HuggingFace Result] SUCCESS in {elapsed:.2f}s")
        print(f"[HuggingFace Output] {str(response)[:50]}...")
        
    except Exception as e:
        print(f"[HuggingFace Result] FAILED: {str(e)}")

if __name__ == "__main__":
    try:
        check_groq()
        check_hf()
        print("\nConnectivity check complete.")
    except KeyboardInterrupt:
        print("\nCheck interrupted.")
