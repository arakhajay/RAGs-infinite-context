
import os
import sys
import time
from dotenv import load_dotenv

LOG_FILE = "connection_results.log"

def log(msg):
    print(msg, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

# Clear log file
with open(LOG_FILE, "w") as f:
    f.write("Starting connectivity check...\n")

print("Starting connectivity check...", flush=True)
load_dotenv()

def check_groq():
    api_key = os.getenv("GROQ_API_KEY")
    log(f"\n[Groq Config] Key found: {bool(api_key)}")
    if not api_key:
        return

    try:
        from llama_index.llms.groq import Groq
        log("[Groq Connect] Initializing...")
        llm = Groq(
            model="llama-3.3-70b-versatile",
            api_key=api_key,
            timeout=10.0
        )
        
        start = time.time()
        log("[Groq Request] Sending 'Hello'...")
        response = llm.complete("Hello")
        elapsed = time.time() - start
        
        log(f"[Groq Result] SUCCESS in {elapsed:.2f}s")
        log(f"[Groq Output] {str(response)[:50]}...")
        
    except Exception as e:
        log(f"[Groq Result] FAILED: {str(e)}")

def check_hf():
    api_key = os.getenv("HUGGINGFACE_API_KEY")
    log(f"\n[HuggingFace Config] Key found: {bool(api_key)}")
    if not api_key:
        return

    try:
        from llama_index.llms.openai import OpenAI
        log("[HuggingFace Connect] Initializing (via OpenAI client)...")
        llm = OpenAI(
            model="gpt-3.5-turbo",
            api_key=api_key,
            api_base="https://api-inference.huggingface.co/models/mistralai/Mistral-Nemo-Instruct-2407/v1",
            timeout=10.0
        )
        
        start = time.time()
        log("[HuggingFace Request] Sending 'Hello'...")
        response = llm.complete("Hello")
        elapsed = time.time() - start
        
        log(f"[HuggingFace Result] SUCCESS in {elapsed:.2f}s")
        log(f"[HuggingFace Output] {str(response)[:50]}...")
        
    except Exception as e:
        log(f"[HuggingFace Result] FAILED: {str(e)}")

if __name__ == "__main__":
    try:
        check_groq()
        check_hf()
        log("\nConnectivity check complete.")
    except KeyboardInterrupt:
        log("\nCheck interrupted.")
