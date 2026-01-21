
import os
import time
from dotenv import load_dotenv
from llama_index.llms.openai import OpenAI

# Load env to get key
load_dotenv()
api_key = os.getenv("PERPLEXITY_API_KEY")

print(f"Testing Perplexity Connection...")
print(f"API Key present: {bool(api_key)}")

if not api_key:
    print("❌ No API Key found.")
    exit(1)

try:
    # Perplexity 'sonar-reasoning'
    llm = OpenAI(
        model="sonar-reasoning", 
        api_key=api_key,
        api_base="https://api.perplexity.ai",
        timeout=30.0 
    )
    
    start = time.time()
    print("Sending 'Hello' to Perplexity...")
    response = llm.complete("Hello. Just say 'Hi' back.")
    elapsed = time.time() - start
    
    print(f"✅ Success! Response time: {elapsed:.2f}s")
    print(f"Response: {response}")

except Exception as e:
    with open("pplx_log.txt", "w") as f:
        f.write(f"FAILED: {e}")
    print(f"❌ Failed: {e}")

else:
    with open("pplx_log.txt", "w") as f:
        f.write(f"SUCCESS: {response}")
