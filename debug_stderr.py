
import os
import sys
import time
from dotenv import load_dotenv

sys.stderr.write("Starting stderr test...\n")
load_dotenv()

sys.stderr.write("Importing modules...\n")
try:
    from llama_index.llms.groq import Groq
    from llama_index.llms.openai import OpenAI
    sys.stderr.write("Imports successful.\n")
except Exception as e:
    sys.stderr.write(f"Import failed: {e}\n")

if __name__ == "__main__":
    sys.stderr.write("Done.\n")
