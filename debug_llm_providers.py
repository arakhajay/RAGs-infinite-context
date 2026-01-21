
import os
import sys
from dotenv import load_dotenv

load_dotenv()

print("--- Checking HuggingFaceInferenceAPI Import ---")
try:
    from llama_index.llms.huggingface import HuggingFaceInferenceAPI
    print("SUCCESS: HuggingFaceInferenceAPI found.")
except ImportError as e:
    print(f"FAILED: {e}")

print("\n--- Checking OpenAI Client with HF Endpoint ---")
from llama_index.llms.openai import OpenAI

hf_key = os.getenv("HUGGINGFACE_API_KEY")
if not hf_key:
    print("Error: HUGGINGFACE_API_KEY not found in .env")
else:
    print(f"Key found: {hf_key[:5]}...")
    
    # Test 1: Using Model Name that triggers validation error?
    model_name = "mistralai/Mistral-Nemo-Instruct-2407"
    api_base = f"https://api-inference.huggingface.co/models/{model_name}/v1"
    
    print(f"Testing with model='{model_name}' and api_base='{api_base}'")
    try:
        llm = OpenAI(model=model_name, api_key=hf_key, api_base=api_base)
        # We need to trigger a call to see if validation happens at init or call time
        # Usually checking 'complete' or simple instantiation isn't enough if validation is lazy, 
        # but the error seen by user suggests it happens early or during validation check 
        
        # NOTE: If OpenAI class validates model enum, it might fail here or on .complete()
        print("Initialization successful. Attempting completion...")
        try:
            resp = llm.complete("Hello")
            print(f"SUCCESS: Response: {resp}")
        except Exception as e:
            print(f"FAILED during completion: {e}")
            
    except Exception as e:
        print(f"FAILED during init: {e}")

    # Test 2: Using 'gpt-3.5-turbo' as dummy name
    print(f"\nTesting with model='gpt-3.5-turbo' (dummy) and api_base='{api_base}'")
    try:
        llm = OpenAI(model="gpt-3.5-turbo", api_key=hf_key, api_base=api_base)
        print("Initialization successful. Attempting completion...")
        try:
            resp = llm.complete("Hello")
            print(f"SUCCESS: Response: {resp}")
        except Exception as e:
            print(f"FAILED during completion: {e}")
            
    except Exception as e:
        print(f"FAILED during init: {e}")
