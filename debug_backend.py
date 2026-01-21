
import asyncio
import os
from dotenv import load_dotenv
from src.core.rlm_engine import run_rlm_query, log_trace

load_dotenv()

async def debug_main():
    with open("validation.txt", "w") as f:
        f.write("Validation Started")
    print("--- STARTING DEBUG BACKEND ---", flush=True)
    log_trace("Debug Script Started")
    
    query = "what is green bank formula ?"
    print(f"Query: {query}")
    
    try:
        # Run directly
        response = await run_rlm_query(query, session_id="debug_session_001")
        print("\n--- FINAL RESPONSE ---")
        print(response)
        log_trace("Debug Script Completed Success")
    except Exception as e:
        print(f"\n❌ CRITICAL FAILURE: {e}")
        log_trace(f"Debug Script Startup Failure: {e}")

if __name__ == "__main__":
    asyncio.run(debug_main())
