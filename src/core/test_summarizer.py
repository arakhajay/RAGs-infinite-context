
import asyncio
from src.core.summarizer import recursive_summarize

async def test_recursive_summarize():
    print("Testing Recursive Summarizer...")
    
    # Generate dummy long text (approx 8000 tokens)
    # Repeated sentence
    long_text = "The quick brown fox jumps over the lazy dog. " * 1000 
    
    print(f"Generated text length: {len(long_text)} chars")
    
    # This should trigger the recursive path (if logic is correct, though 1000 sentences might be borderline depending on token counting)
    summary = await recursive_summarize(long_text, context_label="test data", max_tokens_final=100)
    
    print("\n=== Summary Result ===")
    print(summary)
    print("======================")

if __name__ == "__main__":
    asyncio.run(test_recursive_summarize())
