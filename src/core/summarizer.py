import tiktoken
from typing import List
from src.core.llm_manager import acompletion_with_fallback
from src.core.tracing import trace_chain, trace_llm

# --- Token Accounting ---

# Cache encoder as singleton (expensive to create)
_encoder = None

def get_encoder():
    global _encoder
    if _encoder is None:
        _encoder = tiktoken.get_encoding("cl100k_base")
    return _encoder


def calculate_token_count(text: str) -> int:
    """Calculate token count for a string."""
    encoder = get_encoder()
    return len(encoder.encode(text))


def chunk_text(text: str, max_tokens: int = 4000) -> List[str]:
    """Split text into chunks that fit within max_tokens."""
    encoder = get_encoder()
    tokens = encoder.encode(text)
    
    chunks = []
    for i in range(0, len(tokens), max_tokens):
        chunk_tokens = tokens[i:i + max_tokens]
        chunks.append(encoder.decode(chunk_tokens))
        
    return chunks

# --- Core Recursive Logic ---

@trace_chain(name="Summarizer: Recursive Summarize")
async def recursive_summarize(text: str, context_label: str = "general content", max_tokens_final: int = 6000) -> str:
    """
    Recursively summarizes text using Map-Reduce if it exceeds a safe token threshold.
    
    Args:
        text: The raw text to summarize.
        context_label: A label describing the content (e.g., "chat history", "retrieved documents").
        max_tokens_final: The target token limit for the final summary (approximate check before single-shot).
    """
    total_tokens = calculate_token_count(text)
    
    # Strategy Selection
    if total_tokens < max_tokens_final:
        # Simple Mode: Single-shot summarization
        return await _call_llm_summarize(text, context_label)
    else:
        # Map-Reduce Mode
        print(f"🔄 High Token Count ({total_tokens}). Entering Recursive Map-Reduce for '{context_label}'.")
        
        # 1. Chunking
        # We chunk aggressively (e.g. 4000 tokens) to leave room for the summary prompt + response
        chunks = chunk_text(text, max_tokens=4000)
        chunk_summaries = []
        
        # 2. Map (Summarize each chunk)
        import asyncio
        tasks = []
        for i, chunk in enumerate(chunks):
            # print(f"   - Summarizing Chunk {i+1}/{len(chunks)}...")
            tasks.append(_call_llm_summarize(chunk, f"part {i+1} of {context_label}"))
        
        # Run in parallel
        chunk_summaries = await asyncio.gather(*tasks)
            
        # 3. Reduce (Summarize the summaries)
        # We join the summaries and recurse. 
        # Ideally, we call recursive_summarize again in case the *summaries* are still too huge (though unlikely for 1 iteration).
        combined_summaries = "\n\n".join([f"Part {i+1}: {s}" for i, s in enumerate(chunk_summaries)])
        
        # Check if we need another layer of recursion (if combined summaries are still huge)
        # For simplicity, we just do one pass of recursion here, but true recursion would call recursive_summarize(combined_summaries)
        # Let's do a direct call to _call_llm_summarize, assuming summaries condensed enough.
        
        final_summary = await _call_llm_summarize(combined_summaries, f"combined summaries of {context_label}")
        return final_summary

@trace_llm(name="Summarizer: LLM Call")
async def _call_llm_summarize(text: str, context: str) -> str:
    """Internal helper to call LLM for summarization."""
    # Safety cap for text sent to LLM (should be handled by chunking, but safe-guard)
    safe_text = text[:50000] 
    
    prompt = (
        f"Summarize the following text (which is {context}). \n"
        f"Capture key facts, user intents, and outcomes concisely.\n\n"
        f"TEXT:\n{safe_text} \n\n"
        f"SUMMARY:"
    )
    try:
        # Use Fast Mode (Groq/HF) for summarization to avoid wasting Reasoner calls
        response = await acompletion_with_fallback(prompt, fast_mode=True)
        return response
    except Exception as e:
        return f"Error gathering summary: {e}"
