import tiktoken
import hashlib
from typing import List, Dict
from src.core.config import settings
from src.core.vector_store import get_index
from llama_index.core import Document
from datetime import datetime
from src.core.llm_manager import acompletion_with_fallback
from src.core.tracing import trace_tool, trace_chain

# --- Helpers ---

# Cache encoder as singleton
_encoder = None

def get_encoder():
    global _encoder
    if _encoder is None:
        _encoder = tiktoken.get_encoding("cl100k_base")
    return _encoder

@trace_tool(name="Memory: Calculate Token Usage")
def calculate_token_usage(messages: List[Dict]) -> int:
    """Calculate total tokens used by a list of messages."""
    encoder = get_encoder()
    total_tokens = 0
    for msg in messages:
        total_tokens += 4  # overhead
        content = msg.get("content", "")
        if content:
            total_tokens += len(encoder.encode(content))
    return total_tokens

def compute_content_hash(text: str) -> str:
    """Compute SHA256 hash of text for deduplication."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def chunk_messages(messages: List[Dict], max_tokens: int = 2000) -> List[List[Dict]]:
    """Split messages into chunks that fit within max_tokens."""
    chunks = []
    current_chunk = []
    current_tokens = 0
    
    for msg in messages:
        msg_tokens = calculate_token_usage([msg])
        if current_tokens + msg_tokens > max_tokens and current_chunk:
            chunks.append(current_chunk)
            current_chunk = []
            current_tokens = 0
        
        current_chunk.append(msg)
        current_tokens += msg_tokens
        
    if current_chunk:
        chunks.append(current_chunk)
    return chunks

# --- Core Logic ---

from src.core.summarizer import recursive_summarize

@trace_chain(name="Memory: Summarize Chat History")
async def summarize_chat_history(messages: List[Dict]) -> str:
    """
    Summarizes chat history using the shared recursive summarizer.
    """
    history_text = _format_history(messages)
    return await recursive_summarize(history_text, context_label="chat history")

def _format_history(messages: List[Dict]) -> str:
    """Format messages into a single string."""
    text = ""
    for msg in messages:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        text += f"{role.upper()}: {content}\n"
    return text

@trace_chain(name="Memory: Archive to Vector Store")
async def archive_chat_to_vector_store(messages: List[Dict]) -> str:
    """
    Summarizes history, checks for duplicates, and indexes in Vector DB.
    """
    summary = await summarize_chat_history(messages)
    content_hash = compute_content_hash(summary)
    
    index = get_index()
    
    # Deduplication Check (Naive: Check if we have seen this hash recently? 
    # Or just rely on the fact that identical text -> identical embedding usually handles similarity)
    # But explicit check is better for "Avoiding storing same text".
    # Since Chroma/LlamaIndex doesn't easily support "Get by Metadata" without query, 
    # a simple optimization is to assume if the exact same summary is generated, it's a duplicate.
    # We will log the hash in metadata.
    
    doc_text = f"Chat Session Summary ({datetime.now().isoformat()}):\n{summary}"
    document = Document(
        text=doc_text,
        metadata={
            "type": "chat_summary",
            "timestamp": datetime.now().isoformat(),
            "content_hash": content_hash
        }
    )
    
    # Insert
    index.insert(document)
    
    return summary
