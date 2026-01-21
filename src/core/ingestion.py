import os
import shutil
from pathlib import Path
from fastapi import UploadFile
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from src.core.vector_store import get_storage_context, invalidate_cache
from src.core.config import settings
from src.core.tracing import trace_chain

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

@trace_chain(name="Ingestion: Process Upload")
async def process_upload(file: UploadFile):
    # Save file locally
    file_path = UPLOAD_DIR / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # Load Documents
    reader = SimpleDirectoryReader(input_files=[str(file_path)])
    documents = reader.load_data()
    
    # --- Flow A: Recursive Huge File Processing ---
    from src.core.summarizer import recursive_summarize, calculate_token_count
    from llama_index.core import Document
    
    combined_text = "\n\n".join([doc.text for doc in documents])
    total_tokens = calculate_token_count(combined_text)
    
    summary_doc = None
    if total_tokens > 10000: # Threshold for "Huge File"
        print(f"🚀 Huge File Detected ({total_tokens} tokens). Generating Recursive Summary...")
        summary_text = await recursive_summarize(
            combined_text, 
            context_label=f"file {file.filename}",
            max_tokens_final=2000
        )
        
        # Create a summary document to index alongside raw chunks
        # This allows the retriever to find the "gist" of the document easily
        summary_doc = Document(
            text=f"DOCUMENT SUMMARY for {file.filename}:\n{summary_text}",
            metadata={"filename": file.filename, "type": "summary"}
        )
        documents.append(summary_doc)
        print("✅ Recursive Summary Generated and Added to Index.")
    
    # Create/Update Index (This is where the RLM logic would start ideally)
    # For v1, we just do vector indexing
    storage_context = get_storage_context()
    
    # We maintain a persistent index. 
    # If using vector store, we usually add to it.
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=True
    )
    
    # IMPORTANT: Invalidate the cached index so new documents are available
    invalidate_cache()
    
    # Persist is handled by ChromaDB automatically
    return {
        "status": "success", 
        "num_docs": len(documents), 
        "summary_generated": bool(summary_doc),
        "total_tokens": total_tokens
    }
