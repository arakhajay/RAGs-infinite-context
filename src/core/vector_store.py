from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb
from src.core.config import settings
from src.core.tracing import trace_retriever, trace_tool
import os

# ============================================
# CACHED SINGLETONS FOR PERFORMANCE
# These objects are expensive to create and 
# should be reused across requests
# ============================================

_chroma_client = None
_vector_store = None
_storage_context = None
_cached_index = None


def get_chroma_client():
    """Get or create ChromaDB client (singleton)."""
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=str(settings.VECTOR_STORE_PATH))
    return _chroma_client


def get_vector_store():
    """Get or create vector store (singleton)."""
    global _vector_store
    if _vector_store is None:
        db = get_chroma_client()
        chroma_collection = db.get_or_create_collection("rlm_knowledge_base")
        _vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    return _vector_store


def get_storage_context():
    """Get or create storage context (singleton)."""
    global _storage_context
    if _storage_context is None:
        vector_store = get_vector_store()
        _storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return _storage_context


@trace_retriever(name="VectorStore: Get Index")
def get_index():
    """Get index (creates fresh each time for ingestion compatibility)."""
    from llama_index.core import VectorStoreIndex
    
    storage_context = get_storage_context()
    try:
        index = VectorStoreIndex.from_vector_store(
            vector_store=storage_context.vector_store,
            storage_context=storage_context,
        )
        return index
    except Exception as e:
        print(f"Index access warning: {e}")
        return VectorStoreIndex.from_documents([], storage_context=storage_context)


@trace_retriever(name="VectorStore: Get Cached Index")
def get_cached_index():
    """Get cached index for read-only operations (fastest)."""
    global _cached_index
    if _cached_index is None:
        _cached_index = get_index()
    return _cached_index


def invalidate_cache():
    """Call this after ingesting new documents to refresh the index."""
    global _cached_index, _storage_context, _vector_store
    _cached_index = None
    _storage_context = None
    _vector_store = None
    print("🔄 Vector store cache invalidated.")
