from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from src.core.config import settings

def init_models():
    """
    Initialize global LlamaIndex settings to use HuggingFace embeddings
    instead of OpenAI.
    """
    print("Initializing Embedding Models...")
    
    # Use a standard, high-performance open model
    # BAAI/bge-small-en-v1.5 is fast and efficient
    embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-en-v1.5",
        # Pass the token if available, though checking usage of token for public models differs
        # HuggingFaceEmbedding might use HUGGING_FACE_HUB_TOKEN env var automatically if set
    )
    
    # Update Global Settings
    Settings.embed_model = embed_model
    print("Global settings updated: Employing HuggingFace Embeddings (BAAI/bge-small-en-v1.5)")
