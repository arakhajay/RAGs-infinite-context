from typing import List, Optional, Any
from src.core.config import settings
from llama_index.llms.openai import OpenAI
import logging
import os

# Configure logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMProvider:
    def __init__(self, name: str, llm: Any, priority: int):
        self.name = name
        self.llm = llm
        self.priority = priority


def get_fallback_llms(fast_mode: bool = False) -> List[LLMProvider]:
    """
    Returns a list of configured LLM providers in order of priority.
    Priority order: OpenAI -> DeepSeek -> Groq
    """
    providers = []
    
    # 1. OpenAI (Primary - Most Reliable)
    openai_key = os.getenv("OPENAI_API_KEY") or getattr(settings, 'OPENAI_API_KEY', None)
    if openai_key:
        try:
            llm = OpenAI(
                model="gpt-4o-mini",  # Fast and cheap
                api_key=openai_key,
                temperature=0.7,
                max_tokens=4096
            )
            providers.append(LLMProvider("OpenAI (GPT-4o-mini)", llm, 1))
            logger.info("✅ OpenAI provider configured")
        except Exception as e:
            logger.error(f"Failed to init OpenAI: {e}")
    
    # 2. DeepSeek (Secondary)
    deepseek_key = os.getenv("DEEPSEEK_API_KEY") or getattr(settings, 'DEEPSEEK_API_KEY', None)
    if deepseek_key:
        try:
            llm = OpenAI(
                model="deepseek-chat",
                api_key=deepseek_key,
                api_base="https://api.deepseek.com",  # Fixed: removed /v1
                temperature=0.7,
                max_tokens=4096
            )
            providers.append(LLMProvider("DeepSeek", llm, 2))
            logger.info("✅ DeepSeek provider configured")
        except Exception as e:
            logger.error(f"Failed to init DeepSeek: {e}")
    
    # 3. Groq (Fast but rate-limited)
    groq_key = os.getenv("GROQ_API_KEY") or getattr(settings, 'GROQ_API_KEY', None)
    if groq_key:
        try:
            from llama_index.llms.groq import Groq
            llm = Groq(
                model="llama-3.3-70b-versatile",
                api_key=groq_key
            )
            providers.append(LLMProvider("Groq (Llama 3.3)", llm, 3))
            logger.info("✅ Groq provider configured")
        except Exception as e:
            logger.error(f"Failed to init Groq: {e}")
    
    # 4. Perplexity (if key available)
    perplexity_key = os.getenv("PERPLEXITY_API_KEY") or getattr(settings, 'PERPLEXITY_API_KEY', None)
    if perplexity_key:
        try:
            from llama_index.core.llms import CustomLLM, LLMMetadata, CompletionResponse
            from typing import Any, Generator
            import httpx

            class PerplexityLLM(CustomLLM):
                api_key: str
                model: str = "sonar-pro"
                
                @property
                def metadata(self) -> LLMMetadata:
                    return LLMMetadata(
                        context_window=128000,
                        num_output=4096,
                        model_name=self.model,
                        is_chat_model=True
                    )
                
                def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
                    headers = {
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json"
                    }
                    payload = {
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt}]
                    }
                    
                    with httpx.Client(timeout=60.0) as client:
                        response = client.post(
                            "https://api.perplexity.ai/chat/completions",
                            json=payload,
                            headers=headers
                        )
                        response.raise_for_status()
                        data = response.json()
                        content = data["choices"][0]["message"]["content"]
                        return CompletionResponse(text=content)

                def stream_complete(self, prompt: str, **kwargs: Any) -> Generator:
                    yield self.complete(prompt, **kwargs)

            llm = PerplexityLLM(api_key=perplexity_key)
            providers.append(LLMProvider("Perplexity", llm, 4))
            logger.info("✅ Perplexity provider configured")
        except Exception as e:
            logger.error(f"Failed to init Perplexity: {e}")
    
    # Sort by priority
    providers.sort(key=lambda x: x.priority)
    
    if providers:
        logger.info(f"📋 LLM Priority: {' -> '.join([p.name for p in providers])}")
    
    return providers


try:
    from langsmith import traceable
except ImportError:
    def traceable(name=None):
        def decorator(func):
            return func
        return decorator


@traceable(name="LLM Fallback Manager (Sync)")
def completion_with_fallback(prompt: str, fast_mode: bool = False) -> str:
    """
    Attempts to get a completion with automatic fallback.
    Synchronous version.
    """
    providers = get_fallback_llms(fast_mode=fast_mode)
    
    if not providers:
        return "Error: No LLM providers available. Check your .env API keys (DEEPSEEK_API_KEY, GROQ_API_KEY, etc.)."
        
    errors = []
    
    for provider in providers:
        try:
            logger.info(f"🔄 Trying LLM Provider: {provider.name}")
            response = provider.llm.complete(prompt)
            logger.info(f"✅ Success with {provider.name}")
            return str(response)
            
        except Exception as e:
            error_msg = f"{provider.name}: {str(e)[:100]}"
            logger.warning(f"❌ {error_msg}")
            errors.append(error_msg)
            continue
            
    return f"All LLM providers failed. Details: {'; '.join(errors)}"


@traceable(name="LLM Fallback Manager (Async)")
async def acompletion_with_fallback(prompt: str, fast_mode: bool = False) -> str:
    """
    Attempts to get a completion with automatic fallback.
    Asynchronous version.
    """
    providers = get_fallback_llms(fast_mode=fast_mode)
    
    if not providers:
        return "Error: No LLM providers available. Check your .env API keys."
        
    errors = []
    
    for provider in providers:
        try:
            logger.info(f"🔄 Trying LLM Provider (Async): {provider.name}")
            response = await provider.llm.acomplete(prompt)
            logger.info(f"✅ Success with {provider.name}")
            return str(response)
            
        except Exception as e:
            error_msg = f"{provider.name}: {str(e)[:100]}"
            logger.warning(f"❌ {error_msg}")
            errors.append(error_msg)
            continue
            
    return f"All LLM providers failed. Details: {'; '.join(errors)}"
