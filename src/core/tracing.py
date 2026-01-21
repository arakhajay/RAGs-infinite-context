"""
Centralized LangSmith Tracing Utilities

This module provides a unified way to import and use LangSmith's @traceable decorator
with graceful fallback if LangSmith is not installed.
"""

import functools
import logging
from typing import Callable, Optional, Any

logger = logging.getLogger(__name__)

# Try to import LangSmith traceable
try:
    from langsmith import traceable as langsmith_traceable
    from langsmith.run_helpers import get_current_run_tree
    LANGSMITH_AVAILABLE = True
    logger.info("✅ LangSmith tracing enabled")
except ImportError:
    LANGSMITH_AVAILABLE = False
    logger.warning("⚠️ LangSmith not installed. Tracing disabled.")
    
    # Create no-op decorator
    def langsmith_traceable(
        name: Optional[str] = None,
        run_type: Optional[str] = None,
        metadata: Optional[dict] = None,
        tags: Optional[list] = None,
        **kwargs
    ):
        """No-op decorator when LangSmith is not available."""
        def decorator(func: Callable) -> Callable:
            return func
        return decorator
    
    def get_current_run_tree():
        return None


def traceable(
    name: Optional[str] = None,
    run_type: str = "chain",
    metadata: Optional[dict] = None,
    tags: Optional[list] = None
) -> Callable:
    """
    Unified traceable decorator with enhanced metadata.
    
    Args:
        name: Name of the trace (defaults to function name)
        run_type: Type of run - "chain", "llm", "tool", "retriever", "embedding"
        metadata: Additional metadata to attach to the trace
        tags: Tags for filtering in LangSmith UI
    
    Example:
        @traceable(name="My Function", run_type="chain", tags=["rlm", "core"])
        def my_function():
            ...
    """
    def decorator(func: Callable) -> Callable:
        trace_name = name or func.__name__
        trace_metadata = metadata or {}
        trace_tags = tags or []
        
        # Add default tags based on module
        if hasattr(func, '__module__'):
            trace_tags.append(func.__module__.split('.')[-1])
        
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            # Apply langsmith decorator
            traced_func = langsmith_traceable(
                name=trace_name,
                run_type=run_type,
                metadata=trace_metadata,
                tags=trace_tags
            )(func)
            return traced_func(*args, **kwargs)
        
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            # Apply langsmith decorator for async
            traced_func = langsmith_traceable(
                name=trace_name,
                run_type=run_type,
                metadata=trace_metadata,
                tags=trace_tags
            )(func)
            return await traced_func(*args, **kwargs)
        
        # Return appropriate wrapper based on function type
        if asyncio_iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper
    
    return decorator


def asyncio_iscoroutinefunction(func: Callable) -> bool:
    """Check if function is async."""
    import asyncio
    return asyncio.iscoroutinefunction(func)


# Convenience decorators for specific trace types
def trace_llm(name: Optional[str] = None, **kwargs):
    """Decorator for LLM calls."""
    return traceable(name=name, run_type="llm", tags=["llm"], **kwargs)


def trace_retriever(name: Optional[str] = None, **kwargs):
    """Decorator for retrieval operations."""
    return traceable(name=name, run_type="retriever", tags=["retriever"], **kwargs)


def trace_tool(name: Optional[str] = None, **kwargs):
    """Decorator for tool operations."""
    return traceable(name=name, run_type="tool", tags=["tool"], **kwargs)


def trace_chain(name: Optional[str] = None, **kwargs):
    """Decorator for chain/workflow operations."""
    return traceable(name=name, run_type="chain", tags=["chain"], **kwargs)


def trace_cache(name: Optional[str] = None, **kwargs):
    """Decorator for cache operations."""
    return traceable(name=name, run_type="tool", tags=["cache", "redis"], **kwargs)


def trace_embedding(name: Optional[str] = None, **kwargs):
    """Decorator for embedding operations."""
    return traceable(name=name, run_type="embedding", tags=["embedding"], **kwargs)


# Export all
__all__ = [
    'traceable',
    'trace_llm',
    'trace_retriever', 
    'trace_tool',
    'trace_chain',
    'trace_cache',
    'trace_embedding',
    'LANGSMITH_AVAILABLE',
    'get_current_run_tree'
]
