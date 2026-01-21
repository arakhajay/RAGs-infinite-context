"""
Performance Timing Module for RLM RAG System

This module provides instrumentation to track execution time at each stage
of the request lifecycle. Use this to identify bottlenecks.
"""

import time
import functools
import asyncio
from typing import Dict, List, Callable, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import json
import threading

# --- Timing Storage ---

@dataclass
class TimingEntry:
    """A single timing measurement."""
    stage: str
    duration_ms: float
    start_time: str
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass  
class RequestTiming:
    """Timing data for a complete request."""
    request_id: str
    start_time: str
    total_duration_ms: float = 0.0
    stages: List[TimingEntry] = field(default_factory=list)
    
    def add_stage(self, stage: str, duration_ms: float, metadata: Dict = None):
        self.stages.append(TimingEntry(
            stage=stage,
            duration_ms=duration_ms,
            start_time=datetime.now().isoformat(),
            metadata=metadata or {}
        ))
        self.total_duration_ms = sum(s.duration_ms for s in self.stages)
    
    def to_dict(self) -> Dict:
        return {
            "request_id": self.request_id,
            "start_time": self.start_time,
            "total_duration_ms": self.total_duration_ms,
            "stages": [
                {
                    "stage": s.stage,
                    "duration_ms": s.duration_ms,
                    "start_time": s.start_time,
                    "metadata": s.metadata
                }
                for s in self.stages
            ]
        }
    
    def format_report(self) -> str:
        """Format a human-readable timing report."""
        lines = [
            f"\n{'='*60}",
            f"⏱️  PERFORMANCE TIMING REPORT",
            f"{'='*60}",
            f"Request ID: {self.request_id}",
            f"Started: {self.start_time}",
            f"Total Duration: {self.total_duration_ms:.2f}ms ({self.total_duration_ms/1000:.2f}s)",
            f"{'─'*60}",
            f"{'Stage':<35} {'Duration':>12} {'%':>8}",
            f"{'─'*60}",
        ]
        
        for s in self.stages:
            pct = (s.duration_ms / self.total_duration_ms * 100) if self.total_duration_ms > 0 else 0
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            lines.append(f"{s.stage:<35} {s.duration_ms:>10.2f}ms {pct:>6.1f}% {bar}")
        
        lines.append(f"{'='*60}\n")
        return "\n".join(lines)


# --- Global Timing Context ---

class TimingContext:
    """Thread-safe timing context manager."""
    _local = threading.local()
    _history: List[RequestTiming] = []
    _max_history = 100
    
    @classmethod
    def start_request(cls, request_id: Optional[str] = None) -> str:
        """Start timing a new request."""
        if request_id is None:
            request_id = f"req_{int(time.time() * 1000)}"
        
        cls._local.current = RequestTiming(
            request_id=request_id,
            start_time=datetime.now().isoformat()
        )
        return request_id
    
    @classmethod
    def get_current(cls) -> Optional[RequestTiming]:
        """Get current request timing context."""
        return getattr(cls._local, 'current', None)
    
    @classmethod
    def add_timing(cls, stage: str, duration_ms: float, metadata: Dict = None):
        """Add a timing entry to the current request."""
        current = cls.get_current()
        if current:
            current.add_stage(stage, duration_ms, metadata)
    
    @classmethod
    def end_request(cls) -> Optional[RequestTiming]:
        """End timing and return the complete timing data."""
        current = cls.get_current()
        if current:
            cls._history.append(current)
            # Trim history if needed
            if len(cls._history) > cls._max_history:
                cls._history = cls._history[-cls._max_history:]
            cls._local.current = None
            return current
        return None
    
    @classmethod
    def get_history(cls) -> List[Dict]:
        """Get timing history."""
        return [t.to_dict() for t in cls._history]
    
    @classmethod
    def clear_history(cls):
        """Clear timing history."""
        cls._history = []


# --- Decorators ---

def timed(stage_name: str = None):
    """
    Decorator to time synchronous functions.
    
    Usage:
        @timed("cache_lookup")
        def check_cache(query):
            ...
    """
    def decorator(func: Callable) -> Callable:
        name = stage_name or func.__name__
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                duration_ms = (time.perf_counter() - start) * 1000
                TimingContext.add_timing(name, duration_ms)
                print(f"⏱️  [{name}] {duration_ms:.2f}ms")
        
        return wrapper
    return decorator


def async_timed(stage_name: str = None):
    """
    Decorator to time async functions.
    
    Usage:
        @async_timed("vector_retrieval")
        async def retrieve_docs(query):
            ...
    """
    def decorator(func: Callable) -> Callable:
        name = stage_name or func.__name__
        
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                duration_ms = (time.perf_counter() - start) * 1000
                TimingContext.add_timing(name, duration_ms)
                print(f"⏱️  [{name}] {duration_ms:.2f}ms")
        
        return wrapper
    return decorator


class Timer:
    """
    Context manager for timing code blocks.
    
    Usage:
        with Timer("database_query"):
            result = db.query(...)
    """
    def __init__(self, stage_name: str, metadata: Dict = None):
        self.stage_name = stage_name
        self.metadata = metadata or {}
        self.start_time = None
        self.duration_ms = None
    
    def __enter__(self):
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.duration_ms = (time.perf_counter() - self.start_time) * 1000
        TimingContext.add_timing(self.stage_name, self.duration_ms, self.metadata)
        print(f"⏱️  [{self.stage_name}] {self.duration_ms:.2f}ms")
        return False


class AsyncTimer:
    """
    Async context manager for timing code blocks.
    
    Usage:
        async with AsyncTimer("llm_call"):
            result = await llm.complete(...)
    """
    def __init__(self, stage_name: str, metadata: Dict = None):
        self.stage_name = stage_name
        self.metadata = metadata or {}
        self.start_time = None
        self.duration_ms = None
    
    async def __aenter__(self):
        self.start_time = time.perf_counter()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.duration_ms = (time.perf_counter() - self.start_time) * 1000
        TimingContext.add_timing(self.stage_name, self.duration_ms, self.metadata)
        print(f"⏱️  [{self.stage_name}] {self.duration_ms:.2f}ms")
        return False


# --- Utility Functions ---

def save_timing_report(filepath: str = "timing_report.json"):
    """Save all timing history to a JSON file."""
    with open(filepath, "w") as f:
        json.dump(TimingContext.get_history(), f, indent=2)


def print_timing_summary():
    """Print a summary of all recorded timings."""
    history = TimingContext.get_history()
    if not history:
        print("No timing data recorded.")
        return
    
    # Aggregate by stage
    stage_times: Dict[str, List[float]] = {}
    for req in history:
        for stage in req["stages"]:
            name = stage["stage"]
            if name not in stage_times:
                stage_times[name] = []
            stage_times[name].append(stage["duration_ms"])
    
    print("\n" + "="*60)
    print("📊 TIMING SUMMARY (Aggregated)")
    print("="*60)
    print(f"{'Stage':<35} {'Avg':>10} {'Min':>10} {'Max':>10}")
    print("-"*60)
    
    for stage, times in sorted(stage_times.items(), key=lambda x: sum(x[1])/len(x[1]), reverse=True):
        avg = sum(times) / len(times)
        print(f"{stage:<35} {avg:>8.2f}ms {min(times):>8.2f}ms {max(times):>8.2f}ms")
    
    print("="*60 + "\n")
