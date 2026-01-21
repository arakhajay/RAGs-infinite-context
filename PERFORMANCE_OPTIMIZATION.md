# Performance Optimization Guide

## Overview

This document describes the performance optimizations implemented in the RLM RAG System and how to use the timing instrumentation to identify bottlenecks.

---

## Optimizations Implemented

### 1. **Vector Store Caching** (High Impact)
**File:** `src/core/vector_store.py`

Previously, the ChromaDB client, vector store, and index were recreated on **every request**. This is very expensive.

**Changes:**
- Added singleton pattern for `_chroma_client`, `_vector_store`, `_storage_context`, and `_cached_index`
- New function `get_cached_index()` returns the cached index for read-only operations
- New function `invalidate_cache()` to refresh after document ingestion

**Expected Speedup:** 200-500ms per request (on subsequent requests)

---

### 2. **Tiktoken Encoder Caching** (Medium Impact)
**Files:** `src/core/summarizer.py`, `src/core/memory.py`

The tiktoken encoder was being recreated on every `calculate_token_count()` call.

**Changes:**
- Added `_encoder` singleton in both modules
- Encoder is now created once and reused

**Expected Speedup:** 50-100ms per request

---

### 3. **Memory Cache Before Redis** (Medium Impact)
**File:** `src/core/rlm_engine.py`

**Changes:**
- Memory cache is checked **before** Redis (memory is faster)
- Redis cache hits are also stored in memory for subsequent requests
- Successful LLM responses are cached in both memory and Redis

**Expected Speedup:** Cache hits return in < 10ms vs 3-10+ seconds

---

### 4. **Ingestion Cache Invalidation** (Correctness)
**File:** `src/core/ingestion.py`

**Changes:**
- Added `invalidate_cache()` call after document ingestion
- Ensures newly ingested documents are immediately available

---

## Timing Instrumentation

### How It Works

A new timing module (`src/core/timing.py`) provides:

1. **Decorators:**
   - `@timed("stage_name")` - For sync functions
   - `@async_timed("stage_name")` - For async functions

2. **Context Managers:**
   - `with Timer("stage_name"):` - For sync code blocks
   - `async with AsyncTimer("stage_name"):` - For async code blocks

3. **Request Context:**
   - `TimingContext.start_request()` - Start timing a request
   - `TimingContext.end_request()` - End and get timing report

### Instrumented Stages

Each request now tracks these stages:

| Stage | Description |
|-------|-------------|
| `cache_check` | Checking memory and Redis cache |
| `index_access` | Getting the vector store index |
| `similarity_search` | Vector similarity search |
| `vector_retrieval` | Total retrieval time |
| `retrieval_summarization` | Summarizing large retrievals (if needed) |
| `llm_call` | Time spent calling the LLM |
| `reasoning` | Total reasoning stage time |
| `total_rlm_pipeline` | End-to-end pipeline time |

### Console Output

After each request, you'll see a timing report like:

```
============================================================
⏱️  PERFORMANCE TIMING REPORT
============================================================
Request ID: chat_1705832456789
Started: 2026-01-21T17:30:00.000000
Total Duration: 4523.45ms (4.52s)
────────────────────────────────────────────────────────────
Stage                               Duration        %
────────────────────────────────────────────────────────────
cache_check                            12.34ms   0.3% ░░░░░░░░░░░░░░░░░░░░
index_access                           45.67ms   1.0% ░░░░░░░░░░░░░░░░░░░░
similarity_search                     234.56ms   5.2% █░░░░░░░░░░░░░░░░░░░
vector_retrieval                      312.45ms   6.9% █░░░░░░░░░░░░░░░░░░░
llm_call                             3856.78ms  85.3% █████████████████░░░
reasoning                            3901.23ms  86.3% █████████████████░░░
total_rlm_pipeline                   4523.45ms 100.0% ████████████████████
============================================================
```

### API Endpoints for Timing

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/timing` | GET | Get last 10 request timings |
| `/api/v1/timing/summary` | GET | Get aggregated stats by stage |
| `/api/v1/timing/clear` | DELETE | Clear timing history |

### Example: View Timing Summary

```bash
curl http://localhost:8000/api/v1/timing/summary
```

Response:
```json
{
  "total_requests": 5,
  "stages": {
    "llm_call": {"avg_ms": 3200.5, "min_ms": 2100.0, "max_ms": 4500.0, "count": 5},
    "vector_retrieval": {"avg_ms": 320.2, "min_ms": 280.0, "max_ms": 450.0, "count": 5},
    "cache_check": {"avg_ms": 15.3, "min_ms": 5.0, "max_ms": 45.0, "count": 5}
  }
}
```

---

## Identifying Bottlenecks

Based on timing data, here's how to interpret and optimize:

### If `llm_call` is slow (> 3 seconds):
- This is the LLM API response time - largely out of your control
- **Options:**
  - Use a faster LLM provider (Groq is typically fastest)
  - Enable `fast_mode` in llm_manager
  - Reduce prompt size (context/history)

### If `index_access` is slow (> 100ms on repeat requests):
- Cache might not be working
- Check if `get_cached_index()` is being used

### If `similarity_search` is slow (> 500ms):
- Reduce `similarity_top_k` (currently 5)
- Consider using a faster vector DB
- Check if ChromaDB is using disk vs memory

### If `cache_check` is slow (> 50ms):
- Redis might have connection issues
- Consider disabling Redis if not needed

---

## Quick Wins for Further Optimization

1. **Reduce LLM iterations:** Currently set to 2 iterations. Can be reduced to 1 for faster responses.

2. **Reduce `similarity_top_k`:** Currently 5. Reducing to 3 can speed up retrieval.

3. **Use streaming responses:** Instead of waiting for full LLM response, stream tokens to the UI.

4. **Pre-warm the cache:** Run common queries at startup.

5. **Use async Redis:** Replace `redis-py` with `aioredis` for async operations.

---

## Response Headers

Every API response now includes:
- `X-Response-Time-Ms` - Total API response time in milliseconds
