from fastapi import FastAPI, UploadFile, File, HTTPException
from src.core.config import settings
from pydantic import BaseModel
from typing import List, Optional
from src.core.models import init_models
from src.core.timing import TimingContext, Timer, print_timing_summary
from src.core.tracing import trace_chain, trace_tool
import time

# Initialize models (Embeddings, etc.)
init_models()

app = FastAPI(title=settings.APP_NAME, openapi_url=f"{settings.API_V1_STR}/openapi.json")


# --- Middleware for API timing ---
@app.middleware("http")
async def add_timing_header(request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start_time) * 1000
    response.headers["X-Response-Time-Ms"] = f"{duration_ms:.2f}"
    print(f"⏱️ API [{request.url.path}] {duration_ms:.2f}ms")
    return response


class ChatRequest(BaseModel):
    query: str
    session_id: str
    history: List[dict] = [] # Added history field

class ChatResponse(BaseModel):
    response: str
    sources: List[str]

@app.get("/")
def root():
    return {"message": "Welcome to RLM RAG System API"}

@app.post(f"{settings.API_V1_STR}/chat", response_model=ChatResponse)
@trace_chain(name="API: Chat Endpoint")
async def chat_endpoint(request: ChatRequest):
    from src.core.rlm_engine import run_rlm_query
    try:
        result = await run_rlm_query(request.query, request.session_id, request.history)
        response_text = result["answer"]
        # Use a snippet of context as source for now, or "Simulated Source"
        context_snippet = result["context"][:200] + "..." if result["context"] else "No context"
        
        return ChatResponse(
            response=response_text,
            sources=[context_snippet] 
        )
    except Exception as e:
        import traceback
        with open("error_log.txt", "w") as f:
            f.write(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

@app.post(f"{settings.API_V1_STR}/ingest")
@trace_tool(name="API: Ingest File")
async def ingest_file(file: UploadFile = File(...)):
    from src.core.ingestion import process_upload
    try:
        result = await process_upload(file)
        return {"filename": file.filename, "message": "File processed successfully", "details": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class MemoryRequest(BaseModel):
    messages: List[dict]

@app.post(f"{settings.API_V1_STR}/memory/consolidate")
@trace_chain(name="API: Memory Consolidation")
async def consolidate_memory(request: MemoryRequest):
    from src.core.memory import archive_chat_to_vector_store
    try:
        summary = await archive_chat_to_vector_store(request.messages)
        return {"summary": summary, "status": "consolidated"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- Timing/Debug Endpoints ---

@app.get(f"{settings.API_V1_STR}/timing")
def get_timing_history():
    """Get timing history for all recent requests."""
    history = TimingContext.get_history()
    return {
        "count": len(history),
        "requests": history[-10:]  # Last 10 requests
    }

@app.get(f"{settings.API_V1_STR}/timing/summary")
def get_timing_summary():
    """Get aggregated timing summary."""
    history = TimingContext.get_history()
    if not history:
        return {"message": "No timing data recorded yet."}
    
    # Aggregate by stage
    stage_times = {}
    for req in history:
        for stage in req["stages"]:
            name = stage["stage"]
            if name not in stage_times:
                stage_times[name] = []
            stage_times[name].append(stage["duration_ms"])
    
    summary = {}
    for stage, times in stage_times.items():
        summary[stage] = {
            "avg_ms": sum(times) / len(times),
            "min_ms": min(times),
            "max_ms": max(times),
            "count": len(times)
        }
    
    # Sort by average time (slowest first)
    sorted_summary = dict(sorted(summary.items(), key=lambda x: x[1]["avg_ms"], reverse=True))
    
    return {
        "total_requests": len(history),
        "stages": sorted_summary
    }

@app.delete(f"{settings.API_V1_STR}/timing/clear")
def clear_timing_history():
    """Clear all timing history."""
    TimingContext.clear_history()
    return {"message": "Timing history cleared."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.main:app", host="0.0.0.0", port=8000, reload=True)
