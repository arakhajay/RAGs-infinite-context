from typing import TypedDict, List, Dict, Any
from src.core.llm_manager import completion_with_fallback
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from src.core.vector_store import get_cached_index  # Use cached version for speed
import redis
from src.core.config import settings
from src.core.timing import TimingContext, Timer, AsyncTimer, timed, async_timed
from src.core.tracing import trace_chain, trace_cache, trace_retriever, traceable
import time

# Initialize Redis (same as before)
try:
    redis_client = redis.from_url(settings.REDIS_URL)
except Exception:
    redis_client = None
    print("Warning: Redis not responding, continuing without cache.")


def log_trace(msg: str):
    """Write debug checkpoint to file."""
    with open("debug_trace.log", "a", encoding="utf-8") as f:
        import datetime
        timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        f.write(f"[{timestamp}] {msg}\n")
    print(f"DEBUG: {msg}")


# Clear log on startup
try:
    with open("debug_trace.log", "w") as f:
        f.write("--- Starting RLM Engine Trace ---\n")
except:
    pass


# Define the State
class RLMState(TypedDict):
    messages: List[BaseMessage]
    chat_history: List[Dict]
    context: str
    current_answer: str
    iteration: int
    query: str


# In-Memory Fallback
memory_cache = {}


@trace_cache(name="RLM: Check Cache")
@timed("cache_check")
def check_cache_node(state: RLMState):
    log_trace("Entering check_cache_node")
    query = state["query"]
    
    # 1. Try Memory first (fastest)
    if query in memory_cache:
        log_trace("Cache Hit (Memory)")
        return {"current_answer": memory_cache[query], "context": "Loaded from Memory Cache"}
    
    # 2. Try Redis
    if redis_client:
        try:
            cached_response = redis_client.get(f"faq:{query}")
            if cached_response:
                log_trace("Cache Hit (Redis)")
                answer = cached_response.decode("utf-8")
                memory_cache[query] = answer  # Also cache in memory
                return {"current_answer": answer, "context": "Loaded from Redis Cache"}
        except Exception as e:
            print(f"Redis error: {e}")
        
    return {}


from src.core.summarizer import recursive_summarize, calculate_token_count


@trace_retriever(name="RLM: Retrieve Documents")
@async_timed("vector_retrieval")
async def retrieve_node(state: RLMState):
    log_trace("Entering retrieve_node")
    query = state["query"]
    iteration = state.get("iteration", 0)
    
    # Refine query in later iterations
    search_query = query
    if iteration > 0:
        search_query = f"{query} details"
        
    try:
        # Use CACHED index instead of creating new one each time
        with Timer("index_access"):
            index = get_cached_index()
        
        with Timer("similarity_search"):
            retriever = index.as_retriever(similarity_top_k=5)
            nodes = retriever.retrieve(search_query)
        
        # Combine results
        retrieved_text = "\n\n".join([n.text for n in nodes])
        
        if not retrieved_text:
            retrieved_text = "No relevant context found in documents."
        else:
            # Check Token Size
            token_count = calculate_token_count(retrieved_text)
            if token_count > 6000:
                print(f"⚠️ High Retrieval Count ({token_count}). Summarizing before reasoning.")
                log_trace("Starting recursive_summarize for retrieval")
                async with AsyncTimer("retrieval_summarization"):
                    retrieved_text = await recursive_summarize(
                        retrieved_text, 
                        context_label="retrieved documents",
                        max_tokens_final=4000
                    )
                log_trace("Finished recursive_summarize for retrieval")
            
    except Exception as e:
        retrieved_text = f"Error retrieving documents: {e}"

    current_context = state.get("context", "")
    new_context = f"{current_context}\n--- Iteration {iteration} ---\n{retrieved_text}"
    
    return {"context": new_context}


@trace_chain(name="RLM: Reasoning")
@timed("reasoning")
def reason_node(state: RLMState):
    log_trace("Entering reason_node")
    query = state["query"]
    context = state["context"]
    chat_history = state.get("chat_history", [])
    iteration = state.get("iteration", 0)
    
    # Format History
    history_str = ""
    if chat_history:
        history_str = "==== CONVERSATION HISTORY ====\n"
        for msg in chat_history[-5:]:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            history_str += f"{role.upper()}: {content}\n"
        history_str += "==============================\n"
    
    prompt = (
        f"You are a helpful and knowledgeable AI assistant. Your goal is to answer the user's query naturally.\n"
        f"{history_str}\n"
        f"User Query: '{query}'\n\n"
        f"You have the following context from retrieval/recursion:\n"
        f"==== CONTEXT ====\n{context}\n=================\n\n"
        f"Instructions:\n"
        f"1. Answer the user's query directly and naturally.\n"
        f"2. Use the provided context and conversation history to inform your answer.\n"
        f"3. Do NOT explain what the context contains or lacks.\n"
        f"4. If you know the answer from history, just say it.\n"
        f"5. **FORMATTING**: Use Markdown to structure your response. Use **bold** for key terms, lists for steps/items, and short paragraphs for readability.\n"
        f"6. If you cannot answer based on any available information, politely say so."
    )
    
    try:
        log_trace("Calling completion_with_fallback...")
        with Timer("llm_call"):
            answer = completion_with_fallback(prompt)
        log_trace("Finished completion_with_fallback")
    except Exception as e:
        log_trace(f"Error in reasoning: {e}")
        answer = f"Error during reasoning: {e}"
    
    return {"current_answer": answer, "iteration": iteration + 1}


@traceable(name="RLM: Convergence Check", run_type="chain")
def convergence_check(state: RLMState):
    # Check iterations (keeping original logic)
    if state["iteration"] >= 2:
        return "end"
    
    # Only recurse if answer indicates uncertainty
    answer = state.get("current_answer", "").lower()
    if "i don't know" in answer or "no information" in answer:
        return "recurse"
    
    return "end"


def cache_check_condition(state: RLMState):
    if state.get("current_answer") and "Cache" in state.get("context", ""):
        return "end"
    return "retrieve"


# Build Graph (unchanged)
workflow = StateGraph(RLMState)

workflow.add_node("check_cache", check_cache_node)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("reason", reason_node)

workflow.set_entry_point("check_cache")

workflow.add_conditional_edges(
    "check_cache",
    cache_check_condition,
    {
        "end": END,
        "retrieve": "retrieve"
    }
)

workflow.add_edge("retrieve", "reason")

workflow.add_conditional_edges(
    "reason",
    convergence_check,
    {
        "recurse": "retrieve", 
        "end": END
    }
)

app = workflow.compile()


@trace_chain(name="RLM: Full Query Pipeline")
async def run_rlm_query(query: str, session_id: str, chat_history: List[Dict] = []):
    """Main entry point with timing instrumentation."""
    # Start timing
    request_id = TimingContext.start_request(f"chat_{int(time.time()*1000)}")
    log_trace(f"Starting RLM query: {query[:50]}...")
    
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "chat_history": chat_history,
        "context": "",
        "current_answer": "",
        "iteration": 0,
        "query": query
    }
    
    try:
        async with AsyncTimer("total_rlm_pipeline"):
            result = await app.ainvoke(initial_state)
        
        answer = result["current_answer"]
        
        # Cache successful responses
        if answer and "Error" not in answer:
            memory_cache[query] = answer
            if redis_client:
                try:
                    redis_client.setex(f"faq:{query}", 3600, answer)
                except:
                    pass
        
        return {
            "answer": answer,
            "context": result.get("context", "")
        }
        
    finally:
        # Print timing report
        timing = TimingContext.end_request()
        if timing:
            print(timing.format_report())
