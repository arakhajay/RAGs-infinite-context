# RLM Style Recursive RAG Chatbot

This project implements a Recursive Language Model (RLM) style RAG system using LangGraph, LlamaIndex, and FastAPI/Streamlit.

## Architecture

- **Recursive Reasoner**: Iterative retrieval and reasoning loop using LangGraph.
- **Retrieval**: Hybrid approach (Vector Store + Placeholder for SQL).
- **Memory**: Ephemeral state in LangGraph, Long-term in Vector Store.
- **Cache**: Redis for FAQ caching.
- **Frontend**: Streamlit.
- **Backend**: FastAPI.

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Backend (FastAPI)**:
   ```bash
   python -m uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
   ```

3. **Run Frontend (Streamlit)**:
   ```bash
   python -m streamlit run src/app.py
   ```

## Configuration

- Edit `.env` to set your API Keys (OPENAI/DEEPSEEK) and Redis URL.
- Edit `src/core/config.py` for app settings.

## Performance Evaluation (Ragas)

We use the [Ragas](https://github.com/explodinggradients/ragas) framework to objectively measure the quality of our RAG pipeline.

### Latest Benchmark Results

| Metric | Score | Description |
| :--- | :--- | :--- |
| **Faithfulness** | **99.7%** | The answers are factually consistent with the retrieved context (Low Hallucination). |
| **Context Precision** | **95.2%** | The retrieved documents are highly relevant to the query (High Signal-to-Noise). |
| **Answer Relevancy** | **87.6%** | The answers directly address the user's intent. |
| **Context Recall** | **76.2%** | The retriever found most of the necessary information. |

*Evaluation Date: January 21, 2026*

### How to Run Evaluation
1. **Capture Live Data**:
   ```bash
   python evaluation/capture_and_evaluate.py
   ```
2. **View Results**:
   Results are saved to `evaluation/live_evaluation_results.csv`.

## Usage

1. Open Streamlit app.
2. Upload a PDF/Text file to Ingest.
3. Chat with the bot. The bot uses a recursive reasoning loop to refine answers.


## workflow 
🏗️ Complete Application Architecture & Flow
High-Level Overview
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              USER BROWSER                                       │
└────────────────────────────────────┬────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         STREAMLIT FRONTEND (app.py)                             │
│                              Port: 8502                                         │
│  ┌─────────────────┐   ┌─────────────────┐   ┌────────────────────────────┐    │
│  │  Chat Interface │   │  Knowledge Base │   │  Session State (Memory)    │    │
│  │  - User Input   │   │  - File Upload  │   │  - st.session_state        │    │
│  │  - Chat Display │   │  - Doc Listing  │   │  - messages[]              │    │
│  └────────┬────────┘   └────────┬────────┘   └──────────────┬─────────────┘    │
└───────────┼─────────────────────┼───────────────────────────┼──────────────────┘
            │                     │                           │
            │ POST /api/v1/chat   │ POST /api/v1/ingest       │ POST /api/v1/memory/consolidate
            ▼                     ▼                           ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                          FASTAPI BACKEND (main.py)                              │
│                              Port: 8000                                         │
│  ┌───────────────────────────────────────────────────────────────────────────┐  │
│  │  Endpoints:                                                               │  │
│  │    /api/v1/chat         → run_rlm_query()     (RLM Engine)               │  │
│  │    /api/v1/ingest       → process_upload()    (Ingestion)                │  │
│  │    /api/v1/memory/consolidate → archive_chat_to_vector_store() (Memory)  │  │
│  │    /api/v1/timing/*     → Timing Debug Endpoints                         │  │
│  └───────────────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────┬────────────────────────────────────────────┘
                                     │
                                     ▼
Detailed RLM Query Flow (Chat Request)
┌─────────────────────────────────────────────────────────────────────────────────┐
│                          RLM ENGINE (rlm_engine.py)                             │
│                      LangGraph-Based Recursive Workflow                         │
└─────────────────────────────────────────────────────────────────────────────────┘
                                     │
    ┌────────────────────────────────┼────────────────────────────────┐
    │                                │                                │
    ▼                                ▼                                ▼
┌──────────────┐            ┌──────────────┐               ┌──────────────────┐
│    START     │            │   RLMState   │               │  Input Context   │
│              │────────────│   (State)    │◄──────────────│  - query         │
│              │            │              │               │  - session_id    │
└──────┬───────┘            └──────────────┘               │  - chat_history  │
       │                                                   └──────────────────┘
       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                            NODE 1: check_cache                               │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │  1. Hash the query                                                      │ │
│  │  2. Check Redis for cached response                                     │ │
│  │  3. If HIT → Return cached answer → END                                 │ │
│  │  4. If MISS → Continue to "retrieve"                                    │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────────┘
       │
       │ Cache MISS
       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                            NODE 2: retrieve                                  │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │  1. Get Vector Store Index (ChromaDB)                                   │ │
│  │  2. Create query engine with top_k similarity                           │ │
│  │  3. Retrieve relevant document chunks                                   │ │
│  │  4. If context is too large → Apply recursive_summarize()               │ │
│  │  5. Format chat history + retrieved context                             │ │
│  │  6. Update state.context                                                │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                            NODE 3: reason                                    │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │  1. Build prompt with: system instruction + context + chat_history      │ │
│  │  2. Call LLM via completion_with_fallback()                            │ │
│  │  3. Parse response                                                      │ │
│  │  4. Update state.current_answer                                         │ │
│  │  5. Increment state.iteration                                           │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                       CONDITIONAL: convergence_check                          │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │  IF iteration >= max_iterations  → "end"                                │ │
│  │  ELSE (answer not satisfactory)  → "recurse" (back to retrieve)         │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────────┘
       │
       │ "end"
       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                               END NODE                                       │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │  1. Cache final answer in Redis (with TTL)                              │ │
│  │  2. Return state.current_answer to FastAPI                              │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────────┘
LLM Manager - Fallback Strategy
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        LLM MANAGER (llm_manager.py)                             │
│                         Multi-Provider Fallback                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
                    completion_with_fallback(prompt)
                                  │
                                  ▼
                    ┌─────────────────────────────┐
                    │   Priority 1: OpenAI       │
                    │   (GPT-4o-mini)            │
                    └──────────────┬──────────────┘
                                   │
                         ┌─────────┴─────────┐
                         │                   │
                      SUCCESS              FAIL
                         │                   │
                         ▼                   ▼
                    ┌─────────┐   ┌─────────────────────────────┐
                    │ RETURN  │   │   Priority 2: DeepSeek      │
                    │ Response│   │   (deepseek-chat)           │
                    └─────────┘   └──────────────┬──────────────┘
                                                 │
                                       ┌─────────┴─────────┐
                                       │                   │
                                    SUCCESS              FAIL
                                       │                   │
                                       ▼                   ▼
                                  ┌─────────┐   ┌─────────────────────────────┐
                                  │ RETURN  │   │   Priority 3: Groq          │
                                  │ Response│   │   (Llama 3.3 70B)           │
                                  └─────────┘   └──────────────┬──────────────┘
                                                               │
                                                     ┌─────────┴─────────┐
                                                     │                   │
                                                  SUCCESS              FAIL
                                                     │                   │
                                                     ▼                   ▼
                                                ┌─────────┐   ┌─────────────────────────────┐
                                                │ RETURN  │   │   Priority 4: Perplexity    │
                                                │ Response│   │   (sonar-pro)               │
                                                └─────────┘   └──────────────┬──────────────┘
                                                                             │
                                                                   ┌─────────┴─────────┐
                                                                   │                   │
                                                                SUCCESS              FAIL
                                                                   │                   │
                                                                   ▼                   ▼
                                                              ┌─────────┐        ┌─────────────┐
                                                              │ RETURN  │        │ ALL FAILED  │
                                                              │ Response│        │ Error Msg   │
                                                              └─────────┘        └─────────────┘
Memory Consolidation Flow
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        MEMORY MANAGEMENT (memory.py)                            │
└─────────────────────────────────────────────────────────────────────────────────┘
                When Token Usage >= SUMMARY_THRESHOLD
                                  │
                                  ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                     archive_chat_to_vector_store()                               │
│  ┌────────────────────────────────────────────────────────────────────────────┐  │
│  │  1. Format chat history → Single text string                              │  │
│  │  2. Call recursive_summarize() → Compressed summary                       │  │
│  │  3. Compute content hash (SHA256) for deduplication                       │  │
│  │  4. Create LlamaIndex Document with metadata                              │  │
│  │  5. Insert into ChromaDB Vector Store                                     │  │
│  │  6. Return summary text                                                   │  │
│  └────────────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
                       ┌─────────────────────────┐
                       │  Clear Session Messages │
                       │  Keep [system_summary]  │
                       │  message in history     │
                       └─────────────────────────┘
Document Ingestion Flow
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        INGESTION (ingestion.py)                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
                    File Upload (PDF, DOCX, TXT)
                                  │
                                  ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                          process_upload()                                        │
│  ┌────────────────────────────────────────────────────────────────────────────┐  │
│  │  1. Save file to data/uploads/                                            │  │
│  │  2. Parse document (SimpleDirectoryReader or equivalent)                  │  │
│  │  3. Chunk text into appropriate segments                                  │  │
│  │  4. Generate embeddings (via LlamaIndex / HuggingFace model)              │  │
│  │  5. Store chunks + embeddings in ChromaDB                                 │  │
│  │  6. Invalidate vector store cache                                         │  │
│  └────────────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────────┘
Data Stores & Caching Architecture
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              DATA LAYER                                         │
└─────────────────────────────────────────────────────────────────────────────────┘
    ┌───────────────────┐     ┌───────────────────┐     ┌───────────────────────┐
    │       REDIS       │     │     CHROMADB      │     │   FILE SYSTEM         │
    │    (Key-Value)    │     │   (Vector Store)  │     │                       │
    ├───────────────────┤     ├───────────────────┤     ├───────────────────────┤
    │                   │     │                   │     │                       │
    │  Query Cache:     │     │  Embeddings:      │     │  data/uploads/        │
    │  ┌─────────────┐  │     │  ┌─────────────┐  │     │    └── uploaded docs  │
    │  │ hash:query  │──│     │  │ doc_chunk_1 │  │     │                       │
    │  │ → response  │  │     │  │ [0.12, ...]│  │     │  data/chroma/         │
    │  └─────────────┘  │     │  ├─────────────┤  │     │    └── vector DB     │
    │                   │     │  │ doc_chunk_2 │  │     │                       │
    │  Session State:   │     │  │ [0.45, ...]│  │     │                       │
    │  (Optional)       │     │  ├─────────────┤  │     │                       │
    │                   │     │  │ chat_summary│  │     │                       │
    │  TTL: Time-based  │     │  │ [0.78, ...]│  │     │                       │
    │  expiration       │     │  └─────────────┘  │     │                       │
    │                   │     │                   │     │                       │
    └───────────────────┘     └───────────────────┘     └───────────────────────┘
          │                           │                          │
          │                           │                          │
          └───────────────────────────┴──────────────────────────┘
                                      │
                            ┌─────────┴─────────┐
                            │  Retrieval Query  │
                            │  (Similarity)     │
                            └───────────────────┘
Complete End-to-End Request Flow
┌─────────────────────────────────────────────────────────────────────────────────┐
│                            COMPLETE REQUEST FLOW                                │
└─────────────────────────────────────────────────────────────────────────────────┘
 USER                    FRONTEND                  BACKEND                   EXTERNAL
  │                         │                         │                         │
  │  1. Type Question       │                         │                         │
  ├────────────────────────>│                         │                         │
  │                         │                         │                         │
  │                         │  2. POST /api/v1/chat   │                         │
  │                         │    { query, session_id, │                         │
  │                         │      history }          │                         │
  │                         ├────────────────────────>│                         │
  │                         │                         │                         │
  │                         │                         │  3. Check Redis Cache   │
  │                         │                         │◄────────────────────────│
  │                         │                         │                         │
  │                         │                         │  4. Query ChromaDB      │
  │                         │                         │     (Vector Search)     │
  │                         │                         │◄───────────────────────>│
  │                         │                         │                         │
  │                         │                         │  5. LLM Request         │
  │                         │                         │     (OpenAI/DeepSeek/   │
  │                         │                         │      Groq/Perplexity)   │
  │                         │                         ├────────────────────────>│
  │                         │                         │                         │
  │                         │                         │  6. LLM Response        │
  │                         │                         │◄────────────────────────│
  │                         │                         │                         │
  │                         │                         │  7. Cache in Redis      │
  │                         │                         ├────────────────────────>│
  │                         │                         │                         │
  │                         │  8. Return Response     │                         │
  │                         │◄────────────────────────│                         │
  │                         │                         │                         │
  │                         │  9. Update Session      │                         │
  │                         │     State (messages[])  │                         │
  │                         │                         │                         │
  │  10. Display Answer     │                         │                         │
  │◄────────────────────────│                         │                         │
  │                         │                         │                         │
Summary Table
Component	File	Purpose
Frontend	

app.py
Streamlit UI, session state, file upload
Backend API	

main.py
FastAPI endpoints, request routing
RLM Engine	

rlm_engine.py
LangGraph workflow: cache → retrieve → reason → loop
LLM Manager	

llm_manager.py
Multi-provider fallback (OpenAI → DeepSeek → Groq → Perplexity)
Vector Store	

vector_store.py
ChromaDB integration, singleton caches
Memory	

memory.py
Token counting, chat summarization, archiving
Summarizer	

summarizer.py
Recursive text summarization
Ingestion	

ingestion.py
Document parsing, chunking, embedding
Config	

config.py
Environment settings, thresholds
This is your complete application architecture! Let me know if you want me to dive deeper into any specific flow.

