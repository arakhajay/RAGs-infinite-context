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

## Usage

1. Open Streamlit app.
2. Upload a PDF/Text file to Ingest.
3. Chat with the bot. The bot uses a recursive reasoning loop to refine answers.


##workflow 
<img width="3180" height="8192" alt="Redis FAQ Context Flow-2026-01-21-103625" src="https://github.com/user-attachments/assets/cddf8904-ed79-4343-b2ed-c16cfa0edbb8" />

