import streamlit as st
import requests
import os
from pathlib import Path
from src.core.config import settings

# Page Config (Must be first)
st.set_page_config(
    page_title="RLM RAG System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Dark Theme & CSS ---
st.markdown("""
<style>
    /* Main App Background */
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    
    /* Sidebar Background */
    [data-testid="stSidebar"] {
        background-color: #161B22;
        border-right: 1px solid #30363D;
    }
    
    /* Input Fields */
    .stTextInput>div>div>input, .stSelectbox>div>div>div {
        background-color: #0d1117;
        color: #C9D1D9;
        border: 1px solid #30363D;
        border-radius: 6px;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #FFFFFF !important;
        font-family: 'Inter', sans-serif;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #238636 0%, #2EA043 100%);
        color: white;
        border: none;
        border-radius: 6px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(46, 160, 67, 0.4);
    }
    
    /* Dataframes/Tables */
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 6px;
    }
    
    /* Cards/Metric Containers (Simulated) */
    .css-card {
        background-color: #161B22;
        border: 1px solid #30363D;
        padding: 1.5rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    
    /* Text Color Fix for Chat Messages */
    .stChatMessage p, [data-testid="stMarkdownContainer"] p {
        color: #FFFFFF !important;
    }
</style>
""", unsafe_allow_html=True)

# --- Navigation ---
with st.sidebar:
    st.title("🧠 RLM Console")
    st.markdown("Recursive Language Model Architecture v1.0")
    st.markdown("---")
    
    nav_selection = st.radio(
        "Navigation",
        ["Chat Interface", "Knowledge Base"],
        captions=["Query your data interactively", "Manage ingested documents"]
    )
    
    st.markdown("---")
    st.success("System Status: Online 🟢")

# --- Logic: Knowledge Base ---
if nav_selection == "Knowledge Base":
    st.title("📚 Knowledge Base Management")
    st.markdown("Manage the documents that power the RLM's recursive reasoning.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("📤 Ingest New Data")
        with st.container(border=True):
            uploaded_file = st.file_uploader(
                "Upload Document", 
                type=['pdf', 'txt', 'png', 'jpg', 'jpeg'],
                help="Supported formats: PDF, TXT, Images. Max size 200MB."
            )
            
            if uploaded_file and st.button("🚀 Process & Ingest"):
                files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
                try:
                    with st.spinner("Recursive Ingestion in progress..."):
                        response = requests.post(f"http://127.0.0.1:8000{settings.API_V1_STR}/ingest", files=files)
                    
                    if response.status_code == 200:
                        st.balloons()
                        st.success(f"✅ Successfully ingested: {uploaded_file.name}")
                    else:
                        st.error(f"❌ Ingestion Failed: {response.text}")
                except Exception as e:
                    st.error(f"⚠️ Connection Error: {e}")

    with col2:
        st.subheader("🗃️ Ingested Documents")
        
        # List files in data/uploads
        upload_dir = Path("data/uploads")
        if not upload_dir.exists():
            upload_dir.mkdir(parents=True, exist_ok=True)
            
        files = list(upload_dir.glob("*"))
        
        if not files:
            st.info("No documents found. Upload some to get started!")
        else:
            file_data = []
            for f in files:
                stats = f.stat()
                size_mb = stats.st_size / (1024 * 1024)
                file_data.append({
                    "Document Name": f.name,
                    "Size (MB)": f"{size_mb:.2f}",
                    "Ingested Date": "Today (Simulated)" # pathlib doesn't give nice access time reliably across OS without formatting
                })
            
            st.dataframe(
                file_data, 
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Document Name": st.column_config.TextColumn("Document Name", width="medium"),
                    "Size (MB)": st.column_config.NumberColumn("Size (MB)", format="%.2f MB"),
                }
            )

# --- Logic: Chat Interface ---
elif nav_selection == "Chat Interface":
    st.title("💬 Recursive RAG Chat")
    st.markdown("Ask complex questions. The RLM will recursively refine its answer.")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # --- Context Window Management ---
    from src.core.memory import calculate_token_usage
    from src.core.config import settings

    # Create a placeholder in the sidebar for dynamic updates
    context_stats_holder = st.sidebar.empty()

    def update_context_ui():
        """Updates the sidebar context window visualization based on current state."""
        current_tokens = calculate_token_usage(st.session_state.messages)
        usage_ratio = current_tokens / settings.CONTEXT_WINDOW_SIZE
        
        with context_stats_holder.container():
            st.markdown("### 🧠 Chat Context")
            if usage_ratio < 0.5:
                bar_color = "green"
            elif usage_ratio < settings.SUMMARY_THRESHOLD:
                bar_color = "orange"
            else:
                bar_color = "red"
            
            st.progress(min(usage_ratio, 1.0))
            st.caption(f"{current_tokens} / {settings.CONTEXT_WINDOW_SIZE} tokens ({usage_ratio:.1%})")
            return usage_ratio

    # Initial Render
    initial_usage = update_context_ui()

    # Auto-Consolidation Trigger (Check before processing new messages)
    if initial_usage >= settings.SUMMARY_THRESHOLD:
        st.sidebar.warning("⚠️ Context full! Consolidating...")
        try:
            consolidation_response = requests.post(
                f"http://127.0.0.1:8000{settings.API_V1_STR}/memory/consolidate",
                json={"messages": st.session_state.messages}
            )
            if consolidation_response.status_code == 200:
                summary_data = consolidation_response.json()
                summary_text = summary_data["summary"]
                
                # Replace history with summary
                st.session_state.messages = [
                    {"role": "system", "content": f"Previous Conversation Summary: {summary_text}"},
                    st.session_state.messages[-1] # Keep last message
                ]
                st.rerun()
            else:
                st.sidebar.error(f"Consolidation Failed: {consolidation_response.text}")
        except Exception as e:
            st.sidebar.error(f"Consolidation Error: {e}")

    # Chat Input
    if prompt := st.chat_input("What would you like to know?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            
            try:
                # Show a "Thinking" indicator for RLM
                with st.spinner("🌀 RLM is thinking recursively..."):
                    payload = {
                        "query": prompt, 
                        "session_id": "default",
                        # Pass history excluding the current user prompt (which is appended after)
                        # Actually good practice to send what we have so far
                        "history": st.session_state.messages 
                    }
                    response = requests.post(f"http://127.0.0.1:8000{settings.API_V1_STR}/chat", json=payload)
                
                if response.status_code == 200:
                    data = response.json()
                    full_response = data.get("response", "No response received.")
                    message_placeholder.markdown(full_response)
                else:
                    error_msg = f"❌ Error: {response.text}"
                    message_placeholder.error(error_msg)
                    full_response = error_msg
            except Exception as e:
                error_msg = f"⚠️ Connection Error: {e}"
                message_placeholder.error(error_msg)
                full_response = error_msg
                
        st.session_state.messages.append({"role": "assistant", "content": full_response})
        
        # Force update sidebar after new exchange
        update_context_ui()
