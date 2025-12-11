"""
AI Chatbot Application with RAG Support.
Main Streamlit application providing:
1. General AI Chatbot
2. PDF-based Question Answering (RAG)
"""

import streamlit as st
from config import validate_api_key
from chatbot import create_chatbot
from rag import process_pdf


# ============================================================
# Page Configuration
# ============================================================
st.set_page_config(
    page_title="AI Chatbot", 
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# Custom Styling
# ============================================================
st.markdown(
    """
    <style>
        .main-container {
            max-width: 70%;
            margin: auto;
        }
        .chat-bubble {
            padding: 12px 16px;
            border-radius: 12px;
            margin: 8px 0;
            width: fit-content;
            max-width: 80%;
        }
        .user-bubble {
            background-color: #dcf8c6;
            color: black;
            margin-left: auto;
        }
        .assistant-bubble {
            background-color: #f1f1f1;
            color: black;
        }
        .stTextInput > div > div > input {
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Session State Initialization
# ============================================================
def init_session_state():
    """Initialize session state variables."""
    if "chat_history_general" not in st.session_state:
        st.session_state.chat_history_general = []
    
    if "chat_history_pdf" not in st.session_state:
        st.session_state.chat_history_pdf = []
    
    if "rag_system" not in st.session_state:
        st.session_state.rag_system = None
    
    if "pdf_processed" not in st.session_state:
        st.session_state.pdf_processed = False
    
    if "chatbot" not in st.session_state:
        st.session_state.chatbot = None


def display_chat_message(role: str, message: str):
    """Display a chat message with appropriate styling."""
    if role == "user":
        st.markdown(
            f'<div class="chat-bubble user-bubble">👤 {message}</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="chat-bubble assistant-bubble">🤖 {message}</div>',
            unsafe_allow_html=True
        )


# ============================================================
# Page: Home
# ============================================================
def render_home_page():
    """Render the home page."""
    st.title("🤖 AI Chatbot")
    st.markdown("### Welcome to the AI Chatbot!")
    
    st.markdown("""
    This application provides two powerful AI-powered features:
    
    ---
    
    #### 📄 Chat with PDF (RAG System)
    Upload any PDF document and ask questions about its content. 
    The system uses **Retrieval-Augmented Generation (RAG)** to provide accurate, 
    context-aware answers based on your document.
    
    **How it works:**
    1. Upload a PDF file
    2. The system processes and indexes the content
    3. Ask any question about the document
    4. Get AI-powered answers with context from your PDF
    
    ---
    
    #### 💬 General Chatbot
    Have a conversation with an AI assistant powered by Groq's Llama 3.1 model.
    Ask questions on any topic and get intelligent responses.
    
    ---
    
    👈 **Use the sidebar to navigate between features.**
    """)
    
    st.sidebar.success("Select a feature from the navigation panel.")


# ============================================================
# Page: Chat with PDF (RAG)
# ============================================================
def render_pdf_chat_page():
    """Render the PDF chat page with RAG functionality."""
    st.title("📄 Chat with Your PDF")
    st.markdown("### Upload a PDF file and ask questions about its content.")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload PDF", 
        type=["pdf"], 
        key="pdf_uploader",
        help="Upload a PDF file to start asking questions."
    )
    
    # Process PDF when uploaded
    if uploaded_file is not None:
        # Check if this is a new file
        file_key = f"{uploaded_file.name}_{uploaded_file.size}"
        
        if "current_pdf" not in st.session_state or st.session_state.current_pdf != file_key:
            with st.spinner("🔄 Processing PDF... This may take a moment."):
                rag_system, message = process_pdf(uploaded_file)
                
                if rag_system:
                    st.session_state.rag_system = rag_system
                    st.session_state.pdf_processed = True
                    st.session_state.current_pdf = file_key
                    st.session_state.chat_history_pdf = []  # Reset chat for new PDF
                    st.success(f"✅ {message}")
                else:
                    st.error(f"❌ {message}")
                    st.session_state.pdf_processed = False
                    return
        
        # Chat interface
        if st.session_state.pdf_processed and st.session_state.rag_system:
            st.markdown("---")
            st.markdown("### 💬 Ask Questions")
            
            # Question input
            query = st.text_input(
                "Your question:",
                key="pdf_question",
                placeholder="What would you like to know about this document?"
            )
            
            if query:
                with st.spinner("🤔 Thinking..."):
                    response = st.session_state.rag_system.ask(query)
                    st.session_state.chat_history_pdf.append((query, response))
            
            # Display chat history
            if st.session_state.chat_history_pdf:
                st.markdown("### 📝 Conversation")
                for q, r in st.session_state.chat_history_pdf:
                    display_chat_message("user", q)
                    display_chat_message("assistant", r)
            
            # Clear chat button
            if st.session_state.chat_history_pdf:
                if st.button("🗑️ Clear Chat History", key="clear_pdf_chat"):
                    st.session_state.chat_history_pdf = []
                    st.rerun()
    else:
        st.info("⬆️ Please upload a PDF file to start chatting.")
        st.session_state.pdf_processed = False
        st.session_state.rag_system = None


# ============================================================
# Page: General Chatbot
# ============================================================
def render_chatbot_page():
    """Render the general chatbot page."""
    st.title("💬 AI Chatbot")
    st.markdown("### Ask any question and get AI-powered responses.")
    
    # Initialize chatbot if needed
    if st.session_state.chatbot is None:
        with st.spinner("Initializing chatbot..."):
            st.session_state.chatbot = create_chatbot()
    
    # Question input
    query = st.text_input(
        "Your message:",
        key="general_question",
        placeholder="Type your message here..."
    )
    
    if query:
        with st.spinner("🤔 Thinking..."):
            response = st.session_state.chatbot.get_response(query)
            st.session_state.chat_history_general.append((query, response))
    
    # Display chat history
    if st.session_state.chat_history_general:
        st.markdown("### 📝 Conversation")
        for q, r in st.session_state.chat_history_general:
            display_chat_message("user", q)
            display_chat_message("assistant", r)
        
        # Clear chat button
        if st.button("🗑️ Clear Chat History", key="clear_general_chat"):
            st.session_state.chat_history_general = []
            st.rerun()


# ============================================================
# Main Application
# ============================================================
def main():
    """Main application entry point."""
    # Initialize session state
    init_session_state()
    
    # Validate API key
    try:
        validate_api_key()
    except ValueError as e:
        st.error(f"⚠️ Configuration Error: {str(e)}")
        st.info("Please create a `.env` file with your `GROQ_API_KEY`.")
        st.stop()
    
    # Sidebar Navigation
    st.sidebar.title("🧭 Navigation")
    page = st.sidebar.radio(
        "Select a feature:",
        ["🏠 Home", "📄 Chat with PDF", "💬 General Chatbot"],
        label_visibility="collapsed"
    )
    
    # Render selected page
    st.markdown('<div class="main-container">', unsafe_allow_html=True)
    
    if page == "🏠 Home":
        render_home_page()
    elif page == "📄 Chat with PDF":
        render_pdf_chat_page()
    elif page == "💬 General Chatbot":
        render_chatbot_page()
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "Made with ❤️ using [LangChain](https://langchain.com/) & [Streamlit](https://streamlit.io/)"
    )


if __name__ == "__main__":
    main()
