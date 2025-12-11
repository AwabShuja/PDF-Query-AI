# 🤖 AI Chatbot with RAG System

A Streamlit-based AI chatbot application that provides two powerful features:
1. **General AI Chatbot** - Chat with an AI assistant powered by Groq's Llama 3.1 model
2. **PDF Chat (RAG System)** - Upload PDF documents and ask questions about their content

## ✨ Features

- 💬 **General Chatbot**: Have conversations with an AI assistant on any topic
- 📄 **PDF Question Answering**: Upload PDFs and get accurate answers from their content
- 🔍 **RAG (Retrieval-Augmented Generation)**: Uses vector embeddings for context-aware responses
- 🎨 **Clean UI**: Modern, responsive interface built with Streamlit
- 💾 **Chat History**: Maintains conversation history within sessions

## 🏗️ Project Structure

```
├── app.py              # Main Streamlit application (UI)
├── chatbot.py          # General chatbot module
├── rag.py              # RAG system for PDF processing
├── config.py           # Configuration and settings
├── requirements.txt    # Project dependencies
├── .env.example        # Environment variables template
├── .gitignore          # Git ignore rules
└── README.md           # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or higher
- Groq API Key (for Llama model)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ai-chatbot-rag.git
   cd ai-chatbot-rag
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   # Copy the example file
   cp .env.example .env
   
   # Edit .env and add your Groq API key
   GROQ_API_KEY=your_actual_api_key_here
   ```

5. **Get your Groq API Key**
   - Visit [Groq Console](https://console.groq.com/keys)
   - Create a new API key
   - Add it to your `.env` file

### Running the Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## 📖 Usage

### General Chatbot
1. Navigate to "💬 General Chatbot" from the sidebar
2. Type your question in the input field
3. Get AI-powered responses instantly

### Chat with PDF
1. Navigate to "📄 Chat with PDF" from the sidebar
2. Upload a PDF file using the file uploader
3. Wait for the PDF to be processed
4. Ask questions about the document content
5. Get accurate answers based on the PDF content

## 🛠️ Technology Stack

- **Frontend**: [Streamlit](https://streamlit.io/)
- **LLM Framework**: [LangChain](https://langchain.com/)
- **AI Model**: [Groq Llama 3.1](https://groq.com/)
- **Embeddings**: [HuggingFace Sentence Transformers](https://huggingface.co/sentence-transformers)
- **Vector Store**: [FAISS](https://github.com/facebookresearch/faiss)
- **PDF Processing**: [PyPDF2](https://pypdf2.readthedocs.io/)

## 📁 Module Descriptions

### `config.py`
Central configuration file that handles:
- Environment variable loading
- Model settings (name, temperature)
- Embedding configuration
- API key validation

### `chatbot.py`
General chatbot module providing:
- `Chatbot` class for AI conversations
- Factory function for creating chatbot instances
- Error handling for API calls

### `rag.py`
RAG system module containing:
- `PDFProcessor` class for text extraction and chunking
- `RAGSystem` class for vector store and retrieval chain
- PDF processing pipeline with error handling

### `app.py`
Main Streamlit application with:
- Multi-page navigation
- Session state management
- Chat UI components
- Integration of all modules

## ⚙️ Configuration

You can customize the application by modifying `config.py`:

```python
# Model settings
MODEL_NAME = "llama-3.1-8b-instant"
MODEL_TEMPERATURE = 0

# Embedding settings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Text splitting settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- [LangChain](https://langchain.com/) for the amazing LLM framework
- [Streamlit](https://streamlit.io/) for the intuitive UI framework
- [Groq](https://groq.com/) for the ultra-fast Llama inference
