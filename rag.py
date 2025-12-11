"""
RAG (Retrieval-Augmented Generation) Module.
Handles PDF processing, text extraction, embedding, and question-answering.
"""

import PyPDF2
from typing import Optional
from langchain.text_splitter import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

from config import (
    GROQ_API_KEY, 
    MODEL_NAME, 
    MODEL_TEMPERATURE,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


class PDFProcessor:
    """Handles PDF text extraction and processing."""
    
    @staticmethod
    def extract_text(pdf_file) -> str:
        """
        Extract text content from a PDF file.
        
        Args:
            pdf_file: A file-like object containing the PDF.
            
        Returns:
            Extracted text as a string.
            
        Raises:
            ValueError: If no text could be extracted from the PDF.
        """
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
        
        if not text.strip():
            raise ValueError("Could not extract any text from the PDF. The file might be empty or image-based.")
        
        return text
    
    @staticmethod
    def split_text(text: str) -> list:
        """
        Split text into chunks for embedding.
        
        Args:
            text: The text to split.
            
        Returns:
            A list of text chunks.
        """
        text_splitter = CharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        return text_splitter.split_text(text)


class RAGSystem:
    """
    Retrieval-Augmented Generation system for PDF-based Q&A.
    
    This class handles the complete RAG pipeline:
    1. Creating embeddings from text chunks
    2. Storing embeddings in a vector database
    3. Retrieving relevant context for questions
    4. Generating answers using the LLM
    """
    
    def __init__(self):
        """Initialize the RAG system components."""
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.vector_store: Optional[FAISS] = None
        self.qa_chain = None
        self.memory = None
        self._is_initialized = False
    
    def initialize(self, text_chunks: list) -> None:
        """
        Initialize the RAG system with text chunks.
        
        Args:
            text_chunks: List of text chunks to create embeddings from.
        """
        # Create vector store from text chunks
        self.vector_store = FAISS.from_texts(text_chunks, self.embeddings)
        retriever = self.vector_store.as_retriever()
        
        # Initialize conversation memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        # Create the LLM
        llm = ChatGroq(
            model=MODEL_NAME,
            temperature=MODEL_TEMPERATURE,
            api_key=GROQ_API_KEY
        )
        
        # Create the conversational retrieval chain
        self.qa_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=retriever,
            memory=self.memory
        )
        
        self._is_initialized = True
    
    def ask(self, question: str) -> str:
        """
        Ask a question about the processed PDF.
        
        Args:
            question: The question to ask.
            
        Returns:
            The AI-generated answer.
            
        Raises:
            RuntimeError: If the system hasn't been initialized with a PDF.
        """
        if not self._is_initialized:
            raise RuntimeError("RAG system not initialized. Please process a PDF first.")
        
        try:
            response = self.qa_chain.invoke({"question": question})
            
            # Extract answer from response
            if isinstance(response, dict) and "answer" in response:
                return response["answer"]
            return str(response)
            
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def reset(self) -> None:
        """Reset the RAG system for a new PDF."""
        self.vector_store = None
        self.qa_chain = None
        self.memory = None
        self._is_initialized = False
    
    @property
    def is_ready(self) -> bool:
        """Check if the RAG system is ready to answer questions."""
        return self._is_initialized


def process_pdf(pdf_file) -> tuple:
    """
    Process a PDF file and return a configured RAG system.
    
    Args:
        pdf_file: A file-like object containing the PDF.
        
    Returns:
        A tuple of (RAGSystem instance, success message or error).
    """
    try:
        # Extract text from PDF
        text = PDFProcessor.extract_text(pdf_file)
        
        # Split text into chunks
        text_chunks = PDFProcessor.split_text(text)
        
        # Initialize RAG system
        rag_system = RAGSystem()
        rag_system.initialize(text_chunks)
        
        return rag_system, f"Successfully processed PDF with {len(text_chunks)} text chunks."
        
    except Exception as e:
        return None, f"Error processing PDF: {str(e)}"
