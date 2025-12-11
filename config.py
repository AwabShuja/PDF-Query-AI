"""
Configuration settings for the AI Chatbot application.
Handles environment variables and application constants.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# API Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Model Configuration
MODEL_NAME = "llama-3.1-8b-instant"  # Best Groq model for chat and RAG
MODEL_TEMPERATURE = 0

# Embedding Configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Text Splitting Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

# Validate API Key
def validate_api_key():
    """Check if the API key is configured."""
    if not GROQ_API_KEY:
        raise ValueError(
            "Groq API Key not found. Please set GROQ_API_KEY in your .env file."
        )
    return True
