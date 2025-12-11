"""
General Chatbot Module.
Handles AI-powered conversations using Groq's LLM models.
"""

from langchain_groq import ChatGroq
from config import GROQ_API_KEY, MODEL_NAME, MODEL_TEMPERATURE


class Chatbot:
    """A general-purpose AI chatbot powered by Groq."""
    
    def __init__(self):
        """Initialize the chatbot with the configured model."""
        self.llm = ChatGroq(
            model=MODEL_NAME,
            temperature=MODEL_TEMPERATURE,
            api_key=GROQ_API_KEY
        )
    
    def get_response(self, query: str) -> str:
        """
        Generate a response for the given query.
        
        Args:
            query: The user's question or message.
            
        Returns:
            The AI-generated response as a string.
        """
        try:
            response = self.llm.invoke(query)
            return response.content
        except Exception as e:
            return f"Error generating response: {str(e)}"


def create_chatbot() -> Chatbot:
    """
    Factory function to create a Chatbot instance.
    
    Returns:
        A configured Chatbot instance.
    """
    return Chatbot()
