import os
from dotenv import load_dotenv

# Resolve the backend directory
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))

# Load environment variables relative to the backend directory
load_dotenv(os.path.join(BACKEND_DIR, ".env"))

# Default configuration for accuracy optimization
default_config = {
    "model": "gemini-3.5-flash",
    "chunk_size": 800,  # Smaller chunks for better precision
    "chunk_overlap": 300,  # Higher overlap to prevent information loss
    "retrieval_count": 8,  # More documents retrieved
    "evaluation_enabled": True,
    "temperature": 0.1,
    "search_strategy": "mmr",  # Use MMR for diverse results
    "retrieval_mode": "adaptive",
    "confidence_threshold": 0.5,  # Lower threshold to get more documents
    "prompt_template": "default",
    "max_context_length": 6000  # Larger context window
}
