from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
# Returns Embedding Model to Vector Store

def get_Ollama_embed_model():
    return OllamaEmbeddings(model='qwen3-embedding:0.6b') # nomic-embed-text
def get_HF_embed_model():
    return HuggingFaceEmbeddings(model='sentence-transformers/all-MiniLM-L6-v2')
def get_gemini_embed_model():
    return GoogleGenerativeAIEmbeddings(model='gemini-embedding-2')