from langchain_community.vectorstores import FAISS
from src.embeddings.embedder import get_HF_embed_model,get_Ollama_embed_model,get_gemini_embed_model

def vector_store(chunks):
    return FAISS.from_documents(documents=chunks,embedding=get_gemini_embed_model())