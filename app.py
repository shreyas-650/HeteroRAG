from src.ingestion.loader import loader
from src.chunking.chunker import get_chunks
from src.vectordb.vector_store import vector_store
from src.retrieval.retriever import retriever
from src.chatbot.prompt import get_prompt
from src.chatbot.llm import deepseek,ollama
from src.chatbot.history import get_history
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.runnables import RunnableParallel
from operator import itemgetter
import streamlit as st
import tempfile
from dotenv import load_dotenv
load_dotenv()

# Streamlit Headers Section
st.title('Hetero RAG')
st.sidebar.title('Upload The Document')

# Streamlit Uploaded File Section
uploaded_file = st.sidebar.file_uploader('Upload Document',type=['pdf','docx','txt'])
if not uploaded_file:
    st.info('Please Upload The File')
    st.stop()

with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
    tmp.write(uploaded_file.getbuffer())
    file_path = tmp.name

# Chatbot Session State
if "chatbot" not in st.session_state:
    st.session_state.docs = loader(path=file_path)
    st.session_state.chunks = get_chunks(docs=st.session_state.docs)
    st.session_state.vectorstore = vector_store(st.session_state.chunks)
    st.session_state.retriever = retriever(st.session_state.vectorstore, 10)
    st.session_state.LLM = ollama()
    st.session_state.prompt = get_prompt()
    
    # Gives The Retrived Content and Query To The LLM
    st.session_state.chain = RunnableParallel({
        'retrieved_context': itemgetter('query') | st.session_state.retriever,
        'query': itemgetter('query'),
        'chat_history': itemgetter('chat_history')
    }) | st.session_state.prompt | st.session_state.LLM
    
    # Main ChatBot Wrapper With Message History
    st.session_state.chatbot = RunnableWithMessageHistory(
        st.session_state.chain,
        get_history,
        input_messages_key='query',
        history_messages_key='chat_history',
    )

# Ask for Query...
query = st.chat_input("Ask anything about your document")

if query:
    response = st.session_state.chatbot.invoke(
        {'query': query},
        config={
            'configurable': {
                'session_id': 'shreyas'
            }
        }
    )
    st.write(response.content)