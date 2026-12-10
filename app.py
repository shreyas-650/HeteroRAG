from src.ingestion.loader import loader
from src.chunking.chunker import get_chunks
from src.vectordb.vector_store import vector_store
from src.retrieval.retriever import retriever
from src.chatbot.prompt import get_prompt
from src.chatbot.llm import deepseek,ollama,google
from src.chatbot.history import get_history
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.runnables import RunnableParallel
from operator import itemgetter
import streamlit as st
import tempfile
import os
import hashlib
from dotenv import load_dotenv
load_dotenv()

# Streamlit Headers Section
st.set_page_config(
    page_title="HeteroRAG",
    page_icon="📄",
    layout="wide"
)
st.title('Hetero RAG')
st.sidebar.title('Upload The Document')

# Streamlit Uploaded Files Section
uploaded_files = st.sidebar.file_uploader(
    'Upload Documents',
    type=['pdf','docx','txt','md','pptx','csv'],
    accept_multiple_files=True
    
)

# Check for File Change
file_signature = tuple(
    (file.name, hashlib.sha256(file.getvalue()).hexdigest())
    for file in uploaded_files
)

if not uploaded_files:
    st.info('Please Upload The File')
    st.stop()



# Chatbot Session State
if ("chatbot" not in st.session_state or st.session_state.get('file_signature') != file_signature):
    # Document Processing....
    with st.spinner("Processing Documents..."):
        # Create Temp Directory
        with tempfile.TemporaryDirectory() as source:
            # Save Uploaded Documents
            for uploaded_file in uploaded_files:
                file_path = os.path.join(
                    source, os.path.basename(uploaded_file.name)
                )
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
            # Load All The Documents         
            st.session_state.docs = loader(path=source)
        # Create Chunks
        st.session_state.chunks = get_chunks(docs=st.session_state.docs)
        # Create Vector Store
        st.session_state.vectorstore = vector_store(st.session_state.chunks)
        # Create Retriever
        st.session_state.retriever = retriever(st.session_state.vectorstore, 10)
        # Initialize LLM & Prompt
        st.session_state.LLM = google()
        st.session_state.prompt = get_prompt()
        # Initialize Chat History
        st.session_state.chat_history = {}
        
        # RAG Chain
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
        st.session_state.file_signature = file_signature
    st.success("Documents Processed Successfully")

history = get_history('shreyas')

for message in history.messages:
    role = 'user' if message.type == 'human' else 'assistant'
    with st.chat_message(role):
        st.write(message.text)
    
# Ask for Query...
query = st.chat_input("Ask anything about your document")

if query:
    with st.chat_message("user"):
        st.write(query)
    with st.chat_message("assistant"):
        with st.spinner("Generating Response..."):
            response = st.session_state.chatbot.invoke(
                {"query": query},
                config={
                    "configurable": {
                        "session_id": "shreyas"
                    }
                }
            )
            st.write(response.text)