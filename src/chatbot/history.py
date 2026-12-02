from langchain_community.chat_message_histories import ChatMessageHistory
import streamlit as st

# Returns Chat History
def get_history(session_id: str):
    
    # Initialize chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = {}
        
    # Adding/Returing Session ID in Chat History
    if session_id not in st.session_state.chat_history:
        st.session_state.chat_history[session_id]=ChatMessageHistory()
    return st.session_state.chat_history[session_id]