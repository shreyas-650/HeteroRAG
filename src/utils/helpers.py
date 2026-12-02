import streamlit as st
from langchain_community.document_loaders import WebBaseLoader,DirectoryLoader,CSVLoader,TextLoader,PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter,Language

def Search_Pipeline(source):
    docs = []
    if source.startswith(("http://", "https://")):
        docs = WebBaseLoader(source).load()
        splitter = RecursiveCharacterTextSplitter.from_language(language=Language.HTML,chunk_size=100,chunk_overlap=0)
    else:
        txt_docs = DirectoryLoader(source,glob=['**/*.txt','**/*.md'],loader_cls=TextLoader,loader_kwargs={'autodetect_encoding': True}).load()
        pdf_docs = DirectoryLoader(source,glob='**/*.pdf',loader_cls=PyPDFLoader).load()
        csv_docs = DirectoryLoader(source,glob='**/*.csv',loader_cls=CSVLoader).load()
        docs = txt_docs + pdf_docs + csv_docs
    return docs