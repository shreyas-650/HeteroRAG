

def Search_Pipeline(source,q_value,k_value=3,embedding_model=1,vector=1):
    docs = []
    if source.startswith(("http://", "https://")):
        docs = WebBaseLoader(source).load()
        splitter = RecursiveCharacterTextSplitter.from_language(language=Language.HTML,chunk_size=100,chunk_overlap=0)
    else:
        txt_docs = DirectoryLoader(source,glob=['**/*.txt','**/*.md'],loader_cls=TextLoader,loader_kwargs={'autodetect_encoding': True}).load()
        pdf_docs = DirectoryLoader(source,glob='**/*.pdf',loader_cls=PyPDFLoader).load()
        csv_docs = DirectoryLoader(source,glob='**/*.csv',loader_cls=CSVLoader).load()
        docs = txt_docs + pdf_docs + csv_docs
        splitter = RecursiveCharacterTextSplitter(chunk_size=100,chunk_overlap=0)
    chunks = splitter.split_documents(docs)
    #Selecting Embedding Model:
    if embedding_model==1:
        embedding = OllamaEmbeddings(model='nomic-embed-text')
    else:
        embedding = HuggingFaceEmbeddings(model='sentence-transformers/all-MiniLM-L6-v2')

    #Selecting Vector DataBase Type:
    if vector == 1:
        vector_store = Chroma(embedding_function=embedding,persist_directory='Chroma_db')
        vector_store.add_documents(chunks)
    else:
        vector_store = FAISS.from_documents(chunks,embedding)

    #Similarity Search
    result = vector_store.similarity_search(query=q_value,k=k_value)
    return result