from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader,
    CSVLoader,
    Docx2txtLoader,
    UnstructuredPowerPointLoader
)

import os


def loader(path):

    txt_docs = DirectoryLoader(
        path,
        glob=["**/*.txt", "**/*.md"],
        loader_cls=TextLoader,
        loader_kwargs={"autodetect_encoding": True}
    ).load()

    pdf_docs = DirectoryLoader(
        path,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader
    ).load()

    csv_docs = DirectoryLoader(
        path,
        glob="**/*.csv",
        loader_cls=CSVLoader
    ).load()

    docx_docs = DirectoryLoader(
        path,
        glob="**/*.docx",
        loader_cls=Docx2txtLoader
    ).load()

    pptx_docs = DirectoryLoader(
        path,
        glob="**/*.pptx",
        loader_cls=UnstructuredPowerPointLoader
    ).load()

    docs = (
        txt_docs
        + pdf_docs
        + csv_docs
        + docx_docs
        + pptx_docs
    )

    # Preserve original file names
    for doc in docs:
        if "source" in doc.metadata:
            doc.metadata["source"] = os.path.basename(doc.metadata["source"])
    return docs