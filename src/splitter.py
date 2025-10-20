from langchain_text_splitters import RecursiveCharacterTextSplitter

def text_splitter(docs=None, chunk_size=600, chunk_overlap=100):
    """Split text documents into smaller chunks for embedding and retrieval."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    doc_splits = splitter.split_documents(docs)
    return doc_splits