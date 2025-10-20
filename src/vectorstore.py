from langchain_core.vectorstores import InMemoryVectorStore

def vector_store(embedding_model, documents):
    """Build an in-memory vector store from documents."""
    vector_store = InMemoryVectorStore.from_documents(
        documents=documents,
        embedding=embedding_model,
    )
    return vector_store