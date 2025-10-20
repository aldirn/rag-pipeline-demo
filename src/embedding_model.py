from langchain_huggingface import HuggingFaceEmbeddings

def embedding_model(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    """Wrap a HuggingFace sentence transformer for document embeddings."""
    model = HuggingFaceEmbeddings(model_name=model_name)
    return model