from src.loader import docs_loader
from src.splitter import text_splitter
from src.vectorstore import vector_store
from src.embedding_model import embedding_model
from src.chat_model import chat_model
from src.retriever_tool import retriever_tool
from src.rag_graph import RAGGraph
import os
from dotenv import load_dotenv
load_dotenv() # load .env to environment


class RAGPipeline:
    """Main RAG pipeline integrating document loading, embedding, retrieval, and graph orchestration."""

    def __init__(self, urls: list[str]):
        self.urls = urls
        self.embedding_model = None
        self.chat_model = None
        self.vectorstore = None
        self.retriever_tool = None
        self.graph = None

    def setup(self):
        """Initialize and prepare all components for the RAG workflow."""
        print("Loading documents...")
        docs = docs_loader(self.urls)

        print("Splitting documents...")
        split_docs = text_splitter(docs)

        print("Initializing embedding model...")
        self.embedding_model = embedding_model()

        print("Building vector store...")
        self.vectorstore = vector_store(embedding_model=self.embedding_model, documents=split_docs)

        print("Creating retriever tool...")
        self.retriever_tool = retriever_tool(vectorstore=self.vectorstore)

        print("Initializing chat model...")
        self.chat_model = chat_model(
            model_name="",
            temperature=0.1,
            api_key=os.getenv("OPENAI_API_KEY")
        )

        print("Building RAG graph...")
        self.graph = RAGGraph(self.retriever_tool, self.chat_model)

    def run(self, question: str):
        """Execute the RAG pipeline."""
        if not self.graph:
            raise RuntimeError("Pipeline not initialized. Run setup() first.")
        print("Running pipeline...\n")
        self.graph.run(question)
