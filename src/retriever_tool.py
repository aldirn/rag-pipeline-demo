from langchain_core.tools.retriever import create_retriever_tool

def retriever_tool(vectorstore, name="retrieve_blog_posts", description="Retrieve relevant blog information."):
    """Create a retriever tool for use within LangGraph or agents."""
    retriever = vectorstore.as_retriever()
    retriever_tool = create_retriever_tool(retriever, name, description)
    return retriever_tool