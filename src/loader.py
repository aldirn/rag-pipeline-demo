from langchain_community.document_loaders import WebBaseLoader

def docs_loader(urls: list[str]):
    """Load documents from a list of URL(s) using LangChain's WebBaseLoader."""    
    docs = [WebBaseLoader(url).load() for url in urls]
    docs_list = [item for sublist in docs for item in sublist]
    return docs_list